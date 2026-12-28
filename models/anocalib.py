"""Calibrate the backbone at test time and evaluate industrial anomaly detection."""

import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
import cv2

from datasets import mvtec as mvtec_dataset, visa as visa_dataset
from models.backbone.clip_utils.clip import create_model
from models.backbone.clip_utils.similarity import compute_similarity, get_similarity_map
from models.backbone.adapter import resolve_feature_layers
from models.modules._LNAMD import LNAMD
from models.modules._MSM import MSM
from models.modules._RsCIN import RsCIN
from utils.common import resolve_path, setup_seed
from utils.logger import get_logger
from utils.metrics import compute_metrics
from utils.transforms import get_transform
# Load imgaug after the metrics dependencies to avoid OpenMP conflicts on Windows.
from models.modules._train_image_adapter import train_image_adapter

torch.use_deterministic_algorithms(True, warn_only=True)
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'

DATASET_MODULES = {'mvtec_ad': mvtec_dataset, 'visa': visa_dataset}
RSCIN_PREFIX = {'mvtec_ad': 'MvTec', 'visa': 'visa'}

class AnoCalib:
    """Calibrate an image encoder and score defects with MuSc or text prompts."""

    def __init__(self, cfg, seed=8):
        """Configure the dataset, calibration schedule, scoring pipeline and output paths."""
        setup_seed(seed)
        self.cfg = cfg
        self.seed = seed
        self.pipeline = cfg['pipeline']
        self.dataset_name = cfg['datasets']['dataset_name']
        self.dataset_module = DATASET_MODULES[self.dataset_name]
        self.data_path = cfg['datasets']['data_path']
        self.img_size = cfg['datasets']['img_size']
        self.divide_num = cfg['datasets']['divide_num']

        self.backbone_name = cfg['models']['backbone_name']
        self.feature_layers = cfg['models'].get('feature_layers')
        self.r_list = cfg['models']['r_list']
        self.prompt_path = resolve_path(cfg['models']['prompt_path'])
        self.rs_cin_feature_dir = resolve_path(cfg['models']['rs_cin_feature_dir'])
        self.rs_cin_k_list = cfg['models']['rs_cin_k_list']

        self.output_dir = resolve_path(cfg['testing']['output_dir'])
        os.makedirs(self.output_dir, exist_ok=True)
        self.vis = cfg['testing']['vis']
        self.vis_type = cfg['testing']['vis_type']
        self.sigma = cfg['testing'].get('sigma', None)

        device_id = cfg['testing']['device']
        self.device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
        self.logger = get_logger(self.output_dir)

        class_name = cfg['datasets']['class_name']
        self.class_names = self.dataset_module._CLASSNAMES if class_name == 'ALL' else [class_name]

    def load_text_features(self, prompt_path):
        """Normalize each prompt embedding and average the templates."""
        text_features = torch.load(prompt_path, map_location='cpu')
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        text_features = text_features.mean(dim=0, keepdim=True)
        return text_features

    def save_visualization(self, image_path_list, pr_px, class_name):
        """Save color-coded anomaly maps with per-image or dataset-wide scaling."""
        vis_dir = os.path.join(self.output_dir, 'visualization', self.dataset_name)

        def normalization01(img):
            """Scale an array to its observed minimum and maximum."""
            return (img - img.min()) / (img.max() - img.min())

        if self.vis_type == 'single_norm':
            # normalized per image
            for i, path in enumerate(image_path_list):
                anomaly_type = path.split('/')[-2]
                img_name = path.split('/')[-1]
                save_path = os.path.join(vis_dir, class_name, anomaly_type)
                os.makedirs(save_path, exist_ok=True)
                save_path = os.path.join(save_path, img_name)
                anomaly_map = pr_px[i].squeeze()
                anomaly_map = normalization01(anomaly_map) * 255
                anomaly_map = cv2.applyColorMap(anomaly_map.astype(np.uint8), cv2.COLORMAP_JET)
                cv2.imwrite(save_path, anomaly_map)
        else:
            # normalized all image
            pr_px = normalization01(pr_px)
            for i, path in enumerate(image_path_list):
                anomaly_type = path.split('/')[-2]
                img_name = path.split('/')[-1]
                save_path = os.path.join(vis_dir, class_name, anomaly_type)
                os.makedirs(save_path, exist_ok=True)
                save_path = os.path.join(save_path, img_name)
                anomaly_map = pr_px[i].squeeze()
                anomaly_map *= 255
                anomaly_map = cv2.applyColorMap(anomaly_map.astype(np.uint8), cv2.COLORMAP_JET)
                cv2.imwrite(save_path, anomaly_map)

    def run_class(self, class_name):
        """Calibrate on the warm-up subset and return image-level and pixel-level metrics."""
        model = create_model(
            model_name=self.backbone_name,
            img_size=self.img_size,
            device=self.device,
            pretrained=self.cfg['models']['pretrained'],
            require_pretrained=True,
        )
        model.eval()
        self.feature_layers = resolve_feature_layers(model.visual, self.feature_layers)
        preprocess, _ = get_transform(self.img_size)
        text_features = self.load_text_features(self.prompt_path)
        if self.pipeline == 'clipbase':
            text_features = text_features.to(self.device)

        anomaly_maps = []
        gt_list = []
        img_masks = []
        image_path_list = []

        for divide_iter in range(self.divide_num):
            test_dataset = self.dataset_module.TEST_DATASET(
                source=self.data_path,
                split=self.dataset_module.DatasetSplit.TEST,
                classname=class_name,
                resize=self.img_size,
                imagesize=self.img_size,
                clip_transformer=preprocess,
                divide_num=self.divide_num,
                divide_iter=divide_iter,
                random_seed=self.seed,
            )
            test_dataloader = torch.utils.data.DataLoader(
                test_dataset,
                batch_size=1,
                shuffle=True,
                num_workers=0,
                pin_memory=True,
            )

            if divide_iter == 0:
                adapted_model = train_image_adapter(
                    model=model,
                    test_dataloader=test_dataloader,
                    text_embeddings=text_features,
                    class_name=class_name,
                    clip_transformer=preprocess,
                    cfg=self.cfg,
                    dataset_module=self.dataset_module,
                    feature_layers=self.feature_layers,
                    device=self.device,
                    seed=self.seed,
                )
                del model

            # Extract patch features for all images in the current subset.
            patch_tokens_list = []
            for image_info in tqdm(test_dataloader):
                image = image_info["image"]
                image_path_list.extend(image_info["image_path"])
                img_masks.append(image_info["mask"])
                gt_list.extend(list(image_info["is_anomaly"].numpy()))
                with torch.no_grad(), torch.cuda.amp.autocast():
                    input_image = image.to(torch.float).to(self.device)
                    patch_tokens, _ = adapted_model(input_image)
                    patch_tokens = [patch_tokens[l].cpu() for l in range(len(self.feature_layers))]
                patch_tokens_list.append(patch_tokens)

            # Score every subset, including the warm-up images, with the calibrated model.
            if self.pipeline == 'muscbase':
                # LNAMD aggregates local neighborhoods at each scale.
                feature_dim = patch_tokens_list[0][0].shape[-1]
                scale_maps = []
                for r in self.r_list:
                    print(f'aggregation degree: {r}')
                    lnamd = LNAMD(
                        device=self.device, r=r, feature_dim=feature_dim, feature_layer=self.feature_layers
                    )
                    features_by_layer = [[] for _ in self.feature_layers]
                    for patch_tokens in patch_tokens_list:
                        with torch.no_grad(), torch.cuda.amp.autocast():
                            features = lnamd._embed([token.to(self.device) for token in patch_tokens])
                            features /= features.norm(dim=-1, keepdim=True)
                            for idx in range(len(self.feature_layers)):
                                features_by_layer[idx].append(features[:, :, idx, :])

                    # MSM compares each patch with the other images in this subset.
                    layer_maps = []
                    for idx in range(len(self.feature_layers)):
                        print(f'layer-{idx} mutual scoring...')
                        z = torch.cat(features_by_layer[idx], dim=0).to(self.device)
                        scores = MSM(Z=z, device=self.device, topmin_min=0, topmin_max=0.3)
                        layer_maps.append(scores.cpu().double())
                        del z, scores
                        torch.cuda.empty_cache()
                    del features_by_layer

                    # Keep the original double-precision averages across layers and scales.
                    scale_maps.append(torch.stack(layer_maps).mean(dim=0))
                anomaly_maps_iter = torch.stack(scale_maps).mean(dim=0).to(self.device)

                b, l = anomaly_maps_iter.shape
                h = int(np.sqrt(l))
                anomaly_maps_iter = F.interpolate(
                    anomaly_maps_iter.view(b, 1, h, h),
                    size=self.img_size, mode='bilinear', align_corners=True,
                )
                anomaly_maps.append(anomaly_maps_iter.cpu())
            else:
                # Score each cached batch in the same order as the image paths and masks.
                for patch_tokens in patch_tokens_list:
                    with torch.no_grad(), torch.cuda.amp.autocast():
                        anomaly_map_list = []
                        for idx, patch_feature in enumerate(patch_tokens):
                            if idx >= self.cfg['models']['feature_map_layer'][0]:
                                patch_feature = patch_feature.to(self.device)
                                patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)
                                similarity, _ = compute_similarity(patch_feature, text_features[0])
                                similarity_map = get_similarity_map(similarity, self.img_size)
                                anomaly_map = (similarity_map[..., 1] + 1 - similarity_map[..., 0]) / 2.0
                                anomaly_map_list.append(anomaly_map)
                        anomaly_map = torch.stack(anomaly_map_list)  # [L_sel, B, H, W]
                        anomaly_map = anomaly_map.sum(dim=0)         # [B, H, W]
                        anomaly_map = torch.stack(
                            [torch.from_numpy(gaussian_filter(i, sigma=self.sigma)) for i in anomaly_map.detach().cpu()], dim=0)
                    anomaly_maps.append(anomaly_map.unsqueeze(1))  # [B, 1, H, W]

        # Concatenate all subsets in the same order as the image paths and masks.
        anomaly_maps = torch.cat(anomaly_maps, dim=0).numpy()  # [N, 1, H, W]
        torch.cuda.empty_cache()
        pr_sp = anomaly_maps.reshape(anomaly_maps.shape[0], -1).max(-1)
        if self.pipeline == 'muscbase':
            # RsCIN for image-level anomaly classification
            dat_file = os.path.join(self.rs_cin_feature_dir, "{}_{}.dat".format(RSCIN_PREFIX[self.dataset_name], class_name))
            with open(dat_file, "rb") as fd:
                class_token = pickle.load(fd)
            pr_sp = RsCIN(pr_sp, class_token, k_list=self.rs_cin_k_list)

        gt_sp = np.array(gt_list)
        gt_px = torch.cat(img_masks, dim=0).numpy().astype(np.int32)

        if self.vis:
            print('visualization...')
            self.save_visualization(image_path_list, anomaly_maps, class_name)

        print('computing metrics...')
        image_metric, pixel_metric =compute_metrics (gt_sp, pr_sp, gt_px, anomaly_maps)
        return image_metric, pixel_metric


    def main(self):
        """Print each category's metrics and their unweighted mean as percentages."""
        metrics = {}
        for class_name in self.class_names:
            print(f'Evaluating {class_name}...')
            image_metric, pixel_metric = self.run_class(class_name)
            metrics[class_name] = [score * 100 for score in (*image_metric, *pixel_metric)]

        if not metrics:
            return
        metrics['mean'] = [sum(values) / len(values) for values in zip(*metrics.values())]
        for class_name, scores in metrics.items():
            auroc_sp, f1_sp, ap_sp, auroc_px, f1_px, ap_px, aupro = scores
            print(class_name)
            print(f'image-level, auroc:{auroc_sp}, f1:{f1_sp}, ap:{ap_sp}')
            print(f'pixel-level, auroc:{auroc_px}, f1:{f1_px}, ap:{ap_px}, aupro:{aupro}')