"""Select pseudo-normal images and train the test-time image adapter."""

import os
import time

# Initialize imgaug before PyTorch when importing this module directly on Windows.
from ._gen_pseudo import gen_pseudo

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import MultiStepLR
from tqdm import tqdm

from models.backbone.adapter import AdaptedModel
from models.loss.loss import calculate_seg_loss, calculate_uniformity_loss
from utils.common import resolve_path
from ._token_aggregation import token_aggregation
from ._LNAMD import LNAMD
from ._MSM import MSM


def select_pseudo_normal_images(model, test_dataloader, feature_layers, r_list, num_selected_images, device):
    """Select pseudo-normal images from the warm-up subset (Sec. 3.4)."""
    image_path_list = []
    patch_tokens_list = []
    for image_info in tqdm(test_dataloader):
        image = image_info["image"]
        image_path_list.extend(image_info["image_path"])
        with torch.no_grad(), torch.cuda.amp.autocast():
            input_image = image.to(torch.float).to(device)
            _, patch_tokens = model.encode_image(input_image, feature_layers)
            patch_tokens = [model.visual.ln_post(t) for t in patch_tokens]
            patch_tokens = [patch_tokens[l].cpu() for l in range(len(feature_layers))]
        patch_tokens_list.append(patch_tokens)

    # LNAMD aggregates local neighborhoods at each scale.
    feature_dim = patch_tokens_list[0][0].shape[-1]
    scale_maps = []
    for r in r_list:
        print(f'aggregation degree: {r}')
        lnamd = LNAMD(device=device, r=r, feature_dim=feature_dim, feature_layer=feature_layers)
        features_by_layer = [[] for _ in feature_layers]
        for patch_tokens in patch_tokens_list:
            with torch.no_grad(), torch.cuda.amp.autocast():
                features = lnamd._embed([token.to(device) for token in patch_tokens])
                features /= features.norm(dim=-1, keepdim=True)
                for idx in range(len(feature_layers)):
                    features_by_layer[idx].append(features[:, :, idx, :])

        # MSM compares patches across the warm-up images at each feature layer.
        layer_maps = []
        for idx in range(len(feature_layers)):
            print(f'layer-{idx} mutual scoring...')
            z = torch.cat(features_by_layer[idx], dim=0).to(device)
            layer_scores = MSM(Z=z, device=device, topmin_min=0, topmin_max=0.3)
            layer_maps.append(layer_scores.cpu().double())
            del z, layer_scores
            torch.cuda.empty_cache()
        del features_by_layer

        # Average in double precision across layers, then across scales.
        scale_maps.append(torch.stack(layer_maps).mean(dim=0))
    anomaly_maps_iter = torch.stack(scale_maps).mean(dim=0).to(device)

    # Keep the images with the lowest maximum patch scores.
    scores = anomaly_maps_iter.view(anomaly_maps_iter.size(0), -1).max(dim=1)[0].cpu().numpy()
    selected_paths = [image_path_list[idx] for idx in np.argsort(scores)[:num_selected_images]]
    print("the {} images with the lowest anomaly scores: {}".format(num_selected_images, selected_paths))
    return selected_paths


def build_train_loader(cfg, dataset_module, selected_paths, class_name, epoch, clip_transformer, seed):
    """Synthesize pseudo-anomalies and pair training images with their masks."""
    datasets = cfg['datasets']
    dataset_name = datasets['dataset_name']
    img_size = datasets['img_size']
    pseudo_dir = resolve_path(datasets['pseudo_dir'])

    # Label-Free Cold-Start Self-Bootstrapping (Sec. 3.4). Blend DTD textures into selected images.
    gen_pseudo(
        image_path_list=selected_paths, category=class_name, epoch=epoch,
        num=cfg['training']['num_selected_images'], dataset=dataset_name,
        img_size=img_size, pseudo_dir=pseudo_dir, dtd_path=resolve_path(datasets['dtd_path']),
    )
    train_dataset = dataset_module.TTT_DATASET(
        source=os.path.join(pseudo_dir, dataset_name),
        split=dataset_module.DatasetSplit.TEST,
        classname=class_name,
        resize=img_size,
        imagesize=img_size,
        clip_transformer=clip_transformer,
        random_seed=seed,
    )
    return torch.utils.data.DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )


def calibration_loss(model, input_data, text_embeddings, temperature, device):
    """Return the total calibration loss and its hard-sample classification term."""
    image = input_data["image"].to(device)
    mask = input_data["mask"].to(device)
    label = input_data["is_anomaly"].to(device)
    b, c, h, w = image.shape
    loss = 0.0

    # Test-Time Trainable Adapter (Sec. 3.2). Extract patch and bottleneck
    # features at the selected layers while keeping the prompt embeddings fixed.
    seg_text_feature = text_embeddings.clone().detach().to(device)
    patch_features, global_features = model(image)

    # Max pooling marks a patch as abnormal if it contains any defect pixels.
    l = patch_features[0].shape[1]
    h = int(np.sqrt(l))
    pool_kernel_size = mask.shape[-1] // h
    resized_mask = F.max_pool2d(mask.float(), kernel_size=pool_kernel_size).squeeze(1)
    resized_mask_flat = resized_mask.view(b, -1)

    # Hard-sample discriminability enhancement (Sec. 3.3, L_hard).
    # Mine high-scoring normal patches or low-scoring anomalous patches.
    global_normal_tokens, global_abnormal_tokens = token_aggregation(
        global_features, seg_text_feature, resized_mask_flat, label, temperature)
    # Average the hard-region tokens across stages and classify against both prompts.
    if label == 0:
        global_normal_tokens = torch.stack(global_normal_tokens)
        global_normal_tokens = torch.mean(global_normal_tokens, dim=0, keepdim=True).to(device)
        text_probs = global_normal_tokens.float() @ seg_text_feature.permute(0, 2, 1)
        text_probs = text_probs[:, 0, ...] / 0.7
        image_loss = F.cross_entropy(text_probs, label)
    else:
        global_abnormal_tokens = torch.stack(global_abnormal_tokens)
        global_abnormal_tokens = torch.mean(global_abnormal_tokens, dim=0, keepdim=True).to(device)
        text_probs = global_abnormal_tokens.float() @ seg_text_feature.permute(0, 2, 1)
        text_probs = text_probs[:, 0, ...] / 0.7
        image_loss = F.cross_entropy(text_probs, label)

    # Each stage uses the same anomaly separation weight (beta).
    beta = 0.2
    for f in patch_features:  # f: [B, N, C]
        # Prompt alignment (L_align). Compare normalized patches with both prompts.
        f = f / f.norm(dim=-1, keepdim=True)
        dists = torch.cdist(f, seg_text_feature) * 20  # [B, N, 2]
        b, l, num_cls = dists.shape
        h = int(np.sqrt(l))
        patch_pred = dists.permute(0, 2, 1).view(b, num_cls, h, h)
        patch_preds = torch.softmax(patch_pred, dim=1)
        patch_preds = 1 - patch_preds

        # Anomaly separation (L_sep). Spread abnormal patch features apart.
        b, n, c = f.shape
        mask_flat = resized_mask.view(b, -1)  # [B, N]
        anomaly_positions = mask_flat == 1  # bool [B, N]
        anomaly_feats = f[0][anomaly_positions[0]]  # [M, C]
        uniformity_loss = calculate_uniformity_loss(anomaly_feats)

        # Supervise prompt alignment with focal and Dice losses.
        seg_loss = calculate_seg_loss(patch_preds, resized_mask)
        sum_loss = seg_loss + beta * uniformity_loss
        loss += sum_loss

    # Loss Function for Feature Calibration (Sec. 3.3, Eq. 14).
    # Add L_hard once to the sum of L_align + beta * L_sep over stages.
    loss += image_loss
    return loss, image_loss


def train_image_adapter(
    model, test_dataloader, text_embeddings, class_name, clip_transformer,
    *, cfg, dataset_module, feature_layers, device, seed,
):
    """Calibrate a backbone on the warm-up subset and return it in evaluation mode."""
    training = cfg['training']
    selected_paths = select_pseudo_normal_images(
        model, test_dataloader, feature_layers, cfg['models']['r_list'],
        training['num_selected_images'], device,
    )
    torch.cuda.empty_cache()

    # Test-Time Trainable Adapter (Sec. 3.2). Optimize only the image adapter.
    print("Training image adapter...")
    adapted_model = AdaptedModel(
        model=model,
        image_adapt_weight=training['image_adapt_weight'],
        levels=feature_layers,
        text_dim=text_embeddings.shape[-1],
        relu=training['relu'],
    ).to(device)
    adapted_model.eval()
    image_optimizer = torch.optim.Adam(
        adapted_model.image_adapter.parameters(),
        lr=training['image_lr'],
        betas=(0.5, 0.999),
    )
    image_scheduler = MultiStepLR(image_optimizer, milestones=[16000, 32000], gamma=0.5)
    torch.cuda.empty_cache()

    for epoch in range(training['image_epoch']):
        start_time = time.time()
        print(f"training image epoch {epoch}:")
        loss_list = []
        cls_loss_list = []

        train_loader = build_train_loader(
            cfg, dataset_module, selected_paths, class_name, epoch, clip_transformer, seed,
        )
        # Fast cold-start adaptation (Sec. 3.4). Only the adapter parameters are optimized.
        for input_data in train_loader:
            loss, image_loss = calibration_loss(
                adapted_model, input_data, text_embeddings, training['temperature'], device,
            )
            image_optimizer.zero_grad()
            loss.backward()
            image_optimizer.step()
            image_scheduler.step()
            loss_list.append(loss.item())
            cls_loss_list.append(image_loss.item())

        end_time = time.time()
        epoch_time = end_time - start_time
        print(f"Epoch {epoch} completed in {epoch_time:.2f} seconds.")
        print(f"image adapter loss: {np.mean(loss_list)}, cls loss: {np.mean(cls_loss_list)}")
        del train_loader
        torch.cuda.empty_cache()

    adapted_model.eval()
    return adapted_model
