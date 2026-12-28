"""Synthesize pseudo-anomalies with DTD textures and Perlin noise adapted from CutPaste."""

import os
import math
import random
from glob import glob

import cv2
import numpy as np
import imgaug.augmenters as iaa
import torch


def lerp_np(x, y, w):
    """Interpolate between two arrays with elementwise weights."""
    fin_out = (y - x) * w + x
    return fin_out


def rand_perlin_2d_np(shape, res, fade=lambda t: 6 * t ** 5 - 15 * t ** 4 + 10 * t ** 3):
    """Generate a two-dimensional Perlin noise field at the given resolution."""
    delta = (res[0] / shape[0], res[1] / shape[1])
    d0 = int(np.ceil(shape[0] / res[0]))
    d1 = int(np.ceil(shape[1] / res[1]))
    grid = np.mgrid[0:res[0]:delta[0], 0:res[1]:delta[1]].transpose(1, 2, 0) % 1

    angles = 2 * np.pi * np.random.rand(res[0] + 1, res[1] + 1)
    gradients = np.stack((np.cos(angles), np.sin(angles)), axis=-1)

    def tile_grads(slice1, slice2):
        """Repeat cell gradients and crop them to the requested image dimensions."""
        return np.repeat(
            np.repeat(gradients[slice1[0]:slice1[1], slice2[0]:slice2[1]], d0, axis=0),
            d1, axis=1
        )[:shape[0], :shape[1], :]

    dot = lambda grad, shift: (
        np.stack(
            (grid[:shape[0], :shape[1], 0] + shift[0], grid[:shape[0], :shape[1], 1] + shift[1]),
            axis=-1
        ) * grad[:shape[0], :shape[1]]
    ).sum(axis=-1)

    n00 = dot(tile_grads([0, -1], [0, -1]), [0, 0])
    n10 = dot(tile_grads([1, None], [0, -1]), [-1, 0])
    n01 = dot(tile_grads([0, -1], [1, None]), [0, -1])
    n11 = dot(tile_grads([1, None], [1, None]), [-1, -1])
    t = fade(grid[:shape[0], :shape[1]])
    return np.sqrt(2) * lerp_np(lerp_np(n00, n10, t[..., 0]), lerp_np(n01, n11, t[..., 0]), t[..., 1])


def gen_pseudo(image_path_list, category, epoch, num, dataset, img_size=518,
               pseudo_dir='./pseudo_anomaly', dtd_path='./data/dtd/images'):
    """Blend DTD textures into pseudo-normal images and save the paired masks."""
    seed = 8
    random.seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pad = (img_size - 450) // 2
    for i in range(num):
        image = cv2.imread(image_path_list[i])
        image = cv2.resize(image, dsize=(img_size, img_size))
        orig_filename = os.path.splitext(os.path.basename(image_path_list[i]))[0]
        img_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        _, target_background_mask = cv2.threshold(img_gray, 100, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        target_background_mask = target_background_mask.astype(np.bool_).astype(np.uint8)
        for j in range(5):  # Synthesize five anomalies per pseudo-normal image.
            perlin_scale = 2
            min_perlin_scale = 1
            perlin_scalex = 2 ** (torch.randint(min_perlin_scale, perlin_scale, (1,)).numpy()[0])
            perlin_scaley = 2 ** (torch.randint(min_perlin_scale, perlin_scale, (1,)).numpy()[0])
            perlin_noise = rand_perlin_2d_np((450, 450), (perlin_scalex, perlin_scaley))
            pad_width = ((pad, pad), (pad, pad))
            perlin_noise = np.pad(perlin_noise, pad_width, mode='constant', constant_values=0)
            rot = iaa.Affine(rotate=(-90, 90))
            perlin_noise = rot(image=perlin_noise)
            threshold = 0.3
            perlin_thr = np.where(perlin_noise > threshold, np.ones_like(perlin_noise), np.zeros_like(perlin_noise))
            if dataset == 'visa':
                if random.random() < 0.1:
                    perlin_thr = perlin_thr * target_background_mask
            perlin_thr = np.expand_dims(perlin_thr, axis=2)
            texture_source_file_list = glob(os.path.join(dtd_path, '*', '*'))
            anomaly_source_img = cv2.imread(texture_source_file_list[i])
            anomaly_source_img = cv2.resize(anomaly_source_img, dsize=(img_size, img_size))
            augmenters = [
                iaa.GammaContrast((0.5, 2.0), per_channel=True),
                iaa.MultiplyAndAddToBrightness(mul=(0.8, 1.2), add=(-30, 30)),
                iaa.pillike.EnhanceSharpness(),
                iaa.AddToHueAndSaturation((-50, 50), per_channel=True),
                iaa.Solarize(0.5, threshold=(32, 128)),
                iaa.Posterize(),
                iaa.Invert(),
                iaa.pillike.Autocontrast(),
                iaa.pillike.Equalize(),
                iaa.Affine(rotate=(-45, 45))
            ]
            aug_ind = np.random.choice(np.arange(len(augmenters)), 3, replace=False)
            aug1 = iaa.Sequential([
                augmenters[aug_ind[0]],
                augmenters[aug_ind[1]],
                augmenters[aug_ind[2]]
            ])
            anomaly_img_augmented = aug1(image=anomaly_source_img)
            img_thr = anomaly_img_augmented.astype(np.float32) * perlin_thr
            beta = torch.rand(1).numpy()[0] * 0.7
            augmented_image = image * (1 - perlin_thr) + (1 - beta) * img_thr * (perlin_thr) + beta * image * (perlin_thr)
            msk = perlin_thr.astype(np.float32)
            has_anomaly = 1
            if np.sum(msk) == 0:
                has_anomaly = 0
            ma = perlin_thr * 255
            # Save each pseudo-anomaly with its pixel mask.
            if has_anomaly == 1 and dataset == 'mvtec_ad':
                save_dir = os.path.join(pseudo_dir, 'mvtec_ad', category, 'test', 'pseudo')
                mask_dir = os.path.join(pseudo_dir, 'mvtec_ad', category, 'ground_truth', 'pseudo')
                orig_dir = os.path.join(pseudo_dir, 'mvtec_ad', category, 'test', 'origin')
            elif has_anomaly == 1 and dataset == 'visa':
                save_dir = os.path.join(pseudo_dir, 'visa', category, 'test', 'pseudo')
                mask_dir = os.path.join(pseudo_dir, 'visa', category, 'ground_truth', 'pseudo')
                orig_dir = os.path.join(pseudo_dir, 'visa', category, 'test', 'origin')
            else:
                save_dir = mask_dir = orig_dir = None
            if save_dir is not None:
                os.makedirs(save_dir, exist_ok=True)
                os.makedirs(mask_dir, exist_ok=True)
                os.makedirs(orig_dir, exist_ok=True)
                cv2.imwrite(os.path.join(save_dir, f'{j * 5 + i}.png'), augmented_image.astype(np.uint8))
                cv2.imwrite(os.path.join(mask_dir, f'{j * 5 + i}.png'), ma.astype(np.uint8))
                # Retain the pseudo-normal source for calibration.
                cv2.imwrite(os.path.join(orig_dir, f'{orig_filename}.png'), image.astype(np.uint8))
