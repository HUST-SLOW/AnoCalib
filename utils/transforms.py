"""Prepare input images, masks and prediction maps."""

import torchvision.transforms as transforms

from models.backbone.clip_utils.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD


def _convert_to_rgb(image):
    """Convert the resized PIL image to three RGB channels."""
    return image.convert("RGB")


def normalize(pred, max_value=None, min_value=None):
    """Scale predictions to the unit interval using supplied or observed bounds."""
    if max_value is None or min_value is None:
        return (pred - pred.min()) / (pred.max() - pred.min())
    else:
        return (pred - min_value) / (max_value - min_value)


def get_transform(image_size):
    """Build matching image and mask transforms for a square input size."""
    preprocess = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC,
                          antialias=None),
        transforms.CenterCrop((image_size, image_size)),
        _convert_to_rgb,
        transforms.ToTensor(),
        transforms.Normalize(OPENAI_DATASET_MEAN, OPENAI_DATASET_STD),
    ])
    target_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor()
    ])
    return preprocess, target_transform
