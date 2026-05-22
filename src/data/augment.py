"""Torchvision transform factories for anomalib compatibility."""

from __future__ import annotations

import torch
import torchvision.transforms.v2 as v2
from torchvision.transforms import Compose


def get_train_transforms(image_size: tuple[int, int] = (256, 256)) -> Compose:
    """Get training transforms with augmentation.

    Args:
        image_size: (height, width) to resize to.

    Returns:
        Composed transform pipeline.
    """
    return Compose([
        v2.RandomHorizontalFlip(0.5),
        v2.RandomVerticalFlip(0.3),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        v2.RandomRotation(15),
        v2.Resize(image_size),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_eval_transforms(image_size: tuple[int, int] = (256, 256)) -> Compose:
    """Get evaluation transforms (no augmentation).

    Args:
        image_size: (height, width) to resize to.

    Returns:
        Composed transform pipeline.
    """
    return Compose([
        v2.Resize(image_size),
        v2.CenterCrop((224, 224)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
