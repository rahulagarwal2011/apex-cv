"""Grad-CAM heatmap generation for supervised classification models.

Uses pytorch-grad-cam library to produce class activation maps
for defective predictions, enabling visual explainability.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from loguru import logger
from PIL import Image
from torchvision import models

from src.data.augment import get_eval_transforms


def get_gradcam_heatmap(
    model: torch.nn.Module,
    image_path: Path,
    target_class: int = 1,
    image_size: tuple[int, int] = (256, 256),
) -> np.ndarray | None:
    """Generate a Grad-CAM heatmap for a given image and model.

    Args:
        model: Trained supervised classifier.
        image_path: Path to the input image.
        target_class: Class index to explain (1 = defective).
        image_size: Model input size.

    Returns:
        Heatmap as (H, W) float array in [0, 1], or None on failure.
    """
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import preprocess_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    except ImportError:
        logger.warning("pytorch-grad-cam not installed — skipping Grad-CAM generation")
        return None

    device = next(model.parameters()).device
    model.eval()

    # Determine target layer based on architecture
    target_layers = _get_target_layers(model)
    if not target_layers:
        logger.warning("Could not determine target layers for Grad-CAM")
        return None

    img = Image.open(image_path).convert("RGB")
    img_resized = img.resize((image_size[1], image_size[0]))
    img_array = np.array(img_resized, dtype=np.float32) / 255.0

    input_tensor = preprocess_image(
        img_array,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ).to(device)

    targets = [ClassifierOutputTarget(target_class)]

    with GradCAM(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        return grayscale_cam[0]


def save_gradcam_overlay(
    image_path: Path,
    heatmap: np.ndarray,
    output_path: Path,
    alpha: float = 0.4,
) -> Path:
    """Overlay a Grad-CAM heatmap on the original image and save.

    Args:
        image_path: Path to the original image.
        heatmap: Grad-CAM heatmap (H, W) in [0, 1].
        output_path: Where to save the overlay.
        alpha: Heatmap opacity.

    Returns:
        Path to the saved overlay image.
    """
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    h, w = img_bgr.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(img_bgr, 1 - alpha, heatmap_color, alpha, 0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), overlay)
    logger.debug("Grad-CAM overlay saved to {}", output_path)
    return output_path


def _get_target_layers(model: torch.nn.Module) -> list:
    """Determine the target layer for Grad-CAM based on model architecture."""
    if hasattr(model, "features"):
        # EfficientNet and MobileNet have a 'features' sequential
        return [model.features[-1]]
    if hasattr(model, "layer4"):
        # ResNet-style
        return [model.layer4[-1]]
    return []
