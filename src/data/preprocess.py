"""UV fluorescence detection and preprocessing pipeline.

Detects UV-illuminated images via blue-channel dominance analysis
and applies CLAHE enhancement to the blue channel for improved
adhesive/defect visibility.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from src.config import settings


def detect_uv_image(image_bgr: np.ndarray) -> bool:
    """Determine if an image was captured under UV illumination.

    UV-A (315-400 nm) causes industrial adhesives and QA labels to
    fluoresce in the blue spectrum. Detection rule:
      blue_mean / red_mean > threshold  AND  blue_p90 > threshold

    Args:
        image_bgr: BGR image array (H x W x 3).

    Returns:
        True if the image exhibits UV fluorescence characteristics.
    """
    b, _, r = cv2.split(image_bgr)
    blue_mean: float = float(np.mean(b))
    red_mean: float = float(np.mean(r))

    if red_mean < 1.0:
        return True

    ratio = blue_mean / red_mean
    blue_p90: float = float(np.percentile(b, 90))

    is_uv: bool = (
        ratio > settings.uv_preprocessing.blue_channel_mean_ratio_threshold
        and blue_p90 > settings.uv_preprocessing.blue_channel_p90_threshold
    )

    logger.debug(
        "UV check: ratio={:.3f} (>{}) p90={:.1f} (>{}) → {}",
        ratio,
        settings.uv_preprocessing.blue_channel_mean_ratio_threshold,
        blue_p90,
        settings.uv_preprocessing.blue_channel_p90_threshold,
        "UV" if is_uv else "VISIBLE",
    )
    return is_uv


def apply_uv_clahe(image_bgr: np.ndarray) -> np.ndarray:
    """Apply CLAHE contrast enhancement to the blue channel only.

    Enhances fluorescence features in UV images without distorting
    visible-spectrum details.

    Args:
        image_bgr: Input BGR image.

    Returns:
        BGR image with CLAHE-enhanced blue channel.
    """
    b, g, r = cv2.split(image_bgr)
    clahe = cv2.createCLAHE(
        clipLimit=settings.uv_preprocessing.clahe_clip_limit,
        tileGridSize=tuple(settings.uv_preprocessing.clahe_tile_grid_size),
    )
    b_enhanced: np.ndarray = clahe.apply(b)
    enhanced = cv2.merge([b_enhanced, g, r])
    return enhanced


def preprocess_image(image_path: Path, output_path: Path | None = None) -> np.ndarray:
    """Load, detect UV, optionally enhance, and return processed image.

    Args:
        image_path: Path to the input image file.
        output_path: If provided, save the processed image to this path.

    Returns:
        Processed BGR image array.

    Raises:
        FileNotFoundError: If image_path does not exist or cannot be read.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    img: np.ndarray | None = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Failed to decode image: {image_path}")

    if detect_uv_image(img):
        logger.info("UV image detected — applying CLAHE to blue channel: {}", image_path.name)
        img = apply_uv_clahe(img)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        logger.debug("Saved processed image to {}", output_path)

    return img
