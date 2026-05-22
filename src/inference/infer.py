"""OpenVINO and Torch inference engine for PatchCore anomaly detection.

Implements InferResult schema, model loading with OpenVINO fallback,
single-image and batch inference with heatmap and bbox extraction.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from loguru import logger
from pydantic import BaseModel, ConfigDict

from src.config import settings
from src.data.preprocess import preprocess_image


class InferResult(BaseModel):
    """Result of a single inference on one image."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    filename: str
    lot: str
    is_defective: bool
    anomaly_score: float
    threshold_used: float
    confidence_margin_pct: float
    is_edge_case: bool
    heatmap_path: Path | None = None
    bbox: tuple[int, int, int, int] | None = None
    inference_time_ms: float
    model_type: Literal["openvino", "torch"]
    timestamp: str


def load_threshold(model_dir: Path) -> float:
    """Load threshold value from model directory's threshold.json.

    Args:
        model_dir: Path to model directory containing threshold.json.

    Returns:
        Threshold value. Defaults to 0.5 if file not found.

    Raises:
        FileNotFoundError: If threshold.json does not exist.
    """
    path = model_dir / "threshold.json"
    if not path.exists():
        raise FileNotFoundError(f"threshold.json not found in {model_dir}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data["threshold"])


def get_inferencer(model_dir: Path):
    """Load inferencer with OpenVINO priority, fall back to TorchInferencer.

    Args:
        model_dir: Path to model directory with openvino/ or checkpoints/.

    Returns:
        Tuple of (inferencer_instance, model_type_string).

    Raises:
        RuntimeError: If neither OpenVINO nor Torch inferencer can be loaded.
    """
    from anomalib.deploy import OpenVINOInferencer, TorchInferencer

    openvino_dir = model_dir / "openvino"
    if openvino_dir.exists():
        try:
            inferencer = OpenVINOInferencer(
                path=openvino_dir,
                device="AUTO",
            )
            logger.info("Loaded OpenVINOInferencer from {}", openvino_dir)
            return inferencer, "openvino"
        except Exception:
            logger.exception("OpenVINO load failed, falling back to TorchInferencer")

    ckpt_dir = model_dir / "checkpoints"
    ckpt_files = list(ckpt_dir.glob("*.ckpt"))
    if ckpt_files:
        try:
            inferencer = TorchInferencer(
                path=str(ckpt_files[0]),
                device="auto",
            )
            logger.info("Loaded TorchInferencer from {}", ckpt_files[0])
            return inferencer, "torch"
        except Exception:
            logger.exception("TorchInferencer load failed")

    raise RuntimeError(f"No valid inferencer found in {model_dir}")


def infer_single(
    image_path: Path,
    lot: str,
    model_dir: Path = settings.paths.champion_dir,
    save_heatmap: bool = True,
) -> InferResult:
    """Run inference on a single image.

    Args:
        image_path: Path to the input image.
        lot: Lot/batch identifier.
        model_dir: Model directory to use.
        save_heatmap: Save anomaly heatmap overlay if True.

    Returns:
        Fully populated InferResult.

    Raises:
        FileNotFoundError: If image_path does not exist.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    threshold = load_threshold(model_dir)
    inferencer, model_type = get_inferencer(model_dir)

    # Preprocess
    img_bgr = preprocess_image(image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    t0 = time.perf_counter()
    result = inferencer.predict(image=img_rgb)
    elapsed = (time.perf_counter() - t0) * 1000.0

    anomaly_score = float(result.pred_score)
    is_defective = anomaly_score >= threshold
    margin_pct = abs(anomaly_score - threshold) / max(threshold, 1e-8) * 100.0
    is_edge_case = margin_pct <= settings.mlops.active_learning_margin_pct * 100.0

    bbox: tuple[int, int, int, int] | None = None
    heatmap_path: Path | None = None

    if save_heatmap and result.heat_map is not None:
        heatmap = result.heat_map
        # Normalise heatmap to 0-255
        heatmap_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img_bgr, 0.6, heatmap_color, 0.4, 0)

        maps_dir = Path("reports/live/heatmaps")
        maps_dir.mkdir(parents=True, exist_ok=True)
        heatmap_path = maps_dir / f"{image_path.stem}_heatmap.jpg"
        cv2.imwrite(str(heatmap_path), overlay)

        # Extract bbox from brightest region
        _, thresh = cv2.threshold(heatmap_norm, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
            bbox = (x, y, x + w, y + h)

    infer_result = InferResult(
        filename=image_path.name,
        lot=lot,
        is_defective=is_defective,
        anomaly_score=round(anomaly_score, 4),
        threshold_used=threshold,
        confidence_margin_pct=round(margin_pct, 2),
        is_edge_case=is_edge_case,
        heatmap_path=heatmap_path,
        bbox=bbox,
        inference_time_ms=round(elapsed, 2),
        model_type=model_type,
        timestamp=datetime.now().isoformat(),
    )

    logger.info(
        "{} → defective={} score={:.4f} thresh={:.4f} ({:.1f}ms)",
        image_path.name, is_defective, anomaly_score, threshold, elapsed,
    )
    return infer_result


def infer_batch(
    image_dir: Path,
    lot: str,
    model_dir: Path = settings.paths.champion_dir,
) -> list[InferResult]:
    """Run inference on all images in a directory.

    Args:
        image_dir: Directory containing images.
        lot: Lot identifier.
        model_dir: Model directory.

    Returns:
        List of InferResult for each image.
    """
    results: list[InferResult] = []
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    paths = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in exts])

    if not paths:
        logger.warning("No images found in {}", image_dir)
        return results

    threshold = load_threshold(model_dir)
    inferencer, model_type = get_inferencer(model_dir)
    t0 = time.perf_counter()
    for img_path in paths:
        img_bgr = preprocess_image(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ti = time.perf_counter()
        pred = inferencer.predict(image=img_rgb)
        elapsed = (time.perf_counter() - ti) * 1000.0
        anomaly_score = float(pred.pred_score)
        is_defective = anomaly_score >= threshold
        margin_pct = abs(anomaly_score - threshold) / max(threshold, 1e-8) * 100.0
        is_edge_case = margin_pct <= settings.mlops.active_learning_margin_pct * 100.0
        results.append(InferResult(
            filename=img_path.name, lot=lot,
            is_defective=is_defective, anomaly_score=round(anomaly_score, 4),
            threshold_used=threshold, confidence_margin_pct=round(margin_pct, 2),
            is_edge_case=is_edge_case, inference_time_ms=round(elapsed, 2),
            model_type=model_type, timestamp=datetime.now().isoformat(),
        ))
    total_time = time.perf_counter() - t0
    fps = len(results) / total_time if total_time > 0 else 0.0

    pass_count = sum(1 for r in results if not r.is_defective)
    fail_count = sum(1 for r in results if r.is_defective)

    logger.info(
        "Batch complete: {} total, {} pass, {} fail ({:.1f} FPS)",
        len(results), pass_count, fail_count, fps,
    )
    return results
