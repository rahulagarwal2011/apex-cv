"""Multimodal VLM explainability layer for anomaly diagnosis.

Crops the anomalous region from the original and optional UV image,
calls the configured VLM API (Anthropic/OpenAI/Google) for structured
defect classification, with timeout-based fallback to rule-based diagnosis.
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import requests
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from src.config import settings
from src.inference.infer import InferResult


class VLMDiagnosis(BaseModel):
    """Structured diagnosis returned by the VLM."""

    model_config = ConfigDict(strict=True)

    defect_type: str
    severity: Literal["low", "medium", "high", "critical"]
    confidence: float = Field(ge=0.0, le=1.0)
    requires_operator_intervention: bool
    description: str
    vlm_model_used: str
    latency_ms: float
    fallback_used: bool = False


def crop_anomaly_region(
    image_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding_px: int = 20,
) -> np.ndarray:
    """Crop and pad the anomalous region from an image.

    Args:
        image_bgr: Full BGR image.
        bbox: (x1, y1, x2, y2) bounding box.
        padding_px: Padding pixels to add around the bbox.

    Returns:
        Cropped BGR region.
    """
    h, w = image_bgr.shape[:2]
    x1 = max(0, bbox[0] - padding_px)
    y1 = max(0, bbox[1] - padding_px)
    x2 = min(w, bbox[2] + padding_px)
    y2 = min(h, bbox[3] + padding_px)
    return image_bgr[y1:y2, x1:x2]


def _encode_image_jpeg(image_bgr: np.ndarray) -> str:
    """Encode a BGR image to base64 JPEG string.

    Args:
        image_bgr: BGR image array.

    Returns:
        Base64-encoded JPEG string.
    """
    success, encoded = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise ValueError("Failed to encode image to JPEG")
    return base64.b64encode(encoded.tobytes()).decode("utf-8")


def _call_anthropic(
    rgb_b64: str,
    uv_b64: str | None,
    prompt: str,
    timeout_s: int,
) -> dict:
    """Call Anthropic Claude API for defect diagnosis.

    Args:
        rgb_b64: Base64-encoded RGB crop JPEG.
        uv_b64: Optional base64-encoded UV crop JPEG.
        prompt: System prompt for defect analysis.
        timeout_s: API timeout in seconds.

    Returns:
        Parsed JSON response dict.

    Raises:
        TimeoutError: If API call exceeds timeout.
        ValueError: If response cannot be parsed as JSON.
    """
    api_key = os.environ.get(settings.vlm.api_key_env)
    if not api_key:
        raise ValueError(f"Environment variable {settings.vlm.api_key_env} not set")

    content: list[dict] = [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": rgb_b64,
            },
        },
    ]
    if uv_b64:
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": uv_b64,
            },
        })

    content.append({"type": "text", "text": prompt})

    payload = {
        "model": settings.vlm.model,
        "max_tokens": settings.vlm.max_tokens,
        "messages": [{"role": "user", "content": content}],
    }

    response = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json=payload,
        timeout=timeout_s,
    )
    response.raise_for_status()
    resp_data = response.json()

    raw_text = resp_data["content"][0]["text"]
    # Strip markdown fences
    if "```json" in raw_text:
        raw_text = raw_text.split("```json")[1].split("```")[0].strip()
    elif "```" in raw_text:
        raw_text = raw_text.split("```")[1].split("```")[0].strip()

    return json.loads(raw_text)


def _fallback_diagnosis(anomaly_score: float) -> dict:
    """Generate rule-based fallback diagnosis when VLM is unavailable.

    Args:
        anomaly_score: Normalised anomaly score (0-1).

    Returns:
        Dict matching VLMDiagnosis structure.
    """
    severity = "critical" if anomaly_score > 0.8 else "high" if anomaly_score > 0.6 else "medium"
    return {
        "defect_type": "undetermined_vlm_timeout",
        "severity": severity,
        "confidence": round(anomaly_score, 4),
        "requires_operator_intervention": True,
        "description": f"Anomaly detected (score={anomaly_score:.3f}). Operator inspection required.",
    }


def call_vlm_api(
    rgb_crop: np.ndarray,
    uv_crop: np.ndarray | None = None,
    prompt: str | None = None,
) -> VLMDiagnosis:
    """Call the configured VLM API and parse the structured diagnosis.

    Falls back to rule-based diagnosis on timeout/error.
    Latency is measured and included in the result.

    Args:
        rgb_crop: RGB crop of the anomalous region.
        uv_crop: Optional UV crop of the same region.
        prompt: Override prompt (uses config default if None).

    Returns:
        Parsed VLMDiagnosis.
    """
    prompt = prompt or settings.vlm.defect_prompt
    timeout_s = settings.vlm.timeout_seconds
    rgb_b64 = _encode_image_jpeg(rgb_crop)
    uv_b64 = _encode_image_jpeg(uv_crop) if uv_crop is not None else None

    t0 = time.perf_counter()

    try:
        provider = settings.vlm.provider.lower()
        if provider == "anthropic":
            raw = _call_anthropic(rgb_b64, uv_b64, prompt, timeout_s)
        else:
            raise ValueError(f"Unsupported VLM provider: {provider}")

        latency = (time.perf_counter() - t0) * 1000.0
        diagnosis = VLMDiagnosis(
            **raw,
            vlm_model_used=settings.vlm.model,
            latency_ms=round(latency, 2),
            fallback_used=False,
        )
        logger.info("VLM diagnosis: {} (conf={}, {}ms)", diagnosis.defect_type, diagnosis.confidence, latency)
        return diagnosis

    except Exception:
        elapsed = (time.perf_counter() - t0) * 1000.0
        logger.exception("VLM call failed after {:.0f}ms — using fallback", elapsed)
        fallback_raw = _fallback_diagnosis(0.5)
        return VLMDiagnosis(
            **fallback_raw,
            vlm_model_used="fallback",
            latency_ms=round(elapsed, 2),
            fallback_used=True,
        )


def explain_anomaly(
    infer_result: InferResult,
    original_image_path: Path,
    uv_image_path: Path | None = None,
) -> VLMDiagnosis:
    """Full pipeline: crop anomaly region from original/UV, call VLM.

    Args:
        infer_result: The inference result containing bbox and score.
        original_image_path: Path to the original RGB image.
        uv_image_path: Optional path to the corresponding UV image.

    Returns:
        VLMDiagnosis with defect classification.
    """
    original_bgr = cv2.imread(str(original_image_path))
    if original_bgr is None:
        raise FileNotFoundError(f"Cannot load original image: {original_image_path}")

    if infer_result.bbox is not None:
        rgb_crop = crop_anomaly_region(original_bgr, infer_result.bbox)
    else:
        rgb_crop = original_bgr

    uv_crop = None
    if uv_image_path is not None:
        uv_bgr = cv2.imread(str(uv_image_path))
        if uv_bgr is not None and infer_result.bbox is not None:
            uv_crop = crop_anomaly_region(uv_bgr, infer_result.bbox)

    return call_vlm_api(rgb_crop, uv_crop)
