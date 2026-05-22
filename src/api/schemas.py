"""Pydantic v2 API schemas for request/response validation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Response from GET /health."""

    model_config = ConfigDict(strict=True)

    status: str
    champion_model: str
    challenger_active: bool
    gpu_available: bool
    uptime_seconds: float
    frames_processed: int = 0
    alerts_today: int = 0


class InferResponse(BaseModel):
    """Response from POST /infer."""

    model_config = ConfigDict(strict=True)

    filename: str
    lot: str
    is_defective: bool
    anomaly_score: float = Field(ge=0.0, le=1.0)
    threshold_used: float
    confidence_margin_pct: float
    is_edge_case: bool
    bbox: list[int] | None = None
    inference_time_ms: float
    model_type: str
    timestamp: str
    vlm_diagnosis: dict | None = None


class FeedbackPayload(BaseModel):
    """Payload for POST /mlops/feedback."""

    model_config = ConfigDict(strict=True)

    frame_id: str
    human_label: Literal[0, 1]
    reviewer_id: str = "anonymous"
    notes: str = ""


class ReviewItem(BaseModel):
    """Single flagged item for human review."""

    model_config = ConfigDict(strict=True)

    frame_id: str
    champion_score: float
    threshold: float
    margin_pct: float
    image_url: str
    flagged_at: str


class ReviewResponse(BaseModel):
    """Response from GET /mlops/review."""

    model_config = ConfigDict(strict=True)

    flagged_count: int
    items: list[ReviewItem]


class ShadowStatsResponse(BaseModel):
    """Response from GET /mlops/shadow_stats."""

    model_config = ConfigDict(strict=True)

    champion: dict
    challenger: dict | None


class PromoteResponse(BaseModel):
    """Response from POST /mlops/promote_challenger."""

    model_config = ConfigDict(strict=True)

    success: bool
    message: str
    champion_f1: float | None = None
    challenger_f1: float | None = None
