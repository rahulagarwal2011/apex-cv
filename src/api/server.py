"""FastAPI server for APEX-V5 real-time defect detection.

Endpoints:
    GET  /health                    — System health
    POST /infer                     — Single-frame inference
    GET  /mlops/review              — Edge cases awaiting human review
    POST /mlops/feedback            — Submit human QA label
    GET  /mlops/shadow_stats        — Champion vs Challenger comparison
    POST /mlops/promote_challenger  — Promote Challenger → Champion
    WS   /ws/infer                  — Real-time streaming inference
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from prometheus_fastapi_instrumentator import Instrumentator

from src.api.schemas import (
    FeedbackPayload,
    HealthResponse,
    InferResponse,
    PromoteResponse,
    ReviewItem,
    ReviewResponse,
    ShadowStatsResponse,
)
from src.config import settings
from src.inference.infer import InferResult, infer_single, load_threshold
from src.inference.explainer import explain_anomaly, VLMDiagnosis
from src.inference.consensus import is_borderline, get_consensus
from src.mlops.router import DualInferenceGateway
from src.mlops.promoter import promote as promoter_promote

# ─── Global state ───────────────────────────────────────────────────────────
start_time: float = time.time()
gateway: DualInferenceGateway | None = None
frames_processed: int = 0
alerts_today: int = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan context manager."""
    global gateway
    logger.info("═══ APEX-V5 Inference Server Starting ═══")
    gateway = DualInferenceGateway()
    logger.info("Gateway initialised. Champion active: {} / Challenger active: {}", True, gateway.challenger_active)
    yield
    logger.info("APEX-V5 server shutting down.")


app = FastAPI(
    title="APEX-V5 Automotive Trim Defect Detection",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.api.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

Instrumentator().instrument(app).expose(app, endpoint="/metrics")

# ─── Health ──────────────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """System health check endpoint."""
    return HealthResponse(
        status="ok",
        champion_model="v2.0.0",
        challenger_active=gateway.challenger_active if gateway else False,
        gpu_available=(os.system("nvidia-smi > /dev/null 2>&1") == 0),
        uptime_seconds=round(time.time() - start_time, 2),
        frames_processed=frames_processed,
        alerts_today=alerts_today,
    )

# ─── Single Inference ────────────────────────────────────────────────────────


@app.post("/infer", response_model=InferResponse)
async def infer(
    file: UploadFile = File(...),
    lot: str = Form(...),
    uv_file: UploadFile | None = None,
) -> InferResponse:
    """Single-frame inference with optional VLM diagnosis.

    Accepts a JPEG frame via multipart upload. Returns anomaly score,
    PASS/FAIL decision, and optional VLM explanation for defective parts.
    """
    global frames_processed, alerts_today

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame_bgr is None:
        return JSONResponse(status_code=400, content={"error": "Invalid image"})

    # Save frame to live dir for traceability
    live_dir = Path(settings.paths.live_dir)
    live_dir.mkdir(parents=True, exist_ok=True)
    frame_path = live_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{lot}.jpg"
    cv2.imwrite(str(frame_path), frame_bgr)

    # Run inference via gateway
    loop = asyncio.get_event_loop()
    result: InferResult = await loop.run_in_executor(
        None, gateway.process_frame, frame_bgr, frame_path.name, lot,
    )

    frames_processed += 1

    # VLM diagnosis for defectives (async, non-blocking)
    vlm_diag: dict | None = None
    consensus_data: dict | None = None

    # Multi-model consensus for borderline cases
    if is_borderline(result):
        try:
            consensus = await loop.run_in_executor(
                None, get_consensus, result, frame_path,
            )
            consensus_data = consensus.model_dump()
            result.is_defective = consensus.final_decision
        except Exception:
            logger.exception("Consensus failed for borderline frame {}", frame_path.name)

    if result.is_defective:
        alerts_today += 1
        uv_path: Path | None = None
        if uv_file:
            uv_contents = await uv_file.read()
            uv_nparr = np.frombuffer(uv_contents, np.uint8)
            uv_bgr = cv2.imdecode(uv_nparr, cv2.IMREAD_COLOR)
            if uv_bgr is not None:
                uv_path = live_dir / f"uv_{frame_path.name}"
                cv2.imwrite(str(uv_path), uv_bgr)

        try:
            diagnosis: VLMDiagnosis = await loop.run_in_executor(
                None, explain_anomaly, result, frame_path, uv_path,
            )
            vlm_diag = diagnosis.model_dump()
        except Exception:
            logger.exception("VLM diagnosis failed for frame {}", frame_path.name)

    bbox_list: list[int] | None = list(result.bbox) if result.bbox else None

    return InferResponse(
        filename=result.filename,
        lot=lot,
        is_defective=result.is_defective,
        anomaly_score=result.anomaly_score,
        threshold_used=result.threshold_used,
        confidence_margin_pct=result.confidence_margin_pct,
        is_edge_case=result.is_edge_case,
        bbox=bbox_list,
        inference_time_ms=result.inference_time_ms,
        model_type=result.model_type,
        timestamp=result.timestamp,
        vlm_diagnosis=vlm_diag,
    )

# ─── MLOps Endpoints ─────────────────────────────────────────────────────────


@app.get("/mlops/review", response_model=ReviewResponse)
async def get_review_items() -> ReviewResponse:
    """Return flagged edge-case images awaiting human review."""
    flagged_dir = settings.paths.live_dir / "flagged"
    if not flagged_dir.exists():
        return ReviewResponse(flagged_count=0, items=[])

    items: list[ReviewItem] = []
    for img_path in sorted(flagged_dir.iterdir())[:50]:
        if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            items.append(ReviewItem(
                frame_id=img_path.stem,
                champion_score=0.0,
                threshold=load_threshold(settings.paths.champion_dir),
                margin_pct=0.0,
                image_url=f"/static/flagged/{img_path.name}",
                flagged_at=datetime.fromtimestamp(img_path.stat().st_mtime).isoformat(),
            ))

    return ReviewResponse(flagged_count=len(items), items=items)


@app.post("/mlops/feedback")
async def submit_feedback(payload: FeedbackPayload) -> dict:
    """Submit human QA label for a flagged frame."""
    if gateway is None:
        return JSONResponse(status_code=503, content={"error": "Gateway not ready"})

    try:
        gateway._conn.execute(
            "UPDATE inference_log SET human_label = ? WHERE frame_id = ?",
            (payload.human_label, payload.frame_id),
        )
        gateway._conn.commit()
        logger.info("Feedback recorded: frame={} label={} by {}", payload.frame_id, payload.human_label, payload.reviewer_id)
        return {"status": "ok", "message": "Feedback recorded"}
    except Exception:
        logger.exception("Failed to record feedback")
        return JSONResponse(status_code=500, content={"error": "Failed to record feedback"})


@app.get("/mlops/shadow_stats", response_model=ShadowStatsResponse)
async def shadow_stats() -> ShadowStatsResponse:
    """Return Champion vs Challenger performance comparison."""
    if gateway is None:
        return ShadowStatsResponse(champion={}, challenger=None)
    stats = gateway.get_shadow_statistics()
    return ShadowStatsResponse(
        champion=stats.get("champion", {}),
        challenger=stats.get("challenger"),
    )


@app.post("/mlops/promote_challenger", response_model=PromoteResponse)
async def promote_challenger(force: bool = False) -> PromoteResponse:
    """Promote Challenger model to Champion."""
    try:
        await asyncio.get_event_loop().run_in_executor(None, promoter_promote, force)
        return PromoteResponse(success=True, message="Challenger promoted to Champion")
    except RuntimeError as e:
        return PromoteResponse(success=False, message=str(e))

# ─── WebSocket Streaming ─────────────────────────────────────────────────────


@app.websocket("/ws/infer")
async def websocket_infer(websocket: WebSocket) -> None:
    """Real-time streaming inference over WebSocket.

    Accepts JPEG bytes, returns JSON inference result per frame.
    Server-side rate-limiting enforces fps_limit from config.
    """
    await websocket.accept()
    logger.info("WebSocket client connected")

    min_frame_interval = 1.0 / settings.inference.fps_limit
    last_frame_time = 0.0

    try:
        while True:
            data = await websocket.receive_bytes()

            # Server-side rate limiting
            now = time.time()
            elapsed = now - last_frame_time
            if elapsed < min_frame_interval:
                await websocket.send_json({"throttled": True, "retry_after_ms": int((min_frame_interval - elapsed) * 1000)})
                continue
            last_frame_time = now

            nparr = np.frombuffer(data, np.uint8)
            frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame_bgr is None:
                await websocket.send_json({"error": "Invalid image"})
                continue

            loop = asyncio.get_event_loop()
            result: InferResult = await loop.run_in_executor(
                None, gateway.process_frame, frame_bgr, f"ws_{time.time()}", "live-stream",
            )

            await websocket.send_json({
                "frame_id": result.filename,
                "is_defective": result.is_defective,
                "anomaly_score": result.anomaly_score,
                "threshold_used": result.threshold_used,
                "bbox": list(result.bbox) if result.bbox else None,
                "inference_time_ms": result.inference_time_ms,
            })

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception:
        logger.exception("WebSocket error")


@app.get("/static/{folder:path}/{filename:path}")
async def static_files(folder: str, filename: str):
    """Serve static files (flagged images, heatmaps)."""
    from fastapi.responses import FileResponse
    base = settings.paths.live_dir if folder in {"flagged", "heatmaps"} else settings.paths.reports_root
    file_path = Path(base) / folder / filename
    if not file_path.exists():
        return JSONResponse(status_code=404, content={"error": "File not found"})
    return FileResponse(str(file_path))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.server:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=False,
    )
