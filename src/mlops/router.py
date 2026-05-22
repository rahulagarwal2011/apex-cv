"""Champion-Challenger shadow deployment router with SQLite logging.

DualInferenceGateway runs Champion synchronously for real-time PLC actuation,
then asynchronously evaluates Challenger for shadow comparison.
"""

from __future__ import annotations

import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from loguru import logger

from src.config import settings
from src.inference.infer import InferResult, get_inferencer, infer_single, load_threshold


class DualInferenceGateway:
    """Manages Champion + Challenger dual-inference lifecycle.

    Champion inference is synchronous and drives the PLC actuator.
    Challenger runs asynchronously in a background thread - never blocks Champion.
    """

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._champion_inferencer = None
        self._champion_model_type: str = "unknown"
        self._champion_threshold: float = 0.5

        self._challenger_inferencer = None
        self._challenger_model_type: str | None = None
        self._challenger_threshold: float | None = None
        self.challenger_active: bool = False

        self._init_db()
        self._load_champion()
        self._load_challenger()

    def _init_db(self) -> None:
        """Create SQLite database and tables if they don't exist."""
        db_path = Path(settings.mlops.sqlite_db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS inference_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                frame_id TEXT NOT NULL,
                lot TEXT,
                champion_score REAL,
                challenger_score REAL,
                champion_decision INTEGER,
                challenger_decision INTEGER,
                champion_latency_ms REAL,
                challenger_latency_ms REAL,
                human_label INTEGER,
                flagged_for_review INTEGER DEFAULT 0,
                vlm_diagnosis TEXT
            )
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS model_registry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                version TEXT NOT NULL,
                f1_score REAL,
                auroc REAL,
                threshold REAL,
                registered_at TEXT,
                promoted_at TEXT
            )
        """)
        self._conn.commit()
        logger.info("MLOps SQLite database initialised at {}", db_path)

    def _load_champion(self) -> None:
        """Load Champion inferencer and threshold."""
        champion_dir = settings.paths.champion_dir
        try:
            self._champion_inferencer, self._champion_model_type = get_inferencer(champion_dir)
            self._champion_threshold = load_threshold(champion_dir)
            logger.info("Champion loaded: {} (threshold={})", self._champion_model_type, self._champion_threshold)
        except Exception:
            logger.exception("Failed to load Champion inferencer")

    def _load_challenger(self) -> None:
        """Attempt to load Challenger inferencer."""
        challenger_dir = settings.paths.challenger_dir
        try:
            self._challenger_inferencer, self._challenger_model_type = get_inferencer(challenger_dir)
            self._challenger_threshold = load_threshold(challenger_dir)
            self.challenger_active = True
            logger.info("Challenger loaded: {} (threshold={})", self._challenger_model_type, self._challenger_threshold)
        except Exception:
            logger.warning("No Challenger model loaded — running Champion only")

    def _trigger_plc(self, result: InferResult) -> None:
        """Log PASS/FAIL event, write alert to JSONL, and send webhook.

        Args:
            result: The inference result to act on.
        """
        alerts_path = Path(settings.mlops.alerts_jsonl_path)
        alerts_path.parent.mkdir(parents=True, exist_ok=True)
        with alerts_path.open("a", encoding="utf-8") as fh:
            fh.write(result.model_dump_json() + "\n")

        if result.is_defective:
            logger.warning("PLC ALERT: DEFECTIVE — {} (conf={:.4f})", result.filename, result.anomaly_score)
            self._send_webhook_alert(result)

    def _send_webhook_alert(self, result: InferResult) -> None:
        """POST defect alert to configured webhook (Slack/Teams).

        Args:
            result: The defective inference result.
        """
        webhook_url = settings.mlops.webhook_url
        if not webhook_url:
            return

        try:
            import httpx
            payload = {
                "text": (
                    f"🔴 DEFECT DETECTED — {result.filename}\n"
                    f"Lot: {result.lot} | Score: {result.anomaly_score:.4f} | "
                    f"Threshold: {result.threshold_used:.4f}"
                ),
            }
            httpx.post(webhook_url, json=payload, timeout=5)
        except Exception:
            logger.debug("Webhook alert failed (non-critical)")

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_id: str,
        lot: str,
    ) -> InferResult:
        """Run full inference pipeline for a single frame.

        Steps:
            1. Champion inference (synchronous) → immediate PLC trigger.
            2. Challenger inference (async, background).
            3. Log both results to SQLite.
            4. Flag edge cases for HITL review.

        Args:
            frame_bgr: BGR frame from camera.
            frame_id: Unique frame identifier.
            lot: Lot/batch identifier.

        Returns:
            Champion InferResult (this drives the PLC actuator).
        """
        # Champion inference (synchronous)
        from src.inference.infer import InferResult as IR

        if self._champion_inferencer is None:
            raise RuntimeError("Champion inferencer not loaded — cannot process frame")

        t0 = time.perf_counter()
        champion_result = self._champion_inferencer.predict(image=frame_bgr)
        champ_elapsed = (time.perf_counter() - t0) * 1000.0

        champ_score = float(champion_result.pred_score)
        champ_defective = champ_score >= self._champion_threshold

        champ_infer_result = IR(
            filename=frame_id,
            lot=lot,
            is_defective=champ_defective,
            anomaly_score=round(champ_score, 4),
            threshold_used=self._champion_threshold,
            confidence_margin_pct=abs(champ_score - self._champion_threshold) / max(self._champion_threshold, 1e-8) * 100.0,
            is_edge_case=False,
            inference_time_ms=round(champ_elapsed, 2),
            model_type=self._champion_model_type,
            timestamp=datetime.now().isoformat(),
        )

        # PLC trigger (always based on Champion)
        self._trigger_plc(champ_infer_result)

        # Edge case detection
        margin_pct = champ_infer_result.confidence_margin_pct
        is_edge = margin_pct <= settings.mlops.active_learning_margin_pct * 100.0
        champ_infer_result.is_edge_case = is_edge

        # Challenger async
        chall_score: float | None = None
        chall_defective: int | None = None
        chall_elapsed: float | None = None

        if self.challenger_active and self._challenger_inferencer is not None:
            def _run_challenger():
                tc = time.perf_counter()
                result = self._challenger_inferencer.predict(image=frame_bgr)
                te = (time.perf_counter() - tc) * 1000.0
                score = float(result.pred_score)
                return score, 1 if score >= (self._challenger_threshold or 0.5) else 0, te

            future = self._executor.submit(_run_challenger)
            try:
                chall_score, chall_defective, chall_elapsed = future.result(timeout=5.0)
            except Exception:
                logger.exception("Challenger inference failed for frame {}", frame_id)

        # Log to SQLite
        self._log_inference(
            frame_id=frame_id,
            lot=lot,
            champ_score=champ_score,
            chall_score=chall_score,
            champ_decision=1 if champ_defective else 0,
            chall_decision=chall_defective,
            champ_latency=champ_elapsed,
            chall_latency=chall_elapsed,
            flagged=1 if is_edge else 0,
        )

        return champ_infer_result

    def _log_inference(
        self,
        frame_id: str,
        lot: str,
        champ_score: float,
        chall_score: float | None,
        champ_decision: int,
        chall_decision: int | None,
        champ_latency: float,
        chall_latency: float | None,
        flagged: int = 0,
    ) -> None:
        """Insert inference record into SQLite.

        Args:
            frame_id: Unique frame identifier.
            lot: Lot/batch.
            champ_score: Champion anomaly score.
            chall_score: Optional Challenger anomaly score.
            champ_decision: 1 = defective, 0 = pass.
            chall_decision: Optional Challenger decision.
            champ_latency: Champion inference latency in ms.
            chall_latency: Optional Challenger latency in ms.
            flagged: 1 if flagged for review.
        """
        self._conn.execute(
            """INSERT INTO inference_log
               (timestamp, frame_id, lot, champion_score, challenger_score,
                champion_decision, challenger_decision, champion_latency_ms,
                challenger_latency_ms, flagged_for_review)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now().isoformat(),
                frame_id,
                lot,
                champ_score,
                chall_score,
                champ_decision,
                chall_decision,
                champ_latency,
                chall_latency,
                flagged,
            ),
        )
        self._conn.commit()

    def get_shadow_statistics(self) -> dict:
        """Compute Champion vs Challenger performance statistics.

        Queries SQLite for frames with human labels and computes
        per-model F1-Score, precision, recall.

        Returns:
            Dict with champion and challenger metrics.
        """
        from sklearn.metrics import f1_score, precision_score, recall_score

        cursor = self._conn.execute(
            """SELECT champion_decision, challenger_decision, human_label
               FROM inference_log
               WHERE human_label IS NOT NULL
               LIMIT ?""",
            (settings.mlops.shadow_eval_window_frames,),
        )
        rows = cursor.fetchall()

        if not rows:
            return {"champion": {}, "challenger": {}, "message": "No human-labelled data yet"}

        human_labels = [r[2] for r in rows]

        champ_preds = [r[0] for r in rows]
        champ_f1 = f1_score(human_labels, champ_preds, zero_division=0)
        champ_prec = precision_score(human_labels, champ_preds, zero_division=0)
        champ_rec = recall_score(human_labels, champ_preds, zero_division=0)

        chall_preds = [r[1] if r[1] is not None else r[0] for r in rows]
        chall_f1 = f1_score(human_labels, chall_preds, zero_division=0)
        chall_prec = precision_score(human_labels, chall_preds, zero_division=0)
        chall_rec = recall_score(human_labels, chall_preds, zero_division=0)

        return {
            "champion": {
                "f1": round(champ_f1, 4),
                "precision": round(champ_prec, 4),
                "recall": round(champ_rec, 4),
                "n_samples": len(rows),
            },
            "challenger": {
                "f1": round(chall_f1, 4) if self.challenger_active else None,
                "precision": round(chall_prec, 4) if self.challenger_active else None,
                "recall": round(chall_rec, 4) if self.challenger_active else None,
                "n_samples": len(rows),
            },
        }

    def reload_signal_check(self) -> bool:
        """Check for model reload sentinel file.

        Returns:
            True if reload signal was found.
        """
        signal_path = Path("models/.reload_signal")
        if signal_path.exists():
            signal_path.unlink()
            logger.info("Reload signal detected — reloading inferencers")
            self._load_champion()
            self._load_challenger()
            return True
        return False
