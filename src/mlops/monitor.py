"""Automated performance monitoring and retraining scheduler.

Runs as a background loop (or standalone daemon) that monitors Champion
inference performance and triggers Challenger retraining when recall drops.
"""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import schedule
from loguru import logger
from sklearn.metrics import f1_score, recall_score

from src.config import settings


class PerformanceMonitor:
    """Monitors Champion inference quality and triggers retraining."""

    def __init__(self) -> None:
        self._db_path = settings.mlops.sqlite_db_path
        self._interval = settings.mlops.auto_retrain_interval_frames
        self._recall_floor = settings.mlops.recall_floor
        self._last_check_id: int = 0
        self._quality_log_path = Path("reports/training/quality_tracker.jsonl")
        self._quality_log_path.parent.mkdir(parents=True, exist_ok=True)

    def check_performance(self) -> dict | None:
        """Query recent human-labelled inferences and compute recall.

        Returns:
            Performance snapshot dict if enough data, else None.
        """
        try:
            conn = sqlite3.connect(str(self._db_path))
            cursor = conn.execute(
                """SELECT id, champion_decision, human_label
                   FROM inference_log
                   WHERE human_label IS NOT NULL AND id > ?
                   ORDER BY id
                   LIMIT ?""",
                (self._last_check_id, self._interval),
            )
            rows = cursor.fetchall()
            conn.close()
        except Exception:
            logger.exception("Failed to query inference_log")
            return None

        if len(rows) < self._interval:
            logger.debug(
                "Not enough labelled frames for check ({}/{})",
                len(rows), self._interval,
            )
            return None

        self._last_check_id = rows[-1][0]
        preds = [r[1] for r in rows]
        labels = [r[2] for r in rows]

        recall = recall_score(labels, preds, zero_division=0)
        f1 = f1_score(labels, preds, zero_division=0)

        snapshot = {
            "timestamp": datetime.now().isoformat(),
            "frames_evaluated": len(rows),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "recall_floor": self._recall_floor,
            "retrain_triggered": recall < self._recall_floor,
        }

        # Append to quality tracker
        with self._quality_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(snapshot) + "\n")

        logger.info(
            "Performance check: recall={:.4f} f1={:.4f} (floor={})",
            recall, f1, self._recall_floor,
        )

        if recall < self._recall_floor:
            logger.warning(
                "Recall ({:.4f}) below floor ({:.4f}) — triggering Challenger retraining",
                recall, self._recall_floor,
            )
            self._trigger_retrain(snapshot)

        return snapshot

    def _trigger_retrain(self, snapshot: dict) -> None:
        """Trigger Challenger retraining via the retrain module.

        Args:
            snapshot: Performance snapshot that triggered the retrain.
        """
        try:
            from src.model.retrain import retrain_challenger
            result = retrain_challenger()
            logger.info("Retrain result: {}", result)

            # Write auto-improve signal
            improve_path = Path("reports/training/auto_improve.json")
            improve_path.write_text(
                json.dumps({
                    "trigger": snapshot,
                    "retrain_result": result,
                    "timestamp": datetime.now().isoformat(),
                }, indent=2),
                encoding="utf-8",
            )
        except Exception:
            logger.exception("Auto-retrain failed")

    def _send_webhook(self, message: str) -> None:
        """Send alert via configured webhook URL."""
        webhook_url = settings.mlops.webhook_url
        if not webhook_url:
            return

        try:
            import httpx
            payload = {"text": message}
            response = httpx.post(webhook_url, json=payload, timeout=10)
            logger.debug("Webhook response: {}", response.status_code)
        except Exception:
            logger.exception("Webhook POST failed")


def run_monitor_daemon(interval_seconds: int = 60) -> None:
    """Run the performance monitor as a scheduled background loop.

    Args:
        interval_seconds: How often to check (default 60s).
    """
    monitor = PerformanceMonitor()

    schedule.every(interval_seconds).seconds.do(monitor.check_performance)
    logger.info("Performance monitor started (checking every {}s)", interval_seconds)

    try:
        while True:
            schedule.run_pending()
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Monitor stopped")


if __name__ == "__main__":
    run_monitor_daemon()
