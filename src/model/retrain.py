"""Incremental Challenger retraining pipeline.

Runs asynchronously — never blocks Champion inference.
Rebuilds full PatchCore memory bank with updated data (including HITL feedback).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from anomalib.data import Folder
from anomalib.deploy import CompressionType, ExportType
from anomalib.engine import Engine
from anomalib.models import Patchcore
from loguru import logger

from src.config import settings
from src.model.evaluator import calibrate_threshold


def retrain_challenger() -> dict:
    """Rebuild Challenger PatchCore model with latest training data.

    Uses updated data/processed/ (including human-validated new samples).
    Compares F1 against Champion; logs promotion recommendation if margin met.

    Returns:
        Dict with champion vs challenger performance comparison.

    Raises:
        RuntimeError: If retraining fails.
    """
    logger.info("═══ Retraining Challenger Model ═══")

    try:
        datamodule = Folder(
            name="automotive_trim_challenger",
            root=str(settings.paths.processed_root),
            normal_dir="train/good",
            abnormal_dir="val/defective",
            normal_test_dir="val/good",
            normal_split_ratio=0.0,
            extensions=[".jpg", ".jpeg", ".png"],
            image_size=list(settings.anomalib.image_size),
            train_batch_size=settings.anomalib.train_batch_size,
            eval_batch_size=settings.anomalib.eval_batch_size,
            num_workers=settings.anomalib.num_workers,
            task="classification",
            test_split_mode="from_dir",
            val_split_mode="same_as_test",
            seed=42,
        )

        model = Patchcore(
            backbone=settings.anomalib.backbone,
            layers=settings.anomalib.layers,
            pre_trained=True,
            coreset_sampling_ratio=settings.anomalib.coreset_sampling_ratio,
            num_neighbors=settings.anomalib.num_neighbors,
        )

        challenger_ckpt_dir = settings.paths.challenger_dir / "checkpoints"
        challenger_ckpt_dir.mkdir(parents=True, exist_ok=True)

        engine = Engine(
            task="classification",
            max_epochs=1,
            accelerator="auto",
            devices=1,
            default_root_dir=str(challenger_ckpt_dir),
            check_val_every_n_epoch=1,
            num_sanity_val_steps=0,
        )

        logger.info("Fitting Challenger PatchCore...")
        engine.fit(model=model, datamodule=datamodule)

        logger.info("Testing Challenger...")
        test_results = engine.test(model=model, datamodule=datamodule)
        logger.info("Challenger test results: {}", test_results)

        # Export to OpenVINO
        challenger_ov_dir = settings.paths.challenger_dir / "openvino"
        challenger_ov_dir.mkdir(parents=True, exist_ok=True)
        engine.export(
            model=model,
            export_type=ExportType.OPENVINO,
            export_root=str(challenger_ov_dir),
            compression_type=CompressionType.FP16,
            input_size=list(settings.anomalib.image_size),
        )
        logger.success("Challenger OpenVINO model exported to {}", challenger_ov_dir)

        # Calibrate Challenger threshold
        challenger_threshold = calibrate_threshold(settings.paths.challenger_dir)

        # Load Champion threshold for comparison
        champion_threshold_path = settings.paths.champion_dir / "threshold.json"
        champion_f1 = 0.0
        if champion_threshold_path.exists():
            champion_data = json.loads(champion_threshold_path.read_text(encoding="utf-8"))
            champion_f1 = champion_data.get("f1_score", 0.0)

        challenger_f1 = challenger_threshold.get("f1_score", 0.0)
        f1_delta = challenger_f1 - champion_f1

        comparison = {
            "champion_f1": champion_f1,
            "challenger_f1": challenger_f1,
            "f1_delta": round(f1_delta, 4),
            "promotion_ready": f1_delta >= settings.mlops.champion_promotion_f1_delta,
            "calibration_date": datetime.now().isoformat(),
        }

        if comparison["promotion_ready"]:
            logger.success(
                "Challenger F1 ({:.4f}) exceeds Champion ({:.4f}) by {:.4f}. "
                "Ready for promotion! Run: python -m src.mlops.promoter promote",
                challenger_f1, champion_f1, f1_delta,
            )
        else:
            logger.info(
                "Challenger F1 ({:.4f}) vs Champion ({:.4f}). Delta {:.4f} < {}. Not ready.",
                challenger_f1, champion_f1, f1_delta, settings.mlops.champion_promotion_f1_delta,
            )

        return comparison

    except Exception:
        logger.exception("Challenger retraining failed")
        raise RuntimeError("Challenger retraining failed") from None
