"""PatchCore memory bank trainer using anomalib v2.2 API.

Constructs the coreset memory bank from 14-May-Reference (good) images
using Folder datamodule + PatchCore, then exports to OpenVINO IR.
Logs all metrics and params to MLflow.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
from anomalib.data import Folder
from anomalib.deploy import CompressionType, ExportType
from anomalib.engine import Engine
from anomalib.models import Patchcore
from loguru import logger

from src.config import settings


def build_datamodule() -> Folder:
    """Instantiate anomalib Folder datamodule for automotive trim data.

    Expects data/processed/ with train/good, val/good, val/defective.

    Returns:
        Configured Folder datamodule.
    """
    datamodule = Folder(
        name="automotive_trim",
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
        val_split_ratio=settings.anomalib.val_split_ratio,
        seed=42,
    )
    return datamodule


def build_model() -> Patchcore:
    """Instantiate PatchCore with frozen wide_resnet50_2 backbone.

    Layer2 extracts intermediate structural features; layer3 extracts
    higher-level semantic features. Coreset retains 10% of patches.

    Returns:
        Configured Patchcore model.
    """
    model = Patchcore(
        backbone=settings.anomalib.backbone,
        layers=settings.anomalib.layers,
        pre_trained=True,
        coreset_sampling_ratio=settings.anomalib.coreset_sampling_ratio,
        num_neighbors=settings.anomalib.num_neighbors,
        pre_processor=True,
        post_processor=True,
        evaluator=True,
        visualizer=True,
    )
    return model


def train_champion() -> Path:
    """Execute full PatchCore training pipeline for the Champion model.

    Steps:
        1. Build Folder datamodule.
        2. Instantiate PatchCore (memory bank construction, no backprop).
        3. Run engine.fit() → engine.test().
        4. Export to OpenVINO FP16 IR.
        5. Log metrics and params to MLflow.

    Returns:
        Path to the exported OpenVINO model directory.

    Raises:
        RuntimeError: If any training stage fails.
    """
    logger.info("═══ Starting APEX-V5 Champion Training ═══")

    try:
        datamodule = build_datamodule()
        model = build_model()

        checkpoint_dir = settings.paths.champion_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        engine = Engine(
            task="classification",
            max_epochs=1,
            accelerator="auto",
            devices=1,
            default_root_dir=str(checkpoint_dir),
            check_val_every_n_epoch=1,
            num_sanity_val_steps=0,
        )

        mlflow.set_experiment("apex-vision-patchcore")
        with mlflow.start_run(run_name="patchcore_champion"):
            mlflow.log_params({
                "backbone": settings.anomalib.backbone,
                "layers": settings.anomalib.layers,
                "coreset_sampling_ratio": settings.anomalib.coreset_sampling_ratio,
                "num_neighbors": settings.anomalib.num_neighbors,
                "image_size": list(settings.anomalib.image_size),
                "mode": "unsupervised_anomaly",
            })

            logger.info("Fitting PatchCore — constructing coreset memory bank...")
            engine.fit(model=model, datamodule=datamodule)

            logger.info("Testing on 15-May defective validation set...")
            test_results = engine.test(model=model, datamodule=datamodule)
            logger.info("Test results: {}", test_results)

            if test_results:
                for key, value in test_results[0].items():
                    mlflow.log_metric(key.replace("/", "_"), value)

            openvino_dir = settings.paths.champion_dir / "openvino"
            openvino_dir.mkdir(parents=True, exist_ok=True)

            logger.info("Exporting to OpenVINO FP16...")
            engine.export(
                model=model,
                export_type=ExportType.OPENVINO,
                export_root=str(openvino_dir),
                compression_type=CompressionType.FP16,
                input_size=list(settings.anomalib.image_size),
            )
            logger.success("OpenVINO model exported to: {}", openvino_dir)

            mlflow.log_artifact(str(openvino_dir))

        return openvino_dir

    except Exception:
        logger.exception("Champion training failed")
        raise RuntimeError("Champion training failed") from None


if __name__ == "__main__":
    train_champion()
