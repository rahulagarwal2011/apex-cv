"""Dynamic threshold calibration for PatchCore anomaly scores.

Loads trained checkpoint, runs inference on validation set,
sweeps thresholds to maximise F1-Score, saves plots and threshold.json.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from anomalib.data import Folder
from anomalib.deploy import ExportType
from anomalib.engine import Engine
from anomalib.models import Patchcore
from loguru import logger
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    roc_curve,
)

from src.config import settings

matplotlib.use("Agg")


def calibrate_threshold(model_dir: Path = settings.paths.champion_dir) -> dict:
    """Sweep anomaly score thresholds to maximise F1-Score.

    Loads the trained checkpoint, runs predict on val/good and val/defective,
    sweeps thresholds from percentile 50-99, selects best F1.

    Args:
        model_dir: Path to the model directory (champion or challenger).

    Returns:
        Dict with calibration results including threshold, f1_score, auroc.

    Raises:
        RuntimeError: If calibration fails at any step.
    """
    logger.info("═══ Dynamic Threshold Calibration ═══")

    try:
        datamodule = Folder(
            name="automotive_trim",
            root=str(settings.paths.processed_root),
            normal_dir="val/good",
            abnormal_dir="val/defective",
            normal_test_dir="val/good",
            normal_split_ratio=0.0,
            extensions=[".jpg", ".jpeg", ".png"],
            image_size=list(settings.anomalib.image_size),
            train_batch_size=settings.anomalib.eval_batch_size,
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

        ckpt_dir = model_dir / "checkpoints"
        engine = Engine(
            task="classification",
            accelerator="auto",
            devices=1,
            default_root_dir=str(ckpt_dir),
            num_sanity_val_steps=0,
        )

        logger.info("Running predict on validation set...")
        predictions = engine.predict(model=model, datamodule=datamodule, ckpt_path=str(ckpt_dir / "last.ckpt"))

        good_scores: list[float] = []
        defective_scores: list[float] = []
        all_scores: list[float] = []
        all_labels: list[int] = []

        for batch in predictions:
            for i in range(batch.pred_score.shape[0]):
                score = float(batch.pred_score[i].cpu().item())
                label = int(batch.gt_label[i].cpu().item()) if batch.gt_label is not None else -1
                all_scores.append(score)
                all_labels.append(label)
                if label == 0:
                    good_scores.append(score)
                elif label == 1:
                    defective_scores.append(score)

        good_arr = np.array(good_scores)
        defective_arr = np.array(defective_scores)
        all_arr = np.array(all_scores)
        labels_arr = np.array(all_labels)

        logger.info("Good scores: mean={:.4f} std={:.4f} n={}", good_arr.mean(), good_arr.std(), len(good_arr))
        logger.info("Defective scores: mean={:.4f} std={:.4f} n={}", defective_arr.mean(), defective_arr.std(), len(defective_arr))

        # Sweep thresholds
        lo = float(np.percentile(all_arr, settings.threshold_calibration.sweep_percentile_min))
        hi = float(np.percentile(all_arr, settings.threshold_calibration.sweep_percentile_max))
        thresholds = np.linspace(lo, hi, settings.threshold_calibration.sweep_steps)

        best_threshold = thresholds[0]
        best_f1 = 0.0
        top3: list[tuple[float, float]] = []

        for thresh in thresholds:
            preds = (all_arr >= thresh).astype(int)
            f1 = f1_score(labels_arr, preds, average="binary", zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = float(thresh)
            top3.append((float(thresh), f1))

        top3.sort(key=lambda x: x[1], reverse=True)
        logger.info("Top-3 thresholds: {}", top3[:3])
        logger.info("Best threshold: {:.4f} (F1: {:.4f})", best_threshold, best_f1)

        # ROC-AUC
        fpr, tpr, _ = roc_curve(labels_arr, all_arr)
        roc_auc = auc(fpr, tpr)
        logger.info("AUROC: {:.4f}", roc_auc)

        # Plots
        reports_dir = Path("reports/training")
        reports_dir.mkdir(parents=True, exist_ok=True)

        # Confusion matrix
        final_preds = (all_arr >= best_threshold).astype(int)
        cm = confusion_matrix(labels_arr, final_preds)
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        ax.set(xticks=[0, 1], yticks=[0, 1],
               xticklabels=["Good", "Defective"],
               yticklabels=["Good", "Defective"],
               xlabel="Predicted", ylabel="True")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        plt.tight_layout()
        cm_path = reports_dir / "confusion_matrix.png"
        fig.savefig(cm_path, dpi=150)
        plt.close(fig)
        logger.info("Confusion matrix saved to {}", cm_path)

        # ROC curve
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(fpr, tpr, label=f"AUROC = {roc_auc:.4f}")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve")
        ax.legend()
        roc_path = reports_dir / "roc_curve.png"
        fig.savefig(roc_path, dpi=150)
        plt.close(fig)
        logger.info("ROC curve saved to {}", roc_path)

        # Score distribution
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(good_arr, bins=50, alpha=0.6, label="Good", color="green")
        ax.hist(defective_arr, bins=50, alpha=0.6, label="Defective", color="red")
        ax.axvline(best_threshold, color="orange", linestyle="--", label=f"Threshold={best_threshold:.4f}")
        ax.set(xlabel="Anomaly Score", ylabel="Frequency", title="Score Distribution")
        ax.legend()
        dist_path = reports_dir / "score_distribution.png"
        fig.savefig(dist_path, dpi=150)
        plt.close(fig)
        logger.info("Score distribution saved to {}", dist_path)

        # Write threshold.json
        threshold_data = {
            "threshold": round(best_threshold, 4),
            "f1_score": round(best_f1, 4),
            "auroc": round(roc_auc, 4),
            "good_scores_mean": round(float(good_arr.mean()), 4),
            "good_scores_std": round(float(good_arr.std()), 4),
            "defective_scores_mean": round(float(defective_arr.mean()), 4),
            "defective_scores_std": round(float(defective_arr.std()), 4),
            "calibration_date": datetime.now().isoformat(),
            "num_good_samples": len(good_arr),
            "num_defective_samples": len(defective_arr),
        }

        threshold_path = model_dir / "threshold.json"
        threshold_path.write_text(json.dumps(threshold_data, indent=2), encoding="utf-8")
        logger.success("Threshold saved to {}", threshold_path)

        if best_f1 < 0.95:
            logger.warning(
                "F1 ({:.4f}) < 0.95. Review data quality, UV preprocessing, or annotation consistency.",
                best_f1,
            )

        return threshold_data

    except Exception:
        logger.exception("Threshold calibration failed")
        raise RuntimeError("Threshold calibration failed") from None


def main() -> None:
    """CLI entry point for threshold calibration."""
    calibrate_threshold()


if __name__ == "__main__":
    main()
