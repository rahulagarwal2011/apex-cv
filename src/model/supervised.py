"""Supervised binary classifier: EfficientNet-B4 / MobileNetV3-Small.

Alternative to PatchCore when sufficient defective samples are available.
Uses CrossEntropy loss with early stopping on val F1.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import mlflow
import torch
import torch.nn as nn
from loguru import logger
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import models

from src.config import settings
from src.data.dataset import get_loaders


def build_supervised_model(backbone_name: str | None = None) -> nn.Module:
    """Build a binary classification model with pretrained backbone.

    Args:
        backbone_name: One of 'efficientnet_b4' or 'mobilenet_v3_small'.
                       Uses config default if None; falls back to CPU model if no GPU.

    Returns:
        Model moved to available device.
    """
    if backbone_name is None:
        has_gpu = torch.cuda.is_available()
        backbone_name = settings.supervised.backbone if has_gpu else settings.supervised.fallback_backbone

    if backbone_name == "efficientnet_b4":
        model = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, 2),
        )
    elif backbone_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, 2)
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device)


def train_supervised(output_dir: Path | None = None) -> dict:
    """Full supervised training loop with early stopping and MLflow logging.

    Args:
        output_dir: Directory to save checkpoints. Uses champion_dir if None.

    Returns:
        Dict with final metrics (best_f1, best_epoch, checkpoint_path).
    """
    cfg = settings.supervised
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    output_dir = output_dir or (settings.paths.champion_dir / "supervised")
    output_dir.mkdir(parents=True, exist_ok=True)

    loaders = get_loaders()
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    model = build_supervised_model()
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler(enabled=use_amp)

    best_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    top_checkpoints: list[tuple[float, Path]] = []

    mlflow.set_experiment("apex-vision-supervised")
    with mlflow.start_run(run_name=f"supervised_{cfg.backbone}"):
        mlflow.log_params({
            "backbone": cfg.backbone,
            "epochs": cfg.epochs,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "batch_size": settings.anomalib.train_batch_size,
            "device": str(device),
        })

        with Progress(
            SpinnerColumn(), *Progress.get_default_columns(), TimeElapsedColumn()
        ) as progress:
            task = progress.add_task("Training", total=cfg.epochs)

            for epoch in range(cfg.epochs):
                model.train()
                running_loss = 0.0
                correct = 0
                total = 0

                for images, labels in train_loader:
                    images, labels = images.to(device), labels.to(device)
                    optimizer.zero_grad()

                    with autocast(enabled=use_amp):
                        outputs = model(images)
                        loss = criterion(outputs, labels)

                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                    running_loss += loss.item() * images.size(0)
                    _, predicted = outputs.max(1)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()

                train_loss = running_loss / max(total, 1)
                train_acc = correct / max(total, 1)

                # Validation
                val_metrics = _evaluate(model, val_loader, criterion, device, use_amp)
                scheduler.step()

                mlflow.log_metrics({
                    "train_loss": train_loss,
                    "train_accuracy": train_acc,
                    "val_loss": val_metrics["loss"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_f1": val_metrics["f1"],
                    "val_precision": val_metrics["precision"],
                    "val_recall": val_metrics["recall"],
                    "lr": scheduler.get_last_lr()[0],
                }, step=epoch)

                progress.update(task, advance=1, description=(
                    f"Epoch {epoch+1}/{cfg.epochs} | "
                    f"loss={train_loss:.4f} | val_f1={val_metrics['f1']:.4f}"
                ))

                logger.info(
                    "Epoch {}/{}: train_loss={:.4f} val_f1={:.4f} val_recall={:.4f}",
                    epoch + 1, cfg.epochs, train_loss, val_metrics["f1"], val_metrics["recall"],
                )

                # Checkpoint top-3 by val F1
                if val_metrics["f1"] > 0:
                    ckpt_path = output_dir / f"epoch_{epoch+1:03d}_f1_{val_metrics['f1']:.4f}.pt"
                    torch.save({
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_f1": val_metrics["f1"],
                    }, ckpt_path)
                    top_checkpoints.append((val_metrics["f1"], ckpt_path))
                    top_checkpoints.sort(key=lambda x: x[0], reverse=True)
                    if len(top_checkpoints) > 3:
                        _, old_path = top_checkpoints.pop()
                        old_path.unlink(missing_ok=True)

                # Early stopping
                if val_metrics["f1"] > best_f1:
                    best_f1 = val_metrics["f1"]
                    best_epoch = epoch + 1
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= cfg.early_stop_patience:
                        logger.info("Early stopping at epoch {} (patience={})", epoch + 1, cfg.early_stop_patience)
                        break

        mlflow.log_metrics({"best_f1": best_f1, "best_epoch": best_epoch})

    # Save threshold.json for compatibility with inference pipeline
    threshold_data = {
        "threshold": 0.5,
        "f1_score": round(best_f1, 4),
        "model_type": "supervised",
        "backbone": cfg.backbone,
        "best_epoch": best_epoch,
    }
    threshold_path = output_dir / "threshold.json"
    threshold_path.write_text(json.dumps(threshold_data, indent=2), encoding="utf-8")

    result = {
        "best_f1": best_f1,
        "best_epoch": best_epoch,
        "checkpoint_path": str(top_checkpoints[0][1]) if top_checkpoints else None,
        "output_dir": str(output_dir),
    }
    logger.success("Training complete. Best F1={:.4f} at epoch {}", best_f1, best_epoch)
    return result


def _evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> dict:
    """Run evaluation pass and compute metrics."""
    model.eval()
    running_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with autocast(enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    total = len(all_labels)
    correct = sum(p == l for p, l in zip(all_preds, all_labels))

    return {
        "loss": running_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
        "f1": f1_score(all_labels, all_preds, zero_division=0),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall": recall_score(all_labels, all_preds, zero_division=0),
    }


if __name__ == "__main__":
    train_supervised()
