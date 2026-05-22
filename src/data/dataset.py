"""PyTorch Dataset and DataLoader factory for supervised defect classification.

Provides DefectDataset wrapping data/processed/ and get_loaders() for
train/val/holdout splits with appropriate transforms.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose

from src.config import settings
from src.data.augment import get_eval_transforms, get_train_transforms


class DefectDataset(Dataset):
    """Binary classification dataset: good (0) vs defective (1).

    Args:
        root_dir: Root of processed data (e.g. data/processed/).
        split: One of train, val, holdout.
        transform: Torchvision transform pipeline.
    """

    CLASS_MAP: dict[str, int] = {"good": 0, "defective": 1}
    EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".bmp"}

    def __init__(
        self,
        root_dir: Path | str,
        split: Literal["train", "val", "holdout"],
        transform: Compose | None = None,
    ) -> None:
        self.root = Path(root_dir) / split
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        for class_name, label in self.CLASS_MAP.items():
            class_dir = self.root / class_name
            if not class_dir.exists():
                continue
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in self.EXTENSIONS:
                    self.samples.append((img_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

    @property
    def class_counts(self) -> dict[str, int]:
        """Return per-class sample counts."""
        counts = {"good": 0, "defective": 0}
        for _, label in self.samples:
            if label == 0:
                counts["good"] += 1
            else:
                counts["defective"] += 1
        return counts


def get_loaders(
    processed_root: Path | str | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    image_size: tuple[int, int] | None = None,
) -> dict[str, DataLoader]:
    """Create DataLoaders for train, val, and holdout splits.

    Args:
        processed_root: Path to data/processed/. Uses config default if None.
        batch_size: Batch size. Uses config default if None.
        num_workers: DataLoader workers. Uses config default if None.
        image_size: Image size tuple (H, W). Uses config default if None.

    Returns:
        Dict with keys 'train', 'val', 'holdout' mapping to DataLoaders.
    """
    root = Path(processed_root) if processed_root else settings.paths.processed_root
    bs = batch_size or settings.anomalib.train_batch_size
    workers = num_workers or settings.anomalib.num_workers
    img_size = image_size or tuple(settings.anomalib.image_size)

    train_transforms = get_train_transforms(img_size)
    eval_transforms = get_eval_transforms(img_size)

    train_ds = DefectDataset(root, "train", transform=train_transforms)
    val_ds = DefectDataset(root, "val", transform=eval_transforms)
    holdout_ds = DefectDataset(root, "holdout", transform=eval_transforms)

    return {
        "train": DataLoader(
            train_ds, batch_size=bs, shuffle=True,
            num_workers=workers, pin_memory=True, drop_last=True,
        ),
        "val": DataLoader(
            val_ds, batch_size=bs, shuffle=False,
            num_workers=workers, pin_memory=True,
        ),
        "holdout": DataLoader(
            holdout_ds, batch_size=bs, shuffle=False,
            num_workers=workers, pin_memory=True,
        ),
    }
