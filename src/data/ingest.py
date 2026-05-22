"""Data ingestion pipeline: MD5 deduplication, filename normalisation,
lot-stratified 80/20 train/val split, and manifest generation.

CLI modes:
    --audit   Walk the raw data directories, compute checksums, print audit table.
    --process Read audit.json, dedup, normalise filenames, split, copy to processed/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from loguru import logger
from rich.console import Console
from rich.table import Table
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import settings

console = Console()
SUPPORTED_EXTS: set[str] = {".jpg", ".jpeg", ".png", ".bmp"}


def _md5_file(path: Path) -> str:
    """Compute MD5 hex digest of a file.

    Args:
        path: Path to the file.

    Returns:
        32-character hex MD5 digest.
    """
    hasher = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _image_dims(path: Path) -> tuple[int, int]:
    """Get (width, height) of an image without loading fully.

    Args:
        path: Path to the image file.

    Returns:
        Tuple of (width, height).
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return (0, 0)
    return (img.shape[1], img.shape[0])


def _normalise_name(name: str) -> str:
    """Strip parenthetical suffixes like '1 (1).jpg' → '1'.

    Args:
        name: Original filename.

    Returns:
        Normalised stem (no extension).
    """
    stem = Path(name).stem
    return stem.split("(")[0].strip().lower()


def _extract_seq(name: str) -> int:
    """Extract leading numeric sequence from filename.

    Args:
        name: Original filename.

    Returns:
        Integer sequence number, or 0 if not parseable.
    """
    stem = Path(name).stem
    num_part = stem.split("(")[0].strip()
    try:
        return int(num_part)
    except ValueError:
        return 0


def _class_from_dir(path: Path) -> str:
    """Determine if a path belongs to reference (good) or defective set.

    Args:
        path: Path to an image file.

    Returns:
        "good" or "defective".
    """
    ref = settings.paths.reference_dir.resolve()
    defect = settings.paths.defective_dir.resolve()
    resolved = path.resolve()
    if ref in resolved.parents:
        return "good"
    if defect in resolved.parents:
        return "defective"
    logger.warning("Could not classify path: {}", path)
    return "unknown"


def audit() -> list[dict]:
    """Walk raw data directories, compute MD5 checksums, print audit summary.

    Returns:
        List of record dicts for each image found.
    """
    records: list[dict] = []
    seen_md5: dict[str, list[dict]] = defaultdict(list)
    seen_names: dict[str, list[dict]] = defaultdict(list)

    root_map = {
        "reference_dir": settings.paths.reference_dir,
        "defective_dir": settings.paths.defective_dir,
    }

    for key, root in root_map.items():
        if not root.exists():
            logger.warning("Directory not found: {}", root)
            continue
        for img_path in root.rglob("*"):
            if img_path.suffix.lower() not in SUPPORTED_EXTS:
                continue
            h = _md5_file(img_path)
            w, h_dims = _image_dims(img_path)
            lot = img_path.parent.name
            seq = _extract_seq(img_path.name)
            norm = _normalise_name(img_path.name)

            record: dict = {
                "original_path": str(img_path.resolve()),
                "lot": lot,
                "sequence": seq,
                "filename": img_path.name,
                "normalised_name": norm,
                "md5": h,
                "class": _class_from_dir(img_path),
                "width": w,
                "height": h_dims,
                "is_duplicate": False,
                "duplicate_of": None,
            }
            records.append(record)
            seen_md5[h].append(record)
            seen_names[(lot, norm)].append(record)

    # Flag MD5 duplicates
    for h, group in seen_md5.items():
        if len(group) > 1:
            # sort by filename to keep the first one
            group.sort(key=lambda r: r["filename"])
            keeper = group[0]
            for rec in group[1:]:
                rec["is_duplicate"] = True
                rec["duplicate_of"] = keeper["original_path"]

    # Flag name-based duplicates within same lot (different files, same normalised name)
    for (lot, norm), group in seen_names.items():
        if len(group) > 1:
            group.sort(key=lambda r: r["filename"])
            keeper = group[0]
            for rec in group[1:]:
                if not rec["is_duplicate"]:
                    rec["is_duplicate"] = True
                    rec["duplicate_of"] = keeper["original_path"]

    unique = [r for r in records if not r["is_duplicate"]]

    # Build per-lot stats
    lots: dict[str, dict] = {}
    for r in records:
        lot = r["lot"]
        if lot not in lots:
            lots[lot] = {"total": 0, "unique": 0, "dups": 0, "widths": [], "heights": []}
        lots[lot]["total"] += 1
        if r["is_duplicate"]:
            lots[lot]["dups"] += 1
        else:
            lots[lot]["unique"] += 1
            lots[lot]["widths"].append(r["width"])
            lots[lot]["heights"].append(r["height"])

    table = Table(title="Data Audit Summary")
    table.add_column("Lot", style="cyan")
    table.add_column("Total", justify="right")
    table.add_column("Unique (MD5)", justify="right")
    table.add_column("Duplicates", justify="right")
    table.add_column("Avg Resolution", style="green")

    for lot_name in sorted(lots.keys()):
        info = lots[lot_name]
        avg_w = int(np.mean(info["widths"])) if info["widths"] else 0
        avg_h = int(np.mean(info["heights"])) if info["heights"] else 0
        table.add_row(
            lot_name,
            str(info["total"]),
            str(info["unique"]),
            str(info["dups"]),
            f"{avg_w}×{avg_h}",
        )

    console.print(table)

    report: dict = {
        "total_images": len(records),
        "unique_images": len(unique),
        "duplicates": len(records) - len(unique),
        "lots_found": sorted(set(r["lot"] for r in records)),
        "records": records,
    }

    out_path = Path("reports/training/audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    logger.info("Audit report saved to {}", out_path.resolve())
    return records


def process() -> None:
    """Run full ingest: dedup, normalise filenames, stratified split, copy processed."""
    records = audit()
    unique = [r for r in records if not r["is_duplicate"]]
    processed_root = settings.paths.processed_root
    processed_root.mkdir(parents=True, exist_ok=True)

    # Separate good and defective
    good_records = [r for r in unique if r["class"] == "good"]
    defective_records = [r for r in unique if r["class"] == "defective"]

    logger.info("Good (reference) unique images: {}", len(good_records))
    logger.info("Defective unique images: {}", len(defective_records))

    # Lot-stratified 80/10/10 split for good images (train/val/holdout)
    good_df = pd.DataFrame(good_records)
    lots = good_df["lot"].values

    # First split: 80% train, 20% temp (val + holdout)
    sss1 = StratifiedShuffleSplit(n_splits=1, train_size=0.8, test_size=0.2, random_state=42)
    for train_idx, temp_idx in sss1.split(good_df, lots):
        train_good = good_df.iloc[train_idx]
        temp_good = good_df.iloc[temp_idx]
        break

    # Second split: 50/50 of the 20% → 10% val, 10% holdout
    temp_lots = temp_good["lot"].values
    sss2 = StratifiedShuffleSplit(n_splits=1, train_size=0.5, test_size=0.5, random_state=42)
    for val_idx, holdout_idx in sss2.split(temp_good, temp_lots):
        val_good = temp_good.iloc[val_idx]
        holdout_good = temp_good.iloc[holdout_idx]
        break

    train_good_list = train_good.to_dict("records")
    val_good_list = val_good.to_dict("records")
    holdout_good_list = holdout_good.to_dict("records")

    logger.info(
        "Train/good: {}, Val/good: {}, Holdout/good: {}",
        len(train_good_list), len(val_good_list), len(holdout_good_list),
    )

    # Split defective images: 50% val, 50% holdout
    defective_df = pd.DataFrame(defective_records)
    defective_lots = defective_df["lot"].values
    sss3 = StratifiedShuffleSplit(n_splits=1, train_size=0.5, test_size=0.5, random_state=42)
    for val_def_idx, holdout_def_idx in sss3.split(defective_df, defective_lots):
        val_defective = defective_df.iloc[val_def_idx].to_dict("records")
        holdout_defective = defective_df.iloc[holdout_def_idx].to_dict("records")
        break

    logger.info(
        "Val/defective: {}, Holdout/defective: {}",
        len(val_defective), len(holdout_defective),
    )

    # Copy good train images
    for r in train_good_list:
        src = Path(r["original_path"])
        seq = int(r["sequence"])
        norm_name = f"{r['lot']}_{seq:04d}.jpg"
        dest = processed_root / "train" / "good" / norm_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        _copy_image(src, dest)
        r["processed_path"] = str(dest)

    # Copy good val images
    for r in val_good_list:
        src = Path(r["original_path"])
        seq = int(r["sequence"])
        norm_name = f"{r['lot']}_{seq:04d}.jpg"
        dest = processed_root / "val" / "good" / norm_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        _copy_image(src, dest)
        r["processed_path"] = str(dest)

    # Copy good holdout images
    for r in holdout_good_list:
        src = Path(r["original_path"])
        seq = int(r["sequence"])
        norm_name = f"{r['lot']}_{seq:04d}.jpg"
        dest = processed_root / "holdout" / "good" / norm_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        _copy_image(src, dest)
        r["processed_path"] = str(dest)

    # Copy defective images to val/defective
    for r in val_defective:
        src = Path(r["original_path"])
        seq = int(r["sequence"])
        norm_name = f"defective_{r['lot']}_{seq:04d}.jpg"
        dest = processed_root / "val" / "defective" / norm_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        _copy_image(src, dest)
        r["processed_path"] = str(dest)
        r["split"] = "val"

    # Copy defective images to holdout/defective
    for r in holdout_defective:
        src = Path(r["original_path"])
        seq = int(r["sequence"])
        norm_name = f"defective_{r['lot']}_{seq:04d}.jpg"
        dest = processed_root / "holdout" / "defective" / norm_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        _copy_image(src, dest)
        r["processed_path"] = str(dest)
        r["split"] = "holdout"

    for r in train_good_list:
        r["split"] = "train"
        r["label"] = "good"
    for r in val_good_list:
        r["split"] = "val"
        r["label"] = "good"
    for r in holdout_good_list:
        r["split"] = "holdout"
        r["label"] = "good"
    for r in val_defective:
        r["split"] = "val"
        r["label"] = "defective"
    for r in holdout_defective:
        r["split"] = "holdout"
        r["label"] = "defective"

    all_processed = train_good_list + val_good_list + holdout_good_list + val_defective + holdout_defective
    manifest_rows = []
    for r in all_processed:
        manifest_rows.append({
            "original_path": r["original_path"],
            "processed_path": r.get("processed_path", ""),
            "lot": r["lot"],
            "split": r["split"],
            "label": r["label"],
            "md5": r["md5"],
        })

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = processed_root / "manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    logger.info("Manifest saved to {}", manifest_path)

    summary_table = Table(title="Processed Data Summary")
    summary_table.add_column("Split/Label", style="cyan")
    summary_table.add_column("Count", justify="right")
    for (split, label), count in manifest_df.groupby(["split", "label"]).size().items():
        summary_table.add_row(f"{split}/{label}", str(count))
    console.print(summary_table)


def _copy_image(src: Path, dest: Path) -> None:
    """Copy and re-encode image as JPEG quality=95 to strip EXIF and normalise.

    Args:
        src: Source image path.
        dest: Destination image path.
    """
    img = cv2.imread(str(src))
    if img is None:
        logger.error("Failed to read image: {}", src)
        return
    cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    logger.debug("Copied {} → {}", src.name, dest)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="APEX-V5 Data Ingestion Pipeline")
    parser.add_argument("--audit", action="store_true", help="Run audit only")
    parser.add_argument("--process", action="store_true", help="Full ingest pipeline")
    args = parser.parse_args()

    if args.audit:
        audit()
    elif args.process:
        process()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
