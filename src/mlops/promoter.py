"""CLI tool for Champion-Challenger model promotion.

Usage:
    python -m src.mlops.promoter promote [--force]
    python -m src.mlops.promoter status
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import click
from loguru import logger

from src.config import settings


def _load_threshold_data(model_dir: Path) -> dict | None:
    """Load threshold.json from a model directory.

    Args:
        model_dir: Path to model directory.

    Returns:
        Parsed threshold dict or None.
    """
    path = model_dir / "threshold.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def status() -> dict:
    """Print current Champion and Challenger status.

    Returns:
        Dict with champion and challenger information.
    """
    champion_data = _load_threshold_data(settings.paths.champion_dir)
    challenger_data = _load_threshold_data(settings.paths.challenger_dir)

    result = {
        "champion": champion_data or {"status": "no threshold data"},
        "challenger": challenger_data or {"status": "no threshold data"},
        "challenger_exists": settings.paths.challenger_dir.exists(),
        "champion_checkpoints": len(list(settings.paths.champion_dir.glob("checkpoints/*.ckpt"))),
        "challenger_checkpoints": len(list(settings.paths.challenger_dir.glob("checkpoints/*.ckpt"))),
    }

    click.echo("═══ APEX-V5 Model Status ═══")
    click.echo(f"Champion F1:     {champion_data.get('f1_score', 'N/A') if champion_data else 'N/A'}")
    click.echo(f"Challenger F1:   {challenger_data.get('f1_score', 'N/A') if challenger_data else 'N/A'}")
    click.echo(f"Champion AUROC:  {champion_data.get('auroc', 'N/A') if champion_data else 'N/A'}")
    click.echo(f"Champion ckpts:  {result['champion_checkpoints']}")
    click.echo(f"Challenger ckpts: {result['challenger_checkpoints']}")

    return result


def promote(force: bool = False) -> None:
    """Promote the current Challenger model to Champion.

    Steps:
        1. Validate Challenger exists and has threshold data.
        2. If not force, verify Challenger F1 > Champion F1 + delta.
        3. Archive Champion.
        4. Move Challenger → Champion.
        5. Create empty Challenger directory.
        6. Write reload signal.

    Args:
        force: Skip F1 comparison check.

    Raises:
        RuntimeError: If promotion conditions are not met.
    """
    champion_dir = settings.paths.champion_dir
    challenger_dir = settings.paths.challenger_dir
    archive_root = Path("models/archive")

    if not challenger_dir.exists():
        raise RuntimeError(f"Challenger directory not found: {challenger_dir}")

    champion_data = _load_threshold_data(champion_dir)
    challenger_data = _load_threshold_data(challenger_dir)

    if challenger_data is None:
        raise RuntimeError("Challenger has no threshold.json — cannot promote")

    champion_f1 = champion_data.get("f1_score", 0.0) if champion_data else 0.0
    challenger_f1 = challenger_data.get("f1_score", 0.0)
    f1_delta = challenger_f1 - champion_f1

    if not force:
        min_delta = settings.mlops.champion_promotion_f1_delta
        if f1_delta < min_delta:
            raise RuntimeError(
                f"Challenger F1 ({challenger_f1:.4f}) does not exceed Champion "
                f"({champion_f1:.4f}) by required delta ({min_delta}). "
                f"Delta: {f1_delta:.4f}. Use --force to override."
            )

    # Archive current Champion
    archive_name = f"champion_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    archive_path = archive_root / archive_name
    archive_path.mkdir(parents=True, exist_ok=True)

    if champion_dir.exists():
        shutil.copytree(str(champion_dir), str(archive_path / "champion"), dirs_exist_ok=True)
        logger.info("Archived Champion to {}", archive_path)

    # Remove current Champion
    if champion_dir.exists():
        shutil.rmtree(str(champion_dir))

    # Move Challenger → Champion
    shutil.copytree(str(challenger_dir), str(champion_dir), dirs_exist_ok=True)
    logger.info("Promoted Challenger → Champion")

    # Clear Challenger
    if challenger_dir.exists():
        shutil.rmtree(str(challenger_dir))
    challenger_dir.mkdir(parents=True, exist_ok=True)
    (challenger_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (challenger_dir / "openvino").mkdir(parents=True, exist_ok=True)
    logger.info("Cleared Challenger directory for next training cycle")

    # Write reload signal
    signal_path = Path("models/.reload_signal")
    signal_path.write_text(datetime.now().isoformat(), encoding="utf-8")
    logger.info("Reload signal written — running gateway will reload")

    logger.success("Promotion complete! Challenger is now the active Champion model.")


@click.group()
def cli() -> None:
    """APEX-V5 Model Promotion CLI."""


@cli.command()
def status_cmd() -> None:
    """Show model status."""
    status()


@cli.command()
@click.option("--force", is_flag=True, help="Skip F1 comparison check")
def promote_cmd(force: bool) -> None:
    """Promote Challenger to Champion."""
    promote(force=force)


if __name__ == "__main__":
    cli()
