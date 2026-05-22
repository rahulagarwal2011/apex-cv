"""Tests for the PatchCore trainer module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import settings


class TestThresholdJson:
    """Threshold.json schema validation tests."""

    def test_threshold_json_exists(self) -> None:
        """Assert threshold.json exists for champion."""
        path = settings.paths.champion_dir / "threshold.json"
        if not path.exists():
            pytest.skip("No trained model — threshold.json not found")
        assert path.exists()

    def test_threshold_json_keys(self) -> None:
        """Assert all required keys present."""
        path = settings.paths.champion_dir / "threshold.json"
        if not path.exists():
            pytest.skip("No trained model")
        data = json.loads(path.read_text(encoding="utf-8"))
        required = {"threshold", "f1_score", "auroc", "calibration_date"}
        assert required.issubset(data.keys())

    def test_threshold_value_range(self) -> None:
        """Assert threshold is between 0 and 1."""
        path = settings.paths.champion_dir / "threshold.json"
        if not path.exists():
            pytest.skip("No trained model")
        data = json.loads(path.read_text(encoding="utf-8"))
        assert 0.0 <= data["threshold"] <= 1.0


class TestPatchCoreInstantiation:
    """PatchCore model instantiation tests."""

    def test_patchcore_instantiation(self) -> None:
        """Assert PatchCore builds without error."""
        try:
            from anomalib.models import Patchcore
            model = Patchcore(
                backbone=settings.anomalib.backbone,
                layers=settings.anomalib.layers,
                pre_trained=False,
                coreset_sampling_ratio=settings.anomalib.coreset_sampling_ratio,
                num_neighbors=settings.anomalib.num_neighbors,
            )
            assert model is not None
        except ImportError:
            pytest.skip("anomalib not installed")
