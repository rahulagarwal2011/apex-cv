"""Tests for inference engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.inference.infer import InferResult


class TestInferResult:
    """InferResult pydantic schema tests."""

    def test_minimal_result_creation(self) -> None:
        """Assert InferResult creates with required fields."""
        result = InferResult(
            filename="test.jpg",
            lot="LotA",
            is_defective=False,
            anomaly_score=0.05,
            threshold_used=0.5,
            confidence_margin_pct=90.0,
            is_edge_case=False,
            inference_time_ms=12.3,
            model_type="torch",
            timestamp="2025-05-19T00:00:00",
        )
        assert result.filename == "test.jpg"
        assert result.is_defective is False

    def test_defective_result(self) -> None:
        """Assert defective result correctly identified."""
        result = InferResult(
            filename="bad.jpg",
            lot="LotA",
            is_defective=True,
            anomaly_score=0.85,
            threshold_used=0.5,
            confidence_margin_pct=70.0,
            is_edge_case=False,
            inference_time_ms=15.0,
            model_type="openvino",
            timestamp="2025-05-19T00:00:00",
        )
        assert result.is_defective is True
        assert result.model_type == "openvino"

    def test_edge_case_detection(self) -> None:
        """Assert edge case flag works."""
        result = InferResult(
            filename="edge.jpg",
            lot="LotA",
            is_defective=True,
            anomaly_score=0.51,
            threshold_used=0.5,
            confidence_margin_pct=2.0,
            is_edge_case=True,
            inference_time_ms=14.0,
            model_type="torch",
            timestamp="2025-05-19T00:00:00",
        )
        assert result.is_edge_case is True
        assert result.confidence_margin_pct == 2.0

    def test_bbox_optional(self) -> None:
        """Assert bbox can be None."""
        result = InferResult(
            filename="test.jpg",
            lot="LotA",
            is_defective=False,
            anomaly_score=0.1,
            threshold_used=0.5,
            confidence_margin_pct=80.0,
            is_edge_case=False,
            inference_time_ms=10.0,
            model_type="torch",
            timestamp="2025-05-19T00:00:00",
        )
        assert result.bbox is None
        assert result.heatmap_path is None
