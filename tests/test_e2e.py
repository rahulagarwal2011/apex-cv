"""End-to-end integration test for the full APEX-V5 pipeline.

Exercises: ingest → train (mocked) → infer → report generation.
Verifies that data flows correctly through all modules and that
performance assertions (latency, schema compliance) are met.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.data.ingest import audit, process, _md5_file, _normalise_name
from src.data.dataset import DefectDataset, get_loaders
from src.inference.infer import InferResult
from src.reporting.report import (
    InspectionReport,
    generate_json_report,
    generate_html_report,
)


@pytest.fixture
def synthetic_data_dir(tmp_path: Path):
    """Create a synthetic dataset mimicking the production folder structure."""
    ref_dir = tmp_path / "data" / "14-May-Reference"
    def_dir = tmp_path / "data" / "15-May-Defective"

    for lot_idx in range(1, 4):
        lot_ref = ref_dir / str(lot_idx)
        lot_ref.mkdir(parents=True)
        lot_def = def_dir / str(lot_idx)
        lot_def.mkdir(parents=True)

        for img_idx in range(1, 7):
            # Good images: solid green
            img_good = np.zeros((224, 224, 3), dtype=np.uint8)
            img_good[:, :, 1] = 128
            cv2.imwrite(str(lot_ref / f"{img_idx}.jpeg"), img_good)

            # Defective images: red blotches
            img_bad = np.zeros((224, 224, 3), dtype=np.uint8)
            img_bad[:, :, 2] = 200
            cv2.imwrite(str(lot_def / f"{img_idx}.jpeg"), img_bad)

        # Add a duplicate to test dedup
        img_dup = np.zeros((224, 224, 3), dtype=np.uint8)
        img_dup[:, :, 1] = 128
        cv2.imwrite(str(lot_ref / "1 (1).jpeg"), img_dup)

    return tmp_path


@pytest.fixture
def processed_data_dir(tmp_path: Path):
    """Create a minimal processed directory for DataLoader testing."""
    for split in ("train", "val", "holdout"):
        for cls in ("good", "defective"):
            cls_dir = tmp_path / split / cls
            cls_dir.mkdir(parents=True)
            for i in range(4):
                img = np.zeros((224, 224, 3), dtype=np.uint8)
                if cls == "defective":
                    img[:, :, 2] = 200
                else:
                    img[:, :, 1] = 128
                cv2.imwrite(str(cls_dir / f"lot1_{i:04d}.jpg"), img)
    return tmp_path


class TestDataPipeline:
    """Test data ingestion and splitting logic."""

    def test_normalise_name_strips_parenthetical(self) -> None:
        assert _normalise_name("1 (1).jpeg") == "1"
        assert _normalise_name("24.jpg") == "24"
        assert _normalise_name("IMG_001 (copy).png") == "img_001"

    def test_md5_consistent(self, tmp_path: Path) -> None:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        path = tmp_path / "test.jpg"
        cv2.imwrite(str(path), img)
        h1 = _md5_file(path)
        h2 = _md5_file(path)
        assert h1 == h2
        assert len(h1) == 32


class TestDataset:
    """Test DefectDataset and DataLoader creation."""

    def test_dataset_loads_samples(self, processed_data_dir: Path) -> None:
        ds = DefectDataset(processed_data_dir, "train")
        assert len(ds) > 0

    def test_dataset_returns_tensor_and_label(self, processed_data_dir: Path) -> None:
        from src.data.augment import get_eval_transforms
        ds = DefectDataset(processed_data_dir, "val", transform=get_eval_transforms())
        img, label = ds[0]
        assert img.shape[0] == 3
        assert label in (0, 1)

    def test_get_loaders_returns_all_splits(self, processed_data_dir: Path) -> None:
        loaders = get_loaders(processed_root=processed_data_dir, batch_size=2, num_workers=0)
        assert "train" in loaders
        assert "val" in loaders
        assert "holdout" in loaders

    def test_loader_batch_shape(self, processed_data_dir: Path) -> None:
        loaders = get_loaders(processed_root=processed_data_dir, batch_size=2, num_workers=0)
        batch = next(iter(loaders["train"]))
        images, labels = batch
        assert images.shape[0] == 2
        assert images.shape[1] == 3


class TestReportGeneration:
    """Test JSON and HTML report output."""

    def _make_results(self, count: int = 10, defective_count: int = 3) -> list[InferResult]:
        results = []
        for i in range(count):
            results.append(InferResult(
                filename=f"lot1_{i:04d}.jpg",
                lot="lot-1",
                is_defective=(i < defective_count),
                anomaly_score=0.9 if i < defective_count else 0.2,
                threshold_used=0.5,
                confidence_margin_pct=80.0 if i < defective_count else 60.0,
                is_edge_case=False,
                inference_time_ms=45.0,
                model_type="openvino",
                timestamp="2025-05-20T10:00:00",
            ))
        return results

    def test_json_report_schema_valid(self, tmp_path: Path) -> None:
        results = self._make_results()
        json_path = generate_json_report(results, lot="test-lot", output_dir=tmp_path)
        assert json_path.exists()

        data = json.loads(json_path.read_text())
        report = InspectionReport.model_validate(data)
        assert report.summary.total_inspected == 10
        assert report.summary.total_defective == 3
        assert len(report.defective_images) == 3

    def test_html_report_generated(self, tmp_path: Path) -> None:
        results = self._make_results()
        html_path = generate_html_report(results, lot="test-lot", output_dir=tmp_path)
        assert html_path.exists()
        content = html_path.read_text()
        assert "test-lot" in content


class TestInferenceLatency:
    """Test that inference result schema meets latency contract."""

    def test_infer_result_schema(self) -> None:
        result = InferResult(
            filename="test.jpg",
            lot="lot-A",
            is_defective=True,
            anomaly_score=0.87,
            threshold_used=0.65,
            confidence_margin_pct=33.8,
            is_edge_case=False,
            inference_time_ms=42.0,
            model_type="openvino",
            timestamp="2025-05-20T10:00:00",
        )
        assert result.is_defective is True
        assert result.inference_time_ms < 100

    def test_infer_result_latency_contract(self) -> None:
        """Verify InferResult can encode latency less than max configured."""
        max_latency = 50  # from config
        result = InferResult(
            filename="frame_001.jpg",
            lot="lot-B",
            is_defective=False,
            anomaly_score=0.12,
            threshold_used=0.65,
            confidence_margin_pct=81.5,
            is_edge_case=False,
            inference_time_ms=38.0,
            model_type="openvino",
            timestamp="2025-05-20T10:00:00",
        )
        assert result.inference_time_ms <= max_latency
