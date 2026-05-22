"""Tests for FastAPI server endpoints."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api.server import app


@pytest.fixture
def client() -> TestClient:
    """Create TestClient fixture."""
    return TestClient(app)


class TestHealthEndpoint:
    """GET /health tests."""

    def test_health_returns_200(self, client: TestClient) -> None:
        """Assert health endpoint returns 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_has_required_keys(self, client: TestClient) -> None:
        """Assert health response has required fields."""
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert "champion_model" in data
        assert "challenger_active" in data
        assert "uptime_seconds" in data


class TestInferEndpoint:
    """POST /infer tests."""

    def test_infer_requires_file(self, client: TestClient) -> None:
        """Assert infer returns 422 without file."""
        response = client.post("/infer", data={"lot": "test"})
        assert response.status_code == 422

    def test_infer_with_synthetic_jpeg(self, client: TestClient) -> None:
        """Assert infer returns 200 with valid JPEG."""
        img = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)

        response = client.post(
            "/infer",
            files={"file": ("test.jpg", buf, "image/jpeg")},
            data={"lot": "test-lot"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "is_defective" in data
        assert "anomaly_score" in data
        assert "filename" in data
        assert "lot" in data


class TestMetricsEndpoint:
    """GET /metrics and shadow stats tests."""

    def test_shadow_stats_returns(self, client: TestClient) -> None:
        """Assert shadow stats endpoint responds."""
        response = client.get("/mlops/shadow_stats")
        assert response.status_code == 200
        data = response.json()
        assert "champion" in data

    def test_review_no_flagged(self, client: TestClient) -> None:
        """Assert review endpoint works with no flagged items."""
        response = client.get("/mlops/review")
        assert response.status_code == 200
        data = response.json()
        assert "flagged_count" in data
        assert "items" in data


class TestFeedbackEndpoint:
    """POST /mlops/feedback tests."""

    def test_feedback_with_valid_payload(self, client: TestClient) -> None:
        """Assert feedback endpoint accepts valid payload."""
        response = client.post(
            "/mlops/feedback",
            json={"frame_id": "test_frame", "human_label": 0, "reviewer_id": "tester"},
        )
        assert response.status_code in (200, 503)  # 503 if gateway not ready
