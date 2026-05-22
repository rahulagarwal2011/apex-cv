"""Tests for UV fluorescence detection and CLAHE preprocessing."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.data.preprocess import apply_uv_clahe, detect_uv_image


class TestUvDetection:
    """UV image detection tests."""

    def test_blue_dominant_detected(self) -> None:
        """Assert blue-dominant image detected as UV."""
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :, 0] = 220  # Blue channel high
        img[:, :, 1] = 50   # Green low
        img[:, :, 2] = 30   # Red low
        assert detect_uv_image(img) is True

    def test_balanced_rgb_not_detected(self) -> None:
        """Assert balanced RGB image not detected as UV."""
        img = np.full((100, 100, 3), 100, dtype=np.uint8)
        assert detect_uv_image(img) is False

    def test_fully_blue_image(self) -> None:
        """Assert fully blue image (red_mean ≈ 0) returns True."""
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :, 0] = 200
        assert detect_uv_image(img) is True

    def test_just_below_threshold(self) -> None:
        """Assert image just below blue ratio threshold returns False."""
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :, 0] = 139  # blue_mean / red_mean ≈ 1.39 < 1.4
        img[:, :, 2] = 100
        assert detect_uv_image(img) is False


class TestCLAHE:
    """CLAHE enhancement tests."""

    def test_output_shape(self) -> None:
        """Assert output shape matches input."""
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = apply_uv_clahe(img)
        assert result.shape == img.shape

    def test_blue_channel_increased(self) -> None:
        """Assert mean blue pixel increases after CLAHE."""
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :, 0] = 50
        result = apply_uv_clahe(img)
        assert float(np.mean(result[:, :, 0])) >= 50

    def test_green_red_unchanged(self) -> None:
        """Assert green and red channels unchanged by CLAHE."""
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        g_before = img[:, :, 1].copy()
        r_before = img[:, :, 2].copy()
        result = apply_uv_clahe(img)
        assert np.array_equal(result[:, :, 1], g_before)
        assert np.array_equal(result[:, :, 2], r_before)
