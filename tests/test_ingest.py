"""Tests for the data ingestion pipeline."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.data.ingest import _md5_file, _normalise_name, _extract_seq, _image_dims, SUPPORTED_EXTS


class TestNormalisation:
    """Filename normalisation tests."""

    def test_normalise_with_parenthetical(self) -> None:
        """Assert parenthetical duplicates stripped."""
        assert _normalise_name("1 (1).jpg") == "1"

    def test_normalise_plain(self) -> None:
        """Assert plain name unchanged."""
        assert _normalise_name("hello.jpg") == "hello.jpg"

    def test_normalise_case_insensitive(self) -> None:
        """Assert lowercase output."""
        assert _normalise_name("IMAGE.JPG") == "image.jpg"


class TestSequenceExtraction:
    """Sequence number extraction tests."""

    def test_simple_number(self) -> None:
        """Assert leading number extracted."""
        assert _extract_seq("1.jpg") == 1

    def test_two_digit(self) -> None:
        """Assert two-digit numbers."""
        assert _extract_seq("24.jpg") == 24

    def test_no_number(self) -> None:
        """Assert 0 for non-numeric."""
        assert _extract_seq("abc.jpg") == 0


class TestMD5:
    """MD5 checksum tests."""

    def test_md5_known_value(self, tmp_path: Path) -> None:
        """Assert known MD5 for a known input."""
        f = tmp_path / "test.jpg"
        f.write_bytes(b"hello world")
        expected = hashlib.md5(b"hello world").hexdigest()
        assert _md5_file(f) == expected

    def test_md5_length(self, tmp_path: Path) -> None:
        """Assert MD5 is 32 chars."""
        f = tmp_path / "test.jpg"
        f.write_bytes(b"a" * 10000)
        assert len(_md5_file(f)) == 32


class TestImageDims:
    """Image dimension extraction tests."""

    def test_dims_synthetic(self, tmp_path: Path) -> None:
        """Assert dimension extraction from synthetic JPEG."""
        import cv2
        import numpy as np
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        path = tmp_path / "test.jpg"
        cv2.imwrite(str(path), img)
        w, h = _image_dims(path)
        assert w == 200
        assert h == 100


class TestSupportedExts:
    """Supported extensions tests."""

    def test_common_extensions(self) -> None:
        """Assert common image extensions supported."""
        assert ".jpg" in SUPPORTED_EXTS
        assert ".jpeg" in SUPPORTED_EXTS
        assert ".png" in SUPPORTED_EXTS
        assert ".bmp" in SUPPORTED_EXTS
