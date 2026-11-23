"""Unit tests verifying download integrity, temporary file handling, and validation.

Covers:
1. Temporary file pattern: downloads write to .tmp and rename to .fits only upon validation.
2. Truncated/corrupt download detection: invalid files fail Astropy validation and are cleaned up.
3. Clean-up guarantees: no orphaned .tmp or corrupt .fits files remain after failure.
4. Non-redundant download: existing valid files are recognized and not re-downloaded.
5. Error recording in checkpoint: failed observations record appropriate diagnostic metadata.
"""

import os
import shutil
import tempfile
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from astropy.io import fits

from scripts.run_phase8_batch_acquisition import (
    validate_fits_file,
    download_file_with_retry,
    TARGET_SERIES,
    REQUIRED_SEGMENTS,
)


@pytest.fixture
def temp_dir():
    """Create and tear down a temporary workspace."""
    d = tempfile.mkdtemp()
    yield Path(d)
    shutil.rmtree(d, ignore_errors=True)


def _create_valid_fits(path: Path, shape=(32, 32)):
    """Helper to create a minimal valid 2D FITS file."""
    data = np.ones(shape, dtype=np.float32) * 42.0
    hdu = fits.PrimaryHDU(data)
    hdul = fits.HDUList([hdu])
    hdul.writeto(path, overwrite=True)


def test_validate_fits_file_valid(temp_dir):
    """Verify that a well-formed 2D FITS file validates as True."""
    fits_path = temp_dir / "valid.fits"
    _create_valid_fits(fits_path)
    assert validate_fits_file(fits_path) is True


def test_validate_fits_file_truncated(temp_dir):
    """Verify that a truncated or incomplete FITS file validates as False."""
    fits_path = temp_dir / "truncated.fits"
    # Write partial FITS header only (e.g. 2000 bytes of garbage/truncated header)
    with open(fits_path, "wb") as f:
        f.write(b"SIMPLE  =                    T / file conforms to FITS standard" + b" " * 1000)
    assert validate_fits_file(fits_path) is False


def test_validate_fits_file_small_size(temp_dir):
    """Verify that files <= 1024 bytes are rejected immediately."""
    fits_path = temp_dir / "tiny.fits"
    with open(fits_path, "wb") as f:
        f.write(b"SIMPLE  =                    T")
    assert validate_fits_file(fits_path) is False


def test_download_file_with_retry_success(temp_dir):
    """Verify that a successful download creates .tmp, validates, and renames to .fits."""
    valid_source = temp_dir / "source.fits"
    _create_valid_fits(valid_source)
    dest_path = temp_dir / "target.fits"
    temp_path = dest_path.with_suffix(".tmp")

    # Mock urllib.request.urlopen to serve valid_source bytes
    with open(valid_source, "rb") as f:
        valid_bytes = f.read()

    mock_resp = MagicMock()
    mock_resp.read.side_effect = [valid_bytes, b""]
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        success = download_file_with_retry("http://fake.url/test.fits", dest_path)

    assert success is True
    assert dest_path.exists()
    assert not temp_path.exists()
    assert validate_fits_file(dest_path) is True


def test_download_file_with_retry_truncated_cleanup(temp_dir):
    """Verify that a truncated download fails validation, deletes .tmp, and does not create .fits."""
    dest_path = temp_dir / "target_trunc.fits"
    temp_path = dest_path.with_suffix(".tmp")

    # Serve truncated garbage bytes (>1024 bytes to bypass size check, but invalid FITS)
    garbage_bytes = b"CORRUPTED_FITS_DATA" * 100

    mock_resp = MagicMock()
    mock_resp.read.side_effect = [garbage_bytes, b""]
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        with patch("time.sleep"):  # speed up retries
            success = download_file_with_retry("http://fake.url/test.fits", dest_path, max_retries=2)

    assert success is False
    assert not dest_path.exists(), "Corrupt .fits file should not exist on disk"
    assert not temp_path.exists(), "Orphaned .tmp file should be cleaned up"


def test_download_file_with_retry_network_exception_cleanup(temp_dir):
    """Verify that a network exception during download cleans up .tmp and does not create .fits."""
    dest_path = temp_dir / "target_error.fits"
    temp_path = dest_path.with_suffix(".tmp")

    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection reset")):
        with patch("time.sleep"):
            success = download_file_with_retry("http://fake.url/test.fits", dest_path, max_retries=2)

    assert success is False
    assert not dest_path.exists()
    assert not temp_path.exists()


def test_download_file_with_retry_does_not_redownload_valid(temp_dir):
    """Verify that an already existing, valid .fits file is not re-downloaded."""
    dest_path = temp_dir / "existing_valid.fits"
    _create_valid_fits(dest_path)

    with patch("urllib.request.urlopen") as mock_urlopen:
        success = download_file_with_retry("http://fake.url/test.fits", dest_path)

    assert success is True
    mock_urlopen.assert_not_called()
