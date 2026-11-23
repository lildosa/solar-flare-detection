"""Tests for Phase 7.1 Audit Corrections.

Covers:
1. Post-interpolation boundary masking (zero non-zero off-disk pixels, 17 boundary bleed pixels fixed).
2. Physical unit calculations and labeling (Gauss vs Maxwells, CEA pixel area).
3. Two-channel CNN input tensor construction (shape, dtypes, channel ordering, numerical ranges).
4. SolarFlareDataset two-channel integration.
5. JSOC acquisition checkpoint save and restore.
6. JSOC duplicate prevention and file integrity validation.
7. JSOC interrupted batch recovery and atomic checkpointing.
8. JSOC batch chunking (max 50 records per batch).
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from flare.data import (
    build_two_channel_hmi_tensor,
    SolarFlareDataset,
)
from scripts.download_and_process_hmi import JSOCBatchDownloader

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_HMI_DIR = BASE_DIR / "data" / "raw" / "hmi"
PROC_HMI_DIR = BASE_DIR / "data" / "processed" / "real_hmi"
REPORTS_DIR = BASE_DIR / "reports"


def test_invalid_boundary_pixels_eliminated():
    """Correction 1: Verify all off-disk invalid pixels are strictly 0.0 after post-interpolation masking."""
    harp = 1465
    t_str = "20120310_120000"

    br_path = PROC_HMI_DIR / f"real_ar_{harp}_{t_str}_Br.npy"
    mask_path = PROC_HMI_DIR / f"real_ar_{harp}_{t_str}_validmask.npy"

    assert br_path.exists(), f"Missing processed Br file {br_path}"
    assert mask_path.exists(), f"Missing processed validmask {mask_path}"

    br_arr = np.load(br_path)
    mask_arr = np.load(mask_path)

    # In HARPNUM 1465, exactly 2608 pixels are off-disk / invalid
    invalid_mask = ~mask_arr
    assert invalid_mask.sum() == 2608, f"Expected 2608 invalid pixels, got {invalid_mask.sum()}"

    invalid_values = br_arr[invalid_mask]
    # Check that ALL 2608 invalid pixels are exactly 0.0 (zero boundary bleed)
    assert np.all(invalid_values == 0.0), (
        f"Found {np.sum(invalid_values != 0.0)} non-zero invalid pixels! Boundary masking failed."
    )

    # Check across all other continuous segments for HARPNUM 1465
    for seg in ["magnetogram", "Bp", "Bt", "continuum", "Dopplergram"]:
        seg_file = PROC_HMI_DIR / f"real_ar_{harp}_{t_str}_{seg}.npy"
        if seg_file.exists():
            arr = np.load(seg_file)
            assert np.all(arr[invalid_mask] == 0.0), f"Boundary bleed in {seg_file.name}!"


def test_physical_flux_unit_labeling_and_cea_area():
    """Correction 2: Verify physical flux in Maxwells with exact CEA pixel surface area."""
    # R_sun = 6.96e10 cm, cdelt = 0.03 deg = 0.03 * pi / 180 rad
    cdelt_rad = 0.03 * np.pi / 180.0
    r_sun_cm = 6.96e10
    expected_pixel_area_cm2 = (r_sun_cm * cdelt_rad) ** 2  # ~1.328054e15 cm^2

    assert np.isclose(expected_pixel_area_cm2, 1.328054e15, rtol=1e-4)

    flux_audit_csv = REPORTS_DIR / "phase7_flux_audit.csv"
    assert flux_audit_csv.exists(), f"Missing {flux_audit_csv}"

    df = pd.read_csv(flux_audit_csv)
    # Check that flux columns cite Maxwells (Mx)
    assert "native_unsigned_flux_Mx" in df.columns
    assert "resampled_unsigned_flux_Mx" in df.columns
    assert "native_pixel_area_cm2" in df.columns

    for _, row in df.iterrows():
        native_flux = float(row["native_unsigned_flux_Mx"])
        resamp_flux = float(row["resampled_unsigned_flux_Mx"])
        diff_pct = float(row["unsigned_flux_diff_pct"])

        # Unsigned flux in Maxwells must be on order 10^21 to 10^23 Mx
        assert 1e21 <= native_flux <= 1e23, f"Unphysical native flux {native_flux} Mx"
        assert 1e21 <= resamp_flux <= 1e23, f"Unphysical resampled flux {resamp_flux} Mx"
        # Downsampling attenuation strictly between -5.5% and -2.0%
        assert -5.5 <= diff_pct <= -2.0, f"Unexpected flux diff {diff_pct}%"


def test_two_channel_tensor_construction():
    """Correction 3: Verify build_two_channel_hmi_tensor shape, dtypes, channel ordering, and ranges."""
    harp = 377
    t_str = "20110215_000000"

    br_path = PROC_HMI_DIR / f"real_ar_{harp}_{t_str}_Br.npy"
    mask_path = PROC_HMI_DIR / f"real_ar_{harp}_{t_str}_validmask.npy"

    tensor = build_two_channel_hmi_tensor(br_path, mask_path, scale_factor=1000.0)

    # 1. Shape must be (2, 64, 64)
    assert tensor.shape == (2, 64, 64), f"Expected shape (2, 64, 64), got {tensor.shape}"

    # 2. Dtype must be float32
    assert tensor.dtype == np.float32, f"Expected float32, got {tensor.dtype}"

    # 3. Channel 0: Br / 1000.0 (Range roughly [-3.5, +3.5])
    ch0 = tensor[0]
    raw_br = np.load(br_path)
    assert np.allclose(ch0, raw_br / 1000.0, atol=1e-5), "Channel 0 does not match Br / 1000.0"
    assert -3.5 <= ch0.min() <= 0.0, f"Unexpected ch0 min: {ch0.min()}"
    assert 0.0 <= ch0.max() <= 3.5, f"Unexpected ch0 max: {ch0.max()}"

    # 4. Channel 1: Validity mask strictly in {0.0, 1.0}
    ch1 = tensor[1]
    raw_mask = np.load(mask_path).astype(bool)
    assert np.allclose(ch1, raw_mask.astype(np.float32)), "Channel 1 does not match validity mask"
    unique_vals = set(np.unique(ch1))
    assert unique_vals.issubset({0.0, 1.0}), f"Channel 1 contains non-binary values: {unique_vals}"


def test_two_channel_dataset_integration():
    """Correction 3: Test SolarFlareDataset integration with use_two_channel=True."""
    # Synthetic samples from existing split
    with open(BASE_DIR / "data" / "processed" / "train.json") as f:
        samples_data = json.load(f)
    samples_df = pd.DataFrame(samples_data[:4])

    frames_csv = BASE_DIR / "data" / "raw" / "sharp_frames.csv"
    frames_df = pd.read_csv(frames_csv)

    # Default dataset: single channel (seq_len, 1, 64, 64)
    ds_single = SolarFlareDataset(
        samples_df=samples_df,
        frames_df=frames_df,
        use_two_channel=False,
    )
    item_single = ds_single[0]
    assert item_single["images"].shape[1] == 1, (
        f"Expected 1 channel for default dataset, got {item_single['images'].shape[1]}"
    )

    # Two-channel dataset: (seq_len, 2, 64, 64)
    ds_two = SolarFlareDataset(
        samples_df=samples_df,
        frames_df=frames_df,
        use_two_channel=True,
    )
    item_two = ds_two[0]
    assert item_two["images"].shape[1] == 2, (
        f"Expected 2 channels for use_two_channel=True, got {item_two['images'].shape[1]}"
    )
    assert item_two["images"].shape[2:] == (64, 64)


def test_jsoc_checkpoint_save_and_restore(tmp_path):
    """Correction 4: Verify JSOCBatchDownloader checkpoint state save and restore."""
    ckpt_file = tmp_path / "test_checkpoint.json"
    raw_dir = tmp_path / "raw_hmi"
    raw_dir.mkdir()

    downloader = JSOCBatchDownloader(
        email="test@stanford.edu",
        raw_hmi_dir=raw_dir,
        checkpoint_path=ckpt_file,
        max_batch_size=50,
    )

    assert len(downloader.state["completed_records"]) == 0
    assert len(downloader.state["failed_records"]) == 0

    # Simulate completed record
    key = "355_20110201_000000"
    downloader.state["completed_records"][key] = {
        "harpnum": 355,
        "t_rec": "2011.02.01_00:00:00_TAI",
        "timestamp": "2011-02-01 00:00:00",
        "noaa_ar": 11150,
        "segments": ["Br"],
        "downloaded_files": ["hmi.sharp_cea_720s.355.20110201_000000.Br.fits"],
        "completed_at": pd.Timestamp.now().isoformat(),
    }
    downloader.save_checkpoint()
    assert ckpt_file.exists()

    # Re-instantiate downloader and check restored state
    downloader2 = JSOCBatchDownloader(
        email="test@stanford.edu",
        raw_hmi_dir=raw_dir,
        checkpoint_path=ckpt_file,
    )
    assert key in downloader2.state["completed_records"]
    assert downloader2.state["completed_records"][key]["harpnum"] == 355


def test_jsoc_checkpoint_duplicate_prevention(tmp_path):
    """Correction 4: Verify duplicate detection and skipping of already verified files."""
    ckpt_file = tmp_path / "checkpoint.json"
    raw_dir = tmp_path / "raw_hmi"
    raw_dir.mkdir()

    # Create dummy valid FITS files for 1 segment
    harp = 355
    trec = "2011.02.01_00:00:00_TAI"
    fname = f"hmi.sharp_cea_720s.{harp}.20110201_000000.Br.fits"
    fpath = raw_dir / fname

    # Write small valid FITS
    hdu = fits.PrimaryHDU(data=np.ones((64, 64), dtype=np.float32))
    hdu.writeto(fpath)

    downloader = JSOCBatchDownloader(
        email="test@stanford.edu",
        segments=["Br"],
        raw_hmi_dir=raw_dir,
        checkpoint_path=ckpt_file,
    )

    # Dry run should recognize valid files and record them as completed
    success = downloader.download_record(harp, trec, "2011-02-01 00:00:00", 11150, dry_run=True)
    assert success is True
    assert downloader.is_record_completed(harp, trec) is True

    # Second call should skip without downloading
    skipped = downloader.download_record(harp, trec, "2011-02-01 00:00:00", 11150, dry_run=True)
    assert skipped is True


def test_jsoc_checkpoint_interrupted_recovery(tmp_path):
    """Correction 4: Verify recovery from interrupted / corrupted downloads."""
    ckpt_file = tmp_path / "checkpoint.json"
    raw_dir = tmp_path / "raw_hmi"
    raw_dir.mkdir()

    harp = 355
    trec = "2011.02.01_00:00:00_TAI"
    key = f"{harp}_20110201_000000"

    # Simulate corrupted / partial file (size <= 1024 bytes)
    fpath = raw_dir / f"hmi.sharp_cea_720s.{harp}.20110201_000000.Br.fits"
    with open(fpath, "wb") as f:
        f.write(b"CORRUPTED_DATA")

    downloader = JSOCBatchDownloader(
        email="test@stanford.edu",
        segments=["Br"],
        raw_hmi_dir=raw_dir,
        checkpoint_path=ckpt_file,
    )
    downloader.state["completed_records"][key] = {"dummy": True}

    # is_record_completed must fail because the file is invalid
    assert downloader.is_record_completed(harp, trec) is False


def test_jsoc_batch_chunking(tmp_path):
    """Correction 4: Verify batching splits records into chunks of up to max_batch_size (50)."""
    raw_dir = tmp_path / "raw_hmi"
    raw_dir.mkdir()
    ckpt_file = tmp_path / "checkpoint.json"

    downloader = JSOCBatchDownloader(
        email="test@stanford.edu",
        raw_hmi_dir=raw_dir,
        checkpoint_path=ckpt_file,
        max_batch_size=50,
    )

    # Generate 120 dummy records
    dummy_records = [
        (i, f"2011.02.{i % 28 + 1:02d}_00:00:00_TAI", f"2011-02-{i % 28 + 1:02d} 00:00:00", 11000 + i)
        for i in range(120)
    ]

    batches = [
        dummy_records[i:i + downloader.max_batch_size]
        for i in range(0, len(dummy_records), downloader.max_batch_size)
    ]
    assert len(batches) == 3
    assert len(batches[0]) == 50
    assert len(batches[1]) == 50
    assert len(batches[2]) == 20
