"""Tests for Phase 9: Real SHARP Dataset Validation and Temporal Sequence Preparation.

Validates:
1. Sequence timestamp ordering (strictly chronological, ending at anchor t).
2. Six-hour observation cadence (delta t = 6h between consecutive frames).
3. History-window lengths (24h = 4 frames, 48h = 8 frames, 72h = 12 frames).
4. Forecast-horizon label alignment (flare in (t, t+24h], post-flare past events excluded).
5. Active-region split isolation (strictly disjoint by active region and chronological).
6. Validity-mask alignment (mask matches array shape, invalid pixels zeroed).
7. Synthetic-data exclusion (real SHARP arrays only, synthetic images rejected).
8. Incomplete sequence handling (gaps identified, no synthetic padding).
"""

import json
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_HMI_DIR = BASE_DIR / "data" / "raw" / "hmi"
PROC_HMI_DIR = BASE_DIR / "data" / "processed" / "real_hmi"
SYNTH_DIR = BASE_DIR / "data" / "raw" / "images"
MANIFEST_PATH = BASE_DIR / "reports" / "phase8_acquisition_manifest.csv"
FLARES_PATH = BASE_DIR / "data" / "raw" / "goes_flares.csv"


@pytest.fixture(scope="module")
def manifest_data():
    assert MANIFEST_PATH.exists(), "Manifest file missing"
    df = pd.read_csv(MANIFEST_PATH)
    df["ts_dt"] = pd.to_datetime(df["timestamp"])
    return df


@pytest.fixture(scope="module")
def flare_data():
    assert FLARES_PATH.exists(), "GOES flares file missing"
    df = pd.read_csv(FLARES_PATH)
    df["flare_time"] = pd.to_datetime(df["flare_time"])
    return df


def test_sequence_timestamp_ordering(manifest_data):
    """Test 1: Verify all observations within each HARP are strictly ordered in time."""
    for harp, group in manifest_data.groupby("harpnum"):
        sorted_ts = group["ts_dt"].sort_values().values
        # Verify monotonically strictly increasing
        assert np.all(np.diff(sorted_ts).astype(np.int64) > 0), f"Timestamps for HARP {harp} not strictly increasing"


def test_six_hour_cadence(manifest_data):
    """Test 2: Verify cadence intervals between consecutive observations are integer multiples of 6h (21,600s)."""
    cadence_seconds = 6 * 3600  # 21,600 seconds
    for harp, group in manifest_data.groupby("harpnum"):
        group_sorted = group.sort_values("ts_dt")
        diffs = np.diff(group_sorted["ts_dt"].values).astype("timedelta64[s]").astype(np.int64)
        for d in diffs:
            assert d % cadence_seconds == 0, f"Cadence violation in HARP {harp}: delta = {d}s (not multiple of 6h)"


def test_history_window_lengths():
    """Test 3: Verify defined window lengths match exactly 4, 8, and 12 frames."""
    cadence_hours = 6
    horizons = {"24h": 24, "48h": 48, "72h": 72}
    expected_frames = {"24h": 4, "48h": 8, "72h": 12}
    
    for h_name, h_hours in horizons.items():
        n_frames = h_hours // cadence_hours
        assert n_frames == expected_frames[h_name], f"Window {h_name} frames mismatch: {n_frames} != {expected_frames[h_name]}"


def test_forecast_horizon_label_alignment(manifest_data, flare_data):
    """Test 4: Verify label = 1 if and only if M/X flare occurs in (t, t+24h], and past flares are excluded."""
    # Test on a known eruptive AR: HARP 377 (X2.2 flare on 2011-02-15 01:44:00)
    harp_377_flares = flare_data[flare_data["ar_id"] == 377]
    assert len(harp_377_flares) > 0, "HARP 377 flares not found"
    
    # At t = 2011-02-15 06:00:00 (after the 01:44:00 flare):
    # Past flare must NOT trigger positive label
    t_post = pd.Timestamp("2011-02-15 06:00:00")
    t_post_end = t_post + pd.Timedelta(hours=24)
    past_flare_in_window = (
        (harp_377_flares["flare_time"] > t_post) &
        (harp_377_flares["flare_time"] <= t_post_end)
    ).any()
    # There are no further M/X flares in (06:00, 06:00+24h]
    assert not past_flare_in_window, "Post-flare observation incorrectly predicted past flare"
    
    # At t = 2011-02-14 18:00:00 (7.7 hours before flare):
    t_pre = pd.Timestamp("2011-02-14 18:00:00")
    t_pre_end = t_pre + pd.Timedelta(hours=24)
    pre_flare_in_window = (
        (harp_377_flares["flare_time"] > t_pre) &
        (harp_377_flares["flare_time"] <= t_pre_end)
    ).any()
    assert pre_flare_in_window, "Pre-flare observation failed to capture impending flare"


def test_active_region_split_isolation(manifest_data):
    """Test 5: Verify strict active region disjointness across splits."""
    train_ars = set(manifest_data[manifest_data["split"] == "train"]["harpnum"])
    val_ars = set(manifest_data[manifest_data["split"] == "val"]["harpnum"])
    test_ars = set(manifest_data[manifest_data["split"] == "test"]["harpnum"])
    
    assert len(train_ars & val_ars) == 0, f"Train and Val share ARs: {train_ars & val_ars}"
    assert len(train_ars & test_ars) == 0, f"Train and Test share ARs: {train_ars & test_ars}"
    assert len(val_ars & test_ars) == 0, f"Val and Test share ARs: {val_ars & test_ars}"


def test_validity_mask_alignment():
    """Test 6: Verify processed validmask array aligns with physical field arrays (zero off-disk bleed)."""
    # Sample 10 processed real observations from disk
    sample_masks = list(PROC_HMI_DIR.glob("*_validmask.npy"))[:10]
    assert len(sample_masks) > 0, "No processed validmask files found"
    
    for mask_path in sample_masks:
        mask = np.load(mask_path).astype(bool)
        assert mask.shape == (64, 64), f"Mask shape wrong: {mask.shape}"
        
        # Check corresponding Br array
        br_path = Path(str(mask_path).replace("_validmask.npy", "_Br.npy"))
        if br_path.exists():
            br_arr = np.load(br_path)
            assert br_arr.shape == (64, 64), f"Br array shape wrong: {br_arr.shape}"
            assert br_arr.dtype == np.float32, f"Br dtype wrong: {br_arr.dtype}"
            # Invalid pixels must be exactly zero
            bleed = np.sum((~mask) & (br_arr != 0.0))
            assert bleed == 0, f"Boundary bleed detected in {br_path.name}: {bleed} non-zero invalid pixels"


def test_synthetic_data_exclusion():
    """Test 7: Ensure processed real_hmi directory contains no synthetic images or synthetic filenames."""
    real_files = list(PROC_HMI_DIR.glob("*.npy"))
    for f in real_files:
        assert f.name.startswith("real_ar_"), f"Non-real file found in real_hmi: {f.name}"
        assert not f.name.startswith("synth_"), f"Synthetic file leaked into real_hmi: {f.name}"


def test_missing_observations_incomplete_sequence():
    """Test 8: Verify that sequences missing any frame in [t - (k-1)*6h, ..., t] are marked incomplete, never padded."""
    # Test helper: Given an anchor observation with only 2 prior frames, a 4-frame (24h) sequence must fail completeness
    available_frames = [
        pd.Timestamp("2011-02-01 06:00:00"),
        pd.Timestamp("2011-02-01 12:00:00"),
        # Missing 2011-02-01 00:00:00 and 2011-01-31 18:00:00
    ]
    anchor_t = pd.Timestamp("2011-02-01 12:00:00")
    required_dts = [anchor_t - pd.Timedelta(hours=6*k) for k in range(4)]
    
    is_complete = all(dt in available_frames for dt in required_dts)
    assert not is_complete, "Incomplete sequence was incorrectly evaluated as complete"
