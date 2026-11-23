"""Tests for sequence window construction: 24h, 48h, 72h window lengths and cadence."""

import pandas as pd
import pytest
from flare.data import build_sample_windows


def test_window_lengths_and_no_future_frames():
    # Construct a series of frames for an AR across 5 days at 6h cadence
    times = pd.date_range("2012-01-01 00:00:00", "2012-01-06 00:00:00", freq="6h")
    df = pd.DataFrame({
        "ar_id": [2001] * len(times),
        "timestamp": times,
        "feature_val": range(len(times)),
    })

    # Flare events: M-class flare at 2012-01-04 10:00:00
    flares = pd.DataFrame({
        "ar_id": [2001],
        "flare_time": [pd.Timestamp("2012-01-04 10:00:00")],
        "flare_class": ["M1.5"],
    })

    # Test 24h window (expected 4 frames)
    samples_24 = build_sample_windows(df, flares, window_hours=24, cadence_hours=6)
    assert len(samples_24) > 0
    for s in samples_24:
        assert len(s["frames"]) == 4
        # Every frame timestamp must be <= t
        for f_time in s["frames"]:
            assert f_time <= s["t"]
        # The earliest frame must be t - 18h
        assert s["frames"][0] == s["t"] - pd.Timedelta(hours=18)
        assert s["frames"][-1] == s["t"]

    # Test 48h window (expected 8 frames)
    samples_48 = build_sample_windows(df, flares, window_hours=48, cadence_hours=6)
    assert len(samples_48) > 0
    for s in samples_48:
        assert len(s["frames"]) == 8
        for f_time in s["frames"]:
            assert f_time <= s["t"]
        assert s["frames"][0] == s["t"] - pd.Timedelta(hours=42)
        assert s["frames"][-1] == s["t"]

    # Test 72h window (expected 12 frames)
    samples_72 = build_sample_windows(df, flares, window_hours=72, cadence_hours=6)
    assert len(samples_72) > 0
    for s in samples_72:
        assert len(s["frames"]) == 12
        for f_time in s["frames"]:
            assert f_time <= s["t"]
        assert s["frames"][0] == s["t"] - pd.Timedelta(hours=66)
        assert s["frames"][-1] == s["t"]


def test_label_assignment():
    # Test binary label: 1 if M or X flare in (t, t + 24h], else 0
    times = pd.date_range("2012-01-01 00:00:00", "2012-01-04 00:00:00", freq="6h")
    df = pd.DataFrame({
        "ar_id": [3001] * len(times),
        "timestamp": times,
        "feature_val": range(len(times)),
    })

    # M-class flare occurs at 2012-01-02 12:00:00
    flares = pd.DataFrame({
        "ar_id": [3001],
        "flare_time": [pd.Timestamp("2012-01-02 12:00:00")],
        "flare_class": ["M2.0"],
    })

    samples = build_sample_windows(df, flares, window_hours=24, cadence_hours=6)
    # Check sample where t = 2012-01-01 18:00:00 -> flare is at t+18h (within (t, t+24h]) -> label 1
    # Sample where t = 2012-01-02 18:00:00 -> flare was in past -> label 0
    s_flaring = [s for s in samples if s["t"] == pd.Timestamp("2012-01-01 18:00:00")]
    assert len(s_flaring) == 1
    assert s_flaring[0]["label"] == 1

    s_quiet = [s for s in samples if s["t"] == pd.Timestamp("2012-01-03 00:00:00")]
    assert len(s_quiet) == 1
    assert s_quiet[0]["label"] == 0
