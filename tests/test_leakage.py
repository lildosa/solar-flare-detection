"""Tests for data leakage validation across splits and time windows."""

import pandas as pd
import pytest
from flare.data import check_leakage, LeakageError


def test_leakage_clean_splits():
    # Clean splits: disjoint ARs, chronological order, no future frames
    train_df = pd.DataFrame({
        "ar_id": [1001, 1002],
        "t": [pd.Timestamp("2012-01-01 12:00:00"), pd.Timestamp("2012-01-02 12:00:00")],
        "frames": [
            [pd.Timestamp("2012-01-01 06:00:00"), pd.Timestamp("2012-01-01 12:00:00")],
            [pd.Timestamp("2012-01-02 06:00:00"), pd.Timestamp("2012-01-02 12:00:00")],
        ],
        "label": [0, 1],
    })

    val_df = pd.DataFrame({
        "ar_id": [1003],
        "t": [pd.Timestamp("2012-01-05 12:00:00")],
        "frames": [
            [pd.Timestamp("2012-01-05 06:00:00"), pd.Timestamp("2012-01-05 12:00:00")],
        ],
        "label": [0],
    })

    test_df = pd.DataFrame({
        "ar_id": [1004],
        "t": [pd.Timestamp("2012-01-10 12:00:00")],
        "frames": [
            [pd.Timestamp("2012-01-10 06:00:00"), pd.Timestamp("2012-01-10 12:00:00")],
        ],
        "label": [1],
    })

    # Should pass without error
    assert check_leakage(train_df, val_df, test_df) is True


def test_leakage_ar_overlap():
    # AR 1002 appears in both train and val
    train_df = pd.DataFrame({
        "ar_id": [1001, 1002],
        "t": [pd.Timestamp("2012-01-01 12:00:00"), pd.Timestamp("2012-01-02 12:00:00")],
        "frames": [
            [pd.Timestamp("2012-01-01 12:00:00")],
            [pd.Timestamp("2012-01-02 12:00:00")],
        ],
    })
    val_df = pd.DataFrame({
        "ar_id": [1002],
        "t": [pd.Timestamp("2012-01-05 12:00:00")],
        "frames": [[pd.Timestamp("2012-01-05 12:00:00")]],
    })
    test_df = pd.DataFrame({
        "ar_id": [1004],
        "t": [pd.Timestamp("2012-01-10 12:00:00")],
        "frames": [[pd.Timestamp("2012-01-10 12:00:00")]],
    })

    with pytest.raises(LeakageError, match="Active Region overlap"):
        check_leakage(train_df, val_df, test_df)


def test_leakage_chronological_violation():
    # Test sample is earlier than train sample
    train_df = pd.DataFrame({
        "ar_id": [1001],
        "t": [pd.Timestamp("2012-01-05 12:00:00")],
        "frames": [[pd.Timestamp("2012-01-05 12:00:00")]],
    })
    val_df = pd.DataFrame({
        "ar_id": [1002],
        "t": [pd.Timestamp("2012-01-06 12:00:00")],
        "frames": [[pd.Timestamp("2012-01-06 12:00:00")]],
    })
    test_df = pd.DataFrame({
        "ar_id": [1003],
        "t": [pd.Timestamp("2012-01-02 12:00:00")],  # Earlier than train!
        "frames": [[pd.Timestamp("2012-01-02 12:00:00")]],
    })

    with pytest.raises(LeakageError, match="Chronological order violated"):
        check_leakage(train_df, val_df, test_df)


def test_leakage_future_frame():
    # Frame in sequence is timestamped after prediction time t
    train_df = pd.DataFrame({
        "ar_id": [1001],
        "t": [pd.Timestamp("2012-01-01 12:00:00")],
        "frames": [
            [pd.Timestamp("2012-01-01 06:00:00"), pd.Timestamp("2012-01-01 13:00:00")]  # Future frame!
        ],
    })
    val_df = pd.DataFrame({
        "ar_id": [1002],
        "t": [pd.Timestamp("2012-01-05 12:00:00")],
        "frames": [[pd.Timestamp("2012-01-05 12:00:00")]],
    })
    test_df = pd.DataFrame({
        "ar_id": [1003],
        "t": [pd.Timestamp("2012-01-10 12:00:00")],
        "frames": [[pd.Timestamp("2012-01-10 12:00:00")]],
    })

    with pytest.raises(LeakageError, match="Future frame"):
        check_leakage(train_df, val_df, test_df)
