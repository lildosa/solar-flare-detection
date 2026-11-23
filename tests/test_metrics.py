"""Tests for Table II metrics with hand-computed confusion matrices."""

import pytest
import numpy as np
from flare.metrics import metrics_from_counts, compute_metrics


def test_hand_computed_matrix():
    # TP=40, FP=10, FN=10, TN=140
    m = metrics_from_counts(tp=40, fp=10, fn=10, tn=140)

    assert m["tp"] == 40
    assert m["fp"] == 10
    assert m["fn"] == 10
    assert m["tn"] == 140

    assert pytest.approx(m["recall"], rel=1e-5) == 0.8
    assert pytest.approx(m["precision"], rel=1e-5) == 0.8
    assert pytest.approx(m["far_ratio"], rel=1e-5) == 0.2
    assert pytest.approx(m["far_rate"], rel=1e-5) == 1.0 / 15.0
    assert pytest.approx(m["tss"], rel=1e-5) == 11.0 / 15.0
    assert pytest.approx(m["hss"], rel=1e-5) == 11.0 / 15.0


def test_perfect_classifier():
    m = metrics_from_counts(tp=50, fp=0, fn=0, tn=50)
    assert m["recall"] == 1.0
    assert m["precision"] == 1.0
    assert m["far_ratio"] == 0.0
    assert m["far_rate"] == 0.0
    assert m["tss"] == 1.0
    assert m["hss"] == 1.0


def test_all_negative_predictions():
    m = metrics_from_counts(tp=0, fp=0, fn=20, tn=80)
    assert m["recall"] == 0.0
    assert m["precision"] == 0.0
    assert m["far_ratio"] == 0.0
    assert m["far_rate"] == 0.0
    assert m["tss"] == 0.0
    assert m["hss"] == 0.0


def test_compute_metrics_from_arrays():
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 1, 0])
    # TP: indices 0, 4 -> 2
    # FN: index 1 -> 1
    # FP: index 3 -> 1
    # TN: indices 2, 5 -> 2
    m = compute_metrics(y_true, y_pred)
    assert m["tp"] == 2
    assert m["fn"] == 1
    assert m["fp"] == 1
    assert m["tn"] == 2
    assert pytest.approx(m["recall"]) == 2.0 / 3.0
    assert pytest.approx(m["precision"]) == 2.0 / 3.0
    assert pytest.approx(m["far_ratio"]) == 1.0 / 3.0
    assert pytest.approx(m["far_rate"]) == 1.0 / 3.0
    assert pytest.approx(m["tss"]) == (2.0 / 3.0) - (1.0 / 3.0)
