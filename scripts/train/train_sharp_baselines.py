#!/usr/bin/env python3
"""Train cheap tabular baselines on 18 SHARP parameters.

Models:
  - Logistic Regression (L2 regularized)
  - Linear SVM (Calibrated / Platt scaling)
  - SVM with RBF kernel
  - Random Forest (100 trees)
  - Climatology baseline (train-set positive prevalence)
  - Persistence baseline (flare occurrence in preceding 24h)

Protocol:
  - Input features: 18 physical SHARP parameters at terminal frame t.
  - Standardization: StandardScaler fitted strictly on train_24h.
  - Threshold tuning: Decision threshold tau in [0.05, 0.95] (step 0.01) tuned
    strictly on validation set to maximize validation TSS, then frozen.
  - Evaluation: Evaluated on Full Test (1,107 samples) and Common Anchor Test (691 samples).
  - Reproducibility: Seeded, CPU-only, completes in seconds.
"""

import json
import sys
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

from flare.data import SHARP_NUMERIC_COLUMNS
from flare.metrics import compute_metrics
from flare.train import find_optimal_threshold


def load_splits_and_sharp(proc_dir: Path, raw_dir: Path):
    """Load sequence manifests and align with 18 SHARP parameters."""
    frames_df = pd.read_csv(raw_dir / "sharp_frames.csv")
    frames_df["timestamp"] = pd.to_datetime(frames_df["timestamp"])
    frame_lookup = {(int(r["ar_id"]), r["timestamp"]): r for _, r in frames_df.iterrows()}

    def extract_split(json_path: Path):
        with open(json_path, "r") as f:
            samples = json.load(f)
        X, y, ar_ids, times = [], [], [], []
        for s in samples:
            ar = int(s["ar_id"])
            t = pd.to_datetime(s["t"])
            row = frame_lookup.get((ar, t))
            if row is not None:
                vals = [float(row.get(c, 0.0)) for c in SHARP_NUMERIC_COLUMNS]
            else:
                vals = [0.0] * len(SHARP_NUMERIC_COLUMNS)
            X.append(vals)
            y.append(int(s["label"]))
            ar_ids.append(ar)
            times.append(t)
        return (
            np.array(X, dtype=np.float32),
            np.array(y, dtype=int),
            np.array(ar_ids, dtype=int),
            times,
        )

    X_train, y_train, ar_train, t_train = extract_split(proc_dir / "train_24h.json")
    X_val, y_val, ar_val, t_val = extract_split(proc_dir / "val_24h.json")
    X_test_full, y_test_full, ar_test_full, t_test_full = extract_split(proc_dir / "test_24h.json")
    X_test_691, y_test_691, ar_test_691, t_test_691 = extract_split(proc_dir / "test_common_691.json")

    return {
        "train": (X_train, y_train, ar_train, t_train),
        "val": (X_val, y_val, ar_val, t_val),
        "test_full": (X_test_full, y_test_full, ar_test_full, t_test_full),
        "test_691": (X_test_691, y_test_691, ar_test_691, t_test_691),
    }


def compute_persistence(ar_ids, times, y_true, raw_dir: Path):
    """Persistence baseline: predict flare if AR produced M/X flare in preceding 24h."""
    goes_df = pd.read_csv(raw_dir / "goes_flares.csv")
    goes_df["flare_time"] = pd.to_datetime(goes_df["flare_time"])
    mx_flares = goes_df[goes_df["flare_class"].str.startswith(("M", "X"))]

    preds = []
    for ar, t in zip(ar_ids, times):
        t_start = t - pd.Timedelta(hours=24)
        matches = mx_flares[
            (mx_flares["ar_id"] == ar)
            & (mx_flares["flare_time"] > t_start)
            & (mx_flares["flare_time"] <= t)
        ]
        preds.append(1 if len(matches) > 0 else 0)

    preds = np.array(preds, dtype=int)
    probs = preds.astype(float)
    metrics = compute_metrics(y_true, preds, y_prob=probs)
    metrics["threshold"] = 0.5
    return metrics, probs


def compute_climatology(y_train, y_test):
    """Climatology baseline: predict constant training set flare prevalence."""
    base_rate = float(np.mean(y_train))
    probs = np.full(len(y_test), base_rate, dtype=float)
    # At any threshold above base_rate, prediction is all zeros
    preds = np.zeros(len(y_test), dtype=int)
    metrics = compute_metrics(y_test, preds, y_prob=probs)
    metrics["threshold"] = base_rate
    return metrics, probs


def main():
    proc_dir = Path("data/processed")
    raw_dir = Path("data/raw")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading datasets and extracting 18 SHARP parameters...")
    data = load_splits_and_sharp(proc_dir, raw_dir)

    X_train, y_train, ar_tr, t_tr = data["train"]
    X_val, y_val, ar_val, t_val = data["val"]
    X_test, y_test, ar_test, t_test = data["test_full"]
    X_com, y_com, ar_com, t_com = data["test_691"]

    print(f"Train: {X_train.shape}, {y_train.sum()} flares ({y_train.mean()*100:.2f}%)")
    print(f"Val:   {X_val.shape}, {y_val.sum()} flares ({y_val.mean()*100:.2f}%)")
    print(f"Full Test:   {X_test.shape}, {y_test.sum()} flares ({y_test.mean()*100:.2f}%)")
    print(f"Common Test: {X_com.shape}, {y_com.sum()} flares ({y_com.mean()*100:.2f}%)")

    # Fit scaler strictly on train
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    X_com_s = scaler.transform(X_com)

    # Candidate models
    models = {
        "Logistic Regression (C=0.1)": LogisticRegression(C=0.1, max_iter=1000, random_state=42),
        "Linear SVM (C=0.01)": CalibratedClassifierCV(SVC(C=0.01, kernel="linear", random_state=42)),
        "SVM (RBF, C=0.1)": CalibratedClassifierCV(SVC(C=0.1, kernel="rbf", random_state=42)),
        "Random Forest (100 trees)": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
    }

    full_results = []
    common_results = []

    print("\n--- Training Models and Evaluating on Validation Set ---")
    for name, clf in models.items():
        clf.fit(X_train_s, y_train)

        # Tune threshold on validation set
        val_probs = clf.predict_proba(X_val_s)[:, 1]
        best_tau, val_tss = find_optimal_threshold(y_val, val_probs)

        # Full Test evaluation
        test_probs = clf.predict_proba(X_test_s)[:, 1]
        test_preds = (test_probs >= best_tau).astype(int)
        m_full = compute_metrics(y_test, test_preds, y_prob=test_probs)
        m_full["model"] = name
        m_full["threshold"] = best_tau
        m_full["val_tss"] = val_tss
        full_results.append(m_full)

        # Common Test evaluation
        com_probs = clf.predict_proba(X_com_s)[:, 1]
        com_preds = (com_probs >= best_tau).astype(int)
        m_com = compute_metrics(y_com, com_preds, y_prob=com_probs)
        m_com["model"] = name
        m_com["threshold"] = best_tau
        m_com["val_tss"] = val_tss
        common_results.append(m_com)

    # Persistence baseline
    m_pers_full, _ = compute_persistence(ar_test, t_test, y_test, raw_dir)
    m_pers_full["model"] = "Persistence Baseline"
    m_pers_full["val_tss"] = np.nan
    full_results.append(m_pers_full)

    m_pers_com, _ = compute_persistence(ar_com, t_com, y_com, raw_dir)
    m_pers_com["model"] = "Persistence Baseline"
    m_pers_com["val_tss"] = np.nan
    common_results.append(m_pers_com)

    # Climatology baseline
    m_clim_full, _ = compute_climatology(y_train, y_test)
    m_clim_full["model"] = "Climatology Baseline"
    m_clim_full["val_tss"] = np.nan
    full_results.append(m_clim_full)

    m_clim_com, _ = compute_climatology(y_train, y_com)
    m_clim_com["model"] = "Climatology Baseline"
    m_clim_com["val_tss"] = np.nan
    common_results.append(m_clim_com)

    # Convert to DataFrames
    cols = [
        "model", "threshold", "val_tss", "tss", "hss", "recall",
        "precision", "far_ratio", "far_rate", "pr_auc", "roc_auc"
    ]
    df_full = pd.DataFrame(full_results)[cols]
    df_com = pd.DataFrame(common_results)[cols]

    print("\n================ FULL TEST SET (N=1,107, 35 Flares) ================")
    print(df_full.to_string(index=False))

    print("\n============= COMMON ANCHOR TEST SET (N=691, 25 Flares) =============")
    print(df_com.to_string(index=False))

    # Save to CSV and JSON
    df_full.to_csv(results_dir / "sharp_baselines_full_test.csv", index=False)
    df_com.to_csv(results_dir / "sharp_baselines_common_test.csv", index=False)

    with open(results_dir / "sharp_baselines.json", "w") as f:
        json.dump({"full_test": full_results, "common_test": common_results}, f, indent=2)

    print(f"\nSaved baselines to {results_dir}/sharp_baselines_*.csv and .json")


if __name__ == "__main__":
    main()
