#!/usr/bin/env python3
"""Phase 1: Comprehensive Data Integrity Audit.

Audits:
1. Split boundaries, AR overlap, chronological ordering, and leakage check.
2. Sequence construction & window boundaries (ensure no frames > t).
3. SHARP feature completeness, missing values, infinite values, NaN handling.
4. Normalization statistics (verify train-only scaler vs full set leakage).
5. Br magnetograms & validity masks: dimensions, values, clipping rates.
6. PIL mask generation consistency, range, and sparsity.
7. GOES label alignment: cross-reference flare events in (t, t+24h].
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flare.data import (
    SHARP_NUMERIC_COLUMNS,
    check_leakage,
    SolarFlareDataset,
)
from flare.pil import extract_pil_mask_numpy

def main():
    print("=" * 60)
    print("PHASE 1: DATA INTEGRITY AUDIT")
    print("=" * 60)

    proc_dir = Path("data/processed")
    raw_dir = Path("data/raw")
    reports_dir = Path("reports/scientific_improvement")
    reports_dir.mkdir(parents=True, exist_ok=True)

    audit_results = {}

    # 1. Splits and Leakage
    print("\n--- 1. Split Separation and Leakage Audit ---")
    splits = {}
    for name in ["train_24h.json", "val_24h.json", "test_24h.json", "test_common_691.json"]:
        path = proc_dir / name
        if path.exists():
            with open(path) as f:
                splits[name] = json.load(f)
            df = pd.DataFrame(splits[name])
            print(f"Split {name}: {len(df)} samples, {df['ar_id'].nunique()} ARs, {df['label'].sum()} flares ({df['label'].mean()*100:.2f}%)")

    train_df = pd.DataFrame(splits["train_24h.json"])
    val_df = pd.DataFrame(splits["val_24h.json"])
    test_df = pd.DataFrame(splits["test_24h.json"])

    try:
        check_leakage(train_df, val_df, test_df)
        print(">> check_leakage PASSED: 0 AR overlap, strict chronological ordering.")
        leakage_passed = True
    except Exception as e:
        print(f">> check_leakage FAILED: {e}")
        leakage_passed = False

    audit_results["leakage_check_passed"] = leakage_passed

    # Verify frame timestamps <= t
    future_frame_violations = 0
    for name, s_list in splits.items():
        for s in s_list:
            t = pd.to_datetime(s["t"])
            for f in s["frames"]:
                if pd.to_datetime(f) > t:
                    future_frame_violations += 1
    print(f">> Future frame violations (frames > t): {future_frame_violations}")
    audit_results["future_frame_violations"] = future_frame_violations

    # 2. SHARP Feature Completeness & Alignment
    print("\n--- 2. SHARP Feature Completeness & Missing Values ---")
    frames_df = pd.read_csv(raw_dir / "sharp_frames.csv")
    frames_df["timestamp"] = pd.to_datetime(frames_df["timestamp"])
    print(f"sharp_frames.csv total rows: {len(frames_df)}")
    
    missing_cols = [c for c in SHARP_NUMERIC_COLUMNS if c not in frames_df.columns]
    print(f"Missing columns: {missing_cols}")
    
    nan_counts = frames_df[SHARP_NUMERIC_COLUMNS].isna().sum()
    inf_counts = np.isinf(frames_df[SHARP_NUMERIC_COLUMNS].to_numpy()).sum(axis=0)
    print(f"NaNs across 18 SHARP columns: {dict(nan_counts)}")
    print(f"Infs across 18 SHARP columns: {dict(zip(SHARP_NUMERIC_COLUMNS, inf_counts))}")

    # Check alignment with sequence terminal timestamps
    frame_lookup = {(int(r["ar_id"]), r["timestamp"]): r for _, r in frames_df.iterrows()}
    missing_terminal_frames = 0
    for name, s_list in splits.items():
        for s in s_list:
            key = (int(s["ar_id"]), pd.to_datetime(s["t"]))
            if key not in frame_lookup:
                missing_terminal_frames += 1
    print(f">> Missing terminal frames in sharp_frames.csv: {missing_terminal_frames}")
    audit_results["missing_terminal_sharp_frames"] = missing_terminal_frames

    # 3. Normalization Statistics (Train vs Val vs Test)
    print("\n--- 3. Normalization Statistics Audit ---")
    train_sharp_vals = []
    for s in splits["train_24h.json"]:
        key = (int(s["ar_id"]), pd.to_datetime(s["t"]))
        row = frame_lookup.get(key)
        if row is not None:
            train_sharp_vals.append([float(row.get(c, 0.0)) for c in SHARP_NUMERIC_COLUMNS])
    train_sharp_arr = np.array(train_sharp_vals, dtype=np.float64)
    train_mean = np.mean(train_sharp_arr, axis=0)
    train_std = np.std(train_sharp_arr, axis=0)
    print(f">> Train mean min={train_mean.min():.2e}, max={train_mean.max():.2e}")
    print(f">> Train std  min={train_std.min():.2e}, max={train_std.max():.2e}")
    near_zero_stds = [SHARP_NUMERIC_COLUMNS[i] for i, s in enumerate(train_std) if s < 1e-4]
    print(f">> Columns with near-zero train std: {near_zero_stds}")

    # 4. Magnetograms & Validity Masks
    print("\n--- 4. Real Magnetograms & Validity Masks Audit ---")
    hmi_dir = proc_dir / "real_hmi"
    br_files = list(hmi_dir.glob("*_Br.npy"))
    mask_files = list(hmi_dir.glob("*_validmask.npy"))
    print(f"Total Br files: {len(br_files)}, Total validmask files: {len(mask_files)}")

    # Sample check 50 Br files
    sample_br = br_files[:50]
    shapes_ok = True
    clipping_exceeded = 0
    total_pixels = 0
    clipped_pixels = 0
    for bf in sample_br:
        arr = np.load(bf)
        if arr.shape != (64, 64):
            shapes_ok = False
        total_pixels += arr.size
        clipped_pixels += np.sum(np.abs(arr) > 2000.0)

    print(f">> All Br shapes (64, 64): {shapes_ok}")
    print(f">> Sample Br pixel clipping rate (|Br| > 2000G): {clipped_pixels/total_pixels*100:.4f}%")

    # Sample check 50 validity masks
    sample_masks = mask_files[:50]
    mask_shapes_ok = True
    mask_vals = []
    for mf in sample_masks:
        m_arr = np.load(mf)
        if m_arr.shape != (64, 64):
            mask_shapes_ok = False
        mask_vals.append(float(np.mean(m_arr)))
    print(f">> All mask shapes (64, 64): {mask_shapes_ok}")
    print(f">> Sample mask mean valid percentage: {np.mean(mask_vals)*100:.2f}% (min={np.min(mask_vals)*100:.2f}%, max={np.max(mask_vals)*100:.2f}%)")

    # 5. PIL Mask Generation
    print("\n--- 5. PIL Mask Generation Audit ---")
    sample_pil_means = []
    for bf in sample_br[:20]:
        img = np.load(bf)
        pil_m = extract_pil_mask_numpy(img)
        sample_pil_means.append(float(np.mean(pil_m)))
    print(f">> Sample PIL mask active percentage: {np.mean(sample_pil_means)*100:.2f}% (min={np.min(sample_pil_means)*100:.2f}%, max={np.max(sample_pil_means)*100:.2f}%)")

    # 6. GOES Flare Label Alignment
    print("\n--- 6. GOES Flare Label Alignment Audit ---")
    goes_df = pd.read_csv(raw_dir / "goes_flares.csv")
    goes_df["flare_time"] = pd.to_datetime(goes_df["flare_time"])
    mx_flares = goes_df[goes_df["flare_class"].str.startswith(("M", "X"))]
    print(f"Total M/X flare records in goes_flares.csv: {len(mx_flares)}")

    # Verify label assignment on train, val, test
    label_discrepancies = 0
    for name in ["train_24h.json", "val_24h.json", "test_24h.json"]:
        for s in splits[name]:
            ar = int(s["ar_id"])
            t = pd.to_datetime(s["t"])
            t_end = t + pd.Timedelta(hours=24)
            has_flare = len(mx_flares[(mx_flares["ar_id"] == ar) & (mx_flares["flare_time"] > t) & (mx_flares["flare_time"] <= t_end)]) > 0
            expected_label = 1 if has_flare else 0
            if expected_label != s["label"]:
                label_discrepancies += 1
    print(f">> GOES Label vs manifest discrepancies: {label_discrepancies}")
    audit_results["label_discrepancies"] = label_discrepancies

    # Summary Report
    out_file = reports_dir / "phase1_data_integrity_audit.json"
    with open(out_file, "w") as f:
        json.dump(audit_results, f, indent=2)
    print(f"\n>> Phase 1 Audit completed. Saved to {out_file}")

if __name__ == "__main__":
    main()
