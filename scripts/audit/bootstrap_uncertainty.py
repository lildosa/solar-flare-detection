#!/usr/bin/env python3
"""AR-Level Cluster Bootstrap for Solar Flare Prediction Models.

Resamples Active Regions (HARPs) with replacement rather than individual samples,
capturing active-region clustering and temporal autocorrelation across 6-hour windows.

Computes 95% Cluster-Bootstrap Confidence Intervals for:
  - TSS (True Skill Statistic at frozen threshold)
  - PR-AUC (Precision-Recall Area Under Curve)
  - ROC-AUC (Receiver Operating Characteristic Area Under Curve)

Compares these cluster CIs against the seed-based CIs, highlighting that
cross-seed CIs reflect only algorithmic optimization variance, while AR cluster CIs
reflect the true domain sampling uncertainty across solar active regions.
"""

import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flare.data import SolarFlareDataset, SHARP_NUMERIC_COLUMNS
from flare.models import SolarFlarePredictor
from flare.metrics import compute_metrics


def get_model_predictions(
    variant_name: str,
    seed: int,
    cached_batches: List[Dict[str, torch.Tensor]],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Load model checkpoint and compute predictions on cached data."""
    run_dir = Path("runs") / variant_name / f"seed{seed}"
    with open(run_dir / "config.yaml", "r") as f:
        import yaml
        config = yaml.safe_load(f)
    with open(run_dir / "threshold.json", "r") as f:
        thresh_info = json.load(f)

    threshold = float(thresh_info["threshold"])
    variant = config.get("variant", "B")
    use_pil = bool(config.get("use_pil_attention", False) or variant == "D")
    use_sharp = bool(config.get("use_sharp_fusion", False) or variant in ["C", "D"])

    model = SolarFlarePredictor(
        variant=variant,
        use_sharp_fusion=use_sharp,
        use_pil_attention=use_pil,
    ).to(device)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    model.eval()

    probs = []
    labels = []
    with torch.no_grad():
        for b in cached_batches:
            images = b["images"].to(device)
            sharp = b["sharp"].to(device)
            pil = b["pil"].to(device) if use_pil else None
            y = b["label"].to(device)

            logits = model(images, sharp, pil)
            p = torch.sigmoid(logits).cpu().numpy()
            probs.extend(p)
            labels.extend(y.cpu().numpy())

    return np.array(probs, dtype=np.float32), np.array(labels, dtype=int), threshold


def ar_cluster_bootstrap(
    ar_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_bootstraps: int = 1000,
    random_state: int = 42,
) -> Dict[str, Tuple[float, float, float]]:
    """Perform AR-level cluster bootstrap resampling active regions with replacement."""
    rng = np.random.RandomState(random_state)
    unique_ars = np.unique(ar_ids)
    n_ars = len(unique_ars)

    # Pre-index samples per AR
    ar_indices = {ar: np.where(ar_ids == ar)[0] for ar in unique_ars}

    tss_list = []
    prauc_list = []
    rocauc_list = []

    attempts = 0
    while len(tss_list) < n_bootstraps and attempts < n_bootstraps * 3:
        attempts += 1
        # Resample ARs with replacement
        sampled_ars = rng.choice(unique_ars, size=n_ars, replace=True)
        # Gather all indices from sampled ARs
        idx_list = [ar_indices[ar] for ar in sampled_ars]
        boot_idx = np.concatenate(idx_list)

        y_b = y_true[boot_idx]
        p_b = y_prob[boot_idx]

        # Require at least 1 positive and 1 negative sample
        pos_sum = np.sum(y_b)
        if pos_sum == 0 or pos_sum == len(y_b):
            continue

        preds_b = (p_b >= threshold).astype(int)
        m = compute_metrics(y_b, preds_b, y_prob=p_b)
        tss_list.append(m["tss"])
        prauc_list.append(m["pr_auc"])
        rocauc_list.append(m["roc_auc"])

    def get_ci(vals):
        arr = np.array(vals)
        arr = arr[~np.isnan(arr)]
        mean = float(np.mean(arr))
        low = float(np.percentile(arr, 2.5))
        high = float(np.percentile(arr, 97.5))
        return mean, low, high

    return {
        "tss": get_ci(tss_list),
        "pr_auc": get_ci(prauc_list),
        "roc_auc": get_ci(rocauc_list),
    }


def main():
    device = torch.device("cpu")
    proc_dir = Path("data/processed")
    raw_dir = Path("data/raw")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    frames_df = pd.read_csv(raw_dir / "sharp_frames.csv")
    train_24h_df = pd.read_json(proc_dir / "train_24h.json")
    test_24h_df = pd.read_json(proc_dir / "test_24h.json")
    test_com_df = pd.read_json(proc_dir / "test_common_691.json")

    # Scaler from train
    train_ds = SolarFlareDataset(
        train_24h_df, frames_df, raw_dir=raw_dir, use_pil_attention=True, use_sharp_fusion=True
    )
    scaler = (train_ds.sharp_mean, train_ds.sharp_std)

    print("Preloading Full Test (24h) and Common Test (691) sets into memory...")
    test_full_ds = SolarFlareDataset(
        test_24h_df, frames_df, raw_dir=raw_dir, sharp_scaler=scaler, use_pil_attention=True, use_sharp_fusion=True
    )
    full_loader = DataLoader(test_full_ds, batch_size=128, shuffle=False)
    cached_full = [b for b in full_loader]
    ar_test_full = test_24h_df["ar_id"].to_numpy()

    test_com_ds = SolarFlareDataset(
        test_com_df, frames_df, raw_dir=raw_dir, sharp_scaler=scaler, use_pil_attention=True, use_sharp_fusion=True
    )
    com_loader = DataLoader(test_com_ds, batch_size=128, shuffle=False)
    cached_com = [b for b in com_loader]
    ar_test_com = test_com_df["ar_id"].to_numpy()

    variants_full = ["A_24h", "B_24h", "C_24h", "D_24h"]
    all_variants_common = ["A_24h", "B_24h", "C_24h", "D_24h", "D_48h", "D_72h"]

    results_table = []
    json_output = {"full_test_24h": {}, "common_test_691": {}}

    print("\n--- Evaluating Models and Computing AR Cluster Bootstrap (B=1000) ---")

    # 1. Full Test Set evaluation (Variants A, B, C, D)
    print("\n=== FULL TEST SET (N=1,107, 42 ARs, 35 Positives) ===")
    for var in variants_full:
        seed_tss_cis = []
        seed_prauc_cis = []
        seed_rocauc_cis = []
        seed_point_tss = []
        seed_point_prauc = []
        seed_point_rocauc = []

        all_seed_probs = []

        for seed in range(5):
            probs, labels, thresh = get_model_predictions(var, seed, cached_full, device)
            all_seed_probs.append(probs)

            # Standard point metrics
            preds = (probs >= thresh).astype(int)
            pt_m = compute_metrics(labels, preds, y_prob=probs)
            seed_point_tss.append(pt_m["tss"])
            seed_point_prauc.append(pt_m["pr_auc"])
            seed_point_rocauc.append(pt_m["roc_auc"])

            # Cluster bootstrap for this seed
            ci = ar_cluster_bootstrap(ar_test_full, labels, probs, thresh, n_bootstraps=1000, random_state=42 + seed)
            seed_tss_cis.append(ci["tss"])
            seed_prauc_cis.append(ci["pr_auc"])
            seed_rocauc_cis.append(ci["roc_auc"])

        # Ensemble / Mean prediction across 5 seeds
        mean_probs = np.mean(all_seed_probs, axis=0)
        # Use mean threshold across seeds
        avg_thresh = float(np.mean([json.load(open(f"runs/{var}/seed{s}/threshold.json"))["threshold"] for s in range(5)]))
        ens_ci = ar_cluster_bootstrap(ar_test_full, labels, mean_probs, avg_thresh, n_bootstraps=1000, random_state=100)

        # Average of per-seed cluster CIs
        avg_tss_low = float(np.mean([c[1] for c in seed_tss_cis]))
        avg_tss_high = float(np.mean([c[2] for c in seed_tss_cis]))
        avg_prauc_low = float(np.mean([c[1] for c in seed_prauc_cis]))
        avg_prauc_high = float(np.mean([c[2] for c in seed_prauc_cis]))
        avg_roc_low = float(np.mean([c[1] for c in seed_rocauc_cis]))
        avg_roc_high = float(np.mean([c[2] for c in seed_rocauc_cis]))

        # Seed optimization noise (mean +/- 1.96 * std / sqrt(5) or mean +/- std)
        seed_tss_mean, seed_tss_std = float(np.mean(seed_point_tss)), float(np.std(seed_point_tss, ddof=1))
        seed_prauc_mean, seed_prauc_std = float(np.mean(seed_point_prauc)), float(np.std(seed_point_prauc, ddof=1))
        seed_roc_mean, seed_roc_std = float(np.mean(seed_point_rocauc)), float(np.std(seed_point_rocauc, ddof=1))

        # 95% CI from seed optimization variation
        seed_tss_ci95 = (seed_tss_mean - 1.96 * seed_tss_std / np.sqrt(5), seed_tss_mean + 1.96 * seed_tss_std / np.sqrt(5))

        print(f"[{var}]")
        print(f"  TSS: Point = {seed_tss_mean:.3f} +/- {seed_tss_std:.3f} | Seed 95% CI = [{seed_tss_ci95[0]:.3f}, {seed_tss_ci95[1]:.3f}]")
        print(f"       AR Cluster Bootstrap 95% CI = [{avg_tss_low:.3f}, {avg_tss_high:.3f}]")
        print(f"  PR-AUC: Point = {seed_prauc_mean:.3f} +/- {seed_prauc_std:.3f} | AR Cluster CI = [{avg_prauc_low:.3f}, {avg_prauc_high:.3f}]")
        print(f"  ROC-AUC: Point = {seed_roc_mean:.3f} +/- {seed_roc_std:.3f} | AR Cluster CI = [{avg_roc_low:.3f}, {avg_roc_high:.3f}]")

        json_output["full_test_24h"][var] = {
            "tss": {"mean": seed_tss_mean, "seed_std": seed_tss_std, "seed_ci95": seed_tss_ci95, "cluster_ci95": [avg_tss_low, avg_tss_high]},
            "pr_auc": {"mean": seed_prauc_mean, "seed_std": seed_prauc_std, "cluster_ci95": [avg_prauc_low, avg_prauc_high]},
            "roc_auc": {"mean": seed_roc_mean, "seed_std": seed_roc_std, "cluster_ci95": [avg_roc_low, avg_roc_high]},
            "ensemble_cluster_ci95": ens_ci,
        }

        results_table.append({
            "set": "Full Test",
            "variant": var,
            "tss_mean": seed_tss_mean,
            "tss_seed_std": seed_tss_std,
            "tss_cluster_ci95": f"[{avg_tss_low:.3f}, {avg_tss_high:.3f}]",
            "prauc_mean": seed_prauc_mean,
            "prauc_seed_std": seed_prauc_std,
            "prauc_cluster_ci95": f"[{avg_prauc_low:.3f}, {avg_prauc_high:.3f}]",
            "roc_mean": seed_roc_mean,
            "roc_cluster_ci95": f"[{avg_roc_low:.3f}, {avg_roc_high:.3f}]",
        })

    # 2. Common Anchor Test Set evaluation (All 6 variants)
    print("\n=== COMMON ANCHOR TEST SET (N=691, 42 ARs, 25 Positives) ===")
    for var in all_variants_common:
        # For D_48h and D_72h, test loader uses slice
        window_h = 48 if "48h" in var else (72 if "72h" in var else 24)
        n_frames = window_h // 6

        # Sliced dataset for common test
        sliced_samples = []
        for s in test_com_df.to_dict(orient="records"):
            s_copy = dict(s)
            s_copy["frames"] = s["frames"][-n_frames:]
            sliced_samples.append(s_copy)
        sliced_df = pd.DataFrame(sliced_samples)

        use_pil = bool("D" in var)
        use_sharp = bool("C" in var or "D" in var)
        cur_ds = SolarFlareDataset(
            sliced_df, frames_df, raw_dir=raw_dir, sharp_scaler=scaler, use_pil_attention=use_pil, use_sharp_fusion=use_sharp
        )
        cur_loader = DataLoader(cur_ds, batch_size=128, shuffle=False)
        cached_var = [b for b in cur_loader]

        seed_tss_cis = []
        seed_prauc_cis = []
        seed_rocauc_cis = []
        seed_point_tss = []
        seed_point_prauc = []
        seed_point_rocauc = []

        all_seed_probs = []

        for seed in range(5):
            probs, labels, thresh = get_model_predictions(var, seed, cached_var, device)
            all_seed_probs.append(probs)

            preds = (probs >= thresh).astype(int)
            pt_m = compute_metrics(labels, preds, y_prob=probs)
            seed_point_tss.append(pt_m["tss"])
            seed_point_prauc.append(pt_m["pr_auc"])
            seed_point_rocauc.append(pt_m["roc_auc"])

            ci = ar_cluster_bootstrap(ar_test_com, labels, probs, thresh, n_bootstraps=1000, random_state=42 + seed)
            seed_tss_cis.append(ci["tss"])
            seed_prauc_cis.append(ci["pr_auc"])
            seed_rocauc_cis.append(ci["roc_auc"])

        avg_tss_low = float(np.mean([c[1] for c in seed_tss_cis]))
        avg_tss_high = float(np.mean([c[2] for c in seed_tss_cis]))
        avg_prauc_low = float(np.mean([c[1] for c in seed_prauc_cis]))
        avg_prauc_high = float(np.mean([c[2] for c in seed_prauc_cis]))
        avg_roc_low = float(np.mean([c[1] for c in seed_rocauc_cis]))
        avg_roc_high = float(np.mean([c[2] for c in seed_rocauc_cis]))

        seed_tss_mean, seed_tss_std = float(np.mean(seed_point_tss)), float(np.std(seed_point_tss, ddof=1))
        seed_prauc_mean, seed_prauc_std = float(np.mean(seed_point_prauc)), float(np.std(seed_point_prauc, ddof=1))
        seed_roc_mean, seed_roc_std = float(np.mean(seed_point_rocauc)), float(np.std(seed_point_rocauc, ddof=1))

        print(f"[{var}]")
        print(f"  Common TSS: Point = {seed_tss_mean:.3f} +/- {seed_tss_std:.3f}")
        print(f"              AR Cluster Bootstrap 95% CI = [{avg_tss_low:.3f}, {avg_tss_high:.3f}]")
        print(f"  Common PR-AUC: Point = {seed_prauc_mean:.3f} +/- {seed_prauc_std:.3f} | AR Cluster CI = [{avg_prauc_low:.3f}, {avg_prauc_high:.3f}]")
        print(f"  Common ROC-AUC: Point = {seed_roc_mean:.3f} +/- {seed_roc_std:.3f} | AR Cluster CI = [{avg_roc_low:.3f}, {avg_roc_high:.3f}]")

        json_output["common_test_691"][var] = {
            "tss": {"mean": seed_tss_mean, "seed_std": seed_tss_std, "cluster_ci95": [avg_tss_low, avg_tss_high]},
            "pr_auc": {"mean": seed_prauc_mean, "seed_std": seed_prauc_std, "cluster_ci95": [avg_prauc_low, avg_prauc_high]},
            "roc_auc": {"mean": seed_roc_mean, "seed_std": seed_roc_std, "cluster_ci95": [avg_roc_low, avg_roc_high]},
        }

        results_table.append({
            "set": "Common Test",
            "variant": var,
            "tss_mean": seed_tss_mean,
            "tss_seed_std": seed_tss_std,
            "tss_cluster_ci95": f"[{avg_tss_low:.3f}, {avg_tss_high:.3f}]",
            "prauc_mean": seed_prauc_mean,
            "prauc_seed_std": seed_prauc_std,
            "prauc_cluster_ci95": f"[{avg_prauc_low:.3f}, {avg_prauc_high:.3f}]",
            "roc_mean": seed_roc_mean,
            "roc_cluster_ci95": f"[{avg_roc_low:.3f}, {avg_roc_high:.3f}]",
        })

    # Save output
    df_res = pd.DataFrame(results_table)
    df_res.to_csv(results_dir / "cluster_bootstrap_summary.csv", index=False)
    with open(results_dir / "cluster_bootstrap_ci.json", "w") as f:
        json.dump(json_output, f, indent=2)

    print(f"\nSaved cluster bootstrap results to {results_dir}/cluster_bootstrap_*.csv and .json")


if __name__ == "__main__":
    main()
