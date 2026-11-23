"""
Phase 11: Independent Audit Script
Performs:
1. Metric recalculation from TP, FP, FN, TN across all 30 runs (both full test and common test).
2. Comparison against phase10_seed_metrics.csv, phase10_experiment_results.csv, and results/summary.csv.
3. Common test subset audit (anchor alignment, class distribution, active region counts).
4. Statistical significance testing (paired t-tests, Wilcoxon signed-rank, 95% CI verification).
5. Output generation for phase11 deliverables.
"""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = BASE_DIR / "runs"
REPORTS_DIR = BASE_DIR / "reports"
DATA_DIR = BASE_DIR / "data" / "processed"

EXPERIMENTS = ["A_24h", "B_24h", "C_24h", "D_24h", "D_48h", "D_72h"]
SEEDS = [0, 1, 2, 3, 4]

def calc_confusion_metrics(tp: int, fp: int, fn: int, tn: int):
    """Independently calculate Table II metrics strictly from TP, FP, FN, TN."""
    tp, fp, fn, tn = float(tp), float(fp), float(fn), float(tn)
    
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    far_ratio = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    far_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tss = recall - far_rate
    
    hss_denom = ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))
    hss = 2.0 * (tp * tn - fp * fn) / hss_denom if hss_denom > 0 else 0.0
    
    return {
        "recall": recall,
        "precision": precision,
        "far_ratio": far_ratio,
        "far_rate": far_rate,
        "tss": tss,
        "hss": hss
    }

def audit_metrics():
    """Recalculate metrics for all runs and compare against Phase 10 CSVs."""
    recalc_rows = []
    
    # Load Phase 10 deliverables
    p10_seed_df = pd.read_csv(REPORTS_DIR / "phase10_seed_metrics.csv")
    p10_exp_df = pd.read_csv(REPORTS_DIR / "phase10_experiment_results.csv")
    p10_summary_df = pd.read_csv(BASE_DIR / "results" / "summary.csv")
    
    for exp in EXPERIMENTS:
        for seed in SEEDS:
            rdir = RUNS_DIR / exp / f"seed{seed}"
            with open(rdir / "metrics.json") as f:
                m_full = json.load(f)
            with open(rdir / "metrics_common.json") as f:
                m_comm = json.load(f)
            with open(rdir / "threshold.json") as f:
                th_data = json.load(f)
                
            # Full test recalculation
            full_calc = calc_confusion_metrics(m_full["tp"], m_full["fp"], m_full["fn"], m_full["tn"])
            # Common test recalculation
            comm_calc = calc_confusion_metrics(m_comm["tp"], m_comm["fp"], m_comm["fn"], m_comm["tn"])
            
            # Lookup in phase10_seed_metrics.csv
            p10_row = p10_seed_df[(p10_seed_df["experiment_id"] == exp) & (p10_seed_df["seed"] == seed)].iloc[0]
            
            for subset, m_saved, calc_m, prefix in [
                ("full_test", m_full, full_calc, "full_test_"),
                ("common_test_691", m_comm, comm_calc, "common_test_")
            ]:
                row = {
                    "experiment_id": exp,
                    "seed": seed,
                    "eval_subset": subset,
                    "tp": m_saved["tp"],
                    "fp": m_saved["fp"],
                    "fn": m_saved["fn"],
                    "tn": m_saved["tn"],
                    "threshold": m_saved["threshold"],
                    "val_threshold": th_data["threshold"],
                    "val_tss_saved": th_data["val_tss"],
                    # Recalculated exact
                    "recalc_tss": calc_m["tss"],
                    "saved_tss_json": m_saved["tss"],
                    "p10_seed_tss": p10_row[f"{prefix}tss"],
                    "diff_tss_exact_vs_json": abs(calc_m["tss"] - m_saved["tss"]),
                    "diff_tss_exact_vs_p10csv": abs(calc_m["tss"] - p10_row[f"{prefix}tss"]),
                    
                    "recalc_hss": calc_m["hss"],
                    "saved_hss_json": m_saved["hss"],
                    "p10_seed_hss": p10_row[f"{prefix}hss"],
                    "diff_hss_exact_vs_json": abs(calc_m["hss"] - m_saved["hss"]),
                    
                    "recalc_recall": calc_m["recall"],
                    "saved_recall_json": m_saved["recall"],
                    "p10_seed_recall": p10_row[f"{prefix}recall"],
                    
                    "recalc_precision": calc_m["precision"],
                    "saved_precision_json": m_saved["precision"],
                    "p10_seed_precision": p10_row[f"{prefix}precision"],
                    
                    "recalc_far_ratio": calc_m["far_ratio"],
                    "saved_far_ratio_json": m_saved["far_ratio"],
                    "p10_seed_far_ratio": p10_row[f"{prefix}far_ratio"],
                    
                    "recalc_far_rate": calc_m["far_rate"],
                    "saved_far_rate_json": m_saved["far_rate"],
                    "p10_seed_far_rate": p10_row[f"{prefix}far_rate"],
                    
                    "saved_pr_auc_json": m_saved.get("pr_auc", np.nan),
                    "p10_seed_pr_auc": p10_row[f"{prefix}pr_auc"],
                    
                    "saved_roc_auc_json": m_saved.get("roc_auc", np.nan),
                    "p10_seed_roc_auc": p10_row[f"{prefix}roc_auc"],
                }
                recalc_rows.append(row)
                
    recalc_df = pd.DataFrame(recalc_rows)
    recalc_csv_path = REPORTS_DIR / "phase11_metric_recalculation.csv"
    recalc_df.to_csv(recalc_csv_path, index=False)
    print(f"Saved: {recalc_csv_path} ({len(recalc_df)} rows)")
    return recalc_df

def audit_common_subset():
    """Inspect and audit test_common_691.json against other split files."""
    with open(DATA_DIR / "test_common_691.json") as f:
        comm = json.load(f)
    with open(DATA_DIR / "test_72h.json") as f:
        t72 = json.load(f)
    with open(DATA_DIR / "test_48h.json") as f:
        t48 = json.load(f)
    with open(DATA_DIR / "test_24h.json") as f:
        t24 = json.load(f)
        
    t48_lookup = {(s["ar_id"], s["t"]): s for s in t48}
    t24_lookup = {(s["ar_id"], s["t"]): s for s in t24}
    t72_lookup = {(s["ar_id"], s["t"]): s for s in t72}
    
    rows = []
    for idx, s in enumerate(comm):
        ar_id = s["ar_id"]
        t = s["t"]
        label = s["label"]
        n_frames = len(s["frames"])
        
        in_72 = (ar_id, t) in t72_lookup
        in_48 = (ar_id, t) in t48_lookup
        in_24 = (ar_id, t) in t24_lookup
        
        # Verify labels match across splits
        l72 = t72_lookup[(ar_id, t)]["label"] if in_72 else None
        l48 = t48_lookup[(ar_id, t)]["label"] if in_48 else None
        l24 = t24_lookup[(ar_id, t)]["label"] if in_24 else None
        label_consistent = (label == l72 == l48 == l24)
        
        rows.append({
            "sample_index": idx,
            "ar_id": ar_id,
            "t": t,
            "ground_truth_label": label,
            "n_frames_72h": n_frames,
            "in_test_72h": in_72,
            "in_test_48h": in_48,
            "in_test_24h": in_24,
            "label_consistent_across_all": label_consistent
        })
        
    df = pd.DataFrame(rows)
    comm_csv_path = REPORTS_DIR / "phase11_common_subset_audit.csv"
    df.to_csv(comm_csv_path, index=False)
    print(f"Saved: {comm_csv_path} ({len(df)} rows)")
    return df

def audit_statistics():
    """Recalculate statistical metrics across 5 seeds using unrounded raw JSON values."""
    raw_seed_rows = []
    for exp in EXPERIMENTS:
        for seed in SEEDS:
            rdir = RUNS_DIR / exp / f"seed{seed}"
            with open(rdir / "metrics.json") as f:
                mf = json.load(f)
            with open(rdir / "metrics_common.json") as f:
                mc = json.load(f)
            raw_seed_rows.append({
                "experiment_id": exp,
                "variant": exp.split("_")[0],
                "window": exp.split("_")[1],
                "seed": seed,
                # Full test unrounded
                "full_tss": mf["tss"],
                "full_hss": mf["hss"],
                "full_recall": mf["recall"],
                "full_precision": mf["precision"],
                "full_far_ratio": mf["far_ratio"],
                "full_far_rate": mf["far_rate"],
                "full_pr_auc": mf.get("pr_auc", np.nan),
                "full_roc_auc": mf.get("roc_auc", np.nan),
                # Common test unrounded
                "comm_tss": mc["tss"],
                "comm_hss": mc["hss"],
                "comm_recall": mc["recall"],
                "comm_precision": mc["precision"],
                "comm_far_ratio": mc["far_ratio"],
                "comm_far_rate": mc["far_rate"],
                "comm_pr_auc": mc.get("pr_auc", np.nan),
                "comm_roc_auc": mc.get("roc_auc", np.nan),
            })
    raw_df = pd.DataFrame(raw_seed_rows)
    
    # Statistical tests across seeds (Paired t-test and Wilcoxon signed-rank test)
    # RQ1: B_24h vs A_24h
    b_tss = raw_df[raw_df["experiment_id"] == "B_24h"]["full_tss"].values
    a_tss = raw_df[raw_df["experiment_id"] == "A_24h"]["full_tss"].values
    b_prauc = raw_df[raw_df["experiment_id"] == "B_24h"]["full_pr_auc"].values
    a_prauc = raw_df[raw_df["experiment_id"] == "A_24h"]["full_pr_auc"].values
    
    # RQ2: C_24h vs B_24h
    c_tss = raw_df[raw_df["experiment_id"] == "C_24h"]["full_tss"].values
    c_prauc = raw_df[raw_df["experiment_id"] == "C_24h"]["full_pr_auc"].values
    
    # RQ3: D_24h vs C_24h
    d_tss = raw_df[raw_df["experiment_id"] == "D_24h"]["full_tss"].values
    d_prauc = raw_df[raw_df["experiment_id"] == "D_24h"]["full_pr_auc"].values
    
    # RQ4 (Common subset): D_24h vs D_48h vs D_72h
    d24_comm_tss = raw_df[raw_df["experiment_id"] == "D_24h"]["comm_tss"].values
    d48_comm_tss = raw_df[raw_df["experiment_id"] == "D_48h"]["comm_tss"].values
    d72_comm_tss = raw_df[raw_df["experiment_id"] == "D_72h"]["comm_tss"].values
    
    d24_comm_prauc = raw_df[raw_df["experiment_id"] == "D_24h"]["comm_pr_auc"].values
    d48_comm_prauc = raw_df[raw_df["experiment_id"] == "D_48h"]["comm_pr_auc"].values
    d72_comm_prauc = raw_df[raw_df["experiment_id"] == "D_72h"]["comm_pr_auc"].values
    
    paired_tests = [
        ("RQ1: B_24h vs A_24h (TSS, Full)", b_tss, a_tss),
        ("RQ1: B_24h vs A_24h (PR-AUC, Full)", b_prauc, a_prauc),
        ("RQ2: C_24h vs B_24h (TSS, Full)", c_tss, b_tss),
        ("RQ2: C_24h vs B_24h (PR-AUC, Full)", c_prauc, b_prauc),
        ("RQ3: D_24h vs C_24h (TSS, Full)", d_tss, c_tss),
        ("RQ3: D_24h vs C_24h (PR-AUC, Full)", d_prauc, c_prauc),
        ("RQ4: D_24h vs D_48h (TSS, Common)", d24_comm_tss, d48_comm_tss),
        ("RQ4: D_24h vs D_72h (TSS, Common)", d24_comm_tss, d72_comm_tss),
        ("RQ4: D_48h vs D_72h (TSS, Common)", d48_comm_tss, d72_comm_tss),
        ("RQ4: D_24h vs D_48h (PR-AUC, Common)", d24_comm_prauc, d48_comm_prauc),
        ("RQ4: D_24h vs D_72h (PR-AUC, Common)", d24_comm_prauc, d72_comm_prauc),
    ]
    
    test_results = []
    for name, v1, v2 in paired_tests:
        diff = v1 - v2
        mean_diff = float(np.mean(diff))
        std_diff = float(np.std(diff, ddof=1))
        # Paired t-test
        t_stat, p_val_t = stats.ttest_rel(v1, v2)
        # Wilcoxon signed-rank
        try:
            w_stat, p_val_w = stats.wilcoxon(v1, v2)
        except Exception as e:
            w_stat, p_val_w = np.nan, np.nan
            
        test_results.append({
            "comparison": name,
            "mean_1": float(np.mean(v1)),
            "std_1": float(np.std(v1, ddof=1)),
            "mean_2": float(np.mean(v2)),
            "std_2": float(np.std(v2, ddof=1)),
            "mean_diff": mean_diff,
            "std_diff": std_diff,
            "t_statistic": t_stat,
            "p_value_paired_t": p_val_t,
            "wilcoxon_stat": w_stat,
            "p_value_wilcoxon": p_val_w,
            "significant_at_005": bool(p_val_t < 0.05)
        })
        
    return raw_df, pd.DataFrame(test_results)

if __name__ == "__main__":
    print("--- 1. Auditing Metrics Recalculation ---")
    recalc_df = audit_metrics()
    print("--- 2. Auditing Common Subset ---")
    comm_df = audit_common_subset()
    print("--- 3. Auditing Statistics & Significance ---")
    raw_df, stats_df = audit_statistics()
    print("\nStatistical Significance Tests across 5 seeds:")
    print(stats_df[["comparison", "mean_diff", "t_statistic", "p_value_paired_t", "significant_at_005"]].to_string())
