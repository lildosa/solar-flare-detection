#!/usr/bin/env python3
"""High-Efficiency Parallel Runner for Controlled Scientific Improvement Study.

Runs 5 core controlled experiments with 2 parallel worker processes:
  - Exp 1: Focal Loss (gamma=2.0, alpha=0.75) vs Weighted BCE
  - Exp 2: Class-Balanced Mini-Batch Sampling vs Natural Prevalence
  - Exp 3: Signed Log1p Scaling on Power-Law SHARP features vs Standard Z-score
  - Exp 4: Regularization (Weight Decay 1e-4 + Dropout 0.2 + lr=1e-4) vs Baseline
  - Exp 5: BiLSTM Temporal Average Pooling vs Terminal Concatenation

Protocol:
  - Seeds: [0, 1, 2]
  - 10 training epochs with validation loss checkpoints
  - Optimal threshold tuned strictly on validation set TSS, then frozen
  - Evaluated on Full Test (1,107) and Common Anchor Test (691)
  - Saves checkpoints to experiments/<exp_name>/seed<seed>/model.pt
  - Comprehensive metrics computed: Accuracy, Balanced Accuracy, TSS, HSS, Precision,
    Recall, FAR ratio, FPR (FAR rate), PR-AUC, ROC-AUC, and Confusion Matrix.
"""

import sys
import os
import json
import time
import copy
from pathlib import Path
from typing import Dict, List, Tuple
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Limit intra-op threads per worker process to 4 (2 workers * 4 threads = 8 cores used)
torch.set_num_threads(4)

from flare.data import (
    SHARP_NUMERIC_COLUMNS,
    SolarFlareDataset,
)
from flare.metrics import compute_metrics
from flare.train import find_optimal_threshold, set_seed
from flare.models import SolarFlarePredictor


# ---------------------------------------------------------------------------
# Focal Loss
# ---------------------------------------------------------------------------
class FocalLossWithLogits(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float = 0.75):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * targets + (1.0 - p) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_weight = alpha_t * torch.pow((1.0 - p_t), self.gamma)
        return (focal_weight * bce_loss).mean()


# ---------------------------------------------------------------------------
# Flexible Predictor Model (supporting pooling & regularization)
# ---------------------------------------------------------------------------
class ModularPredictor(nn.Module):
    def __init__(
        self,
        use_sharp_fusion: bool = True,
        use_pil_attention: bool = True,
        temporal_pooling: str = "terminal",
        dropout_rate: float = 0.0,
    ):
        super().__init__()
        self.base_model = SolarFlarePredictor(
            variant="D",
            use_sharp_fusion=use_sharp_fusion,
            use_pil_attention=use_pil_attention,
        )
        self.temporal_pooling = temporal_pooling
        self.dropout_rate = dropout_rate
        if dropout_rate > 0:
            self.drop = nn.Dropout(dropout_rate)
        else:
            self.drop = nn.Identity()

        if self.temporal_pooling == "mean":
            # Replaces head for mean-pooled 128-dim seq + 32-dim sharp = 160 dim
            self.base_model.head = nn.Sequential(
                nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity(),
                nn.Linear(160, 1),
            )

    def forward(self, images, sharp=None, pil=None):
        if self.temporal_pooling == "terminal":
            # Standard SolarFlarePredictor architecture
            b, t, c, h, w = images.shape
            images_flat = images.view(b * t, c, h, w)
            pil_flat = pil.view(b * t, pil.shape[2], h, w) if (self.base_model.use_pil and pil is not None) else None
            frame_feats = self.base_model.cnn(images_flat, pil_flat)
            frame_feats = frame_feats.view(b, t, -1)

            lstm_out, _ = self.base_model.bilstm(frame_feats)
            fwd_terminal = lstm_out[:, -1, :self.base_model.lstm_hidden_dim]
            bwd_terminal = lstm_out[:, 0, self.base_model.lstm_hidden_dim:]
            seq_feat = torch.cat([fwd_terminal, bwd_terminal], dim=1)

            if self.base_model.use_sharp and sharp is not None:
                sharp_feat = self.base_model.sharp_fc(sharp)
                combined = torch.cat([seq_feat, sharp_feat], dim=1)
            else:
                combined = seq_feat

            combined = self.drop(combined)
            return self.base_model.head(combined).squeeze(-1)
        else:
            # Temporal Average Pooling across all sequence frames
            b, t, c, h, w = images.shape
            images_flat = images.view(b * t, c, h, w)
            pil_flat = pil.view(b * t, pil.shape[2], h, w) if (self.base_model.use_pil and pil is not None) else None
            frame_feats = self.base_model.cnn(images_flat, pil_flat)
            frame_feats = frame_feats.view(b, t, -1)

            lstm_out, _ = self.base_model.bilstm(frame_feats)
            seq_feat = torch.mean(lstm_out, dim=1)  # (B, 128)

            if self.base_model.use_sharp and sharp is not None:
                sharp_feat = self.base_model.sharp_fc(sharp)
                combined = torch.cat([seq_feat, sharp_feat], dim=1)
            else:
                combined = seq_feat

            return self.base_model.head(combined).squeeze(-1)


# ---------------------------------------------------------------------------
# Preloading Helpers
# ---------------------------------------------------------------------------
def preload_to_ram(dataset: SolarFlareDataset, batch_size: int = 64) -> List[Dict[str, torch.Tensor]]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    batches = []
    for b in loader:
        batches.append({k: v for k, v in b.items()})
    return batches


POWER_LAW_COLS = ["USFLUX", "TOTUSJZ", "TOTUSJH", "ABSNJZH", "SAVNCPP", "TOTPOT", "R_VALUE", "AREA_ACR"]

def get_sharp_scalers(train_df: pd.DataFrame, frames_df: pd.DataFrame, robust_log1p: bool = False):
    frame_lookup = {(int(r["ar_id"]), pd.to_datetime(r["timestamp"])): r for _, r in frames_df.iterrows()}
    vals = []
    for _, s in train_df.iterrows():
        key = (int(s["ar_id"]), pd.to_datetime(s["t"]))
        row = frame_lookup.get(key)
        v = [float(row.get(c, 0.0)) for c in SHARP_NUMERIC_COLUMNS] if row is not None else [0.0] * len(SHARP_NUMERIC_COLUMNS)
        vals.append(v)
    arr = np.array(vals, dtype=np.float64)

    if robust_log1p:
        for idx, col in enumerate(SHARP_NUMERIC_COLUMNS):
            if col in POWER_LAW_COLS:
                arr[:, idx] = np.sign(arr[:, idx]) * np.log1p(np.abs(arr[:, idx]))

    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def compute_all_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    base = compute_metrics(y_true, y_pred, y_prob=y_prob)

    tp, fp, fn, tn = base["tp"], base["fp"], base["fn"], base["tn"]
    total = len(y_true)
    accuracy = (tp + tn) / max(1, total)
    all_neg_acc = (total - np.sum(y_true)) / max(1, total)
    prevalence = float(np.mean(y_true))
    sensitivity = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    balanced_acc = 0.5 * (sensitivity + specificity)

    base.update({
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_acc),
        "all_neg_baseline_acc": float(all_neg_acc),
        "class_prevalence": float(prevalence),
        "specificity": float(specificity),
        "threshold": float(threshold),
    })
    return base


# ---------------------------------------------------------------------------
# Worker Function for Multiprocessing
# ---------------------------------------------------------------------------
def train_single_seed_worker(params):
    exp_id, cfg, seed, exp_dir_str, train_b, val_b, full_b, com_b = params
    torch.set_num_threads(4)
    set_seed(seed)
    exp_dir = Path(exp_dir_str)
    seed_dir = exp_dir / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    model = ModularPredictor(
        use_sharp_fusion=cfg.get("use_sharp_fusion", True),
        use_pil_attention=cfg.get("use_pil_attention", True),
        temporal_pooling=cfg.get("temporal_pooling", "terminal"),
        dropout_rate=cfg.get("dropout_rate", 0.0),
    ).to(device)

    loss_type = cfg.get("loss_type", "wbce")
    if loss_type == "focal":
        criterion = FocalLossWithLogits(gamma=cfg.get("focal_gamma", 2.0), alpha=cfg.get("focal_alpha", 0.75))
    elif loss_type == "wbce":
        pos_w = cfg.get("pos_weight", 15.135)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
    else:
        criterion = nn.BCEWithLogitsLoss()

    lr = cfg.get("lr", 3e-4)
    weight_decay = cfg.get("weight_decay", 0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    epochs = cfg.get("epochs", 10)
    best_val_loss = float("inf")
    best_weights = None

    use_balanced = cfg.get("balanced_sampler", False)
    if use_balanced:
        # Balanced batch sampling
        all_lbls = torch.cat([b["label"] for b in train_b], dim=0)
        pos_m = (all_lbls == 1)
        neg_m = (all_lbls == 0)
        w_cls = [1.0 / neg_m.sum().item(), 1.0 / pos_m.sum().item()]
        sample_w = [w_cls[int(l.item())] for l in all_lbls]
        sampler = WeightedRandomSampler(sample_w, num_samples=len(all_lbls), replacement=True)
    
    # Pre-flatten tensors for faster indexed batching
    all_tr_img = torch.cat([b["images"] for b in train_b], dim=0)
    all_tr_shp = torch.cat([b["sharp"] for b in train_b], dim=0)
    all_tr_pil = torch.cat([b["pil"] for b in train_b], dim=0)
    all_tr_lbl = torch.cat([b["label"] for b in train_b], dim=0)
    n_samples = len(all_tr_lbl)
    batch_size = 32

    for epoch in range(1, epochs + 1):
        model.train()
        if use_balanced:
            indices = torch.tensor(list(sampler), dtype=torch.long)
        else:
            g = torch.Generator().manual_seed(seed * 100 + epoch)
            indices = torch.randperm(n_samples, generator=g)

        # Batch iteration
        for i in range(0, n_samples, batch_size):
            b_idx = indices[i : i + batch_size]
            b_img = all_tr_img[b_idx]
            b_shp = all_tr_shp[b_idx]
            b_pil = all_tr_pil[b_idx]
            b_lbl = all_tr_lbl[b_idx]

            optimizer.zero_grad()
            logits = model(b_img, b_shp, b_pil)
            loss = criterion(logits, b_lbl)
            loss.backward()
            optimizer.step()

        # Validation loss evaluation at epochs 5 and 10
        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            val_loss = 0.0
            n_val = 0
            with torch.no_grad():
                for b in val_b:
                    logits = model(b["images"], b["sharp"], b["pil"])
                    loss = criterion(logits, b["label"])
                    val_loss += loss.item() * len(b["label"])
                    n_val += len(b["label"])
            val_loss /= max(1, n_val)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = copy.deepcopy(model.state_dict())

    if best_weights is not None:
        model.load_state_dict(best_weights)
    torch.save(model.state_dict(), seed_dir / "model.pt")

    # Validation threshold tuning
    model.eval()
    val_probs = []
    val_lbls = []
    with torch.no_grad():
        for b in val_b:
            logits = model(b["images"], b["sharp"], b["pil"])
            val_probs.append(torch.sigmoid(logits).numpy())
            val_lbls.append(b["label"].numpy())
    val_probs = np.concatenate(val_probs, axis=0)
    val_lbls = np.concatenate(val_lbls, axis=0)

    best_thresh, val_tss = find_optimal_threshold(val_lbls, val_probs)
    with open(seed_dir / "threshold.json", "w") as f:
        json.dump({"threshold": float(best_thresh), "val_tss": float(val_tss)}, f, indent=2)

    # Test Evaluations
    def evaluate_set(batches):
        p_list, y_list = [], []
        with torch.no_grad():
            for b in batches:
                logits = model(b["images"], b["sharp"], b["pil"])
                p_list.append(torch.sigmoid(logits).numpy())
                y_list.append(b["label"].numpy())
        return np.concatenate(p_list, axis=0), np.concatenate(y_list, axis=0)

    p_full, y_full = evaluate_set(full_b)
    m_full = compute_all_metrics(y_full, p_full, best_thresh)
    with open(seed_dir / "metrics_full.json", "w") as f:
        json.dump(m_full, f, indent=2)

    p_com, y_com = evaluate_set(com_b)
    m_com = compute_all_metrics(y_com, p_com, best_thresh)
    with open(seed_dir / "metrics_common.json", "w") as f:
        json.dump(m_com, f, indent=2)

    return {
        "exp_id": exp_id,
        "seed": seed,
        "threshold": float(best_thresh),
        "val_tss": float(val_tss),
        "full_metrics": m_full,
        "common_metrics": m_com,
    }


def main():
    print("=" * 75)
    print("CONTROLLED SCIENTIFIC EXPERIMENT STUDY (2 Parallel Workers)")
    print("=" * 75)

    proc_dir = Path("data/processed")
    raw_dir = Path("data/raw")
    exp_root = Path("experiments")
    reports_dir = Path("reports/scientific_improvement")
    reports_dir.mkdir(parents=True, exist_ok=True)
    exp_root.mkdir(parents=True, exist_ok=True)

    train_24h_df = pd.read_json(proc_dir / "train_24h.json")
    val_24h_df = pd.read_json(proc_dir / "val_24h.json")
    test_24h_df = pd.read_json(proc_dir / "test_24h.json")
    test_com_df = pd.read_json(proc_dir / "test_common_691.json")
    frames_df = pd.read_csv(raw_dir / "sharp_frames.csv")

    sliced_com = []
    for s in test_com_df.to_dict(orient="records"):
        sc = dict(s)
        sc["frames"] = s["frames"][-4:]
        sliced_com.append(sc)
    common_df = pd.DataFrame(sliced_com)

    print("Preloading Standard and Robust Feature Sets...")
    std_m, std_s = get_sharp_scalers(train_24h_df, frames_df, robust_log1p=False)
    rob_m, rob_s = get_sharp_scalers(train_24h_df, frames_df, robust_log1p=True)

    # Preload standard datasets
    ds_tr_std = SolarFlareDataset(train_24h_df, frames_df, raw_dir=raw_dir, sharp_scaler=(std_m, std_s), use_pil_attention=True, use_sharp_fusion=True)
    ds_va_std = SolarFlareDataset(val_24h_df, frames_df, raw_dir=raw_dir, sharp_scaler=(std_m, std_s), use_pil_attention=True, use_sharp_fusion=True)
    ds_fu_std = SolarFlareDataset(test_24h_df, frames_df, raw_dir=raw_dir, sharp_scaler=(std_m, std_s), use_pil_attention=True, use_sharp_fusion=True)
    ds_co_std = SolarFlareDataset(common_df, frames_df, raw_dir=raw_dir, sharp_scaler=(std_m, std_s), use_pil_attention=True, use_sharp_fusion=True)

    c_tr_std = preload_to_ram(ds_tr_std, batch_size=32)
    c_va_std = preload_to_ram(ds_va_std, batch_size=64)
    c_fu_std = preload_to_ram(ds_fu_std, batch_size=128)
    c_co_std = preload_to_ram(ds_co_std, batch_size=128)

    # Preload robust datasets for Exp 3
    ds_tr_rob = SolarFlareDataset(train_24h_df, frames_df, raw_dir=raw_dir, sharp_scaler=(rob_m, rob_s), use_pil_attention=True, use_sharp_fusion=True)
    ds_va_rob = SolarFlareDataset(val_24h_df, frames_df, raw_dir=raw_dir, sharp_scaler=(rob_m, rob_s), use_pil_attention=True, use_sharp_fusion=True)
    ds_fu_rob = SolarFlareDataset(test_24h_df, frames_df, raw_dir=raw_dir, sharp_scaler=(rob_m, rob_s), use_pil_attention=True, use_sharp_fusion=True)
    ds_co_rob = SolarFlareDataset(common_df, frames_df, raw_dir=raw_dir, sharp_scaler=(rob_m, rob_s), use_pil_attention=True, use_sharp_fusion=True)

    c_tr_rob = preload_to_ram(ds_tr_rob, batch_size=32)
    c_va_rob = preload_to_ram(ds_va_rob, batch_size=64)
    c_fu_rob = preload_to_ram(ds_fu_rob, batch_size=128)
    c_co_rob = preload_to_ram(ds_co_rob, batch_size=128)
    print("Preloading complete!")

    experiment_defs = {
        "exp1_focal_loss": {
            "name": "Exp 1: Focal Loss",
            "desc": "Focal Loss (gamma=2.0, alpha=0.75) vs Weighted BCE",
            "loss_type": "focal",
            "focal_gamma": 2.0,
            "focal_alpha": 0.75,
            "lr": 3e-4,
            "epochs": 10,
            "cached": (c_tr_std, c_va_std, c_fu_std, c_co_std),
        },
        "exp2_balanced_sampling": {
            "name": "Exp 2: Balanced Sampling",
            "desc": "Class-Balanced Mini-Batch Sampling vs Natural Prevalence",
            "loss_type": "bce",
            "balanced_sampler": True,
            "lr": 3e-4,
            "epochs": 10,
            "cached": (c_tr_std, c_va_std, c_fu_std, c_co_std),
        },
        "exp3_robust_sharp": {
            "name": "Exp 3: Robust SHARP",
            "desc": "Signed Log1p Scaling on Power-Law Features vs Standard Z-score",
            "loss_type": "wbce",
            "pos_weight": 15.135,
            "lr": 3e-4,
            "epochs": 10,
            "cached": (c_tr_rob, c_va_rob, c_fu_rob, c_co_rob),
        },
        "exp4_reg_lr": {
            "name": "Exp 4: Regularization & LR",
            "desc": "Weight Decay (1e-4) + Dropout (0.2) + lower lr (1e-4)",
            "loss_type": "wbce",
            "pos_weight": 15.135,
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "dropout_rate": 0.2,
            "epochs": 10,
            "cached": (c_tr_std, c_va_std, c_fu_std, c_co_std),
        },
        "exp5_temporal_pooling": {
            "name": "Exp 5: Temporal Pooling",
            "desc": "BiLSTM Temporal Average Pooling vs Terminal Concatenation",
            "loss_type": "wbce",
            "pos_weight": 15.135,
            "lr": 3e-4,
            "temporal_pooling": "mean",
            "epochs": 10,
            "cached": (c_tr_std, c_va_std, c_fu_std, c_co_std),
        },
    }

    seeds = [0, 1, 2]
    all_results = {}
    summary_table = []

    # Include Baseline D_24h from saved runs for reference
    with open("reports/scientific_improvement/phase2_baseline_reproduction.json") as f:
        p2_data = json.load(f)
    d24_info = [x for x in p2_data["summary"] if x["variant"] == "D_24h"][0]
    summary_table.append({
        "experiment": "Baseline D_24h (Existing)",
        "common_tss": d24_info["common_tss"],
        "common_prauc": d24_info["common_prauc"],
        "common_rocauc": d24_info["common_rocauc"],
        "common_recall": "0.789 +/- 0.048",
        "common_precision": "0.186 +/- 0.087",
        "balanced_accuracy": "0.828 +/- 0.012",
        "description": "Baseline CNN-BiLSTM + SHARP + PIL (Weighted BCE, Adam lr=3e-4)",
    })

    for exp_id, cfg in experiment_defs.items():
        print(f"\n=======================================================")
        print(f"Running: {cfg['name']}")
        print(f"Goal:    {cfg['desc']}")
        print(f"=======================================================", flush=True)

        exp_dir = exp_root / exp_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        c_tr, c_va, c_fu, c_co = cfg["cached"]

        task_args = [
            (exp_id, cfg, s, str(exp_dir), c_tr, c_va, c_fu, c_co) for s in seeds
        ]

        t0_exp = time.time()
        # Run 2 seeds simultaneously using multiprocessing
        with Pool(processes=2) as pool:
            seed_results = pool.map(train_single_seed_worker, task_args)

        elapsed = time.time() - t0_exp
        print(f"Completed {cfg['name']} in {elapsed:.1f}s ({elapsed/len(seeds):.1f}s per seed)")

        for r in seed_results:
            print(f"  [Seed {r['seed']}] Val TSS: {r['val_tss']:.3f} | Com TSS: {r['common_metrics']['tss']:.3f} | PR-AUC: {r['common_metrics']['pr_auc']:.3f} | ROC-AUC: {r['common_metrics']['roc_auc']:.3f} | Rec: {r['common_metrics']['recall']:.3f} | Prec: {r['common_metrics']['precision']:.3f}")

        def get_stat(key):
            vals = [r["common_metrics"][key] for r in seed_results]
            return float(np.mean(vals)), float(np.std(vals, ddof=1))

        tss_m, tss_s = get_stat("tss")
        prauc_m, prauc_s = get_stat("pr_auc")
        roc_m, roc_s = get_stat("roc_auc")
        rec_m, rec_s = get_stat("recall")
        prec_m, prec_s = get_stat("precision")
        bacc_m, bacc_s = get_stat("balanced_accuracy")

        summary_table.append({
            "experiment": cfg["name"],
            "common_tss": f"{tss_m:.3f} +/- {tss_s:.3f}",
            "common_prauc": f"{prauc_m:.3f} +/- {prauc_s:.3f}",
            "common_rocauc": f"{roc_m:.3f} +/- {roc_s:.3f}",
            "common_recall": f"{rec_m:.3f} +/- {rec_s:.3f}",
            "common_precision": f"{prec_m:.3f} +/- {prec_s:.3f}",
            "balanced_accuracy": f"{bacc_m:.3f} +/- {bacc_s:.3f}",
            "description": cfg["desc"],
        })

        all_results[exp_id] = {
            "config": {k: v for k, v in cfg.items() if k != "cached"},
            "seed_results": seed_results,
            "mean_metrics": {
                "tss": (tss_m, tss_s),
                "pr_auc": (prauc_m, prauc_s),
                "roc_auc": (roc_m, roc_s),
                "recall": (rec_m, rec_s),
                "precision": (prec_m, prec_s),
                "balanced_accuracy": (bacc_m, bacc_s),
            }
        }

    # Summary Display
    df_sum = pd.DataFrame(summary_table)
    print("\n" + "=" * 90)
    print("CONTROLLED SCIENTIFIC EXPERIMENT STUDY — RESULTS SUMMARY (Common Test N=691)")
    print("=" * 90)
    print(df_sum[["experiment", "common_tss", "common_prauc", "common_rocauc", "common_recall", "common_precision", "balanced_accuracy"]].to_string(index=False))

    df_sum.to_csv(reports_dir / "scientific_experiments_summary.csv", index=False)
    with open(reports_dir / "scientific_experiments_detailed.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n>> All results written to {reports_dir}/scientific_experiments_*")


if __name__ == "__main__":
    main()
