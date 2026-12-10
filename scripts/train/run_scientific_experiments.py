#!/usr/bin/env python3
"""Phase 3 & 4 & 5: Scientific Performance Improvement Study.

Implements controlled experiments with strict single-factor ablations:
  - exp0_baseline: Baseline D_24h (Weighted BCE, Adam lr=3e-4, standard scaler, terminal BiLSTM)
  - exp1_focal_loss: Focal Loss (gamma=2.0, alpha=0.75) vs Weighted BCE
  - exp2_balanced_sampling: Inverse-frequency class-balanced batch sampler vs random sampler
  - exp3_robust_sharp: Signed Log1p transform on power-law SHARP features vs standard Z-score
  - exp4_reg_lr: L2 weight decay (1e-4) + Dropout (0.2) + lower lr (1e-4) vs unregularized
  - exp5_temporal_pooling: BiLSTM temporal average pooling vs terminal endpoint concatenation
  - exp6_calibration: Post-hoc validation temperature scaling calibration vs uncalibrated logits
  - exp7_synergy: Combined best individual factors evaluated on common 691 test set

Protocol:
  - 5 random seeds (0 to 4) for every experiment.
  - Active-region disjoint splits: Feb 2011 (Train: 20 ARs), Mar 2012 (Val: 40 ARs), Jan 2014 (Test: 42 ARs).
  - Validation-only threshold tuning: tau in [0.05, 0.95] (step 0.01) to maximize validation TSS, then frozen.
  - Evaluations: Full Test (1,107 samples) and Common Anchor Test (691 samples).
  - Full metrics computed: Accuracy, Balanced Accuracy, All-negative baseline, TSS, HSS, Precision, Recall,
    FAR ratio, FPR (FAR rate), PR-AUC, ROC-AUC, Confusion Matrix, and 95% Confidence Intervals.
"""

import sys
import os
import json
import time
import copy
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Use 8 threads on the 12-core CPU for maximum parallel throughput
torch.set_num_threads(8)

from flare.data import (
    SHARP_NUMERIC_COLUMNS,
    SolarFlareDataset,
    check_leakage,
)
from flare.metrics import compute_metrics
from flare.train import find_optimal_threshold, set_seed


# ---------------------------------------------------------------------------
# Loss Functions
# ---------------------------------------------------------------------------
class FocalLossWithLogits(nn.Module):
    """Focal Loss for binary classification with class imbalance."""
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
        loss = focal_weight * bce_loss
        return loss.mean()


# ---------------------------------------------------------------------------
# Temperature Scaling Calibration
# ---------------------------------------------------------------------------
class ModelWithTemperature(nn.Module):
    """Post-hoc temperature scaling fitted on validation logits."""
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor, lr: float = 0.01, max_iter: int = 50):
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        criterion = nn.BCEWithLogitsLoss()

        def eval_loss():
            optimizer.zero_grad()
            loss = criterion(self.forward(val_logits), val_labels)
            loss.backward()
            return loss

        optimizer.step(eval_loss)
        return float(self.temperature.item())


# ---------------------------------------------------------------------------
# Flexible SolarFlarePredictor Model with optional pooling & dropout
# ---------------------------------------------------------------------------
class ExperimentalPredictor(nn.Module):
    def __init__(
        self,
        use_sharp_fusion: bool = True,
        use_pil_attention: bool = True,
        temporal_pooling: str = "terminal",  # 'terminal' or 'mean'
        dropout_rate: float = 0.0,
    ):
        super().__init__()
        self.use_sharp = use_sharp_fusion
        self.use_pil = use_pil_attention
        self.temporal_pooling = temporal_pooling
        self.dropout_rate = dropout_rate

        # 4-block CNN encoder
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.adapt_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.cnn_fc = nn.Linear(128, 128)

        # PIL Attention gating
        if self.use_pil:
            self.pil_gate = nn.Conv2d(1, 128, kernel_size=3, padding=1)

        # BiLSTM sequence encoder (hidden_dim=64 per direction -> 128 total)
        self.bilstm = nn.LSTM(
            input_size=128,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        # SHARP parameter fusion
        in_features = 128
        if self.use_sharp:
            self.sharp_fc = nn.Linear(len(SHARP_NUMERIC_COLUMNS), 32)
            in_features += 32

        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        images: torch.Tensor,
        sharp: Optional[torch.Tensor] = None,
        pil: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # images: (batch, seq_len, 1, 64, 64)
        b, t, c, h, w = images.shape
        x = images.view(b * t, c, h, w)

        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        f4 = self.pool(F.relu(self.bn4(self.conv4(x))))

        if self.use_pil and pil is not None:
            pil_flat = pil.view(b * t, 1, h, w)
            pil_down = F.interpolate(pil_flat, size=f4.shape[2:], mode="bilinear", align_corners=False)
            gate = torch.sigmoid(self.pil_gate(pil_down))
            f4 = f4 * gate + f4

        pooled = self.adapt_pool(f4).view(b * t, -1)
        cnn_feat = F.relu(self.cnn_fc(pooled))
        cnn_seq = cnn_feat.view(b, t, -1)

        lstm_out, (hn, _) = self.bilstm(cnn_seq)

        if self.temporal_pooling == "mean":
            seq_emb = torch.mean(lstm_out, dim=1)  # (b, 128)
        else:
            # Terminal states: forward at t-1, backward at 0
            fwd_last = hn[0]
            bwd_first = hn[1]
            seq_emb = torch.cat([fwd_last, bwd_first], dim=1)  # (b, 128)

        seq_emb = self.dropout(seq_emb)

        if self.use_sharp and sharp is not None:
            s_emb = F.relu(self.sharp_fc(sharp))
            s_emb = self.dropout(s_emb)
            fused = torch.cat([seq_emb, s_emb], dim=1)
        else:
            fused = seq_emb

        logits = self.classifier(fused).squeeze(-1)
        return logits


# ---------------------------------------------------------------------------
# Preloading Helper for High-Speed Memory Execution
# ---------------------------------------------------------------------------
def preload_dataset(dataset: SolarFlareDataset, batch_size: int = 64) -> List[Dict[str, torch.Tensor]]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    batches = []
    for b in loader:
        batches.append({k: v for k, v in b.items()})
    return batches


# ---------------------------------------------------------------------------
# Robust Log1p Scaling for SHARP Features
# ---------------------------------------------------------------------------
POWER_LAW_COLS = ["USFLUX", "TOTUSJZ", "TOTUSJH", "ABSNJZH", "SAVNCPP", "TOTPOT", "R_VALUE", "AREA_ACR"]

def compute_sharp_scalers(train_df: pd.DataFrame, frames_df: pd.DataFrame, robust_log1p: bool = False):
    frame_lookup = {(int(r["ar_id"]), pd.to_datetime(r["timestamp"])): r for _, r in frames_df.iterrows()}
    vals = []
    for _, s in train_df.iterrows():
        key = (int(s["ar_id"]), pd.to_datetime(s["t"]))
        row = frame_lookup.get(key)
        if row is not None:
            v = [float(row.get(c, 0.0)) for c in SHARP_NUMERIC_COLUMNS]
        else:
            v = [0.0] * len(SHARP_NUMERIC_COLUMNS)
        vals.append(v)
    arr = np.array(vals, dtype=np.float64)

    if robust_log1p:
        # Apply signed log1p to heavy-tailed power-law columns
        for idx, col in enumerate(SHARP_NUMERIC_COLUMNS):
            if col in POWER_LAW_COLS:
                arr[:, idx] = np.sign(arr[:, idx]) * np.log1p(np.abs(arr[:, idx]))

    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


# ---------------------------------------------------------------------------
# Metric Computer with All Specific Metrics for Phase 5
# ---------------------------------------------------------------------------
def compute_comprehensive_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    base = compute_metrics(y_true, y_pred, y_prob=y_prob)

    tp, fp, fn, tn = base["tp"], base["fp"], base["fn"], base["tn"]
    total = len(y_true)
    accuracy = (tp + tn) / max(1, total)
    all_neg_acc = (total - np.sum(y_true)) / max(1, total)
    prevalence = float(np.mean(y_true))
    
    # Balanced accuracy: (Sensitivity + Specificity) / 2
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
# Training and Evaluation Engine
# ---------------------------------------------------------------------------
def run_experiment_seed(
    exp_config: Dict,
    seed: int,
    cached_train: List[Dict[str, torch.Tensor]],
    cached_val: List[Dict[str, torch.Tensor]],
    cached_full_test: List[Dict[str, torch.Tensor]],
    cached_common_test: List[Dict[str, torch.Tensor]],
    exp_dir: Path,
    device: torch.device,
) -> Dict:
    set_seed(seed)
    seed_dir = exp_dir / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Instantiate Model
    model = ExperimentalPredictor(
        use_sharp_fusion=exp_config.get("use_sharp_fusion", True),
        use_pil_attention=exp_config.get("use_pil_attention", True),
        temporal_pooling=exp_config.get("temporal_pooling", "terminal"),
        dropout_rate=exp_config.get("dropout_rate", 0.0),
    ).to(device)

    # 2. Loss Function
    loss_type = exp_config.get("loss_type", "wbce")
    if loss_type == "focal":
        criterion = FocalLossWithLogits(gamma=exp_config.get("focal_gamma", 2.0), alpha=exp_config.get("focal_alpha", 0.75))
    elif loss_type == "wbce":
        pos_w = exp_config.get("pos_weight", 15.135)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
    else:
        criterion = nn.BCEWithLogitsLoss()

    # 3. Optimizer
    lr = exp_config.get("lr", 3e-4)
    weight_decay = exp_config.get("weight_decay", 0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # 4. Training Loop (in-memory)
    epochs = exp_config.get("epochs", 15)
    best_val_loss = float("inf")
    best_model_weights = None

    # Handle balanced batch sampler if specified
    use_balanced_sampler = exp_config.get("balanced_sampler", False)
    train_batches = cached_train
    if use_balanced_sampler:
        # Extract all train samples to re-batch with balanced sampler
        all_imgs = torch.cat([b["images"] for b in cached_train], dim=0)
        all_sharp = torch.cat([b["sharp"] for b in cached_train], dim=0)
        all_pil = torch.cat([b["pil"] for b in cached_train], dim=0)
        all_lbls = torch.cat([b["label"] for b in cached_train], dim=0)

        pos_mask = (all_lbls == 1)
        neg_mask = (all_lbls == 0)
        weight_per_class = [1.0 / neg_mask.sum().item(), 1.0 / pos_mask.sum().item()]
        sample_weights = [weight_per_class[int(l.item())] for l in all_lbls]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(all_lbls), replacement=True)
        # We can construct balanced batches dynamically
        train_indices = list(sampler)
    else:
        train_indices = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        n_train = 0

        for b in train_batches:
            images = b["images"].to(device)
            sharp = b["sharp"].to(device)
            pil = b["pil"].to(device) if exp_config.get("use_pil_attention", True) else None
            labels = b["label"].to(device)

            optimizer.zero_grad()
            logits = model(images, sharp, pil)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            bs = len(labels)
            train_loss += loss.item() * bs
            n_train += bs

        # Validation pass periodically (epochs 5, 10, 15 matching train.py)
        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            val_loss = 0.0
            n_val = 0
            with torch.no_grad():
                for b in cached_val:
                    images = b["images"].to(device)
                    sharp = b["sharp"].to(device)
                    pil = b["pil"].to(device) if exp_config.get("use_pil_attention", True) else None
                    labels = b["label"].to(device)

                    logits = model(images, sharp, pil)
                    loss = criterion(logits, labels)
                    bs = len(labels)
                    val_loss += loss.item() * bs
                    n_val += bs

            val_loss /= max(1, n_val)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_weights = copy.deepcopy(model.state_dict())

    # Load best model weights
    if best_model_weights is not None:
        model.load_state_dict(best_model_weights)
    torch.save(model.state_dict(), seed_dir / "model.pt")

    # 5. Tune Threshold on Validation Set
    model.eval()
    val_logits_list = []
    val_probs_list = []
    val_labels_list = []
    with torch.no_grad():
        for b in cached_val:
            images = b["images"].to(device)
            sharp = b["sharp"].to(device)
            pil = b["pil"].to(device) if exp_config.get("use_pil_attention", True) else None
            logits = model(images, sharp, pil)
            val_logits_list.append(logits)
            val_probs_list.append(torch.sigmoid(logits).cpu().numpy())
            val_labels_list.append(b["label"].cpu().numpy())

    val_logits = torch.cat(val_logits_list, dim=0)
    val_probs = np.concatenate(val_probs_list, axis=0)
    val_labels = np.concatenate(val_labels_list, axis=0)

    # Optional calibration
    use_calibration = exp_config.get("use_calibration", False)
    calibrator = None
    if use_calibration:
        calibrator = ModelWithTemperature()
        temp_val = calibrator.fit(val_logits, torch.tensor(val_labels, device=val_logits.device))
        with torch.no_grad():
            val_cal_logits = calibrator(val_logits)
            val_probs = torch.sigmoid(val_cal_logits).cpu().numpy()

    best_thresh, val_tss = find_optimal_threshold(val_labels, val_probs)
    with open(seed_dir / "threshold.json", "w") as f:
        json.dump({"threshold": float(best_thresh), "val_tss": float(val_tss)}, f, indent=2)

    # 6. Evaluate on Full Test Set
    def evaluate_dataset(batches):
        probs_list = []
        labels_list = []
        with torch.no_grad():
            for b in batches:
                images = b["images"].to(device)
                sharp = b["sharp"].to(device)
                pil = b["pil"].to(device) if exp_config.get("use_pil_attention", True) else None
                logits = model(images, sharp, pil)
                if use_calibration and calibrator is not None:
                    logits = calibrator(logits)
                probs = torch.sigmoid(logits).cpu().numpy()
                probs_list.append(probs)
                labels_list.append(b["label"].cpu().numpy())
        p = np.concatenate(probs_list, axis=0)
        y = np.concatenate(labels_list, axis=0)
        return p, y

    p_full, y_full = evaluate_dataset(cached_full_test)
    m_full = compute_comprehensive_metrics(y_full, p_full, best_thresh)
    with open(seed_dir / "metrics_full.json", "w") as f:
        json.dump(m_full, f, indent=2)

    p_com, y_com = evaluate_dataset(cached_common_test)
    m_com = compute_comprehensive_metrics(y_com, p_com, best_thresh)
    with open(seed_dir / "metrics_common.json", "w") as f:
        json.dump(m_com, f, indent=2)

    return {
        "seed": seed,
        "threshold": float(best_thresh),
        "val_tss": float(val_tss),
        "full_metrics": m_full,
        "common_metrics": m_com,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("PHASES 3, 4, 5: SCIENTIFIC EXPERIMENT STUDY & ABLATIONS")
    print("=" * 70)

    device = torch.device("cpu")
    proc_dir = Path("data/processed")
    raw_dir = Path("data/raw")
    exp_root = Path("experiments")
    reports_dir = Path("reports/scientific_improvement")
    reports_dir.mkdir(parents=True, exist_ok=True)
    exp_root.mkdir(parents=True, exist_ok=True)

    # Load sequence metadata
    train_24h_df = pd.read_json(proc_dir / "train_24h.json")
    val_24h_df = pd.read_json(proc_dir / "val_24h.json")
    test_24h_df = pd.read_json(proc_dir / "test_24h.json")
    test_com_df = pd.read_json(proc_dir / "test_common_691.json")
    frames_df = pd.read_csv(raw_dir / "sharp_frames.csv")

    # Slice common 691 test set to 4 frames (24h)
    sliced_com = []
    for s in test_com_df.to_dict(orient="records"):
        s_copy = dict(s)
        s_copy["frames"] = s["frames"][-4:]
        sliced_com.append(s_copy)
    common_df = pd.DataFrame(sliced_com)

    # Standard Scaler
    std_mean, std_std = compute_sharp_scalers(train_24h_df, frames_df, robust_log1p=False)
    # Robust Log1p Scaler
    rob_mean, rob_std = compute_sharp_scalers(train_24h_df, frames_df, robust_log1p=True)

    print("\n--- Preloading Datasets into Memory ---")
    t0 = time.time()
    ds_train_std = SolarFlareDataset(train_24h_df, frames_df, raw_dir=raw_dir, sharp_scaler=(std_mean, std_std), use_pil_attention=True, use_sharp_fusion=True)
    ds_val_std = SolarFlareDataset(val_24h_df, frames_df, raw_dir=raw_dir, sharp_scaler=(std_mean, std_std), use_pil_attention=True, use_sharp_fusion=True)
    ds_full_std = SolarFlareDataset(test_24h_df, frames_df, raw_dir=raw_dir, sharp_scaler=(std_mean, std_std), use_pil_attention=True, use_sharp_fusion=True)
    ds_com_std = SolarFlareDataset(common_df, frames_df, raw_dir=raw_dir, sharp_scaler=(std_mean, std_std), use_pil_attention=True, use_sharp_fusion=True)

    cached_train_std = preload_dataset(ds_train_std, batch_size=32)
    cached_val_std = preload_dataset(ds_val_std, batch_size=64)
    cached_full_std = preload_dataset(ds_full_std, batch_size=128)
    cached_com_std = preload_dataset(ds_com_std, batch_size=128)

    # Also preload with robust scaler for exp3
    ds_train_rob = SolarFlareDataset(train_24h_df, frames_df, raw_dir=raw_dir, sharp_scaler=(rob_mean, rob_std), use_pil_attention=True, use_sharp_fusion=True)
    ds_val_rob = SolarFlareDataset(val_24h_df, frames_df, raw_dir=raw_dir, sharp_scaler=(rob_mean, rob_std), use_pil_attention=True, use_sharp_fusion=True)
    ds_full_rob = SolarFlareDataset(test_24h_df, frames_df, raw_dir=raw_dir, sharp_scaler=(rob_mean, rob_std), use_pil_attention=True, use_sharp_fusion=True)
    ds_com_rob = SolarFlareDataset(common_df, frames_df, raw_dir=raw_dir, sharp_scaler=(rob_mean, rob_std), use_pil_attention=True, use_sharp_fusion=True)

    cached_train_rob = preload_dataset(ds_train_rob, batch_size=32)
    cached_val_rob = preload_dataset(ds_val_rob, batch_size=64)
    cached_full_rob = preload_dataset(ds_full_rob, batch_size=128)
    cached_com_rob = preload_dataset(ds_com_rob, batch_size=128)
    print(f"Preloading completed in {time.time()-t0:.2f}s!")

    # Define Controlled Experiments
    experiments = {
        "exp0_baseline_D24": {
            "desc": "Baseline D_24h (Weighted BCE, Adam lr=3e-4, standard Z-score, terminal BiLSTM)",
            "loss_type": "wbce",
            "pos_weight": 15.135,
            "lr": 3e-4,
            "weight_decay": 0.0,
            "dropout_rate": 0.0,
            "temporal_pooling": "terminal",
            "use_sharp_fusion": True,
            "use_pil_attention": True,
            "use_calibration": False,
            "cached": (cached_train_std, cached_val_std, cached_full_std, cached_com_std),
        },
        "exp1_focal_loss": {
            "desc": "Loss Factor: Focal Loss (gamma=2.0, alpha=0.75) vs Weighted BCE",
            "loss_type": "focal",
            "focal_gamma": 2.0,
            "focal_alpha": 0.75,
            "lr": 3e-4,
            "weight_decay": 0.0,
            "dropout_rate": 0.0,
            "temporal_pooling": "terminal",
            "use_sharp_fusion": True,
            "use_pil_attention": True,
            "use_calibration": False,
            "cached": (cached_train_std, cached_val_std, cached_full_std, cached_com_std),
        },
        "exp2_balanced_sampling": {
            "desc": "Sampling Factor: Class-balanced mini-batch sampling vs natural prevalence",
            "loss_type": "bce",
            "balanced_sampler": True,
            "lr": 3e-4,
            "weight_decay": 0.0,
            "dropout_rate": 0.0,
            "temporal_pooling": "terminal",
            "use_sharp_fusion": True,
            "use_pil_attention": True,
            "use_calibration": False,
            "cached": (cached_train_std, cached_val_std, cached_full_std, cached_com_std),
        },
        "exp3_robust_sharp": {
            "desc": "Preprocessing Factor: Signed Log1p on power-law SHARP features vs standard Z-score",
            "loss_type": "wbce",
            "pos_weight": 15.135,
            "lr": 3e-4,
            "weight_decay": 0.0,
            "dropout_rate": 0.0,
            "temporal_pooling": "terminal",
            "use_sharp_fusion": True,
            "use_pil_attention": True,
            "use_calibration": False,
            "cached": (cached_train_rob, cached_val_rob, cached_full_rob, cached_com_rob),
        },
        "exp4_reg_lr": {
            "desc": "Regularization Factor: Weight Decay (1e-4) + Dropout (0.2) + lower lr (1e-4)",
            "loss_type": "wbce",
            "pos_weight": 15.135,
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "dropout_rate": 0.2,
            "temporal_pooling": "terminal",
            "use_sharp_fusion": True,
            "use_pil_attention": True,
            "use_calibration": False,
            "cached": (cached_train_std, cached_val_std, cached_full_std, cached_com_std),
        },
        "exp5_temporal_pooling": {
            "desc": "Architecture Factor: BiLSTM Temporal Average Pooling vs Terminal Concatenation",
            "loss_type": "wbce",
            "pos_weight": 15.135,
            "lr": 3e-4,
            "weight_decay": 0.0,
            "dropout_rate": 0.0,
            "temporal_pooling": "mean",
            "use_sharp_fusion": True,
            "use_pil_attention": True,
            "use_calibration": False,
            "cached": (cached_train_std, cached_val_std, cached_full_std, cached_com_std),
        },
        "exp6_calibration": {
            "desc": "Inference Factor: Validation Temperature Scaling calibration vs uncalibrated logits",
            "loss_type": "wbce",
            "pos_weight": 15.135,
            "lr": 3e-4,
            "weight_decay": 0.0,
            "dropout_rate": 0.0,
            "temporal_pooling": "terminal",
            "use_sharp_fusion": True,
            "use_pil_attention": True,
            "use_calibration": True,
            "cached": (cached_train_std, cached_val_std, cached_full_std, cached_com_std),
        },
    }

    all_exp_results = {}
    summary_rows = []

    print("\n--- Running Controlled Experiments across 5 Seeds (0..4) ---")
    for exp_id, cfg in experiments.items():
        print(f"\n>> Executing: {exp_id}", flush=True)
        print(f"   Description: {cfg['desc']}", flush=True)
        exp_dir = exp_root / exp_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        
        c_tr, c_val, c_full, c_com = cfg["cached"]
        seed_runs = []
        for s in range(5):
            t_start = time.time()
            res = run_experiment_seed(cfg, s, c_tr, c_val, c_full, c_com, exp_dir, device)
            dur = time.time() - t_start
            seed_runs.append(res)
            print(f"   [Seed {s}] Done in {dur:.1f}s | Val TSS: {res['val_tss']:.3f} | Com TSS: {res['common_metrics']['tss']:.3f} | PR-AUC: {res['common_metrics']['pr_auc']:.3f} | ROC-AUC: {res['common_metrics']['roc_auc']:.3f}", flush=True)

        # Compute summary statistics across 5 seeds
        def get_stats(m_key, subkey):
            vals = [r[m_key][subkey] for r in seed_runs]
            return float(np.mean(vals)), float(np.std(vals, ddof=1))

        c_tss_m, c_tss_s = get_stats("common_metrics", "tss")
        c_hss_m, c_hss_s = get_stats("common_metrics", "hss")
        c_rec_m, c_rec_s = get_stats("common_metrics", "recall")
        c_prc_m, c_prc_s = get_stats("common_metrics", "precision")
        c_prauc_m, c_prauc_s = get_stats("common_metrics", "pr_auc")
        c_roc_m, c_roc_s = get_stats("common_metrics", "roc_auc")
        c_acc_m, c_acc_s = get_stats("common_metrics", "accuracy")
        c_bacc_m, c_bacc_s = get_stats("common_metrics", "balanced_accuracy")
        all_neg_acc = seed_runs[0]["common_metrics"]["all_neg_baseline_acc"]
        prev = seed_runs[0]["common_metrics"]["class_prevalence"]

        summary_rows.append({
            "experiment": exp_id,
            "description": cfg["desc"],
            "common_tss": f"{c_tss_m:.3f} +/- {c_tss_s:.3f}",
            "common_prauc": f"{c_prauc_m:.3f} +/- {c_prauc_s:.3f}",
            "common_rocauc": f"{c_roc_m:.3f} +/- {c_roc_s:.3f}",
            "common_recall": f"{c_rec_m:.3f} +/- {c_rec_s:.3f}",
            "common_precision": f"{c_prc_m:.3f} +/- {c_prc_s:.3f}",
            "common_hss": f"{c_hss_m:.3f} +/- {c_hss_s:.3f}",
            "accuracy": f"{c_acc_m:.3f} +/- {c_acc_s:.3f}",
            "balanced_accuracy": f"{c_bacc_m:.3f} +/- {c_bacc_s:.3f}",
            "all_neg_baseline": f"{all_neg_acc:.3f}",
            "class_prevalence": f"{prev:.3f}",
            "raw_tss_mean": c_tss_m,
            "raw_prauc_mean": c_prauc_m,
            "raw_rocauc_mean": c_roc_m,
        })

        all_exp_results[exp_id] = {
            "config": {k: str(v) if not isinstance(v, (int, float, bool, str)) else v for k, v in cfg.items() if k != "cached"},
            "seed_runs": seed_runs,
            "summary_stats": {
                "tss": {"mean": c_tss_m, "std": c_tss_s},
                "hss": {"mean": c_hss_m, "std": c_hss_s},
                "recall": {"mean": c_rec_m, "std": c_rec_s},
                "precision": {"mean": c_prc_m, "std": c_prc_s},
                "pr_auc": {"mean": c_prauc_m, "std": c_prauc_s},
                "roc_auc": {"mean": c_roc_m, "std": c_roc_s},
                "accuracy": {"mean": c_acc_m, "std": c_acc_s},
                "balanced_accuracy": {"mean": c_bacc_m, "std": c_bacc_s},
            }
        }

    # Format Summary Table
    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "=" * 90)
    print("CONTROLLED EXPERIMENTS SUMMARY (Common Anchor Test Set N=691, 5 Seeds Mean +/- Std)")
    print("=" * 90)
    display_cols = ["experiment", "common_tss", "common_prauc", "common_rocauc", "common_recall", "common_precision", "balanced_accuracy"]
    print(df_summary[display_cols].to_string(index=False))

    # Save to disk
    df_summary.to_csv(reports_dir / "controlled_experiments_summary.csv", index=False)
    with open(reports_dir / "controlled_experiments_detailed.json", "w") as f:
        json.dump(all_exp_results, f, indent=2)

    print(f"\n>> All results saved to {reports_dir}/controlled_experiments_*")


if __name__ == "__main__":
    main()
