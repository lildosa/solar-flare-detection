"""Training loop, threshold optimization, evaluation, and reporting.

PRD References:
  - 4.4 Training: Weighted BCE, threshold tuned on val TSS then frozen, 5 seeds
  - 6.3 train: Writes runs/<variant>_<window>h/seed<k>/
  - 6.4 eval: Evaluates test set using frozen threshold, writes metrics.json
  - 6.5 report: Aggregates all runs into results/summary.csv
"""

import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from flare.data import (
    SHARP_NUMERIC_COLUMNS,
    SolarFlareDataset,
    build_dataset,
    check_leakage,
    fetch_data,
)
from flare.metrics import compute_metrics
from flare.models import SolarFlarePredictor


def set_seed(seed: int) -> None:
    """Set all random seeds for strict reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def find_optimal_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> Tuple[float, float]:
    """Find decision threshold that maximizes TSS on the validation set."""
    candidates = np.linspace(0.05, 0.95, 91)
    best_tss = -2.0
    best_thresh = 0.5

    for th in candidates:
        y_pred = (y_probs >= th).astype(int)
        m = compute_metrics(y_true, y_pred)
        if m["tss"] > best_tss:
            best_tss = m["tss"]
            best_thresh = float(th)

    return best_thresh, best_tss


def train_run(config_path: str, seed: int = 0, epochs: Optional[int] = None) -> Path:
    """Train a single model run given config and seed."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    variant = config.get("variant", "B")
    window_hours = config.get("window_hours", 24)
    exp_id = config.get("experiment_id", f"{variant}_{window_hours}h")
    run_dir = Path(f"runs/{exp_id}/seed{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)

    # Setup logger
    log_file = run_dir / "train.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_file, mode="w"), logging.StreamHandler()],
        force=True,
    )
    logger = logging.getLogger(__name__)
    num_epochs = int(epochs if epochs is not None else config.get("epochs", 30))
    logger.info(f"Starting training run: experiment={exp_id}, variant={variant}, window={window_hours}h, seed={seed}, epochs={num_epochs}")

    set_seed(seed)

    # Save copy of config
    with open(run_dir / "config.yaml", "w") as f:
        yaml.dump(config, f)

    # Ensure processed data exists
    proc_dir = Path("data/processed")
    window_h = config.get("window_hours", 24)
    train_path = proc_dir / f"train_{window_h}h.json"
    val_path = proc_dir / f"val_{window_h}h.json"
    test_path = proc_dir / f"test_{window_h}h.json"
    if not (train_path.exists() and val_path.exists() and test_path.exists()):
        train_path = proc_dir / "train.json"
        val_path = proc_dir / "val.json"
        test_path = proc_dir / "test.json"

    if not (train_path.exists() and val_path.exists() and test_path.exists()):
        logger.info("Processed data not found. Building dataset...")
        build_dataset(config)

    train_df = pd.read_json(train_path)
    val_df = pd.read_json(val_path)
    test_df = pd.read_json(test_path)

    # Verify leakage again
    check_leakage(train_df, val_df, test_df)

    raw_dir = Path("data/raw")
    frames_csv = raw_dir / "sharp_frames.csv"
    if not frames_csv.exists():
        fetch_data(output_dir=str(raw_dir))
    frames_df = pd.read_csv(frames_csv)

    use_pil = bool(config.get("use_pil_attention", False) or variant == "D")
    use_sharp = bool(config.get("use_sharp_fusion", False) or variant in ["C", "D"])

    train_ds = SolarFlareDataset(
        train_df,
        frames_df,
        raw_dir=raw_dir,
        use_pil_attention=use_pil,
        use_sharp_fusion=use_sharp,
    )
    scaler = (train_ds.sharp_mean, train_ds.sharp_std)

    val_ds = SolarFlareDataset(
        val_df,
        frames_df,
        raw_dir=raw_dir,
        sharp_scaler=scaler,
        use_pil_attention=use_pil,
        use_sharp_fusion=use_sharp,
    )

    batch_size = int(config.get("batch_size", 32))
    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Compute positive class weight for weighted BCE
    pos_count = float(train_df["label"].sum())
    neg_count = float(len(train_df) - pos_count)
    pos_weight = torch.tensor([neg_count / max(1.0, pos_count)], device=device)
    logger.info(f"Train samples: {len(train_df)} (pos: {int(pos_count)}, neg: {int(neg_count)}). pos_weight: {pos_weight.item():.4f}")

    model = SolarFlarePredictor(
        variant=variant,
        use_sharp_fusion=use_sharp,
        use_pil_attention=use_pil,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    lr = float(config.get("lr", 0.0003))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    epochs = num_epochs
    best_val_loss = float("inf")
    best_model_path = run_dir / "model.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            images = batch["images"].to(device)
            sharp = batch["sharp"].to(device)
            pil = batch["pil"].to(device) if use_pil else None
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(images, sharp, pil)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(labels)

        train_loss /= max(1, len(train_ds))

        # Evaluate on validation
        model.eval()
        val_loss = 0.0
        val_probs = []
        val_labels = []
        with torch.no_grad():
            for batch in val_loader:
                images = batch["images"].to(device)
                sharp = batch["sharp"].to(device)
                pil = batch["pil"].to(device) if use_pil else None
                labels = batch["label"].to(device)

                logits = model(images, sharp, pil)
                loss = criterion(logits, labels)
                val_loss += loss.item() * len(labels)

                probs = torch.sigmoid(logits).cpu().numpy()
                val_probs.extend(probs)
                val_labels.extend(labels.cpu().numpy())

        val_loss /= max(1, len(val_ds))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)

        if epoch % 5 == 0 or epoch == epochs:
            logger.info(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    # Load best model and tune threshold on validation set
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    val_probs = []
    val_labels = []
    with torch.no_grad():
        for batch in val_loader:
            images = batch["images"].to(device)
            sharp = batch["sharp"].to(device)
            pil = batch["pil"].to(device) if use_pil else None
            labels = batch["label"].to(device)

            logits = model(images, sharp, pil)
            probs = torch.sigmoid(logits).cpu().numpy()
            val_probs.extend(probs)
            val_labels.extend(labels.cpu().numpy())

    val_probs = np.array(val_probs)
    val_labels = np.array(val_labels)
    best_threshold, val_tss = find_optimal_threshold(val_labels, val_probs)
    logger.info(f"Optimal validation threshold: {best_threshold:.4f} (Val TSS: {val_tss:.4f})")

    # Freeze threshold
    thresh_data = {"threshold": best_threshold, "val_tss": val_tss}
    with open(run_dir / "threshold.json", "w") as f:
        json.dump(thresh_data, f, indent=2)

    return run_dir


def eval_run(run_dir: Union[str, Path]) -> Dict[str, float]:
    """Evaluate a trained run on the test set using the frozen threshold."""
    run_dir = Path(run_dir)
    config_path = run_dir / "config.yaml"
    model_path = run_dir / "model.pt"
    thresh_path = run_dir / "threshold.json"

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    with open(thresh_path, "r") as f:
        thresh_info = json.load(f)

    threshold = float(thresh_info["threshold"])
    variant = config.get("variant", "B")

    proc_dir = Path("data/processed")
    window_h = config.get("window_hours", 24)
    train_path = proc_dir / f"train_{window_h}h.json"
    test_path = proc_dir / f"test_{window_h}h.json"
    if not train_path.exists():
        train_path = proc_dir / "train.json"
    if not test_path.exists():
        test_path = proc_dir / "test.json"

    train_df = pd.read_json(train_path)
    test_df = pd.read_json(test_path)

    raw_dir = Path("data/raw")
    frames_df = pd.read_csv(raw_dir / "sharp_frames.csv")

    use_pil = bool(config.get("use_pil_attention", False) or variant == "D")
    use_sharp = bool(config.get("use_sharp_fusion", False) or variant in ["C", "D"])

    # Build scaler from training set only
    train_ds = SolarFlareDataset(
        train_df,
        frames_df,
        raw_dir=raw_dir,
        use_pil_attention=use_pil,
        use_sharp_fusion=use_sharp,
    )
    scaler = (train_ds.sharp_mean, train_ds.sharp_std)

    test_ds = SolarFlareDataset(
        test_df,
        frames_df,
        raw_dir=raw_dir,
        sharp_scaler=scaler,
        use_pil_attention=use_pil,
        use_sharp_fusion=use_sharp,
    )

    batch_size = int(config.get("batch_size", 32))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SolarFlarePredictor(
        variant=variant,
        use_sharp_fusion=use_sharp,
        use_pil_attention=use_pil,
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    test_probs = []
    test_labels = []
    with torch.no_grad():
        for batch in test_loader:
            images = batch["images"].to(device)
            sharp = batch["sharp"].to(device)
            pil = batch["pil"].to(device) if use_pil else None
            labels = batch["label"].to(device)

            logits = model(images, sharp, pil)
            probs = torch.sigmoid(logits).cpu().numpy()
            test_probs.extend(probs)
            test_labels.extend(labels.cpu().numpy())

    test_probs = np.array(test_probs)
    test_labels = np.array(test_labels)

    # Apply frozen threshold on full test set
    test_preds = (test_probs >= threshold).astype(int)
    metrics = compute_metrics(test_labels, test_preds, y_prob=test_probs)
    metrics["threshold"] = threshold
    metrics["n_samples"] = len(test_df)
    metrics["pos_samples"] = int(np.sum(test_labels == 1))
    metrics["neg_samples"] = int(np.sum(test_labels == 0))

    out_metrics_file = run_dir / "metrics.json"
    with open(out_metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)

    # Also evaluate on common 691-sample test subset
    common_path = proc_dir / "test_common_691.json"
    if common_path.exists():
        with open(common_path) as f:
            common_samples = json.load(f)
        # Slicing terminal frames matching window_hours
        n_frames = window_h // 6
        sliced_common = []
        for s in common_samples:
            s_copy = dict(s)
            s_copy["frames"] = s["frames"][-n_frames:]
            sliced_common.append(s_copy)
        common_df = pd.DataFrame(sliced_common)

        common_ds = SolarFlareDataset(
            common_df,
            frames_df,
            raw_dir=raw_dir,
            sharp_scaler=scaler,
            use_pil_attention=use_pil,
            use_sharp_fusion=use_sharp,
        )
        common_loader = DataLoader(common_ds, batch_size=batch_size, shuffle=False)

        c_probs = []
        c_labels = []
        with torch.no_grad():
            for batch in common_loader:
                images = batch["images"].to(device)
                sharp = batch["sharp"].to(device)
                pil = batch["pil"].to(device) if use_pil else None
                labels = batch["label"].to(device)

                logits = model(images, sharp, pil)
                probs = torch.sigmoid(logits).cpu().numpy()
                c_probs.extend(probs)
                c_labels.extend(labels.cpu().numpy())

        c_probs = np.array(c_probs)
        c_labels = np.array(c_labels)
        c_preds = (c_probs >= threshold).astype(int)
        c_metrics = compute_metrics(c_labels, c_preds, y_prob=c_probs)
        c_metrics["threshold"] = threshold
        c_metrics["n_samples"] = len(common_df)
        c_metrics["pos_samples"] = int(np.sum(c_labels == 1))
        c_metrics["neg_samples"] = int(np.sum(c_labels == 0))

        out_common_file = run_dir / "metrics_common.json"
        with open(out_common_file, "w") as f:
            json.dump(c_metrics, f, indent=2)

    return metrics


def report_results(runs_root: str = "runs", results_dir: str = "results") -> pd.DataFrame:
    """Aggregate all runs into results/summary.csv with mean +/- std per variant."""
    root = Path(runs_root)
    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    if not root.exists():
        df_empty = pd.DataFrame(columns=["variant", "window_hours", "seeds_count", "tss", "hss", "recall", "precision", "far_ratio", "far_rate"])
        df_empty.to_csv(res_dir / "summary.csv", index=False)
        return df_empty

    # Group runs by variant directory (e.g. B_24h)
    for variant_dir in sorted(root.iterdir()):
        if not variant_dir.is_dir():
            continue
        parts = variant_dir.name.split("_")
        variant_name = parts[0]
        window = parts[1] if len(parts) > 1 else "24h"

        seed_metrics = []
        for seed_dir in sorted(variant_dir.iterdir()):
            if not seed_dir.is_dir():
                continue
            metrics_path = seed_dir / "metrics.json"
            if metrics_path.exists():
                with open(metrics_path, "r") as f:
                    seed_metrics.append(json.load(f))

        if not seed_metrics:
            continue

        metric_keys = ["tss", "hss", "recall", "precision", "far_ratio", "far_rate", "roc_auc", "pr_auc"]
        summary_row = {
            "variant": variant_name,
            "window": window,
            "n_seeds": len(seed_metrics),
        }

        for k in metric_keys:
            vals = [m[k] for m in seed_metrics if k in m]
            if vals:
                mean_v = float(np.mean(vals))
                std_v = float(np.std(vals))
                summary_row[f"{k}_mean"] = round(mean_v, 4)
                summary_row[f"{k}_std"] = round(std_v, 4)
                summary_row[k] = f"{mean_v:.3f} ± {std_v:.3f}"

        rows.append(summary_row)

    df_summary = pd.DataFrame(rows)
    df_summary.to_csv(res_dir / "summary.csv", index=False)
    return df_summary
