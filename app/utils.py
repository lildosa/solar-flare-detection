"""Shared utilities, model caches, and data access for the Solar Flare Research Terminal."""

import os
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch
import streamlit as st

from flare.models import SolarFlarePredictor
from flare.pil import extract_pil_mask_numpy
from flare.data import SolarFlareDataset, SHARP_NUMERIC_COLUMNS

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RUNS_DIR = ROOT_DIR / "runs"
CONFIGS_DIR = ROOT_DIR / "configs"

MODEL_SPECS = {
    "A_24h": {
        "variant": "A",
        "name": "Single-Frame CNN",
        "window_hours": 24,
        "n_frames": 1,
        "use_sharp": False,
        "use_pil": False,
        "desc": "Baseline single-frame 4-block CNN encoder operating on latest observation frame."
    },
    "B_24h": {
        "variant": "B",
        "name": "CNN-BiLSTM (24h)",
        "window_hours": 24,
        "n_frames": 4,
        "use_sharp": False,
        "use_pil": False,
        "desc": "Spatiotemporal CNN-BiLSTM processing 4 frames at 6h cadence over 24h history."
    },
    "C_24h": {
        "variant": "C",
        "name": "CNN-BiLSTM + SHARP Fusion",
        "window_hours": 24,
        "n_frames": 4,
        "use_sharp": True,
        "use_pil": False,
        "desc": "CNN-BiLSTM fused with 18 standardized physical SHARP summary parameters."
    },
    "D_24h": {
        "variant": "D",
        "name": "CNN-BiLSTM + SHARP + PIL (24h)",
        "window_hours": 24,
        "n_frames": 4,
        "use_sharp": True,
        "use_pil": True,
        "desc": "Full hybrid: CNN-BiLSTM + 18 SHARP features + algorithmic PIL spatial attention."
    },
    "D_48h": {
        "variant": "D",
        "name": "CNN-BiLSTM + SHARP + PIL (48h)",
        "window_hours": 48,
        "n_frames": 8,
        "use_sharp": True,
        "use_pil": True,
        "desc": "Full hybrid evaluated on 48h observation history (8 frames at 6h cadence)."
    },
    "D_72h": {
        "variant": "D",
        "name": "CNN-BiLSTM + SHARP + PIL (72h)",
        "window_hours": 72,
        "n_frames": 12,
        "use_sharp": True,
        "use_pil": True,
        "desc": "Full hybrid evaluated on 72h observation history (12 frames at 6h cadence)."
    },
}


@st.cache_data(show_spinner=False)
def load_test_manifest() -> List[Dict[str, Any]]:
    """Load the held-out test dataset manifest (691 common anchors)."""
    manifest_path = DATA_DIR / "processed" / "test_common_691.json"
    if not manifest_path.exists():
        # Fallback to test_72h or test.json
        manifest_path = DATA_DIR / "processed" / "test_72h.json"
    with open(manifest_path, "r") as f:
        samples = json.load(f)
    return samples


@st.cache_data(show_spinner=False)
def load_sharp_frames() -> pd.DataFrame:
    """Load SHARP magnetic parameter records."""
    csv_path = DATA_DIR / "raw" / "sharp_frames.csv"
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@st.cache_resource(show_spinner=False)
def get_cached_dataset() -> SolarFlareDataset:
    """Build and cache the PyTorch evaluation dataset."""
    samples = load_test_manifest()
    samples_df = pd.DataFrame(samples)
    frames_df = load_sharp_frames()
    proc_dir = DATA_DIR / "processed" / "real_hmi"

    ds = SolarFlareDataset(
        samples_df=samples_df,
        frames_df=frames_df,
        proc_dir=proc_dir,
        manifest_path=None,
        use_pil_attention=True,
        use_sharp_fusion=True,
        use_two_channel=False
    )
    return ds


@st.cache_resource(show_spinner=False)
def load_model_checkpoint(config_name: str, seed: int = 0) -> Tuple[SolarFlarePredictor, float, str]:
    """Load trained model weights and frozen validation threshold.

    Returns:
        (model, frozen_threshold, device_name)
    """
    if config_name not in MODEL_SPECS:
        raise ValueError(f"Unknown config: {config_name}")

    spec = MODEL_SPECS[config_name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SolarFlarePredictor(
        variant=spec["variant"],
        use_sharp_fusion=spec["use_sharp"],
        use_pil_attention=spec["use_pil"]
    )

    ckpt_path = RUNS_DIR / config_name / f"seed{seed}" / "model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Load frozen threshold
    thresh_path = RUNS_DIR / config_name / f"seed{seed}" / "threshold.json"
    if thresh_path.exists():
        with open(thresh_path, "r") as f:
            t_data = json.load(f)
            threshold = float(t_data.get("threshold", 0.5))
    else:
        threshold = 0.5

    return model, threshold, str(device)


def load_raw_observation_arrays(ar_id: int, timestamp_str: str) -> Dict[str, Optional[np.ndarray]]:
    """Load real HMI Br array and validity mask directly from disk.

    Returns:
        dict with keys: 'br', 'validmask', 'pil'
    """
    proc_dir = DATA_DIR / "processed" / "real_hmi"
    t_dt = pd.to_datetime(timestamp_str)
    t_clean = t_dt.strftime("%Y%m%d_%H%M%S")

    br_path = proc_dir / f"real_ar_{ar_id}_{t_clean}_Br.npy"
    mask_path = proc_dir / f"real_ar_{ar_id}_{t_clean}_validmask.npy"

    br_arr = np.load(br_path).astype(np.float32) if br_path.exists() else None
    mask_arr = np.load(mask_path).astype(np.float32) if mask_path.exists() else None

    if br_arr is not None:
        pil_arr = extract_pil_mask_numpy(br_arr, threshold=150.0, kernel_size=5)
    else:
        pil_arr = None

    return {
        "br": br_arr,
        "validmask": mask_arr,
        "pil": pil_arr,
        "br_path": str(br_path) if br_path.exists() else None
    }


def run_model_inference(
    model: SolarFlarePredictor,
    sample: Dict[str, torch.Tensor],
    spec: Dict[str, Any],
    device: torch.device
) -> Tuple[float, float]:
    """Execute single-sample inference and return (probability, latency_ms)."""
    n_frames = spec["n_frames"]
    use_sharp = spec["use_sharp"]
    use_pil = spec["use_pil"]

    # Slice sequence frames: (1, n_frames, 1, 64, 64)
    # Ensure memory is contiguous before model.view()
    images = sample["images"][-n_frames:].unsqueeze(0).contiguous().to(device)
    sharp = sample["sharp"].unsqueeze(0).to(device) if use_sharp else None
    pil = sample["pil"][-n_frames:].unsqueeze(0).contiguous().to(device) if use_pil else None

    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = model(images, sharp, pil)
        prob = torch.sigmoid(logits).item()
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return prob, latency_ms
