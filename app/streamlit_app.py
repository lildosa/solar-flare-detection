"""SOLAR FLARE RESEARCH TERMINAL
Minimal black-and-white scientific research interface for CNN-BiLSTM Solar Flare Prediction.
"""

import sys
from pathlib import Path
import time
import pandas as pd
import numpy as np
import torch
import streamlit as st

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

# Streamlit Page Config
st.set_page_config(
    page_title="Solar Flare Prediction · Terminal",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Load minimal CSS
CSS_PATH = APP_DIR / "styles" / "theme.css"
if CSS_PATH.exists():
    with open(CSS_PATH, "r") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Imports
try:
    from app.utils import (
        load_test_manifest,
        load_sharp_frames,
        get_cached_dataset,
        load_model_checkpoint,
        run_model_inference,
        MODEL_SPECS,
    )
    from app.components.navigation import render_minimal_header
    from app.components.observation_panel import render_observation_panel
    from app.components.magnetogram_viewer import render_aligned_observations
    from app.components.inference_panel import render_prediction_centerpiece
    from app.components.validation_panel import render_validation_summary
    from app.components.model_metadata import render_technical_details_drawer
except ImportError:
    from utils import (
        load_test_manifest,
        load_sharp_frames,
        get_cached_dataset,
        load_model_checkpoint,
        run_model_inference,
        MODEL_SPECS,
    )
    from components.navigation import render_minimal_header
    from components.observation_panel import render_observation_panel
    from components.magnetogram_viewer import render_aligned_observations
    from components.inference_panel import render_prediction_centerpiece
    from components.validation_panel import render_validation_summary
    from components.model_metadata import render_technical_details_drawer


def main():
    # 1. Compact Header
    render_minimal_header()

    # Preload dataset & metadata
    manifest = load_test_manifest()
    frames_df = load_sharp_frames()
    dataset = get_cached_dataset()

    # 2. Compact Observation Controls Bar
    sample_idx, selected_model, sequence_hours, selected_seed, run_clicked = render_observation_panel()
    sample = manifest[sample_idx]
    spec = MODEL_SPECS[selected_model]

    # Initialize session state for inferences
    if "inference_cache" not in st.session_state:
        st.session_state["inference_cache"] = {}

    cache_key = f"{sample_idx}_{selected_model}_{selected_seed}"

    # Handle Inference Execution
    if run_clicked:
        t_start = time.perf_counter()
        try:
            with st.spinner(f"Running {selected_model} (Seed {selected_seed})..."):
                model, threshold, dev_name = load_model_checkpoint(selected_model, seed=selected_seed)
                ds_sample = dataset[sample_idx]
                device = torch.device(dev_name)

                # Pure model forward timing
                prob, model_lat_ms = run_model_inference(
                    model=model,
                    sample=ds_sample,
                    spec=spec,
                    device=device
                )
                total_lat_ms = (time.perf_counter() - t_start) * 1000.0

                st.session_state["inference_cache"][cache_key] = {
                    "probability": prob,
                    "threshold": threshold,
                    "model_lat_ms": model_lat_ms,
                    "total_lat_ms": total_lat_ms,
                    "device": dev_name,
                    "error": None
                }
        except Exception as e:
            st.session_state["inference_cache"][cache_key] = {
                "probability": None,
                "threshold": 0.5,
                "model_lat_ms": 0.0,
                "total_lat_ms": 0.0,
                "device": "CPU",
                "error": str(e)
            }

    # Retrieve current inference state
    current_res = st.session_state["inference_cache"].get(cache_key)
    prob_val = current_res["probability"] if current_res else None
    thresh_val = current_res["threshold"] if current_res else 0.5
    model_lat = current_res["model_lat_ms"] if current_res else 0.0
    total_lat = current_res["total_lat_ms"] if current_res else 0.0
    device_val = current_res["device"] if current_res else "CPU"

    st.markdown("<div style='height: 0.5rem'></div>", unsafe_allow_html=True)

    # 3. Three Aligned Scientific Visualizations
    render_aligned_observations(sample)

    st.markdown("<div style='height: 0.5rem'></div>", unsafe_allow_html=True)

    # 4. Prediction Centerpiece
    render_prediction_centerpiece(
        probability=prob_val,
        threshold=thresh_val,
        model_latency_ms=model_lat,
        total_latency_ms=total_lat,
        forecast_horizon="(t, t + 24h]"
    )

    st.markdown("<div style='height: 0.5rem'></div>", unsafe_allow_html=True)

    # 5. Clean 3-Row Ground Truth Validation Table
    render_validation_summary(
        probability=prob_val,
        threshold=thresh_val,
        ground_truth_label=sample.get("label")
    )

    st.markdown("<div style='height: 0.75rem'></div>", unsafe_allow_html=True)

    # 6. Technical Details Expandable Section
    ds_tensor = dataset[sample_idx]
    render_technical_details_drawer(
        config_name=selected_model,
        seed=selected_seed,
        sample=sample,
        sample_tensor=ds_tensor,
        frames_df=frames_df,
        device_name=device_val,
        model_lat_ms=model_lat if prob_val is not None else None,
        total_lat_ms=total_lat if prob_val is not None else None
    )


if __name__ == "__main__":
    main()
