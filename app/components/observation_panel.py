"""Compact horizontal observation and model configuration control bar."""

from typing import Tuple
import pandas as pd
import streamlit as st

try:
    from app.utils import MODEL_SPECS, load_test_manifest
except ImportError:
    from utils import MODEL_SPECS, load_test_manifest


def render_observation_panel() -> Tuple[int, str, int, int, bool]:
    """Render compact horizontal observation controls.

    Returns:
        (sample_index, selected_model_name, sequence_hours, seed_choice, run_btn_clicked)
    """
    manifest = load_test_manifest()

    # Observation selector items: formatted cleanly and compactly
    obs_options = {}
    for idx, s in enumerate(manifest):
        ar = s["ar_id"]
        t_dt = pd.to_datetime(s["t"])
        lbl = "M/X" if s["label"] == 1 else "Quiet"
        obs_options[f"#{idx:03d} | HARP {ar} | {t_dt.strftime('%Y-%m-%d %H:%M')} | {lbl}"] = idx

    # Compact single-row or two-tier horizontal grid
    col_obs, col_model, col_win, col_seed, col_btn = st.columns([2.4, 1.2, 1.1, 0.9, 1.1], gap="small")

    with col_obs:
        selected_label = st.selectbox(
            "Observation Anchor (t)",
            options=list(obs_options.keys()),
            index=0,
            key="obs_select_box"
        )
        sample_idx = obs_options[selected_label]

    with col_model:
        model_names = list(MODEL_SPECS.keys())
        selected_model = st.selectbox(
            "Model",
            options=model_names,
            index=3,  # D_24h default
            key="model_select_box"
        )

    with col_win:
        spec = MODEL_SPECS[selected_model]
        forced_w = spec["window_hours"]
        if forced_w in [48, 72]:
            sequence_hours = st.selectbox("Window", options=[forced_w], index=0)
        else:
            sequence_hours = st.selectbox("Window", options=[24, 48, 72], index=0)

    with col_seed:
        seed_choice = st.selectbox("Seed", options=[0, 1, 2, 3, 4], index=0)

    with col_btn:
        st.markdown("<div style='height: 24px'></div>", unsafe_allow_html=True)
        run_btn = st.button("RUN INFERENCE", type="primary", use_container_width=True)

    return sample_idx, selected_model, sequence_hours, seed_choice, run_btn
