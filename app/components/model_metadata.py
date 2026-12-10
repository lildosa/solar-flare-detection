"""Technical details drawer containing hardware, software, tensors, and SHARP telemetry."""

from typing import Dict, Any, Optional
import torch
import numpy as np
import pandas as pd
import streamlit as st

try:
    from app.utils import MODEL_SPECS, RUNS_DIR, SHARP_NUMERIC_COLUMNS
except ImportError:
    from utils import MODEL_SPECS, RUNS_DIR, SHARP_NUMERIC_COLUMNS


def render_technical_details_drawer(
    config_name: str,
    seed: int,
    sample: Dict[str, Any],
    sample_tensor: Dict[str, Any],
    frames_df: pd.DataFrame,
    device_name: str,
    model_lat_ms: Optional[float] = None,
    total_lat_ms: Optional[float] = None
):
    """Render the expandable technical details section with zero duplicated metadata."""
    with st.expander("TECHNICAL DETAILS & TELEMETRY AUDIT", expanded=False):
        spec = MODEL_SPECS[config_name]
        ckpt_path = f"runs/{config_name}/seed{seed}/model.pt"
        ar_id = sample["ar_id"]
        t_dt = pd.to_datetime(sample["t"])

        param_counts = {
            "A_24h": 257601,
            "B_24h": 356929,
            "C_24h": 357569,
            "D_24h": 358849,
            "D_48h": 358849,
            "D_72h": 358849,
        }
        n_params = param_counts.get(config_name, 358849)

        # Tensor dimensions
        img_shape = list(sample_tensor["images"].shape)
        sharp_shape = list(sample_tensor["sharp"].shape)
        pil_shape = list(sample_tensor["pil"].shape) if sample_tensor.get("pil") is not None else [1]

        col_sys, col_audit = st.columns(2, gap="large")

        with col_sys:
            st.markdown("##### System & Checkpoint Provenance")
            sys_rows = [
                ("Checkpoint Path", ckpt_path),
                ("Architecture", f"Variant {spec['variant']} ({spec['name']})"),
                ("Trainable Parameters", f"{n_params:,}"),
                ("Input Image Tensor", f"{img_shape}"),
                ("SHARP Tensor Dimension", f"{sharp_shape}"),
                ("PIL Prior Tensor", f"{pil_shape}"),
                ("Compute Device", device_name.upper()),
                ("PyTorch Version", f"{torch.__version__}"),
                ("Model Forward Latency", f"{model_lat_ms:.2f} ms" if model_lat_ms else "--"),
                ("Total Pipeline Latency", f"{total_lat_ms:.2f} ms" if total_lat_ms else "--")
            ]
            rows_html = "".join([f"<tr><td>{k}</td><td><strong>{v}</strong></td></tr>" for k, v in sys_rows])
            st.markdown(f'<table class="min-table"><tbody>{rows_html}</tbody></table>', unsafe_allow_html=True)

        with col_audit:
            st.markdown("##### SDO/HMI SHARP Magnetic Parameters")
            t_match = frames_df[(frames_df["ar_id"] == ar_id) & (frames_df["timestamp"] == t_dt)]
            if len(t_match) > 0:
                s_row = t_match.iloc[0]
                sharp_tensor_vals = sample_tensor["sharp"].numpy()

                st.caption("Comparison of raw JSOC catalog values vs. standardized input tensor:")
                p_rows = []
                for idx, col in enumerate(SHARP_NUMERIC_COLUMNS[:9]):
                    raw_v = float(s_row.get(col, 0.0))
                    std_v = float(sharp_tensor_vals[idx])
                    raw_str = f"{raw_v:.2e}" if abs(raw_v) >= 1e5 else f"{raw_v:.4f}"
                    p_rows.append(f"<tr><td>{col}</td><td>{raw_str}</td><td><strong>{std_v:+.4f}</strong></td></tr>")

                p_table = "".join(p_rows)
                st.markdown(f"""
                <table class="min-table">
                    <thead><tr><th>Parameter</th><th>Raw Catalog</th><th>Standardized</th></tr></thead>
                    <tbody>{p_table}</tbody>
                </table>
                """, unsafe_allow_html=True)
            else:
                st.info("SHARP telemetry record not found for this timestamp.")
