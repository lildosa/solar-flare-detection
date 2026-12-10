"""Minimal, aligned scientific visualizations of SDO/HMI observations."""

from typing import Dict, Any, Optional
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

try:
    from app.utils import load_raw_observation_arrays
except ImportError:
    from utils import load_raw_observation_arrays


def render_aligned_observations(sample: Dict[str, Any]):
    """Render 3 aligned visualizations (Br, Validity Mask, Algorithmic PIL Prior) with minimal captions."""
    ar_id = sample["ar_id"]
    t_str = sample["t"]

    obs_arrays = load_raw_observation_arrays(ar_id, t_str)
    br = obs_arrays["br"]
    mask = obs_arrays["validmask"]
    pil = obs_arrays["pil"]

    st.markdown('<div class="min-section-title"><span>OBSERVATIONS (TERMINAL FRAME t)</span><span>SDO/HMI 64x64</span></div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3, gap="medium")

    # 1. Br Magnetogram
    with col1:
        if br is not None:
            fig, ax = plt.subplots(figsize=(2.8, 2.8), dpi=130)
            fig.patch.set_facecolor("#111111")
            ax.set_facecolor("#111111")
            vmax = max(100.0, float(np.percentile(np.abs(br), 99.5)))
            im = ax.imshow(br, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
            ax.axis("off")
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.set_facecolor("#111111")
            cbar.ax.tick_params(colors="#858585", labelsize=6)
            cbar.outline.set_edgecolor("#292929")
            fig.tight_layout(pad=0.3)
            st.pyplot(fig)
            plt.close(fig)
            st.markdown(f'<div class="vis-caption">B_r Magnetogram · [{np.min(br):.0f}, {np.max(br):.0f}] G</div>', unsafe_allow_html=True)
        else:
            st.info("B_r Array Not Available")

    # 2. Photospheric Validity Mask
    with col2:
        if mask is not None:
            fig, ax = plt.subplots(figsize=(2.8, 2.8), dpi=130)
            fig.patch.set_facecolor("#111111")
            ax.set_facecolor("#111111")
            im = ax.imshow(mask, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.axis("off")
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.set_facecolor("#111111")
            cbar.ax.tick_params(colors="#858585", labelsize=6)
            cbar.outline.set_edgecolor("#292929")
            fig.tight_layout(pad=0.3)
            st.pyplot(fig)
            plt.close(fig)
            valid_pct = (np.sum(mask == 1) / mask.size) * 100.0
            st.markdown(f'<div class="vis-caption">Photospheric Mask · {valid_pct:.1f}% Valid</div>', unsafe_allow_html=True)
        else:
            st.info("Validity Mask Not Available")

    # 3. Algorithmic PIL Spatial Prior
    with col3:
        if pil is not None:
            pos_pixels = int(np.sum(pil > 0))
            if pos_pixels == 0:
                # Explicit empty mask notice per Part 2.C
                st.markdown("""
                <div class="empty-pil-notice">
                    <strong>EMPTY PIL MASK</strong>
                    No high-gradient polarity inversion line detected (|B_r| &lt; 150G or unipolar flux).
                </div>
                """, unsafe_allow_html=True)
                st.markdown('<div class="vis-caption">Algorithmic Spatial Prior · 0 Active Pixels</div>', unsafe_allow_html=True)
            else:
                fig, ax = plt.subplots(figsize=(2.8, 2.8), dpi=130)
                fig.patch.set_facecolor("#111111")
                ax.set_facecolor("#111111")
                im = ax.imshow(pil, cmap="inferno", vmin=0.0, vmax=1.0, interpolation="nearest")
                ax.axis("off")
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.ax.set_facecolor("#111111")
                cbar.ax.tick_params(colors="#858585", labelsize=6)
                cbar.outline.set_edgecolor("#292929")
                fig.tight_layout(pad=0.3)
                st.pyplot(fig)
                plt.close(fig)
                pil_pct = (pos_pixels / pil.size) * 100.0
                st.markdown(f'<div class="vis-caption">Algorithmic Spatial Prior · {pil_pct:.1f}% Area</div>', unsafe_allow_html=True)
        else:
            st.info("PIL Prior Not Available")
