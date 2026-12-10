"""Compact minimal header for the Solar Flare Research Terminal."""

import torch
import streamlit as st


def render_minimal_header():
    """Render a clean, low-density horizontal header."""
    device_str = "CUDA" if torch.cuda.is_available() else "CPU"
    header_html = f"""
    <div class="min-header">
        <div class="min-title">SOLAR FLARE PREDICTION</div>
        <div class="min-meta">
            <div>DATA <span>SDO/HMI SHARP</span></div>
            <div>VERIFICATION <span>GOES</span></div>
            <div>MODEL <span>CNN-BiLSTM</span></div>
            <div>STATUS <span>ONLINE ({device_str})</span></div>
        </div>
    </div>
    """
    st.markdown(header_html, unsafe_allow_html=True)
