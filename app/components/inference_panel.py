"""Minimal prediction centerpiece component."""

from typing import Optional
import streamlit as st


def render_prediction_centerpiece(
    probability: Optional[float],
    threshold: float,
    model_latency_ms: float,
    total_latency_ms: float,
    forecast_horizon: str = "(t, t + 24h]"
):
    """Render the predicted probability as the clean visual centerpiece."""
    if probability is None:
        st.markdown("""
        <div class="pred-container">
            <div class="pred-caption">PREDICTED M/X-CLASS FLARE PROBABILITY</div>
            <div class="pred-number" style="color: #444444;">--.-%</div>
            <div class="pred-badge-neg">STANDBY · CLICK RUN INFERENCE</div>
            <div class="pred-metrics-row">
                <div class="pred-metric-item">THRESHOLD: <strong>--</strong></div>
                <div class="pred-metric-item">HORIZON: <strong>(t, t + 24h]</strong></div>
                <div class="pred-metric-item">LATENCY: <strong>--</strong></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        return

    is_positive = (probability >= threshold)
    prob_pct = probability * 100.0
    thresh_pct = threshold * 100.0
    margin = probability - threshold
    margin_sign = "+" if margin >= 0 else ""

    badge_html = (
        '<div class="pred-badge-pos">POSITIVE PREDICTION · M/X FLARE EXPECTED</div>'
        if is_positive else
        '<div class="pred-badge-neg">NEGATIVE PREDICTION · QUIET CONDITIONS</div>'
    )

    pred_html = f"""
    <div class="pred-container">
        <div class="pred-caption">PREDICTED M/X-CLASS FLARE PROBABILITY (P_flare)</div>
        <div class="pred-number">{prob_pct:.2f}%</div>
        {badge_html}
        <div class="pred-metrics-row">
            <div class="pred-metric-item">FROZEN THRESHOLD: <strong>{threshold:.4f} ({thresh_pct:.1f}%)</strong></div>
            <div class="pred-metric-item">DECISION MARGIN: <strong>{margin_sign}{margin:.4f}</strong></div>
            <div class="pred-metric-item">HORIZON: <strong>{forecast_horizon}</strong></div>
            <div class="pred-metric-item">MODEL FORWARD: <strong>{model_latency_ms:.2f} ms</strong></div>
            <div class="pred-metric-item">END-TO-END: <strong>{total_latency_ms:.2f} ms</strong></div>
        </div>
    </div>
    """
    st.markdown(pred_html, unsafe_allow_html=True)
