"""Clean, compact ground truth validation table."""

from typing import Optional
import streamlit as st


def render_validation_summary(
    probability: Optional[float],
    threshold: float,
    ground_truth_label: Optional[float]
):
    """Render a clean 3-row ground truth verification table."""
    st.markdown('<div class="min-section-title"><span>GROUND TRUTH VALIDATION</span><span>GOES ARCHIVE</span></div>', unsafe_allow_html=True)

    if probability is None:
        st.markdown("""
        <table class="min-table">
            <thead>
                <tr><th>PROPERTY</th><th>RESULT</th></tr>
            </thead>
            <tbody>
                <tr><td>Prediction</td><td style="color: #666;">Awaiting inference execution</td></tr>
                <tr><td>GOES label</td><td style="color: #666;">--</td></tr>
                <tr><td>Evaluation</td><td style="color: #666;">--</td></tr>
            </tbody>
        </table>
        """, unsafe_allow_html=True)
        return

    is_pred_pos = (probability >= threshold)
    pred_text = "Positive (Flare)" if is_pred_pos else "Negative (Quiet)"

    if ground_truth_label is None:
        gt_text = "Not Available"
        eval_cat = "N/A"
    else:
        is_gt_pos = (int(ground_truth_label) == 1)
        gt_text = "Positive (Confirmed M/X Flare)" if is_gt_pos else "Negative (No Flare Observed)"

        if is_pred_pos and is_gt_pos:
            eval_cat = "TP (True Positive) · Correct Detection"
        elif is_pred_pos and not is_gt_pos:
            eval_cat = "FP (False Positive) · False Alarm"
        elif not is_pred_pos and not is_gt_pos:
            eval_cat = "TN (True Negative) · Correct Quiet"
        else:
            eval_cat = "FN (False Negative) · Missed Detection"

    table_html = f"""
    <table class="min-table">
        <thead>
            <tr><th>PROPERTY</th><th>RESULT</th></tr>
        </thead>
        <tbody>
            <tr><td>Prediction</td><td><strong>{pred_text}</strong> ({probability*100:.2f}%)</td></tr>
            <tr><td>GOES label</td><td><strong>{gt_text}</strong></td></tr>
            <tr><td>Evaluation</td><td><strong>{eval_cat}</strong></td></tr>
        </tbody>
    </table>
    """
    st.markdown(table_html, unsafe_allow_html=True)
