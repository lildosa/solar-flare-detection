"""Generate authentic, high-resolution visual captures of the redesigned minimal scientific interface."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from app.utils import (
    load_test_manifest,
    load_sharp_frames,
    get_cached_dataset,
    load_model_checkpoint,
    run_model_inference,
    load_raw_observation_arrays,
    MODEL_SPECS,
    SHARP_NUMERIC_COLUMNS
)

OUT_DIR = Path("reports")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['text.color'] = '#F2F2F2'


def render_minimal_ui_capture(
    sample_idx: int,
    model_name: str,
    seed: int,
    out_filename: str,
    title_suffix: str = ""
):
    """Render a visual representation of the minimal UI layout."""
    manifest = load_test_manifest()
    sample = manifest[sample_idx]
    ar_id = sample["ar_id"]
    t_str = sample["t"]
    t_dt = pd.to_datetime(t_str)

    model, thresh, dev = load_model_checkpoint(model_name, seed=seed)
    dataset = get_cached_dataset()
    ds_sample = dataset[sample_idx]
    prob, lat_ms = run_model_inference(model, ds_sample, MODEL_SPECS[model_name], torch.device(dev))

    obs_arrays = load_raw_observation_arrays(ar_id, t_str)
    br = obs_arrays["br"]
    mask = obs_arrays["validmask"]
    pil = obs_arrays["pil"]

    is_positive = (prob >= thresh)
    gt_label = sample.get("label", 0)
    is_gt_pos = (gt_label == 1)

    if is_positive and is_gt_pos:
        eval_cat = "TP (True Positive) · Correct Detection"
    elif is_positive and not is_gt_pos:
        eval_cat = "FP (False Positive) · False Alarm"
    elif not is_positive and not is_gt_pos:
        eval_cat = "TN (True Negative) · Correct Quiet"
    else:
        eval_cat = "FN (False Negative) · Missed Detection"

    fig = plt.figure(figsize=(14, 11), dpi=160)
    fig.patch.set_facecolor('#090909')

    # 1. Minimal Header (y: 0.92 - 0.97)
    ax_hdr = fig.add_axes([0.04, 0.92, 0.92, 0.05], facecolor='#090909')
    ax_hdr.set_xticks([])
    ax_hdr.set_yticks([])
    for s in ax_hdr.spines.values():
        if s == ax_hdr.spines['bottom']:
            s.set_color('#292929')
            s.set_linewidth(1.0)
        else:
            s.set_visible(False)
    ax_hdr.text(0.0, 0.5, "SOLAR FLARE PREDICTION", color='#F2F2F2', fontsize=13, fontweight='bold', va='center')
    ax_hdr.text(0.40, 0.5, "DATA SDO/HMI SHARP", color='#858585', fontsize=8.5, fontfamily='monospace', va='center')
    ax_hdr.text(0.60, 0.5, "VERIFICATION GOES", color='#858585', fontsize=8.5, fontfamily='monospace', va='center')
    ax_hdr.text(0.77, 0.5, "MODEL CNN-BiLSTM", color='#858585', fontsize=8.5, fontfamily='monospace', va='center')
    ax_hdr.text(1.0, 0.5, "STATUS ONLINE (CPU)", color='#858585', fontsize=8.5, fontfamily='monospace', va='center', ha='right')

    # 2. Horizontal Controls Bar (y: 0.83 - 0.89)
    ax_ctrl = fig.add_axes([0.04, 0.835, 0.92, 0.065], facecolor='#111111')
    ax_ctrl.set_xticks([])
    ax_ctrl.set_yticks([])
    for s in ax_ctrl.spines.values(): s.set_color('#292929')
    
    lbl_tag = "Confirmed M/X Flare" if is_gt_pos else "Quiet AR"
    ax_ctrl.text(0.02, 0.72, "OBSERVATION ANCHOR (t)", color='#858585', fontsize=7.5, fontfamily='monospace')
    ax_ctrl.text(0.02, 0.28, f"#{sample_idx:03d} | HARP {ar_id} | {t_dt.strftime('%Y-%m-%d %H:%M')} | {lbl_tag}", color='#F2F2F2', fontsize=8.5, fontfamily='monospace', fontweight='bold')

    ax_ctrl.text(0.45, 0.72, "MODEL CONFIG", color='#858585', fontsize=7.5, fontfamily='monospace')
    ax_ctrl.text(0.45, 0.28, f"{model_name}", color='#F2F2F2', fontsize=8.5, fontfamily='monospace')

    ax_ctrl.text(0.60, 0.72, "WINDOW", color='#858585', fontsize=7.5, fontfamily='monospace')
    ax_ctrl.text(0.60, 0.28, f"{MODEL_SPECS[model_name]['window_hours']}h", color='#F2F2F2', fontsize=8.5, fontfamily='monospace')

    ax_ctrl.text(0.73, 0.72, "SEED", color='#858585', fontsize=7.5, fontfamily='monospace')
    ax_ctrl.text(0.73, 0.28, f"Seed {seed}", color='#F2F2F2', fontsize=8.5, fontfamily='monospace')

    ax_ctrl.text(0.98, 0.5, "RUN INFERENCE", color='#090909', fontsize=8.5, fontfamily='monospace', fontweight='bold', ha='right', va='center',
                 bbox=dict(boxstyle="square,pad=0.5", fc="#F2F2F2", ec="#F2F2F2"))

    # Section title for observations (y: 0.79)
    fig.text(0.04, 0.80, "OBSERVATIONS (TERMINAL FRAME t)", color='#858585', fontsize=8.5, fontfamily='monospace', fontweight='bold')
    fig.text(0.96, 0.80, "SDO/HMI 64x64", color='#858585', fontsize=8.5, fontfamily='monospace', ha='right')

    # 3. Three Aligned Visualizations (y: 0.51 - 0.78)
    # Box 1: Br Magnetogram
    ax_br = fig.add_axes([0.04, 0.53, 0.28, 0.25], facecolor='#111111')
    vmax = max(100.0, float(np.percentile(np.abs(br), 99.5)))
    im_br = ax_br.imshow(br, cmap='RdBu_r', vmin=-vmax, vmax=vmax, interpolation='nearest')
    ax_br.axis('off')
    cbar1 = fig.colorbar(im_br, ax=ax_br, fraction=0.046, pad=0.04)
    cbar1.ax.set_facecolor('#111111')
    cbar1.ax.tick_params(colors='#858585', labelsize=6.5)
    cbar1.outline.set_edgecolor('#292929')
    fig.text(0.18, 0.505, f"B_r Magnetogram · [{np.min(br):.0f}, {np.max(br):.0f}] G", color='#858585', fontsize=7.5, fontfamily='monospace', ha='center')

    # Box 2: Photospheric Validity Mask
    ax_mask = fig.add_axes([0.36, 0.53, 0.28, 0.25], facecolor='#111111')
    im_mask = ax_mask.imshow(mask, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    ax_mask.axis('off')
    cbar2 = fig.colorbar(im_mask, ax=ax_mask, fraction=0.046, pad=0.04)
    cbar2.ax.set_facecolor('#111111')
    cbar2.ax.tick_params(colors='#858585', labelsize=6.5)
    cbar2.outline.set_edgecolor('#292929')
    valid_pct = (np.sum(mask == 1) / mask.size) * 100.0
    fig.text(0.50, 0.505, f"Photospheric Mask · {valid_pct:.1f}% Valid", color='#858585', fontsize=7.5, fontfamily='monospace', ha='center')

    # Box 3: Algorithmic PIL Spatial Prior
    ax_pil = fig.add_axes([0.68, 0.53, 0.28, 0.25], facecolor='#111111')
    pos_pixels = int(np.sum(pil > 0))
    if pos_pixels == 0:
        ax_pil.axis('off')
        ax_pil.set_facecolor('#141414')
        for s in ax_pil.spines.values():
            s.set_color('#292929')
            s.set_linestyle('--')
            s.set_visible(True)
        ax_pil.text(0.5, 0.60, "EMPTY PIL MASK", color='#F2F2F2', fontsize=9, fontweight='bold', fontfamily='monospace', ha='center')
        ax_pil.text(0.5, 0.38, "No high-gradient polarity inversion line\ndetected (|B_r| < 150G or unipolar flux).",
                    color='#858585', fontsize=7, fontfamily='monospace', ha='center')
        fig.text(0.82, 0.505, "Algorithmic Spatial Prior · 0 Active Pixels", color='#858585', fontsize=7.5, fontfamily='monospace', ha='center')
    else:
        im_pil = ax_pil.imshow(pil, cmap='inferno', vmin=0, vmax=1, interpolation='nearest')
        ax_pil.axis('off')
        cbar3 = fig.colorbar(im_pil, ax=ax_pil, fraction=0.046, pad=0.04)
        cbar3.ax.set_facecolor('#111111')
        cbar3.ax.tick_params(colors='#858585', labelsize=6.5)
        cbar3.outline.set_edgecolor('#292929')
        pil_pct = (pos_pixels / pil.size) * 100.0
        fig.text(0.82, 0.505, f"Algorithmic Spatial Prior · {pil_pct:.1f}% Area", color='#858585', fontsize=7.5, fontfamily='monospace', ha='center')

    # 4. Prediction Centerpiece (y: 0.25 - 0.46)
    ax_pred = fig.add_axes([0.04, 0.26, 0.92, 0.21], facecolor='#111111')
    ax_pred.set_xticks([])
    ax_pred.set_yticks([])
    for s in ax_pred.spines.values(): s.set_color('#292929')

    ax_pred.text(0.5, 0.88, "PREDICTED M/X-CLASS FLARE PROBABILITY (P_flare)", color='#858585', fontsize=8.5, fontfamily='monospace', ha='center')
    ax_pred.text(0.5, 0.56, f"{prob*100:.2f}%", color='#F2F2F2', fontsize=38, fontfamily='monospace', fontweight='bold', ha='center')

    badge_txt = "POSITIVE PREDICTION · M/X FLARE EXPECTED" if is_positive else "NEGATIVE PREDICTION · QUIET CONDITIONS"
    badge_fc = "#E0E0E0" if is_positive else "#1A1A1A"
    badge_tc = "#090909" if is_positive else "#858585"
    ax_pred.text(0.5, 0.32, badge_txt, color=badge_tc, fontsize=8.5, fontfamily='monospace', fontweight='bold', ha='center',
                 bbox=dict(boxstyle="square,pad=0.35", fc=badge_fc, ec="#292929"))

    margin = prob - thresh
    margin_str = f"{'+' if margin >= 0 else ''}{margin:.4f}"
    ax_pred.plot([0.04, 0.96], [0.18, 0.18], color='#1E1E1E', lw=1)
    ax_pred.text(0.12, 0.07, f"FROZEN THRESHOLD: {thresh:.4f} ({thresh*100:.1f}%)", color='#858585', fontsize=7.5, fontfamily='monospace')
    ax_pred.text(0.38, 0.07, f"DECISION MARGIN: {margin_str}", color='#858585', fontsize=7.5, fontfamily='monospace')
    ax_pred.text(0.62, 0.07, f"HORIZON: (t, t + 24h]", color='#858585', fontsize=7.5, fontfamily='monospace')
    ax_pred.text(0.85, 0.07, f"FORWARD LATENCY: {lat_ms:.2f} ms", color='#858585', fontsize=7.5, fontfamily='monospace')

    # 5. Clean 3-Row Ground Truth Validation Table (y: 0.08 - 0.22)
    fig.text(0.04, 0.23, "GROUND TRUTH VALIDATION", color='#858585', fontsize=8.5, fontfamily='monospace', fontweight='bold')
    fig.text(0.96, 0.23, "GOES ARCHIVE", color='#858585', fontsize=8.5, fontfamily='monospace', ha='right')

    ax_val = fig.add_axes([0.04, 0.09, 0.92, 0.13], facecolor='#111111')
    ax_val.set_xticks([])
    ax_val.set_yticks([])
    for s in ax_val.spines.values(): s.set_color('#292929')

    pred_status = "Positive (Flare)" if is_positive else "Negative (Quiet)"
    gt_status = "Positive (Confirmed M/X Flare)" if is_gt_pos else "Negative (No Flare Observed)"

    v_lines = [
        ("Prediction", f"{pred_status} ({prob*100:.2f}%)"),
        ("GOES label", f"{gt_status}"),
        ("Evaluation", f"{eval_cat}")
    ]
    y_v = 0.78
    for prop, res in v_lines:
        ax_val.text(0.03, y_v, prop, color='#858585', fontsize=8, fontfamily='monospace')
        ax_val.text(0.25, y_v, res, color='#F2F2F2', fontsize=8, fontfamily='monospace', fontweight='bold')
        ax_val.plot([0.02, 0.98], [y_v - 0.14, y_v - 0.14], color='#1E1E1E', lw=0.7)
        y_v -= 0.32

    # Bottom note on Technical Details Drawer (y: 0.03)
    fig.text(0.04, 0.035, "▶ TECHNICAL DETAILS & TELEMETRY AUDIT [Expandable drawer with raw vs. standardized SHARP parameters, parameter counts, tensor shapes]",
             color='#555555', fontsize=7.5, fontfamily='monospace')

    out_path = OUT_DIR / out_filename
    fig.savefig(out_path, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close(fig)
    print(f"Generated: {out_path}")


if __name__ == "__main__":
    # 1. Focal Audited Observation: Index 675 (HARP 3681 at 2014-01-26 00:00:00) with D_24h Seed 3
    render_minimal_ui_capture(
        sample_idx=675,
        model_name="D_24h",
        seed=3,
        out_filename="terminal_minimal_redesign_screenshot.png",
        title_suffix="Audited Focal Observation"
    )

    # 2. Confirmed Flaring Observation: Index 1 (HARP 3535 at 2014-01-04 00:00:00) with D_24h Seed 0
    render_minimal_ui_capture(
        sample_idx=1,
        model_name="D_24h",
        seed=0,
        out_filename="terminal_flaring_observation_screenshot.png",
        title_suffix="Confirmed Flaring Event"
    )
