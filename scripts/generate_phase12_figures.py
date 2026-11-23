"""
Phase 12: Generate publication-grade figures for the IEEE manuscript.
Saves all figures to figures/phase12/
"""
import os
os.environ["MPLCONFIGDIR"] = "/tmp/mpl"
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "figures" / "phase12"
FIG_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = BASE_DIR / "reports"

# IEEE styling standards
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif', 'Times New Roman', 'Times'],
    'font.size': 10,
    'axes.labelsize': 10.5,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# Load Phase 10 results
exp_df = pd.read_csv(REPORTS_DIR / "phase10_experiment_results.csv")
cm_df = pd.read_csv(REPORTS_DIR / "phase10_confusion_matrices" / "confusion_matrices.csv")

# -------------------------------------------------------------------------
# Figure 1: Overall Model Architecture Diagram
# -------------------------------------------------------------------------
def generate_fig1_architecture():
    fig = plt.figure(figsize=(10, 4.5), dpi=300)
    ax = fig.add_subplot(111)
    ax.axis('off')
    
    # Draw flowchart boxes
    # Colors
    c_img = "#E1F5FE"
    c_cnn = "#B3E5FC"
    c_pil = "#FFE0B2"
    c_lstm = "#C8E6C9"
    c_sharp = "#E1BEE7"
    c_head = "#FFCDD2"
    c_edge = "#37474F"
    
    # 1. Input sequence
    rect1 = patches.FancyBboxPatch((0.02, 0.52), 0.16, 0.38, boxstyle="round,pad=0.02",
                                   ec=c_edge, fc=c_img, lw=1.5)
    ax.add_patch(rect1)
    ax.text(0.10, 0.77, "Sequential HMI $B_r$\nMagnetograms", ha="center", va="center", weight="bold")
    ax.text(0.10, 0.60, "$T \\in \\{4, 8, 12\\}$ frames\n$64 \\times 64 \\times 1$\nCadence: 6 hours", ha="center", va="center", fontsize=8.5)
    
    # 2. Frame-wise CNN
    rect2 = patches.FancyBboxPatch((0.24, 0.52), 0.16, 0.38, boxstyle="round,pad=0.02",
                                   ec=c_edge, fc=c_cnn, lw=1.5)
    ax.add_patch(rect2)
    ax.text(0.32, 0.77, "4-Block CNN\nFeature Encoder", ha="center", va="center", weight="bold")
    ax.text(0.32, 0.60, "Conv3x3 + BN + ReLU\nMaxPool (64->32->16->8->4)\nGlobalAvgPool + FC\nOutput: $\\mathbb{R}^{128}$", ha="center", va="center", fontsize=8)
    
    # 2b. Optional PIL attention
    rect_pil = patches.FancyBboxPatch((0.24, 0.08), 0.16, 0.32, boxstyle="round,pad=0.02",
                                      ec=c_edge, fc=c_pil, lw=1.5, ls="--")
    ax.add_patch(rect_pil)
    ax.text(0.32, 0.28, "PIL Spatial\nAttention (Var. D)", ha="center", va="center", weight="bold")
    ax.text(0.32, 0.16, "Binary PIL Mask ($64\\times 64$)\nConv + Sigmoid $\\to \\alpha$\nResidual modulation", ha="center", va="center", fontsize=8)
    
    # 3. BiLSTM
    rect3 = patches.FancyBboxPatch((0.46, 0.52), 0.16, 0.38, boxstyle="round,pad=0.02",
                                   ec=c_edge, fc=c_lstm, lw=1.5)
    ax.add_patch(rect3)
    ax.text(0.54, 0.77, "Bidirectional\nLSTM", ha="center", va="center", weight="bold")
    ax.text(0.54, 0.60, "Hidden Dim: $64$\nTerminal States:\n$[\mathbf{h}_{T-1}^{\\rightarrow} \\, ; \\, \mathbf{h}_0^{\\leftarrow}]$\nOutput: $\\mathbb{R}^{128}$", ha="center", va="center", fontsize=8)
    
    # 4. SHARP Physical Features
    rect_sh = patches.FancyBboxPatch((0.46, 0.08), 0.16, 0.32, boxstyle="round,pad=0.02",
                                     ec=c_edge, fc=c_sharp, lw=1.5)
    ax.add_patch(rect_sh)
    ax.text(0.54, 0.28, "18 SHARP\nMagnetic Params", ha="center", va="center", weight="bold")
    ax.text(0.54, 0.16, "Train-standardized\nLinear(18, 32) + ReLU\nOutput: $\\mathbb{R}^{32}$", ha="center", va="center", fontsize=8)
    
    # 5. Fusion & Classifier Head
    rect5 = patches.FancyBboxPatch((0.68, 0.30), 0.15, 0.44, boxstyle="round,pad=0.02",
                                   ec=c_edge, fc=c_head, lw=1.5)
    ax.add_patch(rect5)
    ax.text(0.755, 0.60, "Feature Fusion\n& Classifier Head", ha="center", va="center", weight="bold")
    ax.text(0.755, 0.42, "Concat: $[\\mathbf{z}_{\\text{seq}} \\, ; \\, \\mathbf{z}_{\\text{sharp}}]$\nDim: $160$ (or $128$)\nLinear(160, 1)\nSigmoid $(\\geq \\tau)$", ha="center", va="center", fontsize=8)
    
    # 6. Output
    rect6 = patches.FancyBboxPatch((0.88, 0.38), 0.10, 0.28, boxstyle="round,pad=0.02",
                                   ec=c_edge, fc="#ECEFF1", lw=1.5)
    ax.add_patch(rect6)
    ax.text(0.93, 0.54, "Binary\nForecast", ha="center", va="center", weight="bold")
    ax.text(0.93, 0.44, "M/X Flare\nin $(t, t+24\\text{h}]$", ha="center", va="center", fontsize=8)
    
    # Arrows
    arrow_kw = dict(arrowstyle="->", lw=1.5, color=c_edge)
    ax.annotate("", xy=(0.24, 0.71), xytext=(0.18, 0.71), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.46, 0.71), xytext=(0.40, 0.71), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.32, 0.52), xytext=(0.32, 0.40), arrowprops=dict(arrowstyle="->", lw=1.5, color=c_edge, ls="--"))
    ax.annotate("", xy=(0.68, 0.60), xytext=(0.62, 0.71), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.68, 0.45), xytext=(0.62, 0.24), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.88, 0.52), xytext=(0.83, 0.52), arrowprops=arrow_kw)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.title("Figure 1: End-to-End CNN-BiLSTM Solar Flare Prediction Pipeline with SHARP Fusion and PIL Attention", y=1.03)
    out_path = FIG_DIR / "fig1_overall_architecture.png"
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")

# -------------------------------------------------------------------------
# Figure 2: BiLSTM Temporal Processing & State Concatenation
# -------------------------------------------------------------------------
def generate_fig2_temporal():
    fig = plt.figure(figsize=(9, 4), dpi=300)
    ax = fig.add_subplot(111)
    ax.axis('off')
    
    # Frames t-3, t-2, t-1, t
    frames = ["$t - 18\\text{h}$", "$t - 12\\text{h}$", "$t - 6\\text{h}$", "$t$ (Target)"]
    xs = [0.15, 0.38, 0.61, 0.84]
    
    for i, (x, f_label) in enumerate(zip(xs, frames)):
        # Frame input box
        b_in = patches.FancyBboxPatch((x-0.08, 0.72), 0.16, 0.18, boxstyle="round,pad=0.02",
                                      fc="#E1F5FE", ec="#37474F", lw=1.2)
        ax.add_patch(b_in)
        ax.text(x, 0.83, f"Frame {i+1}", ha="center", va="center", weight="bold", fontsize=9)
        ax.text(x, 0.76, f_label, ha="center", va="center", fontsize=8.5)
        
        # CNN embedding
        b_cnn = patches.FancyBboxPatch((x-0.07, 0.44), 0.14, 0.16, boxstyle="round,pad=0.02",
                                       fc="#B3E5FC", ec="#37474F", lw=1.2)
        ax.add_patch(b_cnn)
        ax.text(x, 0.52, f"$\\mathbf{{x}}_{i+1}$ (CNN)\n$\\mathbb{{R}}^{{128}}$", ha="center", va="center", fontsize=8.5)
        
        # Arrow down
        ax.annotate("", xy=(x, 0.60), xytext=(x, 0.72), arrowprops=dict(arrowstyle="->", lw=1.2, color="#37474F"))
        
        # BiLSTM Cell
        b_lstm = patches.FancyBboxPatch((x-0.07, 0.16), 0.14, 0.18, boxstyle="round,pad=0.02",
                                        fc="#C8E6C9", ec="#37474F", lw=1.2)
        ax.add_patch(b_lstm)
        ax.text(x, 0.25, f"BiLSTM\nCell {i+1}", ha="center", va="center", weight="bold", fontsize=8.5)
        
        # Arrow down to LSTM
        ax.annotate("", xy=(x, 0.34), xytext=(x, 0.44), arrowprops=dict(arrowstyle="->", lw=1.2, color="#37474F"))
        
        # Recurrent connections
        if i < len(xs) - 1:
            next_x = xs[i+1]
            # Forward arrow (top)
            ax.annotate("", xy=(next_x-0.07, 0.27), xytext=(x+0.07, 0.27),
                        arrowprops=dict(arrowstyle="->", lw=1.5, color="#1B5E20"))
            # Backward arrow (bottom)
            ax.annotate("", xy=(x+0.07, 0.21), xytext=(next_x-0.07, 0.21),
                        arrowprops=dict(arrowstyle="->", lw=1.5, color="#B71C1C", ls="--"))
            
    # Forward label
    ax.text(0.5, 0.30, "Forward Direction $\\rightarrow$", ha="center", color="#1B5E20", fontsize=8.5, weight="bold")
    ax.text(0.5, 0.16, "$\\leftarrow$ Backward Direction", ha="center", color="#B71C1C", fontsize=8.5, weight="bold")
    
    # Terminal extraction box
    ax.text(0.15, 0.05, "$\\mathbf{h}_0^{\\leftarrow}$ (Backward terminal at $t_0$)", ha="center", color="#B71C1C", fontsize=8.5, weight="bold")
    ax.text(0.84, 0.05, "$\\mathbf{h}_{T-1}^{\\rightarrow}$ (Forward terminal at $t_{T-1}$)", ha="center", color="#1B5E20", fontsize=8.5, weight="bold")
    
    ax.set_xlim(0.02, 0.98)
    ax.set_ylim(0, 0.98)
    plt.title("Figure 2: Bidirectional LSTM Temporal Encoding Architecture with Terminal Directional State Extraction", y=1.02)
    out_path = FIG_DIR / "fig2_temporal_processing.png"
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")

# -------------------------------------------------------------------------
# Figure 3: SHARP Feature Fusion Diagram
# -------------------------------------------------------------------------
def generate_fig3_sharp():
    fig = plt.figure(figsize=(8, 4), dpi=300)
    ax = fig.add_subplot(111)
    ax.axis('off')
    
    # Left box: 18 SHARP parameters
    b_sh = patches.FancyBboxPatch((0.05, 0.20), 0.28, 0.65, boxstyle="round,pad=0.02",
                                  fc="#F3E5F5", ec="#4A148C", lw=1.5)
    ax.add_patch(b_sh)
    ax.text(0.19, 0.77, "18 SHARP Physical Parameters\n(Extracted at Terminal Frame $t$)", ha="center", weight="bold", fontsize=9)
    sh_list = "• USFLUX (Total Unsigned Flux)\n• TOTUSJH (Total Current Helicity)\n• TOTUSJZ (Total Vertical Current)\n• SAVNCPP (Sum Abs Net Current)\n• MEANPOT (Mean Photospheric Free Energy)\n• SHRGT45 (Fraction with Area Shear > 45°)\n• R_VALUE (Total Flux Near PIL)\n• AREA_ACR, MEANSHR, MEANGAM, etc."
    ax.text(0.08, 0.46, sh_list, ha="left", va="center", fontsize=7.8)
    
    # Mid box: Linear projection
    b_proj = patches.FancyBboxPatch((0.42, 0.38), 0.20, 0.30, boxstyle="round,pad=0.02",
                                    fc="#E1BEE7", ec="#4A148C", lw=1.5)
    ax.add_patch(b_proj)
    ax.text(0.52, 0.57, "Standardization & Projection", ha="center", weight="bold", fontsize=8.5)
    ax.text(0.52, 0.46, "$\\hat{\\mathbf{s}} = (\\mathbf{s} - \\mu_{\\text{train}}) / \\sigma_{\\text{train}}$\n$\\mathbf{z}_{\\text{sharp}} = \\text{ReLU}(\\mathbf{W}_s \\hat{\\mathbf{s}} + \\mathbf{b}_s)$\n$\\mathbf{z}_{\\text{sharp}} \\in \\mathbb{R}^{32}$", ha="center", fontsize=8)
    
    # Right box: Concatenation with CNN-BiLSTM embedding
    b_cat = patches.FancyBboxPatch((0.72, 0.30), 0.24, 0.46, boxstyle="round,pad=0.02",
                                   fc="#EDE7F6", ec="#4A148C", lw=1.5)
    ax.add_patch(b_cat)
    ax.text(0.84, 0.68, "Multimodal Fusion", ha="center", weight="bold", fontsize=9)
    ax.text(0.84, 0.50, "$\\mathbf{z}_{\\text{fused}} = [\\mathbf{z}_{\\text{seq}} \\, ; \\, \\mathbf{z}_{\\text{sharp}}]$\n\n$\\mathbf{z}_{\\text{seq}} \\in \\mathbb{R}^{128}$ (Images)\n$\\mathbf{z}_{\\text{sharp}} \\in \\mathbb{R}^{32}$ (Physics)\n$\\mathbf{z}_{\\text{fused}} \\in \\mathbb{R}^{160}$", ha="center", fontsize=8.5)
    
    # Arrows
    arrow_kw = dict(arrowstyle="->", lw=1.5, color="#4A148C")
    ax.annotate("", xy=(0.42, 0.53), xytext=(0.33, 0.53), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.72, 0.53), xytext=(0.62, 0.53), arrowprops=arrow_kw)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0.1, 0.9)
    plt.title("Figure 3: Physical SHARP Magnetic Feature Standardization, Projection, and Multimodal Fusion", y=1.02)
    out_path = FIG_DIR / "fig3_sharp_fusion.png"
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")

# -------------------------------------------------------------------------
# Figure 4: PIL Attention Visualization (from Real HMI Magnetogram)
# -------------------------------------------------------------------------
def generate_fig4_pil():
    import sys
    sys.path.insert(0, str(BASE_DIR))
    from flare.pil import extract_pil_mask
    
    # Load authentic HARP 3563 magnetogram
    npy_path = BASE_DIR / "data" / "processed" / "real_hmi" / "real_ar_3563_20140101_000000_Br.npy"
    if npy_path.exists():
        br = np.load(npy_path)
    else:
        # Fallback to any existing Br array
        arrs = list((BASE_DIR / "data" / "processed" / "real_hmi").glob("*_Br.npy"))
        br = np.load(arrs[0])
        
    pil_mask = extract_pil_mask(br)
    
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), dpi=300)
    
    # 1. Magnetogram
    vmax = max(abs(np.min(br)), abs(np.max(br))) * 0.8
    im0 = axes[0].imshow(br, cmap="gray", vmin=-vmax, vmax=vmax, origin="lower")
    axes[0].set_title("(a) SDO/HMI $B_r$ Magnetogram\n(HARP 3563, $64\\times 64$)", fontsize=9.5)
    axes[0].axis('off')
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="Magnetic Field (Gauss)")
    
    # 2. Binary PIL Mask
    im1 = axes[1].imshow(pil_mask, cmap="Reds", origin="lower", vmin=0, vmax=1)
    axes[1].set_title("(b) Extracted PIL Mask\n(Polarity Inversion Line)", fontsize=9.5)
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="Binary Mask $\{0, 1\}$")
    
    # 3. Overlay / Modulated Attention
    overlay = np.zeros((*br.shape, 3))
    norm_br = (br - br.min()) / (br.max() - br.min() + 1e-6)
    overlay[..., 0] = norm_br
    overlay[..., 1] = norm_br
    overlay[..., 2] = norm_br
    # Highlight PIL in red
    overlay[pil_mask == 1, 0] = 1.0
    overlay[pil_mask == 1, 1] = 0.2
    overlay[pil_mask == 1, 2] = 0.2
    
    axes[2].imshow(overlay, origin="lower")
    axes[2].set_title("(c) PIL Spatial Focus Overlay\n(High-Shear Magnetic Boundary)", fontsize=9.5)
    axes[2].axis('off')
    
    plt.tight_layout()
    out_path = FIG_DIR / "fig4_pil_attention.png"
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")

# -------------------------------------------------------------------------
# Figure 5: Architectural Ablation Performance Comparison (Full Test Set)
# -------------------------------------------------------------------------
def generate_fig5_ablation():
    full_df = exp_df[exp_df["eval_subset"] == "full_test"].copy()
    # Filter 24h variants: A_24h, B_24h, C_24h, D_24h
    variants = ["A_24h", "B_24h", "C_24h", "D_24h"]
    df_var = full_df[full_df["experiment_id"].isin(variants)].set_index("experiment_id").loc[variants].reset_index()
    
    x = np.arange(len(variants))
    width = 0.26
    
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=300)
    
    labels = ["Var. A\n(Single-Frame)", "Var. B\n(+ BiLSTM)", "Var. C\n(+ SHARP Fusion)", "Var. D\n(+ PIL Attention)"]
    
    # Metrics: TSS, HSS, PR-AUC
    tss_m = df_var["tss_mean"].values
    tss_s = df_var["tss_std"].values
    
    hss_m = df_var["hss_mean"].values
    hss_s = df_var["hss_std"].values
    
    pr_m = df_var["pr_auc_mean"].values
    pr_s = df_var["pr_auc_std"].values
    
    rects1 = ax.bar(x - width, tss_m, width, yerr=tss_s, label='True Skill Statistic (TSS)',
                    color='#1976D2', capsize=4, edgecolor='black', lw=0.8)
    rects2 = ax.bar(x, hss_m, width, yerr=hss_s, label='Heidke Skill Score (HSS)',
                    color='#388E3C', capsize=4, edgecolor='black', lw=0.8)
    rects3 = ax.bar(x + width, pr_m, width, yerr=pr_s, label='Precision-Recall AUC (PR-AUC)',
                    color='#F57C00', capsize=4, edgecolor='black', lw=0.8)
    
    ax.set_ylabel('Score')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight='bold')
    ax.set_ylim(0, 0.85)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.legend(loc='upper left', frameon=True)
    
    # Add values on top of bars
    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f'{h:.3f}', xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 12), textcoords="offset points", ha='center', va='bottom', fontsize=7.5)
    for rect in rects3:
        h = rect.get_height()
        ax.annotate(f'{h:.3f}', xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 12), textcoords="offset points", ha='center', va='bottom', fontsize=7.5)
        
    plt.title("Figure 5: Architectural Ablation Performance on Full Test Set (Mean ± 1 Std across 5 Seeds)", y=1.03)
    out_path = FIG_DIR / "fig5_ablation_performance.png"
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")

# -------------------------------------------------------------------------
# Figure 6: History Window Duration Comparison (Controlled Common 691 Subset)
# -------------------------------------------------------------------------
def generate_fig6_history():
    comm_df = exp_df[exp_df["eval_subset"] == "common_test_691"].copy()
    # Filter D_24h, D_48h, D_72h
    configs = ["D_24h", "D_48h", "D_72h"]
    df_w = comm_df[comm_df["experiment_id"].isin(configs)].set_index("experiment_id").loc[configs].reset_index()
    
    x = np.arange(len(configs))
    width = 0.26
    
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=300)
    
    labels = ["24h History\n($T=4$ frames)", "48h History\n($T=8$ frames)", "72h History\n($T=12$ frames)"]
    
    tss_m = df_w["tss_mean"].values
    tss_s = df_w["tss_std"].values
    
    hss_m = df_w["hss_mean"].values
    hss_s = df_w["hss_std"].values
    
    pr_m = df_w["pr_auc_mean"].values
    pr_s = df_w["pr_auc_std"].values
    
    ax.bar(x - width, tss_m, width, yerr=tss_s, label='Common TSS', color='#1976D2', capsize=4, edgecolor='black', lw=0.8)
    ax.bar(x, hss_m, width, yerr=hss_s, label='Common HSS', color='#388E3C', capsize=4, edgecolor='black', lw=0.8)
    ax.bar(x + width, pr_m, width, yerr=pr_s, label='Common PR-AUC', color='#F57C00', capsize=4, edgecolor='black', lw=0.8)
    
    ax.set_ylabel('Score on Common 691-Sample Subset')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight='bold')
    ax.set_ylim(0, 0.80)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.legend(loc='upper right', frameon=True)
    
    plt.title("Figure 6: Forecast Skill Across Observation Window Durations (Common 691-Sample Test Anchor Set)", y=1.03)
    out_path = FIG_DIR / "fig6_history_window.png"
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")

# -------------------------------------------------------------------------
# Figure 7: Confusion Matrices Comparison
# -------------------------------------------------------------------------
def generate_fig7_confusion():
    # Mean confusion matrix across 5 seeds for A_24h, B_24h, C_24h, D_24h (full test)
    variants = ["A_24h", "B_24h", "C_24h", "D_24h"]
    titles = ["(a) Variant A (Single-Frame)", "(b) Variant B (CNN-BiLSTM)",
              "(c) Variant C (+ SHARP Fusion)", "(d) Variant D (+ PIL Attention)"]
    
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), dpi=300)
    
    for ax, var, title in zip(axes, variants, titles):
        sub = cm_df[(cm_df["experiment_id"] == var) & (cm_df["eval_subset"] == "full_test")]
        tp = int(round(sub["tp"].mean()))
        fp = int(round(sub["fp"].mean()))
        fn = int(round(sub["fn"].mean()))
        tn = int(round(sub["tn"].mean()))
        
        cm_matrix = np.array([[tn, fp], [fn, tp]])
        
        im = ax.imshow(cm_matrix, cmap="Blues", interpolation='nearest')
        ax.set_title(title, fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Neg", "Pred Pos"], fontsize=8)
        ax.set_yticklabels(["True Neg", "True Pos"], fontsize=8)
        
        # Annotate text
        thresh = cm_matrix.max() / 2.0
        for i in range(2):
            for j in range(2):
                val = cm_matrix[i, j]
                color = "white" if val > thresh else "black"
                ax.text(j, i, f"{val:,}", ha="center", va="center", color=color, fontweight='bold', fontsize=9.5)
                
    plt.tight_layout()
    out_path = FIG_DIR / "fig7_confusion_matrices.png"
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    print("Generating publication figures in figures/phase12/...")
    generate_fig1_architecture()
    generate_fig2_temporal()
    generate_fig3_sharp()
    generate_fig4_pil()
    generate_fig5_ablation()
    generate_fig6_history()
    generate_fig7_confusion()
    print("All figures successfully generated!")
