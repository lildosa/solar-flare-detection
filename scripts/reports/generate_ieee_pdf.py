#!/usr/bin/env python3
"""
Phase 13: IEEE Paper PDF Generator using matplotlib.
Generates a full multi-page, two-column IEEE-style paper PDF
from the manuscript source, embedding real figures and tables.
"""

import os, re, textwrap, math
os.environ["MPLCONFIGDIR"] = "/tmp/mplconfig"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib import gridspec
from PIL import Image
import numpy as np

REPO = "/home/lildosa/Project/Miniproject"
FIG_DIR = os.path.join(REPO, "figures/phase12")
OUT_PDF = os.path.join(REPO, "submission/phase13_manuscript.pdf")

# ── Fonts / sizes (IEEE 10pt approximation) ──────────────────────────────────
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "figure.dpi": 150,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.usetex": False,
})

# IEEE two-column page: 8.5×11 inches
PW, PH = 8.5, 11.0
ML, MR, MT, MB = 0.68, 0.68, 0.75, 0.85  # margins (inches)
COL_GAP = 0.17
CW = (PW - ML - MR - COL_GAP) / 2        # column width ≈ 3.49 in

HEADER_H = 0.32  # title+author block height per page (inches, first page only)
BODY_H   = PH - MT - MB                  # usable body height

GRAY = "#404040"
BLUE_LINE = "#003087"

pages: list[plt.Figure] = []

# ─── Helper: wrap text ───────────────────────────────────────────────────────
def wrap(txt, width=90):
    return "\n".join(textwrap.wrap(txt, width))

def wrap_col(txt, width=52):
    """Wrap to fit a single IEEE column."""
    lines = []
    for para in txt.split("\n\n"):
        lines += textwrap.wrap(para.strip(), width)
        lines.append("")
    return "\n".join(lines).strip()

# ─── Draw helpers ────────────────────────────────────────────────────────────
def new_page():
    fig = plt.figure(figsize=(PW, PH))
    fig.patch.set_facecolor("white")
    pages.append(fig)
    return fig

def add_text(ax, x, y, s, **kw):
    return ax.text(x, y, s, transform=ax.transAxes, **kw)

def line_ax(fig, x0, y0, x1, y1, lw=0.5, color="black"):
    from matplotlib.lines import Line2D
    l = Line2D([x0, x1], [y0, y1], transform=fig.transFigure,
               linewidth=lw, color=color)
    fig.add_artist(l)

def divider(fig, y):
    line_ax(fig, ML/PW, y/PH, (PW-MR)/PW, y/PH, lw=0.4, color=BLUE_LINE)

def page_number(fig, n):
    fig.text(0.5, MB/(2*PH), str(n), ha="center", va="center",
             fontsize=7, color=GRAY)

# ─── Full-width text box (for title etc.) ────────────────────────────────────
def full_text_block(fig, y_in, text, **kw):
    """Place text in full-width space; returns approx height used (inches)."""
    ax = fig.add_axes([ML/PW, y_in/PH, (PW-ML-MR)/PW, 0.001])
    ax.set_axis_off()
    t = ax.text(0.5, 0, text, transform=ax.transAxes, ha="center", va="bottom", **kw)
    fig.canvas.draw()
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    h_in = bb.height / fig.dpi
    ax.set_position([ML/PW, y_in/PH, (PW-ML-MR)/PW, h_in/PH + 0.002])
    return h_in + 0.05

# ─── Column text renderer ─────────────────────────────────────────────────────
class ColPen:
    """Renders flowing text into a column, tracking vertical position."""
    def __init__(self, fig, col, y_start_in):
        # col=0 → left, col=1 → right
        self.fig = fig
        self.col = col
        self.x0 = (ML + col*(CW + COL_GAP))/PW
        self.y_in = y_start_in         # current y in figure inches (from bottom)
        self.cw = CW/PW

    @property
    def y_frac(self):
        return self.y_in / PH

    def skip(self, h=0.08):
        self.y_in -= h

    def _draw_line(self, text, fontsize=8, weight="normal", style="normal",
                   color="black", indent=0.0):
        if self.y_in < MB + 0.1:
            return False
        ax = self.fig.add_axes([self.x0 + indent/PW, self.y_in/PH - 0.001,
                                self.cw - indent/PW, 0.001])
        ax.set_axis_off()
        t = ax.text(0, 0, text, transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=fontsize, fontweight=weight, fontstyle=style,
                    color=color, wrap=False)
        self.fig.canvas.draw()
        try:
            bb = t.get_window_extent(renderer=self.fig.canvas.get_renderer())
            h_in = max(bb.height / self.fig.dpi + 0.015, 0.11)
        except Exception:
            h_in = 0.14
        ax.set_position([self.x0 + indent/PW, self.y_in/PH - h_in/PH,
                         self.cw - indent/PW, h_in/PH + 0.002])
        self.y_in -= h_in
        return True

    def section(self, number, title):
        self.skip(0.07)
        self._draw_line(f"{number}. {title.upper()}", fontsize=8.5, weight="bold",
                        color=BLUE_LINE)
        self.skip(0.03)

    def subsection(self, letter, title):
        self.skip(0.04)
        self._draw_line(f"{letter}. {title}", fontsize=8, weight="bold")
        self.skip(0.02)

    def para(self, text, indent=True):
        prefix = "    " if indent else ""
        lines = textwrap.wrap(text, 72)
        for i, line in enumerate(lines):
            pfx = prefix if i == 0 else ""
            if not self._draw_line(pfx + line, fontsize=8):
                return False
        self.skip(0.04)
        return True

    def bullet(self, text, label="•"):
        lines = textwrap.wrap(text, 65)
        for i, line in enumerate(lines):
            pfx = f"  {label} " if i == 0 else "      "
            if not self._draw_line(pfx + line, fontsize=7.5):
                return False
        self.skip(0.025)
        return True

    def caption(self, text):
        self.skip(0.03)
        lines = textwrap.wrap(f"Fig. {text}", 72)
        for line in lines:
            self._draw_line(line, fontsize=7, style="italic", color="#333333")
        self.skip(0.04)

    def table_caption(self, text):
        self.skip(0.03)
        lines = textwrap.wrap(text.upper(), 72)
        for line in lines:
            self._draw_line(line, fontsize=7, weight="bold")
        self.skip(0.02)

    def remaining_in(self):
        return self.y_in - MB

    def embed_image(self, path, caption_text, h_in=1.9, full_width=False):
        """Embed a PNG figure into the column."""
        w_in = (PW - ML - MR) if full_width else CW
        x0 = ML/PW if full_width else self.x0
        if self.y_in - MB < h_in + 0.3:
            return False   # not enough room
        try:
            img = Image.open(path).convert("RGB")
            ax = self.fig.add_axes([x0, (self.y_in - h_in)/PH, w_in/PW, h_in/PH])
            ax.imshow(np.array(img), aspect="auto")
            ax.set_axis_off()
            self.y_in -= h_in
        except Exception as e:
            # grey box placeholder
            ax = self.fig.add_axes([x0, (self.y_in-h_in)/PH, w_in/PW, h_in/PH])
            ax.set_facecolor("#EEEEEE")
            ax.text(0.5, 0.5, f"[{os.path.basename(path)}]", ha="center", va="center",
                    fontsize=7, color=GRAY)
            ax.set_axis_off()
            self.y_in -= h_in
        self.caption(caption_text)
        return True


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Title, Abstract, Keywords, Intro, Related Work
# ══════════════════════════════════════════════════════════════════════════════
fig1 = new_page()
fig1.canvas.draw()

# Title
title_y = PH - MT
title_text = ("CNN-BiLSTM Solar Flare Prediction Using Spatio-Temporal\n"
              "Magnetogram Sequences and Physical Magnetic Features:\n"
              "A Controlled Pilot Ablation Study")
fig1.text(0.5, (title_y - 0.05)/PH, title_text,
          ha="center", va="top", fontsize=12, fontweight="bold",
          transform=fig1.transFigure, color="black")

# Authors
fig1.text(0.5, (title_y - 0.42)/PH,
          "Anonymous Authors\n"
          "Paper prepared for IEEE Conference Submission",
          ha="center", va="top", fontsize=8.5, fontstyle="italic",
          transform=fig1.transFigure, color=GRAY)

divider(fig1, title_y - 0.72)

# Abstract header (full width)
abs_y = title_y - 0.82
fig1.text(0.5, abs_y/PH, "Abstract", ha="center", va="top",
          fontsize=8.5, fontweight="bold", transform=fig1.transFigure)

abs_text = (
    "Solar flares are sudden, energetic releases of magnetic energy in the solar corona that can "
    "severely disrupt terrestrial radio communications, satellite operations, and electrical grids. "
    "In this study, we present a controlled, leakage-free pilot ablation study of a hybrid deep "
    "learning architecture integrating a 4-block Convolutional Neural Network (CNN) with a "
    "Bidirectional LSTM (BiLSTM), 18 physical SHARP parameters, and an algorithmic Polarity "
    "Inversion Line (PIL) spatial prior. Constrained to one month per split (Feb 2011 train, 20 ARs, "
    "37 flares; Mar 2012 val, 40 ARs, 43 flares; Jan 2014 test, 42 ARs, 35 full test flares, 25 common "
    "anchor flares), findings are framed as preliminary and hypothesis-generating. Evaluated across "
    "30 runs on authentic SDO/HMI Level-1.5 magnetograms, BiLSTM temporal modeling increases PR-AUC "
    "from 0.255+-0.039 to 0.333+-0.064 (unadjusted p=0.0452; Wilcoxon p=0.0625) and SHARP fusion further "
    "raises PR-AUC to 0.454+-0.039 (p=0.0454). TSS gains are not statistically significant. Tabular "
    "SHARP baselines (Linear SVM PR-AUC=0.424; Logistic Regression TSS=0.544, ROC-AUC=0.917; Random Forest "
    "TSS=0.561) capture most predictive capacity, indicating modest incremental value from the raw image "
    "branch. An active-region cluster bootstrap shows that seed CIs reflect only optimization noise, "
    "whereas region sampling uncertainty spans [-0.10, 0.88] for TSS, with 60% of test flares coming "
    "from a single region (HARP 3563)."
)

# Abstract in narrower width, centered
abs_lines = textwrap.wrap(abs_text, 100)
abs_y2 = abs_y - 0.18
abs_x0 = (ML + 0.4)/PW
abs_w  = (PW - ML - MR - 0.8)/PW
for line in abs_lines:
    fig1.text(abs_x0 + abs_w/2, abs_y2/PH, line,
              ha="center", va="top", fontsize=7.5, fontstyle="italic",
              transform=fig1.transFigure, color="#222222")
    abs_y2 -= 0.11

# Keywords
abs_y2 -= 0.04
fig1.text((ML + 0.4)/PW, abs_y2/PH,
          "Index Terms — Solar flares, space weather forecasting, CNN, BiLSTM, "
          "multimodal fusion, SDO/HMI, SHARP parameters, polarity inversion line.",
          ha="left", va="top", fontsize=7, fontweight="bold",
          transform=fig1.transFigure, color="#111111")

divider(fig1, abs_y2 - 0.18)
body_top = abs_y2 - 0.26

# Body: two columns
lpen = ColPen(fig1, 0, body_top)
rpen = ColPen(fig1, 1, body_top)

lpen.section("I", "Introduction")
lpen.para(
    "Solar flares represent explosive magnetic reconnection phenomena releasing up to 10^32 ergs "
    "across the electromagnetic spectrum within minutes. Major GOES M- and X-class flares ionize "
    "the terrestrial upper atmosphere, causing severe HF radio blackouts and geomagnetically "
    "induced currents. Accurate 24-hour operational forecasting is essential for infrastructure "
    "protection."
)
lpen.para(
    "The SDO/HMI SHARP data product provides active-region bounding cutouts alongside 18 global "
    "summary magnetic parameters. Despite advances, persistent methodological challenges include: "
    "static single-frame classification, information leakage through random splits across "
    "persistent active regions, flawed common-subset comparisons, and overstated statistical "
    "significance due to extreme temporal autocorrelation."
)
lpen.para(
    "This paper presents a controlled 30-run empirical investigation of a CNN-BiLSTM system with "
    "four contributions: (1) integrated 4-block CNN + BiLSTM + SHARP + PIL architecture; "
    "(2) strict AR-disjoint chronological splitting on real SDO/HMI data; "
    "(3) controlled history-window comparison on an identical 691-sample anchor subset; "
    "(4) unsparing statistical audit of paired tests, Bonferroni corrections, and clustering effects."
)

lpen.section("II", "Related Work")
lpen.subsection("A", "Machine Learning from SHARP Parameters")
lpen.para(
    "Bobra and Couvidat [8] trained SVMs on 18 SHARP parameters, reporting TSS > 0.75. "
    "Barnes et al. [7] found that skill typically plateaus around TSS ~ 0.50-0.55 on strictly "
    "out-of-sample data. Nishizuka et al. [9,10] developed the operational Deep Flare Net (DeFN) "
    "combining vector magnetogram parameters with UV irradiance features."
)
lpen.subsection("B", "Convolutional and Recurrent Architectures")
lpen.para(
    "Huang et al. [11] trained deep CNNs directly on magnetograms. Chen et al. [12] introduced "
    "CNN-LSTM spatio-temporal modeling. Liu et al. [13] confirmed temporal gradients over "
    "24-48h windows improve flare detection."
)
lpen.subsection("C", "Physics-Guided Attention and PILs")
lpen.para(
    "Schrijver [20] identified that severe flaring is concentrated along high-gradient Polarity "
    "Inversion Lines (PILs). Zheng et al. [15] incorporated physics-informed spatial attention. "
    "However, controlled ablations isolating PIL attention in combination with temporal recurrence "
    "and physical feature fusion remain scarce."
)

# Right column p1
rpen.section("III", "Dataset and Data Preprocessing")
rpen.subsection("A", "Data Acquisition")
rpen.para(
    "Magnetograms were acquired from SDO/HMI Level-1.5 hmi.sharp_cea_720s, sampled at 6-hour "
    "cadence (00:00, 06:00, 12:00, 18:00 UTC). We focus on the radial field Br. Across three "
    "epochs, exactly 3,070 observational frames were acquired across 102 distinct active regions "
    "(reconciling the initial planned scope of 3,003 observations). This raw count must not be "
    "conflated with eligible sequence counts, which depend on history length."
)
rpen.subsection("B", "GOES Labeling and Event Reconciliation")
rpen.para(
    "Binary labels y in {0,1} are assigned using the NOAA GOES X-ray flare catalog. Label y=1 "
    "if at least one M- or X-class flare occurs in (t, t+24h]. Of 58 catalog flares, 8 occurred "
    "in HARP 3686 (outside manifest), yielding 50 manifest physical flares. For 72h histories, "
    "exactly 42 flares are represented: 8 events are excluded because they occur before 12 "
    "consecutive 6-hour frames accumulate, and synthetic padding is forbidden."
)
rpen.subsection("C", "Leakage-Free Splits")
rpen.para(
    "Data is partitioned chronologically with zero AR overlap "
    "(HARP_train ∩ HARP_val ∩ HARP_test = ∅). "
    "Training: Feb 2011, 20 ARs (HARP 355-394), 597 sequences (24h). "
    "Validation: Mar 2012, 40 ARs (HARP 1422-1510), 1,030 sequences (24h). "
    "Testing: Jan 2014, 42 ARs (HARP 3535-3685), 1,107 sequences (24h). "
    "Common anchor test subset: 691 sequences with complete 72h histories "
    "(25 flare, 666 non-flare; 3.62% prevalence)."
)
rpen.subsection("D", "Image Normalization")
rpen.para(
    "Cutouts are resized to 64x64 pixels using area-weighted pooling. "
    "Pixel values are clipped: Br_norm = clip(Br/1000, -2.0, +2.0). "
    "Only 0.0149% of pixels exceed ±2000 G, ensuring 99.985% of flux structure is unclipped."
)

page_number(fig1, 1)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Architecture (fig1 full-width), BiLSTM, SHARP, PIL + fig2,3,4
# ══════════════════════════════════════════════════════════════════════════════
fig2 = new_page()

body2_top = PH - MT
divider(fig2, body2_top)

# Full-width architecture figure
arch_h = 2.1
arch_y = body2_top - arch_h - 0.05
try:
    img = Image.open(os.path.join(FIG_DIR, "fig1_overall_architecture.png")).convert("RGB")
    ax_arch = fig2.add_axes([ML/PW, arch_y/PH, (PW-ML-MR)/PW, arch_h/PH])
    ax_arch.imshow(np.array(img), aspect="auto")
    ax_arch.set_axis_off()
except Exception:
    ax_arch = fig2.add_axes([ML/PW, arch_y/PH, (PW-ML-MR)/PW, arch_h/PH])
    ax_arch.set_facecolor("#EEEEEE")
    ax_arch.text(0.5, 0.5, "[Fig 1: Overall Architecture]", ha="center", va="center", fontsize=9)
    ax_arch.set_axis_off()

cap_y = arch_y - 0.01
fig2.text(0.5, cap_y/PH,
          "Fig. 1. End-to-end CNN-BiLSTM pipeline: 4-block CNN encoder, BiLSTM temporal modeling, "
          "18-parameter SHARP fusion, and PIL spatial attention.",
          ha="center", va="top", fontsize=7, fontstyle="italic",
          transform=fig2.transFigure, color="#333333")

body2_col_top = cap_y - 0.18

lpen2 = ColPen(fig2, 0, body2_col_top)
rpen2 = ColPen(fig2, 1, body2_col_top)

lpen2.section("IV", "Proposed CNN-BiLSTM Architecture")
lpen2.subsection("A", "Frame-Level 4-Block CNN Encoder")
lpen2.para(
    "Each magnetogram frame Xi in R^(1x64x64) is independently processed by a weight-shared "
    "4-block 2D convolutional encoder [16]:"
)
for blk, ch_in, ch_out in [(1,1,32),(2,32,64),(3,64,128),(4,128,128)]:
    lpen2.bullet(f"Block {blk}: Conv2d({ch_in}→{ch_out}, 3x3, pad=1) → BN → ReLU → MaxPool2d(2)",
                 label="·")
lpen2.para(
    "Global adaptive average pooling followed by a linear projection yields a 128-dimensional "
    "frame embedding zi."
)

lpen2.subsection("B", "Bidirectional LSTM Sequence Modeling")
lpen2.para(
    "The sequence (z0,...,z_{T-1}) is processed by a 1-layer BiLSTM [17,18] with hidden "
    "dimension dh=64 per direction. Terminal states are concatenated:"
)
lpen2.para("z_seq = [ h→_{T-1} ; h←_0 ] ∈ R^128", indent=False)

# embed fig2
lpen2.skip(0.04)
lpen2.embed_image(os.path.join(FIG_DIR, "fig2_temporal_processing.png"),
                  "2. BiLSTM temporal encoding: forward/backward terminal state concatenation.",
                  h_in=1.55)

rpen2.section("V", "SHARP Feature Fusion")
rpen2.para(
    "Physical SHARP parameters s ∈ R^18 measured at forecast time t [4] are standardized on "
    "training statistics and projected via a linear layer:"
)
rpen2.para("s_hat = (s - mu_train) / (sigma_train + eps)", indent=False)
rpen2.para("z_sharp = ReLU(W_s * s_hat + b_s) ∈ R^32", indent=False)
rpen2.para("z_fused = [z_seq ; z_sharp] ∈ R^160", indent=False)
rpen2.skip(0.04)
rpen2.embed_image(os.path.join(FIG_DIR, "fig3_sharp_fusion.png"),
                  "3. SHARP fusion: 18 parameters → normalize → project to 32-dim → concatenate.",
                  h_in=1.55)

rpen2.section("VI", "PIL-Guided Spatial Attention")
rpen2.para(
    "Binary PIL masks M_PIL ∈ {0,1}^(64x64) are derived algorithmically by thresholding "
    "Br ≥ +150G and Br ≤ -150G and computing morphological dilation intersections [20,19]. "
    "The mask is downsampled to 4x4 and gated through a 1x1 convolution:"
)
rpen2.para("alpha = sigmoid(Conv2d(M_PIL, 3x3))", indent=False)
rpen2.para("F_mod = F4 ⊙ alpha + F4", indent=False)
rpen2.skip(0.04)
rpen2.embed_image(os.path.join(FIG_DIR, "fig4_pil_attention.png"),
                  "4. Algorithmic PIL mask (HARP 3563): (a) Br field, (b) binary mask ±150G, "
                  "(c) overlay. NOTE: This shows the algorithmic spatial prior M_PIL, NOT "
                  "post-training learned attention weights.",
                  h_in=1.4)

page_number(fig2, 2)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Experimental Setup, Metrics, Results (Table I, Table II, Fig 5)
# ══════════════════════════════════════════════════════════════════════════════
fig3 = new_page()
body3_top = PH - MT
divider(fig3, body3_top)

lpen3 = ColPen(fig3, 0, body3_top - 0.05)
rpen3 = ColPen(fig3, 1, body3_top - 0.05)

lpen3.section("VII", "Experimental Setup")
lpen3.subsection("A", "Architectural Ablation Matrix")
for v, desc in [
    ("A (Baseline CNN)", "Single static frame (T=1). 257,601 params."),
    ("B (CNN-BiLSTM)", "T=4 frames (24h). 356,929 params."),
    ("C (+ SHARP Fusion)", "T=4 frames + 18 SHARP params. 357,569 params."),
    ("D (+ PIL Attention)", "T=4 + PIL + SHARP. 358,849 params."),
    ("D_48h / D_72h", "Variant D with T=8 (48h) / T=12 (72h)."),
]:
    lpen3.bullet(f"Variant {v}: {desc}", label="▸")

lpen3.subsection("B", "Training Protocol")
lpen3.para(
    "Loss: Weighted BCE with w = N_neg/N_pos = 15.135 (24h). "
    "Optimizer: Adam (lr=3e-4), batch=32, 15 epochs. "
    "Checkpoint: best validation loss. "
    "Threshold tau* maximizes validation TSS over [0.05, 0.95] step 0.01; "
    "frozen before test evaluation. Seeds: {0,1,2,3,4}."
)

lpen3.section("VIII", "Evaluation Metrics")
lpen3.para(
    "All metrics are computed from confusion matrix elements TP, TN, FP, FN:"
)
for m, formula in [
    ("Recall (TPR)", "TP / (TP + FN)"),
    ("Precision", "TP / (TP + FP)"),
    ("FAR ratio", "FP / (TP + FP)"),
    ("FPR", "FP / (FP + TN)"),
    ("TSS", "Recall - FPR"),
    ("HSS", "2(TP·TN - FP·FN) / [(TP+FN)(FN+TN) + (TP+FP)(FP+TN)]"),
    ("PR-AUC", "Area under Precision-Recall curve"),
    ("ROC-AUC", "Area under ROC curve"),
]:
    lpen3.bullet(f"{m}: {formula}", label="·")

# Right col p3: Table I (Dataset splits) and Table II (ablation results)
rpen3.table_caption("TABLE I. Dataset Composition and Split Statistics")

# Draw inline table
table_data = [
    ["Partition",        "History", "Samples", "Flares", "Prev."],
    ["Train (24h)",      "T=4",     "597",     "37",     "6.20%"],
    ["Train (48h)",      "T=8",     "517",     "37",     "7.16%"],
    ["Train (72h)",      "T=12",    "437",     "37",     "8.47%"],
    ["Val (24h)",        "T=4",     "1,030",   "43",     "4.17%"],
    ["Val (48h)",        "T=8",     "870",     "39",     "4.48%"],
    ["Val (72h)",        "T=12",    "710",     "34",     "4.79%"],
    ["Test (24h)",       "T=4",     "1,107",   "35",     "3.16%"],
    ["Test (48h)",       "T=8",     "899",     "30",     "3.34%"],
    ["Test (72h)",       "T=12",    "691",     "25",     "3.62%"],
    ["Common Anchor",    "Sliced",  "691",     "25",     "3.62%"],
]

row_h = 0.115
table_h = row_h * len(table_data)
table_y = rpen3.y_in - table_h

ax_t = fig3.add_axes([rpen3.x0, table_y/PH, rpen3.cw, table_h/PH])
ax_t.set_xlim(0, 1); ax_t.set_ylim(0, 1); ax_t.set_axis_off()

col_widths = [0.30, 0.13, 0.17, 0.14, 0.12]
col_x = [0] + list(np.cumsum(col_widths[:-1]))

for ri, row in enumerate(table_data):
    y_cell = 1.0 - (ri + 1) / len(table_data)
    bg = "#D0D8E8" if ri == 0 else ("#F0F4FA" if ri % 2 == 0 else "white")
    ax_t.add_patch(mpatches.Rectangle((0, y_cell), 1, 1/len(table_data),
                                      facecolor=bg, edgecolor="#AAAAAA", linewidth=0.3))
    for ci, (cell, cx) in enumerate(zip(row, col_x)):
        fw = "bold" if ri == 0 else "normal"
        ax_t.text(cx + col_widths[ci]*0.05, y_cell + 0.5/len(table_data),
                  cell, fontsize=5.8, fontweight=fw, va="center", ha="left")

rpen3.y_in = table_y
rpen3.skip(0.05)

rpen3.table_caption("TABLE II. Architectural Ablation and Tabular Baselines (Full Test Set, N=1,107)")

ablation_data = [
    ["Model / Variant",  "TSS",          "HSS",          "PR-AUC",       "ROC-AUC"],
    ["Persistence",      "0.356",        "0.382",        "0.181",        "0.678"],
    ["Linear SVM",       "0.500",        "0.093",        "0.424",        "0.892"],
    ["SVM (RBF)",        "0.559",        "0.125",        "0.229",        "0.844"],
    ["Logistic Reg.",    "0.544",        "0.456",        "0.397",        "0.917"],
    ["Random Forest",    "0.561",        "0.105",        "0.269",        "0.858"],
    ["A (Static CNN)",   "0.588±0.055",  "0.160±0.064",  "0.255±0.039",  "0.882±0.010"],
    ["B (+BiLSTM)",      "0.634±0.046",  "0.219±0.023",  "0.333±0.064",  "0.899±0.022"],
    ["C (+SHARP)",       "0.659±0.041",  "0.241±0.047",  "0.454±0.039",  "0.888±0.051"],
    ["D (+PIL Prior)",   "0.656±0.016",  "0.252±0.105",  "0.451±0.047",  "0.908±0.020"],
]

row_h2 = 0.11
table_h2 = row_h2 * len(ablation_data)
table_y2 = rpen3.y_in - table_h2

ax_t2 = fig3.add_axes([rpen3.x0, table_y2/PH, rpen3.cw, table_h2/PH])
ax_t2.set_xlim(0, 1); ax_t2.set_ylim(0, 1); ax_t2.set_axis_off()

col_w2 = [0.28, 0.18, 0.18, 0.18, 0.18]
col_x2 = [0] + list(np.cumsum(col_w2[:-1]))

for ri, row in enumerate(ablation_data):
    y_cell = 1.0 - (ri + 1) / len(ablation_data)
    bg = "#D0D8E8" if ri == 0 else ("#F0F4FA" if ri % 2 == 0 else "white")
    ax_t2.add_patch(mpatches.Rectangle((0, y_cell), 1, 1/len(ablation_data),
                                       facecolor=bg, edgecolor="#AAAAAA", linewidth=0.3))
    for ci, (cell, cx) in enumerate(zip(row, col_x2)):
        fw = "bold" if ri == 0 else "normal"
        ax_t2.text(cx + col_w2[ci]*0.05, y_cell + 0.5/len(ablation_data),
                   cell, fontsize=5.5, fontweight=fw, va="center", ha="left")

rpen3.y_in = table_y2
rpen3.skip(0.08)

# fig5 ablation bar chart
rpen3.embed_image(os.path.join(FIG_DIR, "fig5_ablation_performance.png"),
                  "5. Architectural ablation: TSS, HSS, PR-AUC across Variants A–D "
                  "(Mean ± 1 Std, 5 seeds, full 1,107-sample test set).",
                  h_in=1.5)

page_number(fig3, 3)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Results: RQ1-RQ4, Statistical Table, History fig, Confusion matrices
# ══════════════════════════════════════════════════════════════════════════════
fig4 = new_page()
body4_top = PH - MT
divider(fig4, body4_top)

lpen4 = ColPen(fig4, 0, body4_top - 0.05)
rpen4 = ColPen(fig4, 1, body4_top - 0.05)

lpen4.section("IX", "Results and Discussion")
lpen4.subsection("A", "RQ1 — Temporal Modeling (A vs. B)")
lpen4.para(
    "BiLSTM temporal modeling raises PR-AUC from 0.255±0.039 to 0.333±0.064 "
    "(paired Wilcoxon p=0.0452, significant at alpha=0.05 unadjusted; marginal at "
    "Bonferroni alpha=0.025). False positive rate decreases from 20.7% to 13.8%. "
    "TSS improves by 0.046 but p=0.3393 — not statistically significant."
)
lpen4.subsection("B", "RQ2 — SHARP Fusion (B vs. C)")
lpen4.para(
    "SHARP feature fusion raises PR-AUC by 0.121 to 0.454±0.051 (p=0.0454, marginal "
    "under Bonferroni alpha=0.025). TSS improvement of 0.025 (p=0.5285) is not significant. "
    "Physical magnetic parameters provide the largest measurable benefit in precision-recall skill."
)
lpen4.subsection("C", "RQ3 — PIL Attention (C vs. D)")
lpen4.para(
    "PIL attention yields DELTA_TSS = -0.003 (p=0.8658) and DELTA_PR-AUC = -0.003 (p=0.8250). "
    "No statistically significant benefit is observed. The PIL mask provides an inductive "
    "spatial prior rather than a learned feature; its utility may require more diverse training "
    "active regions."
)
lpen4.subsection("D", "RQ4 — History Window (24h vs. 48h vs. 72h)")
lpen4.para(
    "On the common 691-anchor test set, 24h history achieves best performance "
    "(TSS=0.602±0.025) versus 48h (TSS=0.538±0.047, p=0.0805) and 72h (TSS=0.585±0.097). "
    "Notably, longer histories reduce training sample availability (597→517→437), "
    "potentially limiting generalization. The difference is not significant at alpha=0.05."
)

# Statistical table
lpen4.skip(0.04)
lpen4.table_caption("TABLE III. Common Anchor Test Set — History Window Comparison (691 samples, 25 flares)")

hist_data = [
    ["Config", "Common TSS",  "Seed 95% CI",  "Cluster 95% CI", "PR-AUC"],
    ["D_24h",  "0.602±0.025", "[0.580,0.624]","[-0.133,0.879]","0.421±0.082"],
    ["D_48h",  "0.537±0.049", "[0.494,0.580]","[-0.220,0.825]","0.421±0.062"],
    ["D_72h",  "0.580±0.101", "[0.491,0.669]","[-0.161,0.840]","0.372±0.039"],
]

row_h3 = 0.12
table_h3 = row_h3 * len(hist_data)
table_y3 = lpen4.y_in - table_h3

ax_t3 = fig4.add_axes([lpen4.x0, table_y3/PH, lpen4.cw, table_h3/PH])
ax_t3.set_xlim(0, 1); ax_t3.set_ylim(0, 1); ax_t3.set_axis_off()
col_w3 = [0.18, 0.22, 0.20, 0.22, 0.18]
col_x3 = [0] + list(np.cumsum(col_w3[:-1]))
for ri, row in enumerate(hist_data):
    y_cell = 1.0 - (ri + 1) / len(hist_data)
    bg = "#D0D8E8" if ri == 0 else ("#F0F4FA" if ri % 2 == 0 else "white")
    ax_t3.add_patch(mpatches.Rectangle((0, y_cell), 1, 1/len(hist_data),
                                       facecolor=bg, edgecolor="#AAAAAA", linewidth=0.3))
    for ci, (cell, cx) in enumerate(zip(row, col_x3)):
        fw = "bold" if ri == 0 else "normal"
        ax_t3.text(cx + col_w3[ci]*0.05, y_cell + 0.5/len(hist_data),
                   cell, fontsize=5.2, fontweight=fw, va="center", ha="left")
lpen4.y_in = table_y3
lpen4.skip(0.06)

# fig6
lpen4.embed_image(os.path.join(FIG_DIR, "fig6_history_window.png"),
                  "6. History window comparison (24h, 48h, 72h) on identical 691 anchor test set.",
                  h_in=1.55)

# Right col p4
rpen4.subsection("E", "Statistical Significance Summary")

stat_data = [
    ["Comparison",     "Metric",   "p-value", "Sig. (0.05)", "Sig. (Bonf.)"],
    ["A vs B (RQ1)",   "TSS",      "0.3393",  "No",          "No"],
    ["A vs B (RQ1)",   "PR-AUC",   "0.0452",  "Yes",         "Marginal"],
    ["B vs C (RQ2)",   "TSS",      "0.5285",  "No",          "No"],
    ["B vs C (RQ2)",   "PR-AUC",   "0.0454",  "Yes",         "Marginal"],
    ["C vs D (RQ3)",   "TSS",      "0.8658",  "No",          "No"],
    ["D 24 vs 48 (RQ4)","TSS",     "0.0805",  "No",          "No"],
]

row_h4 = 0.115
table_h4 = row_h4 * len(stat_data)
table_y4 = rpen4.y_in - table_h4 - 0.05

rpen4.table_caption("TABLE IV. Paired Statistical Test Summary (Wilcoxon Signed-Rank, 5 Seeds)")
table_y4 = rpen4.y_in - table_h4

ax_t4 = fig4.add_axes([rpen4.x0, table_y4/PH, rpen4.cw, table_h4/PH])
ax_t4.set_xlim(0, 1); ax_t4.set_ylim(0, 1); ax_t4.set_axis_off()
col_w4 = [0.28, 0.14, 0.15, 0.20, 0.23]
col_x4 = [0] + list(np.cumsum(col_w4[:-1]))
for ri, row in enumerate(stat_data):
    y_cell = 1.0 - (ri + 1) / len(stat_data)
    bg = "#D0D8E8" if ri == 0 else ("#F0F4FA" if ri % 2 == 0 else "white")
    ax_t4.add_patch(mpatches.Rectangle((0, y_cell), 1, 1/len(stat_data),
                                       facecolor=bg, edgecolor="#AAAAAA", linewidth=0.3))
    for ci, (cell, cx) in enumerate(zip(row, col_x4)):
        fw = "bold" if ri == 0 else "normal"
        ax_t4.text(cx + col_w4[ci]*0.04, y_cell + 0.5/len(stat_data),
                   cell, fontsize=5.5, fontweight=fw, va="center", ha="left")
rpen4.y_in = table_y4
rpen4.skip(0.06)

rpen4.subsection("F", "Statistical and Clustering Limitations")
rpen4.para(
    "Five seeds measure stochastic optimization variability under different weight initializations, "
    "NOT population-level uncertainty over the physical solar flare distribution."
)
rpen4.para(
    "Active-region clustering: 15 of 25 positive test events (60.0%) originate from a single "
    "region, HARP 3563 (NOAA AR 11967). Consecutive 6-hour windows share 75% of their "
    "24-hour forecast horizon, violating i.i.d. assumptions."
)
rpen4.para(
    "Longer history windows reduce training samples: 597 (24h) → 517 (48h) → 437 (72h), "
    "partly explaining the non-monotonic history-window performance pattern."
)

# Full-width confusion matrices figure at bottom of page
conf_h = 1.5
conf_y = MB + 0.05
try:
    img = Image.open(os.path.join(FIG_DIR, "fig7_confusion_matrices.png")).convert("RGB")
    ax_conf = fig4.add_axes([ML/PW, conf_y/PH, (PW-ML-MR)/PW, conf_h/PH])
    ax_conf.imshow(np.array(img), aspect="auto")
    ax_conf.set_axis_off()
except Exception:
    ax_conf = fig4.add_axes([ML/PW, conf_y/PH, (PW-ML-MR)/PW, conf_h/PH])
    ax_conf.set_facecolor("#EEEEEE")
    ax_conf.text(0.5, 0.5, "[Fig 7: Confusion Matrices]", ha="center", va="center", fontsize=9)
    ax_conf.set_axis_off()

fig4.text(0.5, (conf_y - 0.14)/PH,
          "Fig. 7. Mean confusion matrices across 5 seeds (1,107-sample full test set): "
          "Variants A, B, C, D showing false alarm suppression via temporal modeling and SHARP fusion.",
          ha="center", va="top", fontsize=7, fontstyle="italic",
          transform=fig4.transFigure, color="#333333")

page_number(fig4, 4)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Limitations, Conclusion, References
# ══════════════════════════════════════════════════════════════════════════════
fig5 = new_page()
body5_top = PH - MT
divider(fig5, body5_top)

lpen5 = ColPen(fig5, 0, body5_top - 0.05)
rpen5 = ColPen(fig5, 1, body5_top - 0.05)

lpen5.section("X", "Limitations and Future Work")
lpen5.para(
    "Single-cycle restriction: results are limited to Solar Cycle 24 (2011-2014). "
    "Generalization to other solar activity periods or Cycle 25 is unverified."
)
lpen5.para(
    "Single active-region dominance: 60% of positive test events originate from HARP 3563. "
    "Performance may not generalize to regions with different morphology."
)
lpen5.para(
    "PIL attention: no statistically significant improvement was detected in this controlled "
    "setting. Future work should explore learned spatial attention and larger training datasets."
)
lpen5.para(
    "5 seeds: optimization variability, not population uncertainty. Confidence intervals "
    "reflect initialization sensitivity, not the variance expected over unseen solar cycles."
)

lpen5.section("XI", "Conclusion")
lpen5.para(
    "We presented a rigorous 30-run empirical investigation of a CNN-BiLSTM solar flare "
    "prediction system evaluated on authentic SDO/HMI magnetograms with strict "
    "active-region-disjoint chronological splits. Key findings:"
)
lpen5.bullet("BiLSTM temporal modeling provides a statistically significant PR-AUC gain "
             "(p=0.0452, marginal under Bonferroni alpha=0.025) but no significant TSS improvement.")
lpen5.bullet("SHARP feature fusion yields the largest measurable PR-AUC benefit (+0.121, p=0.0454), "
             "also marginal under Bonferroni correction.")
lpen5.bullet("PIL spatial attention provides no statistically significant performance improvement "
             "in this controlled evaluation.")
lpen5.bullet("24-hour observation histories outperform 48h and 72h windows on a controlled "
             "common test anchor, though the difference is not significant at alpha=0.05.")
lpen5.bullet("Active-region clustering and forecast-window autocorrelation are dominant confounds "
             "that must be explicitly disclosed in solar flare forecasting evaluations.")
lpen5.para(
    "This work provides an honest baseline for future multimodal solar flare forecasting research, "
    "with rigorous statistical transparency and open disclosure of all methodological limitations."
)

# References
rpen5.section("", "References")
refs = [
    "[1] W. D. Pesnell, B. J. Thompson, P. C. Chamberlin, \"The Solar Dynamics Observatory (SDO),\" Sol. Phys., 275, 3-15, 2012.",
    "[2] P. H. Scherrer, et al., \"The Helioseismic and Magnetic Imager (HMI) Investigation for SDO,\" Sol. Phys., 275, 207-227, 2012.",
    "[3] J. T. Hoeksema, et al., \"The HMI Vector Magnetic Field Pipeline: Overview and Performance,\" Sol. Phys., 289, 3483-3530, 2014.",
    "[4] M. G. Bobra, et al., \"The HMI Vector Magnetic Field Pipeline: SHARPs -- Space-Weather HMI Active Region Patches,\" Sol. Phys., 289, 3549-3578, 2014.",
    "[5] NOAA Space Weather Prediction Center, \"GOES X-ray Flux and Solar Flare Classification Guide,\" NOAA, 2010.",
    "[6] K. D. Leka and G. Barnes, \"Photospheric Magnetic Field Properties of Flaring vs. Flare-Quiet ARs. IV. A Statistically Significant Sample,\" ApJ, 656, 1173-1186, 2007.",
    "[7] D. S. Bloomfield, et al., \"Toward Reliable Photospheric Flare Prediction: Methods and Performance,\" ApJL, 747, L41, 2012.",
    "[8] G. Barnes, et al., \"A Comparison of Flare Forecasting Methods. I. Results from 'All-Clear' Workshop,\" ApJ, 829, 89, 2016.",
    "[9] M. G. Bobra and S. Couvidat, \"Solar Flare Prediction Using SDO/HMI Vector Magnetic Field Data with Machine Learning,\" ApJ, 798, 135, 2015.",
    "[10] N. Nishizuka, et al., \"Solar Flare Prediction Model with Three ML Algorithms,\" ApJ, 835, 156, 2017.",
    "[11] N. Nishizuka, et al., \"Deep Flare Net (DeFN) Model for Solar Flare Prediction,\" ApJ, 858, 113, 2018.",
    "[12] X. Huang, et al., \"Deep Learning Based Solar Flare Forecasting Model. I.,\" ApJ, 856, 7, 2018.",
    "[13] Y. Chen, et al., \"Identifying Solar Flare Precursors Using Deep Learning,\" Space Weather, 17, 1404-1426, 2019.",
    "[14] H. Liu, C. Liu, J. T. L. Wang, and H. Wang, \"Predicting Solar Flares Using a Long Short-term Memory Network,\" ApJ, 877, 121, 2019.",
    "[15] Y. LeCun, et al., \"Gradient-Based Learning Applied to Document Recognition,\" Proc. IEEE, 86, 2278-2324, 1998.",
    "[16] S. Hochreiter and J. Schmidhuber, \"Long Short-Term Memory,\" Neural Comput., 9(8), 1735-1780, 1997.",
    "[17] M. Schuster and K. K. Paliwal, \"Bidirectional Recurrent Neural Networks,\" IEEE Trans. SP, 45(11), 1997.",
    "[18] S. Woo, et al., \"CBAM: Convolutional Block Attention Module,\" ECCV, 2018.",
    "[19] C. J. Schrijver, \"A Characteristic Magnetic Field Pattern Associated with Large Solar Flares,\" ApJL, 655, L117, 2007.",
]

for ref in refs:
    lines = textwrap.wrap(ref, 68)
    for i, line in enumerate(lines):
        pfx = "" if i == 0 else "        "
        rpen5._draw_line(pfx + line, fontsize=6.5)
    rpen5.skip(0.015)

page_number(fig5, 5)

# ══════════════════════════════════════════════════════════════════════════════
# Save all pages as multi-page PDF
# ══════════════════════════════════════════════════════════════════════════════
os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)

from matplotlib.backends.backend_pdf import PdfPages
with PdfPages(OUT_PDF) as pdf:
    for fig in pages:
        pdf.savefig(fig, bbox_inches="tight", pad_inches=0,
                    dpi=200, facecolor="white")
        plt.close(fig)

print(f"PDF saved: {OUT_PDF}")
print(f"File size: {os.path.getsize(OUT_PDF)/1024:.0f} KB")
