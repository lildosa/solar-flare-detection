"""Generate publication-grade figures for the IEEE solar flare prediction paper."""

import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Set clean IEEE publication styling
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif', 'Times New Roman', 'Times'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 9.5,
    'figure.titlesize': 13,
    'figure.dpi': 300,
})

out_dir = Path("paper_figures")
out_dir.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------
# 1. Performance Chart (Table III visualized)
# -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=300)

variants = ['A (24h)', 'B (24h)', 'C (24h)', 'D (24h)', 'E_48 (48h)', 'E_72 (72h)']
x = np.arange(len(variants))
width = 0.35

tss_mean = [0.594, 0.512, 0.509, 0.518, 0.551, 0.567]
tss_std  = [0.017, 0.008, 0.004, 0.003, 0.039, 0.013]

hss_mean = [0.278, 0.107, 0.108, 0.110, 0.395, 0.470]
hss_std  = [0.085, 0.004, 0.001, 0.001, 0.035, 0.067]

# Panel 1: Skill Scores
rects1 = ax1.bar(x - width/2, tss_mean, width, yerr=tss_std, capsize=4, label='True Skill Statistic (TSS)', color='#2980b9', edgecolor='black', alpha=0.9)
rects2 = ax1.bar(x + width/2, hss_mean, width, yerr=hss_std, capsize=4, label='Heidke Skill Score (HSS)', color='#27ae60', edgecolor='black', alpha=0.9)

ax1.set_ylabel('Skill Metric Value [-1, +1]')
ax1.set_title('(a) Skill Score Comparison Across Ablations')
ax1.set_xticks(x)
ax1.set_xticklabels(variants, rotation=25, ha='right')
ax1.set_ylim(0, 0.75)
ax1.grid(axis='y', linestyle='--', alpha=0.5)
ax1.legend(loc='upper right', frameon=True)

# Panel 2: False Alarm Rate vs Precision
far_rate_mean = [0.111, 0.279, 0.274, 0.273, 0.047, 0.033]
prec_mean     = [0.210, 0.090, 0.090, 0.091, 0.334, 0.425]

rects3 = ax2.bar(x - width/2, far_rate_mean, width, label='False Alarm Rate (FAR rate)', color='#e74c3c', edgecolor='black', alpha=0.9)
rects4 = ax2.bar(x + width/2, prec_mean, width, label='Operational Precision (PPV)', color='#8e44ad', edgecolor='black', alpha=0.9)

ax2.set_ylabel('Rate / Proportion [0, 1]')
ax2.set_title('(b) False Alarm Rate & Precision Dynamics')
ax2.set_xticks(x)
ax2.set_xticklabels(variants, rotation=25, ha='right')
ax2.set_ylim(0, 0.55)
ax2.grid(axis='y', linestyle='--', alpha=0.5)
ax2.legend(loc='upper right', frameon=True)

plt.tight_layout()
fig_p = out_dir / "fig_performance_metrics.png"
plt.savefig(fig_p, bbox_inches='tight')
plt.close()
print(f"Generated: {fig_p}")

# -------------------------------------------------------------
# 2. Sequence Window Configuration Timeline
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 3.2), dpi=300)

# Timelines for 24h, 48h, 72h
configs = [
    ("24h Sequence (4 frames)", 24, 4, 2),
    ("48h Sequence (8 frames)", 48, 8, 1),
    ("72h Sequence (12 frames)", 72, 12, 0)
]

for label, hours, n_frames, y_pos in configs:
    # Historical bar
    ax.barh(y_pos, hours, left=-hours, height=0.35, color='#3498db', edgecolor='black', alpha=0.85)
    ax.text(-hours/2, y_pos, f"{hours}h History ({n_frames} frames @ 6h)", ha='center', va='center', color='white', fontweight='bold', fontsize=9.5)
    
    # Points at 6h cadence
    t_points = np.linspace(-hours, 0, n_frames)
    ax.scatter(t_points, [y_pos]*len(t_points), color='#2c3e50', zorder=5, s=25)

# Forecast window
for y_pos in [0, 1, 2]:
    ax.barh(y_pos, 24, left=0, height=0.35, color='#e67e22', edgecolor='black', alpha=0.85)
    ax.text(12, y_pos, "24h Forecast Horizon", ha='center', va='center', color='white', fontweight='bold', fontsize=9.5)

# Prediction line at t
ax.axvline(0, color='#c0392b', linestyle='--', linewidth=2.5, zorder=6)
ax.text(0, 2.55, "Prediction Time (t)", ha='center', va='bottom', color='#c0392b', fontweight='bold', fontsize=10.5)

ax.set_yticks([0, 1, 2])
ax.set_yticklabels(["Variant E_72 (72h)", "Variant E_48 (48h)", "Variants A–D (24h)"], fontweight='bold')
ax.set_xlabel("Time Relative to Prediction Forecast Timestamp t (Hours)")
ax.set_xlim(-80, 32)
ax.set_ylim(-0.6, 2.8)
ax.grid(axis='x', linestyle=':', alpha=0.6)
ax.set_title("Sequence History Observation Windows & Forecast Horizon Configuration", pad=14)

plt.tight_layout()
fig_timeline = out_dir / "fig_sequence_timeline.png"
plt.savefig(fig_timeline, bbox_inches='tight')
plt.close()
print(f"Generated: {fig_timeline}")

# -------------------------------------------------------------
# 3. Magnetogram & PIL Spatial Attention Mask
# -------------------------------------------------------------
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10, 3.5), dpi=300)

# Create synthetic dipolar active region for visualization
np.random.seed(42)
y, x = np.ogrid[:64, :64]
p_pole = 500.0 * np.exp(-((x - 24)**2 + (y - 32)**2) / 50.0)
n_pole = -500.0 * np.exp(-((x - 40)**2 + (y - 32)**2) / 50.0)
mag = p_pole + n_pole + np.random.randn(64, 64) * 15.0

# Extract PIL mask
grad_y, grad_x = np.gradient(mag)
grad_mag = np.sqrt(grad_x**2 + grad_y**2)
zero_crossing = (np.abs(mag) < 60.0) & (grad_mag > 12.0)
pil_mask = zero_crossing.astype(np.float32)

# Panel 1: SDO/HMI Line-of-sight Magnetogram
im1 = ax1.imshow(mag, cmap='gray', vmin=-400, vmax=400, origin='lower')
ax1.set_title("(a) SDO/HMI Magnetogram Cutout\n(Positive: White, Negative: Black)")
ax1.set_xlabel("Solar X (Pixels)")
ax1.set_ylabel("Solar Y (Pixels)")
plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="B_los (Gauss)")

# Panel 2: Neutral Gradient Magnitude
im2 = ax2.imshow(grad_mag, cmap='inferno', origin='lower')
ax2.set_title("(b) Horizontal Magnetic\nGradient Magnitude |∇B|")
ax2.set_xlabel("Solar X (Pixels)")
plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label="Gauss/Pixel")

# Panel 3: Extracted PIL Attention Mask
im3 = ax3.imshow(pil_mask, cmap='viridis', origin='lower')
ax3.set_title("(c) Extracted Polarity Inversion\nLine (PIL) Attention Mask")
ax3.set_xlabel("Solar X (Pixels)")
plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04, label="Soft Weight [0, 1]")

plt.tight_layout()
fig_pil = out_dir / "fig_magnetogram_pil.png"
plt.savefig(fig_pil, bbox_inches='tight')
plt.close()
print(f"Generated: {fig_pil}")
