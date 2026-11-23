# Real SDO/HMI Scientific Visualization Report (Phase 5)

**Project Title:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository Directory:** `/home/lildosa/Project/Miniproject`  
**Date:** November 12, 2026  
**Auditor:** Senior Deep Learning Engineer & Solar Physics Researcher  
**Status:** Visualizations Generated & Analyzed  

---

## 1. Executive Summary

Phase 5 generated publication-quality multi-panel scientific figures for all five pilot active regions (`HARPNUM` 355, 377, 1449, 1465, and 3608), saved under [paper_figures/](file:///home/lildosa/Project/Miniproject/paper_figures/).

Each figure directly compares the genuine SDO/HMI physical observations against the previous synthetic Gaussian dipole approximations under identical spatial resolutions ($64 \times 64$) and calibrated color scales.

The visual evidence illustrates why synthetic Gaussian dipoles are fundamentally inadequate for training a CNN-BiLSTM flare prediction model: synthetic images lack the magnetic shear, multipolar topological connectivity, and realistic Polarity Inversion Lines (PIL) that drive magnetic reconnection in the solar corona.

---

## 2. Multi-Panel Visualization Structure

Each active region comparison figure consists of a 5-panel layout with dedicated physical colorbars and annotations:

1. **Panel 1 — Real Radial Magnetic Field ($B_r$) [Gauss]:**
   - Colormap: Diverging symmetric `seismic` colormap centered at $0.0\text{ G}$.
   - Red represents positive (outward-directed) magnetic flux; Blue represents negative (inward-directed) magnetic flux.
   - Preserves actual peak umbral field strengths up to $\pm 2,600\text{ Gauss}$.
2. **Panel 2 — Real Line-of-Sight Magnetogram (`magnetogram`) [Gauss]:**
   - Colormap: Identical diverging `seismic` colormap and symmetric limits to allow direct physical comparison with $B_r$.
   - Highlights the geometric foreshortening and transverse projection effects present in line-of-sight measurements.
3. **Panel 3 — Real Solar Continuum Intensity (`continuum`) [DN/s]:**
   - Colormap: Inverted `cividis` or `gray` colormap representing white-light photospheric intensity.
   - Clearly reveals dark sunspot umbrae, surrounding penumbrae, and quiet Sun granulation.
4. **Panel 4 — HMI Observation Validity Mask (`validmask`):**
   - Colormap: Categorical binary map (`Purples` or `Blues`), where dark purple indicates valid on-disk solar photosphere and white indicates invalid / off-disk pixels.
   - Highlights limb cutoffs and missing data boundaries.
5. **Panel 5 — Legacy Synthetic Gaussian Dipole [Gauss]:**
   - Colormap: Diverging `seismic` colormap matched to the synthetic array range ($\pm 1200\text{ G}$).
   - Illustrates the artificial, static dipole geometry that was previously substituted for real observations.

---

## 3. Detailed Region-by-Region Visual Analysis

### 3.1 HARPNUM 355 — NOAA AR 11150 (2011-02-01 00:00:00 TAI)
- **File:** [paper_figures/fig_hmi_real_vs_synthetic_harp_355.png](file:///home/lildosa/Project/Miniproject/paper_figures/fig_hmi_real_vs_synthetic_harp_355.png)
- **Flare Outcome:** Quiet (Label = 0; no M/X flare within 24h).
- **Physical Observations:**
  - $B_r$ reveals a dispersed, decaying bipolar active region with peak field values of $[-1749.0, +1859.2]\text{ G}$.
  - The positive and negative magnetic flux lobes are widely separated by quiescent photosphere with no intense magnetic shear.
  - Continuum shows two small, distinct sunspots with weak penumbral development.
  - Validity mask confirms 100% on-disk coverage (0 invalid pixels).
- **Contrast with Synthetic Dipole:**
  - The synthetic dipole placed two dense, compact lobes tightly centered at coordinates $(30, 26)$ and $(34, 38)$, artificially creating a sharp high-gradient neutral line that does not exist in the actual solar photosphere.

### 3.2 HARPNUM 377 — NOAA AR 11158 (2011-02-15 00:00:00 TAI)
- **File:** [paper_figures/fig_hmi_real_vs_synthetic_harp_377.png](file:///home/lildosa/Project/Miniproject/paper_figures/fig_hmi_real_vs_synthetic_harp_377.png)
- **Flare Outcome:** **Major Flaring (Label = 1; produced the first X2.2 flare of Solar Cycle 24 at 01:56 UT)**.
- **Physical Observations:**
  - $B_r$ displays an extraordinarily complex quadrupolar ($\delta$-configuration) magnetic morphology.
  - Strong positive ($+2228.0\text{ G}$) and negative ($-2307.9\text{ G}$) flux ropes are sheared tightly against each other, creating a long, tortuous Polarity Inversion Line running diagonally across the active region center.
  - Continuum reveals multiple fragmented umbrae sharing a common penumbra—a classic signature of impending eruptive activity.
  - Validity mask confirms 100% on-disk coverage.
- **Contrast with Synthetic Dipole:**
  - The synthetic dipole completely erased the intricate quadrupolar shear and catastrophic magnetic collision zone, replacing it with the same generic two-lobe Gaussian bump used for quiet regions.

### 3.3 HARPNUM 1449 — NOAA AR 11429 (2012-03-08 00:00:00 TAI)
- **File:** [paper_figures/fig_hmi_real_vs_synthetic_harp_1449.png](file:///home/lildosa/Project/Miniproject/paper_figures/fig_hmi_real_vs_synthetic_harp_1449.png)
- **Flare Outcome:** Pre-flare stage (Label = 0; produced multiple X-class flares later in its transit).
- **Physical Observations:**
  - Largest active region in the pilot dataset ($460 \times 1167$ native pixels, downsampled to $64 \times 64$).
  - $B_r$ displays a massive leading sunspot with peak negative flux reaching $-2394.2\text{ G}$ and extensive trailing positive flux elements ($+2197.7\text{ G}$).
  - Continuum shows extensive sunspot clusters with complex penumbral filaments spanning across the entire longitudinal extent.
  - Validity mask confirms 100% on-disk coverage.
- **Contrast with Synthetic Dipole:**
  - The synthetic dipole squashed this elongated $1167$-pixel structure into a standard symmetric dipole, completely misrepresenting the magnetic spatial scale and flux distribution.

### 3.4 HARPNUM 1465 — NOAA AR 11433 (2012-03-10 12:00:00 TAI)
- **File:** [paper_figures/fig_hmi_real_vs_synthetic_harp_1465.png](file:///home/lildosa/Project/Miniproject/paper_figures/fig_hmi_real_vs_synthetic_harp_1465.png)
- **Flare Outcome:** Quiet (Label = 0).
- **Physical Observations:**
  - Active region located at the extreme solar limb ($R \approx 0.95 R_\odot$).
  - Over $42\%$ of the rectangular CEA bounding box falls off the solar disk.
  - The validity mask panel clearly outlines the curved solar limb boundary, separating genuine photosphere from outer space.
  - $B_r$ correctly displays the foreshortened magnetic field on disk, with unobserved space properly masked.
- **Contrast with Synthetic Dipole:**
  - The previous synthetic dataset completely ignored solar geometry: it placed two centered Gaussians inside the array, fabricating magnetic flux in deep outer space off the solar limb!

### 3.5 HARPNUM 3608 — NOAA AR 11953 (2014-01-10 12:00:00 TAI)
- **File:** [paper_figures/fig_hmi_real_vs_synthetic_harp_3608.png](file:///home/lildosa/Project/Miniproject/paper_figures/fig_hmi_real_vs_synthetic_harp_3608.png)
- **Flare Outcome:** Quiet (Label = 0).
- **Physical Observations:**
  - A compact, moderate-sized bipolar region with peak fields of $[-789.0, +1159.4]\text{ G}$.
  - Simple geometry with quiet surrounding photosphere.
  - Continuum shows a clean, single dominant sunspot with a faint secondary pore.
  - Validity mask confirms 100% on-disk coverage.
- **Contrast with Synthetic Dipole:**
  - While this is the closest real active region to a simple dipole, the synthetic version still missed the true asymmetry between the strong compact positive leader and the diffuse trailing negative flux.

---

## 4. Scientific Significance for Model Performance

The visual audit confirms three critical insights for the CNN-BiLSTM architecture:

1. **Failure of Synthetic Pretraining:** A CNN trained on Gaussian dipoles learns only to detect the Euclidean distance between two static centers at $(30, 26)$ and $(34, 38)$, completely failing to learn genuine topological features like magnetic shear, gradient twists, and multipolar complexity.
2. **Value of Physics-Guided PIL Attention:** In real magnetograms, Polarity Inversion Lines are highly intricate, fractal curves. A physics-guided PIL attention mask calculated from real $B_r$ directs convolutional kernels directly to the sheared neutral line where flares ignite.
3. **Requirement of Separate Validity Masking:** Near-limb regions like HARPNUM 1465 prove that validity masks are essential: without them, edge artifacts from zero-padded space distort convolutional feature maps.
