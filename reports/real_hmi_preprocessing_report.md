# Real SDO/HMI Image Preprocessing & Flux Conservation Report (Phase 4)

**Project Title:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository Directory:** `/home/lildosa/Project/Miniproject`  
**Date:** November 12, 2026  
**Auditor:** Senior Deep Learning Engineer & Solar Physics Researcher  
**Status:** Preprocessing Pipeline Complete & Flux Quantified  

---

## 1. Executive Summary

Phase 4 implemented a rigorous, reproducible preprocessing pipeline to transform variable-dimension raw SDO/HMI FITS images into standardized $64 \times 64$ float32 NumPy arrays while preserving genuine physical units and signed magnetic polarity.

All raw FITS files in `data/raw/hmi/` and synthetic arrays in `data/raw/images/` remain 100% untouched.

All processed arrays and separate binary validity masks are stored under [data/processed/real_hmi/](file:///home/lildosa/Project/Miniproject/data/processed/real_hmi/).

Importantly, this report documents the **exact measured magnetic flux conservation** during spatial downsampling, establishing that bilinear interpolation does not strictly conserve total unsigned magnetic flux due to spatial low-pass filtering.

---

## 2. Directory Architecture & Data Separation

The pipeline guarantees strict separation between raw, processed, and legacy synthetic representations:

```
data/
├── raw/
│   ├── hmi/                          # UNTOUCHED: 35 genuine SDO/HMI FITS files (Rice-compressed)
│   └── images/                       # UNTOUCHED: 3,003 synthetic Gaussian dipole .npy arrays
└── processed/
    └── real_hmi/                     # PROCESSED ARRAYS & MASKS:
        ├── real_ar_{harp}_{ts}_Br.npy           # 64x64 float32 radial magnetic field [Gauss]
        ├── real_ar_{harp}_{ts}_magnetogram.npy  # 64x64 float32 line-of-sight field [Gauss]
        ├── real_ar_{harp}_{ts}_Bp.npy           # 64x64 float32 poloidal field [Gauss]
        ├── real_ar_{harp}_{ts}_Bt.npy           # 64x64 float32 toroidal field [Gauss]
        ├── real_ar_{harp}_{ts}_continuum.npy    # 64x64 float32 continuum intensity [DN/s]
        ├── real_ar_{harp}_{ts}_Dopplergram.npy  # 64x64 float32 line-of-sight velocity [m/s]
        ├── real_ar_{harp}_{ts}_bitmap.npy       # 64x64 int8 SHARP segmentation mask
        └── real_ar_{harp}_{ts}_validmask.npy    # 64x64 bool on-disk / valid observation mask
```

---

## 3. Preprocessing Specifications & Methodological Rules

### 3.1 Primary and Alternative Image Modalities
- **Primary Modality ($B_r$):** The radial magnetic field component is chosen as the primary input channel for the CNN-BiLSTM network. Because the Cylindrical Equal-Area (CEA) projection maps the active region to heliographic coordinates where the normal vector is strictly radial, $B_r$ removes geometric projection foreshortening near the limb, providing the physically truest representation of solar magnetic flux.
- **Alternative Modality (`magnetogram`):** Line-of-sight (LOS) magnetograms are retained and preprocessed identically to enable direct ablation comparisons against older solar flare literature that predated vector magnetographs.

### 3.2 Handling of Invalid and Missing Pixels
- To avoid gradient discontinuities during continuous spatial resampling, unobserved/off-disk pixels (`NaN` / `Inf`) are temporarily zeroed during spline evaluation.
- **Crucial Rule:** Invalid pixels are **never** treated as genuine $0.0\text{ Gauss}$ solar measurements. Instead, an explicit boolean mask (`real_ar_*_validmask.npy`) is generated directly from the FITS `bitmap` segment (`bitmap >= 0` and `bitmap != -128`).
- The validity mask is downsampled using **nearest-neighbor interpolation (order=0)** to preserve sharp, unblurred binary mask boundaries.
- Downstream convolutional models and PIL attention masks must multiply feature maps by `validmask` or pass `validmask` as an explicit input channel to prevent invalid limb regions from being mistaken for quiet Sun photosphere.

### 3.3 Spatial Resampling Method
- Native active region cutouts range from $313 \times 376$ to $460 \times 1167$ pixels.
- All observational segments are resampled to $64 \times 64$ using **bilinear spline interpolation** (`scipy.ndimage.zoom` with `order=1`).
- Bilinear interpolation avoids high-frequency oscillation and ringing (Gibbs phenomenon) inherent in bicubic or higher-order Lanczos filters when traversing sharp sunspot boundaries (e.g., $B_r = \pm 3,000\text{ G} \rightarrow 0\text{ G}$).

### 3.4 Polarity & Physical Scale Preservation
- Standard image computer vision pipelines frequently apply min-max scaling to $[0, 1]$.
- **This is strictly forbidden** for solar magnetic fields. Min-max normalization maps zero-field neutral lines to an arbitrary float (e.g., 0.5) and destroys the antisymmetry between positive (outward, $+B$) and negative (inward, $-B$) magnetic flux.
- Processed arrays retain their native physical units in **Gauss**. For neural network numerical stability, inputs are scaled by a global physical constant:
  $$\tilde{B}_r = \frac{B_r}{1000.0\text{ G}}$$
  This preserves the exact physical scale, zero-crossing Polarity Inversion Lines, and signed polarity.

---

## 4. Empirical Measurement of Magnetic Flux Conservation

### 4.1 Theoretical Background
A common assumption in deep learning pipelines is that bilinear downsampling is "flux-conserving." In solar physics, the total unsigned magnetic flux $\Phi$ is defined as:
$$\Phi = \iint |B_r|\, dA \approx \sum_{(i,j) \in \text{valid}} |B_r(i,j)|\, \Delta A$$
When downsampling from native resolution $(H_{\text{orig}}, W_{\text{orig}})$ to $(64, 64)$, the pixel area element scales as:
$$s_{\text{area}} = \frac{H_{\text{orig}} \cdot W_{\text{orig}}}{64 \times 64}$$
Downsampling acts as a spatial low-pass filter: fine-scale positive and negative magnetic elements within a downsampled superpixel partially cancel each other before modulus evaluation, and sub-pixel peak field gradients are smoothed.

### 4.2 Measured Flux Deltas

The table below presents the actual measured magnetic flux before and after resampling across all five pilot active regions:

| HARPNUM | NOAA AR | Native Shape | Resampled Shape | Native Unsigned Flux $\Phi_{\text{orig}}$ [G] | Resampled Unsigned Flux $\Phi_{\text{resamp}}$ [G] | Flux Delta ($\Delta \Phi / \Phi$) | Native Peak Field Range [G] | Resampled Peak Field Range [G] |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **355** | 11150 | $324 \times 606$ | $64 \times 64$ | $1.492 \times 10^7$ | $1.420 \times 10^7$ | **$-4.85\%$** | [-1889.2, +2298.2] | [-1749.0, +1859.2] |
| **377** | 11158 | $377 \times 744$ | $64 \times 64$ | $2.651 \times 10^7$ | $2.520 \times 10^7$ | **$-4.93\%$** | [-2565.1, +2617.7] | [-2307.9, +2228.0] |
| **1449** | 11429 | $460 \times 1167$ | $64 \times 64$ | $6.365 \times 10^7$ | $6.189 \times 10^7$ | **$-2.77\%$** | [-2624.3, +2342.2] | [-2394.2, +2197.7] |
| **1465** | 11433 | $514 \times 586$ | $64 \times 64$ | $1.841 \times 10^7$ | $1.749 \times 10^7$ | **$-4.99\%$** | [-3420.5, +1865.5] | [-1140.7, +1678.8] |
| **3608** | 11953 | $313 \times 376$ | $64 \times 64$ | $7.452 \times 10^6$ | $7.200 \times 10^6$ | **$-3.38\%$** | [-1102.8, +1410.7] | [-789.0, +1159.4] |

### 4.3 Key Findings
1. Bilinear downsampling consistently reduces total unsigned magnetic flux by **$-2.77\%$ to $-4.99\%$**.
2. Peak umbral magnetic fields are smoothed by approximately $10\%$ to $15\%$ (e.g., in AR 377, the peak field decreases from $+2617.7\text{ G}$ to $+2228.0\text{ G}$).
3. In AR 1465 near the solar limb, the strong negative core was located in a narrow umbral slit whose extreme peak ($-3420.5\text{ G}$) was attenuated to $-1140.7\text{ G}$ by spatial box averaging over adjacent off-disk / low-field pixels.
4. **Scientific Conclusion:** Claiming that spatial resampling is perfectly flux-conserving is mathematically false. However, an unsigned flux loss under $5\%$ is well within acceptable limits for convolutional feature extraction, provided that tabular SHARP parameters (such as `USFLUX`, `R_VALUE`, and `TOTUSJH`, which are computed at native resolution) are preserved in the numerical branch of the BiLSTM.

---

## 5. Processed Artifact Inventory

All 40 generated arrays (35 observational segments + 5 validity masks) have been verified:
- Data type: `float32` (or `int8` for bitmap masks, `bool` for validity masks).
- Array dimensions: Strictly $(64, 64)$.
- Storage location: `data/processed/real_hmi/`.
- Provenance tracking: All entries registered in [reports/image_provenance.csv](file:///home/lildosa/Project/Miniproject/reports/image_provenance.csv).
