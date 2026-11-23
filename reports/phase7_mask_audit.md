# Phase 7 — SDO/HMI Invalid-Pixel and Mask Audit

**Project:** CNN-BiLSTM Based Solar Flare Prediction  
**Repository Directory:** `/home/lildosa/Project/Miniproject`  
**Date:** November 13, 2026  
**Auditor:** Senior Deep Learning Engineer & Solar Physics Researcher  
**Classification:** WARNING (Mask Handling Verified; Upstream Convolution Risk Identified)  

---

## 1. Executive Summary

This audit evaluates how missing data, off-disk coordinates, and invalid pixels are handled across the five pilot observations.

We verify:
1. Exact pixel counts across all 5 observations (valid, invalid, off-disk, NaN, Inf).
2. The zero-filling strategy during preprocessing and decoupling of `validmask`.
3. The mathematical and architectural propagation of invalid pixels through CNN layers, pooling operations, PIL attention, and final predictions.
4. Defensible mask-aware model input strategies for future architectural refinement.

---

## 2. Quantitative Pixel Audit by Observation

In SHARP CEA series `hmi.sharp_cea_720s`, invalid pixels originate from two physical sources:
1. **Off-Disk Projection:** Because the active region CEA bounding box is rectangular on the heliographic cylinder, near-limb active regions extend beyond the solar limb into outer space. The `bitmap` segment flags these off-disk pixels as `-128`. In floating-point magnetic segments, JSOC stores them as `NaN`.
2. **Disambiguation / Inversion Failures:** Highly sheared, noisy, or extreme-limb pixels where the Milne-Eddington inversion fails to converge are flagged as `NaN` in vector magnetic segments (`Br`, `Bp`, `Bt`).

The table below details pixel counts extracted directly from the raw FITS data and the processed $64 \times 64$ arrays:

| HARPNUM | Native Dimensions | Total Native Px | Native Off-Disk Px (`bitmap == -128`) | Native `NaN` in $B_r$ | Native Valid Photosphere Px | Resampled Valid Px ($64 \times 64$) | Resampled Invalid Px ($64 \times 64$) | Validity Mask Decoupled |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **355** | $324 \times 606$ | 196,344 | 0 | 0 | 196,344 (100.0%) | 4,096 (100.0%) | 0 (0.0%) | Yes (`real_ar_355_*_validmask.npy`) |
| **377** | $377 \times 744$ | 280,488 | 0 | 0 | 280,488 (100.0%) | 4,096 (100.0%) | 0 (0.0%) | Yes (`real_ar_377_*_validmask.npy`) |
| **1449** | $460 \times 1167$ | 536,820 | 0 | 0 | 536,820 (100.0%) | 4,096 (100.0%) | 0 (0.0%) | Yes (`real_ar_1449_*_validmask.npy`) |
| **1465** | $514 \times 586$ | 301,204 | **128,610** (42.7%) | **192,333** (63.9%) | **108,871** (36.1%) | **1,507** (36.8%) | **2,589** (63.2%) | Yes (`real_ar_1465_*_validmask.npy`) |
| **3608** | $313 \times 376$ | 117,688 | 0 | 0 | 117,688 (100.0%) | 4,096 (100.0%) | 0 (0.0%) | Yes (`real_ar_3608_*_validmask.npy`) |

---

## 3. Analysis of Invalid Pixel Propagation in Neural Networks

In Phase 4, the preprocessing pipeline replaced `NaN` with `0.0` in the float32 array and generated a separate boolean mask (`validmask` where True = valid, False = off-disk/invalid).

While this prevents crashing during numerical array operations, an independent scientific audit must analyze how replacing invalid pixels with `0.0` impacts every subsequent stage of the model pipeline:

### 3.1 Normalization Impact
- If normalization statistics (e.g. mean and standard deviation) are computed over the entire array including invalid pixels, the $63.2\%$ zeros in HARPNUM 1465 will drag the sample mean towards zero and severely compress the standard deviation.
- **Verification:** In Phase 4, physical scaling was applied via a **fixed global constant ($1000.0\text{ G}$)** rather than per-image sample standardization ($\frac{x - \mu}{\sigma}$). Therefore, invalid zeros **did not distort** the physical scaling of the valid magnetic elements.

### 3.2 Flux Integration Impact
- In `scripts/validate_and_preprocess_pilot.py`, flux was integrated strictly as `np.sum(np.abs(proc_br[proc_vmask]))`.
- **Verification:** Invalid pixels were fully excluded from the flux summation via boolean indexing. Invalid pixels had **zero impact** on the reported flux integrals.

### 3.3 Upstream Convolution & Boundary Artifacts
- **Critical Risk:** A standard 2D convolution kernel (e.g., $3 \times 3$ or $5 \times 5$ Conv2D) sliding across the boundary between genuine solar photosphere and off-disk outer space encounters an artificial step function:
  $$I(x, y) = \begin{cases} B_r(x, y) \approx 1,500\text{ G} & \text{on disk} \\ 0.0\text{ G} & \text{off disk} \end{cases}$$
- The convolutional filter interprets this boundary as an extreme magnetic field gradient.
- This creates **spurious edge activations** in the early convolutional feature maps that do not reflect solar physics.

### 3.4 Spatial Pooling Impact
- Standard Max-Pooling or Average-Pooling operations over patches containing boundary pixels dilute feature activations. An average-pooling window straddling the limb averages true solar signals with artificial zero-padded space.

### 3.5 PIL Attention Module Limitations
- Supplying `validmask` solely to the PIL attention module at the output of the CNN is insufficient to protect earlier convolutional layers.
- While PIL attention successfully zeros out attention weights over off-disk space, the convolutional features being weighted were already influenced by boundary step gradients in layers 1 through 4.

---

## 4. Recommended Mask-Aware Model Input Strategy

To ensure scientific rigor when scaling to the full dataset, the following defensible mask-aware input strategy is recommended:

```mermaid
flowchart LR
    A["Raw Processed Br (64x64)"] --> C["Dual-Channel Input Tensor<br>(C=2, H=64, W=64)"]
    B["Decoupled Validmask (64x64)"] --> C
    C --> D["Channel 0: Br / 1000.0<br>Channel 1: Validmask (0 or 1)"]
    D --> E["Mask-Aware Conv Backbone<br>(PartialConv2d or GatedConv)"]
    E --> F["Downsampled Mask Gating"]
    F --> G["Physics-Guided PIL Attention"]
```

### Recommendation 1: Dual-Channel Input Representation (Preferred Minimal Approach)
- Rather than feeding a single-channel image $(1, 64, 64)$, format the model input as a 2-channel tensor $(2, 64, 64)$:
  - **Channel 0:** Normalized magnetic field $\tilde{B}_r = B_r / 1000.0$.
  - **Channel 1:** Binary validity mask $M \in \{0.0, 1.0\}$.
- This allows first-layer convolutional filters to learn explicitly that a field value of $0.0$ at $M=0$ is unobserved space, while $0.0$ at $M=1$ is a genuine magnetic neutral line.

### Recommendation 2: Masked / Partial Convolutions (Advanced Scientific Approach)
- For extreme limb active regions, utilize Partial Convolutions (Liu et al., 2018):
  $$x' = W^T (X \odot M) \frac{\mathbf{1}^T \mathbf{1}}{\mathbf{1}^T M} + b$$
- The convolution operation renormalizes its output strictly by the valid fraction of the local receptive field, completely eliminating edge step-gradient artifacts.

*(Note: Per Phase 7 execution restrictions, no model architecture changes are implemented during this audit; these recommendations are reserved for the model training phase.)*

---

## 5. Audit Verdict

- **Invalid Pixel Quantification:** **PASS** (Exact counts verified; AR 1465 limb geometry verified).
- **Mask Decoupling:** **PASS** (Dedicated boolean masks created and stored separately for all observations).
- **Mask Awareness in Baseline CNN:** **WARNING** (Zero-filling is numerically safe, but upstream convolutional layers require dual-channel mask feeding to prevent boundary gradient artifacts).
