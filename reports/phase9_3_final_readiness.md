# Phase 9.3 Final Pre-Training Readiness Gate Report

**Project:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository:** `/home/lildosa/Project/Miniproject`  
**Date:** 2026-11-19  
**Status:** COMPLETE  
**Final Verdict:** **READY** for Phase 10 Controlled Training (pending explicit user start command)

---

## 1. Input Pipeline Verification

An exhaustive read-only inspection of the data loading and preprocessing pipeline was performed across all 3,070 acquired observations in `data/processed/real_hmi/` and their corresponding sequence manifests.

### 1.1. Data Sourcing and Synthetic Exclusion
- **Genuine SDO/HMI Ingestion:** Sourced exclusively from genuine Level 1.5 SDO/HMI $B_r$ magnetic field arrays (`data/processed/real_hmi/real_ar_{ar_id}_{t_clean}_Br.npy`).
- **Zero Fallback & Synthetic Isolation:** The previous fallback to synthetic dipole images in `data/raw/images/` and silent zero-tensor substitution was completely removed in Phase 9.2. `SolarFlareDataset.__getitem__` raises `FileNotFoundError` if a real HMI $B_r$ file is absent.
- **Manifest Identity Enforcement:** Every frame request is validated against `reports/phase8_acquisition_manifest.csv`. Any mismatch between active region ID, timestamp, and manifest membership immediately raises `ValueError`.

### 1.2. Channel Structure and Tensor Dimensions
- **Channel Count:** The model receives **1 channel** ($B_r$). `FrameCNN` sets `in_channels=1`. The dataset outputs tensor shape `(seq_len, 1, 64, 64)`. Two-channel mode ($B_r$ + Photospheric Validity Mask) is implemented as a validated optional pipeline feature, but all six experimental configurations (A, B, C, D, E_48, E_72) use single-channel $B_r$.
- **Validity Mask Alignment:** In two-channel mode, validity masks are sourced directly from `real_ar_{ar_id}_{t_clean}_validmask.npy`. The mask is $(64, 64)$ `float32` in $\{0.0, 1.0\}$, matching physical off-disk boundaries exactly.
- **Tensor Dimensional Flow:**
  $$\text{Dataset Item:} \quad (T, 1, 64, 64)$$
  $$\text{Batch Input:} \quad (B, T, 1, 64, 64)$$
  $$\text{Flattened for CNN:} \quad (B \cdot T, 1, 64, 64)$$
  $$\text{Block 1 (Conv32, MaxPool):} \quad (B \cdot T, 32, 32, 32)$$
  $$\text{Block 2 (Conv64, MaxPool):} \quad (B \cdot T, 64, 16, 16)$$
  $$\text{Block 3 (Conv128, MaxPool):} \quad (B \cdot T, 128, 8, 8)$$
  $$\text{Block 4 (Conv128, MaxPool):} \quad (B \cdot T, 128, 4, 4)$$
  $$\text{PIL Spatial Attention (if active):} \quad (B \cdot T, 128, 4, 4)$$
  $$\text{Adaptive Average Pooling:} \quad (B \cdot T, 128, 1, 1) \to (B \cdot T, 128)$$
  $$\text{Dense Embedding Layer:} \quad (B \cdot T, 128)$$
  $$\text{Reshaped for Temporal Modeling:} \quad (B, T, 128)$$

### 1.3. Physical Scaling and Outlier Clipping
- **Scaling Factor:** Physical $B_r$ fields are stored in Gauss and normalized via division by $1000.0$ (`/ 1000.0`), converting Gauss to kiloGauss (kG). This scaling is applied **exactly once** inside `SolarFlareDataset.__getitem__`.
- **Clipping Boundaries:** Values are clamped to $[-2.0, +2.0]$ kG.
- **Empirical Pixel Clipping Quantification:**
  Evaluated across all 3,070 observations ($12,574,720$ pixels) in the repository:
  - **Absolute Physical Field Range:** $[-2,822.41, +4,293.73]$ Gauss.
  - **Pixels $> +2000$ G ($+2.0$ kG):** $1,276$ pixels ($0.0101\%$).
  - **Pixels $< -2000$ G ($-2.0$ kG):** $596$ pixels ($0.0047\%$).
  - **Total Clipped Pixels:** $1,872$ pixels out of $12,574,720$ (**$0.0149\%$**).
  - **Unclipped Percentage:** **$99.9851\%$** of all physical pixels are unclipped.
- **Physical Justification:** Solar photospheric magnetic fields outside of extreme sunspot umbral cores rarely exceed 2 kG. Clipping at $\pm 2.0$ kG bounds the neural network input to $[-2.0, +2.0]$ (an optimal zero-centered dynamic range preventing exploding activations and gradient instability during backpropagation) while preserving $99.985\%$ of magnetic flux morphology.

---

## 2. Model Architecture Verification

The model architecture was verified across all four primary variants:

```
                          [ Input Sequence: (B, T, 1, 64, 64) ]
                                           |
                              [ 4-Block CNN Encoder ]
                                           |
                    (Variant D) +-- [ PIL Spatial Attention ]
                                           |
                          [ Global Pool + Linear(128, 128) ]
                                           |
                         [ Frame Embeddings: (B, T, 128) ]
                                           |
       (Variant A: latest t=-1)            | (Variants B, C, D: full sequence)
                 |                         |
                 |                 [ BiLSTM (hidden=64) ]
                 |                         |
                 |            +------------+------------+
                 |            |                         |
                 |     Forward Terminal          Backward Terminal
                 |    lstm_out[:, -1, :64]      lstm_out[:, 0, 64:]
                 |            |                         |
                 |            +------------+------------+
                 |                         |
                 |              torch.cat([forward, backward])
                 |                         |
                 |                 seq_feat: (B, 128)
                 |                         |
                 +-------------------------+
                                           |
  (Variants C, D) [ SHARP (B, 18) ]        |
          |                                |
  [ Linear(18, 32) + ReLU ]                |
          |                                |
     sharp_feat: (B, 32)                   |
          |                                |
          +------------+-------------------+
                       |
            [ Fused Feature Vector ]
             - Variants A, B: (B, 128)
             - Variants C, D: (B, 160)
                       |
           [ Final Classification Head ]
               Linear(fusion_dim, 1)
                       |
               Logits: shape (B,)
```

### Architectural Dimension Summary:
| Component | Variant A | Variant B | Variant C | Variant D / E |
|---|---|---|---|---|
| **CNN Embedding Output** | `(B, 128)` | `(B, T, 128)` | `(B, T, 128)` | `(B, T, 128)` |
| **PIL Spatial Attention** | None | None | None | `(B*T, 128, 4, 4)` |
| **BiLSTM Input / Output** | None | `(B, T, 128)` $\to$ `(B, 128)` | `(B, T, 128)` $\to$ `(B, 128)` | `(B, T, 128)` $\to$ `(B, 128)` |
| **SHARP Input / Output** | None | None | `(B, 18)` $\to$ `(B, 32)` | `(B, 18)` $\to$ `(B, 32)` |
| **Fusion Layer Dimension** | 128 | 128 | 160 | 160 |
| **Total Model Parameters** | 257,601 (0.98 MB) | 356,929 (1.36 MB) | 357,569 (1.36 MB) | 358,849 (1.37 MB) |
| **Binary Output Head** | `(B,)` logits | `(B,)` logits | `(B,)` logits | `(B,)` logits |

---

## 3. Experimental Protocol Verification

| Protocol Item | Specification | Implementation Verification | Compliance Status |
|---|---|---|---|
| **Random Seeds** | 5 seeds: `[0, 1, 2, 3, 4]` | Configured in `configs/*.yaml`; `set_seed()` resets Python, NumPy, PyTorch CPU/CUDA, and DataLoader workers | **VERIFIED** |
| **History Windows** | 24h (4 frames), 48h (8 frames), 72h (12 frames) | `configs/` define 24h, 48h (`E_48.yaml`), and 72h (`E_72.yaml`) | **VERIFIED** |
| **Class Weighting** | Weighted BCE from training set only | `pos_weight = neg_count / max(1.0, pos_count)` computed strictly on `train_df["label"]` | **VERIFIED** |
| **Checkpoint Selection** | Best validation loss | Evaluated on validation set at end of each epoch; saved to `model.pt` | **VERIFIED** |
| **Threshold Tuning** | Validation TSS maximization | Evaluated over 91 candidate thresholds $\in [0.05, 0.95]$ on validation set; frozen into `threshold.json` | **VERIFIED** |
| **Test Set Isolation** | Untouched until final evaluation | Evaluated only in `eval_run()` using frozen `model.pt` and frozen `threshold.json` | **VERIFIED** |
| **Common-Subset Evaluation** | Fair comparison across window lengths | The 691 test sequences with complete 72h history serve as the common intersection test subset | **VERIFIED** |
| **Metrics Calculation** | TSS, HSS, Recall, Precision, FAR, FPR | `metrics_from_counts()` calculates all Table II metrics | **VERIFIED** |
| **FAR vs. FPR Separation** | Independent metrics | `far_ratio = FP/(TP+FP)` and `far_rate = FP/(FP+TN)` are strictly decoupled | **VERIFIED** |
| **Variability Reporting** | Mean $\pm$ Standard Deviation | `report_results()` aggregates all 5 seeds into `results/summary.csv` reporting mean and std | **VERIFIED** |

---

## 4. Experiment Execution Plan & Hardware Resource Estimates

### 4.1. Execution Matrix Summary
The complete experimental campaign consists of **6 model configurations $\times$ 5 random seeds = 30 runs**:

| Experiment ID | Variant | History Window | Frames ($T$) | Train (Pos / Neg) | Val (Pos / Neg) | Test (Pos / Neg) | Common Test (Pos / Neg) |
|---|---|---|---|---|---|---|---|
| **A_24h** | A (Single Frame) | 24h | 1 (latest) | 597 (37 / 560) | 1,030 (43 / 987) | 1,107 (35 / 1,072) | 691 (25 / 666) |
| **B_24h** | B (CNN-BiLSTM) | 24h | 4 | 597 (37 / 560) | 1,030 (43 / 987) | 1,107 (35 / 1,072) | 691 (25 / 666) |
| **C_24h** | C (+ SHARP) | 24h | 4 | 597 (37 / 560) | 1,030 (43 / 987) | 1,107 (35 / 1,072) | 691 (25 / 666) |
| **D_24h** | D (+ PIL Attention)| 24h | 4 | 597 (37 / 560) | 1,030 (43 / 987) | 1,107 (35 / 1,072) | 691 (25 / 666) |
| **E_48h** | D (48h History) | 48h | 8 | 517 (37 / 480) | 870 (39 / 831) | 899 (30 / 869) | 691 (25 / 666) |
| **E_72h** | D (72h History) | 72h | 12 | 437 (37 / 400) | 710 (34 / 676) | 691 (25 / 666) | 691 (25 / 666) |

*Full CSV matrix registered at [`reports/phase9_3_experiment_matrix.csv`](file:///home/lildosa/Project/Miniproject/reports/phase9_3_experiment_matrix.csv).*

### 4.2. Hardware and Resource Footprint (Analytical & Empirical Micro-Benchmark)
- **Host Hardware:** 13th Gen Intel Core i5-1335U (10 physical cores / 12 threads up to 4.6 GHz), 15 GiB RAM (11 GiB free), 67 GB NVMe disk free.
- **Computation Device:** CPU (PyTorch default; no discrete NVIDIA GPU available).
- **Benchmarked Step Times:**
  - 24h window ($T=4$): **$0.4384$ s / batch** (32 samples).
  - 72h window ($T=12$): **$1.2863$ s / batch** (32 samples).
- **Estimated Runtime:**
  - 24h runs (15 epochs $\times$ 19 batches): **$\sim 125$ seconds ($\approx 2.1$ min) per seed**.
  - 48h runs (15 epochs $\times$ 17 batches): **$\sim 200$ seconds ($\approx 3.3$ min) per seed**.
  - 72h runs (15 epochs $\times$ 14 batches): **$\sim 270$ seconds ($\approx 4.5$ min) per seed**.
  - Total campaign runtime (30 runs): **$\approx 1.8$ hours**.
- **Memory Footprint:** Peak RAM $< 1.5$ GB per run (well within 11 GiB available).
- **Disk Space Footprint:** $\approx 1.5$ MB per run ($45$ MB total across 30 runs, well within 67 GB available).

---

## 5. Pre-Training Readiness Verdict & Operational Notes

### Verdict: **READY**

The input pipeline, model architectures, seed handling, leakage-free active-region splits, and metric separation comply with all PRD requirements and IEEE conference paper standards.

### Operational Notes for Phase 10 Execution:
1. **Window-Length Slicing:** When training 24h and 48h variants from existing 12-frame sequence records, the DataLoader must slice the terminal $T = \text{window\_hours} // 6$ frames ending at $t$ (e.g. `frames[-4:]` for 24h, `frames[-8:]` for 48h), or alternatively load dedicated pre-sliced manifests (`train_24h.json`, etc.).
2. **PR-AUC Metric Logging:** In `eval_run()`, continuous test prediction probabilities (`test_probs`) should be logged alongside binary thresholded metrics to compute PR-AUC (Average Precision score) via `sklearn.metrics.average_precision_score`.

**Phase 10 model training remains HALTED. Awaiting explicit user direction.**
