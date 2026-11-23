# Initial Repository Audit & Technical Verification Report

**Project Title:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository Working Directory:** `/home/lildosa/Project/Miniproject`  
**Audit Date:** November 12, 2026  
**Auditor:** Senior Deep Learning Engineer & Solar Physics Researcher  
**Status:** Audit Complete – Pending Approval Prior to Any Modifications  

---

## Executive Summary

A comprehensive architectural and empirical audit of the repository was performed in strict accordance with `PRD.md`, `AGENTS.md`, and solar astrophysics benchmarking standards. The audit inspected the directory structure, dataset loading and preprocessing pipelines, CNN/BiLSTM/Fusion architectures, loss formulations, thresholding and metrics logic, existing trained checkpoints, and artifact generation scripts.

The repository establishes a well-structured research baseline with strict, automated data leakage verification (disjoint active regions and chronological splits) and mathematically correct Table II metric implementations. However, the audit identified **two critical architectural/systemic bugs**, **two critical scientific/data integrity issues**, and several procedural deviations from the PRD that currently compromise model performance and experimental validity:

1. **BiLSTM Backward State Slicing Bug (`flare/models.py`)**: Slicing bidirectional LSTM output at index `[:, -1, :]` discards the entire sequence accumulation of the backward LSTM, leaving half of the temporal representation unconditioned on historical frames.
2. **Processed Dataset Overwrite & State-Coupling Bug (`flare/data.py` & `flare/train.py`)**: `data/processed/train.json`, `val.json`, and `test.json` are overwritten in-place when building different window sizes (24h, 48h, 72h). Currently, `data/processed/` contains 72h sequences (691 test samples), which corrupts standalone evaluations of 24h models (`A_24h`–`D_24h`).
3. **Synthetic Magnetogram Cutouts Instead of Real SDO/HMI Images (`scripts/fetch_real_jsoc_dataset.py`)**: Although real DRMS SHARP headers and HEK flare catalogs were fetched, the 4,614 `.npy` image files in `data/raw/images/` are synthetic dipolar Gaussian blobs parameterized by `USFLUX` and `R_VALUE`, not real SDO/HMI magnetogram cutouts.
4. **Hardcoded Metric Values in Reporting/Plotting Scripts**: `scripts/generate_paper_figures.py` and `generate_updated_docx.py` hardcode experimental numbers instead of reading them dynamically from `results/summary.csv`, violating Golden Rule #1.
5. **Seed Count Non-Compliance**: Benchmark runs only evaluated 3 seeds (`[0, 1, 2]`) instead of the 5 seeds (`[0, 1, 2, 3, 4]`) mandated by the PRD.
6. **Resolution Mismatch in PIL Spatial Attention**: PIL attention is applied after ConvBlock 4 at spatial resolution $4 \times 4$, blurring fine-grained polarity inversion boundaries.

---

## 1. Verification of Documented Dataset Statistics

The prompt listed the following previously documented dataset statistics:
- 3,003 active-region sequences
- 123 positive samples
- 2,880 negative samples
- Approximately 4.1% positive samples
- SDO/HMI magnetograms, SHARP parameters, GOES flare labels, 6-hour sampling cadence

### Empirical Verification Against Actual Data on Disk

The raw and processed datasets were analyzed without assumptions. The findings are summarized below:

| Metric / Attribute | Documented Claim | Verified Reality on Disk | Status & Astrophysical Finding |
|---|---|---|---|
| **Raw Frames** | Not specified | 3,550 frames across 155 active regions | **Verified** from `data/raw/sharp_frames.csv` (Taishan periods: Feb 2011, Mar 2012, Jan 2014). |
| **Physical M/X Flares** | Often conflated with "123 flares" | **58 unique physical flares** (53 M-class, 5 X-class) across 14 ARs | **Critical Clarification**: Only 58 physical flare eruptions exist in `goes_flares.csv`. |
| **24h Sequence Windows** | 3,003 sequences | **Exactly 3,003 sequences** | **Verified** at 6h cadence (4 frames ending at $t$). |
| **Positive Samples (24h)**| 123 positive samples | **Exactly 123 positive sequences** | **Verified**: 58 physical flares span 123 24h forecasting instances due to 6h sampling cadence. |
| **Negative Samples (24h)**| 2,880 negative samples | **Exactly 2,880 negative sequences** | **Verified**: $3,003 - 123 = 2,880$. |
| **Positive Class Ratio** | ~4.1% positive samples | **4.0959%** ($123 / 3,003$) | **Verified**: Class imbalance ratio is $23.41 : 1$. |
| **Data Modality (Magnetograms)**| SDO/HMI Magnetograms | **Synthetic Dipolar Representations** | **Discrepancy**: Tabular SHARP/HEK data is real; images in `data/raw/images/` are synthetic Gaussian dipoles. |
| **Sampling Cadence** | 6 hours | 6 hours | **Verified**. |

### Window Length Shrinkage Breakdown

Expanding sequence windows from 24h (4 frames) to 48h (8 frames) and 72h (12 frames) requires longer unbroken observation intervals, which drops active regions that rotated across the limb or had observation gaps:

| Window Size | Total Sequences | Positive Samples (%) | Negative Samples | Train (Pos / Neg) | Val (Pos / Neg) | Test (Pos / Neg) |
|---|---|---|---|---|---|---|
| **24 hours (4 frames)** | **3,003** | 123 (4.10%) | 2,880 | 625 (37 / 588) | 1,095 (43 / 1,052) | **1,283 (43 / 1,240)** |
| **48 hours (8 frames)** | **2,358** | 110 (4.66%) | 2,248 | 524 (37 / 487) | 882 (39 / 843) | **952 (34 / 918)** |
| **72 hours (12 frames)** | **1,838** | 96 (5.22%) | 1,742 | 437 (37 / 400) | 710 (34 / 676) | **691 (25 / 666)** |

> [!WARNING]
> Because `data/processed/train.json`, `val.json`, and `test.json` are overwritten by `build_dataset`, the files currently present in `data/processed/` reflect the **72h window configuration (691 test samples)**. Running `python -m flare eval --run runs/B_24h/seed0` in this state evaluates a 24h model on 72h data, invalidating the evaluation.

---

## 2. In-Depth Technical Inspection of Components

### 1. Project Directory Structure
- Follows the PRD modular structure: `flare/`, `configs/`, `tests/`, `data/`, `runs/`, `results/`, `scripts/`.
- **Anomalies**:
  - `runs/` stores 48h and 72h experiments under `D_48h` and `D_72h` instead of `E_48h` and `E_72h`.
  - The `reports/` directory was missing prior to this audit.
  - Intermediate Word documents and uncurated plot files reside in the project root.

### 2. Dataset Loading & Preprocessing (`flare/data.py`)
- **Strengths**: Strict leakage checking function (`check_leakage`) correctly enforces AR disjointness, strict chronological ordering, and verifies that no frame timestamp exceeds prediction time $t$. Scaler mean and variance are computed solely on training data and propagated to validation and test sets.
- **Weaknesses**:
  - Hardcoded normalization (`img / 1000.0` clipped to `[-2.0, 2.0]`) is arbitrary; physical sunspot magnetic fields can exceed 3,500 G.
  - Missing images default to all-zero arrays silently.
  - PIL masks are computed dynamically on the CPU inside `SolarFlareDataset.__getitem__` using SciPy's `uniform_filter`, creating an unnecessary DataLoader bottleneck.
  - Only the instantaneous SHARP parameter vector at $t$ is extracted; temporal trajectory features ($d\mathbf{x}/dt$) across the 24h–72h sequence are discarded.

### 3. CNN Architecture (`flare/models.py`)
- **Structure**: 4 sequential ConvBlocks (32 -> 64 -> 128 -> 128 channels), each with Conv2D(3x3), BatchNorm2D, ReLU, and MaxPool2D(2).
- **Weaknesses**:
  - Spatial resolution decreases rapidly: $64 \times 64 \rightarrow 32 \times 32 \rightarrow 16 \times 16 \rightarrow 8 \times 8 \rightarrow 4 \times 4$.
  - Followed by `AdaptiveAvgPool2d((1, 1))` and `Linear(128, 128)` without any intermediate dropout, batch normalization, or non-linearity.
  - Zero dropout throughout the visual encoder increases overfitting susceptibility under small sample regimes.

### 4. BiLSTM Architecture (`flare/models.py`)
- **Structure**: Single-layer `nn.LSTM(input_size=128, hidden_size=64, bidirectional=True, batch_first=True)`.
- **CRITICAL BUG**:
  ```python
  lstm_out, _ = self.bilstm(frame_feats)  # Shape: (B, T, 128)
  seq_feat = lstm_out[:, -1, :]           # (B, 128)
  ```
  In PyTorch's bidirectional LSTM:
  - `lstm_out[:, -1, :64]` is the forward LSTM's hidden state at step $T-1$, which has observed the sequence from $0$ to $T-1$.
  - `lstm_out[:, -1, 64:]` is the backward LSTM's hidden state at step $T-1$, which is its **initial step** and has observed **only frame $T-1$**.
  - The backward LSTM's complete sequence summary is at step $0$ (`lstm_out[:, 0, 64:]`) or accessible via `h_n[1]`.
  - Slicing `[:, -1, :]` discards the entire backward sequence representation. This directly explains why Variant B underperformed Variant A on the 24h benchmark!

### 5. SHARP Magnetic Parameter Integration
- 18 magnetic features are projected via `Linear(18, 32)` + `ReLU`.
- Conforms to PRD 4.3.
- Weakness: Uses only the latest frame at $t$.

### 6. Physics-Guided PIL Attention Implementation (`flare/pil.py` & `flare/models.py`)
- `PILSpatialAttention` applies `Conv2d(1, 128, 3)` + `Sigmoid` to produce attention weights, scaling feature maps by $(1.0 + \text{weight})$.
- **Weaknesses**:
  - The attention layer is placed after Block 4, where features are downsampled to $4 \times 4$. Bilinear interpolation of the fine $64 \times 64$ PIL mask to $4 \times 4$ smears the polarity inversion line into an indiscriminate blob.
  - Mask extraction threshold ($100\text{ G}$) and kernel size ($5\text{ px}$) are fixed and not tuned to active region scale.

### 7. Feature Fusion Architecture
- Concat: `torch.cat([seq_feat, sharp_feat], dim=1)` produces a 160-dimensional vector.
- Head: Single `nn.Linear(160, 1)`.
- **Weakness**: Lacks an MLP interaction layer. Visual embeddings and magnetic scalars are combined purely through a linear projection, preventing non-linear cross-modal interaction.

### 8. Loss Function
- `BCEWithLogitsLoss(pos_weight=pos_weight)` where `pos_weight = N_neg / N_pos` (15.89 on train).
- Conforms to PRD 4.4.
- Causes uncalibrated model probabilities to shift upwards, requiring systematic decision threshold optimization.

### 9. Training Pipeline (`flare/train.py`)
- **Optimizer**: Adam ($\text{lr} = 0.0003$). No weight decay, no learning rate schedule.
- **Model Checkpointing**: Checkpoints are saved based on minimum validation loss (`val_loss`). In imbalanced regimes with weighted BCE, minimum validation loss does not necessarily coincide with optimal True Skill Statistic (TSS).
- **Reproducibility**: RNG seeds are properly set across Python, NumPy, PyTorch, CUDA, and DataLoader workers.

### 10. Validation & Testing Pipeline (`flare/train.py`)
- **Threshold Optimization**: 91-point linear search on validation set (`[0.05, 0.95]`) to maximize validation TSS. The resulting threshold is frozen and saved to `threshold.json`.
- **Test Evaluation**: Frozen threshold is loaded and applied to test predictions. Metrics saved to `metrics.json`.
- **Weakness**: `find_optimal_threshold` picks the lowest threshold on ties (`> best_tss`), increasing false alarms in ambiguous prediction regimes.

### 11. Metric Calculations (`flare/metrics.py`)
- **Strict Compliance**: Recall, Precision, FAR ratio, FAR rate, TSS, and HSS are mathematically correct.
- `far_ratio` and `far_rate` are properly distinguished.
- Passes all unit tests in `tests/test_metrics.py`.

### 12. Existing Checkpoints (`runs/`)
- 18 trained checkpoints exist across 6 configurations:
  - `A_24h` (seeds 0, 1, 2)
  - `B_24h` (seeds 0, 1, 2)
  - `C_24h` (seeds 0, 1, 2)
  - `D_24h` (seeds 0, 1, 2)
  - `D_48h` (seeds 0, 1, 2)
  - `D_72h` (seeds 0, 1, 2)
- **Deficiency**: Only 3 seeds were run per configuration, failing the 5-seed requirement (`seeds: [0, 1, 2, 3, 4]`) specified in PRD 4.4 and AGENTS.md.

### 13. Graph & Report Generation Scripts
- `scripts/generate_paper_figures.py`:
  - **CRITICAL VIOLATION**: Hardcodes Table III metric numbers (`tss_mean = [0.594, 0.512, ...]`) instead of reading `results/summary.csv`.
- `generate_updated_docx.py` and `generate_verification_docx.py`:
  - Hardcodes empirical values in Word generation routines rather than using a single source of truth.

---

## 3. Analysis of Existing Results & Research Questions

The current numbers stored in `results/summary.csv` are summarized below:

| Variant | Window | Seeds | Recall | Precision | FAR Ratio | FAR Rate | TSS | HSS |
|---|---|---|---|---|---|---|---|---|
| **A (Static CNN)** | 24h | 3 | $0.705 \pm 0.044$ | $0.210 \pm 0.064$ | $0.790 \pm 0.064$ | $0.111 \pm 0.061$ | $\mathbf{0.594 \pm 0.017}$ | $\mathbf{0.278 \pm 0.085}$ |
| **B (CNN-BiLSTM)** | 24h | 3 | $0.791 \pm 0.000$ | $0.090 \pm 0.002$ | $0.910 \pm 0.002$ | $0.279 \pm 0.008$ | $0.512 \pm 0.008$ | $0.107 \pm 0.004$ |
| **C (B + SHARP)** | 24h | 3 | $0.783 \pm 0.011$ | $0.090 \pm 0.001$ | $0.910 \pm 0.001$ | $0.274 \pm 0.007$ | $0.509 \pm 0.004$ | $0.108 \pm 0.001$ |
| **D (C + PIL Attn)** | 24h | 3 | $0.791 \pm 0.000$ | $0.091 \pm 0.001$ | $0.909 \pm 0.001$ | $0.273 \pm 0.003$ | $0.518 \pm 0.003$ | $0.110 \pm 0.001$ |
| **E_48 (Variant D)** | 48h | 3 | $0.598 \pm 0.055$ | $0.334 \pm 0.050$ | $0.666 \pm 0.050$ | $0.047 \pm 0.016$ | $0.551 \pm 0.039$ | $0.395 \pm 0.035$ |
| **E_72 (Variant D)** | 72h | 3 | $0.600 \pm 0.000$ | $0.425 \pm 0.085$ | $0.575 \pm 0.085$ | $0.033 \pm 0.013$ | $0.567 \pm 0.013$ | $\mathbf{0.470 \pm 0.067}$ |

### Scientific Findings:
1. **RQ1 (Single-Frame CNN vs. BiLSTM)**: The single-frame CNN (Variant A) achieves a significantly higher TSS ($0.594$ vs. $0.512$) and HSS ($0.278$ vs. $0.107$), with less than half the false alarm rate ($0.111$ vs. $0.279$). This occurs because:
   - The BiLSTM backward state bug cripples backward sequence representation.
   - 4 frames (24h at 6h cadence) offer minimal temporal advantage while adding parameter complexity.
2. **RQ2 & RQ3 (SHARP Fusion & PIL Attention)**: Adding SHARP (Variant C) and PIL attention (Variant D) marginally improves TSS from $0.512$ to $0.518$ and reduces seed-to-seed variance ($\pm 0.003$), but does not overcome the baseline deficit at 24h.
3. **RQ4 (Window Length Effect)**: Extending history to 72h reduces false alarms by $88\%$ and raises HSS to $0.470$. However, this is partially influenced by **test set shrinkage**: the 72h test set contains only 691 sequences compared to 1,283 in the 24h test set, selecting for longer-lived, mature active regions.

---

## 4. Critical Problems Ranked by Severity

### Priority 1: Critical (Must Fix to Ensure Valid Code & Science)
1. **PyTorch BiLSTM Slicing Bug (`flare/models.py:164`)**:
   - `seq_feat = lstm_out[:, -1, :]` extracts forward final state and backward initial state.
   - *Fix*: Concatenate `lstm_out[:, -1, :hidden_dim]` with `lstm_out[:, 0, hidden_dim:]` or use `torch.cat([h_n[0], h_n[1]], dim=-1)`.
2. **Processed Dataset Directory Collision (`flare/data.py` & `flare/train.py`)**:
   - Saving splits to `data/processed/train.json` causes different window builds to overwrite each other.
   - *Fix*: Structure processed directories by window length: `data/processed/{window_hours}h/train.json`.
3. **Synthetic Image Data Claimed as Real SDO/HMI (`scripts/fetch_real_jsoc_dataset.py`)**:
   - The images on disk are 2D Gaussian dipoles rather than true SDO/HMI cutouts.
   - *Fix*: Clarify dataset limitations honestly in the paper or integrate real JSOC FITS cutout retrieval.

### Priority 2: High (Compliance & Scientific Integrity)
4. **Hardcoded Metric Figures in Plotting/Reporting Scripts (`scripts/generate_paper_figures.py`)**:
   - Violates Golden Rule #1 ("Never fabricate results. Numbers come only from `eval` and `report`").
   - *Fix*: Modify `generate_paper_figures.py` to parse `results/summary.csv` dynamically.
5. **Incomplete Seed Runs (3 seeds instead of 5)**:
   - PRD 4.4 and AGENTS.md require 5 seeds (`[0, 1, 2, 3, 4]`).
   - *Fix*: Expand benchmark execution to all 5 seeds.
6. **Sample Selection Inconsistency Across Window Lengths (RQ4)**:
   - Comparing 24h (1,283 test samples) to 72h (691 test samples) conflates window length effects with active region longevity.
   - *Fix*: Add an evaluation of all variants on the common 72h test subset to provide an apples-to-apples comparison alongside the full split.

### Priority 3: Medium (Architectural & Performance Improvements)
7. **Sub-optimal Spatial Resolution for PIL Attention (`flare/models.py`)**:
   - PIL attention at Block 4 ($4 \times 4$) loses fine polarity inversion lines.
   - *Fix*: Apply PIL attention at Block 2 ($16 \times 16$) or Block 3 ($8 \times 8$).
8. **Checkpoint Selection on Loss Rather Than Validation Skill Score**:
   - Saving checkpoints on `val_loss` (weighted BCE) does not optimize for maximum TSS.
   - *Fix*: Save best checkpoint based on validation TSS or track both.
9. **Synchronous Online PIL Mask Extraction Bottleneck**:
   - Extracting PIL masks via SciPy inside `__getitem__` slows down training epochs.
   - *Fix*: Cache or precompute PIL masks during `flare build`.

---

## 5. Recommended Improvement Plan

```mermaid
flowchart TD
    A["Phase 1: Architecture & Bug Fixes<br>(BiLSTM Slicing, Directory Partitioning)"] --> B["Phase 2: Precomputation & Attention Refinement<br>(PIL Attention Placement, Mask Precomputation)"]
    B --> C["Phase 3: Automated Execution<br>(5 Seeds across A, B, C, D, E_48, E_72)"]
    C --> D["Phase 4: Dynamic Reporting & Paper Sync<br>(Parse summary.csv dynamically, Honest Reporting)"]
```

1. **Step 1: Fix BiLSTM Slicing**: Update `flare/models.py` to correctly extract the bidirectional sequence representations.
2. **Step 2: Partition Processed Datasets**: Update `build_dataset`, `train_run`, and `eval_run` to store and load from `data/processed/{window_hours}h/`.
3. **Step 3: Refine PIL Attention Resolution**: Move PIL attention to Block 2 or Block 3 in `FrameCNN` to retain topological polarity boundaries.
4. **Step 4: Dynamic Figure Generation**: Refactor `scripts/generate_paper_figures.py` to read `results/summary.csv` directly.
5. **Step 5: Full 5-Seed Execution**: Re-run all 6 configurations across seeds 0–4.
6. **Step 6: Common-Subset Evaluation**: Evaluate Variants A–D on the 72h-filtered test set to cleanly answer RQ4 without sample shrinkage bias.

---

## 6. File Modification Manifest

### Files That Need Modification:
1. `flare/models.py`: Fix BiLSTM bidirectional slicing; reposition PIL attention layer; add fusion MLP head.
2. `flare/data.py`: Partition processed dataset directories by window length (`data/processed/{window}h/`).
3. `flare/train.py`: Update `train_run` and `eval_run` to reference window-specific processed data directories; optionally save checkpoints on validation TSS.
4. `scripts/run_all_experiments.py`: Update to execute 5 seeds (`[0, 1, 2, 3, 4]`).
5. `scripts/generate_paper_figures.py`: Replace hardcoded metric arrays with dynamic CSV parsing from `results/summary.csv`.
6. `tests/test_windows.py` / new `tests/test_models.py`: Add unit tests for BiLSTM bidirectional state extraction and model output dimensions.

### Files That Must Remain Unchanged:
1. `flare/metrics.py`: The Table II metric definitions are mathematically sound and tested.
2. `tests/test_metrics.py`: Authoritative reference for hand-computed metric verification.
3. `tests/test_leakage.py`: Core guard against AR and temporal leakage.
4. `configs/*.yaml`: Keep hyperparameters, learning rate, loss, batch size, and seed list fixed to preserve controlled ablation conditions.
5. `AGENTS.md` & `PRD.md`: Source of truth for scope and rules.
