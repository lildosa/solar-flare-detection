# Phase 13: Repository Benchmark Audit Report

**Project:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository:** `/home/lildosa/Project/Miniproject`  
**Date:** 2026-11-23  
**Audit Purpose:** Comprehensive inventory of all model artifacts, code modules, configuration files, frozen thresholds, and evaluation datasets required to benchmark inference on Google Colab (CPU and GPU).

---

## 1. Executive Summary

An exhaustive, read-only audit of the repository was conducted to identify all components necessary for Google Colab inference benchmarking. Exactly **30 trained PyTorch checkpoints** (`model.pt`) were identified across six architectural configurations (`A_24h`, `B_24h`, `C_24h`, `D_24h`, `D_48h`, `D_72h`), each with five random initialization seeds (0–4). All checkpoints are stored as standard PyTorch `state_dict` objects (~1.0 MB to ~1.4 MB each).

No alternative checkpoint formats (`.ckpt`, `.pth`, `.safetensors`) exist in the repository; all model weights are exclusively saved in `.pt` format. All frozen validation thresholds are preserved in `runs/{config}/seed{0..4}/threshold.json`.

---

## 2. Component Inventory Table

| Component | File Path | Purpose | Required for Colab | Status in Repo |
|:---|:---|:---|:---:|:---:|
| **Model Architectures** | `flare/models.py` | Defines `SolarFlarePredictor`, `FrameCNN`, `PILSpatialAttention`, `ConvBlock` | **Yes** | **Present** (358,849 max params) |
| **Model Weights (Checkpoints)** | `runs/{config}/seed{0..4}/model.pt` | Trained PyTorch state dicts (30 runs across 6 configs) | **Yes** | **Present** (30 files, 1.0–1.4 MB each) |
| **Alternative Formats** | N/A (`.ckpt`, `.pth`, `.safetensors`) | Alternative serialized checkpoint representations | No | **None Found** (Exclusively `.pt`) |
| **Frozen Decision Thresholds** | `runs/{config}/seed{0..4}/threshold.json` | Validation-optimized frozen decision thresholds | **Yes** | **Present** (30 files) |
| **Model Configurations** | `configs/{A,B,C,D,D_48h,D_72h}.yaml` | YAML configuration definitions per variant | **Yes** | **Present** (6 files) |
| **Dataset & Slicing Logic** | `flare/data.py` | `SolarFlareDataset`, sequence extraction, SHARP scaling | **Yes** | **Present** (Full data pipeline) |
| **PIL Mask Extraction** | `flare/pil.py` | Morphological PIL mask generation from $B_r$ (±150G) | **Yes** (Variants D) | **Present** (`extract_pil_mask_numpy`) |
| **Evaluation Metrics** | `flare/metrics.py` | Canonical Table II formulas: TSS, HSS, FPR, FAR, PR-AUC | **Yes** | **Present** (AGENTS.md canonical) |
| **Evaluation & Runner Script** | `flare/train.py` | `evaluate_run()`, inference loop, checkpoint loading | **Yes** (Reference) | **Present** |
| **Test Manifest (Full 24h)** | `data/processed/test_24h.json` | 1,107 eligible 24h test sample anchors (35 flares) | Optional | **Present** (258 KB) |
| **Test Manifest (Common Anchor)**| `data/processed/test_common_691.json` | 691 identical test anchors evaluated across all 6 models | **Yes** (Recommended) | **Present** (343 KB) |
| **Physical SHARP Features** | `data/raw/sharp_frames.csv` | 18 physical summary parameters for all frames | **Yes** (Variants C & D) | **Present** (1.2 MB, 3,576 records) |
| **Real Magnetograms ($B_r$)** | `data/processed/real_hmi/real_ar_{ar}_{ts}_Br.npy` | Preprocessed 64×64 Level-1.5 $B_r$ float32 arrays | **Yes** | **Present** (1,263 files for test set, 19.9 MB) |
| **Project Dependencies** | `pyproject.toml` | Declared dependencies and environment specifications | **Yes** | **Present** (Python >=3.10, PyTorch >=2.0) |

---

## 3. Discovered Trained Checkpoints Inventory

All 30 checkpoints in `runs/` were audited for file presence, non-zero file size, and loading validity:

| Configuration ID | Architecture Variant | History ($T$) | Input Modalities | Parameters | Seeds Available | File Size (per seed) |
|:---|:---:|:---:|:---|:---:|:---:|:---:|
| **A_24h** | Single-Frame CNN | 1 frame ($t$) | $B_r$ magnetogram | 257,601 | 0, 1, 2, 3, 4 | ~1,018 KB |
| **B_24h** | CNN-BiLSTM | 4 frames (24h) | $B_r$ sequence | 356,929 | 0, 1, 2, 3, 4 | ~1,408 KB |
| **C_24h** | CNN-BiLSTM + SHARP | 4 frames (24h) | $B_r$ sequence + 18 SHARP | 357,569 | 0, 1, 2, 3, 4 | ~1,411 KB |
| **D_24h** | CNN-BiLSTM + SHARP + PIL | 4 frames (24h) | $B_r$ seq + 18 SHARP + PIL | 358,849 | 0, 1, 2, 3, 4 | ~1,416 KB |
| **D_48h** | CNN-BiLSTM + SHARP + PIL | 8 frames (48h) | $B_r$ seq + 18 SHARP + PIL | 358,849 | 0, 1, 2, 3, 4 | ~1,416 KB |
| **D_72h** | CNN-BiLSTM + SHARP + PIL | 12 frames (72h) | $B_r$ seq + 18 SHARP + PIL | 358,849 | 0, 1, 2, 3, 4 | ~1,416 KB |

*Total Checkpoint Footprint:* Exactly 30 `.pt` files totaling 40.5 MB on disk.

---

## 4. Frozen Prediction Thresholds Inventory

Each run directory contains a `threshold.json` storing the decision threshold $\tau^*$ optimized strictly on the validation set to maximize validation TSS:

| Config | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|:---|:---:|:---:|:---:|:---:|:---:|
| **A_24h** | 0.2700 | 0.2900 | 0.0500 | 0.1000 | 0.5800 |
| **B_24h** | 0.0900 | 0.2500 | 0.3000 | 0.6000 | 0.9200 |
| **C_24h** | 0.4800 | 0.3400 | 0.4200 | 0.8200 | 0.8000 |
| **D_24h** | 0.4700 | 0.0600 | 0.8700 | 0.2700 | 0.8200 |
| **D_48h** | 0.2900 | 0.1900 | 0.3400 | 0.3400 | 0.7600 |
| **D_72h** | 0.2200 | 0.6000 | 0.3600 | 0.3400 | 0.3800 |

*Integrity Check:* These thresholds are frozen and must never be re-tuned on the test set during benchmarking.

---

## 5. Inference Input Requirements by Configuration

| Configuration | Tensor Inputs to `forward()` | Input Tensor Shapes | Notes |
|:---|:---|:---|:---|
| **A_24h** | `images` | `(B, 1, 1, 64, 64)` or `(B, T, 1, 64, 64)` | Slices latest frame `images[:, -1]` internally |
| **B_24h** | `images` | `(B, 4, 1, 64, 64)` | Full sequence encoded by CNN + BiLSTM |
| **C_24h** | `images`, `sharp` | `images`: `(B, 4, 1, 64, 64)`<br>`sharp`: `(B, 18)` | Standardized SHARP parameter vector |
| **D_24h** | `images`, `sharp`, `pil` | `images`: `(B, 4, 1, 64, 64)`<br>`sharp`: `(B, 18)`<br>`pil`: `(B, 4, 1, 64, 64)` | PIL spatial attention mask prior |
| **D_48h** | `images`, `sharp`, `pil` | `images`: `(B, 8, 1, 64, 64)`<br>`sharp`: `(B, 18)`<br>`pil`: `(B, 8, 1, 64, 64)` | 8 frames (48 hours history) |
| **D_72h** | `images`, `sharp`, `pil` | `images`: `(B, 12, 1, 64, 64)`<br>`sharp`: `(B, 18)`<br>`pil`: `(B, 12, 1, 64, 64)` | 12 frames (72 hours history) |

---

## 6. Colab Transfer Package Footprint Analysis

To run Colab benchmarking without transferring unnecessary data:
- **Raw FITS files (`data/raw/hmi/`):** 7.2 GB $\to$ **NOT REQUIRED** for benchmarking (omitted).
- **All Processed arrays (`data/processed/real_hmi/`):** 410 MB $\to$ **NOT REQUIRED**.
- **Minimal Test Set arrays:** Exactly 1,263 $B_r$ `.npy` files referenced by `test_common_691.json` $\to$ **19.9 MB**.
- **SHARP Parameter Table:** `data/raw/sharp_frames.csv` $\to$ **1.2 MB**.
- **Checkpoints (Primary Seed 0 for 6 configs):** 6 `.pt` files $\to$ **8.5 MB** (or all 30 seeds = 40.5 MB).
- **Source code (`flare/`):** **64 KB**.
- **Configs & Thresholds:** **12 KB**.

**Total Minimal Transfer Package Size:** **~29.7 MB** (can be archived into a single `.zip` file for instant Google Drive upload).
