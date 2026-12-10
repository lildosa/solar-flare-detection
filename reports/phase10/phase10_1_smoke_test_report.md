# Phase 10.1 Smoke Test Execution Report

**Project:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository:** `/home/lildosa/Project/Miniproject`  
**Date:** 2026-11-19  
**Execution Status:** **SUCCESSFUL**  
**Campaign Status:** **STOPPED** (Awaiting explicit user approval before launching Phase 10.2 / 10.3)

---

## 1. Executive Summary

In strict compliance with the Phase 10 authorization constraints, the **Phase 10.1 Smoke Test** was executed for exactly **one epoch** on the full 72-hour architecture (Variant D: CNN + PIL Spatial Attention + BiLSTM + SHARP Fusion) using random seed 0.

The complete training and validation lifecycle was verified end-to-end on genuine SDO/HMI Level-1.5 data. **Zero test-set evaluation was performed**, ensuring complete isolation of test observations.

---

## 2. Execution Parameters and Configuration

| Parameter | Value | Provenance / Rule |
|---|---|---|
| **Experiment Identifier** | `D_72h` | Standardized architecture/window tag |
| **Model Variant** | Variant D | Full hybrid model (CNN + PIL Attention + BiLSTM + SHARP Fusion) |
| **History Window** | 72 hours | 12 frames at 6-hour cadence ending at anchor timestamp $t$ |
| **Random Seed** | 0 | Full Python, NumPy, PyTorch CPU/worker determinism |
| **Epochs** | 1 | Smoke test boundary constraint |
| **Batch Size** | 32 | Configured in `configs/D_72h.yaml` |
| **Optimizer** | Adam (`lr = 0.0003`) | Fixed hyperparameter |
| **Compute Device** | CPU (`x86_64`, Intel Core i5-1335U) | System hardware |
| **Training Samples** | 437 | 37 positive, 400 negative |
| **Validation Samples** | 710 | 34 positive, 676 negative |
| **Loss Function** | Weighted BCE | `pos_weight = 400 / 37 = 10.8108` (training set only) |

---

## 3. End-to-End Lifecycle Verification

### 3.1. Forward & Backward Pass Verification
- **Batches Processed:** 14 training batches of shape $(B, 12, 1, 64, 64)$ for images, $(B, 12, 1, 64, 64)$ for PIL masks, and $(B, 18)$ for SHARP parameters.
- **Training Loss:** Epoch 1 finished with a training loss of **$1.0310$**.
- **Gradient Backpropagation:** Gradients successfully propagated backward through the classification head, SHARP linear projection, BiLSTM forward and backward directional branches, PIL spatial attention module, and all 4 convolutional blocks.

### 3.2. Validation & Checkpoint Saving
- **Validation Evaluation:** Evaluated on 23 validation batches (710 observations). Validation loss reached **$0.8738$**.
- **Model Checkpoint:** Successfully written to [`runs/D_72h/seed0/model.pt`](file:///home/lildosa/Project/Miniproject/runs/D_72h/seed0/model.pt) ($1,450,363$ bytes).

### 3.3. Decision Threshold Optimization
- **Validation TSS Search:** Evaluated over 91 candidate thresholds in $[0.05, 0.95]$ on validation probabilities.
- **Optimal Threshold:** **$0.4300$** achieved a validation TSS of **$0.6498$**.
- **Frozen Threshold File:** Successfully written to [`runs/D_72h/seed0/threshold.json`](file:///home/lildosa/Project/Miniproject/runs/D_72h/seed0/threshold.json).

### 3.4. Scientific Isolation of Test Set
- **Test-Set Evaluation Status:** **NOT PERFORMED**. No test data was loaded, evaluated, or touched. Test metrics were not computed, preserving complete test isolation.

---

## 4. Run Provenance and Artifact Log

- Execution command: `.venv/bin/python -m flare train --config configs/D_72h.yaml --seed 0 --epochs 1`
- Log output:
  ```text
  2026-11-19 21:25:44,811 [INFO] Starting training run: experiment=D_72h, variant=D, window=72h, seed=0, epochs=1
  2026-11-19 21:25:49,841 [INFO] Using device: cpu
  2026-11-19 21:25:49,841 [INFO] Train samples: 437 (pos: 37, neg: 400). pos_weight: 10.8108
  2026-11-19 21:27:11,836 [INFO] Epoch 01/01 | Train Loss: 1.0310 | Val Loss: 0.8738
  2026-11-19 21:27:48,184 [INFO] Optimal validation threshold: 0.4300 (Val TSS: 0.6498)
  Training completed. Outputs saved to: runs/D_72h/seed0
  ```
- Wall-clock runtime: 2 minutes 4 seconds.
- Memory consumption: Peak RAM $< 1.2$ GB.

---

## 5. Clean Provenance Recommendation for Full Campaign

Prior to launching the remaining 29 runs of Phase 10.2 and Phase 10.3:
- Existing legacy directories in `runs/` (created on November 3 with synthetic data) should be moved to `backups/runs_pre_phase10_synthetic/`.
- This guarantees that all generated checkpoints and metrics in `runs/` originate exclusively from genuine Phase 10 runs on real SDO/HMI Level-1.5 data.

---

## 6. Stop and Gate Confirmation

As mandated by user instructions, execution is **STOPPED**. No further runs have been launched.

Awaiting explicit approval to proceed with Phase 10.2 (Architecture Ablation) and Phase 10.3 (History-Window Comparison).
