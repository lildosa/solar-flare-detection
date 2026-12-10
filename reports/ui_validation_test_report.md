# UI Validation Test Report & Model Verification Benchmark

**Audit Date:** 2026-11-24  
**Project:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Primary Test Target:** Active Region HARP 3681 at `2014-01-26 00:00:00.000 UTC` (Manifest Index 675)

---

## 1. Focal Observation Verification: D_24h (Seed 3 vs. Seed 0)

| Telemetry Property | Verified Direct PyTorch Value (Seed 3) | Pre-Fix Buggy UI Value (Seed 0) | Status |
|---|---|---|---|
| **Active Region (HARPNUM)** | **HARP 3681** | HARP 3681 | **VERIFIED** |
| **Observation Timestamp ($t$)** | **2014-01-26 00:00:00.000 UTC** | 2014-01-26 00:00:00.000 UTC | **VERIFIED** |
| **Model Architecture** | **Variant D (CNN-BiLSTM + SHARP + PIL)** | Variant D | **VERIFIED** |
| **Loaded Checkpoint Path** | `runs/D_24h/seed3/model.pt` | `runs/D_24h/seed0/model.pt` | **RESOLVED** (Seed bound) |
| **Frozen Decision Threshold** | **0.2700** | 0.4700 | **RESOLVED** (Tuned on Val Seed 3) |
| **Direct PyTorch Sigmoid Prob** | **0.3319%** ($p = 0.003319$) | 2.2928% ($p = 0.022928$) | **RESOLVED** (Matches Seed 3) |
| **Binary Classification** | **NEGATIVE (QUIET)** ($p < 0.2700$) | NEGATIVE (QUIET) ($p < 0.4700$) | **VERIFIED** |
| **NOAA GOES Ground Truth** | **0 (No M/X Flare in $t + 24\text{h}$)** | 0 (No M/X Flare) | **VERIFIED** |
| **Evaluation Category** | **TN (True Negative)** | TN (True Negative) | **VERIFIED** |
| **Photospheric Validity Mask** | **100.00%** (4,096 / 4,096 valid) | 100.00% | **VERIFIED** (Disk-center active region) |
| **Algorithmic PIL Mask Pos Pixels** | **0 / 4,096** (Empty Mask) | 0 / 4,096 (Rendered Black) | **RESOLVED** (Explicit label added) |
| **SHARP Raw USFLUX** | **0.0000 Mx** (Decayed/Unipolar) | 0.0000 | **RESOLVED** (Raw + Normalized shown) |
| **Standardized SHARP Input Tensor**| `[-0.5320, -2.9141, -3.0530, ...]` | Hidden | **RESOLVED** (Inspected in Details) |
| **Model-Only Forward Latency** | **4.93 ms** (CPU) | 33.86 ms (End-to-End CPU) | **VERIFIED** (Decomposed) |

---

## 2. Multi-Model Verification Across All 6 Architectural Variants

The table below confirms the actual PyTorch inference output for Active Region HARP 3681 (`2014-01-26 00:00:00`) across all model configurations for both Seed 0 and Seed 3:

| Architecture | Seed | Frozen Threshold | Sigmoid Probability | Binary Decision | GOES Ground Truth | Category | Model Forward Latency |
|---|---|---|---|---|---|---|---|
| **A_24h** | 0 | 0.2700 | 0.4418% | NEGATIVE | 0 (Quiet) | **TN** | 7.23 ms |
| **A_24h** | 3 | 0.1000 | 0.1936% | NEGATIVE | 0 (Quiet) | **TN** | 1.40 ms |
| **B_24h** | 0 | 0.0900 | 1.5645% | NEGATIVE | 0 (Quiet) | **TN** | 7.53 ms |
| **B_24h** | 3 | 0.6000 | 0.7321% | NEGATIVE | 0 (Quiet) | **TN** | 4.55 ms |
| **C_24h** | 0 | 0.4800 | 0.9876% | NEGATIVE | 0 (Quiet) | **TN** | 4.32 ms |
| **C_24h** | 3 | 0.8200 | 0.7721% | NEGATIVE | 0 (Quiet) | **TN** | 4.38 ms |
| **D_24h** | 0 | 0.4700 | 2.2928% | NEGATIVE | 0 (Quiet) | **TN** | 6.54 ms |
| **D_24h** | 3 | 0.2700 | **0.3319%** | NEGATIVE | 0 (Quiet) | **TN** | 4.93 ms |
| **D_48h** | 0 | 0.2900 | 0.6468% | NEGATIVE | 0 (Quiet) | **TN** | 23.28 ms |
| **D_48h** | 3 | 0.3400 | 0.4424% | NEGATIVE | 0 (Quiet) | **TN** | 7.79 ms |
| **D_72h** | 0 | 0.2200 | 2.4677% | NEGATIVE | 0 (Quiet) | **TN** | 13.08 ms |
| **D_72h** | 3 | 0.3400 | 28.5503% | NEGATIVE | 0 (Quiet) | **TN** | 24.27 ms |

---

## 3. Discrepancy Status & Resolution

1. **Seed Hardcoding Defect:** Fixed. `observation_panel.py` returns `seed_choice`, and `streamlit_app.py` passes `seed=selected_seed` to `load_model_checkpoint()`. When Seed 3 is selected, Seed 3's checkpoint and Seed 3's threshold ($0.2700$) are loaded.
2. **Ambiguous Empty PIL Mask:** Fixed. When a quiet or unipolar active region contains zero positive PIL pixels, the interface displays **`NO HIGH-GRADIENT PIL DETECTED (EMPTY MASK)`** with explanation.
3. **SHARP Raw vs. Normalized Telemetry:** Fixed. The expandable technical details drawer displays both raw JSOC values and standardized PyTorch tensors, with explicit provenance notes.
4. **Latency Measurement:** Fixed. Inference timing is measured using high-precision wall-clock counters (`time.perf_counter()`), separating input preprocessing from PyTorch model forward-pass execution.
