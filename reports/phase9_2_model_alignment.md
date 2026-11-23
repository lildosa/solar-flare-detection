# Phase 9.2 Verification Report: Pre-Training Model and Ingestion Alignments

**Project:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository:** `/home/lildosa/Project/Miniproject`  
**Date:** 2026-11-19  
**Status:** COMPLETE (60/60 tests passing)

---

## 1. Executive Summary

In accordance with explicit user instructions, two targeted pre-training model alignments were implemented to rectify the scientific defects identified during the Phase 9.1 independent pre-training audit:

1. **BiLSTM Terminal-State Extraction Alignment (`flare/models.py`):**
   Replaced the naive `lstm_out[:, -1, :]` indexing (which paired the final forward state with the initial backward state) with the proper concatenation of the terminal forward hidden state ($\vec{h}_{T-1}$) and terminal backward hidden state ($\overleftarrow{h}_0$). Output tensor shape and classifier dimensions remain strictly identical (`(B, 128)`).
2. **Real-HMI Ingestion Alignment (`flare/data.py`):**
   Decoupled the dataset image loader from `self.raw_dir / f_row["image_path"]` and synthetic image fallbacks. The dataset now exclusively ingests verified real SDO/HMI $B_r$ physical field arrays (`real_ar_{ar_id}_{t_clean}_Br.npy`) and corresponding validity masks (`real_ar_{ar_id}_{t_clean}_validmask.npy`) from `data/processed/real_hmi/`. Missing files now strictly raise `FileNotFoundError`, and mismatched observation identities raise `ValueError`. Zero fallback to synthetic dipoles or zero-filled arrays is permitted.

A dedicated regression test suite (`tests/test_phase9_2_model_alignment.py`) comprising 10 tests was developed and executed alongside the full repository test suite. All **60 tests passed**.

Phase 10 model training remains **HALTED** pending explicit user approval.

---

## 2. Modified Source Code

### 2.1. BiLSTM Terminal State Extraction — `flare/models.py`

#### Changes:
1. `SolarFlarePredictor.__init__`: Explicitly registered `self.lstm_hidden_dim = lstm_hidden_dim` as an instance attribute.
2. `SolarFlarePredictor.forward`: Replaced final time-step slicing with directional terminal-state slicing and concatenation.

```python
# Before (Defective):
lstm_out, _ = self.bilstm(frame_feats)          # (B, T, 2 * hidden_dim)
seq_feat = lstm_out[:, -1, :]                  # (B, 2 * hidden_dim) - backward state was at step T-1!

# After (Corrected):
lstm_out, _ = self.bilstm(frame_feats)          # (B, T, 2 * hidden_dim)
forward_terminal = lstm_out[:, -1, :self.lstm_hidden_dim]   # h_forward at t=T-1
backward_terminal = lstm_out[:, 0, self.lstm_hidden_dim:]   # h_backward at t=0
seq_feat = torch.cat(
    [forward_terminal, backward_terminal],
    dim=1,
)                                              # (B, 2 * hidden_dim) = (B, 128)
```

### 2.2. Real-HMI Ingestion and Synthetic Exclusion — `flare/data.py`

#### Changes:
1. `SolarFlareDataset.__init__`: Added `proc_dir: Union[str, Path] = "data/processed/real_hmi"` and `manifest_path: Optional[Union[str, Path]] = "reports/phase8_acquisition_manifest.csv"`. Parses the observation manifest into a fast verification set `self.manifest_keys = {(harpnum, timestamp)}`.
2. `SolarFlareDataset.__getitem__`:
   - Validates observation identity `(int(ar_id), ft)` against manifest keys, raising `ValueError` on any mismatch.
   - Resolves $B_r$ path as `self.proc_dir / f"real_ar_{ar_id}_{t_clean}_Br.npy"`.
   - Replaced silent fallback (`img = np.zeros(...)` or synthetic path loading) with `raise FileNotFoundError` if the real file is absent.
   - Enforces $(64, 64)$ dimensions.
   - Preserves standard physical field scaling: `img_norm = np.clip(img / 1000.0, -2.0, 2.0).astype(np.float32)` applied exactly once.
   - In two-channel mode (`use_two_channel=True`), strictly resolves `self.proc_dir / f"real_ar_{ar_id}_{t_clean}_validmask.npy"`, raising `FileNotFoundError` if absent.

---

## 3. Regression Test Coverage (`tests/test_phase9_2_model_alignment.py`)

All 10 required behaviors are covered by independent unit and integration tests:

| Test ID | Test Name | Target Behavior | Result |
|---|---|---|---|
| 1 | `test_1_bilstm_terminal_directional_states` | Verifies `seq_feat` is composed of $\vec{h}_{T-1}$ and $\overleftarrow{h}_0$, distinct from intermediate states | **PASSED** |
| 2 | `test_2_bilstm_output_dimension_unchanged` | Verifies output logits remain shape `(B,)` across variants B and C | **PASSED** |
| 3 | `test_3_gradient_propagation_both_directions` | Verifies non-zero loss gradients at frame 0 (backward pass) and frame $T-1$ (forward pass) | **PASSED** |
| 4 | `test_4_dataset_loads_intended_real_hmi_br` | Verifies loaded tensor values match real $B_r$ arrays scaled by $1/1000$ | **PASSED** |
| 5 | `test_5_dataset_raises_filenotfound_for_missing_real_hmi` | Verifies `FileNotFoundError` on non-existent frame timestamps | **PASSED** |
| 6 | `test_6_dataset_rejects_mismatched_observation_identity` | Verifies `ValueError` when an AR/timestamp does not match manifest | **PASSED** |
| 7 | `test_7_dataset_never_loads_synthetic_images` | Verifies synthetic dipole files in `data/raw/images/` are never loaded | **PASSED** |
| 8 | `test_8_scaling_applied_exactly_once` | Verifies scaling is applied exactly once and not compounded | **PASSED** |
| 9 | `test_9_validity_masks_aligned_in_two_channel_mode` | Verifies validity masks are loaded directly from `real_hmi` and match channel 1 | **PASSED** |
| 10 | `test_10_sequence_labels_and_metadata_unchanged` | Verifies train/val/test sequence json structures, labels, and windows are preserved | **PASSED** |

---

## 4. Test Suite Execution Results

Full test suite execution (`.venv/bin/pytest -v`):
- Total tests collected: 60
- Passed: 60
- Failed: 0
- Warnings: 1 (known benign Astropy header size padding test in `test_download_integrity.py`)
- Total test files: 8
  - `tests/test_download_integrity.py` (7 tests)
  - `tests/test_hmi_real_data.py` (11 tests)
  - `tests/test_leakage.py` (4 tests)
  - `tests/test_metrics.py` (4 tests)
  - `tests/test_phase7_1_corrections.py` (8 tests)
  - `tests/test_phase8_acquisition.py` (6 tests)
  - `tests/test_phase9_sequences.py` (8 tests)
  - `tests/test_phase9_2_model_alignment.py` (10 tests)
  - `tests/test_windows.py` (2 tests)

---

## 5. Scope Boundary and Status

- **Model Training:** Halted. No models have been trained.
- **Phase 10:** Halted. Pending user review and authorization.
- **Data Integrity:** Raw FITS, processed arrays, split manifests, and GOES catalogs remain untouched.
