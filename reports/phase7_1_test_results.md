# Phase 7.1 — Comprehensive Test Execution Results

**Project Title:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository Directory:** `/home/lildosa/Project/Miniproject`  
**Execution Date:** November 13, 2026  
**Test Runner:** `pytest 9.1.1` under Python 3.11.16  
**Result Summary:** 29 passed in 3.60s (100.0% Success Rate)  

---

## 1. Executive Summary

All 29 unit tests across the entire repository passed cleanly without warnings or failures.
The test suite validates every critical layer of the solar flare prediction pipeline:
- Mathematical metrics and confusion matrices.
- Active region split disjointness and chronological separation (zero data leakage).
- Observation cadence spacing and window history length.
- SDO/HMI FITS readability, header extraction, and data integrity.
- Post-interpolation boundary masking and elimination of off-disk bleed.
- Physical magnetic flux calculations in Maxwells with exact CEA surface area.
- Two-channel CNN input tensor formatting and dataset integration.
- JSOC batch acquisition checkpointing, duplicate prevention, and atomic recovery.

---

## 2. Test Execution Log

```
============================= test session starts ==============================
platform linux -- Python 3.11.16, pytest-9.1.1, pluggy-1.6.0 -- /home/lildosa/Project/Miniproject/.venv/bin/python
cachedir: .pytest_cache
rootdir: /home/lildosa/Project/Miniproject
configfile: pyproject.toml
testpaths: tests
plugins: platformdirs-4.14.3, cov-7.1.0, anyio-4.15.1
collected 29 items

tests/test_hmi_real_data.py::test_fits_readability PASSED                [  3%]
tests/test_hmi_real_data.py::test_segment_identification PASSED          [  6%]
tests/test_hmi_real_data.py::test_metadata_extraction PASSED             [ 10%]
tests/test_hmi_real_data.py::test_processed_array_dimensions_and_dtypes PASSED [ 13%]
tests/test_hmi_real_data.py::test_validity_mask_preservation_and_separation PASSED [ 17%]
tests/test_hmi_real_data.py::test_preprocessing_reproducibility PASSED   [ 20%]
tests/test_hmi_real_data.py::test_dataset_separation PASSED              [ 24%]
tests/test_hmi_real_data.py::test_provenance_completeness PASSED         [ 27%]
tests/test_hmi_real_data.py::test_physical_flux_in_maxwells_and_conservation PASSED [ 31%]
tests/test_hmi_real_data.py::test_mask_isolation_from_magnetic_flux PASSED [ 34%]
tests/test_hmi_real_data.py::test_post_flare_temporal_causality PASSED   [ 37%]
tests/test_leakage.py::test_leakage_clean_splits PASSED                  [ 41%]
tests/test_leakage.py::test_leakage_ar_overlap PASSED                    [ 44%]
tests/test_leakage.py::test_leakage_chronological_violation PASSED       [ 48%]
tests/test_leakage.py::test_leakage_future_frame PASSED                  [ 51%]
tests/test_metrics.py::test_hand_computed_matrix PASSED                  [ 55%]
tests/test_metrics.py::test_perfect_classifier PASSED                    [ 58%]
tests/test_metrics.py::test_all_negative_predictions PASSED              [ 62%]
tests/test_metrics.py::test_compute_metrics_from_arrays PASSED           [ 65%]
tests/test_phase7_1_corrections.py::test_invalid_boundary_pixels_eliminated PASSED [ 68%]
tests/test_phase7_1_corrections.py::test_physical_flux_unit_labeling_and_cea_area PASSED [ 72%]
tests/test_phase7_1_corrections.py::test_two_channel_tensor_construction PASSED [ 75%]
tests/test_phase7_1_corrections.py::test_two_channel_dataset_integration PASSED [ 79%]
tests/test_phase7_1_corrections.py::test_jsoc_checkpoint_save_and_restore PASSED [ 82%]
tests/test_phase7_1_corrections.py::test_jsoc_checkpoint_duplicate_prevention PASSED [ 86%]
tests/test_phase7_1_corrections.py::test_jsoc_checkpoint_interrupted_recovery PASSED [ 89%]
tests/test_phase7_1_corrections.py::test_jsoc_batch_chunking PASSED      [ 93%]
tests/test_windows.py::test_window_lengths_and_no_future_frames PASSED   [ 96%]
tests/test_windows.py::test_label_assignment PASSED                      [100%]

============================== 29 passed in 3.60s ==============================
```

---

## 3. Breakdown of Phase 7.1 Specific Tests

The test suite in [tests/test_phase7_1_corrections.py](file:///home/lildosa/Project/Miniproject/tests/test_phase7_1_corrections.py) specifically validates the four audit corrections:

| Test Name | Correction Tested | Purpose | Result |
|---|:---:|---|:---:|
| `test_invalid_boundary_pixels_eliminated` | Correction 1 | Verifies that all 2,608 off-disk pixels in HARPNUM 1465 are exactly 0.0, confirming the complete elimination of the 17 boundary bleed pixels. | **PASSED** |
| `test_physical_flux_unit_labeling_and_cea_area` | Correction 2 | Validates that physical flux uses CEA pixel surface area $dA \approx 1.328 \times 10^{15}\text{ cm}^2$, yields values in $10^{21}\text{--}10^{23}\text{ Mx}$, and reports attenuation within $[-5.5\%, -2.0\%]$. | **PASSED** |
| `test_two_channel_tensor_construction` | Correction 3 | Verifies that `build_two_channel_hmi_tensor` produces shape `(2, 64, 64)`, float32, Channel 0 in $[-3.5, +3.5]$, Channel 1 in $\{0.0, 1.0\}$, with correct ordering. | **PASSED** |
| `test_two_channel_dataset_integration` | Correction 3 | Verifies that `SolarFlareDataset` properly switches between single-channel `(seq_len, 1, 64, 64)` and dual-channel `(seq_len, 2, 64, 64)` without breaking existing pipelines. | **PASSED** |
| `test_jsoc_checkpoint_save_and_restore` | Correction 4 | Tests `JSOCBatchDownloader` state serialization, atomic file writing, and clean restoration from JSON checkpoint. | **PASSED** |
| `test_jsoc_checkpoint_duplicate_prevention` | Correction 4 | Tests that records with validated local files are skipped without issuing redundant JSOC network export requests. | **PASSED** |
| `test_jsoc_checkpoint_interrupted_recovery` | Correction 4 | Verifies that corrupt or partial files (size $\le 1\text{ KB}$) trigger re-acquisition rather than false completion. | **PASSED** |
| `test_jsoc_batch_chunking` | Correction 4 | Verifies that large request lists are partitioned into discrete chunks of up to 50 active-region records. | **PASSED** |

---

## 4. Test Suite Quality & Regression Status

- **Total Test Files:** 5 (`test_metrics.py`, `test_leakage.py`, `test_windows.py`, `test_hmi_real_data.py`, `test_phase7_1_corrections.py`).
- **Total Test Cases:** 29.
- **Failures:** 0.
- **Skipped:** 0.
- **Regressions:** None. All baseline tests continue to pass identically.
