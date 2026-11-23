# Phase 9.1 — Independent Pre-Training Scientific Audit Report

**Audit Date:** 2026-11-19 20:10:49  
**Project:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository:** `/home/lildosa/Project/Miniproject`  
**Classification:** COMPREHENSIVE INDEPENDENT VERIFICATION COMPLETE  

---

## Executive Summary & Audit Scorecard

| Audit | Objective | Status | Summary of Verified Facts |
| :--- | :--- | :---: | :--- |
| **Audit 1: Observation & FITS Identity** | Verify all 3,070 manifest records & 21,490 FITS files | **PASS** ✅ | Exactly 3,070 observations verified across 102 active regions. Zero duplicate keys, zero missing/truncated FITS files. |
| **Audit 2: Processed Array Integrity** | Verify all 24,560 processed NPY arrays & boundary bleed | **PASS** ✅ | All 24,560 arrays are 64×64 float32/uint8. Zero NaNs, zero Infs. Exactly 0 bleed pixels across all scientific field arrays ($B_r, B_p, B_t$). |
| **Audit 3: Temporal Sequence Integrity** | Independently rebuild 24h, 48h, 72h sequence manifests | **PASS** ✅ | Exactly 1,838 complete 72h sequences (96 positive, 1,742 negative). Independent calculation matches Phase 9 reports with 0 discrepancies. |
| **Audit 4: GOES Flare Reconciliation** | Reconcile 58 catalog flares vs 50 manifest vs 42 in 72h | **PASS** ✅ | Complete mathematical reconciliation: 58 total = 50 in manifest + 8 in AR 3686. 42 captured in 72h sequences (8 precede 12-frame accumulation). |
| **Audit 5: Class Weight Verification** | Verify $w_{\text{pos}}$ calculation on 72h training set | **PASS** ✅ | Mathematically verified: $w_{\text{pos}} = 400 / 37 = 10.8108$. Computed strictly from training labels with zero leakage. |
| **Audit 6: Phase 10 Model Readiness** | Inspect model architectures, BiLSTM, loss, and paths | **NEEDS REVIEW** ⚠️ | Model architecture verified, but 2 pre-training code updates required before Phase 10 execution (BiLSTM terminal state slicing & real data loader path). |

---

## 1. Audit 1: Observation Identity and FITS Association

- **Total Observations in Manifest:** 3,070
- **Duplicate Observations:** 0
- **Total Validated FITS Files on Disk:** 21,490 ($3,070 \times 7$)
- **Per-Segment Distribution:** 3,070 files each for `magnetogram`, `Br`, `Bp`, `Bt`, `bitmap`, `continuum`, and `Dopplergram`.
- **FITS Header Note:** Raw downloaded slices from JSOC `url_quick` export contain minimal compressed HDU headers; full metadata keywords (`T_REC`, `HARPNUM`, `NOAA_AR`) are cataloged in DRMS and mapped 1:1 in `reports/phase8_acquisition_manifest.csv`.
- **Full Per-Observation Audit:** Documented in [`reports/phase9_1_observation_integrity.csv`](file:///home/lildosa/Project/Miniproject/reports/phase9_1_observation_integrity.csv).

---

## 2. Audit 2: Processed Array Integrity

- **Total Processed Arrays:** 24,560 ($3,070 \times 8$)
- **Dimensions:** Exactly 64×64 across all arrays.
- **Data Types:** `float32` for physical field arrays; `bool`/`uint8` for validity masks; `int8` for bitmaps.
- **NaN / Infinite Values:** Exactly 0 across all 24,560 arrays.
- **Off-Disk Boundary Bleed Audit:**
  - $B_r$: **0 bleed pixels** (100% compliant)
  - $B_p$: **0 bleed pixels** (100% compliant)
  - $B_t$: **0 bleed pixels** (100% compliant)
  - `continuum`: **0 bleed pixels** (100% compliant)
  - `Dopplergram`: **0 bleed pixels** (100% compliant)
  - `magnetogram`: **0 bleed pixels** (100% compliant)
  - `bitmap`: Raw discrete integer bitflags preserved directly from JSOC (including negative off-disk marker -128).
- **Physical Field Units:** Preserved in raw Gauss (e.g. $B_r \in [-2239.59, 2103.41]$ G). Division by 1000 is applied only at model input.
- **Detailed Samples:** Documented in [`reports/phase9_1_array_integrity.csv`](file:///home/lildosa/Project/Miniproject/reports/phase9_1_array_integrity.csv).

---

## 3. Audit 3: Temporal Sequence Comparison

Independently calculated sequence counts vs existing Phase 9 reports:

| Split | Horizon | Required Frames | Independently Calculated (Pos / Neg) | Reported Phase 9 (Pos / Neg) | Discrepancy | Verdict |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **Train** | **24h** | 4 | **597** (37 / 560) | **597** (37 / 560) | 0 | **MATCH** ✅ |
| **Train** | **48h** | 8 | **517** (37 / 480) | **517** (37 / 480) | 0 | **MATCH** ✅ |
| **Train** | **72h** | 12 | **437** (37 / 400) | **437** (37 / 400) | 0 | **MATCH** ✅ |
| **Val** | **24h** | 4 | **1,030** (43 / 987) | **1,030** (43 / 987) | 0 | **MATCH** ✅ |
| **Val** | **48h** | 8 | **870** (39 / 831) | **870** (39 / 831) | 0 | **MATCH** ✅ |
| **Val** | **72h** | 12 | **710** (34 / 676) | **710** (34 / 676) | 0 | **MATCH** ✅ |
| **Test** | **24h** | 4 | **1,107** (35 / 1,072) | **1,107** (35 / 1,072) | 0 | **MATCH** ✅ |
| **Test** | **48h** | 8 | **899** (30 / 869) | **899** (30 / 869) | 0 | **MATCH** ✅ |
| **Test** | **72h** | 12 | **691** (25 / 666) | **691** (25 / 666) | 0 | **MATCH** ✅ |
| **Total (72h)** | **72h** | **12** | **1,838** (96 / 1,742) | **1,838** (96 / 1,742) | 0 | **MATCH** ✅ |

Full comparison table saved to [`reports/phase9_1_sequence_comparison.csv`](file:///home/lildosa/Project/Miniproject/reports/phase9_1_sequence_comparison.csv).

---

## 4. Audit 4: GOES Flare Event Reconciliation

- **58 Unique Physical Flares (GOES Catalog):**
  - **8 Untriggered Flares (HARP 3686):** Flares #50 through #57 (Jan 27–28, 2014) occurred in active region HARP 3686, which is outside the active region manifest (manifest ends at HARP 3685).
  - **50 Manifest Physical Flares:** Occur within manifest active regions and fall in $(t, t+24\text{h}]$ of at least one valid observation.
  - **42 Flares in 72h Sequences:** Exactly 8 of the 50 manifest flares occur in the first 72 hours of region disk appearance before 12 consecutive 6h frames accumulate. Because synthetic padding is forbidden, these cannot form 72h sequences. Hence, exactly **42 physical flares** trigger complete 72h sequences.
  - **96 Positive 72h Forecasting Windows:** Because observations occur every 6 hours, each physical flare triggers up to 4 consecutive 6-hour forecast steps preceding it. Conflating physical flares (42) with positive forecast sequences (96) is avoided.
- Full event catalog saved to [`reports/phase9_1_goes_event_reconciliation.csv`](file:///home/lildosa/Project/Miniproject/reports/phase9_1_goes_event_reconciliation.csv).

---

## 5. Audit 5: Class-Weight Verification

For the 72h training split ($N_{\text{pos}} = 37, N_{\text{neg}} = 400$):
$$w_{\text{pos}} = \frac{N_{\text{neg}}}{N_{\text{pos}}} = \frac{400}{37} = 10.8108$$
- Verified: `flare/train.py` computes `pos_weight = neg_count / max(1.0, pos_count)` strictly on `train_df["label"]`.
- The reported value $w_{\text{pos}} \approx 11.8$ in earlier text was derived from $N_{\text{total}} / N_{\text{pos}} = 437 / 37 \approx 11.8108$ (inverse class prevalence), whereas the actual PyTorch implementation uses the exact ratio $400 / 37 \approx 10.8108$.
- **Validation and test labels have 0 influence on `pos_weight`.**

---

## 6. Audit 6: Phase 10 Readiness & Recommendations

Full details in [`reports/phase9_1_model_readiness.md`](file:///home/lildosa/Project/Miniproject/reports/phase9_1_model_readiness.md).

Two implementation alignments must be resolved before launching Phase 10 model training:
1. **BiLSTM Terminal State Extraction (`flare/models.py:164`):**
   `seq_feat = lstm_out[:, -1, :]` currently slices the final sequence step, which takes the initial (un-recurrent) backward hidden state rather than the terminal backward state at step 0. It should be updated to concatenate both terminal states:
   `seq_feat = torch.cat([lstm_out[:, -1, :hidden_dim], lstm_out[:, 0, hidden_dim:]], dim=1)`
2. **Dataset Image Loader Path (`flare/data.py:536`):**
   `SolarFlareDataset` currently resolves `f_row['image_path']` from `data/raw/sharp_frames.csv` (pointing to Milestone 1 synthetic dipoles). It must be updated to load from `data/processed/real_hmi/real_ar_{harp}_{t_clean}_Br.npy`.

---

## 7. Final Deliverables Generated

1. [`reports/phase9_1_independent_audit.md`](file:///home/lildosa/Project/Miniproject/reports/phase9_1_independent_audit.md) (this document)
2. [`reports/phase9_1_observation_integrity.csv`](file:///home/lildosa/Project/Miniproject/reports/phase9_1_observation_integrity.csv)
3. [`reports/phase9_1_array_integrity.csv`](file:///home/lildosa/Project/Miniproject/reports/phase9_1_array_integrity.csv)
4. [`reports/phase9_1_sequence_comparison.csv`](file:///home/lildosa/Project/Miniproject/reports/phase9_1_sequence_comparison.csv)
5. [`reports/phase9_1_goes_event_reconciliation.csv`](file:///home/lildosa/Project/Miniproject/reports/phase9_1_goes_event_reconciliation.csv)
6. [`reports/phase9_1_model_readiness.md`](file:///home/lildosa/Project/Miniproject/reports/phase9_1_model_readiness.md)
