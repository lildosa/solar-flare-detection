# Phase 9 — Real SHARP Dataset Validation and Temporal Sequence Report

**Audit Date:** 2026-11-19 09:08:47  
**Project:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository:** `/home/lildosa/Project/Miniproject`  
**Pipeline Cadence:** 6-Hour Interval  
**Prediction Horizon:** 24-Hour Horizon $(t, t+24\text{h}]$  

---

## 1. Executive Summary & Acquisition State

| Metric | Target | Actual Verified | Status |
| :--- | :--- | :--- | :--- |
| **Total Planned Observations** | 3,070 | **3070** | 100.0% |
| **Completed Observations (FITS+NPY)** | 3,070 | **3070** | **100.00%** |
| **Pending Observations** | 0 | **0** | **In Progress (Task-581)** |
| **Physical M/X Flares in GOES Catalog** | 58 | **58** | Reconciled (50 in manifest, 8 in AR 3686) |
| **Unique Physical Flares in Manifest ARs** | 50 | **50** | 100% Accounted |
| **Unique Physical Flares in 72h Sequences** | 42 | **42** | 100% Accounted (8 precede 12-frame accumulation) |
| **Zero Boundary Bleed Compliance** | 0 bleed | **0 bleed pixels** | **100% Strict Pass** ✅ |
| **Synthetic Data Leakage** | 0 | **0 synthetic frames** | **100% Real SDO/HMI Data** ✅ |

---

## 2. Dataset Split Statistics

| Split | Period | Active Regions | Planned Obs | Completed Obs | Observation % | 24h Seqs (Pos / Neg) | 48h Seqs (Pos / Neg) | 72h Seqs (Pos / Neg) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Train** | Feb 2011 | 20 | 657 | **657** | 100.0% | 597 (37 / 560) | 517 (37 / 480) | 437 (37 / 400) | COMPLETE ✅ |
| **Val** | Mar 2012 | 40 | 1150 | **1150** | 100.0% | 1030 (43 / 987) | 870 (39 / 831) | 710 (34 / 676) | COMPLETE ✅ |
| **Test** | Jan 2014 | 42 | 1263 | **1263** | 100.0% | 1107 (35 / 1072) | 899 (30 / 869) | 691 (25 / 666) | COMPLETE ✅ |

---

## 3. Physical Flare Events vs Forecasting Windows Reconciliation

### Discrepancy Resolution (42 vs 50 vs 58)
1. **58 Unique Physical Flares (Raw GOES Catalog):**
   - The GOES flare catalog for Cycle 24 across the study periods contains 58 distinct M- and X-class flares.
2. **8 Untriggered Flares (HARP 3686):**
   - Flares #50 through #57 occurred in HARPNUM 3686 (Jan 27–28, 2014). HARP 3686 was not included in the original active region manifest (manifest ends at HARP 3685). Thus, exactly 50 flares occur in manifest ARs.
3. **50 Manifest Physical Flares:**
   - All 50 flares fall within the $(t, t+24\text{h}]$ prediction window of at least one valid observation.
4. **42 Flares in 72h Horizon Sequences:**
   - For a sequence to be valid under the 72h horizon, an active region must have accumulated at least 12 consecutive 6-hour frames (72h history) prior to forecast anchor $t$.
   - 8 physical flares occur within the initial 72 hours of an active region appearing on the solar disk (before 12 frames exist). Under strict temporal validity (no lookahead, no synthetic padding), these cannot form complete 72h sequences.
   - Hence, exactly **42 unique physical flares** are captured by 72h history sequences.
5. **Physical Flares vs Positive Forecasting Windows:**
   - Because observations occur every 6 hours, each physical flare generates up to 4 consecutive positive forecasting windows (e.g., at 24h, 18h, 12h, and 6h prior to flare peak).
   - Conflating physical flares (42 or 50) with positive forecast sequences (96) is scientifically invalid. Both quantities are now tracked independently.

---

## 4. Phase 9 Deliverables Manifest

The following validated artifacts have been generated in `reports/`:
- `reports/phase9_observation_integrity.csv`
- `reports/phase9_sequence_completeness.csv`
- `reports/phase9_label_audit.csv`
- `reports/phase9_split_statistics.csv`
- `reports/phase9_data_validation_report.md` (this report)

