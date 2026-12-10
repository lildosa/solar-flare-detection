# Phase 8.1: Full Dataset Coverage & Sequence Completeness Scientific Audit

**Project:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository Directory:** `/home/lildosa/Project/Miniproject`  
**Audit Timestamp:** 2026-11-15T14:11:56.793455  
**Status:** Completed & Formally Reconciled  

---

## 1. Planned vs Acquired Observations Reconciliation

An exhaustive reconciliation between the intended acquisition scope and the local repository state reveals:

| Category | Count | Percentage | Operational / Scientific Status |
| :--- | :--- | :--- | :--- |
| **Total Planned Observations** | **3,070** | **100.0%** | Full research scope across 102 active regions |
| **Successfully Downloaded & Validated** | **39** | **1.27%** | All 7 segments verified, preprocessed to 64x64, 0 bleed px |
| **Pending Acquisition** | **3,031** | **98.73%** | Cataloged in manifest; awaiting resumption of Phase 8 |
| **Failed Observations** | **0** | **0.00%** | 0 permanent download failures recorded in checkpoint |
| **Skipped Observations** | **0** | **0.00%** | No observation in scope was skipped or bypassed |
| **Unavailable from JSOC** | **0** | **0.00%** | All queried DRMS batches returned status 0 with valid URLs |
| **Missing from Checkpoint** | **0** | **0.00%** | All 39 preprocessed observations on disk exist in checkpoint |
| **Missing Required Segments** | **0 (completed) / 3,031 (pending)** | — | Completed records have 7/7 segments; pending have 0/7 |

> [!IMPORTANT]
> While Phase 8 established the complete multi-threaded acquisition infrastructure, persistent atomic checkpointing, and post-interpolation boundary masking, **only 39 out of 3,070 observations (1.27%) have been acquired**. 3,031 observations remain pending.

---

## 2. Checkpoint Integrity & Resumability Assessment

The persistent checkpoint file [data/raw/hmi/checkpoint.json](file:///home/lildosa/Project/Miniproject/data/raw/hmi/checkpoint.json) was audited:
- **Total Tracked Records:** 39 completed records, 0 failed records.
- **Duplicate Records:** 0 duplicates. Checkpoint keys use canonical format `f"{harpnum}_{t_clean}"`.
- **Segment Completeness:** 100% of the 39 completed records contain all 7 required segments (`magnetogram`, `Br`, `Bp`, `Bt`, `bitmap`, `continuum`, `Dopplergram`).
- **Disk Reconciliation:** Exactly 273 FITS files ($39 \times 7$) and 312 NumPy arrays ($39 \times 8$, including `validmask.npy`) exist on disk and match checkpoint entries with zero orphans or missing files.
- **Provenance Mapping:** [reports/phase8_provenance.csv](file:///home/lildosa/Project/Miniproject/reports/phase8_provenance.csv) links all 273 FITS files to their corresponding processed `.npy` arrays with SHA-256 hashes.
- **Downloader Resumability:** **Fully Verified.** The downloader script [scripts/run_phase8_batch_acquisition.py](file:///home/lildosa/Project/Miniproject/scripts/run_phase8_batch_acquisition.py) seamlessly parses the checkpoint, skips the 39 completed records, and dispatches queries starting at observation #40 (`362_20110203_000000`).

---

## 3. Active-Region Coverage Breakdown

Coverage across the 102 active regions partitioned by Solar Cycle 24 observational period:

| Split | Period | Target ARs | ARs with $\ge 1$ Obs | ARs with 100% Coverage | Target Obs | Acquired Obs | Coverage % |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Train** | Feb 2011 | 20 ARs | 6 ARs | 0 ARs | 657 | 36 | 5.48% |
| **Validation** | Mar 2012 | 40 ARs | 2 ARs | 0 ARs | 1,150 | 2 | 0.17% |
| **Test** | Jan 2014 | 42 ARs | 1 AR | 0 ARs | 1,263 | 1 | 0.08% |
| **Total** | **2011–2014** | **102 ARs** | **9 ARs** | **0 ARs** | **3,070** | **39** | **1.27%** |

### Detailed Status of the 9 Active Regions with Acquired Data:
1. **HARPNUM 355 (NOAA 11150, Train):** 9 / 29 observations acquired (31.03%).
2. **HARPNUM 358 (NOAA 11153, Train):** 9 / 21 observations acquired (42.86%).
3. **HARPNUM 359 (NOAA 11155, Train):** 9 / 24 observations acquired (37.50%).
4. **HARPNUM 361 (NOAA 11156, Train):** 5 / 27 observations acquired (18.52%).
5. **HARPNUM 362 (NOAA 11158, Train):** 3 / 34 observations acquired (8.82%).
6. **HARPNUM 377 (NOAA 11158, Train):** 1 / 46 observations acquired (2.17%, pilot frame).
7. **HARPNUM 1449 (NOAA 11429, Val):** 1 / 58 observations acquired (1.72%, pilot frame).
8. **HARPNUM 1465 (NOAA 11433, Val):** 1 / 53 observations acquired (1.89%, pilot frame).
9. **HARPNUM 3608 (NOAA 11953, Test):** 1 / 45 observations acquired (2.22%, pilot frame).
10. **Remaining 93 Active Regions:** 0 / 2,723 observations acquired (0.00%).

Full active-region tabular breakdown is documented in [reports/phase8_1_active_region_coverage.csv](file:///home/lildosa/Project/Miniproject/reports/phase8_1_active_region_coverage.csv).

---

## 4. Sequence Completeness Analysis

The prediction pipeline requires contiguous historical observations terminating at forecast time $t$:
- **24-hour History:** 4 consecutive 6-hour frames.
- **48-hour History:** 8 consecutive 6-hour frames.
- **72-hour History:** 12 consecutive 6-hour frames.

Audit of all 1,838 sequences across [data/processed/train.json](file:///home/lildosa/Project/Miniproject/data/processed/train.json), [data/processed/val.json](file:///home/lildosa/Project/Miniproject/data/processed/val.json), and [data/processed/test.json](file:///home/lildosa/Project/Miniproject/data/processed/test.json) against real HMI arrays:

| Sequence Category | Total Count | Percentage of Dataset | Training / Evaluation Eligibility |
| :--- | :--- | :--- | :--- |
| **Complete 72h Real HMI Sequences** | **0** | **0.00%** | **Ineligible** (Requires all 12 frames) |
| **Complete 48h Real HMI Sequences** | **0** | **0.00%** | **Ineligible** (Requires last 8 frames) |
| **Complete 24h Real HMI Sequences** | **0** | **0.00%** | **Ineligible** (Requires last 4 frames) |
| **Partial Real HMI Sequences ($\ge 1$ frame)** | **73** | **3.97%** | **Ineligible** (Missing intermediate or terminal frames) |
| **Zero Real HMI Sequences (0 frames)** | **1,765** | **96.03%** | **Ineligible** (Pending download) |
| **Sequences with Valid SHARP Tabular Features** | **1,838** | **100.00%** | Eligible for metadata-only baselines |
| **Sequences Eligible for Real-Image Model Training** | **0** | **0.00%** | **CANNOT TRAIN ON REAL HMI YET** |

> [!WARNING]
> Because even the 9 acquired active regions have missing frames at the later timestamps of their lifetime, **exactly 0 out of 1,838 sequences currently possess a complete real HMI history for 24h, 48h, or 72h windows**. Model training on real HMI images cannot proceed until contiguous sequence frames are acquired.

Full per-sequence completeness breakdown is documented in [reports/phase8_1_sequence_completeness.csv](file:///home/lildosa/Project/Miniproject/reports/phase8_1_sequence_completeness.csv).

---

## 5. Sequence Statistics Reconciliation

The dataset numbers reported across the repository represent distinct entities that must not be conflated:

1. **Original Tabular Metadata Sequences:**
   - Total Sequences: **1,838** (437 train, 710 val, 691 test).
   - Positive Forecast Windows: **96** (37 train, 34 val, 25 test).
   - Negative Forecast Windows: **1,742** (400 train, 676 val, 666 test).
   - Source: Real SHARP parameters from JSOC and NOAA GOES event logs.
2. **Synthetic-Image Dataset:**
   - 1,838 complete sequences of $64 \times 64$ Gaussian synthetic dipoles in `data/raw/images/`.
   - Used for initial synthetic prototype baseline verification in earlier development.
3. **Complete Real HMI Observational Sequences:**
   - Currently: **0 complete sequences** (39 frames acquired out of 3,070 required).
4. **Physical Flare Events vs Positive Forecast Windows:**
   - Unique physical eruptive flares: **58 events** (53 M-class, 5 X-class).
   - Positive 24-hour prediction windows triggered: **96 sequences**.
   - Ratio: $\sim 1.66$ prediction windows per physical flare event due to 6-hour rolling cadence.

---

## 6. Final Recommendation

Based on the empirical evidence of this audit:

### **RECOMMENDATION: B. PARTIAL ACQUISITION — RESUME PHASE 8 REQUIRED.**

**Justification:**
1. The acquisition architecture, checkpointing, boundary masking, and FITS validation are verified, robust, and completely functional.
2. However, only 1.27% of required observations and 0.00% of required sequence histories are currently present as real HMI images.
3. Proceeding to Phase 9 (model retraining / integration) with 0 complete real-image sequences would either force silent fallback to synthetic images (violating AGENTS.md Golden Rule 1 & 5) or cause immediate pipeline failure.
4. Completing the remaining 3,031 observations requires **~3.78 GB of disk space** (75 GB available) and **~2.1 to 2.5 hours of automated background download** across 111 batches.

---

## 7. Deliverables Index

- Audit Report: [reports/phase8_1_coverage_audit.md](file:///home/lildosa/Project/Miniproject/reports/phase8_1_coverage_audit.md)
- Active Region Coverage Registry: [reports/phase8_1_active_region_coverage.csv](file:///home/lildosa/Project/Miniproject/reports/phase8_1_active_region_coverage.csv)
- Missing Observations Catalog: [reports/phase8_1_missing_observations.csv](file:///home/lildosa/Project/Miniproject/reports/phase8_1_missing_observations.csv)
- Sequence Completeness Registry: [reports/phase8_1_sequence_completeness.csv](file:///home/lildosa/Project/Miniproject/reports/phase8_1_sequence_completeness.csv)
- Acquisition Capacity Estimate: [reports/phase8_1_acquisition_estimate.md](file:///home/lildosa/Project/Miniproject/reports/phase8_1_acquisition_estimate.md)
