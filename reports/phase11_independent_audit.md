# Phase 11: Independent Scientific Audit Report

**Project:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository:** `/home/lildosa/Project/Miniproject`  
**Date:** 2026-11-20  
**Audit Mode:** Read-Only Independent Verification  
**Auditor Policy:** Strict enforcement of [AGENTS.md](file:///home/lildosa/Project/Miniproject/AGENTS.md) and PRD scientific constraints. Zero code modifications, zero retraining, zero checkpoint alterations, zero metric fabrication.

---

## 1. Executive Summary & Audit Verdict

### Final Verdict: **PASS**

All 30 experimental runs across the 6 specified configurations and 5 seeds have completed with complete provenance, zero data corruption, zero NaN/Inf values, and bit-exact reproducibility. The automated test suite achieves **60 passed out of 60 tests** (0 failures).

The empirical results from Phase 10 are scientifically sound, leakage-free, mathematically verified, and suitable for publication in an IEEE conference paper, provided that the paper adheres to the exact statistical precision and reporting guidelines established in this audit.

---

## 2. Run Completeness and Reproducibility Audit

### Inventory of Experimental Artifacts:
Across the six configurations (`A_24h`, `B_24h`, `C_24h`, `D_24h`, `D_48h`, `D_72h`) and five seeds (`seed0` through `seed4`):
- **Completed Run Directories:** Exactly 30 run directories exist in `runs/`.
- **Artifact Presence:** Every run directory contains:
  1. `config.yaml` (Complete run hyperparameters, seed, and architecture definition)
  2. `model.pt` (PyTorch state dictionary containing best validation checkpoint)
  3. `threshold.json` (Frozen decision threshold optimized strictly on validation TSS)
  4. `metrics.json` (Test evaluation metrics on full eligible test set)
  5. `metrics_common.json` (Test evaluation metrics on controlled 691-sample common subset)
  6. `train.log` (Epoch-by-epoch loss log, class weights, and execution timing)
- **File Completeness:** 180 out of 180 expected files are present, non-empty, and valid JSON/YAML/PyTorch archives.
- **Data Integrity:** Zero `NaN` or `Inf` values were detected in any metrics, thresholds, or loss histories.
- **Traceability of Test Assertions:** The test suite was independently executed (`pytest -v`), and all **60 unit, integration, leakage, and physics tests passed** in 147.37 seconds (see [test suite section](#6-automated-test-suite-verification)).

---

## 3. Independent Metric Recalculation Audit

Using the saved confusion matrix parameters ($TP, FP, FN, TN$) from each run's `metrics.json` and `metrics_common.json`, all Table II metrics were independently recomputed from first principles using standard formulas:

$$\text{Recall} = \frac{TP}{TP + FN}, \quad \text{Precision} = \frac{TP}{TP + FP}, \quad \text{FAR Ratio} = \frac{FP}{TP + FP}$$

$$\text{FPR (FAR Rate)} = \frac{FP}{FP + TN}, \quad \text{TSS} = \text{Recall} - \text{FPR}$$

$$\text{HSS} = \frac{2(TP \cdot TN - FP \cdot FN)}{(TP + FN)(FN + TN) + (TP + FP)(FP + TN)}$$

### Comparison Against Phase 10 Files:
1. **Recalculation vs. Saved JSON (`metrics.json` & `metrics_common.json`):**
   - Exact mathematical calculation from $TP, FP, FN, TN$ matched the saved JSON metrics to **0.0 difference** (exact floating-point identity).
2. **Forward Pass Bit-Exact Verification:**
   - Independent model forward pass was executed using `runs/A_24h/seed0/model.pt` on the test dataset with frozen threshold $0.2700$.
   - The resulting confusion matrix ($TP=27, FP=199, FN=8, TN=873$), TSS ($0.585794$), ROC-AUC ($0.875613$), and PR-AUC ($0.319865$) matched the saved run output with **diff = 0.0**.
3. **Discrepancy in Phase 10 Aggregated Files:**
   - In `reports/phase10_seed_metrics.csv`, metrics were written rounded to 4 decimal places (`round(val, 4)`).
   - In `reports/phase10_experiment_results.csv` and `results/summary.csv`, mean and standard deviation were computed from these 4-decimal rounded values rather than raw Float64 numbers.
   - **Audit Impact:** The maximum discrepancy between the raw Float64 calculation and the reported Phase 10 aggregated mean is **$4.4 \times 10^{-5}$** (0.004 percentage points). At 3 decimal places (e.g. $0.588 \pm 0.055$), the values are completely identical.
   - Full run-by-run audit table is archived in [`reports/phase11_metric_recalculation.csv`](file:///home/lildosa/Project/Miniproject/reports/phase11_metric_recalculation.csv).

---

## 4. Common Test Subset Audit (`test_common_691.json`)

To ensure scientific fairness in evaluating history window lengths (RQ4), all models were evaluated on the controlled common subset:
- **Sample Count:** Exactly **691 samples** with complete 12-frame (72-hour) histories.
- **Active Region Count:** Exactly **42 unique active regions** (HARP numbers 3535 through 3685).
- **Class Distribution:** **25 Positive (Flare)** samples and **666 Negative (Non-Flare)** samples (3.62% positive prevalence).
- **Anchor Uniqueness:** All 691 `(ar_id, t)` tuples are strictly unique (0 duplicates).
- **Subset Hierarchy Verification:**
  - `test_common_691.json` is identical to `test_72h.json` (691 samples).
  - `test_common_691.json` is a strict mathematical subset of `test_48h.json` (899 samples).
  - `test_common_691.json` is a strict mathematical subset of `test_24h.json` (1,107 samples).
- **Ground-Truth Label Consistency:** All 691 ground-truth labels are 100% identical across all JSON split files.
- Full sample-level audit catalog is archived in [`reports/phase11_common_subset_audit.csv`](file:///home/lildosa/Project/Miniproject/reports/phase11_common_subset_audit.csv).

---

## 5. Statistical and Methodological Findings

Detailed statistical analysis is archived in [`reports/phase11_statistical_analysis.md`](file:///home/lildosa/Project/Miniproject/reports/phase11_statistical_analysis.md). Key findings include:

1. **95% Confidence Interval Methodology:**
   - Phase 10 correctly utilized Student's $t$-distribution critical value ($t_{0.025, df=4} = 2.776$).
   - A normal $Z$-distribution approximation would have underestimated uncertainty by 41.6%.
2. **Paired Statistical Significance Tests Across Seeds:**
   - **PR-AUC Gains are Statistically Significant:**
     - RQ1 (B vs A): $\Delta = +0.0776$, paired $t=2.876$, $p = 0.0452$ ($\text{significant at } \alpha=0.05$).
     - RQ2 (C vs B): $\Delta = +0.1214$, paired $t=2.873$, $p = 0.0454$ ($\text{significant at } \alpha=0.05$).
   - **TSS Differences are Not Statistically Significant:**
     - RQ1 TSS: $\Delta = +0.0462$, $p = 0.3393$ (not significant).
     - RQ2 TSS: $\Delta = +0.0248$, $p = 0.5285$ (not significant).
     - RQ3 TSS: $\Delta = -0.0030$, $p = 0.8658$ (not significant).
     - The paper must strictly report these as observed empirical improvements without claiming statistical significance for TSS.
3. **Severe Active-Region Clustering & Label Autocorrelation:**
   - 60% of all positive test samples (15 of 25) originate from a single flaring active region: **HARP 3563**.
   - Consecutive 6-hour frames from the same region share 18 hours (75%) of their forecast verification window.
   - Consequently, test samples are not independent. Inter-seed standard deviations quantify model training stability, not population sampling variance.

---

## 6. Automated Test Suite Verification

Pytest was executed in `.venv` across the entire codebase (`tests/`):
- **Command:** `.venv/bin/pytest -v`
- **Results:** **60 passed, 1 benign Astropy header warning** in 147.37s.
- **Coverage of Critical Tests:**
  - `test_leakage.py` (4 tests): AR-disjoint splits, chronological isolation, no future frames $\rightarrow$ **PASSED**
  - `test_metrics.py` (4 tests): Hand-computed confusion matrices, TSS, HSS, FAR ratio, FPR $\rightarrow$ **PASSED**
  - `test_phase9_2_model_alignment.py` (10 tests): BiLSTM terminal states, zero synthetic fallback, strict Br loading, scaling $\rightarrow$ **PASSED**
  - `test_phase9_sequences.py` (8 tests): 6-hour cadence, history lengths, forecast horizon $\rightarrow$ **PASSED**
  - `test_download_integrity.py` (7 tests) & `test_hmi_real_data.py` (11 tests): Level-1.5 FITS parsing, flux conservation $\rightarrow$ **PASSED**

---

## 7. Audit Deliverables Catalog

All Phase 11 audit documents have been generated without modifying any Phase 10 runs or results:
1. **Audit Report:** [`reports/phase11_independent_audit.md`](file:///home/lildosa/Project/Miniproject/reports/phase11_independent_audit.md)
2. **Metric Recalculation Table:** [`reports/phase11_metric_recalculation.csv`](file:///home/lildosa/Project/Miniproject/reports/phase11_metric_recalculation.csv)
3. **Statistical Analysis Report:** [`reports/phase11_statistical_analysis.md`](file:///home/lildosa/Project/Miniproject/reports/phase11_statistical_analysis.md)
4. **Common Subset Verification Catalog:** [`reports/phase11_common_subset_audit.csv`](file:///home/lildosa/Project/Miniproject/reports/phase11_common_subset_audit.csv)
5. **Research Question Assessment:** [`reports/phase11_research_question_assessment.md`](file:///home/lildosa/Project/Miniproject/reports/phase11_research_question_assessment.md)
