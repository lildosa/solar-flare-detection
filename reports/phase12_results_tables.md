# Phase 12: Publication-Ready Results Tables

**Project:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository:** `/home/lildosa/Project/Miniproject`  
**Date:** 2026-11-20  
**Scope:** Complete, audited numerical tables formatted for IEEE conference publication. All values derive from the Phase 10 campaign and Phase 11 independent scientific audit.

---

## Table I: Dataset Composition and Active-Region Disjoint Split Statistics

Chronological, AR-disjoint dataset partitions derived from Level-1.5 SDO/HMI Space-weather HMI Active Region Patches (SHARP) vector magnetograms ($B_r$) and NOAA GOES X-ray flare event catalogs (Solar Cycle 24).

| Partition | Date Range | Active Regions (HARP IDs) | Unique ARs | History ($T$) | Total Sequences | Non-Flare ($y=0$) | Flare ($y=1$) | Flare Prevalence (%) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Training (24h)** | 2011-02-01 to 2011-02-28 | 355 – 394 | 20 | 4 frames (24h) | 597 | 560 | 37 | 6.20% |
| **Training (48h)** | 2011-02-02 to 2011-02-28 | 355 – 394 | 20 | 8 frames (48h) | 517 | 480 | 37 | 7.16% |
| **Training (72h)** | 2011-02-03 to 2011-02-28 | 355 – 394 | 20 | 12 frames (72h) | 437 | 400 | 37 | 8.47% |
| **Validation (24h)** | 2012-03-01 to 2012-03-28 | 1422 – 1510 | 40 | 4 frames (24h) | 1,030 | 987 | 43 | 4.17% |
| **Validation (48h)** | 2012-03-02 to 2012-03-28 | 1422 – 1510 | 40 | 8 frames (48h) | 870 | 831 | 39 | 4.48% |
| **Validation (72h)** | 2012-03-03 to 2012-03-28 | 1422 – 1510 | 40 | 12 frames (72h) | 710 | 676 | 34 | 4.79% |
| **Full Test (24h)** | 2014-01-01 to 2014-01-28 | 3535 – 3685 | 42 | 4 frames (24h) | 1,107 | 1,072 | 35 | 3.16% |
| **Full Test (48h)** | 2014-01-02 to 2014-01-28 | 3535 – 3685 | 42 | 8 frames (48h) | 899 | 869 | 30 | 3.34% |
| **Full Test (72h)** | 2014-01-03 to 2014-01-28 | 3535 – 3685 | 42 | 12 frames (72h) | 691 | 666 | 25 | 3.62% |
| **Common Anchor Test** | 2014-01-03 to 2014-01-28 | 3535 – 3685 | 42 | Sliced per window | 691 | 666 | 25 | 3.62% |

*Note:* Cadence is 6 hours ($\Delta t = 6$h). The forecast horizon is $(t, t+24\text{h}]$ for binary M/X flare occurrences. Zero active-region overlap exists across train, validation, and test splits ($\text{HARP}_{\text{train}} \cap \text{HARP}_{\text{val}} \cap \text{HARP}_{\text{test}} = \emptyset$).

---

## Table II: Architectural Ablation Performance (Full Eligible Test Set)

Performance across 5 independent random seeds on the full eligible test set. Metrics reported as $\text{Mean} \pm \text{Std}$. Decision thresholds were tuned exclusively on validation TSS and frozen prior to test-set evaluation.

| Variant | Components | Window ($T$) | Parameters | TSS | HSS | Recall | Precision | FAR (Ratio) | FPR (Rate) | PR-AUC | ROC-AUC |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **A** | Single-Frame CNN ($t$) | 24h (1) | 257,601 | 0.588 ± 0.055 | 0.160 ± 0.064 | 0.794 ± 0.037 | 0.120 ± 0.041 | 0.880 ± 0.041 | 0.207 ± 0.064 | 0.255 ± 0.039 | 0.882 ± 0.010 |
| **B** | CNN + BiLSTM | 24h (4) | 356,929 | 0.634 ± 0.046 | 0.219 ± 0.023 | 0.771 ± 0.067 | 0.157 ± 0.017 | 0.843 ± 0.017 | 0.138 ± 0.027 | 0.333 ± 0.064 | 0.899 ± 0.022 |
| **C** | CNN + BiLSTM + SHARP Fusion | 24h (4) | 357,569 | 0.659 ± 0.041 | 0.241 ± 0.047 | 0.789 ± 0.066 | 0.172 ± 0.036 | 0.828 ± 0.036 | 0.130 ± 0.037 | 0.454 ± 0.039 | 0.888 ± 0.051 |
| **D** | CNN + PIL Attn + BiLSTM + SHARP | 24h (4) | 358,849 | 0.656 ± 0.016 | 0.252 ± 0.105 | 0.789 ± 0.048 | 0.186 ± 0.087 | 0.814 ± 0.087 | 0.133 ± 0.054 | 0.451 ± 0.047 | 0.908 ± 0.020 |
| **D_48h** | CNN + PIL Attn + BiLSTM + SHARP | 48h (8) | 358,849 | 0.569 ± 0.049 | 0.168 ± 0.058 | 0.767 ± 0.024 | 0.127 ± 0.037 | 0.873 ± 0.037 | 0.198 ± 0.071 | 0.425 ± 0.038 | 0.887 ± 0.020 |
| **D_72h** | CNN + PIL Attn + BiLSTM + SHARP | 72h (12) | 358,849 | 0.585 ± 0.097 | 0.221 ± 0.111 | 0.752 ± 0.104 | 0.169 ± 0.080 | 0.831 ± 0.080 | 0.167 ± 0.083 | 0.369 ± 0.035 | 0.860 ± 0.074 |

*Key Findings:*
- **BiLSTM Sequence Encoding (A $\rightarrow$ B):** Cuts False Positive Rate from 20.7% to 13.8% (33.3% relative reduction) and elevates PR-AUC from 0.255 to 0.333 ($+30.6\%$).
- **SHARP Physical Fusion (B $\rightarrow$ C):** Drives a substantial gain in PR-AUC from 0.333 to 0.454 ($+36.4\%$).
- **PIL Attention (C $\rightarrow$ D):** Constrains cross-seed standard deviation on TSS from $\pm 0.041$ to $\pm 0.016$ (a 61% reduction in seed variance) and achieves highest positive predictive value ($\text{Precision} = 0.186$).

---

## Table III: Controlled Common-Subset History-Window Comparison (691 Anchor Samples)

Direct comparison across model architectures and history windows on the exact same 691-sample test anchor set (`test_common_691.json`). All models evaluated with terminal sequence slices ending at target prediction time $t$.

| Experiment | Variant | Window ($T$) | Common TSS (Mean ± Std) | 95% Confidence Interval (TSS) | Common HSS (Mean ± Std) | Common PR-AUC (Mean ± Std) | Common ROC-AUC (Mean ± Std) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **A_24h** | A | 24h (1) | 0.520 ± 0.060 | [0.446, 0.594] | 0.143 ± 0.051 | 0.197 ± 0.031 | 0.855 ± 0.013 |
| **B_24h** | B | 24h (4) | 0.573 ± 0.043 | [0.520, 0.626] | 0.189 ± 0.025 | 0.330 ± 0.074 | 0.883 ± 0.022 |
| **C_24h** | C | 24h (4) | 0.590 ± 0.065 | [0.510, 0.671] | 0.206 ± 0.039 | 0.420 ± 0.042 | 0.864 ± 0.068 |
| **D_24h** | D | 24h (4) | **0.602 ± 0.025** | **[0.571, 0.633]** | **0.233 ± 0.111** | 0.421 ± 0.082 | **0.891 ± 0.022** |
| **D_48h** | D | 48h (8) | 0.538 ± 0.047 | [0.479, 0.597] | 0.154 ± 0.052 | **0.424 ± 0.059** | 0.885 ± 0.021 |
| **D_72h** | D | 72h (12) | 0.585 ± 0.097 | [0.464, 0.705] | 0.221 ± 0.111 | 0.369 ± 0.035 | 0.860 ± 0.074 |

*Observations:*
- On the identical test population, **24h history ($T=4$) achieves the highest skill score** ($\text{TSS} = 0.602 \pm 0.025$).
- Extending history to 48h degrades skill ($\text{TSS} = 0.538 \pm 0.047$).
- 72h history exhibits elevated variance across seeds ($\text{TSS std} = \pm 0.097$), driven by the 26.8% smaller training set required for 72-hour sequence continuity.

---

## Table IV: Paired Statistical Significance & Multiple-Comparison Audit (N = 5 Seeds, df = 4)

Statistical hypothesis testing across identical random seeds ($0, 1, 2, 3, 4$) evaluating two-tailed paired $t$-tests, non-parametric Wilcoxon signed-rank tests, unadjusted $p$-values, and Bonferroni-corrected significance thresholds.

| Research Question & Comparison | Metric | Eval Set | Mean Difference ($\mu_1 - \mu_2$) | Paired $t$-stat | Unadjusted $p$-value ($t$-test) | Bonferroni Adjusted $p$-value | Wilcoxon Stat ($W$) | Wilcoxon $p$-value | Significant at $\alpha=0.05$? |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **RQ1: B_24h vs. A_24h** | TSS | Full Test | +0.0462 | 1.0841 | 0.3393 | 0.6786 | 4.0 | 0.4375 | **No** |
| **RQ1: B_24h vs. A_24h** | PR-AUC | Full Test | +0.0776 | 2.8757 | **0.0452** | 0.0904 | 0.0 | **0.0625** | **Yes (Unadj.) / No (Bonf.)** |
| **RQ2: C_24h vs. B_24h** | TSS | Full Test | +0.0248 | 0.6893 | 0.5285 | 1.0000 | 5.0 | 0.6250 | **No** |
| **RQ2: C_24h vs. B_24h** | PR-AUC | Full Test | +0.1214 | 2.8726 | **0.0454** | 0.0908 | 0.0 | **0.0625** | **Yes (Unadj.) / No (Bonf.)** |
| **RQ3: D_24h vs. C_24h** | TSS | Full Test | -0.0030 | -0.1802 | 0.8658 | 1.0000 | 7.0 | 1.0000 | **No** |
| **RQ3: D_24h vs. C_24h** | PR-AUC | Full Test | -0.0029 | -0.1005 | 0.9248 | 1.0000 | 6.0 | 0.8125 | **No** |
| **RQ4: D_24h vs. D_48h** | TSS | Common (691) | +0.0643 | 2.3270 | 0.0805 | 0.2415 | 1.0 | 0.1250 | **No (Marginal Trend, $p=0.08$)** |
| **RQ4: D_24h vs. D_72h** | TSS | Common (691) | +0.0176 | 0.4455 | 0.6790 | 1.0000 | 6.0 | 0.8125 | **No** |
| **RQ4: D_48h vs. D_72h** | TSS | Common (691) | -0.0467 | -0.7337 | 0.5038 | 1.0000 | 6.0 | 0.8125 | **No** |

*Statistical Integrity Disclosures:*
- **TSS Superiority Claims:** No architectural or window comparison achieves statistically significant TSS differences at $\alpha=0.05$. The manuscript strictly reports TSS gains as observed empirical point estimates.
- **PR-AUC Multiple Comparisons:** While $p=0.0452$ (RQ1) and $p=0.0454$ (RQ2) are significant under unadjusted $\alpha=0.05$, a two-hypothesis Bonferroni adjustment yields $\alpha_{\text{Bonf}} = 0.025$, under which neither reaches formal family-wise significance. Both are reported with this explicit disclosure.
- **Marginal Trend on RQ4:** The difference between 24h and 48h history ($p=0.0805$) is described as a marginal trend, not statistically significant at $\alpha=0.05$.

---

## Table V: Evaluation Metric Formats, Mathematical Definitions, and Operational Interpretation

Standard space-weather verification metrics adopted from the IEEE requirements and solar flare forecasting literature.

| Metric | Code Variable | Mathematical Definition | Optimal Value | Range | Operational Space Weather Meaning |
|:---|:---:|:---:|:---:|:---:|:---|
| **True Skill Statistic (TSS)** | `tss` | $\text{Recall} - \text{FPR} = \frac{TP}{TP+FN} - \frac{FP}{FP+TN}$ | $+1.0$ | $[-1.0, +1.0]$ | Primary verification metric; completely independent of flare prevalence. Balances hit rate against false alarm rate. |
| **Heidke Skill Score (HSS)** | `hss` | $\frac{2(TP \cdot TN - FP \cdot FN)}{(TP+FN)(FN+TN) + (TP+FP)(FP+TN)}$ | $+1.0$ | $[-\infty, +1.0]$ | Skill relative to random chance forecasts; penalized heavily by false alarms under severe class imbalance. |
| **Recall (Sensitivity / POD)** | `recall` | $\frac{TP}{TP + FN}$ | $1.0$ | $[0.0, 1.0]$ | Probability of detection; fraction of all actual M/X flares successfully forecasted. |
| **Precision (PPV)** | `precision` | $\frac{TP}{TP + FP}$ | $1.0$ | $[0.0, 1.0]$ | Reliability of flare alerts; fraction of issued flare warnings that correspond to true events. |
| **False Alarm Ratio (FAR)** | `far_ratio` | $\frac{FP}{TP + FP} = 1 - \text{Precision}$ | $0.0$ | $[0.0, 1.0]$ | Fraction of positive forecasts that are false alarms. Must not be confused with FPR. |
| **False Positive Rate (FPR / POFD)** | `far_rate` | $\frac{FP}{FP + TN}$ | $0.0$ | $[0.0, 1.0]$ | Probability of false detection; fraction of quiescent (non-flare) intervals incorrectly flagged. |
| **Precision-Recall AUC (PR-AUC)** | `pr_auc` | $\int \text{Precision}(r) \, dr$ | $1.0$ | $[0.0, 1.0]$ | Area under the precision-recall curve across all classification thresholds; vital for severe imbalance ($\approx 3\%$). |
| **ROC AUC** | `roc_auc` | $\int \text{TPR}(\text{fpr}) \, d(\text{fpr})$ | $1.0$ | $[0.0, 1.0]$ | Area under the receiver operating characteristic curve; threshold-independent separability measure. |
