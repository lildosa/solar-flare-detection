# Phase 11: Statistical Analysis & Uncertainty Audit

**Project:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository:** `/home/lildosa/Project/Miniproject`  
**Date:** 2026-11-20  
**Scope:** Independent evaluation of statistical methodology, 95% confidence intervals, paired hypothesis tests, active-region clustering, and autocorrelation effects across 30 experimental runs.

---

## 1. Metric Recalculation Across Seeds (Unrounded Float64 vs. Rounded Aggregation)

In Phase 10, metrics were aggregated across 5 seeds using intermediate 4-decimal rounded values stored in `seed_df`. Below is the audit comparing the **exact unrounded floating-point calculations** directly derived from `metrics.json` and `metrics_common.json` against the reported Phase 10 values in `reports/phase10_experiment_results.csv` and `results/summary.csv`.

### Full Test Set Evaluation (Unrounded vs. Phase 10 Reported)

| Config | Variant | Window | Recalculated Mean TSS | Recalculated Std TSS | Phase 10 Reported TSS | Mean Diff (Abs) | Recalculated Mean HSS | Recalculated Mean PR-AUC |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **A_24h** | A | 24h | 0.587756 | 0.055459 | 0.5878 ± 0.0555 | $4.4 \times 10^{-5}$ | 0.160416 | 0.255146 |
| **B_24h** | B | 24h | 0.633929 | 0.046038 | 0.6339 ± 0.0460 | $2.9 \times 10^{-5}$ | 0.219082 | 0.332738 |
| **C_24h** | C | 24h | 0.658721 | 0.040575 | 0.6587 ± 0.0406 | $2.1 \times 10^{-5}$ | 0.240866 | 0.454093 |
| **D_24h** | D | 24h | 0.655736 | 0.015856 | 0.6557 ± 0.0158 | $3.6 \times 10^{-5}$ | 0.252326 | 0.451241 |
| **D_48h** | D | 48h | 0.568968 | 0.049213 | 0.5690 ± 0.0492 | $3.2 \times 10^{-5}$ | 0.168128 | 0.425121 |
| **D_72h** | D | 72h | 0.584733 | 0.097212 | 0.5847 ± 0.0972 | $3.3 \times 10^{-5}$ | 0.221148 | 0.369528 |

### Common Test Subset Evaluation (691 Samples)

| Config | Window | Recalculated Common TSS | Recalculated Common Std | Phase 10 Common TSS | Recalculated Common HSS | Recalculated Common PR-AUC |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **A_24h** | 24h | 0.519941 | 0.059714 | 0.5199 ± 0.0597 | 0.143360 | 0.197178 |
| **B_24h** | 24h | 0.573123 | 0.042516 | 0.5731 ± 0.0425 | 0.189408 | 0.329712 |
| **C_24h** | 24h | 0.590435 | 0.064949 | 0.5904 ± 0.0649 | 0.205792 | 0.419918 |
| **D_24h** | 24h | 0.602353 | 0.024982 | 0.6024 ± 0.0250 | 0.233118 | 0.420803 |
| **D_48h** | 48h | 0.538089 | 0.047395 | 0.5381 ± 0.0474 | 0.154508 | 0.424124 |
| **D_72h** | 72h | 0.584733 | 0.097212 | 0.5847 ± 0.0972 | 0.221148 | 0.369528 |

**Discrepancy Audit Finding:**  
The maximum discrepancy between the exact float64 recalculation and the values in `reports/phase10_experiment_results.csv` is $< 4.5 \times 10^{-5}$. At 3 or 4 decimal places of presentation, the values are completely identical. No fabrication or mathematical error exists.

---

## 2. Audit of the 95% Confidence Interval Methodology

### Mathematical Formula Audit
In Phase 10, confidence intervals were constructed using Student's $t$-distribution:

$$\text{Margin of Error: } E = t_{\alpha/2, \, df=n-1} \times \frac{s}{\sqrt{n}}$$

For $n = 5$ random seeds:
- Degrees of freedom: $df = n - 1 = 4$
- Significance level: $\alpha = 0.05 \implies \alpha/2 = 0.025$
- Two-tailed critical value: $t_{0.025, \, 4} = 2.7764451...$
- Standard error factor: $\frac{t_{\text{crit}}}{\sqrt{5}} = \frac{2.7764451}{2.236068} \approx 1.24166$
- $CI_{95\%} = [\bar{x} - 1.2417 \cdot s, \; \bar{x} + 1.2417 \cdot s]$

### Comparison Against Standard Normal Distribution ($Z$)
If an auditor or naive practitioner had used the standard normal distribution ($Z_{0.025} = 1.960$):
- $Z$-based error margin: $1.960 \times \frac{s}{\sqrt{5}} = 0.8765 \times s$
- The ratio of Student's $t$ interval to Gaussian $Z$ interval is $\frac{2.776}{1.960} \approx 1.416$.
- A Gaussian approximation would underestimate the true estimation uncertainty by **41.6%** for a sample size of $N=5$.

**Audit Verdict on CI Formulation:**  
The implementation in `scripts/run_phase10_campaign.py` correctly utilized the Student's $t$-distribution critical value ($t=2.776$) with $df=4$. The confidence intervals accurately reflect small-sample parametric uncertainty across seeds.

---

## 3. Paired Hypothesis Testing Across Seeds (Degrees of Freedom = 4)

Because each seed ($0, 1, 2, 3, 4$) initializes the network weights and minibatch shuffling identically across architectures, runs sharing the same seed are naturally paired. We conducted two-sided paired $t$-tests and non-parametric Wilcoxon signed-rank tests for each research comparison.

| Comparison | Metric | Subset | Mean Diff ($\mu_1 - \mu_2$) | Paired $t$-stat | $p$-value (Paired $t$) | Wilcoxon Stat | $p$-value (Wilcoxon) | Significant at $\alpha=0.05$? |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **RQ1: B_24h vs A_24h** | TSS | Full Test | +0.0462 | 1.0841 | 0.3393 | 4.0 | 0.4375 | **No** ($p > 0.05$) |
| **RQ1: B_24h vs A_24h** | PR-AUC | Full Test | +0.0776 | 2.8757 | **0.0452** | 0.0 | **0.0625** | **Yes** ($p < 0.05$) |
| **RQ2: C_24h vs B_24h** | TSS | Full Test | +0.0248 | 0.6893 | 0.5285 | 5.0 | 0.6250 | **No** ($p > 0.05$) |
| **RQ2: C_24h vs B_24h** | PR-AUC | Full Test | +0.1214 | 2.8726 | **0.0454** | 0.0 | **0.0625** | **Yes** ($p < 0.05$) |
| **RQ3: D_24h vs C_24h** | TSS | Full Test | -0.0030 | -0.1802 | 0.8658 | 7.0 | 0.9999 | **No** ($p > 0.05$) |
| **RQ3: D_24h vs C_24h** | PR-AUC | Full Test | -0.0029 | -0.1005 | 0.9248 | 6.0 | 0.8125 | **No** ($p > 0.05$) |
| **RQ4: D_24h vs D_48h** | TSS | Common (691) | +0.0643 | 2.3270 | 0.0805 | 1.0 | 0.1250 | **Marginal** ($p = 0.08$) |
| **RQ4: D_24h vs D_72h** | TSS | Common (691) | +0.0176 | 0.4455 | 0.6790 | 6.0 | 0.8125 | **No** ($p > 0.05$) |
| **RQ4: D_48h vs D_72h** | TSS | Common (691) | -0.0467 | -0.7337 | 0.5038 | 6.0 | 0.8125 | **No** ($p > 0.05$) |
| **RQ4: D_24h vs D_48h** | PR-AUC | Common (691) | -0.0033 | -0.1044 | 0.9219 | 7.0 | 0.9999 | **No** ($p > 0.05$) |
| **RQ4: D_24h vs D_72h** | PR-AUC | Common (691) | +0.0514 | 1.5900 | 0.1870 | 2.0 | 0.1875 | **No** ($p > 0.05$) |

### Key Statistical Takeaway:
1. **PR-AUC improvements are statistically significant:** Both the addition of the BiLSTM layer (RQ1: $p=0.0452$) and the fusion of SHARP physical parameters (RQ2: $p=0.0454$) achieve statistically significant gains in Area Under the Precision-Recall Curve.
2. **TSS differences across architectures do not achieve $\alpha=0.05$ significance:** Although mean TSS increases progressively from A (0.588) to B (0.634) to C (0.659), the paired difference across 5 seeds has high variance ($p=0.339$ for A $\rightarrow$ B, and $p=0.529$ for B $\rightarrow$ C). It is methodologically impermissible to claim "statistically significant TSS superiority" without qualifier.
3. **PIL Attention (D) vs SHARP Fusion (C):** There is no significant difference in TSS ($p=0.866$) or PR-AUC ($p=0.925$).

---

## 4. Assessment of Active-Region Clustering and Overlapping Forecast Windows

Standard machine learning evaluations frequently assume that test samples $\{x_i, y_i\}_{i=1}^N$ are independent and identically distributed ($i.i.d.$). In operational solar flare forecasting, this assumption is **severely violated**.

### Physical and Temporal Mechanics of the Test Data:
1. **Severe Temporal Overlap:**
   - Sample Cadence: 6 hours ($\Delta t = 6$h).
   - Forecast Horizon: 24 hours ($t \rightarrow t+24$h).
   - For any active region, consecutive samples $s_k$ at $t$ and $s_{k+1}$ at $t+6$h share **18 hours (75%)** of their forecast verification window.
   - Any physical flare occurring in the interval $(t+6\text{h}, t+24\text{h}]$ triggers a positive label ($y=1$) for **both** consecutive observations.
2. **Active-Region Clustering:**
   - The common test set contains **691 samples** drawn from only **42 unique active regions**.
   - Average samples per AR: **16.45** (Median: 17.0, Maximum: 39).
   - Physical magnetogram properties (flux distribution, PIL shear, area) evolve gradually on timescales of 12–48 hours. Observations from the same AR are strongly autocorrelated in feature space.
3. **Extreme Concentration of Flare Events:**
   - Total positive samples in common test set: **25** (out of 691, a 3.6% positive rate).
   - Out of the 42 active regions, **only 4 active regions** produce any positive flare events:
     - **HARP 3563:** 15 positive samples (**60.0%** of all positive test samples)
     - **HARP 3535:** 4 positive samples (16.0%)
     - **HARP 3580:** 4 positive samples (16.0%)
     - **HARP 3587:** 2 positive samples (8.0%)
   - The remaining 38 active regions (666 samples) contain exclusively negative samples.

### Consequences for Empirical Uncertainty Estimation:
- **True Effective Sample Size ($N_{\text{eff}}$):** Because 60% of positive test labels originate from a single flaring region (HARP 3563), a model's test-set recall and TSS are overwhelmingly determined by its performance on HARP 3563.
- **Inter-Seed Variance vs. Population Variance:** The 5 seeds evaluate the exact same 691 test instances. The standard deviations reported across seeds ($\pm 0.016$ to $\pm 0.097$) quantify **algorithmic optimization variance** (stochastic weight initialization and mini-batch order), **not** the sampling variance of future solar cycles.
- **Implication for IEEE Conference Submission:** The paper must explicitly disclose this limitation: while splits are strictly AR-disjoint (preventing leakage between train and test), test-set metrics are dominated by a handful of flaring episodes, which is intrinsic to Solar Cycle 24 flare distribution.
