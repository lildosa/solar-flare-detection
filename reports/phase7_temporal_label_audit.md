# Phase 7 — Temporal Alignment and Flare Label Independent Audit

**Project:** CNN-BiLSTM Based Solar Flare Prediction  
**Repository Directory:** `/home/lildosa/Project/Miniproject`  
**Date:** November 13, 2026  
**Auditor:** Senior Deep Learning Engineer & Solar Physics Researcher  
**Classification:** PASS (No Temporal Leakage; Physical Flares Disentangled from Forecasting Windows)  

---

## 1. Executive Summary

This audit independently inspects the sequence construction, temporal ordering, active region splitting, and label assignment logic in `flare/data.py` and `data/processed/*.json`.

Key verifications:
1. Strict adherence to the 24-hour prediction horizon $(t, t + 24\text{h}]$.
2. Verification that observations taken *after* a flare do not predict that past event.
3. Rigorous distinction between **unique physical flare events** and **overlapping positive forecasting sequences**.
4. Active region and temporal disjointness across training, validation, and test splits (zero data leakage).
5. Sequence completeness under the 6-hour observation cadence.

---

## 2. Sequence Construction and Label Assignment Logic

In `flare/data.py` (`build_sample_windows`), sequences are constructed from SHARP frame timestamps and GOES flare records:

```python
# Label: 1 if M or X flare in (t, t + 24h]
t_end = t + pd.Timedelta(hours=24)
has_flare = (
    (ar_flares["flare_time"] > t) & (ar_flares["flare_time"] <= t_end)
).any()
label = 1 if has_flare else 0
```

### 2.1 Post-Flare Observation Audit
- **Requirement:** An observation taken *after* a known flare event must not be treated as predicting that past event.
- **Audit:** The condition `ar_flares["flare_time"] > t` enforces a strictly open lower bound. If a flare occurred at $t_{\text{flare}} \le t$, it evaluates to `False`. Post-flare observations only receive a positive label if a *subsequent, new* M/X flare occurs within $(t, t+24\text{h}]$.
- **Finding:** **PASS**. Zero post-event lookbehind contamination detected.

### 2.2 Prediction Window and Horizon
- The prediction window is strictly $(t, t+24\text{h}]$ (24 hours).
- Observation frames in the input window $W(t) = [t - 18\text{h}, t - 12\text{h}, t - 6\text{h}, t]$ (for 24h history) or up to $[t - 66\text{h}, \dots, t]$ (for 72h history) all satisfy $t_{\text{frame}} \le t$.
- No future frames enter the feature representations.
- **Finding:** **PASS**.

---

## 3. Physical Flare Events vs. Forecasting Windows

In operational flare forecasting at a 6-hour cadence, a single physical flare event produces multiple positive forecasting sequences as the forecast time $t$ steps through the 24 hours preceding the event.

For example, if an X2.2 flare occurs at `2011-02-15 01:44:00` in HARPNUM 377:
- At $t = \text{2011-02-14 06:00:00}$ (19.7h prior) $\rightarrow$ Label = 1
- At $t = \text{2011-02-14 12:00:00}$ (13.7h prior) $\rightarrow$ Label = 1
- At $t = \text{2011-02-14 18:00:00}$ (7.7h prior) $\rightarrow$ Label = 1
- At $t = \text{2011-02-15 00:00:00}$ (1.7h prior) $\rightarrow$ Label = 1

This single eruptive event generates **4 positive forecasting samples**. Conflating the number of positive samples (96) with the number of unique physical flare events (42) would misrepresent the statistical independence of the dataset.

### 3.1 Quantitative Reconciliation Across Dataset Splits

The table below reconciles the dataset across splits:

| Split | Time Interval | Total Active Regions | Total Sequences | Positive Sequences | Negative Sequences | Positive Sample Fraction | Unique Physical M/X Flares Triggering Labels |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Train** | 2011-02-03 to 2011-02-28 | 20 | 437 | 37 | 400 | **8.47%** | **12** |
| **Val** | 2012-03-03 to 2012-03-28 | 40 | 710 | 34 | 676 | **4.79%** | **19** |
| **Test** | 2014-01-03 to 2014-01-28 | 42 | 691 | 25 | 666 | **3.62%** | **11** |
| **Total** | Multi-year Solar Cycle 24 | **102** | **1,838** | **96** | **1,742** | **5.22%** | **42** |

*(Note on GOES catalog total: The raw GOES flare list contains 58 M/X flares. Of these, 42 triggered positive forecasting windows; the remaining 16 occurred either in active regions with incomplete 72h history or during satellite tracking gaps.)*

---

## 4. Split Independence and Data Leakage Audit

The audit executed `flare.data.check_leakage` across `train.json`, `val.json`, and `test.json`:

1. **Active Region Disjointness:**
   - Train active regions: $\{355, 356, \dots, 393\}$ (20 unique ARs).
   - Val active regions: $\{1430, 1431, \dots, 1475\}$ (40 unique ARs).
   - Test active regions: $\{3535, 3536, \dots, 3615\}$ (42 unique ARs).
   - $\text{Train} \cap \text{Val} = \emptyset$, $\text{Train} \cap \text{Test} = \emptyset$, $\text{Val} \cap \text{Test} = \emptyset$.
   - **Finding:** **PASS**. Zero active region overlap.
2. **Chronological Ordering:**
   - $\max(t_{\text{train}}) = \text{2011-02-28 18:00:00} < \min(t_{\text{val}}) = \text{2012-03-03 18:00:00}$.
   - $\max(t_{\text{val}}) = \text{2012-03-28 18:00:00} < \min(t_{\text{test}}) = \text{2014-01-03 18:00:00}$.
   - **Finding:** **PASS**. Strict temporal ordering without backward contamination.

---

## 5. Audit Verdict

- **Horizon & Temporal Boundary Integrity:** **PASS** (Strictly $(t, t+24\text{h}]$, no future information).
- **Physical Flare vs Window Accounting:** **PASS** (42 physical flares produce 96 positive sequences; no conflation).
- **Split Disjointness (Leakage):** **PASS** (100% disjoint by active region and chronologically separated).
