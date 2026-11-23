# Phase 8: Complete Observational Dataset Statistics & Sequence Verification

**Task:** Binary Solar Flare Prediction (M/X Flare Occurrence within (t, t+24h])  
**Input Cadence:** 6-Hour Sampling  
**Temporal Window Lengths:** 24h (4 frames), 48h (8 frames), 72h (12 frames)  
**Observational Span:** Solar Cycle 24 (2011-2014)  

---

## 1. Overall Dataset Composition

| Parameter | Value | Description / Constraint |
| :--- | :--- | :--- |
| **Total Active Regions** | 102 | Disjoint partition across Train, Val, Test |
| **Total Observation Frames** | 3,070 | Unique (HARPNUM, T_REC) timestamps |
| **Observation Cadence** | Exactly 6.0 hours | 00:00, 06:00, 12:00, 18:00 TAI |
| **Total 72h Sequences** | 1,838 sequences | Contiguous 12-frame historical sequences |
| **Positive Class (M/X Flares)** | 96 sequences (5.22%) | Flare in (t, t+24h] |
| **Negative Class (Quiet / C/B)** | 1,742 sequences (94.78%) | No M or X flare in forecast window |
| **Total Unique M/X Flares** | 58 physical events | Documented in NOAA/GOES catalog |

---

## 2. Partition Breakdown (Strictly Leakage-Free)

Active regions are strictly partitioned chronologically and spatially. No active region appears in multiple splits.

| Split | Period | Active Regions | Total Frames | Total Sequences | Positive (M/X) | Negative (Quiet) | Positive Ratio |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Train** | Feb 2011 | 20 ARs (HARP 355-394) | 657 | 437 | 37 | 400 | 8.47% |
| **Validation** | Mar 2012 | 40 ARs (HARP 1422-1510) | 1,150 | 710 | 34 | 676 | 4.79% |
| **Test** | Jan 2014 | 42 ARs (HARP 3535-3685) | 1,263 | 691 | 25 | 666 | 3.62% |
| **Total** | **2011-2014** | **102 ARs** | **3,070** | **1,838** | **96** | **1,742** | **5.22%** |

---

## 3. Flaring vs Non-Flaring Active Region Distribution

Only a minority of solar active regions produce major eruptive events:

| Split | Flaring ARs (>= 1 Positive Sequence) | Non-Flaring Quiet ARs | Flaring AR List (HARPNUMs) |
| :--- | :--- | :--- | :--- |
| **Train** | 4 ARs (20.0%) | 16 ARs (80.0%) | 362 (4 pos), 377 (19 pos), 384 (10 pos), 393 (4 pos) |
| **Val** | 3 ARs (7.5%) | 37 ARs (92.5%) | 1449 (23 pos), 1461 (7 pos), 1464 (4 pos) |
| **Test** | 4 ARs (9.5%) | 38 ARs (90.5%) | 3535 (4 pos), 3563 (15 pos), 3580 (4 pos), 3587 (2 pos) |
| **Total** | **11 ARs (10.8%)** | **91 ARs (89.2%)** | **11 Highly Eruptive Active Complexes** |

---

## 4. Leakage Verification & Compliance

1. **Active Region Disjointness:** AR_train intersect AR_val = empty, AR_val intersect AR_test = empty, AR_train intersect AR_test = empty. Confirmed.
2. **Chronological Progression:** Train (2011) precedes Validation (2012), which precedes Test (2014). Zero future data leaks into the past.
3. **Observation Window Boundary:** For every prediction timestamp t, sequence frames strictly span t - 66h <= t_frame <= t. No frame at t' > t reaches the model.
4. **Validation Threshold Policy:** Classification threshold p* is tuned exclusively on Validation TSS and frozen before any test set evaluation.
