# Phase 13: Source-Based Writing Integrity and Similarity Review

**Project:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data
**Repository:** `/home/lildosa/Project/Miniproject`
**Date:** 2026-11-20

> [!IMPORTANT]
> **Formal Similarity Verification Pending:** No external plagiarism-screening service (Turnitin, iThenticate, IEEE CrossCheck) was available in this execution environment. No plagiarism percentage has been computed. Authors must upload the final compiled PDF to the conference's designated similarity screening tool before submission. This report covers only source-based writing integrity checks executable from the manuscript source.

---

## 1. Checklist: Unattributed Quotations

| Check | Finding | Status |
|:---|:---|:---:|
| Direct quotations from other works in quotation marks | None identified in full source scan | **PASS** |
| Block-quoted passages | None present | **PASS** |
| Copied table or figure data without attribution | All tables derived from own experimental records; all figures generated from own code | **PASS** |

---

## 2. Close Paraphrasing and Attributed Content

Sections were reviewed against the methods and descriptions of key cited works:

| Passage / Claim | Source Work | Attribution | Status |
|:---|:---|:---:|:---:|
| SVM on SHARP parameters with TSS > 0.75 | Bobra & Couvidat (2015) `\cite{bobra2015}` | Cited inline | **PASS** |
| TSS plateau ~0.50–0.55 on out-of-sample data | Barnes et al. (2016) `\cite{barnes2016}` | Cited inline | **PASS** |
| DeFN operational flare forecasting | Nishizuka et al. (2017, 2018) `\cite{nishizuka2017, nishizuka2018}` | Cited inline | **PASS** |
| Severe flares concentrated at high-gradient PILs | Schrijver (2007) `\cite{schrijver2007}` | Cited inline | **PASS** |
| Physics-informed spatial attention | Zheng et al. (2023) `\cite{zheng2023}` | Cited inline | **PASS** |
| BiLSTM architecture description | Schuster & Paliwal (1997) `\cite{schuster1997}`, Hochreiter & Schmidhuber (1997) `\cite{hochreiter1997}` | Cited inline in Section IV-B | **PASS** |
| CNN architecture description | LeCun et al. (1998) `\cite{lecun1998}` | Cited inline in Section IV-A | **PASS** |
| Spatial attention mechanism concept | Woo et al. (2018) `\cite{woo2018}` | Cited inline in Section VI | **PASS** |

---

## 3. Missing Citations Check

| Claim Type | Check Result | Status |
|:---|:---|:---:|
| SDO/HMI instrument description | `\cite{pesnell2012, scherrer2012}` present | **PASS** |
| SHARP data product definition | `\cite{hoeksema2014, bobra2014}` present | **PASS** |
| GOES flare catalog | `\cite{garcia1994}` present | **PASS** |
| Existing DL-based flare forecasting claims | Appropriate citations from literature | **PASS** |
| Statistical test methods (Wilcoxon signed-rank) | Methods described; standard statistical tests do not require citation for well-known non-parametric tests | **ACCEPTABLE** |
| Adam optimizer | Standard optimizer; no citation required (commonly accepted practice) | **ACCEPTABLE** |

---

## 4. Repeated Passages

| Passage | Locations | Status |
|:---|:---|:---:|
| HARP 3563 dominates 60% of positive test events | Abstract, Limitations, Statistical Limitations subsection | **ACCEPTABLE** — Intentional repetition for emphasis; editorial voice is consistent. |
| Consecutive 6-h windows overlap 75% | Abstract, Limitations | **ACCEPTABLE** — Intentional disclosure emphasis; not duplication. |
| Bonferroni qualification of p-values | Results section and Statistical Limitations | **ACCEPTABLE** — Proper scientific redundancy for transparency. |

No verbatim or near-verbatim passage repetition was identified beyond the deliberate summary-level reinforcement.

---

## 5. Generic or Unsupported Novelty Claims

| Claim | Assessment | Action Required |
|:---|:---|:---:|
| "first to combine CNN-BiLSTM with PIL attention and SHARP fusion" | **NOT CLAIMED** — Manuscript uses qualified language ("systematic ablations ... remain scarce") | **PASS** |
| "state-of-the-art results" | **NOT CLAIMED** — Manuscript does not claim SOTA; directly acknowledges TSS non-significance | **PASS** |
| "demonstrates that PIL attention improves forecasting skill" | **NOT CLAIMED** — Section VIII-C explicitly reports that PIL attention yielded no statistically significant gain ($\Delta\text{TSS} = -0.003$, $p = 0.8658$) | **PASS** |
| "5 seeds represent population-level uncertainty" | **NOT CLAIMED** — Section VIII-F explicitly states seeds measure optimization variability | **PASS** |
| "results are generalizable to Solar Cycle 25" | **NOT CLAIMED** — Limitations section acknowledges single-cycle restriction | **PASS** |

---

## 6. Terminology Consistency

| Term | Used Consistently | Notes |
|:---|:---:|:---|
| True Skill Statistic (TSS) | Yes | Defined at first use; abbreviation used thereafter |
| Heidke Skill Score (HSS) | Yes | Defined at first use |
| PR-AUC | Yes | "precision-recall AUC" at first mention |
| ROC-AUC | Yes | "receiver operating characteristic AUC" at first mention |
| FAR (False Alarm Ratio) | Yes | Explicitly distinguished from FPR (False Positive Rate) in metric definitions table |
| FPR (False Positive Rate) | Yes | Defined separately from FAR |
| SHARP | Yes | Expanded at first use: "Space-weather HMI Active Region Patches" |
| PIL | Yes | Expanded at first use: "Polarity Inversion Line" |
| BiLSTM | Yes | Expanded at first use: "Bidirectional Long Short-Term Memory" |
| $B_r$ | Yes | Defined as radial magnetic field component at first use |
| HARP | Yes | Used consistently for HMI Active Region Patches identifier |

---

## 7. Summary of Writing Integrity Assessment

| Category | Result |
|:---|:---:|
| Unattributed quotations | None found — PASS |
| Close paraphrasing with citation | All cited inline — PASS |
| Missing citations for key claims | None identified — PASS |
| Verbatim repetition | None — PASS |
| Overstated novelty | Not present — PASS |
| Terminology consistency | Uniform throughout — PASS |
| Formal similarity screening (Turnitin/iThenticate) | **PENDING** — Authors must run before submission |

**Overall writing integrity assessment: NO SOURCE-LEVEL VIOLATIONS FOUND.**
Formal similarity percentage measurement is pending external service execution by the authors.
