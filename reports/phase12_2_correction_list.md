# Phase 12.2: Comprehensive Correction List & Action Plan

**Project:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository:** `/home/lildosa/Project/Miniproject`  
**Date:** 2026-11-20  
**Scope:** Actionable findings identified during the independent audit of the Phase 12 IEEE manuscript package (`manuscript_ieee.tex`, `reports/phase12_manuscript_draft.md`, figures, and tables).

---

## 1. Classification of Audit Findings

| ID | Category | Severity | File(s) Affected | Description of Finding | Recommended Correction |
|:---|:---|:---:|:---|:---|:---|
| **F-01** | LaTeX Syntax / Layout | **MAJOR** | `manuscript_ieee.tex` | The LaTeX manuscript completely omitted `\begin{figure}` and `\includegraphics` environments for the 7 generated figures in `figures/phase12/`. | Add standard IEEE `\begin{figure}` and `\begin{figure*}` blocks with `\includegraphics`, appropriate scaling (`width=\columnwidth` or `width=\textwidth`), labels, and captions. |
| **F-02** | Bibliography Consistency | **MAJOR** | `manuscript_ieee.tex` | Four bibliographic entries (`lecun1998`, `hochreiter1997`, `schuster1997`, `woo2018`) exist in `\begin{thebibliography}` but are never cited via `\cite{...}` in the text. | Insert in-text citations: `\cite{lecun1998}` in Section IV-A, `\cite{hochreiter1997, schuster1997}` in Section IV-B, and `\cite{woo2018}` in Section VI. |
| **F-03** | Manuscript Completeness | **MAJOR** | `reports/phase12_manuscript_draft.md` | Tables I, II, III, and IV are referenced in the narrative text (e.g., `**Table I**`), but the markdown tables themselves were not embedded inline in the draft file. | Embed Tables I, II, III, and IV directly into `reports/phase12_manuscript_draft.md` using the verified data from `reports/phase12_results_tables.md`. |
| **F-04** | Scientific Integrity / Caption | **MINOR** | `reports/phase12_manuscript_draft.md`, `manuscript_ieee.tex`, `scripts/generate_phase12_figures.py` | Figure 4 caption and narrative text could be misinterpreted as depicting a post-training learned attention weight map rather than an algorithmic morphological mask. | Explicitly update the caption and Section VI text to clarify that Figure 4 displays the algorithmic morphological prior $\mathbf{M}_{\text{PIL}}$ derived from SDO/HMI $B_r$, distinct from internal learned gating weights $\boldsymbol{\alpha}$. |
| **F-05** | Statistical Precision | **MINOR** | `reports/phase12_manuscript_draft.md`, `manuscript_ieee.tex` | Results section describes $p = 0.0452$ and $p = 0.0454$ as statistically significant without immediate qualification of the multiple-comparison Bonferroni boundary. | Add explicit in-place phrasing in Section VIII-A and VIII-B noting that while significant under unadjusted $\alpha=0.05$, the $p$-values are marginal when adjusted for multiple testing ($\alpha_{\text{Bonf}} = 0.025$). |
| **F-06** | Tooling / Infrastructure | **INFORMATIONAL** | Local Environment | The sandbox execution environment lacks TeX Live / `pdflatex` binaries, preventing local offline compilation to PDF. | Document that `manuscript_ieee.tex` requires compilation on an external TeX Live distribution or Overleaf with `IEEEtran.cls`. |

---

## 2. Detailed Remediation Plan & Proposed Code Edits

### Remediation for F-01: Insert Figure Environments in `manuscript_ieee.tex`
Insert the following figure environments at appropriate anchor positions:
1. **Figure 1 (Pipeline Architecture):** Spanning two columns (`figure*`) at the beginning of Section IV:
   ```latex
   \begin{figure*}[t]
   \centering
   \includegraphics[width=0.95\textwidth]{figures/phase12/fig1_overall_architecture.png}
   \caption{End-to-end CNN-BiLSTM solar flare prediction pipeline integrating 4-block CNN feature encoding, bidirectional LSTM sequence modeling, 18-parameter SHARP physical feature fusion, and PIL spatial attention.}
   \label{fig:architecture}
   \end{figure*}
   ```
2. **Figure 2 (BiLSTM Temporal Encoding):** Single column in Section IV-B:
   ```latex
   \begin{figure}[t]
   \centering
   \includegraphics[width=\columnwidth]{figures/phase12/fig2_temporal_processing.png}
   \caption{Bidirectional LSTM temporal encoding architecture showing chronological sequence unrolling and concatenation of forward terminal ($\overrightarrow{\mathbf{h}}_{T-1}$) and backward terminal ($\overleftarrow{\mathbf{h}}_0$) states.}
   \label{fig:temporal}
   \end{figure}
   ```
3. **Figure 3 (SHARP Feature Fusion):** Single column in Section V:
   ```latex
   \begin{figure}[t]
   \centering
   \includegraphics[width=\columnwidth]{figures/phase12/fig3_sharp_fusion.png}
   \caption{Multimodal fusion pathway: standardization of 18 physical SHARP parameters on training statistics, linear projection to 32 dimensions, and concatenation with the 128-dimensional sequential image representation.}
   \label{fig:sharp}
   \end{figure}
   ```
4. **Figure 4 (PIL Mask Prior):** Single column in Section VI:
   ```latex
   \begin{figure}[t]
   \centering
   \includegraphics[width=\columnwidth]{figures/phase12/fig4_pil_attention.png}
   \caption{Algorithmic Polarity Inversion Line (PIL) mask extraction from SDO/HMI Level-1.5 $B_r$ magnetogram (HARP 3563). (a) Scaled radial field $B_r$. (b) Binary morphological PIL mask derived from $\pm 150$G thresholds. (c) Spatial overlay of the inductive PIL prior onto the magnetogram. Note: Panels illustrate the algorithmic spatial prior $\mathbf{M}_{\text{PIL}}$, not post-training internal convolutional gating activations $\boldsymbol{\alpha}$.}
   \label{fig:pil}
   \end{figure}
   ```
5. **Figure 5 (Ablation Performance Bar Chart):** Single column in Section VIII-A:
   ```latex
   \begin{figure}[t]
   \centering
   \includegraphics[width=\columnwidth]{figures/phase12/fig5_ablation_performance.png}
   \caption{Architectural ablation performance on the full eligible test set across Variants A, B, C, and D (Mean $\pm$ 1 Std across 5 seeds for TSS, HSS, and PR-AUC).}
   \label{fig:ablation}
   \end{figure}
   ```
6. **Figure 6 (History Window Comparison):** Single column in Section VIII-D:
   ```latex
   \begin{figure}[t]
   \centering
   \includegraphics[width=\columnwidth]{figures/phase12/fig6_history_window.png}
   \caption{Forecast skill across observation window durations (24h, 48h, 72h) evaluated on the identical 691-sample common anchor test set.}
   \label{fig:history}
   \end{figure}
   ```
7. **Figure 7 (Confusion Matrices):** Spanning two columns (`figure*`) in Section VIII-E:
   ```latex
   \begin{figure*}[t]
   \centering
   \includegraphics[width=0.95\textwidth]{figures/phase12/fig7_confusion_matrices.png}
   \caption{Mean confusion matrices across 5 seeds evaluated on the 1,107-sample full test set for Variants A, B, C, and D, illustrating false alarm suppression via temporal sequence modeling and SHARP feature fusion.}
   \label{fig:confusion}
   \end{figure*}
   ```

### Remediation for F-02: Citation Linking in `manuscript_ieee.tex`
- In Section IV-A (Frame-Level 4-Block CNN Encoder):
  - *Current text:* `Each magnetogram frame ... is independently processed by a weight-shared 4-block 2D convolutional encoder:`
  - *Updated text:* `Each magnetogram frame ... is independently processed by a weight-shared 4-block 2D convolutional encoder \cite{lecun1998}:`
- In Section IV-B (Bidirectional LSTM Sequence Modeling):
  - *Current text:* `The sequence of frame embeddings ... is ingested by a Bidirectional LSTM with hidden state dimension $d_h = 64$ per direction.`
  - *Updated text:* `The sequence of frame embeddings ... is ingested by a Bidirectional LSTM \cite{hochreiter1997, schuster1997} with hidden state dimension $d_h = 64$ per direction.`
- In Section VI (PIL-Guided Spatial Attention):
  - *Current text:* `The mask is downsampled to match Block 4 ($4 \times 4$) and passed through a gating network:`
  - *Updated text:* `Drawing on spatial attention concepts from computer vision \cite{woo2018}, the mask is downsampled to match Block 4 ($4 \times 4$) and passed through a convolutional gating network:`

### Remediation for F-03: Embed Tables in `reports/phase12_manuscript_draft.md`
- In Section III-C, directly paste Markdown Table I (Dataset & Split Statistics).
- In Section VII-A, directly paste Markdown Table II (Architectural Ablation Performance).
- In Section VIII-D, directly paste Markdown Table III (Common 691-Sample History Comparison).
- In Section VIII-A, directly paste Markdown Table IV (Paired Significance Tests).

### Remediation for F-04: Caption Accuracy & PIL Attention Distinction
- Update `reports/phase12_manuscript_draft.md` and `manuscript_ieee.tex` Figure 4 caption to explicitly emphasize:  
  `Note: Panels illustrate the algorithmic morphological spatial prior $\mathbf{M}_{\text{PIL}}$ derived from physical flux thresholds, not internal post-training learned gating activations $\boldsymbol{\alpha}$.`

---

## 3. Pre-Application vs. Post-Application Verification Protocol

Once these documented edits are applied:
1. Re-run `scripts/audit_phase12_2.py` to confirm that:
   - All 21 references match (`citation_match == MATCH`).
   - All 7 figures are cited in LaTeX and have valid `\begin{figure}` environments.
   - All numerical assertions match 100% across both `.md` and `.tex`.
2. Confirm zero regressions in data provenance or unit tests (`pytest -q`).
