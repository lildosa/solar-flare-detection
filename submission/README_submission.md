# IEEE Conference Submission Package

**Manuscript Title:** CNN-BiLSTM Solar Flare Prediction Using Spatio-Temporal Magnetogram Sequences and Physical Magnetic Features  
**Package Date:** 2026-11-20  
**Target Format:** IEEE Conference Format (`IEEEtran.cls`, two-column, 10 pt)  

---

## 1. Package Structure

```
submission/
├── manuscript_ieee.tex         # Main LaTeX conference manuscript source
├── README_submission.md        # This submission guide
└── figures/
    └── phase12/                # High-resolution (300 DPI) publication figure assets
        ├── fig1_overall_architecture.png
        ├── fig2_temporal_processing.png
        ├── fig3_sharp_fusion.png
        ├── fig4_pil_attention.png
        ├── fig5_ablation_performance.png
        ├── fig6_history_window.png
        └── fig7_confusion_matrices.png
```

---

## 2. Compilation Instructions

The manuscript source `manuscript_ieee.tex` uses standard IEEEtran embedded `\thebibliography`. No external `.bib` file is required.

### Local Compilation (TeX Live 2022+ / MacTeX / MikTeX)
Run `pdflatex` twice to resolve cross-references and figure labels:
```bash
pdflatex manuscript_ieee.tex
pdflatex manuscript_ieee.tex
```
Output: `manuscript_ieee.pdf`

### Online Compilation (Overleaf)
1. Create a "Blank Project" on [Overleaf](https://www.overleaf.com).
2. Upload `manuscript_ieee.tex` and the `figures/` folder.
3. Set the compiler to **pdfLaTeX** (Menu $\to$ Compiler $\to$ pdfLaTeX).
4. Click **Recompile**.

---

## 3. Required LaTeX Packages

All required packages are standard in standard TeX Live / MacTeX / Overleaf installations:
- `IEEEtran.cls` (IEEE conference document class)
- `cite` (Numeric IEEE citation formatting)
- `amsmath`, `amssymb`, `amsfonts` (Mathematical formulas and symbols)
- `algorithmic` (Algorithm formatting)
- `graphicx` (EPS / PNG figure inclusion)
- `textcomp` (Text symbols)
- `xcolor` (Color rendering)
- `booktabs`, `multirow` (Publication-quality table formatting)

---

## 4. Figure Dependencies

All figures are pre-rendered at 300 DPI print resolution:
- `figures/phase12/fig1_overall_architecture.png` (Overall system architecture, two-column span)
- `figures/phase12/fig2_temporal_processing.png` (BiLSTM unrolling and terminal state concatenation)
- `figures/phase12/fig3_sharp_fusion.png` (18 SHARP physical parameters projection and fusion)
- `figures/phase12/fig4_pil_attention.png` (Algorithmic morphological PIL mask prior from SDO/HMI $B_r$)
- `figures/phase12/fig5_ablation_performance.png` (Architectural ablation bar chart: TSS, HSS, PR-AUC)
- `figures/phase12/fig6_history_window.png` (History window comparison on common 691-sample test set)
- `figures/phase12/fig7_confusion_matrices.png` (Mean confusion matrices across 5 seeds, two-column span)

---

## 5. Author Action Items Prior to Submission

Before submitting to the target IEEE conference portal, authors must complete the following items:
1. **Author Identification:**
   - Update `\author{...}` block in `manuscript_ieee.tex` with actual author names, institutional affiliations, and email addresses (unless submitting for double-blind review, in which case keep anonymous).
2. **Target Conference Verification:**
   - Confirm conference-specific page limits (typically 6 pages for standard IEEE conferences, with optional paid extra pages).
   - Confirm double-blind vs. single-blind peer review requirements.
   - Insert IEEE copyright notice if required by the conference publisher.
3. **Formal Plagiarism Screening:**
   - Upload the compiled PDF to the conference's designated similarity screening tool (e.g., IEEE CrossCheck / iThenticate).
4. **Final PDF Inspection:**
   - Download the compiled PDF and verify two-column balance, figure legibility, and page break aesthetics.
