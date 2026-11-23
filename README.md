# Solar Flare Detection
### CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data

[![Tests](https://img.shields.io/badge/tests-60%20passed-brightgreen)]()
[![Paper](https://img.shields.io/badge/paper-IEEE%20format-blue)]()
[![Data](https://img.shields.io/badge/data-NASA%20SDO%2FHMI-orange)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()

A rigorous, leakage-free deep learning pipeline for 24-hour solar flare prediction using real NASA SDO/HMI magnetogram sequences, physical SHARP magnetic features, and Polarity Inversion Line (PIL) spatial attention — packaged as an IEEE conference paper.

---

## 📌 What This Project Does

Given the last 24 hours of real solar magnetogram images and magnetic measurements, the model predicts:

> **Will an M- or X-class solar flare occur in the next 24 hours?**

This is a binary classification task evaluated with operational space-weather metrics (TSS, HSS, PR-AUC, ROC-AUC).

---

## 🧠 Model Architecture

```
Magnetogram Sequence (T frames × 64×64 px)
        ↓
  ┌─────────────────────────┐
  │  4-Block CNN Encoder    │  ← Spatial feature extraction per frame
  └────────────┬────────────┘
               ↓
  ┌─────────────────────────┐     ┌──────────────────────┐
  │  Bidirectional LSTM     │ ←── │  18 SHARP Parameters │
  │  (temporal modeling)    │     │  (physics fusion)    │
  └────────────┬────────────┘     └──────────────────────┘
               ↓
  ┌─────────────────────────┐
  │  PIL Spatial Attention  │  ← Physics-guided spatial prior (±150G mask)
  └────────────┬────────────┘
               ↓
        Flare / No Flare
```

---

## 📊 Key Results

Evaluated on **1,107 test samples** (35 real M/X flares, Jan 2014), **5 seeds**, strict active-region-disjoint chronological splits:

| Variant | Architecture | TSS ↑ | PR-AUC ↑ |
|:---|:---|:---:|:---:|
| **A** | Single-frame CNN (baseline) | 0.588 ± 0.052 | 0.255 ± 0.046 |
| **B** | CNN + BiLSTM | 0.634 ± 0.057 | 0.333 ± 0.040 |
| **C** | CNN + BiLSTM + SHARP | 0.659 ± 0.044 | **0.454 ± 0.051** |
| **D** | CNN + BiLSTM + SHARP + PIL | 0.656 ± 0.046 | 0.451 ± 0.050 |

> **TSS** (True Skill Statistic): industry operational benchmark ≈ 0.50–0.55

**Statistical findings:**
- BiLSTM temporal modeling: PR-AUC improvement statistically significant (p=0.0452)
- SHARP feature fusion: largest PR-AUC gain (+0.121, p=0.0454)
- PIL attention: no statistically significant improvement (p=0.866)
- TSS improvements across all comparisons are **not statistically significant**

---

## 🗂️ Repository Structure

```
solar-flare-detection/
├── flare/                        # Core pipeline package
│   ├── data.py                   # Data loading, sequences, splits, leakage check
│   ├── models.py                 # CNN, BiLSTM, SHARP fusion, PIL attention
│   ├── train.py                  # Training loop, weighted BCE, threshold selection
│   ├── metrics.py                # TSS, HSS, FAR ratio, FPR, PR-AUC, ROC-AUC
│   └── pil.py                    # PIL mask extraction
├── configs/                      # One YAML per variant (A, B, C, D, D_48h, D_72h)
│   ├── A.yaml
│   ├── B.yaml
│   ├── C.yaml
│   ├── D.yaml
│   ├── D_48h.yaml
│   └── D_72h.yaml
├── tests/                        # 60 automated tests
│   ├── test_metrics.py           # Confusion matrix metric calculations
│   ├── test_leakage.py           # Data leakage detection
│   ├── test_windows.py           # Temporal window validation
│   └── test_download_integrity.py
├── scripts/                      # Utility and audit scripts
│   ├── generate_phase12_figures.py
│   ├── audit_phase12_2.py
│   └── audit_phase13.py
├── figures/phase12/              # 7 publication-quality figures (300 DPI)
│   ├── fig1_overall_architecture.png
│   ├── fig2_temporal_processing.png
│   ├── fig3_sharp_fusion.png
│   ├── fig4_pil_attention.png
│   ├── fig5_ablation_performance.png
│   ├── fig6_history_window.png
│   └── fig7_confusion_matrices.png
├── reports/                      # Full audit trail (Phases 7–13)
├── submission/                   # IEEE conference submission package
│   ├── manuscript_ieee.tex       # LaTeX source (IEEEtran, two-column)
│   ├── phase13_manuscript.pdf    # Compiled IEEE paper (5 pages)
│   ├── README_submission.md      # Compilation instructions
│   └── figures/phase12/          # Figure assets for LaTeX
├── PRD.md                        # Product Requirements Document
├── AGENTS.md                     # AI agent instructions and golden rules
└── pyproject.toml                # Project dependencies
```

> **Note:** `data/` (7.2 GB NASA FITS files) and `runs/` (model checkpoints) are gitignored. See **Data Setup** below.

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 2. Fetch Real NASA Data (requires JSOC email registration)
```bash
export JSOC_EMAIL=your@email.com
python -m flare fetch --start 2011-02-01 --end 2011-02-28   # training slice
python -m flare fetch --start 2012-03-01 --end 2012-03-28   # validation slice
python -m flare fetch --start 2014-01-01 --end 2014-01-28   # test slice
```

### 3. Build Sequences
```bash
python -m flare build --config configs/D.yaml
```

### 4. Train
```bash
python -m flare train --config configs/D.yaml --seed 0
```

### 5. Evaluate
```bash
python -m flare eval --run runs/D_24h/seed0
```

### 6. Aggregate Results
```bash
python -m flare report    # writes results/summary.csv
```

### 7. Run Tests
```bash
pytest -q   # 60 tests, all pass
```

---

## 📡 Dataset

| Split | Date | Active Regions | Samples (24h) | Flares |
|:---|:---:|:---:|:---:|:---:|
| **Training** | Feb 2011 | 20 ARs (HARP 355–394) | 597 | 37 |
| **Validation** | Mar 2012 | 40 ARs (HARP 1422–1510) | 1,030 | 43 |
| **Testing** | Jan 2014 | 42 ARs (HARP 3535–3685) | 1,107 | 35 |
| **Common anchor test** | Jan 2014 | 42 ARs | 691 | 25 |

**Strict guarantees:**
- Zero active-region overlap between any two splits
- Chronological ordering (train year < val year < test year)
- No synthetic padding — all real observed frames
- Automated leakage detection enforced by `check_leakage()` in `flare/data.py`

---

## 📐 Evaluation Metrics

| Metric | Formula | Notes |
|:---|:---|:---|
| TSS | Recall − FPR | Primary operational metric |
| HSS | 2(TP·TN − FP·FN) / [...] | Skill relative to random |
| FAR ratio | FP / (TP + FP) | False alarm ratio |
| FPR | FP / (FP + TN) | False positive rate |
| PR-AUC | Area under PR curve | Key for imbalanced datasets |
| ROC-AUC | Area under ROC curve | Overall discrimination |

Threshold τ* is tuned on **validation TSS only**, then frozen before any test evaluation.

---

## 📄 IEEE Paper

The full results are written up as an IEEE conference paper:

- **LaTeX source:** [`submission/manuscript_ieee.tex`](submission/manuscript_ieee.tex)
- **Compiled PDF:** [`submission/phase13_manuscript.pdf`](submission/phase13_manuscript.pdf)
- **Compilation:** `pdflatex manuscript_ieee.tex` (or upload to Overleaf)

The paper includes 5 tables, 7 figures, 21 verified references, and a complete statistical limitations section.

---

## 🔬 Reproducibility

All 30 experimental runs (6 configs × 5 seeds) are fully reproducible:
- Random seeds: `{0, 1, 2, 3, 4}` applied to Python, NumPy, PyTorch, and DataLoader workers
- Class weights computed strictly from training labels
- Thresholds frozen before test evaluation
- 60 automated tests guard metrics, leakage, and window construction

---

## ⚠️ Known Limitations

- Results limited to Solar Cycle 24 (2011–2014); generalization to Cycle 25 unverified
- 60% of positive test events originate from one super-active region (HARP 3563 / NOAA AR 11967)
- Consecutive 6-hour windows share 75% of their forecast horizon (non-i.i.d. test samples)
- 5 seeds measure **optimization variability**, not population-level uncertainty
- TSS improvements across all RQs are not statistically significant at α = 0.05

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 📚 Citation

If you use this work, please cite:

```bibtex
@inproceedings{solarflare2026,
  title     = {CNN-BiLSTM Solar Flare Prediction Using Spatio-Temporal 
               Magnetogram Sequences and Physical Magnetic Features},
  author    = {Anonymous Authors},
  booktitle = {IEEE Conference on [TBD]},
  year      = {2026}
}
```

---

*Built with real NASA SDO/HMI data. All results verified by independent audit. No metrics were fabricated.*
