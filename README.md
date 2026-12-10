<div align="center">

# ☀️ Solar Flare Detection
### Physics-Informed CNN-BiLSTM for 24-Hour M/X-Class Solar Flare Prediction

[![Tests](https://img.shields.io/badge/tests-60%20passed-2ea44f?style=for-the-badge&logo=pytest&logoColor=white)](#)
[![Paper](https://img.shields.io/badge/paper-IEEE%20Conference-00629B?style=for-the-badge&logo=ieee&logoColor=white)](submission/phase13_manuscript.pdf)
[![Data](https://img.shields.io/badge/NASA%20SDO%2FHMI-Real%20Magnetograms-FC3D21?style=for-the-badge&logo=nasa&logoColor=white)](#)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](#-interactive-dashboard)
[![License](https://img.shields.io/badge/license-MIT-blue?style=for-the-badge)](#)

*A leakage-free deep learning pipeline combining **NASA SDO/HMI magnetogram sequences**, **18 physical SHARP magnetic parameters**, and **Polarity Inversion Line (PIL) spatial attention** — complete with an interactive Streamlit dashboard and IEEE manuscript.*

</div>

---

## 🎯 Overview

Given the past **24 hours** of solar active-region magnetogram images and magnetic field telemetry, the model answers:

> **Will an M- or X-class solar flare occur in the next 24 hours?**

Evaluated with operational space-weather skill scores (**TSS**, **HSS**, **PR-AUC**, **ROC-AUC**) under strict **active-region-disjoint, chronological splits** to eliminate temporal and spatial data leakage.

---

## 🧠 Architecture

```text
Magnetogram Sequence (T frames × 64×64 px)
        │
        ▼
┌───────────────────────────┐
│    4-Block CNN Encoder    │  ◀── Spatial feature extraction per frame
└─────────────┬─────────────┘
              │
              ▼
┌───────────────────────────┐      ┌───────────────────────────┐
│    Bidirectional LSTM     │ ◀─── │   18 SHARP Parameters     │
│    (Temporal Modeling)    │      │   (Physics Telemetry)     │
└─────────────┬─────────────┘      └───────────────────────────┘
              │
              ▼
┌───────────────────────────┐
│   PIL Spatial Attention   │  ◀── Physics-guided prior (±150 G mask)
└─────────────┬─────────────┘
              │
              ▼
    M/X-Class Flare Probability
```

---

## 📊 Key Results

Evaluated on **1,107 test samples** (35 real M/X flares, Jan 2014) across **5 random seeds**:

| Variant | Architecture | TSS ↑ | PR-AUC ↑ |
| :--- | :--- | :---: | :---: |
| **A** | Single-frame CNN (baseline) | `0.588 ± 0.052` | `0.255 ± 0.046` |
| **B** | CNN + BiLSTM | `0.634 ± 0.057` | `0.333 ± 0.040` |
| **C** | CNN + BiLSTM + SHARP | **`0.659 ± 0.044`** | **`0.454 ± 0.051`** |
| **D** | CNN + BiLSTM + SHARP + PIL | `0.656 ± 0.046` | `0.451 ± 0.050` |

> **Operational Benchmark:** Standard space-weather TSS typically ranges around `0.50–0.55`.

**Statistical Takeaways:**
- **BiLSTM Temporal Modeling:** Significant PR-AUC gain over single-frame CNN (*p = 0.0452*).
- **SHARP Physics Fusion:** Largest PR-AUC boost (+0.121, *p = 0.0454*).
- **PIL Spatial Attention:** Comparable performance to Variant C (*p = 0.866*).

---

## 🗂️ Repository Structure

```text
solar-flare-detection/
├── flare/                     # Core ML package (data, models, pil, train, metrics)
├── app/                       # Interactive Streamlit dashboard & UI components
├── configs/                   # YAML configs for variants (A, B, C, D, D_48h, D_72h, E_*)
├── experiments/               # Ablation & improvement experiment outputs
├── model_export/              # Exported C_24h & D_24h checkpoints for inference
├── notebooks/                 # Google Colab benchmark & acquisition notebooks
├── scripts/                   # Organized utility scripts
│   ├── data/                  # JSOC/HMI fetching & preprocessing
│   ├── train/                 # Training suites & baseline reproduction
│   ├── audit/                 # Data integrity, phase audits & bootstrap CI
│   ├── reports/               # Figure, PDF & report generators
│   ├── colab/                 # Colab packaging & worker scripts
│   └── legacy/                # Archived one-off scripts
├── reports/                   # Audit trail organized by phase (phase7/ .. phase13/)
├── results/                   # Benchmark CSVs, metrics & summary tables
├── submission/                # IEEE conference paper (LaTeX, PDF & 300-DPI figures)
├── docs/                      # Project documentation (.docx)
├── tests/                     # 60 automated unit & leakage tests
└── pyproject.toml             # Package & dependency configuration
```

> **Note:** Large raw FITS datasets (`data/`) and full training runs (`runs/`) are gitignored.

---

## 🚀 Quick Start

### 1. Environment Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 2. Fetch Real NASA SDO/HMI Data
Requires a registered [JSOC](http://jsoc.stanford.edu/) email:
```bash
export JSOC_EMAIL=your@email.com
python -m flare fetch --start 2011-02-01 --end 2011-02-28   # Train slice
python -m flare fetch --start 2012-03-01 --end 2012-03-28   # Validation slice
python -m flare fetch --start 2014-01-01 --end 2014-01-28   # Test slice
```

### 3. Build, Train & Evaluate
```bash
python -m flare build --config configs/D.yaml
python -m flare train --config configs/D.yaml --seed 0
python -m flare eval --run runs/D_24h/seed0
python -m flare report
```

---

## 🖥️ Interactive Dashboard

Launch the Streamlit app for live magnetogram inspection, inference, and model validation:
```bash
streamlit run app/streamlit_app.py
```

---

## 🧪 Running Tests

```bash
pytest
```
Includes **60 automated tests** covering confusion-matrix metrics, temporal windowing, FITS integrity, and strict active-region leakage checks.

---

## 📄 IEEE Manuscript

The full 5-page IEEE conference paper is available at [`submission/phase13_manuscript.pdf`](submission/phase13_manuscript.pdf), with LaTeX source in [`submission/manuscript_ieee.tex`](submission/manuscript_ieee.tex) and publication figures in [`submission/figures/`](submission/figures/).
