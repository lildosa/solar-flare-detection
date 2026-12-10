# Google Colab Setup and Execution Guide
**Project:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Task:** Hardware Benchmarking of Pretrained Deep Learning Checkpoints on Google Colab

---

## 1. Executive Summary

This guide outlines the step-by-step procedure for deploying and benchmarking the pre-trained solar flare prediction models in Google Colab. The benchmark measures deployment and inference performance (model loading time, inference latency, throughput, memory consumption, CPU vs. GPU performance, prediction consistency, and classification metrics) across all six architectural variants:
1. **A_24h** – Single-frame CNN (24h anchor)
2. **B_24h** – CNN-BiLSTM temporal sequence (4 frames, 24h)
3. **C_24h** – CNN-BiLSTM + SHARP feature fusion (18 parameters)
4. **D_24h** – CNN-BiLSTM + SHARP + PIL spatial attention (4 frames)
5. **D_48h** – CNN-BiLSTM + SHARP + PIL spatial attention (8 frames, 48h)
6. **D_72h** – CNN-BiLSTM + SHARP + PIL spatial attention (12 frames, 72h)

**Integrity Guarantee:** This environment executes strictly in external evaluation mode (`torch.inference_mode()`). No models are trained or fine-tuned. Checkpoint weights and frozen prediction thresholds are unaltered. Preprocessing strictly utilizes real SDO/HMI physical observations with zero synthetic substitutes.

---

## 2. Directory Structure on Google Drive

To ensure zero hardcoded path dependencies and frictionless execution, unpack the provided transfer package (`colab_package/SolarFlareBenchmark.zip`) into your Google Drive root or working folder.

### Expected Google Drive Directory Layout:
```text
MyDrive/
└── SolarFlareBenchmark/
    ├── notebooks/
    │   └── phase13_colab_benchmark.ipynb       # The benchmark notebook
    ├── checkpoints/
    │   ├── A_24h/seed0/model.pt ... seed4/model.pt
    │   ├── B_24h/seed0/model.pt ... seed4/model.pt
    │   ├── C_24h/seed0/model.pt ... seed4/model.pt
    │   ├── D_24h/seed0/model.pt ... seed4/model.pt
    │   ├── D_48h/seed0/model.pt ... seed4/model.pt
    │   └── D_72h/seed0/model.pt ... seed4/model.pt
    ├── configs/
    │   ├── A_24h.yaml, B_24h.yaml, C_24h.yaml
    │   ├── D_24h.yaml, D_48h.yaml, D_72h.yaml
    ├── source/
    │   └── flare/
    │       ├── __init__.py
    │       ├── models.py                       # Exact PyTorch architectures
    │       ├── pil.py                          # Morphological PIL mask generator
    │       ├── data.py                         # SolarFlareDataset & sequence builder
    │       ├── metrics.py                      # Canonical Table II metrics
    │       └── train.py                        # Training utilities
    ├── test_data/
    │   ├── test_common_691.json                # 691 held-out test sequence anchors
    │   ├── sharp_frames.csv                    # 18 physical magnetic parameters
    │   └── real_hmi/                           # Real SDO/HMI Br 64x64 float32 cutouts
    │       ├── real_ar_*.npy (1,263 files)
    ├── thresholds/
    │   ├── A_24h/seed0/threshold.json ...
    │   └── ...
    └── results/                                # Output directory for metrics & figures
        ├── figures/
        ├── benchmark_summary.csv
        ├── inference_latency.csv
        ├── throughput.csv
        ├── memory_usage.csv
        ├── prediction_consistency.csv
        ├── evaluation_metrics.csv
        ├── environment_info.json
        └── benchmark_report.md
```

---

## 3. Step-by-Step Execution Instructions

### Step 1: Upload Transfer Package to Google Drive
1. Locate `colab_package/SolarFlareBenchmark.zip` (55 MB) generated in this repository.
2. Open [Google Drive](https://drive.google.com).
3. Upload `SolarFlareBenchmark.zip` directly to `My Drive` (or your chosen subdirectory).
4. Extract the archive so that the folder `SolarFlareBenchmark` is at `/content/drive/MyDrive/SolarFlareBenchmark`.
   *(Tip: You can extract it directly in Colab using `!unzip -q /content/drive/MyDrive/SolarFlareBenchmark.zip -d /content/drive/MyDrive/`)*.

### Step 2: Open the Notebook in Google Colab
1. Navigate to [Google Colab](https://colab.research.google.com).
2. Click **File** > **Open notebook** > Select **Google Drive** tab.
3. Browse to `MyDrive/SolarFlareBenchmark/notebooks/phase13_colab_benchmark.ipynb` (or upload `notebooks/phase13_colab_benchmark.ipynb` from your computer).

### Step 3: Hardware Runtime Selection
1. In the Colab menu bar, click **Runtime** > **Change runtime type**.
2. Under **Hardware accelerator**, select **T4 GPU** (or A100/V100 if Colab Pro is available).
   *(Note: The notebook also fully supports CPU runtime if no GPU quota is available).*
3. Click **Save**.

### Step 4: Run the Benchmark Notebook
1. Select **Runtime** > **Run all** (or execute cells sequentially with `Shift + Enter`).
2. In **Section 2**, grant Colab permission to mount your Google Drive when prompted.
3. The notebook will automatically:
   - Audit the runtime environment (Python, PyTorch, CUDA, GPU model, VRAM).
   - Detect project directories and resolve all data paths.
   - Audit dependencies and import the repository package `flare`.
   - Instantiate and load all 6 model configurations (`A_24h`, `B_24h`, `C_24h`, `D_24h`, `D_48h`, `D_72h`).
   - Validate physical data integrity on real SDO/HMI test frames.
   - Run latency benchmarking (warmup + 100 timed iterations) with CUDA synchronization.
   - Profile multi-batch throughput ($B \in \{1, 4, 8, 16\}$).
   - Measure VRAM allocation and peak memory usage.
   - Execute inference across all 691 test samples to assess prediction consistency and compute canonical Table II metrics (TSS, HSS, FPR, FAR, PR-AUC, ROC-AUC).
   - Generate and display publication-quality comparative figures.
   - Export structured CSV and Markdown reports to `/content/drive/MyDrive/SolarFlareBenchmark/results/`.

---

## 4. Verification of Exported Artifacts

Upon completion of Cell 10, the following deliverables will be written to `SolarFlareBenchmark/results/`:

| Artifact | Format | Description |
|---|---|---|
| `environment_info.json` | JSON | Hardware specifications, OS, Python/PyTorch/CUDA versions |
| `benchmark_summary.csv` | CSV | Combined latency, throughput, and VRAM utilization |
| `inference_latency.csv` | CSV | Latency metrics (mean, median, P95, P99) per model |
| `throughput.csv` | CSV | Throughput (samples/sec) across batch sizes 1, 4, 8, 16 |
| `memory_usage.csv` | CSV | GPU allocated, peak VRAM, reserved VRAM, and RAM usage |
| `prediction_consistency.csv` | CSV | Probability distributions, positive rates, and threshold alignment |
| `evaluation_metrics.csv` | CSV | Exact Table II scientific metrics (TSS, HSS, Recall, Precision, FPR, FAR) |
| `benchmark_report.md` | Markdown | Comprehensive benchmark report |
| `figures/*.png` | PNG (300 DPI) | Latency, throughput, loading time, and skill comparison charts |

---

## 5. Troubleshooting & FAQ

- **Q: Drive mounting prompt doesn't appear or times out.**  
  *Fix:* If using Colab without Drive mounting, set `BENCHMARK_ROOT = "/content/SolarFlareBenchmark"` in Cell 2 and upload the folder directly to the local Colab disk.
- **Q: Out of Memory (OOM) on batch size 16.**  
  *Fix:* All models in this repository are compact (< 360k parameters) and require < 50 MB VRAM even at batch size 16. However, if running on a shared GPU with low memory, the script automatically catches OOM exceptions and continues.
- **Q: Are predictions identical across CPU and GPU?**  
  *Fix:* Floating-point convolution and BLAS operations on CUDA vs. CPU have micro-variations ($\approx 10^{-6}$), but prediction correlation exceeds $r > 0.9999$ and binary classifications with frozen thresholds match.
