#!/usr/bin/env python3
"""
Prepares the minimal Google Drive transfer package for Colab benchmarking:
MyDrive/SolarFlareBenchmark/
  checkpoints/
  source/
  configs/
  test_data/
  thresholds/
  results/
"""

import os
import shutil
import json
import zipfile
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = REPO_ROOT / "colab_package/SolarFlareBenchmark"

def main():
    if BASE_DIR.exists():
        shutil.rmtree(BASE_DIR)

    BASE_DIR.mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "checkpoints").mkdir()
    (BASE_DIR / "source").mkdir()
    (BASE_DIR / "configs").mkdir()
    (BASE_DIR / "test_data/real_hmi").mkdir(parents=True)
    (BASE_DIR / "thresholds").mkdir()
    (BASE_DIR / "results").mkdir()

    # 1. Source
    shutil.copytree(REPO_ROOT / "flare", BASE_DIR / "source/flare")

    # 2. Configs
    for c in ["A.yaml", "B.yaml", "C.yaml", "D.yaml", "D_48h.yaml", "D_72h.yaml"]:
        cfg_path = REPO_ROOT / f"configs/{c}"
        if cfg_path.exists():
            shutil.copy(cfg_path, BASE_DIR / "configs")

    # 3. Checkpoints & Thresholds (Seeds 0-4 for all 6 configs)
    for cfg in ["A_24h", "B_24h", "C_24h", "D_24h", "D_48h", "D_72h"]:
        for s in range(5):
            ckpt_src = REPO_ROOT / f"runs/{cfg}/seed{s}/model.pt"
            thresh_src = REPO_ROOT / f"runs/{cfg}/seed{s}/threshold.json"
            
            dst_ckpt_dir = BASE_DIR / f"checkpoints/{cfg}/seed{s}"
            dst_thresh_dir = BASE_DIR / f"thresholds/{cfg}/seed{s}"
            dst_ckpt_dir.mkdir(parents=True, exist_ok=True)
            dst_thresh_dir.mkdir(parents=True, exist_ok=True)
            
            if ckpt_src.exists():
                shutil.copy(ckpt_src, dst_ckpt_dir / "model.pt")
            if thresh_src.exists():
                shutil.copy(thresh_src, dst_thresh_dir / "threshold.json")

    # 4. Test Data: test_common_691.json + sharp_frames.csv + required real Br .npy files
    shutil.copy(REPO_ROOT / "data/processed/test_common_691.json", BASE_DIR / "test_data/test_common_691.json")
    shutil.copy(REPO_ROOT / "data/raw/sharp_frames.csv", BASE_DIR / "test_data/sharp_frames.csv")

    with open(REPO_ROOT / "data/processed/test_common_691.json") as f:
        samples = json.load(f)

    copied_frames = 0
    for s in samples:
        ar = s["ar_id"]
        for ft in s["frames"]:
            ts = pd.to_datetime(ft).strftime("%Y%m%d_%H%M%S")
            fname = f"real_ar_{ar}_{ts}_Br.npy"
            src_p = REPO_ROOT / f"data/processed/real_hmi/{fname}"
            dst_p = BASE_DIR / f"test_data/real_hmi/{fname}"
            if src_p.exists() and not dst_p.exists():
                shutil.copy(src_p, dst_p)
                copied_frames += 1

    print(f"Copied {copied_frames} unique Br files to test_data/real_hmi")

    # 5. Create ZIP archive
    zip_path = REPO_ROOT / "colab_package/SolarFlareBenchmark.zip"
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in BASE_DIR.rglob("*"):
            if file.is_file():
                zf.write(file, arcname=file.relative_to(BASE_DIR.parent))

    print(f"Created ZIP: {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} MB)")

if __name__ == "__main__":
    main()
