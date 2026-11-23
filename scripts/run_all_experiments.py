#!/usr/bin/env python3
"""Run all model variants (A, B, C, D, E_48, E_72) across seeds and generate summary.csv."""

import os
import sys
import subprocess
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

configs = [
    ("configs/A.yaml", [0, 1, 2]),
    ("configs/B.yaml", [0, 1, 2]),
    ("configs/C.yaml", [0, 1, 2]),
    ("configs/D.yaml", [0, 1, 2]),
    ("configs/E_48.yaml", [0, 1, 2]),
    ("configs/E_72.yaml", [0, 1, 2]),
]

def run_cmd(cmd):
    print(f"\n>>> Running: {cmd}")
    res = subprocess.run(cmd, shell=True, check=True)
    return res

def main():
    print("=== STARTING FULL BENCHMARK EXPERIMENT SUITE ===")
    
    current_built_window = None

    for cfg_path, seeds in configs:
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        
        variant = cfg.get("variant")
        window = cfg.get("window_hours", 24)
        run_variant_name = f"{variant}_{window}h"
        if "E_48" in cfg_path:
            run_variant_name = f"E_48h"
        elif "E_72" in cfg_path:
            run_variant_name = f"E_72h"

        print(f"\n=======================================================")
        print(f"Config: {cfg_path} -> Variant: {run_variant_name}")
        print(f"=======================================================")

        # Build dataset if window changed
        if current_built_window != window:
            print(f"Rebuilding dataset for window_hours={window}...")
            run_cmd(f".venv/bin/python -m flare build --config {cfg_path}")
            current_built_window = window

        for seed in seeds:
            run_dir = f"runs/{variant}_{window}h/seed{seed}"
            print(f"\n--- Training {variant} (window {window}h, seed {seed}) ---")
            run_cmd(f".venv/bin/python -m flare train --config {cfg_path} --seed {seed}")
            
            print(f"--- Evaluating {run_dir} ---")
            run_cmd(f".venv/bin/python -m flare eval --run {run_dir}")

    print("\n=======================================================")
    print("Generating final summary report...")
    run_cmd(".venv/bin/python -m flare report")
    print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
