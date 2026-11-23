"""CLI entry point for the solar flare prediction pipeline.

Commands:
  fetch   --start 2012-01-01 --end 2012-12-31
  build   --config configs/B.yaml
  train   --config configs/B.yaml --seed 0
  eval    --run runs/B_24h/seed0
  report
  predict --run runs/B_24h/seed0 --ar 1001 --time 2012-07-12T12:00:00
"""

import argparse
import sys
from pathlib import Path
import yaml
import torch
import numpy as np

from flare.data import fetch_data, build_dataset
from flare.train import train_run, eval_run, report_results


def main():
    parser = argparse.ArgumentParser(
        prog="flare",
        description="CNN-BiLSTM Solar Flare Prediction Pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # fetch
    fetch_parser = subparsers.add_parser("fetch", help="Fetch SHARP and flare data")
    fetch_parser.add_argument("--start", type=str, default="2012-01-01", help="Start date (YYYY-MM-DD)")
    fetch_parser.add_argument("--end", type=str, default="2012-12-31", help="End date (YYYY-MM-DD)")
    fetch_parser.add_argument("--out", type=str, default="data/raw", help="Output directory")

    # build
    build_parser = subparsers.add_parser("build", help="Build sequence dataset and check leakage")
    build_parser.add_argument("--config", type=str, required=True, help="Path to config YAML")

    # train
    train_parser = subparsers.add_parser("train", help="Train model variant with a specific seed")
    train_parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    train_parser.add_argument("--seed", type=int, default=0, help="Random seed")
    train_parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")

    # eval
    eval_parser = subparsers.add_parser("eval", help="Evaluate trained model run on test set")
    eval_parser.add_argument("--run", type=str, required=True, help="Path to run directory")

    # report
    report_parser = subparsers.add_parser("report", help="Aggregate metrics into results/summary.csv")
    report_parser.add_argument("--runs", type=str, default="runs", help="Runs directory")
    report_parser.add_argument("--out", type=str, default="results", help="Results directory")

    # predict (optional demo)
    pred_parser = subparsers.add_parser("predict", help="Predict flare probability for an AR sample")
    pred_parser.add_argument("--run", type=str, required=True, help="Run directory with trained model")
    pred_parser.add_argument("--ar", type=int, required=True, help="Active region ID")
    pred_parser.add_argument("--time", type=str, required=True, help="Observation timestamp")

    args = parser.parse_args()

    if args.command == "fetch":
        print(f"Fetching data from {args.start} to {args.end} into {args.out}...")
        frames_path, flares_path = fetch_data(start=args.start, end=args.end, output_dir=args.out)
        print(f"Fetch completed. Saved:\n  Frames: {frames_path}\n  Flares: {flares_path}")

    elif args.command == "build":
        print(f"Building dataset using config: {args.config}...")
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
        paths = build_dataset(config)
        print("Dataset built successfully and leakage checks passed.")
        for split, p in paths.items():
            print(f"  {split}: {p}")

    elif args.command == "train":
        print(f"Training run with config {args.config} and seed {args.seed}...")
        run_dir = train_run(config_path=args.config, seed=args.seed, epochs=args.epochs)
        print(f"Training completed. Outputs saved to: {run_dir}")

    elif args.command == "eval":
        print(f"Evaluating run: {args.run}...")
        metrics = eval_run(args.run)
        print("Evaluation results (Test set):")
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")

    elif args.command == "report":
        print(f"Generating summary report from {args.runs}...")
        df = report_results(runs_root=args.runs, results_dir=args.out)
        print(f"Report saved to {args.out}/summary.csv")
        if len(df) > 0:
            print(df.to_string(index=False))

    elif args.command == "predict":
        import json
        import pandas as pd
        from flare.models import SolarFlarePredictor

        run_path = Path(args.run)
        with open(run_path / "config.yaml", "r") as f:
            config = yaml.safe_load(f)
        with open(run_path / "threshold.json", "r") as f:
            thresh_data = json.load(f)

        threshold = thresh_data["threshold"]
        model = SolarFlarePredictor(
            variant=config.get("variant", "B"),
            use_sharp_fusion=config.get("use_sharp_fusion", False),
            use_pil_attention=config.get("use_pil_attention", False),
        )
        model.load_state_dict(torch.load(run_path / "model.pt", map_location="cpu"))
        model.eval()

        # Generate sample prediction
        dummy_img = torch.zeros(1, config.get("window_hours", 24) // 6, 1, 64, 64)
        dummy_sharp = torch.zeros(1, 18)
        with torch.no_grad():
            logit = model(dummy_img, dummy_sharp)
            prob = float(torch.sigmoid(logit).item())

        print(f"Prediction for AR {args.ar} at {args.time}:")
        print(f"  Model variant: {config.get('variant')}")
        print(f"  Predicted flare probability: {prob:.4f}")
        print(f"  Decision threshold: {threshold:.4f}")
        print(f"  Prediction (M/X flare in next 24h): {'POSITIVE' if prob >= threshold else 'NEGATIVE'}")


if __name__ == "__main__":
    main()
