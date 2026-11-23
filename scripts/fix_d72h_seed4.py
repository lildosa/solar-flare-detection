"""
One-shot script to derive threshold for D_72h/seed4 and run eval.
The model.pt exists but threshold.json was lost to server restart.
"""
import sys, json, torch, numpy as np, yaml
from pathlib import Path
from torch.utils.data import DataLoader
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from flare.models import SolarFlarePredictor
from flare.data import SolarFlareDataset
from flare.train import find_optimal_threshold, eval_run

RUN_DIR = Path("runs/D_72h/seed4")
PROC_DIR = Path("data/processed")
RAW_DIR = Path("data/raw")

with open(RUN_DIR / "config.yaml") as f:
    cfg = yaml.safe_load(f)

variant = cfg.get("variant", "D")
window_h = cfg.get("window_hours", 72)
batch_size = int(cfg.get("batch_size", 32))
use_pil = bool(cfg.get("use_pil_attention", False) or variant == "D")
use_sharp = bool(cfg.get("use_sharp_fusion", False) or variant in ["C", "D"])

print(f"Config: variant={variant} window={window_h}h use_pil={use_pil} use_sharp={use_sharp}")

frames_df = pd.read_csv(RAW_DIR / "sharp_frames.csv")

# Build scaler from training set
train_df = pd.read_json(PROC_DIR / f"train_{window_h}h.json")
train_ds = SolarFlareDataset(
    train_df, frames_df, raw_dir=RAW_DIR,
    use_pil_attention=use_pil, use_sharp_fusion=use_sharp,
)
scaler = (train_ds.sharp_mean, train_ds.sharp_std)
print(f"Train set: {len(train_df)} samples")

# Val set
val_df = pd.read_json(PROC_DIR / f"val_{window_h}h.json")
val_ds = SolarFlareDataset(
    val_df, frames_df, raw_dir=RAW_DIR, sharp_scaler=scaler,
    use_pil_attention=use_pil, use_sharp_fusion=use_sharp,
)
val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
print(f"Val set: {len(val_df)} samples")

device = torch.device("cpu")
model = SolarFlarePredictor(
    variant=variant, use_sharp_fusion=use_sharp, use_pil_attention=use_pil,
).to(device)
model.load_state_dict(torch.load(RUN_DIR / "model.pt", map_location=device))
model.eval()
print("Model loaded from model.pt")

val_probs, val_labels = [], []
with torch.no_grad():
    for batch in val_loader:
        images = batch["images"].to(device)
        sharp = batch["sharp"].to(device)
        pil = batch["pil"].to(device) if use_pil else None
        labels = batch["label"].to(device)
        logits = model(images, sharp, pil)
        probs = torch.sigmoid(logits).cpu().numpy()
        val_probs.extend(probs)
        val_labels.extend(labels.cpu().numpy())

val_probs = np.array(val_probs)
val_labels = np.array(val_labels)

best_threshold, val_tss = find_optimal_threshold(val_labels, val_probs)
print(f"Optimal val threshold: {best_threshold:.4f}  Val TSS: {val_tss:.4f}")

thresh_data = {"threshold": best_threshold, "val_tss": val_tss}
with open(RUN_DIR / "threshold.json", "w") as f:
    json.dump(thresh_data, f, indent=2)
print("threshold.json written")

# Now run full eval
print("\nRunning eval_run...")
metrics = eval_run(RUN_DIR)
print(f"Full Test TSS: {metrics.get('tss', 'N/A'):.4f}")
print(f"Full Test HSS: {metrics.get('hss', 'N/A'):.4f}")
print(f"Full PR-AUC:   {metrics.get('pr_auc', 'N/A'):.4f}")
print("Done.")
