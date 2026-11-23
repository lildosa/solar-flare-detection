#!/usr/bin/env python3
"""Phase 8: Full SDO/HMI Dataset Acquisition and Preprocessing Engine.

Features:
- Batches export requests up to 50 active-region records per DRMS query.
- Atomic JSON checkpointing with crash recovery (data/raw/hmi/checkpoint.json).
- Astropy validation for every downloaded FITS file before marking complete.
- Duplicate prevention (skips existing valid files).
- Rate-limiting (inter-batch delays) to protect Stanford JSOC export queues.
- Real-time logging of progress, failed records, and validation metrics.
- Seamless preprocessing to 64x64 with post-interpolation boundary masking.
"""

import os
import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import zoom
import drms
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")
EMAIL = os.environ.get("JSOC_EMAIL")
assert EMAIL, "JSOC_EMAIL must be set in .env"

TARGET_SERIES = "hmi.sharp_cea_720s"
REQUIRED_SEGMENTS = [
    "magnetogram",
    "Br",
    "Bp",
    "Bt",
    "bitmap",
    "continuum",
    "Dopplergram",
]

RAW_HMI_DIR = PROJECT_ROOT / "data" / "raw" / "hmi"
PROC_HMI_DIR = PROJECT_ROOT / "data" / "processed" / "real_hmi"
REPORTS_DIR = PROJECT_ROOT / "reports"
CHECKPOINT_PATH = RAW_HMI_DIR / "checkpoint.json"
MANIFEST_PATH = REPORTS_DIR / "phase8_acquisition_manifest.csv"

# Surface area of native CEA pixel (Bobra et al. 2014)
# R_sun = 6.96e10 cm, cdelt = 0.03 deg = 0.03 * pi / 180 rad
CDELT_RAD = 0.03 * np.pi / 180.0
R_SUN_CM = 6.96e10
PIXEL_AREA_NATIVE_CM2 = (R_SUN_CM * CDELT_RAD) ** 2  # ~1.328054e15 cm^2


def validate_fits_file(file_path: Path) -> bool:
    """Verify FITS file exists, is non-trivial size, and is readable by Astropy with 2D data."""
    if not file_path.exists() or file_path.stat().st_size <= 1024:
        return False
    try:
        with fits.open(file_path) as hdul:
            has_valid_data = False
            for hdu in hdul:
                if hdu.data is not None and getattr(hdu.data, "ndim", 0) == 2 and hdu.data.size > 0:
                    has_valid_data = True
                    break
            return has_valid_data
    except Exception:
        return False


def load_checkpoint() -> dict:
    """Load or initialize acquisition checkpoint state."""
    if CHECKPOINT_PATH.exists():
        try:
            with open(CHECKPOINT_PATH, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"[WARN] Failed to load existing checkpoint: {e}")

    return {
        "series": TARGET_SERIES,
        "max_batch_size": 50,
        "completed_records": {},
        "failed_records": {},
        "last_updated": None,
    }


def save_checkpoint(state: dict):
    """Atomically persist checkpoint state to disk."""
    state["last_updated"] = pd.Timestamp.now().isoformat()
    RAW_HMI_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = CHECKPOINT_PATH.with_suffix(".tmp")
    with open(temp_path, "w") as f:
        json.dump(state, f, indent=2)
    temp_path.rename(CHECKPOINT_PATH)


def download_file_with_retry(
    url: str,
    dest_path: Path,
    max_retries: int = 3,
    timeout: int = 60,
) -> bool:
    """Download a file with retries and exponential backoff."""
    if dest_path.exists():
        if validate_fits_file(dest_path):
            return True
        else:
            dest_path.unlink(missing_ok=True)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_suffix(".tmp")

    import urllib.request
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) HMI-Downloader/1.0"
    }

    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as response:
                with open(temp_path, "wb") as f:
                    while True:
                        chunk = response.read(65536)
                        if not chunk:
                            break
                        f.write(chunk)
            if validate_fits_file(temp_path):
                temp_path.rename(dest_path)
                return True
            else:
                temp_path.unlink(missing_ok=True)
                if attempt < max_retries:
                    time.sleep(2 * attempt)
                else:
                    return False
        except Exception as e:
            temp_path.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(2 * attempt)
            else:
                return False
    return False


def preprocess_observation(
    harpnum: int,
    t_clean: str,
    t_iso: str,
    noaa_ar: int,
) -> bool:
    """Preprocess downloaded FITS segments into 64x64 float32 arrays with boundary masking."""
    PROC_HMI_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Br and Bitmap
    br_path = RAW_HMI_DIR / f"{TARGET_SERIES}.{harpnum}.{t_clean}.Br.fits"
    bm_path = RAW_HMI_DIR / f"{TARGET_SERIES}.{harpnum}.{t_clean}.bitmap.fits"

    if not br_path.exists() or not bm_path.exists():
        return False

    with fits.open(br_path) as hd_br:
        br_data = None
        for h in hd_br:
            if h.data is not None and getattr(h.data, "ndim", 0) == 2:
                br_data = h.data.astype(np.float64)
                break

    with fits.open(bm_path) as hd_bm:
        bm_data = None
        for h in hd_bm:
            if h.data is not None and getattr(h.data, "ndim", 0) == 2:
                bm_data = h.data
                break

    if br_data is None or bm_data is None:
        return False

    h_orig, w_orig = br_data.shape
    valid_mask_orig = (bm_data >= 0) & (~np.isnan(br_data)) & (~np.isinf(br_data))

    zoom_y = 64.0 / h_orig
    zoom_x = 64.0 / w_orig

    # Nearest-neighbor resize for validity mask and bitmap
    valid_mask_64 = zoom(valid_mask_orig.astype(np.uint8), (zoom_y, zoom_x), order=0).astype(bool)
    bitmap_64 = zoom(bm_data.astype(np.float32), (zoom_y, zoom_x), order=0).astype(np.int8)

    valmask_path = PROC_HMI_DIR / f"real_ar_{harpnum}_{t_clean}_validmask.npy"
    bitmap_path = PROC_HMI_DIR / f"real_ar_{harpnum}_{t_clean}_bitmap.npy"
    np.save(valmask_path, valid_mask_64)
    np.save(bitmap_path, bitmap_64)

    # 2. Process all segments
    for seg in REQUIRED_SEGMENTS:
        fpath = RAW_HMI_DIR / f"{TARGET_SERIES}.{harpnum}.{t_clean}.{seg}.fits"
        if not fpath.exists():
            continue

        with fits.open(fpath) as hd:
            raw_arr = None
            for h in hd:
                if h.data is not None and getattr(h.data, "ndim", 0) == 2:
                    raw_arr = h.data
                    break

        if raw_arr is None:
            continue

        cleaned = np.nan_to_num(raw_arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if seg == "bitmap":
            proc_64 = bitmap_64
        else:
            proc_64 = zoom(cleaned, (zoom_y, zoom_x), order=1).astype(np.float32)
            # Correction 1: Post-interpolation boundary masking
            proc_64[~valid_mask_64] = 0.0

        out_path = PROC_HMI_DIR / f"real_ar_{harpnum}_{t_clean}_{seg}.npy"
        np.save(out_path, proc_64)

    return True


def run_batch_acquisition(
    manifest_df: pd.DataFrame,
    max_records: Optional[int] = None,
    max_batches: Optional[int] = None,
    dry_run: bool = False,
    rate_limit_sec: float = 2.0,
):
    """Execute resumable batch acquisition using JSOC DRMS."""
    RAW_HMI_DIR.mkdir(parents=True, exist_ok=True)
    PROC_HMI_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    state = load_checkpoint()
    client = drms.Client(email=EMAIL) if not dry_run else None

    # Filter records needing download
    pending_records = []
    for _, row in manifest_df.iterrows():
        harp = int(row["harpnum"])
        trec = str(row["t_rec"])
        t_clean = pd.to_datetime(row["timestamp"]).strftime("%Y%m%d_%H%M%S")
        key = f"{harp}_{t_clean}"

        # Check if already completed and files exist
        if key in state["completed_records"]:
            # Verify all 7 files exist
            all_exist = all(
                validate_fits_file(RAW_HMI_DIR / f"{TARGET_SERIES}.{harp}.{t_clean}.{seg}.fits")
                for seg in REQUIRED_SEGMENTS
            )
            if all_exist:
                continue

        pending_records.append(row)

    print(f"Total manifest records: {len(manifest_df)}")
    print(f"Already completed in checkpoint: {len(state['completed_records'])}")
    print(f"Pending records to acquire: {len(pending_records)}")

    if max_records is not None and max_records > 0:
        pending_records = pending_records[:max_records]
        print(f"Limited execution to first {max_records} pending records.")

    if len(pending_records) == 0:
        print("All records in scope are already acquired and validated!")
        return state

    # Group pending records by HARPNUM
    df_pending = pd.DataFrame(pending_records)
    grouped_by_harp = df_pending.groupby("harpnum")

    print(f"\nGrouped into {len(grouped_by_harp)} Active Region batches.")

    segs_str = ",".join(REQUIRED_SEGMENTS)
    batches_executed = 0

    for harp, ar_rows in grouped_by_harp:
        harp = int(harp)
        # Limit batch size to 50
        rows_list = ar_rows.to_dict("records")
        batches = [rows_list[i : i + 50] for i in range(0, len(rows_list), 50)]

        for b_idx, batch in enumerate(batches):
            if max_batches is not None and batches_executed >= max_batches:
                print(f"\n[CONTROL] Reached max_batches limit ({max_batches}). Stopping cleanly.")
                return state

            batches_executed += 1
            trec_list = [r["t_rec"] for r in batch]
            trec_arg = ",".join(trec_list)
            ds = f"{TARGET_SERIES}[{harp}][{trec_arg}]{{{segs_str}}}"

            print(f"\nSubmitting Batch #{batches_executed} for HARPNUM {harp} ({len(batch)} observations)...")

            if dry_run:
                print(f"  [DRY-RUN] Query: {ds}")
                for r in batch:
                    t_clean = pd.to_datetime(r["timestamp"]).strftime("%Y%m%d_%H%M%S")
                    key = f"{harp}_{t_clean}"
                    state["completed_records"][key] = {
                        "harpnum": harp,
                        "t_rec": r["t_rec"],
                        "timestamp": r["timestamp"],
                        "dry_run": True,
                    }
                save_checkpoint(state)
                continue

            # Submit export request
            try:
                r_exp = client.export(ds, method="url_quick", protocol="as-is")
            except Exception as e:
                err_msg = str(e)
                print(f"  [EXPORT ERROR] Failed to submit export for HARP {harp}: {err_msg}")
                for rec in batch:
                    t_clean = pd.to_datetime(rec["timestamp"]).strftime("%Y%m%d_%H%M%S")
                    key = f"{harp}_{t_clean}"
                    state["failed_records"][key] = {
                        "harpnum": harp,
                        "t_rec": rec["t_rec"],
                        "timestamp": rec["timestamp"],
                        "error": err_msg,
                        "failed_at": pd.Timestamp.now().isoformat(),
                    }
                save_checkpoint(state)
                time.sleep(rate_limit_sec * 2)
                continue

            if r_exp.status != 0 or r_exp.urls is None or len(r_exp.urls) == 0:
                err_msg = f"Export status {r_exp.status}: No URLs returned"
                print(f"  [EXPORT STATUS {r_exp.status}] {err_msg}")
                for rec in batch:
                    t_clean = pd.to_datetime(rec["timestamp"]).strftime("%Y%m%d_%H%M%S")
                    key = f"{harp}_{t_clean}"
                    state["failed_records"][key] = {
                        "harpnum": harp,
                        "t_rec": rec["t_rec"],
                        "timestamp": rec["timestamp"],
                        "error": err_msg,
                        "failed_at": pd.Timestamp.now().isoformat(),
                    }
                save_checkpoint(state)
                time.sleep(rate_limit_sec)
                continue

            # Process returned URLs
            urls_df = r_exp.urls
            print(f"  Returned {len(urls_df)} segment URLs. Downloading...")

            # Group URLs by record
            urls_by_record: Dict[Tuple[int, str], List[Tuple[str, str]]] = {}
            all_download_tasks = []

            for _, u_row in urls_df.iterrows():
                rec_str = str(u_row.get("record", ""))
                # Format: hmi.sharp_cea_720s[355][2011.02.01_00:00:00_TAI]{Br}
                try:
                    parts = rec_str.split("[")
                    h_val = int(parts[1].split("]")[0])
                    trec_val = parts[2].split("]")[0]
                    seg_val = rec_str.split("{")[-1].replace("}", "").strip()
                except Exception:
                    continue

                url_val = str(u_row["url"])
                if url_val.startswith("http://jsoc.stanford.edu/"):
                    url_val = url_val.replace("http://jsoc.stanford.edu/", "https://jsoc1.stanford.edu/")

                rec_key = (h_val, trec_val)
                if rec_key not in urls_by_record:
                    urls_by_record[rec_key] = []
                urls_by_record[rec_key].append((seg_val, url_val))

                t_clean = trec_val.replace(".", "").replace(":", "").replace("_TAI", "")
                dest_file = RAW_HMI_DIR / f"{TARGET_SERIES}.{h_val}.{t_clean}.{seg_val}.fits"
                all_download_tasks.append((url_val, dest_file))

            # Download all files in batch concurrently
            def _fetch_file(task):
                u_str, d_path = task
                return download_file_with_retry(u_str, d_path)

            with ThreadPoolExecutor(max_workers=12) as executor:
                list(executor.map(_fetch_file, all_download_tasks))

            # Verify, preprocess, and checkpoint each observation in the batch
            for rec in batch:
                h_val = int(rec["harpnum"])
                trec_val = str(rec["t_rec"])
                t_clean = pd.to_datetime(rec["timestamp"]).strftime("%Y%m%d_%H%M%S")
                key = f"{h_val}_{t_clean}"

                seg_urls = urls_by_record.get((h_val, trec_val), [])
                downloaded_segs = []

                for seg_name, _ in seg_urls:
                    dest_file = RAW_HMI_DIR / f"{TARGET_SERIES}.{h_val}.{t_clean}.{seg_name}.fits"
                    if validate_fits_file(dest_file):
                        downloaded_segs.append(seg_name)

                if len(downloaded_segs) == len(REQUIRED_SEGMENTS):
                    # Preprocess immediately
                    preprocess_observation(
                        harpnum=h_val,
                        t_clean=t_clean,
                        t_iso=rec["timestamp"],
                        noaa_ar=rec.get("noaa_ar", 0),
                    )

                    state["completed_records"][key] = {
                        "harpnum": h_val,
                        "t_rec": trec_val,
                        "timestamp": rec["timestamp"],
                        "split": rec.get("split", "unknown"),
                        "segments": downloaded_segs,
                        "completed_at": pd.Timestamp.now().isoformat(),
                    }
                    if key in state["failed_records"]:
                        del state["failed_records"][key]
                    print(f"    [OK] Observation {key} (7/7 segments verified & preprocessed)")
                else:
                    missing = set(REQUIRED_SEGMENTS) - set(downloaded_segs)
                    err_msg = f"Missing segments: {list(missing)}"
                    state["failed_records"][key] = {
                        "harpnum": h_val,
                        "t_rec": trec_val,
                        "timestamp": rec["timestamp"],
                        "error": err_msg,
                        "acquired_count": len(downloaded_segs),
                        "failed_at": pd.Timestamp.now().isoformat(),
                    }
                    print(f"    [FAIL] Observation {key} ({len(downloaded_segs)}/7 segments): {err_msg}")

                # Save checkpoint after each observation
                save_checkpoint(state)
            time.sleep(rate_limit_sec)

    return state


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Full SDO/HMI acquisition engine")
    parser.add_argument("--max-records", type=int, default=None, help="Limit number of records to process")
    parser.add_argument("--max-batches", type=int, default=None, help="Limit number of batches to process")
    parser.add_argument("--dry-run", action="store_true", help="Perform dry run without network downloads")
    parser.add_argument("--rate-limit", type=float, default=2.0, help="Seconds to sleep between batch queries")
    args = parser.parse_args()

    manifest_file = REPORTS_DIR / "phase8_acquisition_manifest.csv"
    if not manifest_file.exists():
        print(f"Error: Manifest {manifest_file} not found. Run manifest generator first.")
        sys.exit(1)

    df_manifest = pd.read_csv(manifest_file)
    run_batch_acquisition(
        manifest_df=df_manifest,
        max_records=args.max_records,
        max_batches=args.max_batches,
        dry_run=args.dry_run,
        rate_limit_sec=args.rate_limit,
    )
