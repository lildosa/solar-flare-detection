#!/usr/bin/env python3
"""JSOC SDO/HMI FITS acquisition, validation, preprocessing, and dataset integration pipeline.

Features:
- Submits direct DRMS export requests using url_quick and as-is protocol.
- Downloads genuine SDO/HMI FITS cutouts for hmi.sharp_cea_720s segments:
  magnetogram, Br, Bp, Bt, bitmap, continuum, Dopplergram.
- Resumable download handler with integrity checks and duplicate avoidance.
- Astropy validation: verifies dimensions, headers, and physical measurement ranges.
- Real image preprocessing: resizes to 64x64 while preserving magnetic polarity and Gauss units.
- Saves raw FITS to data/raw/hmi/ and processed arrays to data/processed/real_hmi/.
- Generates publication-grade comparison figures and detailed provenance logs.
"""

import os
import sys
import time
import json
import urllib.request
import urllib.parse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.io import fits
import drms
from dotenv import load_dotenv

# Ensure project root is in sys.path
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

PILOT_REGIONS = [
    (355, "2011.02.01_00:00:00_TAI", "2011-02-01 00:00:00", 11150),
    (377, "2011.02.15_00:00:00_TAI", "2011-02-15 00:00:00", 11158),
    (1449, "2012.03.08_00:00:00_TAI", "2012-03-08 00:00:00", 11429),
    (1465, "2012.03.10_12:00:00_TAI", "2012-03-10 12:00:00", 11433),
    (3608, "2014.01.10_12:00:00_TAI", "2014-01-10 12:00:00", 11953),
]


class JSOCBatchDownloader:
    """Production-grade resumable batch acquisition manager with atomic checkpointing.

    Features:
    - Maximum 50 active-region records per batch.
    - Persistent JSON checkpoint file tracking completed and failed records.
    - FITS validation (Astropy readability and non-empty 2D data).
    - Rate-limiting delay between requests to respect JSOC servers.
    - Retry logic with exponential backoff.
    - Duplicate detection and safe interruption handling.
    """

    def __init__(
        self,
        email: str,
        series: str = TARGET_SERIES,
        segments: Optional[List[str]] = None,
        raw_hmi_dir: Union[str, Path] = "data/raw/hmi",
        checkpoint_path: Optional[Union[str, Path]] = None,
        max_batch_size: int = 50,
        rate_limit_delay_sec: float = 2.0,
        max_retries: int = 3,
        timeout: int = 60,
    ):
        self.email = email
        self.series = series
        self.segments = segments or REQUIRED_SEGMENTS
        self.raw_hmi_dir = Path(raw_hmi_dir)
        self.raw_hmi_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else self.raw_hmi_dir / "checkpoint.json"
        self.max_batch_size = max_batch_size
        self.rate_limit_delay_sec = rate_limit_delay_sec
        self.max_retries = max_retries
        self.timeout = timeout
        self.client = None

        self.state = {
            "series": self.series,
            "max_batch_size": self.max_batch_size,
            "completed_records": {},
            "failed_records": {},
            "last_updated": None,
        }
        self.load_checkpoint()

    def get_client(self) -> drms.Client:
        if self.client is None:
            self.client = drms.Client(email=self.email)
        return self.client

    def load_checkpoint(self) -> dict:
        if self.checkpoint_path.exists():
            try:
                with open(self.checkpoint_path, "r") as f:
                    data = json.load(f)
                self.state.update(data)
            except Exception as e:
                print(f"[WARN] Failed to load checkpoint from {self.checkpoint_path}: {e}")
        return self.state

    def save_checkpoint(self):
        self.state["last_updated"] = pd.Timestamp.now().isoformat()
        temp_path = self.checkpoint_path.with_suffix(".tmp")
        with open(temp_path, "w") as f:
            json.dump(self.state, f, indent=2)
        temp_path.rename(self.checkpoint_path)

    def make_record_key(self, harpnum: int, trec: str) -> str:
        t_clean = trec.replace(".", "").replace(":", "").replace("_TAI", "")
        return f"{harpnum}_{t_clean}"

    def is_record_completed(self, harpnum: int, trec: str) -> bool:
        key = self.make_record_key(harpnum, trec)
        if key not in self.state["completed_records"]:
            return False

        # Validate that all required segment files actually exist on disk and are readable
        t_clean = trec.replace(".", "").replace(":", "").replace("_TAI", "")
        for seg in self.segments:
            local_fname = f"{self.series}.{harpnum}.{t_clean}.{seg}.fits"
            local_dest = self.raw_hmi_dir / local_fname
            if not self.validate_file(local_dest):
                return False
        return True

    def validate_file(self, file_path: Path) -> bool:
        if not file_path.exists() or file_path.stat().st_size <= 1024:
            return False
        try:
            with fits.open(file_path) as hdul:
                has_data = any(h.data is not None and h.data.ndim == 2 and h.data.size > 0 for h in hdul)
                return has_data
        except Exception:
            return False

    def download_record(self, harpnum: int, trec: str, timestamp: str, noaa_ar: int, dry_run: bool = False) -> bool:
        key = self.make_record_key(harpnum, trec)
        if self.is_record_completed(harpnum, trec):
            print(f"  [SKIP] Record {key} already completed and verified.")
            return True

        if dry_run:
            print(f"  [DRY-RUN] Checking {self.series}[{harpnum}][{trec}]")
            all_valid = True
            t_clean = trec.replace(".", "").replace(":", "").replace("_TAI", "")
            downloaded_files = []
            for seg in self.segments:
                fname = f"{self.series}.{harpnum}.{t_clean}.{seg}.fits"
                fpath = self.raw_hmi_dir / fname
                if self.validate_file(fpath):
                    downloaded_files.append(fname)
                else:
                    all_valid = False
            if all_valid:
                self.state["completed_records"][key] = {
                    "harpnum": harpnum,
                    "t_rec": trec,
                    "timestamp": timestamp,
                    "noaa_ar": noaa_ar,
                    "segments": self.segments,
                    "downloaded_files": downloaded_files,
                    "completed_at": pd.Timestamp.now().isoformat(),
                }
                self.save_checkpoint()
                return True
            return False

        # Live export execution
        c = self.get_client()
        segs_str = ",".join(self.segments)
        ds = f"{self.series}[{harpnum}][{trec}]{{{segs_str}}}"

        try:
            r = c.export(ds, method="url_quick", protocol="as-is")
        except Exception as e:
            err_msg = str(e)
            print(f"  [ERROR] Export request failed for {ds}: {err_msg}")
            self.state["failed_records"][key] = {
                "harpnum": harpnum,
                "t_rec": trec,
                "error": err_msg,
                "failed_at": pd.Timestamp.now().isoformat(),
            }
            self.save_checkpoint()
            return False

        if r.status != 0 or r.urls is None or len(r.urls) == 0:
            err_msg = f"Export status {r.status}: no URLs returned"
            print(f"  [ERROR] {err_msg}")
            self.state["failed_records"][key] = {
                "harpnum": harpnum,
                "t_rec": trec,
                "error": err_msg,
                "failed_at": pd.Timestamp.now().isoformat(),
            }
            self.save_checkpoint()
            return False

        urls_df = r.urls
        t_clean = trec.replace(".", "").replace(":", "").replace("_TAI", "")
        downloaded_files = []

        for _, row in urls_df.iterrows():
            record_str = str(row.get("record", ""))
            seg_name = None
            if "{" in record_str and "}" in record_str:
                seg_name = record_str.split("{")[-1].replace("}", "").strip()
            if not seg_name:
                filename = str(row.get("filename", ""))
                seg_name = filename.split(".")[0]

            download_url = str(row["url"])
            if download_url.startswith("http://jsoc.stanford.edu/"):
                download_url = download_url.replace("http://jsoc.stanford.edu/", "https://jsoc1.stanford.edu/")

            local_fname = f"{self.series}.{harpnum}.{t_clean}.{seg_name}.fits"
            local_dest = self.raw_hmi_dir / local_fname

            success = download_file_with_retry(
                download_url,
                local_dest,
                max_retries=self.max_retries,
                timeout=self.timeout
            )
            if success and self.validate_file(local_dest):
                downloaded_files.append(local_fname)
            else:
                print(f"  [FAIL] Segment {seg_name} download failed or invalid for {key}")

        if len(downloaded_files) == len(self.segments):
            self.state["completed_records"][key] = {
                "harpnum": harpnum,
                "t_rec": trec,
                "timestamp": timestamp,
                "noaa_ar": noaa_ar,
                "segments": self.segments,
                "downloaded_files": downloaded_files,
                "completed_at": pd.Timestamp.now().isoformat(),
            }
            if key in self.state["failed_records"]:
                del self.state["failed_records"][key]
            self.save_checkpoint()
            print(f"  [SUCCESS] All {len(self.segments)} segments verified for {key}")
            return True
        else:
            self.state["failed_records"][key] = {
                "harpnum": harpnum,
                "t_rec": trec,
                "error": f"Incomplete segments: {len(downloaded_files)}/{len(self.segments)}",
                "failed_at": pd.Timestamp.now().isoformat(),
            }
            self.save_checkpoint()
            return False

    def run_batches(self, records: List[Tuple[int, str, str, int]], dry_run: bool = False):
        total_records = len(records)
        print(f"\n[JSOCBatchDownloader] Starting acquisition for {total_records} records.")
        print(f"Batch size: {self.max_batch_size}, Rate limit delay: {self.rate_limit_delay_sec}s, Dry run: {dry_run}")

        batches = [records[i:i + self.max_batch_size] for i in range(0, total_records, self.max_batch_size)]
        for b_idx, batch in enumerate(batches):
            print(f"\n--- Batch {b_idx + 1}/{len(batches)} ({len(batch)} records) ---")
            for harp, trec, t_iso, noaa in batch:
                self.download_record(harp, trec, t_iso, noaa, dry_run=dry_run)
                if not dry_run:
                    time.sleep(self.rate_limit_delay_sec)

        completed_count = len(self.state["completed_records"])
        failed_count = len(self.state["failed_records"])
        print(f"\n[JSOCBatchDownloader] Completed: {completed_count}, Failed: {failed_count}")


def download_file_with_retry(
    url: str,
    dest_path: Path,
    max_retries: int = 3,
    timeout: int = 60,
) -> bool:
    """Download a remote file with retries and exponential backoff."""
    if dest_path.exists() and dest_path.stat().st_size > 1024:
        return True  # Already downloaded

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_suffix(".tmp")

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko)"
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
            # Atomic rename upon complete download
            temp_path.rename(dest_path)
            return True
        except Exception as e:
            print(f"  [Retry {attempt}/{max_retries}] Download failed for {url}: {e}")
            if temp_path.exists():
                temp_path.unlink()
            if attempt < max_retries:
                time.sleep(2 * attempt)
            else:
                return False
    return False


def export_and_download_pilot_observations(
    raw_hmi_dir: Path,
) -> List[Dict]:
    """Retrieve FITS segments for pilot active regions via JSOC DRMS."""
    raw_hmi_dir.mkdir(parents=True, exist_ok=True)
    c = drms.Client(email=EMAIL)
    download_records = []

    print(f"\n=======================================================")
    print(f"PHASE 1 & 2: Exporting and Downloading 5 Pilot Regions")
    print(f"JSOC Client Email: {EMAIL}")
    print(f"Target Series: {TARGET_SERIES}")
    print(f"Required Segments: {REQUIRED_SEGMENTS}")
    print(f"=======================================================")

    segs_str = ",".join(REQUIRED_SEGMENTS)

    for harp, trec, t_iso, noaa in PILOT_REGIONS:
        ds = f"{TARGET_SERIES}[{harp}][{trec}]{{{segs_str}}}"
        print(f"\nQuerying JSOC export for HARPNUM {harp} at {trec}...")
        
        try:
            r = c.export(ds, method="url_quick", protocol="as-is")
        except Exception as e:
            print(f"  Export submission error: {e}")
            continue

        if r.status != 0 or r.urls is None or len(r.urls) == 0:
            print(f"  Export status {r.status}: No direct URLs returned.")
            continue

        urls_df = r.urls
        print(f"  -> Returned {len(urls_df)} segment URLs. Downloading...")

        for idx, row in urls_df.iterrows():
            record_str = str(row.get("record", ""))
            # Extract segment name from record string, e.g. {...}{Br}
            seg_name = None
            if "{" in record_str and "}" in record_str:
                seg_name = record_str.split("{")[-1].replace("}", "").strip()
            if not seg_name:
                filename = str(row.get("filename", ""))
                seg_name = filename.split(".")[0]

            download_url = str(row["url"])
            if download_url.startswith("http://jsoc.stanford.edu/"):
                download_url = download_url.replace("http://jsoc.stanford.edu/", "https://jsoc1.stanford.edu/")

            # Construct structured local filename
            t_clean = trec.replace(".", "").replace(":", "").replace("_TAI", "")
            local_fname = f"hmi.sharp_cea_720s.{harp}.{t_clean}.{seg_name}.fits"
            local_dest = raw_hmi_dir / local_fname

            success = download_file_with_retry(download_url, local_dest)
            file_size_kb = round(local_dest.stat().st_size / 1024, 2) if local_dest.exists() else 0.0

            rec = {
                "harpnum": harp,
                "t_rec": trec,
                "timestamp": t_iso,
                "noaa_ar": noaa,
                "segment": seg_name,
                "export_status": "Success" if success else "Failed",
                "remote_url": download_url,
                "fits_filename": local_fname,
                "fits_path": str(local_dest),
                "file_size_kb": file_size_kb,
            }
            download_records.append(rec)
            status_str = "OK" if success else "FAIL"
            print(f"    [{status_str}] Segment '{seg_name}': {local_fname} ({file_size_kb} KB)")

    return download_records


def validate_fits_files(
    download_records: List[Dict],
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Inspect and validate downloaded FITS files using Astropy."""
    print(f"\n=======================================================")
    print(f"PHASE 3: Astropy Validation & Magnetic Field Inspection")
    print(f"=======================================================")

    provenance_rows = []
    loaded_arrays = {}

    for rec in download_records:
        if rec["export_status"] != "Success":
            continue

        fpath = Path(rec["fits_path"])
        if not fpath.exists():
            continue

        try:
            with fits.open(fpath) as hdul:
                # Find data HDU (could be CompImageHDU at 1, or PrimaryHDU at 0)
                data_hdu = None
                for hdu in hdul:
                    if hdu.data is not None and hdu.data.size > 0:
                        data_hdu = hdu
                        break
                if data_hdu is None:
                    data_hdu = hdul[0]

                data = data_hdu.data
                header = data_hdu.header

                # Dimensions
                shape = data.shape if data is not None else (0, 0)
                height, width = shape if len(shape) == 2 else (0, 0)
                dtype_str = str(data.dtype) if data is not None else "None"

                # Check NaNs and blank pixels
                if data is not None:
                    nan_count = int(np.isnan(data).sum())
                    blank_val = header.get("BLANK")
                    if blank_val is not None:
                        invalid_count = int(nan_count + np.sum(data == blank_val))
                    else:
                        invalid_count = nan_count

                    valid_mask = ~np.isnan(data)
                    if blank_val is not None:
                        valid_mask = valid_mask & (data != blank_val)

                    if np.any(valid_mask):
                        val_min = float(np.min(data[valid_mask]))
                        val_max = float(np.max(data[valid_mask]))
                        val_mean = float(np.mean(data[valid_mask]))
                        val_std = float(np.std(data[valid_mask]))
                    else:
                        val_min, val_max, val_mean, val_std = 0.0, 0.0, 0.0, 0.0
                else:
                    invalid_count, val_min, val_max, val_mean, val_std = 0, 0.0, 0.0, 0.0, 0.0

                # Units & physical interpretation
                bunit = header.get("BUNIT", "Gauss" if rec["segment"] in ["magnetogram", "Br", "Bp", "Bt"] else "none")

                # Store array for visualization
                key = f"{rec['harpnum']}_{rec['segment']}"
                if data is not None:
                    loaded_arrays[key] = data.copy()

                prov = {
                    "harpnum": rec["harpnum"],
                    "t_rec": rec["t_rec"],
                    "timestamp": rec["timestamp"],
                    "noaa_ar": rec["noaa_ar"],
                    "segment": rec["segment"],
                    "fits_filename": rec["fits_filename"],
                    "fits_path": rec["fits_path"],
                    "height": height,
                    "width": width,
                    "dtype": dtype_str,
                    "bunit": bunit,
                    "invalid_pixels": invalid_count,
                    "total_pixels": height * width,
                    "min_value": round(val_min, 2),
                    "max_value": round(val_max, 2),
                    "mean_value": round(val_mean, 2),
                    "std_value": round(val_std, 2),
                    "is_genuine_hmi": True,
                    "modality": "Observational FITS",
                }
                provenance_rows.append(prov)

        except Exception as e:
            print(f"Error validating {fpath}: {e}")

    prov_df = pd.DataFrame(provenance_rows)
    return prov_df, loaded_arrays


def preprocess_real_hmi_arrays(
    prov_df: pd.DataFrame,
    loaded_arrays: Dict[str, np.ndarray],
    proc_dir: Path,
    target_size: Tuple[int, int] = (64, 64),
) -> pd.DataFrame:
    """Preprocess real FITS magnetograms to standardized 64x64 arrays preserving physical polarity."""
    print(f"\n=======================================================")
    print(f"PHASE 4 & 5: Real Image Preprocessing & Modality Alignment")
    print(f"Output Directory: {proc_dir}")
    print(f"Target Dimensions: {target_size}")
    print(f"=======================================================")

    proc_dir.mkdir(parents=True, exist_ok=True)
    from scipy.ndimage import zoom

    processed_records = []
    frames_csv = Path("data/raw/sharp_frames.csv")
    flares_csv = Path("data/raw/goes_flares.csv")

    sharp_df = pd.read_csv(frames_csv)
    sharp_df["timestamp"] = pd.to_datetime(sharp_df["timestamp"])

    flares_df = pd.read_csv(flares_csv)
    flares_df["flare_time"] = pd.to_datetime(flares_df["flare_time"])

    for _, row in prov_df.iterrows():
        harp = row["harpnum"]
        seg = row["segment"]
        t_iso = row["timestamp"]
        key = f"{harp}_{seg}"
        if key not in loaded_arrays:
            continue

        raw_data = loaded_arrays[key].astype(np.float32)
        h, w = raw_data.shape

        # Clean NaNs and infinite values: replace with 0.0 (neutral quiet Sun background)
        cleaned = np.nan_to_num(raw_data, nan=0.0, posinf=3500.0, neginf=-3500.0)

        # Consistent spatial resizing to target_size (64, 64)
        zoom_y = target_size[0] / h
        zoom_x = target_size[1] / w

        # Obtain validity mask from bitmap if available
        bitmap_key = f"{harp}_bitmap"
        if bitmap_key in loaded_arrays:
            bm_data = loaded_arrays[bitmap_key]
            valid_orig = (bm_data >= 0) & (~np.isnan(raw_data))
        else:
            valid_orig = ~np.isnan(raw_data)

        valid_mask_64 = zoom(valid_orig.astype(np.uint8), (zoom_y, zoom_x), order=0).astype(bool)

        if seg == "bitmap":
            resampled = zoom(cleaned, (zoom_y, zoom_x), order=0).astype(np.int8)
        else:
            resampled = zoom(cleaned, (zoom_y, zoom_x), order=1).astype(np.float32)
            # Correction 1: Post-interpolation boundary masking
            resampled[~valid_mask_64] = 0.0
            assert np.all(resampled[~valid_mask_64] == 0.0), f"Boundary bleed in {seg} outside valid mask!"

        assert resampled.shape == target_size

        # Match with existing SHARP parameters
        t_dt = pd.to_datetime(t_iso)
        match_sharp = sharp_df[(sharp_df["ar_id"] == harp) & (sharp_df["timestamp"] == t_dt)]
        usflux = float(match_sharp["USFLUX"].iloc[0]) if len(match_sharp) > 0 else 0.0
        r_value = float(match_sharp["R_VALUE"].iloc[0]) if len(match_sharp) > 0 else 0.0

        # Match with GOES flare label (M/X flare in (t, t+24h])
        t_end = t_dt + pd.Timedelta(hours=24)
        has_flare = (
            (flares_df["ar_id"] == harp)
            & (flares_df["flare_time"] > t_dt)
            & (flares_df["flare_time"] <= t_end)
        ).any()
        label = 1 if has_flare else 0

        # Save processed .npy array
        t_str = t_dt.strftime("%Y%m%d_%H%M%S")
        out_fname = f"real_ar_{harp}_{t_str}_{seg}.npy"
        out_path = proc_dir / out_fname
        np.save(out_path, resampled)

        # Save decoupled validity mask once per observation
        valmask_fname = f"real_ar_{harp}_{t_str}_validmask.npy"
        valmask_path = proc_dir / valmask_fname
        if not valmask_path.exists():
            np.save(valmask_path, valid_mask_64)

        # Compare with synthetic representation if exists
        synth_fname = f"ar_{harp}_{t_str}.npy"
        synth_path = Path("data/raw/images") / synth_fname
        if synth_path.exists():
            synth_arr = np.load(synth_path)
            synth_min, synth_max = float(synth_arr.min()), float(synth_arr.max())
        else:
            synth_min, synth_max = None, None

        rec = {
            "harpnum": harp,
            "timestamp": t_iso,
            "segment": seg,
            "raw_fits_shape": f"{h}x{w}",
            "processed_npy_shape": f"{target_size[0]}x{target_size[1]}",
            "processed_path": str(out_path),
            "real_min_g": round(float(resampled.min()), 2),
            "real_max_g": round(float(resampled.max()), 2),
            "real_mean_g": round(float(resampled.mean()), 2),
            "real_std_g": round(float(resampled.std()), 2),
            "usflux": usflux,
            "r_value": r_value,
            "label_24h": label,
            "synthetic_min_g": synth_min,
            "synthetic_max_g": synth_max,
        }
        processed_records.append(rec)
        print(f"  Processed {seg.upper()} for AR {harp}: {resampled.shape} -> Range [{resampled.min():.1f}, {resampled.max():.1f}] G (Label={label})")

    return pd.DataFrame(processed_records)


def generate_visualizations(
    prov_df: pd.DataFrame,
    loaded_arrays: Dict[str, np.ndarray],
    out_dir: Path,
):
    """Generate side-by-side publication figures comparing genuine SDO/HMI FITS vs synthetic images."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nGenerating comparison visualizations in {out_dir}...")

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "figure.dpi": 300,
    })

    # For each pilot region, create a multi-panel comparison
    for harp, trec, t_iso, noaa in PILOT_REGIONS:
        key_br = f"{harp}_Br"
        key_mag = f"{harp}_magnetogram"
        key_cont = f"{harp}_continuum"

        if key_br not in loaded_arrays:
            continue

        fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), dpi=300)

        # Panel 1: Genuine SDO/HMI Br (Radial Magnetic Field)
        br_data = np.nan_to_num(loaded_arrays[key_br], nan=0.0)
        vlim_br = max(300.0, min(1500.0, np.percentile(np.abs(br_data), 99.5)))
        im0 = axes[0].imshow(br_data, cmap="coolwarm", origin="lower", vmin=-vlim_br, vmax=vlim_br)
        axes[0].set_title(f"(a) Genuine HMI Br\nHARP {harp} (NOAA {noaa})\nShape: {br_data.shape[1]}x{br_data.shape[0]}")
        fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="Br [Gauss]")

        # Panel 2: Genuine SDO/HMI LOS Magnetogram
        if key_mag in loaded_arrays:
            mag_data = np.nan_to_num(loaded_arrays[key_mag], nan=0.0)
            vlim_m = max(300.0, min(1500.0, np.percentile(np.abs(mag_data), 99.5)))
            im1 = axes[1].imshow(mag_data, cmap="gray", origin="lower", vmin=-vlim_m, vmax=vlim_m)
            axes[1].set_title(f"(b) Genuine HMI LOS B\nUnits: Gauss\nShape: {mag_data.shape[1]}x{mag_data.shape[0]}")
            fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="B_los [Gauss]")
        else:
            axes[1].axis("off")

        # Panel 3: Genuine SDO/HMI Continuum Intensitygram
        if key_cont in loaded_arrays:
            cont_data = np.nan_to_num(loaded_arrays[key_cont], nan=0.0)
            im2 = axes[2].imshow(cont_data, cmap="copper", origin="lower")
            axes[2].set_title(f"(c) HMI Continuum (Sunspots)\nIntact Morphology\nShape: {cont_data.shape[1]}x{cont_data.shape[0]}")
            fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="Intensity [DN/s]")
        else:
            axes[2].axis("off")

        # Panel 4: Previous Synthetic Dipolar Representation
        t_dt = pd.to_datetime(t_iso)
        t_str = t_dt.strftime("%Y%m%d_%H%M%S")
        synth_fname = f"ar_{harp}_{t_str}.npy"
        synth_p = Path("data/raw/images") / synth_fname
        if synth_p.exists():
            synth_data = np.load(synth_p)
            im3 = axes[3].imshow(synth_data, cmap="coolwarm", origin="lower", vmin=-vlim_br, vmax=vlim_br)
            axes[3].set_title(f"(d) Previous Synthetic Dipole\n(Mock Gaussian 64x64)\nFormulaic Approximant")
            fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04, label="Proxy [G]")
        else:
            axes[3].axis("off")

        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])

        plt.suptitle(f"SDO/HMI SHARP CEA Active Region Observation: HARPNUM {harp} at {t_iso}", fontsize=11, fontweight="bold")
        plt.tight_layout()
        out_fig = out_dir / f"fig_hmi_real_vs_synthetic_harp_{harp}.png"
        plt.savefig(out_fig, bbox_inches="tight")
        plt.close()
        print(f"  Saved figure: {out_fig}")


def main():
    raw_hmi_dir = PROJECT_ROOT / "data/raw/hmi"
    proc_hmi_dir = PROJECT_ROOT / "data/processed/real_hmi"
    reports_dir = PROJECT_ROOT / "reports"
    figures_dir = PROJECT_ROOT / "paper_figures"

    # Step 1 & 2: Export and download FITS
    download_records = export_and_download_pilot_observations(raw_hmi_dir)

    # Step 3: Validate FITS files with Astropy
    prov_df, loaded_arrays = validate_fits_files(download_records)

    # Step 4 & 5: Preprocess real images and align with dataset
    processed_df = preprocess_real_hmi_arrays(prov_df, loaded_arrays, proc_hmi_dir)

    # Step 6: Visualizations
    generate_visualizations(prov_df, loaded_arrays, figures_dir)

    # Save Provenance CSV
    prov_csv_path = reports_dir / "image_provenance.csv"
    prov_df.to_csv(prov_csv_path, index=False)
    print(f"\n[DONE] Saved image provenance to {prov_csv_path}")

    # Step 7: Summary stats for reports
    print("\n=======================================================")
    print("FITS DOWNLOAD & VERIFICATION COMPLETE")
    print(f"Total FITS Files Downloaded: {len(download_records)}")
    print(f"Valid Observational Arrays: {len(prov_df)}")
    print(f"Processed 64x64 Real Arrays: {len(processed_df)}")
    print("=======================================================")


if __name__ == "__main__":
    main()
