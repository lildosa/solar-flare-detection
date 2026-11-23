#!/usr/bin/env python3
"""Colab-Compatible Parallel Acquisition and Benchmarking Worker.

Engineered for Google Colab environment:
- Disjoint AR allocation: Targets HARP 3542 (27 observations, Test split).
- Never overlaps with the active Linux acquisition pipeline.
- High-throughput parallel download via ThreadPoolExecutor.
- Atomic .tmp-to-.fits validation with Astropy.
- Preprocessing to 64x64 float32 with validmasks and post-interpolation boundary masking.
- Generates tar.gz bundle for reliable persistence to Google Drive or remote storage.
- Detailed instrumentation measuring:
  * JSOC export latency
  * Download throughput (files/s, MB/s)
  * Preprocessing throughput
  * Overall observations/minute
  * System CPU & Memory utilization
"""

import os
import sys
import time
import json
import tarfile
import hashlib
import shutil
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import zoom
import drms

# Default configuration for Colab environment
DEFAULT_EMAIL = os.environ.get("JSOC_EMAIL", "kamleshofficial55@gmail.com")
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

# Designated disjoint active region for Colab benchmark
BENCHMARK_HARP = 3542  # Test split, 27 observations (189 FITS files)


def get_system_metrics() -> Dict:
    """Retrieve system resource utilization metrics."""
    du = shutil.disk_usage("/")
    mem_total_mb = 0.0
    mem_avail_mb = 0.0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    k = parts[0].strip()
                    v = int(parts[1].split()[0])
                    if k == "MemTotal":
                        mem_total_mb = v / 1024.0
                    elif k == "MemAvailable":
                        mem_avail_mb = v / 1024.0
    except Exception:
        pass
    mem_used_mb = mem_total_mb - mem_avail_mb
    load1, load5, _ = os.getloadavg()

    return {
        "disk_free_gb": du.free / 1e9,
        "mem_used_mb": mem_used_mb,
        "mem_total_mb": mem_total_mb,
        "mem_pct": (mem_used_mb / mem_total_mb * 100.0) if mem_total_mb > 0 else 0.0,
        "load_1m": load1,
        "load_5m": load5,
    }


def validate_fits_file(file_path: Path) -> bool:
    """Verify FITS file exists, is non-trivial size, and is readable by Astropy with 2D data."""
    if not file_path.exists() or file_path.stat().st_size <= 1024:
        return False
    try:
        with fits.open(file_path) as hdul:
            has_valid = False
            for hdu in hdul:
                if hdu.data is not None and getattr(hdu.data, "ndim", 0) == 2 and hdu.data.size > 0:
                    has_valid = True
                    break
            return has_valid
    except Exception:
        return False


def download_file_with_retry(
    url: str,
    dest_path: Path,
    max_retries: int = 3,
    timeout: int = 60,
) -> bool:
    """Download segment with atomic .tmp buffering and Astropy validation."""
    if dest_path.exists():
        if validate_fits_file(dest_path):
            return True
        else:
            dest_path.unlink(missing_ok=True)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_suffix(".tmp")

    headers = {
        "User-Agent": "Mozilla/5.0 (Colab; Linux x86_64) HMI-ColabBenchmark/1.0"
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
                    time.sleep(1.5 * attempt)
                else:
                    return False
        except Exception:
            temp_path.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(1.5 * attempt)
            else:
                return False
    return False


def preprocess_observation(
    harpnum: int,
    t_clean: str,
    raw_dir: Path,
    proc_dir: Path,
) -> bool:
    """Preprocess FITS segments into standardized 64x64 float32 arrays with boundary masking."""
    proc_dir.mkdir(parents=True, exist_ok=True)

    br_path = raw_dir / f"{TARGET_SERIES}.{harpnum}.{t_clean}.Br.fits"
    bm_path = raw_dir / f"{TARGET_SERIES}.{harpnum}.{t_clean}.bitmap.fits"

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

    valid_mask_64 = zoom(valid_mask_orig.astype(np.uint8), (zoom_y, zoom_x), order=0).astype(bool)
    bitmap_64 = zoom(bm_data.astype(np.float32), (zoom_y, zoom_x), order=0).astype(np.int8)

    valmask_path = proc_dir / f"real_ar_{harpnum}_{t_clean}_validmask.npy"
    bitmap_path = proc_dir / f"real_ar_{harpnum}_{t_clean}_bitmap.npy"
    np.save(valmask_path, valid_mask_64)
    np.save(bitmap_path, bitmap_64)

    for seg in REQUIRED_SEGMENTS:
        fpath = raw_dir / f"{TARGET_SERIES}.{harpnum}.{t_clean}.{seg}.fits"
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
            # Boundary masking: zero out invalid pixels
            proc_64[~valid_mask_64] = 0.0

        out_path = proc_dir / f"real_ar_{harpnum}_{t_clean}_{seg}.npy"
        np.save(out_path, proc_64)

    return True


def run_colab_benchmark(
    base_dir: Path,
    manifest_path: Path,
    email: str = DEFAULT_EMAIL,
    concurrency: int = 24,
    harpnum: int = BENCHMARK_HARP,
) -> Dict:
    """Execute complete instrumented benchmark run on Colab."""
    print("=" * 80)
    print(f"=== Starting Google Colab Parallel Acquisition Benchmark ===")
    print(f"Target Active Region: HARPNUM {harpnum}")
    print(f"Concurrency: {concurrency} download workers")
    print("=" * 80)

    raw_dir = base_dir / "data" / "raw" / "hmi"
    proc_dir = base_dir / "data" / "processed" / "real_hmi"
    ckpt_path = base_dir / "colab_checkpoint.json"

    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.read_csv(manifest_path)
    ar_df = manifest_df[manifest_df["harpnum"] == harpnum].sort_values("timestamp")
    total_obs = len(ar_df)
    print(f"Found {total_obs} planned observations for HARP {harpnum} in manifest.")

    client = drms.Client(email=email)
    trec_list = [r["t_rec"] for _, r in ar_df.iterrows()]
    trec_arg = ",".join(trec_list)
    segs_str = ",".join(REQUIRED_SEGMENTS)
    ds = f"{TARGET_SERIES}[{harpnum}][{trec_arg}]{{{segs_str}}}"

    print(f"\n[STEP 1] Submitting DRMS export query for {total_obs} observations ({total_obs * 7} files)...")
    t0_export = time.time()
    r_exp = client.export(ds, method="url_quick", protocol="as-is")
    export_duration = time.time() - t0_export

    if r_exp.status != 0 or r_exp.urls is None:
        raise RuntimeError(f"JSOC Export failed with status {r_exp.status}")

    urls_df = r_exp.urls
    print(f"  Export confirmed in {export_duration:.2f}s. {len(urls_df)} segment URLs returned.")

    # Prepare download tasks
    all_download_tasks = []
    urls_by_record: Dict[Tuple[int, str], List[Tuple[str, str]]] = {}

    for _, u_row in urls_df.iterrows():
        rec_str = str(u_row.get("record", ""))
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
        dest_file = raw_dir / f"{TARGET_SERIES}.{h_val}.{t_clean}.{seg_val}.fits"
        all_download_tasks.append((url_val, dest_file))

    print(f"\n[STEP 2] Concurrent download with {concurrency} workers...")
    t0_download = time.time()

    def _fetch(task):
        u, d = task
        return download_file_with_retry(u, d)

    with ThreadPoolExecutor(max_workers=concurrency) as dl_pool:
        results = list(dl_pool.map(_fetch, all_download_tasks))

    download_duration = time.time() - t0_download
    successful_downloads = sum(results)
    total_bytes = sum(f.stat().st_size for _, f in all_download_tasks if f.exists())
    total_mb = total_bytes / (1024 * 1024)
    dl_mbps = (total_mb / download_duration) if download_duration > 0 else 0.0
    dl_fps = (successful_downloads / download_duration) if download_duration > 0 else 0.0

    print(f"  Downloaded {successful_downloads}/{len(all_download_tasks)} files ({total_mb:.1f} MB) in {download_duration:.1f}s.")
    print(f"  Download rate: {dl_fps:.2f} files/s ({dl_mbps:.2f} MB/s).")

    print(f"\n[STEP 3] Preprocessing {total_obs} observations to 64x64 float32...")
    t0_prep = time.time()
    preprocessed_count = 0
    checkpoint = {
        "harpnum": harpnum,
        "completed_records": {},
        "failed_records": {},
    }

    for _, rec in ar_df.iterrows():
        t_clean = pd.to_datetime(rec["timestamp"]).strftime("%Y%m%d_%H%M%S")
        key = f"{harpnum}_{t_clean}"
        trec_val = str(rec["t_rec"])

        # Check all 7 FITS
        seg_urls = urls_by_record.get((harpnum, trec_val), [])
        downloaded_segs = [s for s, _ in seg_urls if validate_fits_file(raw_dir / f"{TARGET_SERIES}.{harpnum}.{t_clean}.{s}.fits")]

        if len(downloaded_segs) == len(REQUIRED_SEGMENTS):
            preprocess_observation(harpnum, t_clean, raw_dir, proc_dir)
            checkpoint["completed_records"][key] = {
                "harpnum": harpnum,
                "timestamp": rec["timestamp"],
                "segments": downloaded_segs,
            }
            preprocessed_count += 1
        else:
            checkpoint["failed_records"][key] = {
                "harpnum": harpnum,
                "error": f"Missing segments: {set(REQUIRED_SEGMENTS) - set(downloaded_segs)}",
            }

    prep_duration = time.time() - t0_prep
    total_elapsed = export_duration + download_duration + prep_duration
    obs_per_min = (preprocessed_count / (total_elapsed / 60.0)) if total_elapsed > 0 else 0.0

    # Save Colab checkpoint
    with open(ckpt_path, "w") as f:
        json.dump(checkpoint, f, indent=2)

    print(f"  Preprocessed {preprocessed_count}/{total_obs} observations in {prep_duration:.2f}s.")
    print(f"  Overall pipeline throughput: {obs_per_min:.2f} observations/minute.")

    # Boundary bleed audit
    print("\n[STEP 4] Quality & Bleed Audit...")
    bleed_count = 0
    for bf in proc_dir.glob(f"real_ar_{harpnum}_*_Br.npy"):
        mf = bf.parent / bf.name.replace("_Br.npy", "_validmask.npy")
        br = np.load(bf)
        mask = np.load(mf)
        bleed_count += int(np.sum(br[~mask] != 0.0))
    print(f"  Off-disk bleed count: {bleed_count} pixels (Target: 0).")

    # Package into archive
    print("\n[STEP 5] Creating persistent tar.gz archive...")
    archive_path = base_dir / f"colab_harp_{harpnum}_bundle.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(raw_dir, arcname="raw_hmi")
        tar.add(proc_dir, arcname="real_hmi")
        tar.add(ckpt_path, arcname="colab_checkpoint.json")

    archive_size_mb = archive_path.stat().st_size / (1024 * 1024)
    # Compute sha256
    sha256 = hashlib.sha256()
    with open(archive_path, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    archive_hash = sha256.hexdigest()

    print(f"  Created archive: {archive_path.name} ({archive_size_mb:.2f} MB)")
    print(f"  SHA-256: {archive_hash[:16]}...")

    sys_met = get_system_metrics()

    return {
        "harpnum": harpnum,
        "total_obs": total_obs,
        "completed_obs": preprocessed_count,
        "export_duration_s": export_duration,
        "download_duration_s": download_duration,
        "preprocess_duration_s": prep_duration,
        "total_duration_s": total_elapsed,
        "download_fps": dl_fps,
        "download_mbps": dl_mbps,
        "obs_per_min": obs_per_min,
        "bleed_count": bleed_count,
        "archive_size_mb": archive_size_mb,
        "archive_sha256": archive_hash,
        "system_metrics": sys_met,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Colab Parallel Acquisition Benchmark Worker")
    parser.add_argument("--base-dir", type=str, default="colab_scratch", help="Working directory")
    parser.add_argument("--manifest", type=str, default="reports/phase8_acquisition_manifest.csv", help="Manifest path")
    parser.add_argument("--concurrency", type=int, default=24, help="Download threads")
    parser.add_argument("--harpnum", type=int, default=BENCHMARK_HARP, help="HARPNUM to benchmark")
    args = parser.parse_args()

    results = run_colab_benchmark(
        base_dir=Path(args.base_dir),
        manifest_path=Path(args.manifest),
        concurrency=args.concurrency,
        harpnum=args.harpnum,
    )
    print("\nBenchmark Summary:")
    print(json.dumps(results, indent=2))
