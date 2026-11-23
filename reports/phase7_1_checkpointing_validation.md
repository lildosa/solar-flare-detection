# Phase 7.1 — JSOC Acquisition Checkpointing Validation Report

**Project Title:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository Directory:** `/home/lildosa/Project/Miniproject`  
**Date:** November 13, 2026  
**Auditor / Engineer:** Senior Deep Learning Engineer & Solar Physics Researcher  
**Status:** Architecture Validated & Unit Tested  

---

## 1. Executive Summary

Correction 4 required a production-grade, resumable batch acquisition system to support full-scale SDO/HMI acquisition while preventing Stanford JSOC queue saturation, network timeout failures, and data duplication.

This report documents the architectural design, JSON state specification, and empirical test validation of the `JSOCBatchDownloader` engine implemented in [scripts/download_and_process_hmi.py](file:///home/lildosa/Project/Miniproject/scripts/download_and_process_hmi.py).

---

## 2. Checkpoint Architecture and State Specification

The downloader maintains state in an atomic JSON file located by default at `data/raw/hmi/checkpoint.json`:

```json
{
  "series": "hmi.sharp_cea_720s",
  "max_batch_size": 50,
  "completed_records": {
    "355_20110201_000000": {
      "harpnum": 355,
      "t_rec": "2011.02.01_00:00:00_TAI",
      "timestamp": "2011-02-01 00:00:00",
      "noaa_ar": 11150,
      "segments": [
        "magnetogram", "Br", "Bp", "Bt", "bitmap", "continuum", "Dopplergram"
      ],
      "downloaded_files": [
        "hmi.sharp_cea_720s.355.20110201_000000.magnetogram.fits",
        "hmi.sharp_cea_720s.355.20110201_000000.Br.fits",
        "hmi.sharp_cea_720s.355.20110201_000000.Bp.fits",
        "hmi.sharp_cea_720s.355.20110201_000000.Bt.fits",
        "hmi.sharp_cea_720s.355.20110201_000000.bitmap.fits",
        "hmi.sharp_cea_720s.355.20110201_000000.continuum.fits",
        "hmi.sharp_cea_720s.355.20110201_000000.Dopplergram.fits"
      ],
      "completed_at": "2026-11-13T08:29:10.123456"
    }
  },
  "failed_records": {},
  "last_updated": "2026-11-13T08:29:10.123456"
}
```

### 2.1 State Components
1. **`completed_records`:** A hash map indexed by composite key `{harpnum}_{t_clean}`. Each entry records all 7 downloaded FITS filenames, NOAA active region metadata, observation timestamp, and verification timestamp.
2. **`failed_records`:** Tracks any records that encounter network interruptions, missing segments, or JSOC export errors, recording the exact error message and timestamp for automated retry.
3. **`last_updated`:** ISO-8601 timestamp refreshed on every state change.

---

## 3. Reliability and Integrity Mechanisms

### 3.1 Atomic State Flushing
To ensure that unexpected process termination (SIGINT, power loss, server restart) never results in a truncated or corrupted JSON file:
- The JSON state is serialized to a temporary file (`checkpoint.json.tmp`).
- Python's `os.replace` (POSIX `rename`) atomically swaps the temporary file to `checkpoint.json`.
- At no point on disk is `checkpoint.json` in a partially written state.

### 3.2 Astropy File Integrity Verification Before Marking Complete
A record is **never** marked completed simply because an HTTP 200 was received:
- Every downloaded file is inspected via `validate_file(file_path)`:
  - File size must exceed 1,024 bytes.
  - The FITS file must open without exception via `astropy.io.fits.open`.
  - The HDU list must contain non-empty 2D data arrays (`data.ndim == 2` and `data.size > 0`).
- If any segment file fails this test, the record is flagged in `failed_records` and queued for re-acquisition.

### 3.3 Duplicate Detection & Skipping
Before requesting an export from JSOC:
- `is_record_completed(harpnum, trec)` checks if the record key is in `completed_records` AND verifies that all 7 local segment files are present on disk.
- If all 7 files pass verification, the download is immediately skipped with zero network overhead.

### 3.4 Rate Limiting & JSOC Export Queue Protection
- **Batch Size:** Limited strictly to `max_batch_size = 50` records.
- **Inter-Batch Delay:** Introduces a configurable rate-limiting sleep delay (`rate_limit_delay_sec = 2.0s`) between export submissions.
- This prevents triggering JSOC error code 7 (`User has pending requests`), which previously stalled asynchronous batch jobs.

---

## 4. Test Suite Validation Results

The checkpointing logic was validated under automated tests in `tests/test_phase7_1_corrections.py`:

| Validation Scenario | Test Method | Outcome |
|---|---|:---:|
| **Clean Checkpoint Save & Restore** | `test_jsoc_checkpoint_save_and_restore` | **PASSED** (State correctly written, flushed, and restored across instances) |
| **Duplicate Prevention & Verification** | `test_jsoc_checkpoint_duplicate_prevention` | **PASSED** (Validated existing files recognized; redundant queries skipped) |
| **Interrupted / Corrupt Download Recovery** | `test_jsoc_checkpoint_interrupted_recovery` | **PASSED** (Files $\le 1\text{ KB}$ rejected; triggers re-download) |
| **Batch Partitioning (Max 50 Records)** | `test_jsoc_batch_chunking` | **PASSED** (120 records partitioned into $50 + 50 + 20$) |

---

## 5. Production Readiness

The `JSOCBatchDownloader` engine is fully tested and ready for deployment when full-scale dataset acquisition is approved.
