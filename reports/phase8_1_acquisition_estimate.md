# Phase 8.1: SDO/HMI Acquisition Capacity & Runtime Estimate

**Audited:** 2026-11-15T14:11:56.784934  
**Target Dataset Scope:** 3,070 observations across 102 active regions  
**Currently Acquired:** 39 observations (273 FITS files, 312 NumPy arrays)  
**Remaining Scope:** 3,031 observations (21,217 FITS files)  

---

## 1. Storage Capacity Requirements

Based on empirical Astropy file size measurements across the 273 downloaded FITS files:

| Storage Parameter | Empirical Value | Projected Total for Remaining Scope |
| :--- | :--- | :--- |
| **Mean Raw FITS File Size** | 186.61 KB | 21,217 FITS files $\times$ 186.61 KB |
| **Projected Raw FITS Disk Space** | — | **3.78 GB** |
| **Mean Processed NPY File Size** | 13.12 KB | 24,248 arrays $\times$ 13.12 KB |
| **Projected Processed Arrays Disk Space** | — | **310.80 MB (0.30 GB)** |
| **Total Additional Disk Space Required** | — | **4.08 GB** |
| **Current Available Workspace Storage** | — | **75 GB Available** |
| **Storage Safety Margin** | — | **18.4x Headroom** (Safe to Proceed) |

---

## 2. DRMS Export Batching Architecture

JSOC export policies restrict batch sizes to at most 50 records per export query to prevent server queue starvation.

- **Batch Grouping Policy:** Contiguous observation timestamps grouped by `HARPNUM` into chunks of $\le 50$ records.
- **Total Remaining Export Batches:** **111 DRMS export requests** across the 102 active regions:
  - Train (Feb 2011, 20 ARs): 24 export batches.
  - Validation (Mar 2012, 40 ARs): 42 export batches.
  - Test (Jan 2014, 42 ARs): 45 export batches.
- **Inter-Batch Delay:** 2.0 seconds rate-limiting pause between submissions ($111 \times 2.0\text{s} = 222\text{s}$).

---

## 3. Throughput & Execution Duration Model

Empirical throughput benchmarked during Phase 8 batch acquisitions:
- Observation batch submission + URL resolution: ~5.0 seconds per batch.
- Concurrent download (12 worker threads): ~1.8 seconds per observation (7 FITS files).
- Astropy validation + 64x64 boundary-masked preprocessing: ~0.7 seconds per observation.
- **Observed Throughput:** **~2.5 seconds per observation** (or 0.36 seconds per FITS segment).

$$\text{Total Estimated Runtime} = \frac{3031 \times 2.5\text{ s} + 222\text{ s}}{3600\text{ s/hr}} \approx 2.10 \text{ hours} \; (\sim 130 \text{ minutes})$$

---

## 4. JSOC Export Queue Stability & Error Handling

- **Export Status 0 (OK):** 100% of submitted batches (8/8) returned status 0 with instantaneous pre-computed file URLs.
- **JSOC Status 7 (Busy):** 0 encounters during testing. Handled via exponential backoff ($2^k \times 5\text{s}$ up to 3 retries).
- **Network Timeouts / Drops:** Handled via per-file retry logic (3 attempts with clean `.tmp` cleanup).
- **Interruption Recovery:** State persisted atomically to `checkpoint.json` after every completed observation, allowing resuming at any point without re-downloading existing files.
