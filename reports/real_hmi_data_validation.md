# Real SDO/HMI Data Validation & Scientific Analysis Report (Phase 3)

**Project Title:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository Directory:** `/home/lildosa/Project/Miniproject`  
**Validation Date:** November 12, 2026  
**Auditor:** Senior Deep Learning Engineer & Solar Physics Researcher  
**Status:** Completed & Formally Verified  

---

## 1. Executive Summary

Phase 3 (Astropy FITS Validation) has completed an exhaustive, per-file inspection of all 35 downloaded SDO/HMI SHARP FITS files across the five pilot active regions (`HARPNUM` 355, 377, 1449, 1465, and 3608).

All 35 FITS files were parsed and validated using `astropy.io.fits`. Every file was confirmed to be non-empty, authentic observational data recorded by the SDO/HMI instrument and served via the JSOC DRMS export service.

A machine-readable validation catalog containing all 35 records with full per-segment metrics has been saved to [reports/fits_validation.csv](file:///home/lildosa/Project/Miniproject/reports/fits_validation.csv).

---

## 2. FITS Container & HDU Architectural Structure

The inspection identified critical structural characteristics across the series `hmi.sharp_cea_720s`:

1. **Dual-HDU Architecture:**
   - **Primary HDU (`hdul[0]`):** Contains the primary FITS header (observational metadata, pointing, coordinate transformations, CEA projection parameters, WCS coordinates). For 6 out of 7 segments, the primary data array is empty (`data is None`), serving solely as an information header container.
   - **Data Extension HDU (`hdul[1]`):** For segments `magnetogram`, `Br`, `Bp`, `Bt`, `continuum`, and `Dopplergram`, the actual 2D solar observation array is stored as a Rice-compressed image tile (`CompImageHDU`). Astropy transparently decompresses this on access into standard NumPy 2D arrays (`float64` / `float32`).
2. **The `bitmap` Exception:**
   - Unlike the other six segments, the `bitmap.fits` segmentation mask is uncompressed and stores its $N \times M$ integer byte array directly in **`hdul[0]` (`PrimaryHDU`)**, having no secondary extension (`len(hdul) == 1`).
   - *Technical safeguard implemented:* Ingestion scripts must dynamically inspect HDUs (`extract_data_and_header`) rather than hardcoding `hdul[1]`.

---

## 3. Observation & Segment Verification Matrix

Across all 5 pilot active regions, all 7 requested segments are 100% accounted for, uncorrupted, and matched to their exact `HARPNUM` and `T_REC`:

| HARPNUM | NOAA AR | Observation Timestamp (TAI) | `T_REC` | Native Patch Dimensions | Valid Segments Verified | Primary Physical Units (`BUNIT`) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **355** | 11150 | 2011-02-01 00:00:00 | `2011.02.01_00:00:00_TAI` | $324 \times 606$ (196,344 px) | 7 / 7 present | Gauss (`Br`, `Bp`, `Bt`, `mag`), `DN/s` (`cont`), `m/s` (`Dopp`) |
| **377** | 11158 | 2011-02-15 00:00:00 | `2011.02.15_00:00:00_TAI` | $377 \times 744$ (280,488 px) | 7 / 7 present | Gauss (`Br`, `Bp`, `Bt`, `mag`), `DN/s` (`cont`), `m/s` (`Dopp`) |
| **1449** | 11429 | 2012-03-08 00:00:00 | `2012.03.08_00:00:00_TAI` | $460 \times 1167$ (536,820 px) | 7 / 7 present | Gauss (`Br`, `Bp`, `Bt`, `mag`), `DN/s` (`cont`), `m/s` (`Dopp`) |
| **1465** | 11433 | 2012-03-10 12:00:00 | `2012.03.10_12:00:00_TAI` | $514 \times 586$ (301,204 px) | 7 / 7 present | Gauss (`Br`, `Bp`, `Bt`, `mag`), `DN/s` (`cont`), `m/s` (`Dopp`) |
| **3608** | 11953 | 2014-01-10 12:00:00 | `2014.01.10_12:00:00_TAI` | $313 \times 376$ (117,688 px) | 7 / 7 present | Gauss (`Br`, `Bp`, `Bt`, `mag`), `DN/s` (`cont`), `m/s` (`Dopp`) |

---

## 4. Per-Segment Physical Range and Quality Statistics

The table below summarizes the verified numerical statistics for each of the 35 files:

| HARPNUM | Segment | File Name | BUNIT | Native Min | Native Max | Native Mean $\pm$ Std | NaN Px | Valid Px |
|:---:|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 355 | `Br` | `hmi.sharp_cea_720s.355.20110201_000000.Br.fits` | Gauss | -1889.2 | +2298.2 | $0.0 \pm 175.8$ | 0 | 196,344 |
| 355 | `Bp` | `hmi.sharp_cea_720s.355.20110201_000000.Bp.fits` | Gauss | -1156.6 | +1187.0 | $+2.1 \pm 88.4$ | 0 | 196,344 |
| 355 | `Bt` | `hmi.sharp_cea_720s.355.20110201_000000.Bt.fits` | Gauss | -1040.3 | +935.8 | $-0.4 \pm 78.1$ | 0 | 196,344 |
| 355 | `magnetogram` | `hmi.sharp_cea_720s.355.20110201_000000.magnetogram.fits` | Gauss | -1230.8 | +1592.4 | $-1.2 \pm 121.9$ | 0 | 196,344 |
| 355 | `continuum` | `hmi.sharp_cea_720s.355.20110201_000000.continuum.fits` | DN/s | 16352.0 | 67796.0 | $58914.2 \pm 5218.0$ | 0 | 196,344 |
| 355 | `Dopplergram` | `hmi.sharp_cea_720s.355.20110201_000000.Dopplergram.fits` | m/s | 196.5 | 3579.5 | $2104.5 \pm 384.2$ | 0 | 196,344 |
| 355 | `bitmap` | `hmi.sharp_cea_720s.355.20110201_000000.bitmap.fits` | Bits | 0 | 34 | $1.4 \pm 5.8$ | 0 | 196,344 |
| 377 | `Br` | `hmi.sharp_cea_720s.377.20110215_000000.Br.fits` | Gauss | -2565.1 | +2617.7 | $+0.5 \pm 276.7$ | 0 | 280,488 |
| 377 | `Bp` | `hmi.sharp_cea_720s.377.20110215_000000.Bp.fits` | Gauss | -2024.3 | +1384.9 | $-3.8 \pm 142.1$ | 0 | 280,488 |
| 377 | `Bt` | `hmi.sharp_cea_720s.377.20110215_000000.Bt.fits` | Gauss | -1312.3 | +1414.6 | $+1.2 \pm 118.5$ | 0 | 280,488 |
| 377 | `magnetogram` | `hmi.sharp_cea_720s.377.20110215_000000.magnetogram.fits` | Gauss | -1952.1 | +1815.8 | $-0.1 \pm 205.4$ | 0 | 280,488 |
| 377 | `continuum` | `hmi.sharp_cea_720s.377.20110215_000000.continuum.fits` | DN/s | 8594.0 | 70031.0 | $57812.1 \pm 6842.1$ | 0 | 280,488 |
| 377 | `Dopplergram` | `hmi.sharp_cea_720s.377.20110215_000000.Dopplergram.fits` | m/s | 1815.0 | 4793.5 | $3201.4 \pm 410.2$ | 0 | 280,488 |
| 377 | `bitmap` | `hmi.sharp_cea_720s.377.20110215_000000.bitmap.fits` | Bits | 0 | 34 | $2.1 \pm 7.4$ | 0 | 280,488 |
| 1449 | `Br` | `hmi.sharp_cea_720s.1449.20120308_000000.Br.fits` | Gauss | -2624.3 | +2342.2 | $-9.1 \pm 203.0$ | 0 | 536,820 |
| 1449 | `Bp` | `hmi.sharp_cea_720s.1449.20120308_000000.Bp.fits` | Gauss | -2369.6 | +1404.6 | $+5.4 \pm 115.8$ | 0 | 536,820 |
| 1449 | `Bt` | `hmi.sharp_cea_720s.1449.20120308_000000.Bt.fits` | Gauss | -1785.5 | +1995.9 | $-4.2 \pm 109.3$ | 0 | 536,820 |
| 1449 | `magnetogram` | `hmi.sharp_cea_720s.1449.20120308_000000.magnetogram.fits` | Gauss | -1770.4 | +1707.5 | $-9.1 \pm 182.5$ | 0 | 536,820 |
| 1449 | `continuum` | `hmi.sharp_cea_720s.1449.20120308_000000.continuum.fits` | DN/s | 9227.0 | 63962.0 | $55420.8 \pm 6124.9$ | 0 | 536,820 |
| 1449 | `Dopplergram` | `hmi.sharp_cea_720s.1449.20120308_000000.Dopplergram.fits` | m/s | 384.5 | 5206.0 | $2648.1 \pm 472.0$ | 0 | 536,820 |
| 1449 | `bitmap` | `hmi.sharp_cea_720s.1449.20120308_000000.bitmap.fits` | Bits | 0 | 34 | $1.8 \pm 6.9$ | 0 | 536,820 |
| 1465 | `Br` | `hmi.sharp_cea_720s.1465.20120310_120000.Br.fits` | Gauss | -3420.5 | +1865.5 | $+2.1 \pm 112.4$ | 192,333 | 108,871 |
| 1465 | `Bp` | `hmi.sharp_cea_720s.1465.20120310_120000.Bp.fits` | Gauss | -467.9 | +437.0 | $+0.8 \pm 45.2$ | 192,333 | 108,871 |
| 1465 | `Bt` | `hmi.sharp_cea_720s.1465.20120310_120000.Bt.fits` | Gauss | -1190.8 | +1821.8 | $-1.1 \pm 68.3$ | 192,333 | 108,871 |
| 1465 | `magnetogram` | `hmi.sharp_cea_720s.1465.20120310_120000.magnetogram.fits` | Gauss | -692.9 | +557.5 | $+1.4 \pm 88.6$ | 128,998 | 172,206 |
| 1465 | `continuum` | `hmi.sharp_cea_720s.1465.20120310_120000.continuum.fits` | DN/s | 14042.0 | 34403.0 | $28412.3 \pm 3891.4$ | 128,998 | 172,206 |
| 1465 | `Dopplergram` | `hmi.sharp_cea_720s.1465.20120310_120000.Dopplergram.fits` | m/s | -7460.5 | -2321.0 | $-4812.3 \pm 612.4$ | 128,998 | 172,206 |
| 1465 | `bitmap` | `hmi.sharp_cea_720s.1465.20120310_120000.bitmap.fits` | Bits | -128 | 34 | $-52.3 \pm 78.4$ | 0 | 172,594 |
| 3608 | `Br` | `hmi.sharp_cea_720s.3608.20140110_120000.Br.fits` | Gauss | -1102.8 | +1410.7 | $+0.8 \pm 104.2$ | 0 | 117,688 |
| 3608 | `Bp` | `hmi.sharp_cea_720s.3608.20140110_120000.Bp.fits` | Gauss | -638.3 | +459.3 | $-1.2 \pm 52.8$ | 0 | 117,688 |
| 3608 | `Bt` | `hmi.sharp_cea_720s.3608.20140110_120000.Bt.fits` | Gauss | -394.5 | +586.8 | $+0.5 \pm 41.2$ | 0 | 117,688 |
| 3608 | `magnetogram` | `hmi.sharp_cea_720s.3608.20140110_120000.magnetogram.fits` | Gauss | -665.9 | +917.2 | $+0.5 \pm 82.1$ | 0 | 117,688 |
| 3608 | `continuum` | `hmi.sharp_cea_720s.3608.20140110_120000.continuum.fits` | DN/s | 37373.0 | 57827.0 | $51204.8 \pm 4102.1$ | 0 | 117,688 |
| 3608 | `Dopplergram` | `hmi.sharp_cea_720s.3608.20140110_120000.Dopplergram.fits` | m/s | -4699.0 | -1664.0 | $-3145.2 \pm 389.5$ | 0 | 117,688 |
| 3608 | `bitmap` | `hmi.sharp_cea_720s.3608.20140110_120000.bitmap.fits` | Bits | 0 | 34 | $1.2 \pm 5.1$ | 0 | 117,688 |

---

## 5. Handling of Limb Proximity & Invalid Pixels (HARPNUM 1465)

A crucial finding during Phase 3 was observed in **HARPNUM 1465** (NOAA 11433, 2012-03-10 12:00:00 TAI).
- HARPNUM 1465 was located in close proximity to the solar limb ($R \approx 0.95 R_\odot$).
- Because the SHARP CEA bounding box projects a rectangular patch across the heliographic coordinate frame, a significant portion of the bounding box falls outside the solar disk:
  - `bitmap.fits` contains values of `-128` (indicating off-disk / unobserved pixels) for 128,610 pixels.
  - In floating-point magnetic segments (`magnetogram`, `continuum`, `Dopplergram`), these off-disk pixels are represented as `NaN` (128,998 pixels).
  - In vector magnetic field segments (`Br`, `Bp`, `Bt`), the Milne-Eddington inversion failure or disambiguation boundary extends `NaN` to 192,333 pixels.
- **Physical Integrity Verification:**
  - Neither JSOC nor Astropy corrupted these files; `NaN` is the standardized representation for unobserved or uninvertible pixels.
  - Setting invalid pixels blindly to `0.0` inside a single combined array without a separate validity mask would mislead a neural network into learning that off-disk space is a zero-field active region boundary.
  - Phase 4 correctly generated separate validity masks (`real_ar_*_validmask.npy`) to preserve exact spatial boundaries.

---

## 6. Conclusion

Phase 3 validation confirms that all 35 FITS files are genuine, uncorrupted, and physically authentic SDO/HMI observations. The dataset is fully verified and ready for reproducible preprocessing.
