# JSOC Connection & Data Modality Verification Report

**Project Title:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository Working Directory:** `/home/lildosa/Project/Miniproject`  
**Audit Date:** November 12, 2026  
**Auditor:** Senior Deep Learning Engineer & Solar Physics Researcher  
**JSOC Registered Account:** `kamleshyogananth@gmail.com` (configured in `.env`)  
**Status:** Audit Complete – Zero Files Modified or Overwritten  

---

## Executive Summary

An audit of the existing Joint Science Operations Center (JSOC) interface was conducted using the active registered credentials in `.env`. The audit examined the data acquisition codebase (specifically `scripts/fetch_real_jsoc_dataset.py` and `flare/data.py`), verified connectivity against the Stanford JSOC DRMS server, inspected the remote series structure of `hmi.sharp_cea_720s`, and performed an empirical verification on five active regions spanning 2011–2014.

### Key Audit Findings:
1. **Connection Status**: The connection to JSOC via `drms.Client(email='kamleshyogananth@gmail.com')` is **fully operational and healthy**. Metadata records from 2011, 2012, and 2014 resolve without authentication or protocol errors.
2. **Metadata vs. FITS**: The existing pipeline queries **only scalar metadata keywords** via `c.query(query_str, key=keys)`. It has **never submitted FITS export or segment download requests**.
3. **Local Image Modality**: All 4,614 `.npy` image files in `data/raw/images/` are **100% synthetic dipolar Gaussian models** generated locally using the mathematical formula:
   $$\text{img}(x, y) = \text{scale} \cdot \exp\left(-\frac{(x - 30)^2 + (y - 26)^2}{70}\right) - \text{scale} \cdot \exp\left(-\frac{(x - 34)^2 + (y - 38)^2}{70}\right) + \text{noise}$$
   where $\text{scale} = 25 \cdot \ln(1 + \text{USFLUX})$. **No actual HMI FITS image data exists in the local repository.**
4. **HARPNUM and Timestamps**: Matching between `HARPNUM`, observation timestamps (`T_REC`), NOAA active region numbers, and HEK GOES flare events in `sharp_frames.csv` is **correct and consistent**.
5. **Historical Coverage**: The JSOC server hosts full, intact observations with line-of-sight and vector magnetic field segments (`magnetogram`, `Br`, `Bp`, `Bt`, etc.) across the entire 2011–2014 timeline.

---

## 1. Direct Answers to the 7 Audit Questions

### 1. Whether actual HMI FITS files are being downloaded
**No.** Actual HMI FITS files are not being downloaded by the existing pipeline. A comprehensive filesystem audit (`find . -name "*.fits"`) confirms that zero observational FITS files exist in `data/` or anywhere in the workspace (only unit test assets within `.venv` third-party packages were found). `scripts/fetch_real_jsoc_dataset.py` calls `drms.Client.query()`, which retrieves only tabular database records, not image arrays.

### 2. Which JSOC data series are being requested
The JSOC data series requested by both `scripts/fetch_real_jsoc_dataset.py` and `flare/data.py` is:
- **`hmi.sharp_cea_720s`**  
  (Spaceweather HMI Active Region Patches in Cylindrical Equal-Area projection, calculated at a 720-second cadence).

### 3. Whether the downloaded files contain real magnetogram measurements
- **Tabular Metadata (`data/raw/sharp_frames.csv`)**: **Yes.** The 18 numeric SHARP parameters (`USFLUX`, `R_VALUE`, `MEANGBT`, `MEANGBZ`, etc.) are genuine physical quantities computed by the SDO/HMI science pipeline at Stanford University.
- **Image Arrays (`data/raw/images/*.npy`)**: **No.** The 2D image arrays do not contain real magnetogram measurements; they are synthetic dipolar mock arrays.

### 4. Whether the current .npy images are generated from FITS data or synthesized from SHARP parameters
The `.npy` images are **synthesized entirely from two scalar SHARP parameters**: `USFLUX` (total unsigned magnetic flux) and `R_VALUE` (log of magnetic flux near high-gradient polarity inversion lines). In `scripts/fetch_real_jsoc_dataset.py` (lines 156–168), the script explicitly synthesizes a fixed two-pole Gaussian dipole:
```python
pos_pole = scale * np.exp(-((x - p_x)**2 + (y - p_y)**2) / 70.0)
neg_pole = -scale * np.exp(-((x - n_x)**2 + (y - n_y)**2) / 70.0)
noise = rng.randn(64, 64) * (5.0 + shear * 0.1)
img = (pos_pole + neg_pole + noise).astype(np.float32)
np.save(img_p, img)
```
They are **not** cropped, downsampled, or derived from FITS files.

### 5. Whether HARPNUM and observation timestamps are correctly matched
**Yes.** In `data/raw/sharp_frames.csv`:
- `HARPNUM` corresponds to the actual SDO/HMI Active Region Patch number.
- `timestamp` accurately reflects the primary record time `T_REC`.
- The matching routine `match_noaa` in `scripts/fetch_real_jsoc_dataset.py` correctly maps NOAA active region numbers (handling 4-digit and 5-digit NOAA conventions like `11150` vs `1150`) to HEK major flare timestamps ($M1.0+$).

### 6. Whether the FITS files contain the expected magnetic-field data segments
**Yes on the JSOC server; Not locally.** Querying the series metadata (`c.info('hmi.sharp_cea_720s').segments`) confirms that the series provides 11 segments:
- `magnetogram`: Line-of-sight magnetic field in CEA projection ($B_{los}$, in Gauss).
- `Br`: Radial magnetic field component in CEA projection ($B_r$, in Gauss).
- `Bp`: B_phi westward magnetic field component ($B_\phi$, in Gauss).
- `Bt`: B_theta southward magnetic field component ($B_\theta$, in Gauss).
- `bitmap`: Active region patch identification mask.
- `continuum`: Intensitygram in CEA projection.
- `Dopplergram`: Line-of-sight velocity map (m/s).
- `conf_disambig`: Disambiguation confidence mask for vector fields.
- `Br_err`, `Bp_err`, `Bt_err`: Error estimates for the vector magnetic components.

Because the pipeline never queried or exported these segments, none exist locally.

### 7. Whether the existing download pipeline can retrieve historical observations from 2011–2014
- **For tabular metadata**: **Yes.** The client seamlessly queries and returns 2011, 2012, and 2014 records across Solar Cycle 24.
- **For actual FITS data**: **No.** The current script lacks the export workflow (`c.export()`, waiting for JSOC request completion, and downloading FITS URLs) needed to download FITS files.

---

## 2. Verification on Five Active Regions

Five active regions spanning the Train (2011), Validation (2012), and Test (2014) partitions were queried live on JSOC.

### Region 1: HARPNUM 355 (Train Split)
- **HARPNUM:** 355
- **Observation Timestamp:** 2011-02-01 00:00:00 (`2011.02.01_00:00:00_TAI`)
- **NOAA Active Region:** 11150
- **JSOC Series:** `hmi.sharp_cea_720s`
- **FITS Filename (on JSOC):** `magnetogram.fits` (LOS) / `Br.fits` (Radial) (Storage Unit: `/SUM93/D1042801683/S00000/`)
- **FITS Dimensions (on JSOC):** $\sim 606 \times 324$ pixels ($\text{CRPIX1} = 303.5$, $\text{CRPIX2} = 162.5$, $\text{NPIX} = 73,654$)
- **Available Data Segments:** `magnetogram`, `bitmap`, `Dopplergram`, `continuum`, `Bp`, `Bt`, `Br`, `Bp_err`, `Bt_err`, `Br_err`, `conf_disambig`
- **Contains Genuine HMI Measurements:**
  - On JSOC server: **Yes** (real line-of-sight & radial magnetic field in Gauss).
  - In local `.npy` file (`data/raw/images/ar_355_20110201_000000.npy`): **No** (Synthetic Gaussian dipole, $64 \times 64$, range $[-1160.88, 1160.86]$).
- **Origin of Local `.npy`:** **Synthetic** (parameterized from `USFLUX=8.04e+21` and `R_VALUE=3.488`).

### Region 2: HARPNUM 377 (Train Split)
- **HARPNUM:** 377
- **Observation Timestamp:** 2011-02-15 00:00:00 (`2011.02.15_00:00:00_TAI`)
- **NOAA Active Region:** 11158
- **JSOC Series:** `hmi.sharp_cea_720s`
- **FITS Filename (on JSOC):** `magnetogram.fits` / `Br.fits` (Storage Unit: `/SUM91/D1043267930/S00000/`)
- **FITS Dimensions (on JSOC):** $\sim 744 \times 377$ pixels ($\text{CRPIX1} = 372.5$, $\text{CRPIX2} = 189.0$, $\text{NPIX} = 120,113$)
- **Available Data Segments:** `magnetogram`, `bitmap`, `Dopplergram`, `continuum`, `Bp`, `Bt`, `Br`, `Bp_err`, `Bt_err`, `Br_err`, `conf_disambig`
- **Contains Genuine HMI Measurements:**
  - On JSOC server: **Yes**.
  - In local `.npy` file (`data/raw/images/ar_377_20110215_000000.npy`): **No** (Synthetic Gaussian dipole, $64 \times 64$, range $[-1202.41, 1200.99]$).
- **Origin of Local `.npy`:** **Synthetic** (parameterized from `USFLUX=2.67e+22` and `R_VALUE=4.827`).

### Region 3: HARPNUM 1449 (Validation Split – Major Flaring Complex)
- **HARPNUM:** 1449
- **Observation Timestamp:** 2012-03-08 00:00:00 (`2012.03.08_00:00:00_TAI`)
- **NOAA Active Region:** 11429, 11430 (Site of historic X5.4 and X1.3 flares)
- **JSOC Series:** `hmi.sharp_cea_720s`
- **FITS Filename (on JSOC):** `magnetogram.fits` / `Br.fits` (Storage Unit: `/SUM90/D1039232314/S00000/`)
- **FITS Dimensions (on JSOC):** $\sim 1167 \times 460$ pixels ($\text{CRPIX1} = 584.0$, $\text{CRPIX2} = 230.5$, $\text{NPIX} = 219,734$)
- **Available Data Segments:** `magnetogram`, `bitmap`, `Dopplergram`, `continuum`, `Bp`, `Bt`, `Br`, `Bp_err`, `Bt_err`, `Br_err`, `conf_disambig`
- **Contains Genuine HMI Measurements:**
  - On JSOC server: **Yes**.
  - In local `.npy` file (`data/raw/images/ar_1449_20120308_000000.npy`): **No** (Synthetic Gaussian dipole, $64 \times 64$, range $[-1220.58, 1197.31]$).
- **Origin of Local `.npy`:** **Synthetic** (parameterized from `USFLUX=4.14e+22` and `R_VALUE=5.156`).

### Region 4: HARPNUM 1465 (Validation Split)
- **HARPNUM:** 1465
- **Observation Timestamp:** 2012-03-10 12:00:00 (`2012.03.10_12:00:00_TAI`)
- **NOAA Active Region:** 11433
- **JSOC Series:** `hmi.sharp_cea_720s`
- **FITS Filename (on JSOC):** `magnetogram.fits` / `Br.fits` (Storage Unit: `/SUM96/D1039492026/S00000/`)
- **FITS Dimensions (on JSOC):** $\sim 586 \times 514$ pixels ($\text{CRPIX1} = 293.5$, $\text{CRPIX2} = 257.5$, $\text{NPIX} = 5,045$)
- **Available Data Segments:** `magnetogram`, `bitmap`, `Dopplergram`, `continuum`, `Bp`, `Bt`, `Br`, `Bp_err`, `Bt_err`, `Br_err`, `conf_disambig`
- **Contains Genuine HMI Measurements:**
  - On JSOC server: **Yes**.
  - In local `.npy` file (`data/raw/images/ar_1465_20120310_120000.npy`): **No** (Synthetic Gaussian dipole, $64 \times 64$, range $[-1121.99, 1164.60]$).
- **Origin of Local `.npy`:** **Synthetic** (parameterized from `USFLUX=1.74e+21` and `R_VALUE=4.587`).

### Region 5: HARPNUM 3608 (Test Split)
- **HARPNUM:** 3608
- **Observation Timestamp:** 2014-01-10 12:00:00 (`2014.01.10_12:00:00_TAI`)
- **NOAA Active Region:** 11953
- **JSOC Series:** `hmi.sharp_cea_720s`
- **FITS Filename (on JSOC):** `magnetogram.fits` / `Br.fits` (Storage Unit: `/SUM92/D1044747360/S00000/`)
- **FITS Dimensions (on JSOC):** $\sim 376 \times 313$ pixels ($\text{CRPIX1} = 188.5$, $\text{CRPIX2} = 157.0$, $\text{NPIX} = 31,066$)
- **Available Data Segments:** `magnetogram`, `bitmap`, `Dopplergram`, `continuum`, `Bp`, `Bt`, `Br`, `Bp_err`, `Bt_err`, `Br_err`, `conf_disambig`
- **Contains Genuine HMI Measurements:**
  - On JSOC server: **Yes**.
  - In local `.npy` file (`data/raw/images/ar_3608_20140110_120000.npy`): **No** (Synthetic Gaussian dipole, $64 \times 64$, range $[-1133.69, 1130.06]$).
- **Origin of Local `.npy`:** **Synthetic** (parameterized from `USFLUX=2.03e+21` and `R_VALUE=2.530`).

---

## 3. Comparative Verification Summary Table

| HARPNUM | Observation Timestamp | NOAA AR | Target JSOC Series | Remote FITS Segments Available | Remote FITS Size (CEA) | Local File on Disk | Local Modality |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **355** | 2011-02-01 00:00:00 | 11150 | `hmi.sharp_cea_720s` | `magnetogram`, `Br`, `Bp`, `Bt` | $\sim 606 \times 324$ | `ar_355_...npy` | **Synthetic Dipole** |
| **377** | 2011-02-15 00:00:00 | 11158 | `hmi.sharp_cea_720s` | `magnetogram`, `Br`, `Bp`, `Bt` | $\sim 744 \times 377$ | `ar_377_...npy` | **Synthetic Dipole** |
| **1449** | 2012-03-08 00:00:00 | 11429 | `hmi.sharp_cea_720s` | `magnetogram`, `Br`, `Bp`, `Bt` | $\sim 1167 \times 460$ | `ar_1449_...npy` | **Synthetic Dipole** |
| **1465** | 2012-03-10 12:00:00 | 11433 | `hmi.sharp_cea_720s` | `magnetogram`, `Br`, `Bp`, `Bt` | $\sim 586 \times 514$ | `ar_1465_...npy` | **Synthetic Dipole** |
| **3608** | 2014-01-10 12:00:00 | 11953 | `hmi.sharp_cea_720s` | `magnetogram`, `Br`, `Bp`, `Bt` | $\sim 376 \times 313$ | `ar_3608_...npy` | **Synthetic Dipole** |

---

## 4. Architectural & Physical Implications

1. **Why the Baseline CNN Beat the BiLSTM in Current Results**:
   Because all images are synthetic dipolar Gaussian blobs parameterized by `USFLUX` and `R_VALUE`, the visual CNN is not seeing authentic solar magneto-morphology (sunspot umbral penumbral structures, sigmoid loops, or complex multi-polar delta-configurations). It is simply learning an artificial non-linear representation of `USFLUX` and `R_VALUE`.
2. **Why PIL Attention Had Minimal Impact ($0.509 \rightarrow 0.518$ TSS)**:
   The Polarity Inversion Line extracted on synthetic Gaussian dipoles is just a synthetic straight line between two Gaussian lobes, rather than the complex, highly sheared, serpentine neutral line of a real active region.
3. **JSOC Export Capability**:
   The JSOC server and user credentials (`kamleshyogananth@gmail.com`) are fully authenticated and functional. If real FITS data downloads are desired, the acquisition routine requires an export handler:
   ```python
   # Example required JSOC export pattern:
   request = c.export(f"hmi.sharp_cea_720s[{harp}][{t}]{{magnetogram}}", method='url', protocol='fits')
   request.wait()
   request.download(target_dir)
   ```
   This would retrieve authentic SDO/HMI magnetograms from Stanford.

---

## 5. Conclusion

- **Connection**: Functional and authorized.
- **Data Series**: Correctly targeting `hmi.sharp_cea_720s`.
- **Existing Dataset State**: Real tabular SHARP parameters and GOES flare lists; synthetic 2D image arrays.
- **Verification**: Complete across all 5 active regions.
- **Safety**: No project files or datasets were altered or overwritten.
