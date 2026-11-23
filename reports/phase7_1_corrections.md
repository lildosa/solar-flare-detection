# Phase 7.1 — Implementation of Audit Corrections

**Project Title:** CNN-BiLSTM Based Solar Flare Prediction Using Solar Images and Magnetic Data  
**Repository Directory:** `/home/lildosa/Project/Miniproject`  
**Date:** November 13, 2026  
**Auditor / Engineer:** Senior Deep Learning Engineer & Solar Physics Researcher  
**Status:** All Four Audit Corrections Implemented & Verified | 29 / 29 Tests Passing  

---

## 1. Executive Summary

In response to the Phase 7 Independent Scientific Audit recommendation (**B. APPROVED AFTER SPECIFIC CORRECTIONS**), this phase implemented and tested the four mandated corrections across the real SDO/HMI pipeline.

All corrections were executed under strict restrictions:
- Zero additional JSOC downloads were triggered.
- Zero models were retrained.
- Synthetic source datasets (`data/raw/images/`) and raw FITS files (`data/raw/hmi/`) remain 100% untouched.
- Existing single-channel experimental baselines remain intact with zero breaking changes.

---

## 2. Correction 1: Post-Interpolation Boundary Masking

### 2.1 Problem Identified in Audit
When downsampling high-resolution FITS magnetograms (e.g., $514 \times 586$ in HARPNUM 1465) to $64 \times 64$, continuous bilinear spline interpolation (`scipy.ndimage.zoom` with `order=1`) was applied across the solar disk boundary.
While invalid off-disk pixels were temporarily set to $0.0$ prior to zoom, the spatial interpolation filter blended edge photospheric magnetic elements into adjacent invalid pixels. As a result, **17 boundary pixels outside the solar disk** received spurious, non-zero magnetic fields (up to $+465.4\text{ G}$ and $-209.4\text{ G}$).

### 2.2 Implementation
In both `scripts/validate_and_preprocess_pilot.py` and `scripts/download_and_process_hmi.py`:
1. The discrete validity mask is downsampled using nearest-neighbor interpolation (`order=0`) and cast to boolean (`valid_mask_64`).
2. After bilinear interpolation of continuous segments (`Br`, `Bp`, `Bt`, `magnetogram`, `continuum`, `Dopplergram`), the resampled array is masked:
   ```python
   if seg == "bitmap":
       proc_64 = zoom(cleaned, (zoom_y, zoom_x), order=0).astype(np.int8)
   else:
       proc_64 = zoom(cleaned, (zoom_y, zoom_x), order=1).astype(np.float32)
       # Correction 1: Enforce zero boundary bleed outside the solar disk
       proc_64[~valid_mask_64] = 0.0
       assert np.all(proc_64[~valid_mask_64] == 0.0), f"Boundary bleed in {seg}!"
   ```
3. Decoupled boolean validity masks (`real_ar_*_validmask.npy`) are stored alongside field arrays.

### 2.3 Verification Results
- In HARPNUM 1465, exactly **2,608 pixels** are off-disk / invalid.
- Prior to correction: 2,591 pixels were 0.0; 17 pixels contained non-zero bleed.
- **After correction: exactly 2,608 out of 2,608 invalid pixels are 0.0 (100.0% zeroed)**.
- Verified by unit tests: `test_invalid_boundary_pixels_eliminated` and `test_mask_isolation_from_magnetic_flux`.

---

## 3. Correction 2: Physical Unit Labeling and Flux Formulation

### 3.1 Problem Identified in Audit
Phase 4 documentation labeled magnetic flux in units of "Gauss" ($\text{G}$), computing $\sum |B_r|$. Gauss is the unit of magnetic flux density ($1\text{ G} = 1\text{ Mx}/\text{cm}^2 = 10^{-4}\text{ T}$), whereas magnetic flux is a surface integral requiring an area element, properly measured in Maxwells ($\text{Mx}$).

### 3.2 Implementation & Exact Surface Area
In Cylindrical Equal-Area (CEA) projection with uniform grid step $\Delta \theta = 0.03^\circ$, every native pixel covers equal physical surface area on the solar sphere:
$$dA_{\text{native}} = (R_\odot \Delta \theta)^2 = \left(6.96 \times 10^{10}\text{ cm} \times 0.03 \times \frac{\pi}{180}\right)^2 \approx 1.328054 \times 10^{15}\text{ cm}^2$$

For the resampled $64 \times 64$ grid:
$$dA_{\text{resamp}} = dA_{\text{native}} \times \left(\frac{H_{\text{orig}} \cdot W_{\text{orig}}}{64 \times 64}\right)$$

Physical flux is calculated strictly as:
$$\Phi_{\text{unsigned}} = \sum_{(i,j) \in \text{valid}} |B_r(i,j)| \times dA \quad [\text{Maxwells}]$$
$$\Phi_{\text{signed}} = \sum_{(i,j) \in \text{valid}} B_r(i,j) \times dA \quad [\text{Maxwells}]$$

### 3.3 Verification
- All pipeline printouts, CSV exports (`reports/phase7_flux_audit.csv`), and validation reports now strictly cite **Gauss ($\text{G}$)** for local field strengths and **Maxwells ($\text{Mx}$)** for total magnetic flux.
- Unsigned flux values across pilot regions are confirmed on the order of $10^{21}$ to $10^{23}\text{ Mx}$, matching JSOC SHARP `USFLUX` scale.
- Verified by unit test: `test_physical_flux_unit_labeling_and_cea_area`.

---

## 4. Correction 3: Two-Channel CNN Input Strategy

### 4.1 Architecture Preparation
To prevent convolutional feature maps from being corrupted by sharp step gradients along the solar limb, the data pipeline has been extended to support dual-channel $(2, 64, 64)$ input tensors.

Implemented in `flare/data.py`:
```python
def build_two_channel_hmi_tensor(
    br_data: Union[str, Path, np.ndarray],
    mask_data: Union[str, Path, np.ndarray],
    scale_factor: float = 1000.0,
    clip_range: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
```

### 4.2 Tensor Specifications
- **Shape:** Strictly `(2, 64, 64)`.
- **Dtype:** `np.float32`.
- **Channel 0 (Physical Field):** $B_r / 1000.0$. Continuous values in range $[-3.5, +3.5]$.
- **Channel 1 (Validity Mask):** Float32 representation in $\{0.0, 1.0\}$, where $1.0 = \text{valid photosphere}$ and $0.0 = \text{off-disk outer space}$.
- **Backward Compatibility:** `SolarFlareDataset` includes a `use_two_channel: bool = False` flag. When `False` (default), it emits single-channel `(seq_len, 1, 64, 64)` tensors, ensuring zero breaking changes for existing code and tests.

### 4.3 Required Model Architectural Changes for Later Training
To transition the CNN from single-channel to dual-channel when training begins:
1. **First Convolution Layer:**
   In `flare/models.py`, `CNNBackbone` defines `self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)`.
   This must be updated to accept `in_channels=2`:
   ```python
   self.conv1 = nn.Conv2d(2, 32, kernel_size=3, padding=1)
   ```
2. **Transfer Learning / Pre-trained Weight Adaptation:**
   If initializing from a pre-trained single-channel checkpoint:
   - The original weight shape is `(32, 1, 3, 3)`.
   - The new weight shape is `(32, 2, 3, 3)`.
   - Channel 0 weights are copied directly from the checkpoint; Channel 1 weights are initialized to small random values (or zero) so training starts smoothly from the single-channel prior.
3. **Explicit Mask-Aware Operations (Partial Convolutions):**
   *Critical Scientific Finding:* Feeding the mask as Channel 1 allows standard convolutional filters to learn limb edge features, but does not strictly prevent spatial pooling or deeper convolutional layers from diluting signals near the limb. In future model iterations (e.g. Variant E), incorporating Partial Convolutions (Liu et al., 2018) or explicit mask-gated convolutions is recommended for limb active regions.

---

## 5. Correction 4: JSOC Acquisition Checkpointing Engine

### 5.1 Production-Grade Batch Acquisition Engine
Implemented `JSOCBatchDownloader` in `scripts/download_and_process_hmi.py`.

### 5.2 Key Features
1. **Batch Size Cap:** Enforces `max_batch_size = 50` active-region records per DRMS query to respect Stanford JSOC server queue limits and prevent `status=7` ("User has pending requests") errors.
2. **Persistent JSON Checkpoint:** Maintained at `data/raw/hmi/checkpoint.json`. Tracks:
   - `completed_records`: dict of verified records with download timestamps and file lists.
   - `failed_records`: dict of records that encountered network or export errors.
   - `last_updated`: ISO timestamp of latest checkpoint flush.
3. **Atomic State Flushing:** Checkpoints are written to a temporary file (`checkpoint.json.tmp`) and atomically renamed, guaranteeing that process interruption never corrupts the state.
4. **Duplicate Detection & Integrity Validation:** Prior to initiating any network export, `is_record_completed` checks whether all 7 segments exist locally and verifies that each file is readable by `astropy.io.fits` with non-empty 2D data arrays. Redundant downloads are skipped.
5. **Rate Limiting & Retries:** Introduces configurable inter-batch delays (`rate_limit_delay_sec = 2.0s`) and 3-attempt exponential backoff on HTTP socket transfers.
6. **Dry-Run Capability:** `dry_run=True` permits verification of batching, existing local file recognition, and state persistence without sending network requests.

---

## 6. Deliverable Files and References

| Deliverable | Path | Status |
|---|---|:---:|
| **Corrections Master Report** | [reports/phase7_1_corrections.md](file:///home/lildosa/Project/Miniproject/reports/phase7_1_corrections.md) | Complete |
| **Test Results Report** | [reports/phase7_1_test_results.md](file:///home/lildosa/Project/Miniproject/reports/phase7_1_test_results.md) | Complete |
| **Checkpointing Validation** | [reports/phase7_1_checkpointing_validation.md](file:///home/lildosa/Project/Miniproject/reports/phase7_1_checkpointing_validation.md) | Complete |
| **Updated Preprocessor** | [scripts/validate_and_preprocess_pilot.py](file:///home/lildosa/Project/Miniproject/scripts/validate_and_preprocess_pilot.py) | Verified |
| **Downloader & Checkpointer** | [scripts/download_and_process_hmi.py](file:///home/lildosa/Project/Miniproject/scripts/download_and_process_hmi.py) | Verified |
| **Data Pipeline & Two-Channel** | [flare/data.py](file:///home/lildosa/Project/Miniproject/flare/data.py) | Verified |
| **Phase 7.1 Unit Tests** | [tests/test_phase7_1_corrections.py](file:///home/lildosa/Project/Miniproject/tests/test_phase7_1_corrections.py) | 8/8 Passed |
| **Complete Test Suite** | `tests/` | 29/29 Passed |

---

*(Phase 7.1 implementation complete. Standing by for your approval.)*
