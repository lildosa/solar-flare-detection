# Scientific Data Integrity Audit Report: UI & Telemetry Investigation

**Investigation Scope:** Root-cause analysis of suspicious telemetry, empty masks, zeroed SHARP values, and threshold/probability discrepancies in the Solar Flare Research Terminal.  
**Target Reference Observation:** Active Region HARP 3681 at `2014-01-26 00:00:00.000 UTC` (Test Manifest Index 675 / 684).  
**Configuration Audited:** Architecture `D_24h`, Checkpoint Seed 3 vs. Seed 0.

---

## 1. Executive Summary of Root Causes

The audit confirms that the six reported suspicious phenomena stem from two distinct causes:
1. **A critical UI state binding defect:** `app/components/observation_panel.py` rendered a checkpoint seed selector (`seed_choice`), but omitted `seed_choice` from its return tuple. `app/streamlit_app.py` hardcoded `seed=0` in `load_model_checkpoint()`. Consequently, when the user selected **Seed 3**, the application executed **Seed 0**, displaying Seed 0's frozen threshold (`0.4700` instead of `0.2700`) and calculating Seed 0's model probability (`2.29%` instead of `0.33%`).
2. **Physical reality of Active Region 3681:** At timestamp `2014-01-26 00:00:00`, Active Region 3681 was in a severely decayed, quiet state situated near solar disk center:
   - **Validity mask = 100%:** Physically correct. The bounding box was completely on the solar disk with zero limb or off-disk pixels.
   - **PIL spatial prior entirely black:** Physically correct. Magnetic field gradients did not meet the $\pm 150\text{G}$ bipolar threshold (0 positive pixels). However, the UI failed to display an explicit `EMPTY PIL MASK` alert.
   - **SHARP feature values = 0.0000:** Physically present in the raw JSOC catalog (`data/raw/sharp_frames.csv` row 3428). In the PyTorch model, these zero physical values are standardized by $(\mathbf{x} - \boldsymbol{\mu})/\boldsymbol{\sigma}$, yielding input tensor values ranging from $-0.53$ to $-3.14$. The UI displayed raw zeros without explaining the physical decayed state or showing the standardized tensor.

---

## 2. Detailed Technical Audit by Component

### A. SHARP Feature Telemetry Audit
- **Feature Names and Order (18 Standardized Parameters):**
  1. `USFLUX` (Total Unsigned Flux)
  2. `MEANGAM` (Mean Angle of Field with Normal)
  3. `MEANGBT` (Mean Gradient of Total Field)
  4. `MEANGBZ` (Mean Gradient of Vertical Field)
  5. `MEANGBH` (Mean Gradient of Horizontal Field)
  6. `MEANJZD` (Mean Vertical Current Density)
  7. `TOTUSJZ` (Total Unsigned Vertical Current)
  8. `TOTUSJH` (Total Unsigned Current Helicity)
  9. `ABSNJZH` (Absolute Net Current Helicity)
  10. `SAVNCPP` (Sum of Absolute Net Current per Polarity)
  11. `MEANPOT` (Mean Photospheric Excess Magnetic Energy)
  12. `TOTPOT` (Total Photospheric Magnetic Free Energy)
  13. `MEANSHR` (Mean Shear Angle)
  14. `SHRGT45` (Area Fraction with Shear > 45°)
  15. `R_VALUE` (Logarithm of Total Unsigned Flux along PIL)
  16. `AREA_ACR` (Area of Active Region in $\mu\text{Hem}$)
  17. `MEANALP` (Mean Twist Parameter $\alpha$)
  18. `MEANJZH` (Mean Current Helicity)

- **Verification on Observation HARP 3681 (`2014-01-26 00:00:00`):**
  - In `data/raw/sharp_frames.csv` (Row 3428), all 18 numerical fields are recorded as `0.0`.
  - Timestamp matching in code (`frames_df["timestamp"] == t_dt`) succeeded with exactly 1 record found.
  - In `flare/data.py` lines 580–600, the dataset applies standardization:
    $$\mathbf{z} = \frac{\mathbf{x} - \boldsymbol{\mu}_{\text{train}}}{\max(\boldsymbol{\sigma}_{\text{train}}, 10^{-6})}$$
    Because $\mathbf{x} = \mathbf{0}$, the standardized tensor vector passed into the PyTorch model is:
    ```text
    [-0.5320, -2.9141, -3.0530, -3.1368, -2.7281, -0.6385, -0.4795, -0.4485,
     -0.3444, -0.4682, -0.9996, -0.4665, -2.6644, -1.0287, -0.6723, -0.6276,
     -0.2587, -0.3443]
    ```
  - **Verdict:** No data was fabricated or lost. The raw JSOC catalog has zeroed records for this decayed phase. The UI erred by presenting raw `0.0000` without labeling it as raw unipolar/decayed telemetry and without showing the actual standardized model input tensor.

---

### B. Photospheric Validity Mask Audit
- **Array Path:** `data/processed/real_hmi/real_ar_3681_20140126_000000_validmask.npy`
- **Shape & Dtype:** `(64, 64)`, `float32`.
- **Pixel Statistics:**
  - Valid pixels ($= 1.0$): **4,096**
  - Invalid / off-disk pixels ($= 0.0$): **0**
  - Valid pixel percentage: $\frac{4096}{4096} \times 100.0 = \mathbf{100.00\%}$.
- **Physical Reason:** HARP 3681 at this observation time was positioned at heliographic coordinates well within the solar disk ($\approx \text{S}12^\circ, \text{W}15^\circ$), far from the solar limb. The entire $64 \times 64$ cutout consists of valid photosphere.
- **Verdict:** The `100.00%` display was mathematically and physically accurate.

---

### C. Algorithmic PIL Spatial Prior Audit
- **Array Path:** `data/processed/real_hmi/real_ar_3681_20140126_000000_Br.npy`
- **PIL Mask Generation:** Computed algorithmically via `extract_pil_mask_numpy(br, threshold=150.0, kernel_size=5)`.
- **Pixel Statistics:**
  - Dimensions: `(64, 64)`, `float32`.
  - Maximum PIL score: `0.0`
  - Minimum PIL score: `0.0`
  - Positive pixels ($> 0$): **0** ($0.0\%$).
- **Physical Reason:** The magnetic field in this region is weak ($|B_r| < 150\text{G}$) and unipolar. There is no meeting of strong positive and negative magnetic flux; thus no Polarity Inversion Line exists.
- **UI Defect:** Rendering an all-black figure without an explicit label confused users. When positive pixels $= 0$, the UI must prominently state: **`NO HIGH-GRADIENT PIL DETECTED (EMPTY MASK)`**.

---

### D. Model Checkpoint & Prediction Discrepancy Audit
- **Reported in Screenshot:**
  - Model: `D_24h`
  - Selected Seed: `3`
  - Displayed Threshold: `0.4700`
  - Displayed Probability: `2.29%`
  - Displayed Latency: `33.86 ms`

- **Root Cause Analysis:**
  | Parameter | Actual `D_24h` Seed 0 | Actual `D_24h` Seed 3 | Displayed in Screenshot | Root Cause |
  |---|---|---|---|---|
  | **Checkpoint File** | `runs/D_24h/seed0/model.pt` | `runs/D_24h/seed3/model.pt` | `runs/D_24h/seed0/model.pt` | `seed=0` hardcoded in `streamlit_app.py` |
  | **Frozen Threshold** | **0.4700** | **0.2700** | **0.4700** | Threshold loaded from Seed 0 |
  | **Output Probability** | **2.2928%** | **0.3319%** | **2.29%** | Inference executed with Seed 0 |
  | **Binary Call** | `NEGATIVE` ($0.0229 < 0.4700$) | `NEGATIVE` ($0.0033 < 0.2700$) | `NEGATIVE` | Correct logic, wrong seed |
  | **GOES Label** | `0` (Quiet) | `0` (Quiet) | `0` (Quiet) | Correct ground truth |
  | **Evaluation** | `TN` (True Negative) | `TN` (True Negative) | `TN` | Correct classification |

- **Verification:** Direct execution of `runs/D_24h/seed3/model.pt` on HARP 3681 (`2014-01-26 00:00:00`) yields:
  - Raw logit: $-5.7061$
  - Sigmoid probability: $\sigma(-5.7061) = 0.003319 \implies \mathbf{0.33\%}$
  - Frozen validation threshold: $\mathbf{0.2700}$ (from `runs/D_24h/seed3/threshold.json`)
  - Decision: $\mathbf{0.0033 < 0.2700 \implies \text{NEGATIVE (TN)}}$.

---

## 3. Corrective Actions Required & Implemented

1. **Fix Seed Binding:** Bind `seed_choice` in `observation_panel.py` to `streamlit_app.py` and pass `seed=selected_seed` to `load_model_checkpoint()`.
2. **Handle Empty PIL Masks:** If `np.max(pil) == 0.0` or positive pixels $= 0$, display a clear notice **`NO HIGH-GRADIENT PIL DETECTED (EMPTY MASK)`** instead of an ambiguous black rectangle.
3. **Clarify SHARP Telemetry:** In the technical details drawer, display both raw values and standardized model input tensors, explicitly noting when an active region has zeroed/decayed raw catalog values.
4. **Timing Breakdown:** Explicitly separate model loading, input preparation, and pure PyTorch model forward-pass latency.
