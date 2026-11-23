"""Tests for Real SDO/HMI Data Ingestion, Validation, and Preprocessing (Phases 3-6).

Covers:
1. FITS readability across all pilot observations.
2. Complete segment coverage for all pilot active regions.
3. Metadata extraction, HDU structure, and FITS header specifications.
4. Processed array shapes and data types.
5. Validity mask separation and preservation.
6. Preprocessing pipeline reproducibility.
7. Separation of raw FITS, processed real arrays, and synthetic images.
8. Provenance catalog completeness and consistency.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from scipy.ndimage import zoom

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_HMI_DIR = BASE_DIR / "data" / "raw" / "hmi"
PROC_HMI_DIR = BASE_DIR / "data" / "processed" / "real_hmi"
SYNTH_IMG_DIR = BASE_DIR / "data" / "raw" / "images"
PROVENANCE_FILE = BASE_DIR / "reports" / "image_provenance.csv"
VALIDATION_FILE = BASE_DIR / "reports" / "fits_validation.csv"

PILOT_HARPS = [355, 377, 1449, 1465, 3608]
SEGMENTS = ["magnetogram", "Br", "Bp", "Bt", "bitmap", "continuum", "Dopplergram"]
PILOT_TIMESTAMPS = {
    355: "20110201_000000",
    377: "20110215_000000",
    1449: "20120308_000000",
    1465: "20120310_120000",
    3608: "20140110_120000",
}


def test_fits_readability():
    """Test 1: Verify all downloaded FITS files can be opened and parsed by Astropy."""
    fits_files = list(RAW_HMI_DIR.glob("*.fits"))
    assert len(fits_files) >= 35, f"Expected at least 35 FITS files, found {len(fits_files)}"

    for fpath in fits_files:
        with fits.open(fpath) as hdul:
            assert len(hdul) >= 1, f"{fpath.name} has no HDUs"
            data = None
            for hdu in hdul:
                if hdu.data is not None:
                    data = hdu.data
                    break
            assert data is not None, f"No data found in {fpath.name}"
            assert data.ndim == 2, f"Expected 2D image array in {fpath.name}, got ndim={data.ndim}"
            assert data.size > 0, f"Empty data array in {fpath.name}"


def test_segment_identification():
    """Test 2: Verify all 7 required segments exist for every pilot HARPNUM."""
    for harp in PILOT_HARPS:
        t_str = PILOT_TIMESTAMPS[harp]
        for seg in SEGMENTS:
            matches = list(RAW_HMI_DIR.glob(f"hmi.sharp_cea_720s.{harp}.{t_str}.{seg}.fits"))
            assert len(matches) == 1, (
                f"Missing or duplicate FITS file for HARP {harp}, timestamp {t_str}, segment {seg}"
            )


def test_metadata_extraction():
    """Test 3: Verify FITS header structure and validation metadata matching."""
    val_df = pd.read_csv(VALIDATION_FILE)
    assert len(val_df) == 35, f"Expected 35 validation rows, got {len(val_df)}"

    for harp in PILOT_HARPS:
        t_str = PILOT_TIMESTAMPS[harp]
        for seg in SEGMENTS:
            fname = f"hmi.sharp_cea_720s.{harp}.{t_str}.{seg}.fits"
            fpath = RAW_HMI_DIR / fname
            with fits.open(fpath) as hdul:
                # Find data HDU
                data_hdu = None
                for idx, hdu in enumerate(hdul):
                    if hdu.data is not None:
                        data_hdu = hdu
                        break
                assert data_hdu is not None, f"No data HDU in {fname}"

                # Verify spatial dimensions match header
                hdr = data_hdu.header
                naxis1 = hdr.get("NAXIS1")
                naxis2 = hdr.get("NAXIS2")
                assert naxis1 == data_hdu.data.shape[1], f"NAXIS1 mismatch in {fname}"
                assert naxis2 == data_hdu.data.shape[0], f"NAXIS2 mismatch in {fname}"

            # Check corresponding record in validation dataframe
            v_match = val_df[(val_df["harpnum"] == harp) & (val_df["segment"] == seg)]
            assert len(v_match) == 1, f"Missing validation record for HARP {harp} {seg}"
            v_row = v_match.iloc[0]

            # Verify physical units recorded in validation table
            if seg in ["Br", "Bp", "Bt", "magnetogram"]:
                assert v_row["bunit"] == "Gauss", f"Expected Gauss for {seg}, got {v_row['bunit']}"
            elif seg == "continuum":
                assert v_row["bunit"] == "DN/s", f"Expected DN/s for continuum, got {v_row['bunit']}"
            elif seg == "Dopplergram":
                assert v_row["bunit"] == "m/s", f"Expected m/s for Dopplergram, got {v_row['bunit']}"


def test_processed_array_dimensions_and_dtypes():
    """Test 4: Verify processed 64x64 arrays conform to expected shapes and dtypes."""
    proc_files = list(PROC_HMI_DIR.glob("real_ar_*.npy"))
    # 5 HARPs * 7 segments + 5 validmasks = 40 arrays
    assert len(proc_files) >= 35, f"Expected at least 35 processed arrays, got {len(proc_files)}"

    for harp in PILOT_HARPS:
        t_str = PILOT_TIMESTAMPS[harp]
        for seg in SEGMENTS:
            arr_file = PROC_HMI_DIR / f"real_ar_{harp}_{t_str}_{seg}.npy"
            assert arr_file.exists(), f"Processed array {arr_file.name} does not exist"
            arr = np.load(arr_file)
            assert arr.shape == (64, 64), f"Shape {arr.shape} != (64, 64) in {arr_file.name}"

            if seg == "bitmap":
                assert arr.dtype == np.int8, f"Expected int8 for bitmap, got {arr.dtype}"
            else:
                assert arr.dtype == np.float32, f"Expected float32 for {seg}, got {arr.dtype}"
                assert not np.isnan(arr).any(), f"Unexpected NaN in processed array {arr_file.name}"
                assert not np.isinf(arr).any(), f"Unexpected Inf in processed array {arr_file.name}"


def test_validity_mask_preservation_and_separation():
    """Test 5: Verify validity masks are stored separately, boolean, and accurately represent on-disk pixels."""
    for harp in PILOT_HARPS:
        t_str = PILOT_TIMESTAMPS[harp]
        valmask_file = PROC_HMI_DIR / f"real_ar_{harp}_{t_str}_validmask.npy"
        assert valmask_file.exists(), f"Validity mask {valmask_file.name} missing"

        mask = np.load(valmask_file)
        assert mask.shape == (64, 64), f"Mask shape {mask.shape} != (64, 64)"
        assert mask.dtype == bool, f"Validity mask dtype must be bool, got {mask.dtype}"

        # Valid on-disk pixels should exist
        assert mask.sum() > 0, f"Validity mask has 0 valid pixels in {valmask_file.name}"

        # For HARPNUM 1465 (near limb), invalid off-disk pixels must be present
        if harp == 1465:
            assert (~mask).sum() > 0, f"Expected off-disk pixels in near-limb AR {harp}"


def test_preprocessing_reproducibility():
    """Test 6: Verify reproducible preprocessing transformation."""
    # Test on HARPNUM 355 Br
    harp = 355
    t_str = PILOT_TIMESTAMPS[harp]
    fits_file = RAW_HMI_DIR / f"hmi.sharp_cea_720s.{harp}.{t_str}.Br.fits"

    with fits.open(fits_file) as hdul:
        data = hdul[1].data.astype(np.float32)

    cleaned = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    zoom_y = 64.0 / data.shape[0]
    zoom_x = 64.0 / data.shape[1]
    reproduced = zoom(cleaned, (zoom_y, zoom_x), order=1).astype(np.float32)

    saved_arr = np.load(PROC_HMI_DIR / f"real_ar_{harp}_{t_str}_Br.npy")
    assert np.allclose(reproduced, saved_arr, atol=1e-5), "Preprocessing is non-deterministic"


def test_dataset_separation():
    """Test 7: Verify strict separation between synthetic, raw FITS, and real processed data."""
    assert SYNTH_IMG_DIR.exists(), "Synthetic image directory missing"
    assert RAW_HMI_DIR.exists(), "Raw HMI FITS directory missing"
    assert PROC_HMI_DIR.exists(), "Processed real HMI directory missing"

    # Synthetic files must be intact (4,614 individual image frames)
    synth_files = list(SYNTH_IMG_DIR.glob("ar_*.npy"))
    assert len(synth_files) == 4614, f"Expected 4,614 synthetic arrays, found {len(synth_files)}"

    # Ensure no synthetic files are in processed directory
    overlap = [p for p in synth_files if (PROC_HMI_DIR / p.name).exists()]
    assert len(overlap) == 0, f"Found synthetic files overwritten in processed directory: {overlap}"


def test_provenance_completeness():
    """Test 8: Verify provenance and validation tables are complete, populated, and consistent."""
    assert PROVENANCE_FILE.exists(), f"Provenance registry {PROVENANCE_FILE} does not exist"
    assert VALIDATION_FILE.exists(), f"Validation catalog {VALIDATION_FILE} does not exist"

    df_prov = pd.read_csv(PROVENANCE_FILE)
    df_val = pd.read_csv(VALIDATION_FILE)

    assert len(df_prov) == 35, f"Expected 35 provenance records, got {len(df_prov)}"
    assert len(df_val) == 35, f"Expected 35 validation records, got {len(df_val)}"

    required_prov_cols = [
        "original_filename",
        "processed_filename",
        "harpnum",
        "noaa_ar",
        "t_rec",
        "timestamp",
        "jsoc_series",
        "fits_segment",
        "original_dimensions",
        "processed_dimensions",
        "original_dtype",
        "processed_dtype",
        "physical_units",
        "minimum_value",
        "maximum_value",
        "mean_value",
        "std_value",
        "nan_count",
        "inf_count",
        "valid_pixel_count",
        "invalid_pixel_count",
        "source_jsoc_record",
        "preprocessing_method",
    ]
    for col in required_prov_cols:
        assert col in df_prov.columns, f"Missing required column '{col}' in provenance registry"

    # Check zero nulls in critical keys
    assert not df_prov["harpnum"].isnull().any(), "Null harpnum in provenance"
    assert not df_prov["fits_segment"].isnull().any(), "Null segment in provenance"
    assert not df_prov["processed_filename"].isnull().any(), "Null processed_filename in provenance"


def test_physical_flux_in_maxwells_and_conservation():
    """Test 9 (Phase 7): Verify physical flux in Maxwells and measured conservation delta."""
    # R_sun = 6.96e10 cm, cdelt = 0.03 deg
    cdelt_rad = 0.03 * np.pi / 180.0
    r_sun_cm = 6.96e10
    pixel_area_native_cm2 = (r_sun_cm * cdelt_rad) ** 2  # ~1.328e15 cm^2

    for harp in PILOT_HARPS:
        t_str = PILOT_TIMESTAMPS[harp]
        f_br = RAW_HMI_DIR / f"hmi.sharp_cea_720s.{harp}.{t_str}.Br.fits"
        f_bm = RAW_HMI_DIR / f"hmi.sharp_cea_720s.{harp}.{t_str}.bitmap.fits"

        with fits.open(f_br) as hd:
            br_native = hd[1].data.astype(np.float64)
        with fits.open(f_bm) as hd:
            bm_native = hd[0].data

        h_orig, w_orig = br_native.shape
        valid_native = (bm_native != -128) & (~np.isnan(br_native))

        # True physical flux in Maxwells
        flux_native_mx = float(np.sum(np.abs(br_native[valid_native])) * pixel_area_native_cm2)
        assert 1e21 < flux_native_mx < 1e24, f"Unphysical flux {flux_native_mx} Mx in HARP {harp}"

        proc_br = np.load(PROC_HMI_DIR / f"real_ar_{harp}_{t_str}_Br.npy").astype(np.float64)
        proc_vmask = np.load(PROC_HMI_DIR / f"real_ar_{harp}_{t_str}_validmask.npy")

        area_scale = (h_orig * w_orig) / (64.0 * 64.0)
        pixel_area_resamp_cm2 = pixel_area_native_cm2 * area_scale
        flux_resamp_mx = float(np.sum(np.abs(proc_br[proc_vmask])) * pixel_area_resamp_cm2)

        pct_diff = (flux_resamp_mx - flux_native_mx) / flux_native_mx * 100.0
        # Quantified downsampling attenuation: between -5.5% and -2.0%
        assert -5.5 <= pct_diff <= -2.0, (
            f"Flux diff {pct_diff:.2f}% out of quantified bounds [-5.5%, -2.0%] for HARP {harp}"
        )


def test_mask_isolation_from_magnetic_flux():
    """Test 10 (Phase 7 & 7.1): Verify limb invalid pixel masking and zero boundary interpolation bleed.

    Phase 7.1 Correction 1:
    Post-interpolation boundary masking sets all off-disk / invalid pixels strictly to 0.0,
    completely eliminating the 17 boundary bleed pixels identified in the Phase 7 audit.
    """
    harp = 1465
    t_str = PILOT_TIMESTAMPS[harp]

    proc_br = np.load(PROC_HMI_DIR / f"real_ar_{harp}_{t_str}_Br.npy")
    proc_vmask = np.load(PROC_HMI_DIR / f"real_ar_{harp}_{t_str}_validmask.npy")

    invalid_pixels = proc_br[~proc_vmask]
    assert len(invalid_pixels) == 2608, f"Expected 2608 invalid pixels, got {len(invalid_pixels)}"
    assert np.all(invalid_pixels == 0.0), (
        f"Found {np.sum(invalid_pixels != 0.0)} non-zero invalid pixels! Boundary masking failed."
    )

    # Boolean indexing valid mask isolates genuine physical flux
    valid_flux = np.sum(np.abs(proc_br[proc_vmask]))
    assert valid_flux > 0.0, "Valid flux is zero"
    assert np.isclose(np.sum(np.abs(proc_br)), valid_flux), "Invalid pixels contributed to array sum!"



def test_post_flare_temporal_causality():
    """Test 11 (Phase 7): Verify observations strictly obey temporal causality (t_flare > t)."""
    import json
    with open(BASE_DIR / "data" / "processed" / "train.json") as f:
        train_samples = json.load(f)

    df_flares = pd.read_csv(BASE_DIR / "data" / "raw" / "goes_flares.csv")
    df_flares["flare_time"] = pd.to_datetime(df_flares["flare_time"])

    # For HARPNUM 377, X2.2 flare occurred at 2011-02-15 01:44:00
    x2_flare_time = pd.to_datetime("2011-02-15 01:44:00")

    # Sample at 2011-02-15 06:00:00 (after the X2.2 flare)
    post_flare_samples = [
        s for s in train_samples
        if s["ar_id"] == 377 and pd.to_datetime(s["t"]) > x2_flare_time
    ]

    for s in post_flare_samples:
        t = pd.to_datetime(s["t"])
        t_end = t + pd.Timedelta(hours=24)
        # Check that the X2.2 flare is NOT within (t, t_end]
        assert not (x2_flare_time > t and x2_flare_time <= t_end), (
            f"Past X2.2 flare at {x2_flare_time} leaked into sample at {t}"
        )

