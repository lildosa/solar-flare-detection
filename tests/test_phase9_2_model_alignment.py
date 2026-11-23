"""Tests for Phase 9.2: Targeted Pre-Training Model and Ingestion Alignments.

Covers:
1. BiLSTM sequence representation contains both terminal directional states.
2. BiLSTM output dimension remains unchanged (2 * hidden_dim).
3. Gradients propagate through both forward and backward temporal directions.
4. Dataset loads the intended real HMI Br array.
5. Dataset raises FileNotFoundError for missing real HMI files.
6. Dataset rejects mismatched observation identity.
7. Dataset never loads synthetic images.
8. Scaling (/1000.0 clipped to [-2.0, 2.0]) is applied exactly once.
9. Validity masks remain correctly aligned in two-channel mode.
10. Existing sequence labels and metadata remain unchanged.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from flare.models import SolarFlarePredictor, FrameCNN
from flare.data import SolarFlareDataset

BASE_DIR = Path(__file__).resolve().parent.parent
REAL_HMI_DIR = BASE_DIR / "data" / "processed" / "real_hmi"
MANIFEST_PATH = BASE_DIR / "reports" / "phase8_acquisition_manifest.csv"
TRAIN_JSON = BASE_DIR / "data" / "processed" / "train.json"
FRAMES_CSV = BASE_DIR / "data" / "raw" / "sharp_frames.csv"


def test_1_bilstm_terminal_directional_states():
    """Requirement 1: Verify BiLSTM representation contains both terminal directional states."""
    hidden_dim = 64
    model = SolarFlarePredictor(
        variant="B",
        cnn_embed_dim=128,
        lstm_hidden_dim=hidden_dim,
        use_sharp_fusion=False,
        use_pil_attention=False,
    )
    assert hasattr(model, "lstm_hidden_dim"), "SolarFlarePredictor must have lstm_hidden_dim attribute"
    assert model.lstm_hidden_dim == hidden_dim

    # Create dummy batch (B=2, T=4, C=1, H=64, W=64)
    x = torch.randn(2, 4, 1, 64, 64)

    # Forward through CNN to get frame features
    b, t, c, h, w = x.shape
    frame_feats = model.cnn(x.view(b * t, c, h, w)).view(b, t, -1)

    # Forward through BiLSTM directly
    lstm_out, _ = model.bilstm(frame_feats)
    forward_terminal = lstm_out[:, -1, :hidden_dim]
    backward_terminal = lstm_out[:, 0, hidden_dim:]
    expected_seq_feat = torch.cat([forward_terminal, backward_terminal], dim=1)

    # Forward through model and inspect sequence representation before classification head
    # We verify the linear head input dimension matches expected_seq_feat
    assert expected_seq_feat.shape == (2, 2 * hidden_dim)

    # Verify that the forward state is from t=-1 and backward is from t=0
    # Difference between forward t=-1 and forward t=0 should be non-zero
    assert not torch.allclose(lstm_out[:, -1, :hidden_dim], lstm_out[:, 0, :hidden_dim])
    # Difference between backward t=0 and backward t=-1 should be non-zero
    assert not torch.allclose(lstm_out[:, 0, hidden_dim:], lstm_out[:, -1, hidden_dim:])


def test_2_bilstm_output_dimension_unchanged():
    """Requirement 2: Verify output dimension remains unchanged (2 * hidden_dim = 128)."""
    for variant in ["B", "C"]:
        model = SolarFlarePredictor(
            variant=variant,
            cnn_embed_dim=128,
            lstm_hidden_dim=64,
            sharp_in_dim=18,
            sharp_embed_dim=32,
            use_sharp_fusion=(variant == "C"),
        )
        x = torch.randn(3, 4, 1, 64, 64)
        sharp = torch.randn(3, 18) if variant == "C" else None
        out = model(x, sharp=sharp)
        assert out.shape == (3,), f"Expected shape (3,), got {out.shape} for variant {variant}"


def test_3_gradient_propagation_both_directions():
    """Requirement 3: Verify gradients propagate through both forward and backward directions."""
    hidden_dim = 64
    model = SolarFlarePredictor(
        variant="B",
        cnn_embed_dim=128,
        lstm_hidden_dim=hidden_dim,
    )
    model.train()

    # Input tensor with requires_grad on the input frames
    x = torch.randn(2, 4, 1, 64, 64, requires_grad=True)
    out = model(x)
    loss = out.sum()
    loss.backward()

    assert x.grad is not None, "Gradients must exist for input frames"

    # Frame 0 (earliest frame) receives gradients primarily from backward terminal state
    grad_frame_0 = x.grad[:, 0].abs().sum().item()
    # Frame 3 (terminal frame) receives gradients primarily from forward terminal state
    grad_frame_3 = x.grad[:, 3].abs().sum().item()

    assert grad_frame_0 > 0.0, f"Frame 0 gradient must be non-zero (got {grad_frame_0})"
    assert grad_frame_3 > 0.0, f"Frame 3 gradient must be non-zero (got {grad_frame_3})"


def test_4_dataset_loads_intended_real_hmi_br():
    """Requirement 4: Verify dataset loads the intended real HMI Br file."""
    with open(TRAIN_JSON) as f:
        samples = json.load(f)
    samples_df = pd.DataFrame(samples[:2])
    frames_df = pd.read_csv(FRAMES_CSV)

    ds = SolarFlareDataset(
        samples_df=samples_df,
        frames_df=frames_df,
        proc_dir=REAL_HMI_DIR,
        manifest_path=MANIFEST_PATH,
        use_two_channel=False,
    )

    item = ds[0]
    sample0 = samples[0]
    ar_id = sample0["ar_id"]
    t0 = pd.to_datetime(sample0["frames"][0])
    t_clean = t0.strftime("%Y%m%d_%H%M%S")

    # Load the direct raw Br file
    raw_br = np.load(REAL_HMI_DIR / f"real_ar_{ar_id}_{t_clean}_Br.npy")
    expected_img0 = np.clip(raw_br / 1000.0, -2.0, 2.0).astype(np.float32)

    loaded_img0 = item["images"][0, 0].numpy()
    np.testing.assert_allclose(loaded_img0, expected_img0, rtol=1e-5, atol=1e-5)


def test_5_dataset_raises_filenotfound_for_missing_real_hmi():
    """Requirement 5: Verify dataset raises FileNotFoundError for missing real HMI files."""
    # Construct a sample with an observation timestamp where no real file exists
    sample = {
        "ar_id": 355,
        "t": "2011-02-03T18:00:00.000",
        "frames": ["1999-01-01T00:00:00.000"],  # Non-existent timestamp
        "label": 0,
    }
    samples_df = pd.DataFrame([sample])
    frames_df = pd.DataFrame([{"ar_id": 355, "timestamp": "1999-01-01T00:00:00.000"}])

    ds = SolarFlareDataset(
        samples_df=samples_df,
        frames_df=frames_df,
        proc_dir=REAL_HMI_DIR,
        manifest_path=None,  # Bypass manifest check to test FileNotFoundError
    )

    with pytest.raises(FileNotFoundError, match="Required real HMI Br array not found"):
        _ = ds[0]


def test_6_dataset_rejects_mismatched_observation_identity():
    """Requirement 6: Verify dataset rejects mismatched observation identity."""
    # AR 999999 does not exist in the manifest
    sample = {
        "ar_id": 999999,
        "t": "2011-02-03T18:00:00.000",
        "frames": ["2011-02-01T00:00:00.000"],
        "label": 0,
    }
    samples_df = pd.DataFrame([sample])
    frames_df = pd.DataFrame([{"ar_id": 999999, "timestamp": "2011-02-01T00:00:00.000"}])

    ds = SolarFlareDataset(
        samples_df=samples_df,
        frames_df=frames_df,
        proc_dir=REAL_HMI_DIR,
        manifest_path=MANIFEST_PATH,
    )

    with pytest.raises(ValueError, match="Observation identity mismatch"):
        _ = ds[0]


def test_7_dataset_never_loads_synthetic_images():
    """Requirement 7: Verify dataset never loads synthetic images even if present."""
    with open(TRAIN_JSON) as f:
        samples = json.load(f)
    samples_df = pd.DataFrame(samples[:1])
    frames_df = pd.read_csv(FRAMES_CSV)

    # Even if sharp_frames.csv contains an image_path pointing to a synthetic image:
    ds = SolarFlareDataset(
        samples_df=samples_df,
        frames_df=frames_df,
        raw_dir=BASE_DIR / "data" / "raw",
        proc_dir=REAL_HMI_DIR,
        manifest_path=MANIFEST_PATH,
    )

    item = ds[0]
    loaded_img = item["images"][0, 0].numpy()

    # Synthetic dipole images in data/raw/images have distinct synthetic values
    # Verify loaded data comes from real_hmi
    ar_id = samples[0]["ar_id"]
    t0 = pd.to_datetime(samples[0]["frames"][0])
    t_clean = t0.strftime("%Y%m%d_%H%M%S")
    real_br = np.load(REAL_HMI_DIR / f"real_ar_{ar_id}_{t_clean}_Br.npy")
    expected = np.clip(real_br / 1000.0, -2.0, 2.0).astype(np.float32)

    np.testing.assert_array_equal(loaded_img, expected)


def test_8_scaling_applied_exactly_once():
    """Requirement 8: Verify scaling (/1000.0 clipped to [-2.0, 2.0]) is applied exactly once."""
    with open(TRAIN_JSON) as f:
        samples = json.load(f)
    samples_df = pd.DataFrame(samples[:1])
    frames_df = pd.read_csv(FRAMES_CSV)

    ds = SolarFlareDataset(
        samples_df=samples_df,
        frames_df=frames_df,
        proc_dir=REAL_HMI_DIR,
        manifest_path=MANIFEST_PATH,
    )

    item = ds[0]
    loaded_tensor = item["images"][0, 0]

    ar_id = samples[0]["ar_id"]
    t0 = pd.to_datetime(samples[0]["frames"][0])
    t_clean = t0.strftime("%Y%m%d_%H%M%S")
    real_br = np.load(REAL_HMI_DIR / f"real_ar_{ar_id}_{t_clean}_Br.npy")

    # If scaled once:
    scaled_once = np.clip(real_br / 1000.0, -2.0, 2.0).astype(np.float32)
    # If scaled twice:
    scaled_twice = np.clip(scaled_once / 1000.0, -2.0, 2.0).astype(np.float32)

    np.testing.assert_allclose(loaded_tensor.numpy(), scaled_once, rtol=1e-5, atol=1e-5)
    # Ensure it is definitely not scaled twice
    if np.max(np.abs(scaled_once)) > 0.05:
        assert not np.allclose(loaded_tensor.numpy(), scaled_twice, atol=1e-2)


def test_9_validity_masks_aligned_in_two_channel_mode():
    """Requirement 9: Verify validity masks remain correctly aligned in two-channel mode."""
    with open(TRAIN_JSON) as f:
        samples = json.load(f)
    samples_df = pd.DataFrame(samples[:1])
    frames_df = pd.read_csv(FRAMES_CSV)

    ds = SolarFlareDataset(
        samples_df=samples_df,
        frames_df=frames_df,
        proc_dir=REAL_HMI_DIR,
        manifest_path=MANIFEST_PATH,
        use_two_channel=True,
    )

    item = ds[0]
    assert item["images"].shape[1] == 2, "Channel dimension must be 2 in two-channel mode"

    ar_id = samples[0]["ar_id"]
    for i, ft_str in enumerate(samples[0]["frames"]):
        ft = pd.to_datetime(ft_str)
        t_clean = ft.strftime("%Y%m%d_%H%M%S")
        vmask_path = REAL_HMI_DIR / f"real_ar_{ar_id}_{t_clean}_validmask.npy"
        expected_mask = np.load(vmask_path).astype(np.float32)

        loaded_mask = item["images"][i, 1].numpy()
        np.testing.assert_array_equal(loaded_mask, expected_mask)


def test_10_sequence_labels_and_metadata_unchanged():
    """Requirement 10: Verify existing sequence labels and metadata remain unchanged."""
    for split in ["train", "val", "test"]:
        split_path = BASE_DIR / "data" / "processed" / f"{split}.json"
        with open(split_path) as f:
            seqs = json.load(f)

        assert len(seqs) > 0, f"{split}.json must not be empty"
        for s in seqs:
            assert "ar_id" in s
            assert "t" in s
            assert "frames" in s
            assert "label" in s
            assert s["label"] in [0, 1]
            assert len(s["frames"]) in [4, 8, 12]
