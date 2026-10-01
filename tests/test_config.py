"""Unit tests for configuration loaders and validation."""

import pytest
from pydantic import ValidationError

from solarflare.config import (
    DataConfig,
    load_baseline_config,
    load_data_config,
    load_deep_config,
)


def test_load_data_config():
    cfg = load_data_config("configs/data.yaml")
    assert isinstance(cfg, DataConfig)
    assert cfg.cadence_minutes == 60
    assert cfg.window_hours == 24
    assert cfg.horizon_hours == 24
    assert "USFLUX" in cfg.sharp_params
    assert cfg.splits.train_frac == 0.7


def test_load_baseline_config():
    cfg = load_baseline_config("configs/baseline.yaml")
    assert len(cfg.models) >= 2
    assert cfg.features.use_trends is True


def test_load_deep_config():
    cfg = load_deep_config("configs/deep.yaml")
    assert cfg.model.cnn.blocks == 3
    assert cfg.train.epochs == 40
    assert cfg.train.seeds == [1, 2, 3]


def test_config_extra_field_forbidden(tmp_path):
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("seed: 42\nextra_unknown_key: true\n")
    with pytest.raises(ValidationError):
        load_data_config(bad_yaml)


def test_config_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_data_config("nonexistent_path.yaml")
