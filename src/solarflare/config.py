"""Configuration definitions and YAML loaders using Pydantic."""

from pathlib import Path
from typing import Any, List

import yaml
from pydantic import BaseModel, ConfigDict, Field


class StrictBaseModel(BaseModel):
    """Base model that forbids unexpected extra fields to avoid silent typos."""

    model_config = ConfigDict(extra="forbid")


# --- Data Configs ---


class DateRangeConfig(StrictBaseModel):
    start: str
    end: str


class SplitsConfig(StrictBaseModel):
    method: str = "chronological_ar_disjoint"
    train_frac: float = 0.7
    val_frac: float = 0.15
    test_frac: float = 0.15
    gap_hours: int = 48


class FiltersConfig(StrictBaseModel):
    max_central_meridian_deg: float = 70.0
    max_missing_frame_pct: float = 0.25
    max_consecutive_missing_frames: int = 2


class PathsConfig(StrictBaseModel):
    raw: str = "data/raw"
    interim: str = "data/interim"
    processed: str = "data/processed"


class DataConfig(StrictBaseModel):
    seed: int = 42
    date_range: DateRangeConfig
    cadence_minutes: int = 60
    window_hours: int = 24
    horizon_hours: int = 24
    flare_threshold: str = "M1.0"
    sharp_series: str = "hmi.sharp_cea_720s"
    image_size: int = 128
    channels: List[str] = Field(default_factory=lambda: ["Br"])
    sharp_params: List[str]
    splits: SplitsConfig = Field(default_factory=SplitsConfig)
    filters: FiltersConfig = Field(default_factory=FiltersConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)


# --- Baseline Configs ---


class BaselineModelConfig(StrictBaseModel):
    name: str
    type: str
    params: dict[str, Any] = Field(default_factory=dict)


class BaselineFeaturesConfig(StrictBaseModel):
    use_trends: bool = True
    trend_windows_hours: List[int] = Field(default_factory=lambda: [12, 24])


class BaselineConfig(StrictBaseModel):
    seed: int = 42
    data_path: str = "data/processed/samples.parquet"
    artifacts_dir: str = "artifacts"
    models: List[BaselineModelConfig]
    features: BaselineFeaturesConfig = Field(default_factory=BaselineFeaturesConfig)


# --- Deep Model Configs ---


class CNNConfig(StrictBaseModel):
    blocks: int = 3
    embed_dim: int = 128


class BiLSTMConfig(StrictBaseModel):
    hidden: int = 96
    layers: int = 1
    dropout: float = 0.3


class TabularConfig(StrictBaseModel):
    use: bool = True
    hidden: List[int] = Field(default_factory=lambda: [64, 32])


class HeadConfig(StrictBaseModel):
    dropout: float = 0.3


class DeepModelArchitectureConfig(StrictBaseModel):
    cnn: CNNConfig = Field(default_factory=CNNConfig)
    bilstm: BiLSTMConfig = Field(default_factory=BiLSTMConfig)
    tabular: TabularConfig = Field(default_factory=TabularConfig)
    head: HeadConfig = Field(default_factory=HeadConfig)


class DeepTrainConfig(StrictBaseModel):
    batch_size: int = 32
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    epochs: int = 40
    early_stopping_patience: int = 8
    loss: str = "weighted_bce"
    mixed_precision: bool = True
    seeds: List[int] = Field(default_factory=lambda: [1, 2, 3])


class DeepConfig(StrictBaseModel):
    seed: int = 42
    data_path: str = "data/processed/samples.parquet"
    artifacts_dir: str = "artifacts"
    model: DeepModelArchitectureConfig = Field(default_factory=DeepModelArchitectureConfig)
    train: DeepTrainConfig = Field(default_factory=DeepTrainConfig)


# --- Loaders ---


def _load_yaml(config_path: str | Path) -> dict:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path.resolve()}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML config file format at {path}: expected a dictionary")
    return data


def load_data_config(config_path: str | Path) -> DataConfig:
    """Load and validate DataConfig from YAML file."""
    raw = _load_yaml(config_path)
    return DataConfig.model_validate(raw)


def load_baseline_config(config_path: str | Path) -> BaselineConfig:
    """Load and validate BaselineConfig from YAML file."""
    raw = _load_yaml(config_path)
    return BaselineConfig.model_validate(raw)


def load_deep_config(config_path: str | Path) -> DeepConfig:
    """Load and validate DeepConfig from YAML file."""
    raw = _load_yaml(config_path)
    return DeepConfig.model_validate(raw)
