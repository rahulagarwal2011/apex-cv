"""Typed configuration loader using pydantic-settings.

Loads config/system.yaml and exposes every value as a strongly-typed
Python attribute. This is the SINGLE source of truth for all constants.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings


class PathsConfig(BaseModel):
    data_root: Path
    reference_dir: Path
    defective_dir: Path
    processed_root: Path
    live_dir: Path
    models_root: Path
    champion_dir: Path
    challenger_dir: Path
    reports_root: Path
    logs_dir: Path


class AnomalibConfig(BaseModel):
    backbone: str
    layers: list[str]
    coreset_sampling_ratio: float
    num_neighbors: int
    image_size: tuple[int, int]
    center_crop_size: tuple[int, int]
    train_batch_size: int
    eval_batch_size: int
    num_workers: int
    normalization: str
    task: str
    test_split_mode: str
    val_split_ratio: float


class UVConfig(BaseModel):
    blue_channel_mean_ratio_threshold: float
    blue_channel_p90_threshold: int
    clahe_clip_limit: float
    clahe_tile_grid_size: tuple[int, int]


class ThresholdConfig(BaseModel):
    sweep_percentile_min: int
    sweep_percentile_max: int
    sweep_steps: int
    target_metric: str


class MLOpsConfig(BaseModel):
    active_learning_margin_pct: float
    shadow_eval_window_frames: int
    champion_promotion_f1_delta: float
    sqlite_db_path: Path
    alerts_jsonl_path: Path
    auto_retrain_interval_frames: int = 100
    recall_floor: float = 0.88
    webhook_url: str | None = None


class SupervisedConfig(BaseModel):
    enabled: bool = False
    backbone: str = "efficientnet_b4"
    fallback_backbone: str = "mobilenet_v3_small"
    epochs: int = 50
    lr: float = 0.0001
    weight_decay: float = 0.0001
    early_stop_patience: int = 5
    scheduler: str = "cosine"


class InferenceConfig(BaseModel):
    device: str
    openvino_compression: str
    max_inference_latency_ms: int
    rtsp_url: str
    webcam_fallback_index: int
    fps_limit: int


class APIConfig(BaseModel):
    host: str
    port: int
    cors_origins: list[str]


class VLMConfig(BaseModel):
    provider: str
    model: str
    api_key_env: str
    timeout_seconds: int
    max_tokens: int
    defect_prompt: str


class ReportingConfig(BaseModel):
    pdf_enabled: bool
    html_enabled: bool
    report_output_dir: Path


class ProjectConfig(BaseModel):
    name: str
    version: str


class Settings(BaseModel):
    """Root settings object. Load once, import everywhere."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    project: ProjectConfig
    paths: PathsConfig
    supervised: SupervisedConfig = SupervisedConfig()
    anomalib: AnomalibConfig
    uv_preprocessing: UVConfig
    threshold_calibration: ThresholdConfig
    mlops: MLOpsConfig
    inference: InferenceConfig
    api: APIConfig
    vlm: VLMConfig
    reporting: ReportingConfig

    @classmethod
    def load(cls, config_path: Path = Path("config/system.yaml")) -> Settings:
        """Load and validate settings from YAML file.

        Args:
            config_path: Path to the system.yaml configuration file.

        Returns:
            Validated Settings instance.

        Raises:
            FileNotFoundError: If config_path does not exist.
        """
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as fh:
            raw: dict[str, Any] = yaml.safe_load(fh)
        return cls.model_validate(raw)


settings: Settings = Settings.load()
