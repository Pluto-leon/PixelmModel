"""TOML configuration loading and strict validation for Pixel-Flow."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import tomllib
from typing import Any

VALID_DOWNSCALE_MODES = frozenset({"medoid", "center", "nearest", "box"})
VALID_MIXED_PRECISIONS = frozenset({"no", "fp16", "bf16"})
DEFAULT_SAMPLE_PROMPTS = (
    "a cute orange pixel art cat sitting on a wooden crate",
    "a medieval iron sword with a glowing blue gem",
)


@dataclass(frozen=True, kw_only=True)
class DataConfig:
    """Dataset preparation and binary shard storage settings."""

    dataset_name: str = "Chan-Y/pixelart-308k"
    data_dir: str = "data/pixelart64"
    image_size: int = 64
    downscale_mode: str = "medoid"
    val_size: int = 512
    shard_size: int = 10000
    clip_model_id: str = "openai/clip-vit-base-patch32"
    max_token_length: int = 77


@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    """Pixel-space UNet + Cross-Attention architecture configuration."""

    image_size: int = 64
    in_channels: int = 3
    base_channels: int = 96
    channel_mults: tuple[int, ...] = (1, 2, 3, 4)
    num_res_blocks: int = 2
    attention_resolutions: tuple[int, ...] = (16, 8)
    num_heads: int = 8
    context_dim: int = 512
    norm_groups: int = 32
    dropout: float = 0.0
    use_gradient_checkpointing: bool = False


@dataclass(frozen=True, kw_only=True)
class FlowConfig:
    """Rectified Flow timestep sampling and CFG dropout parameters."""

    logit_normal_mean: float = 0.0
    logit_normal_std: float = 1.0
    cfg_dropout_prob: float = 0.10
    edge_loss_weight: float = 0.0


@dataclass(frozen=True, kw_only=True)
class TrainConfig:
    """Optimizer, precision, checkpointing, and periodic sampling settings."""

    output_dir: str = "checkpoints/unet_64"
    seed: int = 42
    batch_size: int = 64
    grad_accum_steps: int = 1
    learning_rate: float = 2e-4
    weight_decay: float = 1e-2
    warmup_steps: int = 1000
    max_steps: int = 100000
    max_grad_norm: float = 1.0
    ema_decay: float = 0.999
    mixed_precision: str = "bf16"
    num_workers: int = 4
    log_every: int = 50
    eval_every: int = 1000
    sample_every: int = 2000
    save_every: int = 5000
    sample_steps: int = 30
    sample_cfg_scale: float = 4.5
    sample_prompts: tuple[str, ...] = DEFAULT_SAMPLE_PROMPTS


@dataclass(frozen=True, kw_only=True)
class ProjectConfig:
    """Top-level configuration bundle."""

    data: DataConfig
    model: ModelConfig
    flow: FlowConfig
    train: TrainConfig


def _coerce_tuple_int(value: Any, *, field_name: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"Field '{field_name}' must be a non-empty list of integers")
    return tuple(int(item) for item in value)


def _coerce_tuple_str(value: Any, *, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"Field '{field_name}' must be a non-empty list of strings")
    return tuple(str(item) for item in value)


def _merge_section(raw: dict[str, Any], defaults: dict[str, Any], *, section: str) -> dict[str, Any]:
    unknown = set(raw.keys()) - set(defaults.keys())
    if unknown:
        raise ValueError(f"Unknown key(s) in [{section}]: {sorted(unknown)}")
    return {**defaults, **raw}


def _build_data_config(raw: dict[str, Any]) -> DataConfig:
    return DataConfig(**_merge_section(raw, asdict(DataConfig()), section="data"))


def _build_model_config(raw: dict[str, Any]) -> ModelConfig:
    merged = _merge_section(raw, asdict(ModelConfig()), section="model")
    merged["channel_mults"] = _coerce_tuple_int(
        merged["channel_mults"],
        field_name="model.channel_mults",
    )
    merged["attention_resolutions"] = _coerce_tuple_int(
        merged["attention_resolutions"],
        field_name="model.attention_resolutions",
    )
    return ModelConfig(**merged)


def _build_flow_config(raw: dict[str, Any]) -> FlowConfig:
    return FlowConfig(**_merge_section(raw, asdict(FlowConfig()), section="flow"))


def _build_train_config(raw: dict[str, Any]) -> TrainConfig:
    merged = _merge_section(raw, asdict(TrainConfig()), section="train")
    merged["sample_prompts"] = _coerce_tuple_str(
        merged["sample_prompts"],
        field_name="train.sample_prompts",
    )
    return TrainConfig(**merged)


def _validate_data_config(data: DataConfig) -> None:
    if data.image_size <= 0:
        raise ValueError("data.image_size must be positive")
    if data.downscale_mode not in VALID_DOWNSCALE_MODES:
        raise ValueError(f"data.downscale_mode must be one of {sorted(VALID_DOWNSCALE_MODES)}")
    if data.val_size < 0:
        raise ValueError("data.val_size must be non-negative")
    if data.shard_size <= 0:
        raise ValueError("data.shard_size must be positive")
    if data.max_token_length <= 0:
        raise ValueError("data.max_token_length must be positive")


def _validate_model_config(model: ModelConfig, *, data_image_size: int) -> None:
    if model.image_size != data_image_size:
        raise ValueError("model.image_size must match data.image_size")
    downsample_factor = 2 ** (len(model.channel_mults) - 1)
    if model.image_size % downsample_factor != 0:
        raise ValueError(f"model.image_size ({model.image_size}) must be divisible by {downsample_factor}")
    if model.num_res_blocks <= 0:
        raise ValueError("model.num_res_blocks must be positive")
    if model.context_dim <= 0 or model.num_heads <= 0 or model.norm_groups <= 0:
        raise ValueError("context_dim, num_heads, and norm_groups must be positive")
    for mult in model.channel_mults:
        _validate_level_channels(model, mult=mult)


def _validate_level_channels(model: ModelConfig, *, mult: int) -> None:
    if mult <= 0:
        raise ValueError("All model.channel_mults entries must be positive")
    ch = model.base_channels * mult
    if ch % model.norm_groups != 0:
        raise ValueError(f"Channel width {ch} must be divisible by norm_groups={model.norm_groups}")
    if ch % model.num_heads != 0:
        raise ValueError(f"Channel width {ch} must be divisible by num_heads={model.num_heads}")
    if ch % 4 != 0:
        raise ValueError(f"Channel width {ch} must be divisible by 4 for 2D positional embeddings")


def _validate_flow_config(flow: FlowConfig) -> None:
    if flow.logit_normal_std <= 0:
        raise ValueError("flow.logit_normal_std must be positive")
    if not (0.0 <= flow.cfg_dropout_prob < 1.0):
        raise ValueError("flow.cfg_dropout_prob must be in [0.0, 1.0)")
    if flow.edge_loss_weight < 0.0:
        raise ValueError("flow.edge_loss_weight must be non-negative")


def _validate_train_config(train: TrainConfig) -> None:
    if train.mixed_precision not in VALID_MIXED_PRECISIONS:
        raise ValueError(f"train.mixed_precision must be one of {sorted(VALID_MIXED_PRECISIONS)}")
    if train.batch_size <= 0 or train.grad_accum_steps <= 0 or train.max_steps <= 0:
        raise ValueError("batch_size, grad_accum_steps, and max_steps must be positive")
    if train.learning_rate <= 0 or train.max_grad_norm <= 0:
        raise ValueError("learning_rate and max_grad_norm must be positive")
    if not (0.0 <= train.ema_decay < 1.0):
        raise ValueError("train.ema_decay must be in [0.0, 1.0)")


def validate_config(cfg: ProjectConfig) -> ProjectConfig:
    """Validate cross-field invariants and raise ValueError on misconfiguration."""
    _validate_data_config(cfg.data)
    _validate_model_config(cfg.model, data_image_size=cfg.data.image_size)
    _validate_flow_config(cfg.flow)
    _validate_train_config(cfg.train)
    return cfg


def load_config(path: str | Path) -> ProjectConfig:
    """Load a ProjectConfig from a TOML file and validate all constraints."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)

    allowed_sections = {"data", "model", "flow", "train"}
    unknown = set(raw.keys()) - allowed_sections
    if unknown:
        raise ValueError(f"Unknown config section(s): {sorted(unknown)}")

    cfg = ProjectConfig(
        data=_build_data_config(raw.get("data", {})),
        model=_build_model_config(raw.get("model", {})),
        flow=_build_flow_config(raw.get("flow", {})),
        train=_build_train_config(raw.get("train", {})),
    )
    return validate_config(cfg)


def config_to_dict(cfg: ProjectConfig) -> dict[str, Any]:
    """Serialize ProjectConfig to plain JSON-compatible dictionaries."""
    return asdict(cfg)
