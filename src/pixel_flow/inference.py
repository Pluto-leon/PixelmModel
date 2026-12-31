"""Shared inference loading and generation pipeline for CLI and Gradio UI."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from pixel_flow.config import ModelConfig, load_config
from pixel_flow.flow import sample_rectified_flow
from pixel_flow.palette import quantize_pil_image, tensor_to_pil_rgb
from pixel_flow.text_encoder import FrozenCLIPTextEncoder
from pixel_flow.unet import PixelFlowUNet, resolve_torch_dtype


@dataclass
class InferenceBundle:
    """Loaded UNet, frozen CLIP encoder, and runtime device configuration."""

    model: PixelFlowUNet
    text_encoder: FrozenCLIPTextEncoder
    model_config: ModelConfig
    clip_model_id: str
    device: Any
    mixed_precision: str


def _resolve_device(device_str: str | None) -> Any:
    import torch

    if device_str:
        return torch.device(device_str)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _model_config_from_dict(raw: dict[str, Any]) -> ModelConfig:
    cleaned = dict(raw)
    cleaned["channel_mults"] = tuple(int(v) for v in cleaned["channel_mults"])
    cleaned["attention_resolutions"] = tuple(int(v) for v in cleaned["attention_resolutions"])
    return ModelConfig(**cleaned)


def _load_safetensors_state(
    ckpt_path: Path,
    *,
    config_path: str | Path | None,
) -> tuple[dict[str, Any], ModelConfig, str]:
    from safetensors.torch import load_file

    state_dict = load_file(str(ckpt_path), device="cpu")
    meta_path = ckpt_path.parent / "model_config.json"
    if config_path is not None:
        cfg = load_config(config_path)
        return state_dict, cfg.model, cfg.data.clip_model_id
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return (
            state_dict,
            _model_config_from_dict(meta["model"]),
            str(meta.get("clip_model_id", "openai/clip-vit-base-patch32")),
        )
    raise ValueError(
        f"Loading '{ckpt_path}' requires --config or sibling '{meta_path.name}' metadata."
    )


def _load_torch_checkpoint_state(
    ckpt_path: Path,
    *,
    config_path: str | Path | None,
) -> tuple[dict[str, Any], ModelConfig, str]:
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if config_path is not None:
        cfg = load_config(config_path)
        model_cfg = cfg.model
        clip_id = cfg.data.clip_model_id
    elif "config" in ckpt:
        raw_cfg = ckpt["config"]
        model_cfg = _model_config_from_dict(raw_cfg["model"])
        clip_id = str(raw_cfg["data"]["clip_model_id"])
    else:
        raise ValueError(f"Checkpoint '{ckpt_path}' has no embedded config; please pass --config.")

    ema_block = ckpt.get("ema")
    if isinstance(ema_block, dict) and "shadow" in ema_block:
        return ema_block["shadow"], model_cfg, clip_id
    if "model" in ckpt:
        return ckpt["model"], model_cfg, clip_id
    raise ValueError(f"Checkpoint '{ckpt_path}' contains neither 'ema.shadow' nor 'model' weights.")


def load_inference_bundle(
    checkpoint_path: str | Path,
    *,
    config_path: str | Path | None = None,
    device: str | None = None,
    mixed_precision: str = "bf16",
) -> InferenceBundle:
    """Load EMA/model UNet weights and frozen CLIP encoder ready for sampling."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    target_device = _resolve_device(device)
    effective_precision = mixed_precision if target_device.type == "cuda" else "no"
    if ckpt_path.suffix == ".safetensors":
        state_dict, model_cfg, clip_id = _load_safetensors_state(ckpt_path, config_path=config_path)
    else:
        state_dict, model_cfg, clip_id = _load_torch_checkpoint_state(ckpt_path, config_path=config_path)

    model = PixelFlowUNet(model_cfg)
    model.load_state_dict(state_dict, strict=True)
    model.to(device=target_device)
    model.eval()

    clip_dtype = resolve_torch_dtype(effective_precision)
    text_encoder = FrozenCLIPTextEncoder(clip_id, device=target_device, dtype=clip_dtype)
    return InferenceBundle(
        model=model,
        text_encoder=text_encoder,
        model_config=model_cfg,
        clip_model_id=clip_id,
        device=target_device,
        mixed_precision=effective_precision,
    )


def generate_pixel_images(
    bundle: InferenceBundle,
    *,
    prompt: str,
    num_images: int = 1,
    steps: int = 30,
    guidance_scale: float = 4.5,
    sampler: str = "euler",
    seed: int | None = None,
    palette_colors: int = 0,
    palette_preset: str = "none",
) -> list[Any]:
    """Sample 64x64 RGB pixel art images from a text prompt using Rectified Flow."""
    import torch

    if not prompt.strip():
        raise ValueError("prompt must be non-empty")
    if num_images <= 0:
        raise ValueError(f"num_images must be positive, got {num_images}")

    generator = None
    if seed is not None:
        generator = torch.Generator(device=bundle.device).manual_seed(int(seed))

    sz = bundle.model_config.image_size
    ch = bundle.model_config.in_channels
    noise = torch.randn((num_images, ch, sz, sz), device=bundle.device, generator=generator)

    cond_seq, cond_pool = bundle.text_encoder.encode_prompts([prompt])
    uncond_seq, uncond_pool = bundle.text_encoder.get_null_embeddings(1)

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=resolve_torch_dtype(bundle.mixed_precision))
        if bundle.device.type == "cuda" and bundle.mixed_precision != "no"
        else nullcontext()
    )
    with amp_ctx:
        samples = sample_rectified_flow(
            bundle.model,
            noise,
            cond_seq=cond_seq,
            cond_pool=cond_pool,
            uncond_seq=uncond_seq,
            uncond_pool=uncond_pool,
            steps=steps,
            guidance_scale=guidance_scale,
            sampler=sampler,
        )

    images = []
    for idx in range(num_images):
        pil_img = tensor_to_pil_rgb(samples[idx])
        if palette_preset != "none" or palette_colors > 0:
            pil_img = quantize_pil_image(
                pil_img,
                num_colors=palette_colors,
                preset_name=palette_preset,
            )
        images.append(pil_img)
    return images
