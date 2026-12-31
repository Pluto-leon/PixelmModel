#!/usr/bin/env python3
"""Train 64x64 pixel-space Rectified Flow UNet from scratch on RTX 3060 12GB."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pixel_flow.config import ProjectConfig, config_to_dict, load_config
from pixel_flow.dataset import PixelFlowDataset
from pixel_flow.ema import ExponentialMovingAverage
from pixel_flow.flow import (
    compute_flow_training_pair,
    compute_spatial_edge_l1_loss,
    predict_x1_from_velocity,
    sample_logit_normal_t,
    sample_rectified_flow,
)
from pixel_flow.palette import tensor_to_pil_rgb, upscale_nearest
from pixel_flow.text_encoder import FrozenCLIPTextEncoder
from pixel_flow.unet import PixelFlowUNet, count_trainable_parameters, resolve_torch_dtype


@dataclass
class TrainRuntime:
    """Active training objects grouped cleanly for step, eval, and checkpoint helpers."""

    cfg: ProjectConfig
    device: Any
    model: PixelFlowUNet
    ema: ExponentialMovingAverage
    clip_encoder: FrozenCLIPTextEncoder
    optimizer: Any
    scheduler: Any
    scaler: Any


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "train_64_unet.toml",
        help="Path to TOML training config",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to .pt checkpoint or 'auto' to resume from output_dir/latest.pt",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Optional .pt or .safetensors checkpoint to initialize weights at step 0 for fine-tuning",
    )
    return parser.parse_args(argv)


def _set_seed(seed: int) -> None:
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _build_lr_scheduler(optimizer: Any, *, warmup_steps: int, max_steps: int) -> Any:
    import torch

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _make_autocast(runtime: TrainRuntime) -> Any:
    import torch

    if runtime.device.type != "cuda" or runtime.cfg.train.mixed_precision == "no":
        return nullcontext()
    return torch.amp.autocast("cuda", dtype=resolve_torch_dtype(runtime.cfg.train.mixed_precision))


def _compute_batch_loss(
    runtime: TrainRuntime,
    images_u8: Any,
    token_ids: Any,
    *,
    generator: Any = None,
    apply_dropout: bool = True,
) -> Any:
    import torch
    import torch.nn.functional as F

    x1 = images_u8.to(device=runtime.device, non_blocking=True).float() / 127.5 - 1.0
    x0 = torch.randn(x1.shape, device=runtime.device, dtype=x1.dtype, generator=generator)
    t = sample_logit_normal_t(
        x1.shape[0],
        mean=runtime.cfg.flow.logit_normal_mean,
        std=runtime.cfg.flow.logit_normal_std,
        device=runtime.device,
        generator=generator,
    )
    xt, v_target = compute_flow_training_pair(x0, x1, t=t)

    text_seq, text_pool = runtime.clip_encoder.encode_tokens(token_ids)
    if apply_dropout and runtime.cfg.flow.cfg_dropout_prob > 0.0:
        text_seq, text_pool = runtime.clip_encoder.apply_cfg_dropout(
            text_seq,
            text_pool,
            dropout_prob=runtime.cfg.flow.cfg_dropout_prob,
            generator=generator,
        )

    with _make_autocast(runtime):
        v_pred = runtime.model(xt, t, text_seq=text_seq, text_pool=text_pool)
    v_pred_f32 = v_pred.float()
    loss = F.mse_loss(v_pred_f32, v_target.float())
    if runtime.cfg.flow.edge_loss_weight > 0.0:
        x1_pred = predict_x1_from_velocity(xt.float(), v_pred_f32, t=t)
        loss = loss + runtime.cfg.flow.edge_loss_weight * compute_spatial_edge_l1_loss(
            x1_pred,
            x1,
            t=t,
        )
    return loss


def _evaluate_validation(runtime: TrainRuntime, val_loader: Any) -> float | None:
    import torch

    if len(val_loader.dataset) == 0:
        return None
    val_gen = torch.Generator(device=runtime.device).manual_seed(runtime.cfg.train.seed + 1000)
    total_loss = 0.0
    num_batches = 0
    runtime.model.eval()
    with runtime.ema.apply(runtime.model):
        with torch.no_grad():
            for images_u8, token_ids in val_loader:
                loss = _compute_batch_loss(
                    runtime,
                    images_u8,
                    token_ids,
                    generator=val_gen,
                    apply_dropout=False,
                )
                total_loss += float(loss.item())
                num_batches += 1
    runtime.model.train()
    return total_loss / max(num_batches, 1)


def _save_sample_grid(runtime: TrainRuntime, *, step: int, output_dir: Path) -> Path:
    from PIL import Image
    import torch

    prompts = runtime.cfg.train.sample_prompts
    num_prompts = len(prompts)
    sz = runtime.cfg.model.image_size
    ch = runtime.cfg.model.in_channels
    gen = torch.Generator(device=runtime.device).manual_seed(runtime.cfg.train.seed)
    noise = torch.randn((num_prompts, ch, sz, sz), device=runtime.device, generator=gen)

    cond_seq, cond_pool = runtime.clip_encoder.encode_prompts(prompts)
    uncond_seq, uncond_pool = runtime.clip_encoder.get_null_embeddings(num_prompts)

    runtime.model.eval()
    with runtime.ema.apply(runtime.model):
        with _make_autocast(runtime):
            samples = sample_rectified_flow(
                runtime.model,
                noise,
                cond_seq=cond_seq,
                cond_pool=cond_pool,
                uncond_seq=uncond_seq,
                uncond_pool=uncond_pool,
                steps=runtime.cfg.train.sample_steps,
                guidance_scale=runtime.cfg.train.sample_cfg_scale,
                sampler="euler",
            )
    runtime.model.train()

    tile_scale = 4
    tile_px = sz * tile_scale
    cols = min(num_prompts, 4)
    rows = math.ceil(num_prompts / cols)
    grid = Image.new("RGB", (cols * tile_px, rows * tile_px))
    for idx in range(num_prompts):
        tile = upscale_nearest(tensor_to_pil_rgb(samples[idx]), scale=tile_scale)
        grid.paste(tile, ((idx % cols) * tile_px, (idx // cols) * tile_px))

    sample_dir = output_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    out_path = sample_dir / f"step_{step:07d}.png"
    grid.save(out_path)
    return out_path


def _save_checkpoint(runtime: TrainRuntime, *, step: int, output_dir: Path) -> Path:
    from safetensors.torch import save_file
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model": runtime.model.state_dict(),
        "ema": runtime.ema.state_dict(),
        "optimizer": runtime.optimizer.state_dict(),
        "scheduler": runtime.scheduler.state_dict(),
        "scaler": runtime.scaler.state_dict(),
        "config": config_to_dict(runtime.cfg),
    }
    step_path = output_dir / f"step_{step:07d}.pt"
    tmp_path = output_dir / f".step_{step:07d}.pt.tmp"
    torch.save(payload, tmp_path)
    tmp_path.replace(step_path)

    latest_path = output_dir / "latest.pt"
    latest_tmp = output_dir / ".latest.pt.tmp"
    torch.save(payload, latest_tmp)
    latest_tmp.replace(latest_path)

    ema_cpu = {k: v.cpu().contiguous() for k, v in runtime.ema.shadow.items()}
    save_file(ema_cpu, str(output_dir / "ema_weights.safetensors"))
    return step_path


def _resolve_resume_path(resume_arg: str | None, *, output_dir: Path) -> Path | None:
    if not resume_arg:
        return None
    if resume_arg == "auto":
        candidate = output_dir / "latest.pt"
        return candidate if candidate.is_file() else None
    explicit = Path(resume_arg)
    if not explicit.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {explicit}")
    return explicit


def _load_checkpoint(runtime: TrainRuntime, ckpt_path: Path) -> int:
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    runtime.model.load_state_dict(ckpt["model"])
    runtime.ema.load_state_dict(ckpt["ema"])
    runtime.optimizer.load_state_dict(ckpt["optimizer"])
    runtime.scheduler.load_state_dict(ckpt["scheduler"])
    if "scaler" in ckpt and runtime.scaler.is_enabled():
        runtime.scaler.load_state_dict(ckpt["scaler"])
    step = int(ckpt["step"])
    if runtime.ema.num_updates == 0 and step > 0:
        runtime.ema.num_updates = step
    return step


def _load_init_weights(runtime: TrainRuntime, init_path: Path) -> None:
    import torch

    if not init_path.is_file():
        raise FileNotFoundError(f"Init checkpoint not found: {init_path}")
    if init_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(init_path), device="cpu")
        init_updates = 10000
    else:
        ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
        ema_block = ckpt.get("ema")
        if isinstance(ema_block, dict) and "shadow" in ema_block:
            state_dict = ema_block["shadow"]
            init_updates = max(int(ema_block.get("num_updates", 0)), int(ckpt.get("step", 10000)), 10000)
        elif "model" in ckpt:
            state_dict = ckpt["model"]
            init_updates = max(int(ckpt.get("step", 10000)), 10000)
        else:
            raise ValueError(f"Checkpoint '{init_path}' contains neither 'ema.shadow' nor 'model' weights")

    runtime.model.load_state_dict(state_dict, strict=True)
    with torch.no_grad():
        for name, tensor in runtime.ema.shadow.items():
            if name not in state_dict:
                raise KeyError(f"Missing parameter '{name}' in init checkpoint")
            tensor.copy_(state_dict[name].to(device=tensor.device, dtype=tensor.dtype))
    runtime.ema.num_updates = init_updates


def _next_batch(loader_iter: Any, loader: Any) -> tuple[Any, Any, Any]:
    try:
        batch = next(loader_iter)
    except StopIteration:
        loader_iter = iter(loader)
        batch = next(loader_iter)
    return batch[0], batch[1], loader_iter


def _build_runtime(cfg: ProjectConfig) -> TrainRuntime:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PixelFlowUNet(cfg.model).to(device=device)
    ema = ExponentialMovingAverage(model, decay=cfg.train.ema_decay)
    clip_dtype = resolve_torch_dtype(cfg.train.mixed_precision if device.type == "cuda" else "no")
    clip_encoder = FrozenCLIPTextEncoder(
        cfg.data.clip_model_id,
        device=device,
        dtype=clip_dtype,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = _build_lr_scheduler(
        optimizer,
        warmup_steps=cfg.train.warmup_steps,
        max_steps=cfg.train.max_steps,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda" and cfg.train.mixed_precision == "fp16"),
    )
    return TrainRuntime(
        cfg=cfg,
        device=device,
        model=model,
        ema=ema,
        clip_encoder=clip_encoder,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
    )


def _run_periodic_hooks(
    runtime: TrainRuntime,
    *,
    step: int,
    val_loader: Any,
    output_dir: Path,
) -> None:
    train_cfg = runtime.cfg.train
    if train_cfg.eval_every > 0 and step % train_cfg.eval_every == 0:
        val_loss = _evaluate_validation(runtime, val_loader)
        if val_loss is not None:
            print(f"[step {step}] val_loss={val_loss:.5f}")
    if train_cfg.sample_every > 0 and step % train_cfg.sample_every == 0:
        sample_path = _save_sample_grid(runtime, step=step, output_dir=output_dir)
        print(f"[step {step}] saved preview -> {sample_path}")
    if train_cfg.save_every > 0 and step % train_cfg.save_every == 0:
        ckpt_path = _save_checkpoint(runtime, step=step, output_dir=output_dir)
        print(f"[step {step}] saved checkpoint -> {ckpt_path}")


def _train_step(runtime: TrainRuntime, loader_iter: Any, train_loader: Any) -> tuple[float, Any]:
    import torch

    accum = runtime.cfg.train.grad_accum_steps
    runtime.optimizer.zero_grad(set_to_none=True)
    step_loss = 0.0

    for _ in range(accum):
        images_u8, token_ids, loader_iter = _next_batch(loader_iter, train_loader)
        loss = _compute_batch_loss(runtime, images_u8, token_ids) / float(accum)
        runtime.scaler.scale(loss).backward()
        step_loss += float(loss.item())

    runtime.scaler.unscale_(runtime.optimizer)
    torch.nn.utils.clip_grad_norm_(runtime.model.parameters(), runtime.cfg.train.max_grad_norm)
    runtime.scaler.step(runtime.optimizer)
    runtime.scaler.update()
    runtime.scheduler.step()
    runtime.ema.update(runtime.model)
    return step_loss, loader_iter


def main(argv: list[str] | None = None) -> int:
    """Run full or smoke-test training loop with EMA, validation, and checkpointing."""
    from torch.utils.data import DataLoader

    args = _parse_args(argv)
    cfg = load_config(args.config)
    _set_seed(cfg.train.seed)

    output_dir = Path(cfg.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_payload = {"model": config_to_dict(cfg)["model"], "clip_model_id": cfg.data.clip_model_id}
    (output_dir / "model_config.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    train_ds = PixelFlowDataset(cfg.data.data_dir, split="train")
    val_ds = PixelFlowDataset(cfg.data.data_dir, split="val")
    if len(train_ds) == 0:
        raise RuntimeError(f"Training dataset at '{cfg.data.data_dir}' is empty")

    runtime = _build_runtime(cfg)
    pin_mem = runtime.device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=min(cfg.train.batch_size, len(train_ds)),
        shuffle=True,
        drop_last=len(train_ds) >= cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
        pin_memory=pin_mem,
        persistent_workers=(cfg.train.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_mem,
    )

    param_m = count_trainable_parameters(runtime.model) / 1e6
    print(
        f"PixelFlowUNet initialized ({param_m:.2f}M params) on {runtime.device} | "
        f"train={len(train_ds)} val={len(val_ds)} precision={cfg.train.mixed_precision}"
    )

    start_step = 0
    resume_path = _resolve_resume_path(args.resume, output_dir=output_dir)
    if resume_path is not None:
        start_step = _load_checkpoint(runtime, resume_path)
        print(f"Resumed from {resume_path} at step {start_step}")
    elif args.init_from is not None:
        _load_init_weights(runtime, args.init_from)
        print(f"Initialized model+EMA from {args.init_from} (starting fine-tune at step 0)")

    loader_iter = iter(train_loader)
    runtime.model.train()
    t_log = time.monotonic()
    running_loss = 0.0

    for step in range(start_step + 1, cfg.train.max_steps + 1):
        step_loss, loader_iter = _train_step(runtime, loader_iter, train_loader)
        running_loss += step_loss

        if step % cfg.train.log_every == 0:
            elapsed = max(time.monotonic() - t_log, 1e-6)
            avg_loss = running_loss / float(cfg.train.log_every)
            lr_now = runtime.scheduler.get_last_lr()[0]
            print(f"[step {step}/{cfg.train.max_steps}] loss={avg_loss:.5f} lr={lr_now:.2e} ({elapsed:.1f}s)")
            running_loss = 0.0
            t_log = time.monotonic()

        _run_periodic_hooks(runtime, step=step, val_loader=val_loader, output_dir=output_dir)

    final_ckpt = _save_checkpoint(runtime, step=cfg.train.max_steps, output_dir=output_dir)
    _save_sample_grid(runtime, step=cfg.train.max_steps, output_dir=output_dir)
    print(f"Training complete. Final checkpoint: {final_ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
