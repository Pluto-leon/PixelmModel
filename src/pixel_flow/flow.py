"""Rectified Flow math: logit-normal timestep sampling, velocity targets, and CFG ODE solvers."""

from __future__ import annotations

import math
from typing import Any, Callable

VALID_SAMPLERS = frozenset({"euler", "heun"})
DEFAULT_MIN_T = 1e-5
DEFAULT_MAX_T = 1.0 - 1e-5
EDGE_LOSS_MIN_T = 0.25


def sigmoid_scalar(z: float) -> float:
    """Numerically stable scalar sigmoid."""
    if z >= 0.0:
        exp_neg = math.exp(-z)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(z)
    return exp_pos / (1.0 + exp_pos)


def clamp_timestep(t: float, *, min_t: float = DEFAULT_MIN_T, max_t: float = DEFAULT_MAX_T) -> float:
    """Clamp continuous timestep t into (0, 1) safety bounds."""
    return min(max(t, min_t), max_t)


def interpolate_flow_list(
    x0: list[float],
    x1: list[float],
    *,
    t: float,
) -> tuple[list[float], list[float]]:
    """Pure-Python reference Rectified Flow interpolation: x_t = (1-t)x0 + t x1, v = x1 - x0."""
    if len(x0) != len(x1):
        raise ValueError(f"Shape mismatch: {len(x0)} != {len(x1)}")
    one_minus_t = 1.0 - t
    xt = [one_minus_t * a + t * b for a, b in zip(x0, x1)]
    target_v = [b - a for a, b in zip(x0, x1)]
    return xt, target_v


def integrate_euler_list(
    x0: list[float],
    velocity_fn: Callable[[list[float], float], list[float]],
    *,
    steps: int,
) -> list[float]:
    """Pure-Python Euler ODE integrator from t=0 to t=1."""
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    dt = 1.0 / float(steps)
    x = list(x0)
    for step_idx in range(steps):
        t = step_idx * dt
        v = velocity_fn(x, t)
        x = [val + dt * dv for val, dv in zip(x, v)]
    return x


def sample_logit_normal_t(
    batch_size: int,
    *,
    mean: float = 0.0,
    std: float = 1.0,
    device: Any = None,
    generator: Any = None,
) -> Any:
    """Sample timesteps t = sigmoid(z) with z ~ N(mean, std^2)."""
    import torch

    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if std <= 0.0:
        raise ValueError(f"std must be positive, got {std}")
    z = torch.randn((batch_size,), device=device, generator=generator) * std + mean
    t = torch.sigmoid(z)
    return t.clamp(min=DEFAULT_MIN_T, max=DEFAULT_MAX_T)


def compute_flow_training_pair(
    x0: Any,
    x1: Any,
    *,
    t: Any,
) -> tuple[Any, Any]:
    """Compute (x_t, v_target) for Rectified Flow with t=0 noise and t=1 clean data."""
    t_view = t.view(-1, 1, 1, 1).to(dtype=x1.dtype)
    xt = (1.0 - t_view) * x0 + t_view * x1
    v_target = x1 - x0
    return xt, v_target


def compute_edge_timestep_weight_scalar(t: float, *, t_min: float = EDGE_LOSS_MIN_T) -> float:
    """Compute quadratic timestep gate emphasizing high-signal edge refinement near t -> 1."""
    if not (0.0 <= t_min < 1.0):
        raise ValueError(f"t_min must be in [0.0, 1.0), got {t_min}")
    scaled = min(max((t - t_min) / (1.0 - t_min), 0.0), 1.0)
    return scaled * scaled


def spatial_edge_l1_2d_list(
    pred: list[list[float]],
    target: list[list[float]],
    *,
    t: float,
    t_min: float = EDGE_LOSS_MIN_T,
) -> float:
    """Pure-Python 2D reference for timestep-gated 1px horizontal + vertical edge L1 loss."""
    height = len(pred)
    if height < 2 or len(target) != height or len(pred[0]) < 2:
        raise ValueError("Inputs must be matching 2D grids of size >= 2x2")
    width = len(pred[0])
    dx_sum = sum(
        abs((pred[r][c + 1] - pred[r][c]) - (target[r][c + 1] - target[r][c]))
        for r in range(height)
        for c in range(width - 1)
    )
    dy_sum = sum(
        abs((pred[r + 1][c] - pred[r][c]) - (target[r + 1][c] - target[r][c]))
        for r in range(height - 1)
        for c in range(width)
    )
    dx_mean = dx_sum / float(height * (width - 1))
    dy_mean = dy_sum / float((height - 1) * width)
    return (dx_mean + dy_mean) * compute_edge_timestep_weight_scalar(t, t_min=t_min)


def predict_x1_from_velocity(xt: Any, v_pred: Any, *, t: Any) -> Any:
    """Recover clean image estimate x1_hat = x_t + (1 - t) * v_pred."""
    t_view = t.view(-1, 1, 1, 1).to(dtype=xt.dtype)
    return xt + (1.0 - t_view) * v_pred


def compute_spatial_edge_l1_loss(
    x1_pred: Any,
    x1_target: Any,
    *,
    t: Any,
    t_min: float = EDGE_LOSS_MIN_T,
) -> Any:
    """Penalize 1px horizontal and vertical boundary blur on high-t clean estimates."""
    if not (0.0 <= t_min < 1.0):
        raise ValueError(f"t_min must be in [0.0, 1.0), got {t_min}")
    dx_pred = x1_pred[:, :, :, 1:] - x1_pred[:, :, :, :-1]
    dx_true = x1_target[:, :, :, 1:] - x1_target[:, :, :, :-1]
    dy_pred = x1_pred[:, :, 1:, :] - x1_pred[:, :, :-1, :]
    dy_true = x1_target[:, :, 1:, :] - x1_target[:, :, :-1, :]
    edge_err = (
        (dx_pred - dx_true).abs().mean(dim=(1, 2, 3))
        + (dy_pred - dy_true).abs().mean(dim=(1, 2, 3))
    )
    weights = ((t.float() - t_min) / (1.0 - t_min)).clamp(0.0, 1.0).pow(2)
    return (edge_err * weights).mean()


def combine_cfg_velocity(
    v_uncond: Any,
    v_cond: Any,
    *,
    guidance_scale: float,
) -> Any:
    """Combine unconditional and conditional velocities via Classifier-Free Guidance."""
    if guidance_scale == 1.0:
        return v_cond
    return v_uncond + guidance_scale * (v_cond - v_uncond)


def _predict_cfg_velocity(
    model: Any,
    x: Any,
    t_scalar: float,
    *,
    cond_seq: Any,
    cond_pool: Any,
    uncond_seq: Any,
    uncond_pool: Any,
    guidance_scale: float,
) -> Any:
    import torch

    batch_size = x.shape[0]
    cond_seq_b = cond_seq.expand(batch_size, -1, -1)
    cond_pool_b = cond_pool.expand(batch_size, -1)
    if guidance_scale == 1.0:
        t_batch = torch.full((batch_size,), t_scalar, device=x.device, dtype=torch.float32)
        return model(x, t_batch, text_seq=cond_seq_b, text_pool=cond_pool_b)

    uncond_seq_b = uncond_seq.expand(batch_size, -1, -1)
    uncond_pool_b = uncond_pool.expand(batch_size, -1)
    x_both = torch.cat([x, x], dim=0)
    t_both = torch.full((batch_size * 2,), t_scalar, device=x.device, dtype=torch.float32)
    seq_both = torch.cat([uncond_seq_b, cond_seq_b], dim=0)
    pool_both = torch.cat([uncond_pool_b, cond_pool_b], dim=0)
    v_both = model(x_both, t_both, text_seq=seq_both, text_pool=pool_both)
    v_uncond, v_cond = v_both.chunk(2, dim=0)
    return combine_cfg_velocity(v_uncond, v_cond, guidance_scale=guidance_scale)


def sample_rectified_flow(
    model: Any,
    noise: Any,
    *,
    cond_seq: Any,
    cond_pool: Any,
    uncond_seq: Any,
    uncond_pool: Any,
    steps: int = 30,
    guidance_scale: float = 4.5,
    sampler: str = "euler",
) -> Any:
    """Integrate the learned velocity field from t=0 (noise) to t=1 (image)."""
    import torch

    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    if sampler not in VALID_SAMPLERS:
        raise ValueError(f"Unsupported sampler '{sampler}'; expected one of {sorted(VALID_SAMPLERS)}")

    dt = 1.0 / float(steps)
    x = noise.clone()
    with torch.no_grad():
        for step_idx in range(steps):
            t_cur = step_idx * dt
            v1 = _predict_cfg_velocity(
                model,
                x,
                t_cur,
                cond_seq=cond_seq,
                cond_pool=cond_pool,
                uncond_seq=uncond_seq,
                uncond_pool=uncond_pool,
                guidance_scale=guidance_scale,
            )
            if sampler == "euler":
                x = x + dt * v1
                continue
            x_mid = x + dt * v1
            t_next = min(1.0, (step_idx + 1) * dt)
            v2 = _predict_cfg_velocity(
                model,
                x_mid,
                t_next,
                cond_seq=cond_seq,
                cond_pool=cond_pool,
                uncond_seq=uncond_seq,
                uncond_pool=uncond_pool,
                guidance_scale=guidance_scale,
            )
            x = x + 0.5 * dt * (v1 + v2)
    return x.clamp(-1.0, 1.0)
