"""Exponential Moving Average (EMA) parameter tracking for stable Rectified Flow sampling."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator


def compute_ema_decay(target_decay: float, *, num_updates: int) -> float:
    """Warm up EMA decay early in training so step-0 zero weights decay quickly."""
    if num_updates <= 0:
        return 0.0
    warmup_decay = (1.0 + num_updates) / (10.0 + num_updates)
    return min(target_decay, warmup_decay)


class ExponentialMovingAverage:
    """Maintains an FP32 exponential moving average of trainable model parameters."""

    def __init__(self, model: Any, *, decay: float = 0.999) -> None:
        import torch

        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay must be in [0.0, 1.0), got {decay}")
        self.decay = decay
        self.num_updates = 0
        self.shadow: dict[str, Any] = {
            name: param.detach().clone().to(dtype=torch.float32)
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self._backup: dict[str, Any] = {}

    def update(self, model: Any) -> None:
        """Update shadow weights with current model parameters."""
        import torch

        self.num_updates += 1
        effective_decay = compute_ema_decay(self.decay, num_updates=self.num_updates)
        one_minus_decay = 1.0 - effective_decay
        with torch.no_grad():
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                shadow_param = self.shadow[name]
                shadow_param.mul_(effective_decay).add_(
                    param.detach().to(dtype=torch.float32),
                    alpha=one_minus_decay,
                )

    def copy_to(self, model: Any) -> None:
        """Copy EMA shadow parameters into model weights (saving originals if needed)."""
        import torch

        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))

    @contextmanager
    def apply(self, model: Any) -> Iterator[None]:
        """Temporarily swap model parameters to EMA weights inside a context block."""
        self._backup = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if name in self.shadow
        }
        self.copy_to(model)
        try:
            yield
        finally:
            self._restore(model)

    def _restore(self, model: Any) -> None:
        import torch

        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self._backup:
                    param.copy_(self._backup[name].to(device=param.device, dtype=param.dtype))
        self._backup.clear()

    def state_dict(self) -> dict[str, Any]:
        """Serialize EMA decay, update counter, and shadow state dictionary."""
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": self.shadow}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore EMA decay, update counter, and shadow weights."""
        self.decay = float(state["decay"])
        self.num_updates = int(state.get("num_updates", 0))
        loaded_shadow = state["shadow"]
        for name, tensor in self.shadow.items():
            if name not in loaded_shadow:
                raise KeyError(f"Missing EMA parameter '{name}' in checkpoint")
            tensor.copy_(loaded_shadow[name].to(device=tensor.device, dtype=tensor.dtype))
