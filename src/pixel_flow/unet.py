"""Pixel-Space Conv UNet with Token Cross-Attention and AdaGN conditioning for 64x64 RGB."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from pixel_flow.config import ModelConfig

SINUSOIDAL_MAX_PERIOD = 10000.0


def _zero_init(module: nn.Module) -> nn.Module:
    for param in module.parameters():
        nn.init.zeros_(param)
    return module


def timestep_embedding(timesteps: torch.Tensor, *, dim: int) -> torch.Tensor:
    """Create sinusoidal timestep embeddings for continuous t in [0, 1]."""
    half = dim // 2
    exponent = -math.log(SINUSOIDAL_MAX_PERIOD) * torch.arange(
        half,
        dtype=torch.float32,
        device=timesteps.device,
    ) / max(half, 1)
    freqs = torch.exp(exponent)
    args = timesteps.float()[:, None] * freqs[None, :] * SINUSOIDAL_MAX_PERIOD
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def _sincos_1d(positions: torch.Tensor, *, dim: int) -> torch.Tensor:
    half = dim // 2
    omega = torch.arange(half, device=positions.device, dtype=torch.float32) / max(half, 1)
    omega = 1.0 / (SINUSOIDAL_MAX_PERIOD ** omega)
    out = positions[:, None].float() * omega[None, :]
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


def build_2d_sincos_pos_embed(
    height: int,
    width: int,
    *,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Generate non-learned 2D sinusoidal positional embeddings of shape (1, H*W, dim)."""
    if dim % 4 != 0:
        raise ValueError(f"2D sincos embedding dim must be divisible by 4, got {dim}")
    grid_y = torch.arange(height, device=device, dtype=torch.float32)
    grid_x = torch.arange(width, device=device, dtype=torch.float32)
    mesh_y, mesh_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
    emb_y = _sincos_1d(mesh_y.reshape(-1), dim=dim // 2)
    emb_x = _sincos_1d(mesh_x.reshape(-1), dim=dim // 2)
    return torch.cat([emb_y, emb_x], dim=1).unsqueeze(0).to(dtype=dtype)


class ResBlock(nn.Module):
    """Residual block with AdaGN (scale+shift) conditioning on time + pooled text."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        time_dim: int,
        norm_groups: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(norm_groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.emb_proj = nn.Linear(time_dim, out_channels * 2)
        self.norm2 = nn.GroupNorm(norm_groups, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = _zero_init(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """Apply conditioned residual convolution block."""
        h = self.conv1(F.silu(self.norm1(x)))
        scale_shift = self.emb_proj(F.silu(emb)).unsqueeze(-1).unsqueeze(-1)
        scale, shift = scale_shift.chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale) + shift
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class MultiHeadAttention(nn.Module):
    """Scaled dot-product attention supporting both self-attention and text cross-attention."""

    def __init__(
        self,
        dim: int,
        *,
        context_dim: int,
        num_heads: int,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(context_dim, dim, bias=False)
        self.to_v = nn.Linear(context_dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        """Compute multi-head attention over x (self) or context (cross)."""
        kv_source = x if context is None else context
        if kv_source.dtype != x.dtype:
            kv_source = kv_source.to(dtype=x.dtype)
        batch_size, seq_q, _ = x.shape
        seq_kv = kv_source.shape[1]

        q = self.to_q(x).view(batch_size, seq_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.to_k(kv_source).view(batch_size, seq_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.to_v(kv_source).view(batch_size, seq_kv, self.num_heads, self.head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v)
        merged = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_q, -1)
        return self.to_out(merged)


class SpatialTransformerBlock(nn.Module):
    """2D positional self-attention + CLIP token cross-attention + FFN residual block."""

    def __init__(
        self,
        channels: int,
        *,
        context_dim: int,
        num_heads: int,
        norm_groups: int = 32,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.norm = nn.GroupNorm(norm_groups, channels)
        self.proj_in = nn.Conv2d(channels, channels, kernel_size=1)
        self.norm_sa = nn.LayerNorm(channels)
        self.self_attn = MultiHeadAttention(channels, context_dim=channels, num_heads=num_heads)
        self.norm_ca = nn.LayerNorm(channels)
        self.cross_attn = MultiHeadAttention(channels, context_dim=context_dim, num_heads=num_heads)
        self.norm_ff = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels),
        )
        self.proj_out = _zero_init(nn.Conv2d(channels, channels, kernel_size=1))

    def forward(self, x: torch.Tensor, text_seq: torch.Tensor) -> torch.Tensor:
        """Apply spatial self-attention and text cross-attention over 2D feature map."""
        batch_size, channels, height, width = x.shape
        tokens = self.proj_in(self.norm(x)).flatten(2).transpose(1, 2)
        pos_emb = build_2d_sincos_pos_embed(
            height,
            width,
            dim=channels,
            device=x.device,
            dtype=tokens.dtype,
        )
        tokens = tokens + pos_emb
        tokens = tokens + self.self_attn(self.norm_sa(tokens))
        tokens = tokens + self.cross_attn(self.norm_ca(tokens), text_seq)
        tokens = tokens + self.ffn(self.norm_ff(tokens))
        spatial = tokens.transpose(1, 2).contiguous().view(batch_size, channels, height, width)
        return x + self.proj_out(spatial)


class Downsample2x(nn.Module):
    """Strided 3x3 convolution preserving pixel grid alignment."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample2x(nn.Module):
    """Nearest-neighbor 2x upsample followed by 3x3 convolution (no checkerboard blur)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        upsampled = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(upsampled)


class UNetStageBlock(nn.Module):
    """Single ResBlock optionally paired with a SpatialTransformerBlock."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        time_dim: int,
        config: ModelConfig,
        with_attention: bool,
    ) -> None:
        super().__init__()
        self.res = ResBlock(
            in_channels,
            out_channels,
            time_dim=time_dim,
            norm_groups=config.norm_groups,
            dropout=config.dropout,
        )
        self.attn: SpatialTransformerBlock | None = (
            SpatialTransformerBlock(
                out_channels,
                context_dim=config.context_dim,
                num_heads=config.num_heads,
                norm_groups=config.norm_groups,
            )
            if with_attention
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        emb: torch.Tensor,
        *,
        text_seq: torch.Tensor,
    ) -> torch.Tensor:
        h = self.res(x, emb)
        if self.attn is not None:
            h = self.attn(h, text_seq)
        return h


class PixelFlowUNet(nn.Module):
    """Scratch-trained 64x64 pixel-space Rectified Flow UNet with CLIP conditioning."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        time_dim = config.base_channels * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(config.base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.pool_mlp = nn.Sequential(
            nn.Linear(config.context_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.conv_in = nn.Conv2d(config.in_channels, config.base_channels, kernel_size=3, padding=1)

        skip_channels, current_ch = self._build_encoder(config, time_dim=time_dim)
        self._build_bottleneck(current_ch, time_dim=time_dim, config=config)
        self._build_decoder(config, time_dim=time_dim, skip_channels=skip_channels)

        self.norm_out = nn.GroupNorm(config.norm_groups, config.base_channels)
        self.conv_out = _zero_init(
            nn.Conv2d(config.base_channels, config.in_channels, kernel_size=3, padding=1)
        )

    def _build_encoder(self, config: ModelConfig, *, time_dim: int) -> tuple[list[int], int]:
        self.down_blocks = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        skip_channels = [config.base_channels]
        ch = config.base_channels
        res = config.image_size
        attn_set = set(config.attention_resolutions)

        for level_idx, mult in enumerate(config.channel_mults):
            out_ch = config.base_channels * mult
            level_blocks = nn.ModuleList()
            for _ in range(config.num_res_blocks):
                level_blocks.append(
                    UNetStageBlock(
                        ch,
                        out_ch,
                        time_dim=time_dim,
                        config=config,
                        with_attention=(res in attn_set),
                    )
                )
                ch = out_ch
                skip_channels.append(ch)
            self.down_blocks.append(level_blocks)

            if level_idx < len(config.channel_mults) - 1:
                self.downsamplers.append(Downsample2x(ch))
                skip_channels.append(ch)
                res //= 2
            else:
                self.downsamplers.append(nn.Identity())
        return skip_channels, ch

    def _build_bottleneck(self, channels: int, *, time_dim: int, config: ModelConfig) -> None:
        self.mid_block1 = ResBlock(
            channels,
            channels,
            time_dim=time_dim,
            norm_groups=config.norm_groups,
            dropout=config.dropout,
        )
        self.mid_attn = SpatialTransformerBlock(
            channels,
            context_dim=config.context_dim,
            num_heads=config.num_heads,
            norm_groups=config.norm_groups,
        )
        self.mid_block2 = ResBlock(
            channels,
            channels,
            time_dim=time_dim,
            norm_groups=config.norm_groups,
            dropout=config.dropout,
        )

    def _build_decoder(
        self,
        config: ModelConfig,
        *,
        time_dim: int,
        skip_channels: list[int],
    ) -> None:
        self.up_blocks = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        ch = config.base_channels * config.channel_mults[-1]
        res = config.image_size // (2 ** (len(config.channel_mults) - 1))
        attn_set = set(config.attention_resolutions)
        skips = list(skip_channels)

        for rev_idx, mult in enumerate(reversed(config.channel_mults)):
            out_ch = config.base_channels * mult
            level_blocks = nn.ModuleList()
            for _ in range(config.num_res_blocks + 1):
                skip_ch = skips.pop()
                level_blocks.append(
                    UNetStageBlock(
                        ch + skip_ch,
                        out_ch,
                        time_dim=time_dim,
                        config=config,
                        with_attention=(res in attn_set),
                    )
                )
                ch = out_ch
            self.up_blocks.append(level_blocks)

            if rev_idx < len(config.channel_mults) - 1:
                self.upsamplers.append(Upsample2x(ch))
                res *= 2
            else:
                self.upsamplers.append(nn.Identity())

    def _run_stage(
        self,
        block: UNetStageBlock,
        h: torch.Tensor,
        *,
        emb: torch.Tensor,
        text_seq: torch.Tensor,
    ) -> torch.Tensor:
        if self.config.use_gradient_checkpointing and self.training:
            return checkpoint(
                lambda x_in, e_in, s_in: block(x_in, e_in, text_seq=s_in),
                h,
                emb,
                text_seq,
                use_reentrant=False,
            )
        return block(h, emb, text_seq=text_seq)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        text_seq: torch.Tensor,
        text_pool: torch.Tensor,
    ) -> torch.Tensor:
        """Predict velocity field dx/dt for noisy pixel input x at timestep t."""
        t_emb = timestep_embedding(timesteps, dim=self.config.base_channels).to(dtype=x.dtype)
        emb = self.time_mlp(t_emb) + self.pool_mlp(text_pool.to(dtype=x.dtype))

        h = self.conv_in(x)
        skips = [h]
        for level_blocks, downsampler in zip(self.down_blocks, self.downsamplers):
            for block in level_blocks:
                h = self._run_stage(block, h, emb=emb, text_seq=text_seq)
                skips.append(h)
            if not isinstance(downsampler, nn.Identity):
                h = downsampler(h)
                skips.append(h)

        h = self.mid_block1(h, emb)
        h = self.mid_attn(h, text_seq)
        h = self.mid_block2(h, emb)

        for level_blocks, upsampler in zip(self.up_blocks, self.upsamplers):
            for block in level_blocks:
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)
                h = self._run_stage(block, h, emb=emb, text_seq=text_seq)
            if not isinstance(upsampler, nn.Identity):
                h = upsampler(h)

        return self.conv_out(F.silu(self.norm_out(h)))


def count_trainable_parameters(model: nn.Module) -> int:
    """Count total trainable scalar parameters in a PyTorch module."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def resolve_torch_dtype(mixed_precision: str) -> Any:
    """Map mixed_precision config string to PyTorch dtype."""
    if mixed_precision == "bf16":
        return torch.bfloat16
    if mixed_precision == "fp16":
        return torch.float16
    return torch.float32
