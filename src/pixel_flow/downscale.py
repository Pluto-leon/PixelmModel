"""Grid-aligned pixel-art downscaling from high-res source images to 64x64 RGB."""

from __future__ import annotations

from pathlib import Path
from typing import Any

VALID_MODES = frozenset({"medoid", "center", "nearest", "box"})
RGB_CHANNELS = 3


def _validate_grid_dims(
    src_height: int,
    src_width: int,
    *,
    target_size: int,
    mode: str,
) -> int:
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported downscale mode '{mode}'; expected one of {sorted(VALID_MODES)}")
    if target_size <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}")
    if src_height != src_width:
        raise ValueError(f"Expected square image for grid downscale, got {src_width}x{src_height}")
    if src_height < target_size or src_height % target_size != 0:
        raise ValueError(
            f"Source size {src_height} must be a positive integer multiple of target_size={target_size}"
        )
    return src_height // target_size


def _block_tie_penalties(stride: int) -> list[int]:
    """Compute integer distance-from-center penalties for deterministic tie breaking."""
    center_double = stride - 1
    penalties: list[int] = []
    for row in range(stride):
        for col in range(stride):
            penalties.append(abs(2 * row - center_double) + abs(2 * col - center_double))
    return penalties


def _select_block_medoid(pixels: list[tuple[int, int, int]], *, stride: int) -> tuple[int, int, int]:
    """Pick the real pixel in a block minimizing total L1 RGB distance to all block pixels."""
    tie_scale = 4 * stride + 1
    penalties = _block_tie_penalties(stride)
    best_score: int | None = None
    best_pixel = pixels[0]
    for idx, p_i in enumerate(pixels):
        dist_sum = sum(
            abs(p_i[0] - p_j[0]) + abs(p_i[1] - p_j[1]) + abs(p_i[2] - p_j[2])
            for p_j in pixels
        )
        score = dist_sum * tie_scale + penalties[idx]
        if best_score is None or score < best_score:
            best_score = score
            best_pixel = p_i
    return best_pixel


def _select_block_box(pixels: list[tuple[int, int, int]]) -> tuple[int, int, int]:
    count = len(pixels)
    half = count // 2
    r_sum = sum(p[0] for p in pixels)
    g_sum = sum(p[1] for p in pixels)
    b_sum = sum(p[2] for p in pixels)
    return ((r_sum + half) // count, (g_sum + half) // count, (b_sum + half) // count)


def _extract_block_pixels(
    raw_rgb: bytes,
    *,
    src_width: int,
    block_origin: tuple[int, int],
    stride: int,
) -> list[tuple[int, int, int]]:
    row0, col0 = block_origin
    pixels: list[tuple[int, int, int]] = []
    for dy in range(stride):
        row_offset = (row0 + dy) * src_width * RGB_CHANNELS
        for dx in range(stride):
            idx = row_offset + (col0 + dx) * RGB_CHANNELS
            pixels.append((raw_rgb[idx], raw_rgb[idx + 1], raw_rgb[idx + 2]))
    return pixels


def downscale_rgb_bytes_python(
    raw_rgb: bytes,
    src_width: int,
    src_height: int,
    *,
    target_size: int = 64,
    mode: str = "medoid",
) -> bytes:
    """Pure-Python reference implementation of pixel-grid downscaling on packed RGB bytes."""
    expected_len = src_width * src_height * RGB_CHANNELS
    if len(raw_rgb) != expected_len:
        raise ValueError(f"Expected {expected_len} RGB bytes, got {len(raw_rgb)}")
    stride = _validate_grid_dims(src_height, src_width, target_size=target_size, mode=mode)
    out = bytearray(target_size * target_size * RGB_CHANNELS)
    write_pos = 0
    center_idx = (stride // 2) * stride + (stride // 2)

    for out_row in range(target_size):
        for out_col in range(target_size):
            pixels = _extract_block_pixels(
                raw_rgb,
                src_width=src_width,
                block_origin=(out_row * stride, out_col * stride),
                stride=stride,
            )
            chosen = _pick_block_pixel(pixels, mode=mode, stride=stride, center_idx=center_idx)
            out[write_pos : write_pos + RGB_CHANNELS] = chosen
            write_pos += RGB_CHANNELS
    return bytes(out)


def _pick_block_pixel(
    pixels: list[tuple[int, int, int]],
    *,
    mode: str,
    stride: int,
    center_idx: int,
) -> tuple[int, int, int]:
    if mode == "nearest":
        return pixels[0]
    if mode == "center":
        return pixels[center_idx]
    if mode == "box":
        return _select_block_box(pixels)
    return _select_block_medoid(pixels, stride=stride)


def downscale_rgb_array(
    image_array: Any,
    *,
    target_size: int = 64,
    mode: str = "medoid",
) -> Any:
    """Vectorized NumPy implementation of grid downscaling on (H, W, 3) uint8 arrays."""
    import numpy as np

    if image_array.ndim != RGB_CHANNELS or image_array.shape[2] != RGB_CHANNELS:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {image_array.shape}")
    src_height, src_width, _ = image_array.shape
    stride = _validate_grid_dims(src_height, src_width, target_size=target_size, mode=mode)

    if mode == "nearest":
        return np.ascontiguousarray(image_array[::stride, ::stride], dtype=np.uint8)
    if mode == "center":
        half = stride // 2
        return np.ascontiguousarray(image_array[half::stride, half::stride], dtype=np.uint8)

    blocks = image_array.reshape(target_size, stride, target_size, stride, RGB_CHANNELS)
    blocks = blocks.transpose(0, 2, 1, 3, 4).reshape(target_size, target_size, stride * stride, RGB_CHANNELS)

    if mode == "box":
        avg = (blocks.astype(np.int32).sum(axis=2) + (stride * stride // 2)) // (stride * stride)
        return np.ascontiguousarray(avg, dtype=np.uint8)

    return _medoid_numpy(blocks, stride=stride)


def _medoid_numpy(blocks: Any, *, stride: int) -> Any:
    import numpy as np

    blocks_i32 = blocks.astype(np.int32)
    diff = np.abs(blocks_i32[:, :, :, None, :] - blocks_i32[:, :, None, :, :])
    dist_sums = diff.sum(axis=(3, 4))
    penalties = np.asarray(_block_tie_penalties(stride), dtype=np.int32)[None, None, :]
    scores = dist_sums * (4 * stride + 1) + penalties
    best_idx = np.argmin(scores, axis=2)
    rows = np.arange(blocks.shape[0])[:, None]
    cols = np.arange(blocks.shape[1])[None, :]
    return np.ascontiguousarray(blocks[rows, cols, best_idx], dtype=np.uint8)


def downscale_pil_image(
    image: Any,
    *,
    target_size: int = 64,
    mode: str = "medoid",
) -> Any:
    """Convert any PIL Image to RGB and downscale cleanly to (target_size, target_size, 3) uint8."""
    import numpy as np
    from PIL import Image

    rgb = image.convert("RGB")
    width, height = rgb.size
    if width != height or height < target_size or height % target_size != 0:
        snapped = target_size * 4
        rgb = rgb.resize((snapped, snapped), resample=Image.Resampling.NEAREST)
    arr = np.asarray(rgb, dtype=np.uint8)
    return downscale_rgb_array(arr, target_size=target_size, mode=mode)


def save_pixel_png(
    array_rgb: Any,
    output_path: str | Path,
    *,
    scale: int = 1,
) -> Path:
    """Save a (H, W, 3) uint8 RGB array as a crisp PNG with optional nearest-neighbor scaling."""
    from PIL import Image

    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(array_rgb, mode="RGB")
    if scale > 1:
        img = img.resize((img.width * scale, img.height * scale), resample=Image.Resampling.NEAREST)
    img.save(dest)
    return dest
