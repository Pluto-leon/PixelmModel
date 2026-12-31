"""Palette quantization and nearest-neighbor display post-processing for pixel art."""

from __future__ import annotations

from typing import Any

PRESET_PALETTES: dict[str, tuple[str, ...]] = {
    "pico8": (
        "#000000", "#1D2B53", "#7E2553", "#008751",
        "#AB5236", "#5F574F", "#C2C3C7", "#FFF1E8",
        "#FF004D", "#FFA300", "#FFEC27", "#00E436",
        "#29ADFF", "#83769C", "#FF77A8", "#FFCCAA",
    ),
    "gameboy": (
        "#0F380F", "#306230", "#8BAC0F", "#9BBC0F",
    ),
    "endesga32": (
        "#BE4A2F", "#D77643", "#EAD4AA", "#E4A672",
        "#B86F50", "#733E39", "#3E2731", "#A22633",
        "#E43B44", "#F77622", "#FEAE34", "#FEE761",
        "#63C74D", "#3E8948", "#265C42", "#193C3E",
        "#124E89", "#0099DB", "#2CE8F5", "#FFFFFF",
        "#C0CBDC", "#8B9BB4", "#5A6988", "#3A4466",
        "#262B44", "#181425", "#FF0044", "#68386C",
        "#B55088", "#F6757A", "#E8B796", "#C28569",
    ),
}

HEX_RGB_LENGTH = 6


def parse_hex_color(hex_code: str) -> tuple[int, int, int]:
    """Parse '#RRGGBB' or 'RRGGBB' into an (R, G, B) byte tuple."""
    cleaned = hex_code.strip().lstrip("#")
    if len(cleaned) != HEX_RGB_LENGTH:
        raise ValueError(f"Invalid hex color '{hex_code}'; expected 6 hex digits")
    try:
        value = int(cleaned, 16)
    except ValueError as exc:
        raise ValueError(f"Invalid hex color '{hex_code}'") from exc
    return ((value >> 16) & 0xFF, (value >> 8) & 0xFF, value & 0xFF)


def get_preset_palette(name: str) -> list[tuple[int, int, int]]:
    """Return RGB tuples for a named retro palette preset."""
    key = name.strip().lower()
    if key not in PRESET_PALETTES:
        raise ValueError(f"Unknown palette preset '{name}'; available: {sorted(PRESET_PALETTES)}")
    return [parse_hex_color(code) for code in PRESET_PALETTES[key]]


def nearest_palette_color(
    rgb: tuple[int, int, int],
    palette: list[tuple[int, int, int]],
) -> tuple[int, int, int]:
    """Find the palette color with minimum squared Euclidean RGB distance."""
    if not palette:
        raise ValueError("palette must contain at least one color")
    r0, g0, b0 = rgb
    best_dist: int | None = None
    best_color = palette[0]
    for color in palette:
        dr = r0 - color[0]
        dg = g0 - color[1]
        db = b0 - color[2]
        dist = dr * dr + dg * dg + db * db
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_color = color
    return best_color


def map_rgb_bytes_to_palette(
    raw_rgb: bytes,
    palette: list[tuple[int, int, int]],
) -> bytes:
    """Quantize packed RGB bytes onto a fixed palette without dithering."""
    if len(raw_rgb) % 3 != 0:
        raise ValueError(f"RGB buffer length must be divisible by 3, got {len(raw_rgb)}")
    out = bytearray(len(raw_rgb))
    for offset in range(0, len(raw_rgb), 3):
        mapped = nearest_palette_color(
            (raw_rgb[offset], raw_rgb[offset + 1], raw_rgb[offset + 2]),
            palette,
        )
        out[offset : offset + 3] = mapped
    return bytes(out)


def quantize_pil_image(
    image: Any,
    *,
    num_colors: int = 0,
    preset_name: str = "none",
) -> Any:
    """Apply optional fixed-palette or median-cut quantization (without dithering)."""
    import numpy as np
    from PIL import Image

    rgb = image.convert("RGB")
    key = preset_name.strip().lower()
    if key != "none":
        palette = get_preset_palette(key)
        arr = np.asarray(rgb, dtype=np.uint8)
        pal_arr = np.asarray(palette, dtype=np.int32)
        flat = arr.reshape(-1, 1, 3).astype(np.int32)
        sq_dist = ((flat - pal_arr[None, :, :]) ** 2).sum(axis=2)
        nearest_idx = np.argmin(sq_dist, axis=1)
        mapped = pal_arr[nearest_idx].astype(np.uint8).reshape(arr.shape)
        return Image.fromarray(mapped, mode="RGB")

    if num_colors <= 0:
        return rgb
    if num_colors < 2 or num_colors > 256:
        raise ValueError(f"num_colors must be 0 or in [2, 256], got {num_colors}")
    quantized = rgb.quantize(
        colors=num_colors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    )
    return quantized.convert("RGB")


def tensor_to_pil_rgb(tensor: Any) -> Any:
    """Convert a (3, H, W) tensor in [-1, 1] into a PIL RGB image."""
    import numpy as np
    from PIL import Image

    clipped = tensor.detach().float().clamp(-1.0, 1.0)
    uint8_arr = ((clipped + 1.0) * 127.5).round().clamp(0, 255).byte().cpu().numpy()
    hwc = np.transpose(uint8_arr, (1, 2, 0))
    return Image.fromarray(hwc, mode="RGB")


def upscale_nearest(image: Any, *, scale: int) -> Any:
    """Upscale a PIL image strictly via nearest-neighbor to keep crisp pixel edges."""
    from PIL import Image

    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    if scale == 1:
        return image
    return image.resize((image.width * scale, image.height * scale), resample=Image.Resampling.NEAREST)
