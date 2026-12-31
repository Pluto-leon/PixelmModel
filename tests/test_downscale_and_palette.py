"""Unit tests for grid-aligned downscaling and palette quantization."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pixel_flow.downscale import downscale_rgb_bytes_python
from pixel_flow.palette import (
    get_preset_palette,
    map_rgb_bytes_to_palette,
    nearest_palette_color,
    parse_hex_color,
)


def _paint_block(
    buf: bytearray,
    color: tuple[int, int, int],
    *,
    origin_y: int,
    origin_x: int,
    stride: int,
    src_w: int,
) -> None:
    for dy in range(stride):
        for dx in range(stride):
            py = origin_y + dy
            px = origin_x + dx
            offset = (py * src_w + px) * 3
            buf[offset : offset + 3] = color


def _make_grid_image(
    block_colors: list[list[tuple[int, int, int]]],
    *,
    stride: int,
) -> bytes:
    """Build a synthetic pixel-art RGB image made of exact stride x stride blocks."""
    out_h = len(block_colors)
    out_w = len(block_colors[0])
    src_h = out_h * stride
    src_w = out_w * stride
    buf = bytearray(src_h * src_w * 3)
    for by in range(out_h):
        for bx in range(out_w):
            _paint_block(
                buf,
                block_colors[by][bx],
                origin_y=by * stride,
                origin_x=bx * stride,
                stride=stride,
                src_w=src_w,
            )
    return bytes(buf)


class DownscaleAndPaletteTests(unittest.TestCase):
    def test_preserves_exact_blocks_across_all_modes(self) -> None:
        blocks = [
            [(255, 0, 0), (0, 255, 0)],
            [(0, 0, 255), (255, 255, 0)],
        ]
        src = _make_grid_image(blocks, stride=4)
        expected = bytes(c for row in blocks for rgb in row for c in rgb)
        for mode in ("medoid", "center", "nearest", "box"):
            with self.subTest(mode=mode):
                actual = downscale_rgb_bytes_python(src, 8, 8, target_size=2, mode=mode)
                self.assertEqual(actual, expected)

    def test_medoid_rejects_single_pixel_noise_without_blending(self) -> None:
        red = (255, 0, 0)
        cyan = (0, 255, 255)
        src = bytearray(_make_grid_image([[red]], stride=4))
        # Corrupt the top-left pixel (0, 0) of the 4x4 block with cyan noise.
        src[0:3] = cyan
        medoid_out = downscale_rgb_bytes_python(bytes(src), 4, 4, target_size=1, mode="medoid")
        box_out = downscale_rgb_bytes_python(bytes(src), 4, 4, target_size=1, mode="box")
        nearest_out = downscale_rgb_bytes_python(bytes(src), 4, 4, target_size=1, mode="nearest")

        self.assertEqual(tuple(medoid_out), red)
        self.assertEqual(tuple(nearest_out), cyan)
        self.assertNotEqual(tuple(box_out), red)

    def test_medoid_exact_tie_picks_true_palette_color(self) -> None:
        black = (0, 0, 0)
        white = (255, 255, 255)
        # 8 black pixels (top 2 rows) and 8 white pixels (bottom 2 rows).
        buf = bytearray(4 * 4 * 3)
        for idx in range(8, 16):
            buf[idx * 3 : idx * 3 + 3] = white
        out = downscale_rgb_bytes_python(bytes(buf), 4, 4, target_size=1, mode="medoid")
        self.assertIn(tuple(out), {black, white})

    def test_invalid_downscale_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            downscale_rgb_bytes_python(bytes(8 * 4 * 3), 8, 4, target_size=2, mode="medoid")
        with self.assertRaises(ValueError):
            downscale_rgb_bytes_python(bytes(6 * 6 * 3), 6, 6, target_size=4, mode="medoid")
        with self.assertRaises(ValueError):
            downscale_rgb_bytes_python(bytes(4 * 4 * 3), 4, 4, target_size=1, mode="bilinear")

    def test_palette_parsing_and_nearest_color_mapping(self) -> None:
        self.assertEqual(parse_hex_color("#FF004D"), (255, 0, 77))
        gameboy = get_preset_palette("gameboy")
        self.assertEqual(len(gameboy), 4)
        self.assertEqual(nearest_palette_color((14, 55, 16), gameboy), (15, 56, 15))
        mapped = map_rgb_bytes_to_palette(bytes([14, 55, 16, 160, 190, 20]), gameboy)
        self.assertEqual(mapped, bytes([15, 56, 15, 155, 188, 15]))

        with self.assertRaises(ValueError):
            parse_hex_color("ZZZZZZ")
        with self.assertRaises(ValueError):
            get_preset_palette("unknown_pal")


if __name__ == "__main__":
    unittest.main()
