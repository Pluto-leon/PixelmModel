#!/usr/bin/env python3
"""Generate 64x64 pixel art PNGs from a text prompt using a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pixel_flow.downscale import save_pixel_png
from pixel_flow.inference import generate_pixel_images, load_inference_bundle
from pixel_flow.palette import PRESET_PALETTES, upscale_nearest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt or .safetensors")
    parser.add_argument("--config", type=Path, default=None, help="Optional TOML config override")
    parser.add_argument("--prompt", type=str, required=True, help="English pixel art prompt")
    parser.add_argument("--num-images", type=int, default=4, help="Number of images to sample")
    parser.add_argument("--steps", type=int, default=30, help="ODE integration steps")
    parser.add_argument("--cfg", type=float, default=4.5, help="Classifier-Free Guidance scale")
    parser.add_argument("--sampler", choices=("euler", "heun"), default="euler")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--palette-colors", type=int, default=0, help="Median-cut color cap (0=raw)")
    parser.add_argument(
        "--palette-preset",
        choices=("none", *sorted(PRESET_PALETTES)),
        default="none",
        help="Optional fixed retro palette quantization",
    )
    parser.add_argument("--scale", type=int, default=8, help="Preview nearest-neighbor upscale factor")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load checkpoint, sample 64x64 images, and write native + upscaled PNG outputs."""
    import numpy as np

    args = _parse_args(argv)
    bundle = load_inference_bundle(
        args.checkpoint,
        config_path=args.config,
        device=args.device,
    )
    images = generate_pixel_images(
        bundle,
        prompt=args.prompt,
        num_images=args.num_images,
        steps=args.steps,
        guidance_scale=args.cfg,
        sampler=args.sampler,
        seed=args.seed,
        palette_colors=args.palette_colors,
        palette_preset=args.palette_preset,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for idx, pil_img in enumerate(images):
        native_path = args.output_dir / f"sample_{idx:02d}_64x64.png"
        save_pixel_png(np.asarray(pil_img, dtype=np.uint8), native_path, scale=1)
        if args.scale > 1:
            preview_path = args.output_dir / f"sample_{idx:02d}_x{args.scale}.png"
            upscale_nearest(pil_img, scale=args.scale).save(preview_path)
            print(f"Saved {native_path} and {preview_path}")
        else:
            print(f"Saved {native_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
