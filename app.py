#!/usr/bin/env python3
"""Lightweight local Gradio Web UI for interactive 64x64 pixel-art generation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pixel_flow.inference import InferenceBundle, generate_pixel_images, load_inference_bundle
from pixel_flow.palette import PRESET_PALETTES, upscale_nearest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt or .safetensors")
    parser.add_argument("--config", type=Path, default=None, help="Optional TOML config override")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu")
    parser.add_argument("--port", type=int, default=7860, help="Local Gradio port")
    return parser.parse_args(argv)


def build_gradio_app(bundle: InferenceBundle) -> Any:
    """Construct the Gradio Blocks UI wired to a loaded InferenceBundle."""
    import gradio as gr

    with gr.Blocks(title="Pixel-Flow 64x64") as demo:
        gr.Markdown("# Pixel-Flow 64×64 RGB 像素生成工作室")
        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(
                    label="English Prompt",
                    value="a cute orange pixel art cat sitting on a wooden crate",
                    lines=2,
                )
                steps = gr.Slider(10, 60, value=30, step=1, label="Sampling Steps")
                cfg_scale = gr.Slider(1.0, 10.0, value=4.5, step=0.5, label="CFG Scale")
                sampler = gr.Radio(["euler", "heun"], value="euler", label="ODE Sampler")
                seed = gr.Number(value=-1, precision=0, label="Seed (-1 = Random)")
                palette_preset = gr.Dropdown(
                    choices=["none", *sorted(PRESET_PALETTES)],
                    value="none",
                    label="Preset Palette",
                )
                palette_colors = gr.Slider(
                    0,
                    64,
                    value=0,
                    step=1,
                    label="Median-Cut Colors (0 = Raw)",
                )
                run_btn = gr.Button("Generate", variant="primary")

            with gr.Column(scale=1):
                native_out = gr.Image(label="Native 64x64", type="pil")
                preview_out = gr.Image(label="Preview 8x (512x512 Nearest)", type="pil")

        def _on_generate(data: dict[Any, Any]) -> tuple[Any, Any]:
            seed_val = int(data[seed])
            native_img = generate_pixel_images(
                bundle,
                prompt=str(data[prompt]),
                num_images=1,
                steps=int(data[steps]),
                guidance_scale=float(data[cfg_scale]),
                sampler=str(data[sampler]),
                seed=None if seed_val < 0 else seed_val,
                palette_colors=int(data[palette_colors]),
                palette_preset=str(data[palette_preset]),
            )[0]
            return native_img, upscale_nearest(native_img, scale=8)

        run_btn.click(
            fn=_on_generate,
            inputs={prompt, steps, cfg_scale, sampler, seed, palette_colors, palette_preset},
            outputs=[native_out, preview_out],
        )
    return demo


def main(argv: list[str] | None = None) -> int:
    """Launch the local Gradio UI."""
    args = _parse_args(argv)
    bundle = load_inference_bundle(
        args.checkpoint,
        config_path=args.config,
        device=args.device,
    )
    demo = build_gradio_app(bundle)
    demo.launch(server_name="127.0.0.1", server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
