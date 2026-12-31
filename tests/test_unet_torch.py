"""PyTorch integration tests for PixelFlowUNet, EMA, and Rectified Flow sampling."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
    import torch.nn.functional as F
    from pixel_flow.config import ModelConfig
    from pixel_flow.ema import ExponentialMovingAverage
    from pixel_flow.flow import sample_rectified_flow
    from pixel_flow.palette import tensor_to_pil_rgb, upscale_nearest
    from pixel_flow.unet import PixelFlowUNet, count_trainable_parameters

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in current environment")
class UNetTorchTests(unittest.TestCase):
    def _small_config(self) -> ModelConfig:
        return ModelConfig(
            image_size=64,
            in_channels=3,
            base_channels=32,
            channel_mults=(1, 2, 2, 4),
            num_res_blocks=1,
            attention_resolutions=(16, 8),
            num_heads=4,
            context_dim=64,
            norm_groups=32,
            dropout=0.0,
        )

    def test_forward_backward_and_ema_swap(self) -> None:
        cfg = self._small_config()
        model = PixelFlowUNet(cfg)
        self.assertGreater(count_trainable_parameters(model), 0)

        ema = ExponentialMovingAverage(model, decay=0.5)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

        x = torch.randn(2, 3, 64, 64)
        t = torch.tensor([0.2, 0.8])
        text_seq = torch.randn(2, 77, cfg.context_dim)
        text_pool = torch.randn(2, cfg.context_dim)
        target = torch.ones_like(x)

        for _ in range(2):
            optimizer.zero_grad()
            pred = model(x, t, text_seq=text_seq, text_pool=text_pool)
            self.assertEqual(tuple(pred.shape), (2, 3, 64, 64))
            loss = F.mse_loss(pred, target)
            loss.backward()
            optimizer.step()
            ema.update(model)

        orig_first = next(model.parameters()).detach().clone()
        with ema.apply(model):
            ema_first = next(model.parameters()).detach().clone()
            self.assertFalse(torch.equal(orig_first, ema_first))
        restored_first = next(model.parameters()).detach().clone()
        self.assertTrue(torch.equal(orig_first, restored_first))

    def test_cfg_euler_and_heun_sampling_shapes(self) -> None:
        cfg = self._small_config()
        model = PixelFlowUNet(cfg)
        model.eval()
        noise = torch.randn(2, 3, 64, 64)
        cond_seq = torch.randn(1, 77, cfg.context_dim)
        cond_pool = torch.randn(1, cfg.context_dim)
        uncond_seq = torch.zeros(1, 77, cfg.context_dim)
        uncond_pool = torch.zeros(1, cfg.context_dim)

        for sampler in ("euler", "heun"):
            out = sample_rectified_flow(
                model,
                noise,
                cond_seq=cond_seq,
                cond_pool=cond_pool,
                uncond_seq=uncond_seq,
                uncond_pool=uncond_pool,
                steps=3,
                guidance_scale=3.0,
                sampler=sampler,
            )
            self.assertEqual(tuple(out.shape), (2, 3, 64, 64))
            self.assertTrue(bool(torch.isfinite(out).all()))
            self.assertGreaterEqual(float(out.min()), -1.0)
            self.assertLessEqual(float(out.max()), 1.0)

    def test_tensor_to_pil_rgb_converts_endpoints_and_upscales(self) -> None:
        tensor = torch.zeros((3, 2, 2), dtype=torch.bfloat16)
        tensor[:, 0, 0] = -1.0
        tensor[:, 0, 1] = 1.0
        pil_img = tensor_to_pil_rgb(tensor)
        self.assertEqual(pil_img.size, (2, 2))
        self.assertEqual(pil_img.getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(pil_img.getpixel((1, 0)), (255, 255, 255))
        self.assertEqual(upscale_nearest(pil_img, scale=4).size, (8, 8))


if __name__ == "__main__":
    unittest.main()
