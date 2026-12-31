"""Unit tests for Rectified Flow mathematics and ODE integration."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pixel_flow.ema import compute_ema_decay
from pixel_flow.flow import (
    clamp_timestep,
    compute_edge_timestep_weight_scalar,
    integrate_euler_list,
    interpolate_flow_list,
    sigmoid_scalar,
    spatial_edge_l1_2d_list,
)

try:
    import torch
    from pixel_flow.flow import (
        combine_cfg_velocity,
        compute_flow_training_pair,
        compute_spatial_edge_l1_loss,
        predict_x1_from_velocity,
        sample_logit_normal_t,
    )

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class FlowMathTests(unittest.TestCase):
    def test_sigmoid_and_timestep_clamping(self) -> None:
        self.assertAlmostEqual(sigmoid_scalar(0.0), 0.5, places=12)
        self.assertGreater(sigmoid_scalar(100.0), 0.999)
        self.assertLess(sigmoid_scalar(-100.0), 0.001)
        self.assertEqual(clamp_timestep(0.0), 1e-5)
        self.assertEqual(clamp_timestep(1.0), 1.0 - 1e-5)

    def test_linear_flow_interpolation_and_euler_exactness(self) -> None:
        x0 = [-1.0, 0.5, 2.0]
        x1 = [0.75, -0.25, -1.0]
        xt_mid, v_target = interpolate_flow_list(x0, x1, t=0.5)
        for idx in range(len(x0)):
            self.assertAlmostEqual(xt_mid[idx], 0.5 * (x0[idx] + x1[idx]), places=12)
            self.assertAlmostEqual(v_target[idx], x1[idx] - x0[idx], places=12)

        # Integrating constant velocity v = x1 - x0 from t=0 to t=1 must recover x1 exactly.
        recovered = integrate_euler_list(x0, lambda _x, _t: v_target, steps=20)
        for idx in range(len(x1)):
            self.assertAlmostEqual(recovered[idx], x1[idx], places=10)

    def test_euler_converges_on_exponential_ode(self) -> None:
        # dx/dt = x with x(0) = 1.0 -> exact x(1) = e
        import math

        coarse = integrate_euler_list([1.0], lambda x, _t: [x[0]], steps=10)[0]
        fine = integrate_euler_list([1.0], lambda x, _t: [x[0]], steps=1000)[0]
        self.assertLess(abs(fine - math.e), abs(coarse - math.e))
        self.assertAlmostEqual(fine, math.e, places=2)

    def test_ema_decay_warmup_progression(self) -> None:
        self.assertEqual(compute_ema_decay(0.999, num_updates=0), 0.0)
        early = compute_ema_decay(0.999, num_updates=1)
        mid = compute_ema_decay(0.999, num_updates=100)
        late = compute_ema_decay(0.999, num_updates=20000)
        self.assertLess(early, mid)
        self.assertAlmostEqual(late, 0.999, places=9)

    def test_spatial_edge_l1_gate_and_blur_penalty(self) -> None:
        self.assertEqual(compute_edge_timestep_weight_scalar(0.25), 0.0)
        self.assertEqual(compute_edge_timestep_weight_scalar(0.10), 0.0)
        self.assertAlmostEqual(compute_edge_timestep_weight_scalar(1.0), 1.0, places=9)
        self.assertGreater(compute_edge_timestep_weight_scalar(0.8), compute_edge_timestep_weight_scalar(0.5))

        sharp = [
            [-1.0, -1.0, 1.0, 1.0],
            [-1.0, -1.0, 1.0, 1.0],
        ]
        blurred = [
            [-1.0, -0.3, 0.3, 1.0],
            [-1.0, -0.3, 0.3, 1.0],
        ]
        self.assertEqual(spatial_edge_l1_2d_list(sharp, sharp, t=0.9), 0.0)
        self.assertEqual(spatial_edge_l1_2d_list(blurred, sharp, t=0.2), 0.0)
        self.assertGreater(spatial_edge_l1_2d_list(blurred, sharp, t=0.9), 0.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in current environment")
    def test_torch_flow_primitives(self) -> None:
        t = sample_logit_normal_t(128, mean=0.0, std=1.0)
        self.assertEqual(tuple(t.shape), (128,))
        self.assertTrue(bool((t > 0.0).all() and (t < 1.0).all()))

        x0 = torch.zeros((2, 3, 4, 4))
        x1 = torch.ones((2, 3, 4, 4))
        xt, vt = compute_flow_training_pair(x0, x1, t=torch.tensor([0.25, 0.75]))
        self.assertAlmostEqual(float(xt[0].mean()), 0.25, places=6)
        self.assertAlmostEqual(float(xt[1].mean()), 0.75, places=6)
        self.assertAlmostEqual(float(vt.mean()), 1.0, places=6)

        x1_rec = predict_x1_from_velocity(xt, vt, t=torch.tensor([0.25, 0.75]))
        self.assertTrue(torch.allclose(x1_rec, x1, atol=1e-6))

        sharp_img = torch.zeros((2, 3, 4, 4))
        sharp_img[:, :, :, 2:] = 1.0
        blur_img = torch.zeros((2, 3, 4, 4))
        blur_img[:, :, :, 1] = 0.25
        blur_img[:, :, :, 2] = 0.75
        blur_img[:, :, :, 3] = 1.0
        self.assertAlmostEqual(
            float(compute_spatial_edge_l1_loss(sharp_img, sharp_img, t=torch.tensor([0.9, 0.9]))),
            0.0,
            places=6,
        )
        self.assertGreater(
            float(compute_spatial_edge_l1_loss(blur_img, sharp_img, t=torch.tensor([0.9, 0.9]))),
            0.0,
        )

        v_cfg = combine_cfg_velocity(torch.zeros(1), torch.ones(1), guidance_scale=4.0)
        self.assertAlmostEqual(float(v_cfg.item()), 4.0, places=6)


if __name__ == "__main__":
    unittest.main()
