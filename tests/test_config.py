"""Unit tests for TOML configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pixel_flow.config import config_to_dict, load_config


class ConfigTests(unittest.TestCase):
    def test_loads_shipped_configs(self) -> None:
        main_cfg = load_config(PROJECT_ROOT / "configs" / "train_64_unet.toml")
        self.assertEqual(main_cfg.data.image_size, 64)
        self.assertEqual(main_cfg.model.base_channels, 96)
        self.assertEqual(main_cfg.model.channel_mults, (1, 2, 3, 4))
        self.assertEqual(main_cfg.train.mixed_precision, "bf16")

        smoke_cfg = load_config(PROJECT_ROOT / "configs" / "smoke_test.toml")
        self.assertEqual(smoke_cfg.model.base_channels, 64)
        self.assertEqual(smoke_cfg.train.max_steps, 400)
        as_dict = config_to_dict(smoke_cfg)
        self.assertEqual(as_dict["data"]["downscale_mode"], "medoid")

        sharp_cfg = load_config(PROJECT_ROOT / "configs" / "finetune_64_sharp.toml")
        self.assertEqual(sharp_cfg.model.base_channels, 64)
        self.assertGreater(sharp_cfg.flow.edge_loss_weight, 0.0)
        self.assertEqual(sharp_cfg.train.output_dir, "checkpoints/unet_64_sharp")

        fast_cfg = load_config(PROJECT_ROOT / "configs" / "train_64_fast.toml")
        self.assertEqual(fast_cfg.model.base_channels, 64)
        self.assertEqual(fast_cfg.flow.edge_loss_weight, 0.0)

    def _assert_invalid_toml(self, tmp: str, *, idx: int, content: str) -> None:
        path = Path(tmp) / f"bad_{idx}.toml"
        path.write_text(content, encoding="utf-8")
        with self.subTest(case=idx):
            with self.assertRaises(ValueError):
                load_config(path)

    def test_rejects_unknown_sections_keys_and_invalid_constraints(self) -> None:
        bad_toml_cases = [
            '[bogus]\nfoo = 1\n',
            '[data]\nunknown_key = 123\n',
            '[data]\nimage_size = 64\n[model]\nimage_size = 32\n',
            '[model]\nbase_channels = 50\nnorm_groups = 32\n',
            '[data]\ndownscale_mode = "bicubic"\n',
            '[flow]\ncfg_dropout_prob = 1.0\n',
            '[flow]\nedge_loss_weight = -0.1\n',
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, content in enumerate(bad_toml_cases):
                self._assert_invalid_toml(tmp, idx=idx, content=content)

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_config("/nonexistent/path/does_not_exist.toml")


if __name__ == "__main__":
    unittest.main()
