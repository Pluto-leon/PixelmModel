"""Unit tests for binary dataset shard packing, indexing, and corruption detection."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pixel_flow.dataset import (
    DatasetManifest,
    MANIFEST_VERSION,
    RGB_CHANNELS,
    ShardIndex,
    ShardWriter,
    validate_manifest_and_shards,
    write_manifest,
)


class DatasetShardTests(unittest.TestCase):
    def test_multi_shard_write_read_and_validation(self) -> None:
        img_size = 4
        tok_len = 5
        stride = img_size * img_size * RGB_CHANNELS

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_writer = ShardWriter(
                root,
                prefix="train",
                image_size=img_size,
                max_token_length=tok_len,
                shard_size=3,
            )
            val_writer = ShardWriter(
                root,
                prefix="val",
                image_size=img_size,
                max_token_length=tok_len,
                shard_size=3,
            )

            expected_samples: list[tuple[bytes, tuple[int, ...]]] = []
            for idx in range(7):
                img = bytes([(idx * 31) % 256] * stride)
                toks = (49406, idx + 10, idx + 20, 49407, 49407)
                train_writer.add_sample(img, toks)
                expected_samples.append((img, toks))

            val_img = bytes([99] * stride)
            val_toks = (49406, 500, 49407, 49407, 49407)
            val_writer.add_sample(val_img, val_toks)

            train_shards = train_writer.close()
            val_shards = val_writer.close()
            self.assertEqual([s.count for s in train_shards], [3, 3, 1])
            self.assertEqual([s.count for s in val_shards], [1])

            manifest = DatasetManifest(
                version=MANIFEST_VERSION,
                dataset_name="synthetic",
                image_size=img_size,
                channels=RGB_CHANNELS,
                max_token_length=tok_len,
                downscale_mode="medoid",
                clip_model_id="openai/clip-vit-base-patch32",
                train_shards=train_shards,
                val_shards=val_shards,
            )
            write_manifest(root, manifest)
            validate_manifest_and_shards(root)

            train_index = ShardIndex(root, split="train")
            self.assertEqual(train_index.total_samples, 7)
            for idx, (exp_img, exp_toks) in enumerate(expected_samples):
                got_img, got_toks = train_index.read_raw_sample(idx)
                self.assertEqual(got_img, exp_img)
                self.assertEqual(got_toks, exp_toks)

            val_index = ShardIndex(root, split="val")
            self.assertEqual(val_index.read_raw_sample(0), (val_img, val_toks))

            # Truncate first shard to confirm corruption fails loudly.
            corrupt_path = root / train_shards[0].images_file
            corrupt_path.write_bytes(corrupt_path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                validate_manifest_and_shards(root)

    def test_rejects_out_of_range_uint16_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            writer = ShardWriter(tmp, prefix="train", image_size=2, max_token_length=2, shard_size=2)
            with self.assertRaises(ValueError):
                writer.add_sample(bytes(2 * 2 * 3), [1, 70000])


if __name__ == "__main__":
    unittest.main()
