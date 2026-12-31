#!/usr/bin/env python3
"""Download Chan-Y/pixelart-308k, downscale cleanly to 64x64 RGB, and write binary shards."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pixel_flow.config import DataConfig, load_config
from pixel_flow.dataset import (
    DatasetManifest,
    MANIFEST_FILENAME,
    MANIFEST_VERSION,
    RGB_CHANNELS,
    ShardWriter,
    write_manifest,
)
from pixel_flow.downscale import downscale_pil_image

DEFAULT_ESTIMATED_ROWS = 308765


@dataclass
class PrepStats:
    """Counters tracked during dataset conversion."""

    train_count: int = 0
    val_count: int = 0
    skipped_empty_caption: int = 0
    skipped_bad_image: int = 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "train_64_unet.toml",
        help="Path to TOML configuration file",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on valid samples (great for smoke tests)",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Stream Hugging Face dataset instead of caching full raw parquet locally",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="CLIP tokenization batch size",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing manifest and shards in data_dir",
    )
    return parser.parse_args(argv)


def _extract_caption(row: dict[str, Any]) -> str:
    for key in ("prompt", "caption", "text"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _resolve_val_target(data_cfg: DataConfig, *, max_samples: int | None) -> tuple[int, int]:
    total_est = max_samples if max_samples is not None else DEFAULT_ESTIMATED_ROWS
    if max_samples is not None and data_cfg.val_size >= max_samples:
        val_target = max(1, max_samples // 8) if max_samples >= 2 else 0
    else:
        val_target = data_cfg.val_size
    stride = max(1, total_est // val_target) if val_target > 0 else total_est + 1
    return val_target, stride


def _flush_pending_batch(
    pending_imgs: list[bytes],
    pending_texts: list[str],
    *,
    tokenizer: Any,
    max_token_length: int,
    writers: tuple[ShardWriter, ShardWriter],
    split_ctx: dict[str, Any],
) -> None:
    if not pending_imgs:
        return
    encoded = tokenizer(
        pending_texts,
        padding="max_length",
        truncation=True,
        max_length=max_token_length,
        return_attention_mask=False,
    )
    train_writer, val_writer = writers
    stats: PrepStats = split_ctx["stats"]
    val_prompts: list[str] = split_ctx["val_prompts"]

    for img_bytes, tok_row, text in zip(pending_imgs, encoded["input_ids"], pending_texts):
        idx = split_ctx["seen_valid"]
        split_ctx["seen_valid"] += 1
        use_val = stats.val_count < split_ctx["val_target"] and (idx % split_ctx["val_stride"] == 0)
        if use_val:
            val_writer.add_sample(img_bytes, tok_row)
            stats.val_count += 1
            if len(val_prompts) < 32:
                val_prompts.append(text)
        else:
            train_writer.add_sample(img_bytes, tok_row)
            stats.train_count += 1

    pending_imgs.clear()
    pending_texts.clear()


def _process_dataset_rows(
    dataset: Any,
    *,
    data_cfg: DataConfig,
    tokenizer: Any,
    args: argparse.Namespace,
) -> tuple[tuple[Any, ...], tuple[Any, ...], PrepStats, list[str]]:
    from tqdm import tqdm

    data_dir = Path(data_cfg.data_dir)
    train_writer = ShardWriter(
        data_dir,
        prefix="train",
        image_size=data_cfg.image_size,
        max_token_length=data_cfg.max_token_length,
        shard_size=data_cfg.shard_size,
    )
    val_writer = ShardWriter(
        data_dir,
        prefix="val",
        image_size=data_cfg.image_size,
        max_token_length=data_cfg.max_token_length,
        shard_size=max(data_cfg.shard_size, 1),
    )

    val_target, val_stride = _resolve_val_target(data_cfg, max_samples=args.max_samples)
    stats = PrepStats()
    val_prompts: list[str] = []
    split_ctx = {
        "stats": stats,
        "val_target": val_target,
        "val_stride": val_stride,
        "seen_valid": 0,
        "val_prompts": val_prompts,
    }
    pending_imgs: list[bytes] = []
    pending_texts: list[str] = []
    total_bar = args.max_samples if args.max_samples is not None else DEFAULT_ESTIMATED_ROWS

    for row in tqdm(dataset, total=total_bar, desc="Preparing 64x64 shards"):
        if args.max_samples is not None and (len(pending_imgs) + split_ctx["seen_valid"]) >= args.max_samples:
            break
        caption = _extract_caption(row)
        if not caption:
            stats.skipped_empty_caption += 1
            continue
        pil_img = row.get("image")
        if pil_img is None:
            stats.skipped_bad_image += 1
            continue
        arr64 = downscale_pil_image(
            pil_img,
            target_size=data_cfg.image_size,
            mode=data_cfg.downscale_mode,
        )
        pending_imgs.append(arr64.tobytes())
        pending_texts.append(caption)
        if len(pending_imgs) >= args.batch_size:
            _flush_pending_batch(
                pending_imgs,
                pending_texts,
                tokenizer=tokenizer,
                max_token_length=data_cfg.max_token_length,
                writers=(train_writer, val_writer),
                split_ctx=split_ctx,
            )

    _flush_pending_batch(
        pending_imgs,
        pending_texts,
        tokenizer=tokenizer,
        max_token_length=data_cfg.max_token_length,
        writers=(train_writer, val_writer),
        split_ctx=split_ctx,
    )
    return train_writer.close(), val_writer.close(), stats, val_prompts


def main(argv: list[str] | None = None) -> int:
    """Entry point for dataset downloading, 64x64 downscaling, and shard writing."""
    args = _parse_args(argv)
    cfg = load_config(args.config)
    data_dir = Path(cfg.data.data_dir)
    manifest_path = data_dir / MANIFEST_FILENAME
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Prepared dataset already exists at {manifest_path}. Pass --overwrite to rebuild."
        )

    from datasets import load_dataset
    from transformers import CLIPTokenizer

    start_time = time.monotonic()
    data_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = CLIPTokenizer.from_pretrained(cfg.data.clip_model_id)
    dataset = load_dataset(cfg.data.dataset_name, split="train", streaming=args.streaming)

    train_shards, val_shards, stats, val_prompts = _process_dataset_rows(
        dataset,
        data_cfg=cfg.data,
        tokenizer=tokenizer,
        args=args,
    )
    manifest = DatasetManifest(
        version=MANIFEST_VERSION,
        dataset_name=cfg.data.dataset_name,
        image_size=cfg.data.image_size,
        channels=RGB_CHANNELS,
        max_token_length=cfg.data.max_token_length,
        downscale_mode=cfg.data.downscale_mode,
        clip_model_id=cfg.data.clip_model_id,
        train_shards=train_shards,
        val_shards=val_shards,
    )
    write_manifest(data_dir, manifest)
    (data_dir / "val_prompts.json").write_text(json.dumps(val_prompts, indent=2), encoding="utf-8")

    elapsed = time.monotonic() - start_time
    print(
        f"Done in {elapsed:.1f}s -> train={stats.train_count} ({len(train_shards)} shards), "
        f"val={stats.val_count} ({len(val_shards)} shards), "
        f"skipped_caption={stats.skipped_empty_caption}, skipped_image={stats.skipped_bad_image}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
