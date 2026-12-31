"""Sharded binary dataset storage and memmap-backed PyTorch Dataset for Pixel-Flow."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import struct
from typing import Any

RGB_CHANNELS = 3
MANIFEST_FILENAME = "manifest.json"
MANIFEST_VERSION = 1


@dataclass(frozen=True, kw_only=True)
class ShardInfo:
    """Metadata describing one paired image/token binary shard."""

    shard_id: int
    count: int
    images_file: str
    tokens_file: str


@dataclass(frozen=True, kw_only=True)
class DatasetManifest:
    """Top-level manifest for preprocessed 64x64 RGB images and CLIP token IDs."""

    version: int
    dataset_name: str
    image_size: int
    channels: int
    max_token_length: int
    downscale_mode: str
    clip_model_id: str
    train_shards: tuple[ShardInfo, ...]
    val_shards: tuple[ShardInfo, ...]

    @property
    def image_byte_stride(self) -> int:
        return self.image_size * self.image_size * self.channels

    @property
    def token_byte_stride(self) -> int:
        return self.max_token_length * 2


def _write_atomic_bytes(target_path: Path, payload: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    tmp_path.write_bytes(payload)
    tmp_path.replace(target_path)


def encode_token_row(token_ids: list[int] | tuple[int, ...], *, max_length: int) -> bytes:
    """Pack a fixed-length sequence of token IDs into unsigned 16-bit little-endian bytes."""
    if len(token_ids) != max_length:
        raise ValueError(f"Expected {max_length} tokens, got {len(token_ids)}")
    for token in token_ids:
        if token < 0 or token > 0xFFFF:
            raise ValueError(f"Token ID {token} out of uint16 range [0, 65535]")
    return struct.pack(f"<{max_length}H", *token_ids)


def decode_token_row(raw_bytes: bytes, *, max_length: int) -> tuple[int, ...]:
    """Unpack one uint16 token row from raw little-endian bytes."""
    expected = max_length * 2
    if len(raw_bytes) != expected:
        raise ValueError(f"Expected {expected} token bytes, got {len(raw_bytes)}")
    return struct.unpack(f"<{max_length}H", raw_bytes)


class ShardWriter:
    """Buffered atomic binary shard writer for images (uint8) and token IDs (uint16)."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        prefix: str,
        image_size: int = 64,
        max_token_length: int = 77,
        shard_size: int = 10000,
    ) -> None:
        if shard_size <= 0:
            raise ValueError(f"shard_size must be positive, got {shard_size}")
        self.output_dir = Path(output_dir)
        self.prefix = prefix
        self.image_size = image_size
        self.max_token_length = max_token_length
        self.shard_size = shard_size
        self._image_bytes_per_row = image_size * image_size * RGB_CHANNELS
        self._img_buf = bytearray()
        self._tok_buf = bytearray()
        self._buf_count = 0
        self.shards: list[ShardInfo] = []

    def add_sample(self, image_rgb_bytes: bytes, token_ids: list[int] | tuple[int, ...]) -> None:
        """Append one validated RGB sample and token row, flushing full shards automatically."""
        if len(image_rgb_bytes) != self._image_bytes_per_row:
            raise ValueError(
                f"Expected {self._image_bytes_per_row} image bytes, got {len(image_rgb_bytes)}"
            )
        encoded_tokens = encode_token_row(token_ids, max_length=self.max_token_length)
        self._img_buf.extend(image_rgb_bytes)
        self._tok_buf.extend(encoded_tokens)
        self._buf_count += 1
        if self._buf_count >= self.shard_size:
            self.flush()

    def flush(self) -> ShardInfo | None:
        """Write buffered samples atomically as one paired shard and clear buffers."""
        if self._buf_count == 0:
            return None
        shard_id = len(self.shards)
        images_file = f"{self.prefix}_images_{shard_id:05d}.bin"
        tokens_file = f"{self.prefix}_tokens_{shard_id:05d}.bin"
        _write_atomic_bytes(self.output_dir / images_file, bytes(self._img_buf))
        _write_atomic_bytes(self.output_dir / tokens_file, bytes(self._tok_buf))
        info = ShardInfo(
            shard_id=shard_id,
            count=self._buf_count,
            images_file=images_file,
            tokens_file=tokens_file,
        )
        self.shards.append(info)
        self._img_buf.clear()
        self._tok_buf.clear()
        self._buf_count = 0
        return info

    def close(self) -> tuple[ShardInfo, ...]:
        """Flush any remaining buffered samples and return all finalized shard descriptors."""
        self.flush()
        return tuple(self.shards)


def write_manifest(data_dir: str | Path, manifest: DatasetManifest) -> Path:
    """Serialize DatasetManifest atomically as manifest.json."""
    target = Path(data_dir) / MANIFEST_FILENAME
    payload = json.dumps(asdict(manifest), indent=2).encode("utf-8")
    _write_atomic_bytes(target, payload)
    return target


def _parse_shard_list(items: Any) -> tuple[ShardInfo, ...]:
    if not isinstance(items, list):
        raise ValueError("Shard list in manifest must be a JSON array")
    return tuple(ShardInfo(**item) for item in items)


def load_manifest(data_dir: str | Path) -> DatasetManifest:
    """Load and parse manifest.json from a prepared dataset directory."""
    manifest_path = Path(data_dir) / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if raw.get("version") != MANIFEST_VERSION:
        raise ValueError(f"Unsupported manifest version: {raw.get('version')}")
    return DatasetManifest(
        version=int(raw["version"]),
        dataset_name=str(raw["dataset_name"]),
        image_size=int(raw["image_size"]),
        channels=int(raw["channels"]),
        max_token_length=int(raw["max_token_length"]),
        downscale_mode=str(raw["downscale_mode"]),
        clip_model_id=str(raw["clip_model_id"]),
        train_shards=_parse_shard_list(raw["train_shards"]),
        val_shards=_parse_shard_list(raw["val_shards"]),
    )


def validate_manifest_and_shards(data_dir: str | Path) -> DatasetManifest:
    """Verify every binary shard exists and matches its declared row count."""
    root = Path(data_dir)
    manifest = load_manifest(root)
    if manifest.channels != RGB_CHANNELS:
        raise ValueError(f"Expected {RGB_CHANNELS} channels, got {manifest.channels}")
    for shard in (*manifest.train_shards, *manifest.val_shards):
        _validate_single_shard(root, shard=shard, manifest=manifest)
    return manifest


def _validate_single_shard(root: Path, *, shard: ShardInfo, manifest: DatasetManifest) -> None:
    if shard.count <= 0:
        raise ValueError(f"Shard {shard.images_file} has non-positive count {shard.count}")
    img_path = root / shard.images_file
    tok_path = root / shard.tokens_file
    if not img_path.is_file() or not tok_path.is_file():
        raise FileNotFoundError(f"Missing shard pair: {img_path} / {tok_path}")
    expected_img_bytes = shard.count * manifest.image_byte_stride
    expected_tok_bytes = shard.count * manifest.token_byte_stride
    actual_img_bytes = img_path.stat().st_size
    actual_tok_bytes = tok_path.stat().st_size
    if actual_img_bytes != expected_img_bytes:
        raise ValueError(
            f"Corrupted image shard {img_path}: expected {expected_img_bytes} bytes, got {actual_img_bytes}"
        )
    if actual_tok_bytes != expected_tok_bytes:
        raise ValueError(
            f"Corrupted token shard {tok_path}: expected {expected_tok_bytes} bytes, got {actual_tok_bytes}"
        )


class ShardIndex:
    """Pure-Python random-access index over sharded binary dataset files."""

    def __init__(self, data_dir: str | Path, *, split: str = "train") -> None:
        if split not in {"train", "val"}:
            raise ValueError(f"split must be 'train' or 'val', got '{split}'")
        self.root = Path(data_dir)
        self.manifest = validate_manifest_and_shards(self.root)
        self.shards = self.manifest.train_shards if split == "train" else self.manifest.val_shards
        self._offsets: list[int] = []
        total = 0
        for shard in self.shards:
            total += shard.count
            self._offsets.append(total)
        self.total_samples = total

    def locate(self, index: int) -> tuple[int, int]:
        """Map global sample index to (shard_idx, local_row_idx)."""
        if index < 0 or index >= self.total_samples:
            raise IndexError(f"Sample index {index} out of bounds for size {self.total_samples}")
        lo = 0
        hi = len(self._offsets) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if index < self._offsets[mid]:
                hi = mid
            else:
                lo = mid + 1
        prev_end = self._offsets[lo - 1] if lo > 0 else 0
        return lo, index - prev_end

    def read_raw_sample(self, index: int) -> tuple[bytes, tuple[int, ...]]:
        """Read one (rgb_bytes, token_ids) pair directly from binary shards."""
        shard_idx, local_idx = self.locate(index)
        shard = self.shards[shard_idx]
        img_stride = self.manifest.image_byte_stride
        tok_stride = self.manifest.token_byte_stride
        with (self.root / shard.images_file).open("rb") as img_f:
            img_f.seek(local_idx * img_stride)
            img_bytes = img_f.read(img_stride)
        with (self.root / shard.tokens_file).open("rb") as tok_f:
            tok_f.seek(local_idx * tok_stride)
            tok_bytes = tok_f.read(tok_stride)
        return img_bytes, decode_token_row(tok_bytes, max_length=self.manifest.max_token_length)


class PixelFlowDataset:
    """Memmap-backed PyTorch Dataset with lazy per-worker file handles."""

    def __init__(self, data_dir: str | Path, *, split: str = "train") -> None:
        self.index = ShardIndex(data_dir, split=split)
        self.manifest = self.index.manifest
        self._memmaps: dict[int, tuple[Any, Any]] = {}

    def __len__(self) -> int:
        return self.index.total_samples

    def _open_shard_memmap(self, shard_idx: int) -> tuple[Any, Any]:
        import numpy as np

        cached = self._memmaps.get(shard_idx)
        if cached is not None:
            return cached
        shard = self.index.shards[shard_idx]
        sz = self.manifest.image_size
        tok_len = self.manifest.max_token_length
        img_mm = np.memmap(
            self.index.root / shard.images_file,
            dtype=np.uint8,
            mode="r",
            shape=(shard.count, sz, sz, RGB_CHANNELS),
        )
        tok_mm = np.memmap(
            self.index.root / shard.tokens_file,
            dtype="<u2",
            mode="r",
            shape=(shard.count, tok_len),
        )
        self._memmaps[shard_idx] = (img_mm, tok_mm)
        return img_mm, tok_mm

    def __getitem__(self, idx: int) -> tuple[Any, Any]:
        import numpy as np
        import torch

        shard_idx, local_idx = self.index.locate(idx)
        img_mm, tok_mm = self._open_shard_memmap(shard_idx)
        img_hwc = np.array(img_mm[local_idx], copy=True)
        tok_u16 = np.array(tok_mm[local_idx], copy=True)
        img_chw = torch.from_numpy(img_hwc).permute(2, 0, 1).contiguous()
        tok_i64 = torch.from_numpy(tok_u16.astype(np.int64))
        return img_chw, tok_i64
