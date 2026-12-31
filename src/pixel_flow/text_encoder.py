"""Frozen CLIP ViT-B/32 text encoder wrapper with null-prompt caching for CFG."""

from __future__ import annotations

from typing import Any


class FrozenCLIPTextEncoder:
    """Frozen CLIP text tower returning sequence (B, 77, 512) and pooled (B, 512) embeddings."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch32",
        *,
        device: Any = "cpu",
        dtype: Any = None,
    ) -> None:
        import torch
        from transformers import CLIPTextModel, CLIPTokenizer

        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype = dtype if dtype is not None else torch.float32
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id)
        self.model = CLIPTextModel.from_pretrained(model_id).to(device=self.device, dtype=self.dtype)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self._null_seq, self._null_pool = self.encode_prompts([""])

    def tokenize(self, prompts: list[str] | tuple[str, ...]) -> Any:
        """Tokenize text prompts into fixed-length CLIP token IDs of shape (B, max_length)."""
        encoded = self.tokenizer(
            list(prompts),
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        return encoded.input_ids

    def encode_tokens(self, input_ids: Any) -> tuple[Any, Any]:
        """Encode token IDs (B, L) without gradients into (last_hidden_state, pooler_output)."""
        import torch

        ids_on_device = input_ids.to(device=self.device, dtype=torch.long)
        with torch.no_grad():
            outputs = self.model(input_ids=ids_on_device)
        return outputs.last_hidden_state, outputs.pooler_output

    def encode_prompts(self, prompts: list[str] | tuple[str, ...]) -> tuple[Any, Any]:
        """Tokenize and encode string prompts into (seq_emb, pool_emb)."""
        if not prompts:
            raise ValueError("prompts must be non-empty")
        token_ids = self.tokenize(prompts)
        return self.encode_tokens(token_ids)

    def get_null_embeddings(self, batch_size: int) -> tuple[Any, Any]:
        """Return cached empty-prompt CLIP embeddings expanded to batch_size."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        return (
            self._null_seq.expand(batch_size, -1, -1),
            self._null_pool.expand(batch_size, -1),
        )

    def apply_cfg_dropout(
        self,
        text_seq: Any,
        text_pool: Any,
        *,
        dropout_prob: float,
        generator: Any = None,
    ) -> tuple[Any, Any]:
        """Randomly replace per-sample embeddings with cached empty-prompt embeddings."""
        import torch

        if dropout_prob <= 0.0:
            return text_seq, text_pool
        if dropout_prob >= 1.0:
            raise ValueError(f"dropout_prob must be < 1.0, got {dropout_prob}")

        batch_size = text_seq.shape[0]
        drop_mask = torch.rand((batch_size,), device=text_seq.device, generator=generator) < dropout_prob
        if not bool(drop_mask.any()):
            return text_seq, text_pool

        null_seq, null_pool = self.get_null_embeddings(batch_size)
        seq_out = torch.where(drop_mask.view(-1, 1, 1), null_seq, text_seq)
        pool_out = torch.where(drop_mask.view(-1, 1), null_pool, text_pool)
        return seq_out, pool_out
