"""View handle for a paged KV cache layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from model.attention import PagedAttentionUnsupported, SparseBlockSelection

if TYPE_CHECKING:
    from inference.kv_cache.paged import PagedKVCache


@dataclass
class PagedKVLayerView:
    _paged_kv_view = True

    cache: PagedKVCache
    layer_index: int
    sequence_ids: tuple[int, ...]
    history_lengths: tuple[int, ...]
    window: int | None = None
    top_k: int | None = None

    def position_ids(
        self,
        sequence_length: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        lengths = torch.as_tensor(self.history_lengths, device=device, dtype=dtype)
        offsets = torch.arange(sequence_length, device=device, dtype=dtype)
        return lengths.view(-1, 1) + offsets.view(1, -1)

    def attend(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        scale: float,
        window: int | None = None,
        recency_rates: torch.Tensor | None = None,
        sparse: SparseBlockSelection | None = None,
    ) -> torch.Tensor:
        if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
            raise ValueError("paged attention expects rank-4 [rows, heads, tokens, dim] tensors")
        rows, _, query_length, _ = query.shape
        if key.shape != value.shape or key.size(0) != rows or key.size(2) != query_length:
            raise ValueError("paged attention expects matching query and new key/value shapes")
        if self.cache.latent_width is not None:
            raise PagedAttentionUnsupported("paged attention views cannot write latent (MLA) pages")
        output = self.cache.paged_attention_batch(
            query,
            self.sequence_ids,
            self.layer_index,
            history_ends=self.history_lengths,
            scale=scale,
            window=self.window if window is None else window,
            suffix_key=key,
            suffix_value=value,
            top_k=self.top_k,
            recency_rates=recency_rates,
            sparse=sparse,
        )
        advance = self.layer_index == 0
        self.cache.append_batch(self.sequence_ids, self.layer_index, key, value, advance=advance)
        return output
