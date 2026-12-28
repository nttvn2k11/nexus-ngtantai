"""Common types, paged KV cache protocol and causal mask for attention."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeGuard, runtime_checkable

import torch

CacheEntry = tuple[torch.Tensor, torch.Tensor]

_RECENCY_QUERY_TILE = 512

_NORM_EPS = 1e-6

_LOCAL_ATTENTION_TILE = 2048

_LINEAR_ATTENTION_CHUNK_SIZE = 256


def _rope_inverse_frequencies(head_dimension: int, theta: float) -> torch.Tensor:
    """Inverse frequencies of RoPE dimension pairs, one value per pair.

    Rotation runs on half pairs (``rotate_half``, same convention as Llama RoPE):
    dimension ``i`` rotates with dimension ``i + head_dimension / 2``, so only
    half the frequencies are needed.
    """

    exponent = torch.arange(0, head_dimension, 2, dtype=torch.float32) / head_dimension
    return 1.0 / theta**exponent


class PagedAttentionUnsupported(NotImplementedError):
    """A paged cache cannot serve this attention variant without a dense copy.

    Raised instead of silently falling back to a dense ``torch.cat`` history, so an
    unsupported configuration fails loudly at the call site that requested paged
    computation instead of silently losing the memory bound it was chosen for.
    """


@dataclass(frozen=True)
class SparseBlockSelection:
    """Block selection provided by the model for block-sparse paged attention.

    A paged cache cannot access model weights, so the class owning the block
    indexer passes a selector to the cache instead. ``select`` receives a query
    tile of one row ``[1, heads, queries, head_dim]``, the per-block mean keys of
    history it can read ``[1, kv_heads, blocks, head_dim]`` and each query
    position on the key axis ``[1, queries]``, then returns block ids
    ``[1, queries, selected]`` that row reads. This is exactly the selection the
    dense path uses, so a sparse paged decode selects exactly the blocks a dense
    decode with the same history would select.
    """

    block_size: int
    select: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    accepts_first_position: bool = False


@runtime_checkable
class PagedKVView(Protocol):
    """Structural view of a paged KV cache layer handle.

    A view replaces the dense cache entry ``(key, value)`` in
    ``past_key_value``: it owns the write path into the paged cache and serves
    attention one page at a time, so a layer never materializes a dense copy of
    sequence history. :class:`inference.kv_cache.PagedKVLayerView` is the main
    implementation.
    """

    def history_lengths(self) -> Sequence[int]:
        """Number of cached tokens per batch row, captured before the model call."""
        ...

    def position_ids(
        self,
        sequence_length: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Position of each row for a new chunk of length ``sequence_length``."""
        ...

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
        """Run attention of ``query`` over cached pages plus new ``key``/``value``.

        ``recency_rates`` carries the per-query-head decay rate of the log-distance
        prior. The view knows the absolute position of every cached token, so it
        folds the prior into its own online softmax one page at a time instead of
        receiving a precomputed dense bias.

        ``sparse`` selects, per query, which cached blocks are read. With a
        selector, the view pools cached keys per block, asks the model which
        blocks to read, and only streams those pages, so block-sparse attention
        keeps the paged memory bound instead of discarding the selection.
        """
        ...


def is_paged_kv_view(value: object) -> TypeGuard[PagedKVView]:
    """Whether ``past_key_value`` is a paged cache view instead of a dense pair."""

    if value is None or isinstance(value, (tuple, list)):
        return False
    if getattr(value, "_paged_kv_view", False):
        return True
    return isinstance(value, PagedKVView)


_CAUSAL_MASK_CACHE: OrderedDict[tuple[int, int, int, torch.device], torch.Tensor] = OrderedDict()
_CAUSAL_MASK_CACHE_ENTRIES = 8
_CAUSAL_MASK_CACHE_MAX_ELEMENTS = 1 << 24
_CAUSAL_MASK_CACHE_LOCK = threading.Lock()


def _causal_keep(
    query_length: int,
    key_length: int,
    query_offset: int,
    device: torch.device,
) -> torch.Tensor:
    """Boolean keep mask of causal positions (True = participates), cached by shape and device.

    Callers only read this mask (they negate it or combine it into a new
    tensor), so sharing a cached instance across layers is safe.
    """

    numel = query_length * key_length
    cache_key = (query_length, key_length, query_offset, device)
    if numel <= _CAUSAL_MASK_CACHE_MAX_ELEMENTS:
        with _CAUSAL_MASK_CACHE_LOCK:
            cached = _CAUSAL_MASK_CACHE.get(cache_key)
            if cached is not None:
                _CAUSAL_MASK_CACHE.move_to_end(cache_key)
                return cached
    query_positions = torch.arange(query_length, device=device) + query_offset
    key_positions = torch.arange(key_length, device=device)
    keep = key_positions[None, :] <= query_positions[:, None]
    keep = keep.view(1, 1, query_length, key_length)
    if numel <= _CAUSAL_MASK_CACHE_MAX_ELEMENTS:
        with _CAUSAL_MASK_CACHE_LOCK:
            _CAUSAL_MASK_CACHE[cache_key] = keep
            while len(_CAUSAL_MASK_CACHE) > _CAUSAL_MASK_CACHE_ENTRIES:
                _CAUSAL_MASK_CACHE.popitem(last=False)
    return keep


_CAUSAL_FUTURE_CACHE: OrderedDict[tuple[int, int, int, torch.device], torch.Tensor] = OrderedDict()


def _causal_future(
    query_length: int,
    key_length: int,
    query_offset: int,
    device: torch.device,
) -> torch.Tensor:
    """Future mask (True = future, needs masking), cached by shape.

    The hot path caches the keep form, so this function negates it; the result
    is memoized in a small separate cache so callers needing the future form
    (tests and the manual-attention fallback) don't allocate on every call.
    """

    cache_key = (query_length, key_length, query_offset, device)
    with _CAUSAL_MASK_CACHE_LOCK:
        cached = _CAUSAL_FUTURE_CACHE.get(cache_key)
        if cached is not None:
            _CAUSAL_FUTURE_CACHE.move_to_end(cache_key)
            return cached
    keep = _causal_keep(query_length, key_length, query_offset, device)
    future = ~keep
    if query_length * key_length <= _CAUSAL_MASK_CACHE_MAX_ELEMENTS:
        with _CAUSAL_MASK_CACHE_LOCK:
            _CAUSAL_FUTURE_CACHE[cache_key] = future
            while len(_CAUSAL_FUTURE_CACHE) > _CAUSAL_MASK_CACHE_ENTRIES:
                _CAUSAL_FUTURE_CACHE.popitem(last=False)
    return future
