"""Constants, data types, and aliases shared by paged KV cache."""

from __future__ import annotations

from collections.abc import Callable

import torch

LatentProjector = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
"""Reconstructs key and value per head from a stored latent KV page.

The first argument is compressed latent ``[rows, block, latent_width]`` and
the second is key rotary ``[rows, block, decoupled_width]``; both outputs are
``[rows, kv_heads, block, head_dimension]``.
"""

PagedKVChunk = tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]
"""A ``(key, value, keep, recency)`` tuple of one page for paged attention.

Key and value are ``[rows, kv_heads, tokens, head_dimension]`` in float32,
optional mask is ``[rows, 1, queries, tokens]`` broadcast across heads, and
optional decay term is ``log1p(query_position - key_position)`` as
``[rows, 1, queries, tokens]``: magnitude depends only on position, so
:func:`_apply_recency` multiplies it by per-head model rates. Since a page
already knows every token's absolute position, a priori decay never needs a
dense distance matrix over the whole history.
"""

_PAGE_PLAN_CACHE_ENTRIES = 4
"""Number of decode-step page plans a cache retains.

Plans are layer-independent: a step's page table, per-page visibility masks,
and per-page decay magnitudes are the same for every decoder layer until the
sequence length changes. A server calls ``paged_attention_batch`` once per
layer, so without this cache every layer rebuilds masks and ``log1p`` distances
over the whole history. Four entries cover concurrent rows of a small dynamic
batch; a step whose end has advanced is a different key, and old entries are
evicted when new ones arrive.
"""

_PAGE_PLAN_CACHE_MAX_ELEMENTS = 1 << 22
"""Upper bound on cached per-page mask/recency element count per plan.

Masks and decay terms are only kept across layers when the whole plan fits this
budget (about 16 MiB recency float32 plus 4 MiB bool mask). A long chunked
prefill exceeds the budget and falls back to the streaming path, where memory
scales with one page; decode, the path with highest cross-layer reuse and
smallest ``queries`` axis, always fits.
"""


_PAGED_TILE_TOKENS = 2_048
"""Number of tokens per tile of the paged history stream path.

This is the *target* size: pages per tile is ``tile_tokens // block_size``
and is also floored by :data:`_PAGED_TILE_ELEMENT_BUDGET` when query count is
large. Peak memory of the paged path is thus a constant times tile size, not
context length.
"""

_PAGED_TILE_ELEMENT_BUDGET = 1 << 24
"""Upper bound on dot-product element count ``rows * heads * queries * tile_tokens``."""


def page_plan_cache_max_elements() -> int:
    """Element budget for page-plan cache; can be lowered to 0 to disable the cache."""

    return int(_PAGE_PLAN_CACHE_MAX_ELEMENTS)
