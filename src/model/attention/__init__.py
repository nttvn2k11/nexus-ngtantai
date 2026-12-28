"""Nexus attention variants.

The default class is :class:`LensAttention`: angular scoring (on the unit sphere)
with a per-head learned temperature and a per-head learned "read lens" over a
shared key/value width. Position information by default does nothing: it enters
the score as the additive log-distance decay prior of :mod:`model.recency`,
applied by the paged cache one page at a time.
:class:`MultiHeadLatentAttention` is the optional KV compression extension.

This module is just the package's public face; implementations live in
submodules such as :mod:`~model.attention.lens`, :mod:`~model.attention.mla`
and :mod:`~model.attention.common`.
"""

from __future__ import annotations

from model.attention.block import AttentionBlock, build_attention
from model.attention.common import (
    CacheEntry,
    PagedAttentionUnsupported,
    PagedKVView,
    SparseBlockSelection,
    is_paged_kv_view,
)
from model.attention.lens import LensAttention
from model.attention.mla import MultiHeadLatentAttention

__all__ = [
    "AttentionBlock",
    "CacheEntry",
    "LensAttention",
    "MultiHeadLatentAttention",
    "PagedAttentionUnsupported",
    "PagedKVView",
    "SparseBlockSelection",
    "build_attention",
    "is_paged_kv_view",
]
