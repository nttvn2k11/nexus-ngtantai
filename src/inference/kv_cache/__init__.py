"""Paged key/value cache for continuous batching.

Storage layout

Every block lives in a single flat pool, zero-initialized::

    pool: [capacity, num_layers, 2, num_kv_heads, block_size, head_dimension]

so a block is a view (``pool[block_id]``) rather than a separate allocation.
"""

from __future__ import annotations

from inference.kv_cache.paged import PagedKVCache
from inference.kv_cache.quantized import KVQuantizedCache
from inference.kv_cache.quantized_codec import fp8_e4m3_decode, fp8_e4m3_encode
from inference.kv_cache.streaming import (
    KVCacheStats,
    KVGroup,
    KVGroupTable,
    LayerKVMapping,
)

__all__ = [
    "KVCacheStats",
    "KVGroup",
    "KVGroupTable",
    "KVQuantizedCache",
    "LayerKVMapping",
    "PagedKVCache",
    "fp8_e4m3_decode",
    "fp8_e4m3_encode",
]
