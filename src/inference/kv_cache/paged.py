"""Multi-layer paged KV cache with shared block management."""

from __future__ import annotations

from inference.kv_cache.paged_access import _PagedAccessMixin
from inference.kv_cache.paged_attention import _PagedAttentionMixin
from inference.kv_cache.paged_core import _PagedCoreMixin
from inference.kv_cache.paged_lifecycle import _PagedLifecycleMixin
from inference.kv_cache.paged_plan import _PagedPlanMixin


class PagedKVCache(
    _PagedLifecycleMixin,
    _PagedAttentionMixin,
    _PagedPlanMixin,
    _PagedAccessMixin,
    _PagedCoreMixin,
):
    pass
