"""Declares shared state between PagedKVCache mixins."""

from __future__ import annotations

from typing import Any


class _PagedState:
    def __getattr__(self, name: str) -> Any:
        """Returns ``Any`` for other mixin attributes/methods and forwards to the next class.

        Mixins are composed into a complete class at runtime, so each mixin can
        call attributes of other mixins that mypy cannot see; at the same time
        ``nn.Module.__getattr__`` (if present in the MRO) must still receive queries
        so parameters, buffers, and submodules keep working.
        """

        parent = getattr(super(), "__getattr__", None)
        if parent is None:
            raise AttributeError(name)
        return parent(name)

    _block_tables: Any
    _capacity: Any
    _external_owners: Any
    _free_blocks: Any
    _group_table: Any
    _groups: Any
    _latent_compressed: Any
    _latent_decoupled: Any
    _lengths: Any
    _next_block: Any
    _offsets_cache: Any
    _padding_block: Any
    _page_plan_cache: Any
    _page_plan_cache_lock: Any
    _page_table_cache: Any
    _pool: Any
    _refcounts: Any
    _table_versions: Any
    _window_starts: Any
    block_shape: Any
    block_size: Any
    decoupled_width: Any
    device: Any
    dtype: Any
    growth_factor: Any
    head_dimension: Any
    latent_width: Any
    layer_to_group: Any
    max_blocks: Any
    num_kv_heads: Any
    num_layers: Any
    num_sequences: Any
    peak_blocks: Any
    sliding_window: Any
    tile_tokens: Any
