"""Declares shared state between KVQuantizedCache mixins."""

from __future__ import annotations

from typing import Any


class _QuantizedState:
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
    _free_blocks: Any
    _group_table: Any
    _groups: Any
    _latent_cache: Any
    _lengths: Any
    _next_block: Any
    _packed_head_dimension: Any
    _pool: Any
    _refcounts: Any
    _scale_dtype: Any
    _scale_groups: Any
    _scales: Any
    _table_versions: Any
    _values_per_byte: Any
    _window_starts: Any
    block_size: Any
    cross_layer_mode: Any
    decoupled_width: Any
    device: Any
    dtype: Any
    growth_factor: Any
    head_dimension: Any
    latent_width: Any
    max_blocks: Any
    num_groups: Any
    num_kv_heads: Any
    num_layers: Any
    peak_blocks: Any
    quantization: Any
    quantization_mode: Any
    scale_group_size: Any
    sliding_window: Any
    tile_tokens: Any
    used_blocks: Any
