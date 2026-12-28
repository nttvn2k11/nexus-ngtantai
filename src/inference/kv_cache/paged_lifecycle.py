"""Initialization, configuration, and per-layer views of PagedKVCache."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from inference.kv_cache.paged_state import _PagedState
from inference.kv_cache.paged_view import PagedKVLayerView


class _PagedLifecycleMixin(_PagedState):
    def layer_views(
        self,
        sequence_ids: Sequence[int],
        *,
        history_lengths: Sequence[int] | None = None,
        window: int | None = None,
    ) -> list[PagedKVLayerView]:
        slots = tuple(int(sequence_id) for sequence_id in sequence_ids)
        for sequence_id in slots:
            self._ensure_sequence(sequence_id)
        if history_lengths is None:
            ends = tuple(self._lengths[sequence_id] for sequence_id in slots)
        else:
            ends = tuple(int(length) for length in history_lengths)
        if len(ends) != len(slots):
            raise ValueError("history_lengths must match the number of cache slots")
        return [
            PagedKVLayerView(self, layer, slots, ends, window=window)  # type: ignore[arg-type]
            for layer in range(self.num_layers)
        ]

    def _block_index(self, sequence_ids: Sequence[int], blocks_needed: int) -> torch.Tensor:
        padding_block = next(iter(self._free_blocks), 0)
        rows: list[list[int]] = []
        for sequence_id in sequence_ids:
            self._ensure_sequence(sequence_id)
            table = self._block_tables[sequence_id]
            count = min(len(table), blocks_needed)
            rows.append(table[:count] + [padding_block] * (blocks_needed - count))
        return torch.tensor(rows, dtype=torch.long, device=self.device)

    def copy_prefix(self, source_id: int, target_id: int) -> None:
        self._ensure_sequence(source_id)
        self._ensure_sequence(target_id)
        if self._block_tables[target_id]:
            raise ValueError("copy_prefix requires an empty target sequence")
        length = self._lengths[source_id]
        source_start = self._window_starts[source_id]
        required = self.blocks_for_length(max(0, length - source_start))
        if required == 0:
            self._lengths[target_id] = length
            self._window_starts[target_id] = source_start
            return
        source_blocks = self._block_tables[source_id][:required]
        target_blocks = self._reserve(required)
        source_index = torch.as_tensor(source_blocks, dtype=torch.long, device=self.device)
        target_index = torch.as_tensor(target_blocks, dtype=torch.long, device=self.device)
        if self._latent_compressed is not None:
            assert self._latent_decoupled is not None
            self._latent_compressed.index_copy_(
                0,
                target_index,
                self._latent_compressed.index_select(0, source_index),
            )
            self._latent_decoupled.index_copy_(
                0,
                target_index,
                self._latent_decoupled.index_select(0, source_index),
            )
        else:
            for layer_index in range(self.num_layers):
                layer_pool = self._layer_pool(layer_index)
                layer_pool.index_copy_(0, target_index, layer_pool.index_select(0, source_index))
        self._block_tables[target_id].extend(target_blocks)
        self._bump_table_version(target_id)
        self._lengths[target_id] = length
        self._window_starts[target_id] = source_start
        self.peak_blocks = max(self.peak_blocks, self.used_blocks)

    def free(self, sequence_id: int) -> None:
        self._ensure_sequence(sequence_id)
        for block_id in self._block_tables[sequence_id]:
            self._release(block_id)
        self._block_tables[sequence_id] = []
        self._bump_table_version(sequence_id)
        self._lengths[sequence_id] = 0
        self._window_starts[sequence_id] = 0
        self._discard_page_plans(sequence_id)

    def register_external_owner(self, drop: Callable[[], None]) -> None:
        """Registers a cleanup callback for an external owner holding blocks.

        ``free_all`` is a full reset: refcounts are not returned per owner, every
        block goes back to the pool. A registered owner (engine prefix cache) gets a
        chance to drop its entries without releasing blocks before the pool is rebuilt
        -- after reset, those entries point to reused IDs.
        """

        if not callable(drop):
            raise TypeError("external owner must be callable with no arguments")
        self._external_owners.append(drop)

    def _drop_external_owners(self) -> None:
        for drop in self._external_owners:
            drop()

    def free_all(self) -> None:
        self._drop_external_owners()
        self._refcounts = [
            1 if block_id == self._padding_block else 0 for block_id in range(self._next_block)
        ]
        self._free_blocks = dict.fromkeys(
            block_id for block_id in range(self._next_block) if block_id != self._padding_block
        )
        for index in range(self.num_sequences):
            self._block_tables[index] = []
            self._bump_table_version(index)
            self._lengths[index] = 0
            self._window_starts[index] = 0
        self.peak_blocks = 0
        self._discard_page_plans()

    def clear(self) -> None:
        self._drop_external_owners()
        self._pool = None
        self._latent_compressed = self._latent_decoupled = None
        self._capacity = 0
        self._block_tables.clear()
        self._table_versions.clear()
        self._lengths.clear()
        self._window_starts.clear()
        self._free_blocks.clear()
        self._refcounts.clear()
        self._next_block = 0
        self.peak_blocks = 0
        self._padding_block = None
        self._offsets_cache.clear()
        self._discard_page_plans()

    def evict_sliding_window(self, sequence_id: int, window: int | None = None) -> int:
        self._ensure_sequence(sequence_id)
        window = self.sliding_window if window is None else window
        if window is None or window <= 0:
            return 0
        keep_from = max(0, self._lengths[sequence_id] - window)
        drop = max(0, (keep_from - self._window_starts[sequence_id]) // self.block_size)
        drop = min(len(self._block_tables[sequence_id]), drop)
        if not drop:
            return 0
        old = self._block_tables[sequence_id][:drop]
        for block in old:
            self._release(block)
        self._block_tables[sequence_id] = self._block_tables[sequence_id][drop:]
        self._bump_table_version(sequence_id)
        self._window_starts[sequence_id] += drop * self.block_size
        self._discard_page_plans(sequence_id)
        return drop

    def estimate_bytes_per_token(self, *, include_metadata: bool = True) -> float:
        tokens = sum(self._lengths)
        if not tokens:
            return 0.0
        return (
            self.stats.total_bytes if include_metadata else self.stats.persistent_bytes
        ) / tokens

    def memory_report(self) -> dict[str, float | int]:
        s = self.stats
        data = s.persistent_bytes
        scale = 0
        metadata = s.metadata_bytes
        global_bytes = data
        return {
            "global_kv_bytes": global_bytes,
            "local_kv_bytes": 0,
            "fp4_data_bytes": data,
            "scale_bytes": scale,
            "metadata_bytes": metadata,
            "allocator_bytes": self._capacity * 8,
            "hot_bytes": 0,
            "cold_bytes": data,
            "persistent_bytes": s.persistent_bytes,
            "runtime_bytes": s.total_bytes - s.persistent_bytes,
            "logical_tokens": s.logical_tokens,
            "global_bytes_per_token": global_bytes / s.logical_tokens if s.logical_tokens else 0.0,
            "total_bytes_per_token": self.estimate_bytes_per_token(),
            "num_groups": self.num_groups,
        }
