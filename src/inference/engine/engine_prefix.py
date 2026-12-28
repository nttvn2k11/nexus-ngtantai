"""Prefix cache reuse across requests for InferenceEngine."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from inference.engine.engine_state import _EngineState
from inference.prefix_cache import PrefixEntry


class _EnginePrefixMixin(_EngineState):
    @property
    def is_quantized(self) -> bool:
        return self._quantization_applied

    @property
    def is_kv_quantized(self) -> bool:
        return self.kv_cache_quantization != "none"

    @property
    def prefix_cache(self) -> dict[tuple[int, ...], PrefixEntry]:
        return self._prefix_cache.entries

    @property
    def _prefix_lengths(self) -> set[int]:
        return self._prefix_cache.lengths

    @_prefix_lengths.setter
    def _prefix_lengths(self, value: set[int]) -> None:
        self._prefix_cache.lengths = value

    def _longest_prefix(self, token_ids: Sequence[int]) -> PrefixEntry | None:
        return self._prefix_cache.lookup(token_ids)

    def _store_prefix(self, token_ids: Sequence[int], sequence_id: int) -> None:
        self._prefix_cache.store(token_ids, sequence_id)

    def _prefix_boundaries(self, length: int, block_size: int) -> list[int]:
        return self._prefix_cache.boundaries(length, block_size)

    def _evict_prefixes(self) -> None:
        self._prefix_cache.evict()

    def _free_prefix_blocks_for(self, needed_length: int) -> bool:
        return self._prefix_cache.free_blocks_for(needed_length)

    def _drop_oldest_prefix(self) -> bool:
        return self._prefix_cache.drop_oldest()

    def _rebuild_prefix_lengths(self) -> None:
        self._prefix_cache.rebuild_lengths()

    def _prefix_entry_count(self) -> int:
        return self._prefix_cache.entry_count()

    def _pinned_prefix_blocks(self) -> int:
        return self._prefix_cache.pinned_blocks()

    def clear_prefix_cache(self) -> None:
        with self._generation_lock:
            self._prefix_cache.clear()

    def cache_stats(self) -> dict[str, Any]:
        with self._generation_lock:
            stats = self.cache.stats
            return {
                "used_blocks": stats.used_blocks,
                "total_blocks": stats.total_blocks,
                "free_blocks": stats.free_blocks,
                "shared_blocks": stats.shared_blocks,
                "sequences": stats.sequences,
                "peak_blocks": stats.peak_blocks,
                "resident_bytes": stats.used_blocks * stats.bytes_per_block,
                "quantization": self.kv_cache_quantization,
                "paged_attention": self.stats.metadata.get("paged_attention", "dense"),
                "prefix_entries": self._prefix_entry_count(),
                "prefix_hits": self.stats.prefix_hits,
                "prefill_seconds": self.stats.prefill_seconds,
                "decode_seconds": self.stats.decode_seconds,
                "queued_requests": self.batcher.pending,
                "pending_results": len(self._pending_results),
            }
