"""Page planning and page-plan cache for PagedKVCache."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch

from inference.kv_cache.constants import (
    _PAGE_PLAN_CACHE_ENTRIES,
    _PAGED_TILE_ELEMENT_BUDGET,
    page_plan_cache_max_elements,
)
from inference.kv_cache.paged_state import _PagedState
from inference.kv_cache.streaming import (
    _PagePlan,
    _tile_skips,
)


class _PagedPlanMixin(_PagedState):
    def _offsets(self, length: int) -> torch.Tensor:
        cached = self._offsets_cache.get(length)
        if cached is None:
            if len(self._offsets_cache) >= 16:
                self._offsets_cache.clear()
            cached = torch.arange(length, device=self.device)
            self._offsets_cache[length] = cached
        return cached

    def _tile_pages(self, rows: int, heads: int, query_length: int) -> int:
        """Number of pages merged into a stream tile for ``rows x heads x queries``.

        Nominal pages is ``tile_tokens // block_size`` (at least one page).
        When query count is large -- chunked prefill goes through the paged path --
        the score tensor ``rows * heads * queries * tile_span`` can exceed
        :data:`_PAGED_TILE_ELEMENT_BUDGET`, and pages are reduced so peak memory
        stays constant rather than growing with context. Decode (``queries = 1``)
        never hits the budget, so it always uses full tiles.
        """

        pages = max(1, self.tile_tokens // self.block_size) if self.tile_tokens else 1
        per_page = rows * heads * max(1, query_length) * self.block_size
        if per_page > 0:
            pages = min(pages, max(1, _PAGED_TILE_ELEMENT_BUDGET // per_page))
        return pages

    def _discard_page_plans(self, sequence_id: int | None = None) -> None:
        with self._page_plan_cache_lock:
            if sequence_id is None:
                self._page_plan_cache.clear()
                self._page_table_cache.clear()
                return
            stale = [
                key for key in self._page_plan_cache if sequence_id in cast(tuple[int, ...], key[0])
            ]
            for key in stale:
                del self._page_plan_cache[key]
            stale_tables = [
                key
                for key in self._page_table_cache
                if sequence_id in cast(tuple[int, ...], key[0])
            ]
            for key in stale_tables:
                del self._page_table_cache[key]

    def _bump_table_version(self, sequence_id: int) -> None:
        self._table_versions[sequence_id] += 1

    def _cached_page_plan(
        self,
        slots: Sequence[int],
        starts: Sequence[int],
        history_ends: Sequence[int],
        *,
        query_length: int,
        window: int | None,
        emit_recency: bool,
        max_pages: int,
        tile_pages: int,
    ) -> _PagePlan:
        """Builds (or fetches from cache) per-tile masks and recency distances.

        The plan is the *layer-independent* part of one paged attention call: all
        position computations -- valid counts, visibility masks, ``log1p`` distances,
        and tile-skip flags -- depend only on sequence length and window, so it is
        computed once per step and reused across every decoder layer. A tile groups
        ``tile_pages`` consecutive pages, so tensor construction count scales with
        ``pages / tile_pages`` rather than page count.
        """

        tile_span = tile_pages * self.block_size
        key = (
            tuple(slots),
            tuple(starts),
            tuple(history_ends),
            query_length,
            window,
            emit_recency,
            tile_pages,
        )
        with self._page_plan_cache_lock:
            cached = self._page_plan_cache.get(key)
            if cached is not None:
                self._page_plan_cache.move_to_end(key)
                return cached

        counts = [
            self.blocks_for_length(max(0, end - start))
            for start, end in zip(starts, history_ends, strict=True)
        ]
        num_tiles = -(-max_pages // tile_pages) if max_pages else 0
        host_valid: list[list[int]] = []
        host_first: list[list[int]] = []
        for start, end, count in zip(starts, history_ends, counts, strict=True):
            host_valid.append(
                [
                    max(0, min(tile_span, end - (start + index * tile_span)))
                    if index * tile_pages < count
                    else 0
                    for index in range(num_tiles)
                ]
            )
            host_first.append([start + index * tile_span for index in range(num_tiles)])
        valid_counts = torch.as_tensor(host_valid, dtype=torch.long, device=self.device)
        first_positions = torch.as_tensor(host_first, dtype=torch.long, device=self.device)
        ends = torch.as_tensor(list(history_ends), dtype=torch.long, device=self.device)
        skips = _tile_skips(host_valid, host_first, list(history_ends), tile_span, window)
        keeps: list[torch.Tensor | None] | None = None
        recencies: list[torch.Tensor | None] | None = None
        elements = len(slots) * max(1, query_length) * num_tiles * tile_span
        if num_tiles and elements <= page_plan_cache_max_elements():
            keeps = [
                None
                if skips[index]
                else self._tile_keep(
                    valid_counts[:, index],
                    first_positions[:, index],
                    ends,
                    query_length,
                    window,
                    min(tile_pages, max_pages - index * tile_pages),
                )
                for index in range(num_tiles)
            ]
            if emit_recency:
                recencies = [
                    None
                    if skips[index]
                    else self._tile_recency(
                        first_positions[:, index],
                        ends,
                        query_length,
                        min(tile_pages, max_pages - index * tile_pages),
                    )
                    for index in range(num_tiles)
                ]
        plan = _PagePlan(
            valid_counts,
            first_positions,
            ends,
            keeps,
            recencies,
            skips,
            max_pages,
            tile_pages,
            tile_span,
        )
        with self._page_plan_cache_lock:
            self._page_plan_cache[key] = plan
            self._page_plan_cache.move_to_end(key)
            while len(self._page_plan_cache) > _PAGE_PLAN_CACHE_ENTRIES:
                self._page_plan_cache.popitem(last=False)
        return plan

    def _cached_page_table(
        self,
        slots: Sequence[int],
        page_counts: Sequence[int],
        versions: Sequence[int],
        max_pages: int,
    ) -> torch.Tensor:
        key = (tuple(slots), tuple(page_counts), tuple(versions), max_pages)
        with self._page_plan_cache_lock:
            cached = self._page_table_cache.get(key)
            if cached is not None:
                self._page_table_cache.move_to_end(key)
                return cached
        rows = len(slots)
        if max_pages:
            needs_padding = any(count < max_pages for count in page_counts)
            padding_block = self._ensure_padding_block() if needs_padding else 0
            host_table = [
                self._block_tables[sequence_id][:count] + [padding_block] * (max_pages - count)
                for sequence_id, count in zip(slots, page_counts, strict=True)
            ]
            page_table = (
                torch.as_tensor(host_table, dtype=torch.long, device=self.device).t().contiguous()
            )
        else:
            page_table = torch.empty((0, rows), dtype=torch.long, device=self.device)
        with self._page_plan_cache_lock:
            self._page_table_cache[key] = page_table
            self._page_table_cache.move_to_end(key)
            while len(self._page_table_cache) > _PAGE_PLAN_CACHE_ENTRIES:
                self._page_table_cache.popitem(last=False)
        return page_table
