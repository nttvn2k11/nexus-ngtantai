"""Streaming/tiled attention over PagedKVCache KV pages."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import chain
from typing import cast

import torch

from inference.kv_cache.constants import (
    LatentProjector,
    PagedKVChunk,
)
from inference.kv_cache.paged_state import _PagedState
from inference.kv_cache.streaming import (
    _streamed_attention,
    _streamed_tile_attention,
)
from model.attention import PagedAttentionUnsupported, SparseBlockSelection


class _PagedAttentionMixin(_PagedState):
    def _read_pages(self, block_ids: torch.Tensor, layer_index: int) -> torch.Tensor:
        return self._layer_pool(layer_index).index_select(0, block_ids)

    def _read_tile_pages(
        self,
        block_ids: torch.Tensor,
        layer_index: int,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, pages = block_ids.shape
        flat_ids = block_ids.reshape(-1)
        pool = self._layer_pool(layer_index)
        key = (
            pool[:, 0]
            .index_select(0, flat_ids)
            .view(rows, pages, self.num_kv_heads, self.block_size, self.head_dimension)
        )
        value = (
            pool[:, 1]
            .index_select(0, flat_ids)
            .view(rows, pages, self.num_kv_heads, self.block_size, self.head_dimension)
        )
        if out_dtype is not None:
            if key.dtype != out_dtype:
                key = key.to(out_dtype)
                value = value.to(out_dtype)
        return key, value

    def _read_latent_pages(
        self,
        block_ids: torch.Tensor,
        layer_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._latent_compressed is None or self._latent_decoupled is None:
            raise PagedAttentionUnsupported("cache has no latent KV pages to read")
        group = self.layer_to_group.get(layer_index, layer_index)
        compressed = self._latent_compressed[block_ids, group]
        rope = self._latent_decoupled[block_ids, group]
        return compressed, rope

    def _page_key_value(
        self,
        block_ids: torch.Tensor,
        layer_index: int,
        reconstruct: LatentProjector | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.latent_width is not None:
            if reconstruct is None:
                raise PagedAttentionUnsupported(
                    "latent (MLA) pages store a compressed KV pair, so paged attention "
                    "needs a caller-supplied key/value projection"
                )
            compressed, rope = self._read_latent_pages(block_ids, layer_index)
            key, value = reconstruct(compressed, rope)
            if key.dtype != torch.float32:
                key = key.to(torch.float32)
            if value.dtype != torch.float32:
                value = value.to(torch.float32)
            return key, value
        pages = self._read_pages(block_ids, layer_index)
        key, value = pages[:, 0], pages[:, 1]
        if key.dtype != torch.float32:
            key = key.to(torch.float32)
            value = value.to(torch.float32)
        return key, value

    def _tile_keep(
        self,
        valid: torch.Tensor,
        first_position: torch.Tensor,
        history_ends: torch.Tensor,
        query_length: int,
        window: int | None,
        pages: int,
    ) -> torch.Tensor | None:
        block_size = self.block_size
        tile_span = pages * block_size
        if window is None and bool((valid == tile_span).all()):
            return None
        offsets = self._offsets(tile_span)
        lengths = valid.unsqueeze(1)
        valid_mask = offsets.unsqueeze(0) < lengths
        if window is None:
            return valid_mask.view(-1, pages, 1, 1, 1, block_size)
        queries = history_ends.unsqueeze(1) + self._offsets(query_length)
        key_positions = (first_position.unsqueeze(1) + offsets).view(-1, pages, 1, block_size)
        kept = valid_mask.view(-1, pages, 1, block_size) & (
            key_positions >= queries.view(-1, 1, query_length, 1) - window
        )
        return kept.unsqueeze(2).unsqueeze(2)

    def _tile_recency(
        self,
        first_position: torch.Tensor,
        history_ends: torch.Tensor,
        query_length: int,
        pages: int,
    ) -> torch.Tensor:
        block_size = self.block_size
        offsets = self._offsets(pages * block_size)
        queries = history_ends.unsqueeze(1) + self._offsets(query_length)
        keys = (first_position.unsqueeze(1) + offsets).view(-1, pages, 1, block_size)
        distance = (queries.view(-1, 1, query_length, 1) - keys).to(torch.float32)
        distance.clamp_min_(0.0)
        torch.log1p_(distance)
        return distance.unsqueeze(2).unsqueeze(2)

    def _suffix_chunk(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        window: int | None,
        history_ends: Sequence[int],
        emit_recency: bool,
    ) -> PagedKVChunk:
        tokens = key.size(2)
        if tokens == 1:
            # A single new query token always sees itself (all-True mask, skippable) and
            # has a log-distance of 0 (recency 0, skippable), regardless of
            # history_ends or window. Skip building positions/mask per layer.
            if key.dtype != torch.float32:
                key = key.to(torch.float32)
                value = value.to(torch.float32)
            return key, value, None, None
        device = key.device
        offsets = torch.arange(tokens, device=device)
        bases = torch.as_tensor(history_ends, dtype=torch.long, device=device).view(-1, 1, 1, 1)
        query_positions = bases + offsets.view(1, 1, tokens, 1)
        key_positions = bases + offsets.view(1, 1, 1, tokens)
        keep = key_positions <= query_positions
        if window is not None:
            keep = keep & ((query_positions - key_positions) <= window)
        mask = keep.expand(key.size(0), 1, tokens, tokens)
        recency = None
        if emit_recency:
            recency = torch.log1p((query_positions - key_positions).clamp_min(0).to(torch.float32))
        if key.dtype != torch.float32:
            key = key.to(torch.float32)
            value = value.to(torch.float32)
        return key, value, mask, recency

    def _suffix_tile(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        window: int | None,
        history_ends: Sequence[int],
        emit_recency: bool,
    ) -> PagedKVChunk:
        key32, value32, mask, recency = self._suffix_chunk(
            key, value, window=window, history_ends=history_ends, emit_recency=emit_recency
        )
        key32 = key32.unsqueeze(1)
        value32 = value32.unsqueeze(1)
        mask = None if mask is None else mask.unsqueeze(1).unsqueeze(2)
        recency = None if recency is None else recency.unsqueeze(1).unsqueeze(2)
        return key32, value32, mask, recency

    def _history_chunks(
        self,
        sequence_ids: Sequence[int],
        layer_index: int,
        *,
        history_ends: Sequence[int],
        query_length: int,
        window: int | None,
        reconstruct: LatentProjector | None,
        emit_recency: bool,
    ) -> Iterator[PagedKVChunk]:
        history_ends = list(history_ends)
        starts: list[int] = []
        page_counts: list[int] = []
        for sequence_id, end in zip(sequence_ids, history_ends, strict=True):
            start, cached = self.retained_range(sequence_id)
            if cached < end:
                raise RuntimeError(
                    f"paged attention expected {end} cached tokens for sequence "
                    f"{sequence_id} but only {cached} are retained"
                )
            starts.append(start)
            page_counts.append(self.blocks_for_length(max(0, end - start)))
        max_pages = max(page_counts, default=0)
        plan = self._cached_page_plan(
            sequence_ids,
            starts,
            history_ends,
            query_length=query_length,
            window=window,
            emit_recency=emit_recency,
            max_pages=max_pages,
            tile_pages=1,
        )
        page_table = self._cached_page_table(
            sequence_ids,
            page_counts,
            [self._table_versions[sequence_id] for sequence_id in sequence_ids],
            max_pages,
        )
        keeps = plan.keeps
        recencies = plan.recencies
        for index in range(max_pages):
            if plan.skips[index]:
                continue
            block_ids = page_table[index]
            key, value = self._page_key_value(block_ids, layer_index, reconstruct)
            if keeps is not None:
                stored = keeps[index]
                keep = None if stored is None else stored.squeeze(2).squeeze(2)
            else:
                built = self._tile_keep(
                    plan.valid_counts[:, index],
                    plan.first_positions[:, index],
                    plan.ends,
                    query_length,
                    window,
                    1,
                )
                keep = None if built is None else built.squeeze(2).squeeze(2)
            if recencies is not None:
                cached_recency = recencies[index]
                recency = None if cached_recency is None else cached_recency.squeeze(2).squeeze(2)
            elif emit_recency:
                recency = (
                    self._tile_recency(plan.first_positions[:, index], plan.ends, query_length, 1)
                    .squeeze(2)
                    .squeeze(2)
                )
            else:
                recency = None
            yield key, value, keep, recency

    def _history_tiles(
        self,
        sequence_ids: Sequence[int],
        layer_index: int,
        *,
        history_ends: Sequence[int],
        query_length: int,
        window: int | None,
        emit_recency: bool,
        tile_pages: int,
    ) -> Iterator[PagedKVChunk]:
        history_ends = list(history_ends)
        starts: list[int] = []
        page_counts: list[int] = []
        for sequence_id, end in zip(sequence_ids, history_ends, strict=True):
            start, cached = self.retained_range(sequence_id)
            if cached < end:
                raise RuntimeError(
                    f"paged attention expected {end} cached tokens for sequence "
                    f"{sequence_id} but only {cached} are retained"
                )
            starts.append(start)
            page_counts.append(self.blocks_for_length(max(0, end - start)))
        max_pages = max(page_counts, default=0)
        plan = self._cached_page_plan(
            sequence_ids,
            starts,
            history_ends,
            query_length=query_length,
            window=window,
            emit_recency=emit_recency,
            max_pages=max_pages,
            tile_pages=tile_pages,
        )
        page_table = self._cached_page_table(
            sequence_ids,
            page_counts,
            [self._table_versions[sequence_id] for sequence_id in sequence_ids],
            max_pages,
        )
        keeps = plan.keeps
        recencies = plan.recencies
        for index in range(len(plan.skips)):
            if plan.skips[index]:
                continue
            first_page = index * tile_pages
            last_page = min(first_page + tile_pages, max_pages)
            block_ids = page_table[first_page:last_page].t()
            key, value = self._read_tile_pages(block_ids, layer_index, out_dtype=torch.float32)
            if key.dtype != torch.float32:
                key = key.to(torch.float32)
                value = value.to(torch.float32)
            if keeps is not None:
                keep = keeps[index]
            else:
                keep = self._tile_keep(
                    plan.valid_counts[:, index],
                    plan.first_positions[:, index],
                    plan.ends,
                    query_length,
                    window,
                    min(tile_pages, max_pages - first_page),
                )
            if recencies is not None:
                recency = recencies[index]
            elif emit_recency:
                recency = self._tile_recency(
                    plan.first_positions[:, index],
                    plan.ends,
                    query_length,
                    min(tile_pages, max_pages - first_page),
                )
            else:
                recency = None
            yield key, value, keep, recency

    def _sparse_chunks(
        self,
        sequence_ids: Sequence[int],
        layer_index: int,
        *,
        history_ends: Sequence[int],
        query: torch.Tensor,
        suffix_key: torch.Tensor | None,
        suffix_value: torch.Tensor | None,
        sparse: SparseBlockSelection,
    ) -> Iterator[PagedKVChunk]:
        block_size = sparse.block_size
        page_size = self.block_size
        rows = len(sequence_ids)
        device = self.device
        retained: list[int] = []
        for sequence_id, end in zip(sequence_ids, history_ends, strict=True):
            start, cached = self.retained_range(sequence_id)
            if cached < end:
                raise RuntimeError(
                    f"paged attention expected {end} cached tokens for sequence "
                    f"{sequence_id} but only {cached} are retained"
                )
            retained.append(end - start)
        suffix_tokens = 0 if suffix_key is None else suffix_key.size(2)
        key_lengths = [length + suffix_tokens for length in retained]
        num_blocks = [max(1, -(-length // block_size)) for length in key_lengths]
        max_blocks = max(num_blocks)
        queries = query.size(2)
        retained_t = torch.as_tensor(retained, device=device).view(rows, 1)
        pages_per_row = [-(-length // page_size) for length in retained]
        max_pages = max(pages_per_row, default=0)
        pooled = torch.zeros(
            (rows, max_blocks, self.num_kv_heads, self.head_dimension),
            device=device,
            dtype=torch.float32,
        )
        counts = torch.zeros((rows, max_blocks), device=device, dtype=torch.float32)
        in_page = torch.arange(page_size, device=device)
        needs_padding = any(count < max_pages for count in pages_per_row)
        padding_block = self._ensure_padding_block() if needs_padding else 0
        for page in range(max_pages):
            block_ids = torch.as_tensor(
                [
                    self._block_tables[sequence_id][page]
                    if page < pages_per_row[row]
                    else padding_block
                    for row, sequence_id in enumerate(sequence_ids)
                ],
                dtype=torch.long,
                device=device,
            )
            page_key, _ = self._page_key_value(block_ids, layer_index, None)
            valid = (page * page_size + in_page).view(1, -1) < retained_t
            weighted = page_key.to(torch.float32) * valid.view(rows, 1, -1, 1)
            page_index = ((page * page_size + in_page) // block_size).clamp(max=max_blocks - 1)
            index = page_index.view(1, -1, 1, 1).expand(
                rows,
                page_size,
                self.num_kv_heads,
                self.head_dimension,
            )
            pooled.scatter_add_(1, index, weighted.transpose(1, 2))
            counts.scatter_add_(
                1,
                page_index.view(1, -1).expand(rows, page_size),
                valid.to(torch.float32),
            )
        if suffix_tokens and suffix_key is not None:
            offsets = torch.arange(suffix_tokens, device=device)
            suffix_positions = retained_t + offsets.view(1, -1)
            suffix_blocks = torch.div(suffix_positions, block_size, rounding_mode="floor")
            suffix_index = suffix_blocks[:, :, None, None].expand(
                rows,
                suffix_tokens,
                self.num_kv_heads,
                self.head_dimension,
            )
            pooled.scatter_add_(
                1,
                suffix_index,
                suffix_key.to(torch.float32).transpose(1, 2),
            )
            counts.scatter_add_(
                1,
                suffix_blocks,
                torch.ones_like(suffix_positions, dtype=torch.float32),
            )
        pooled = pooled / counts.clamp_min(1.0).view(rows, max_blocks, 1, 1)
        pooled = pooled.transpose(1, 2).to(query.dtype)
        selected = torch.zeros((rows, queries, max_blocks), dtype=torch.bool, device=device)
        block_ids_all = torch.arange(max_blocks, device=device)
        for row in range(rows):
            position_base = retained[row] + suffix_tokens - queries
            positions = position_base + torch.arange(queries, device=device)
            selector = cast(Callable[..., torch.Tensor], sparse.select)
            if sparse.accepts_first_position:
                chosen = selector(
                    query[row : row + 1],
                    pooled[row : row + 1, :, : num_blocks[row]],
                    positions.unsqueeze(0),
                    first_position=position_base,
                )[0]
            else:
                chosen = selector(
                    query[row : row + 1],
                    pooled[row : row + 1, :, : num_blocks[row]],
                    positions.unsqueeze(0),
                )[0]
            if chosen.numel():
                match = chosen[:, :, None] == block_ids_all
                selected[row] = match.any(dim=1)

        page_count = max(pages_per_row, default=0)
        page_starts = torch.arange(page_count, device=device) * page_size
        first_block = (page_starts // block_size).clamp(max=max_blocks - 1)
        last_block = ((page_starts + page_size - 1) // block_size).clamp(max=max_blocks - 1)
        block_selected = selected.any(dim=0).any(dim=0)
        cumulative = torch.cumsum(block_selected.to(torch.int32), dim=0)
        before = torch.where(
            first_block > 0,
            cumulative[(first_block - 1).clamp_min(0)],
            torch.zeros_like(first_block, dtype=torch.int32),
        )
        page_selected = (cumulative[last_block] - before > 0).tolist()

        for page in range(page_count):
            if not page_selected[page]:
                continue
            offsets = page * page_size + in_page
            selected_blocks = (offsets // block_size).clamp(max=max_blocks - 1)
            keep = selected[:, :, selected_blocks] & (offsets.view(1, -1) < retained_t)[:, None, :]
            block_ids = torch.as_tensor(
                [
                    self._block_tables[sequence_id][page]
                    if page < pages_per_row[row]
                    else padding_block
                    for row, sequence_id in enumerate(sequence_ids)
                ],
                dtype=torch.long,
                device=device,
            )
            key, value = self._page_key_value(block_ids, layer_index, None)
            yield key, value, keep.unsqueeze(1), None
        if suffix_key is not None and suffix_value is not None:
            yield self._suffix_chunk(
                suffix_key,
                suffix_value,
                window=None,
                history_ends=history_ends,
                emit_recency=False,
            )

    def paged_attention_batch(
        self,
        query: torch.Tensor,
        sequence_ids: Sequence[int],
        layer_index: int,
        *,
        history_ends: Sequence[int] | None = None,
        scale: float | None = None,
        window: int | None = None,
        suffix_key: torch.Tensor | None = None,
        suffix_value: torch.Tensor | None = None,
        top_k: int | None = None,
        latent_projection: LatentProjector | None = None,
        recency_rates: torch.Tensor | None = None,
        sparse: SparseBlockSelection | None = None,
    ) -> torch.Tensor:
        self._ensure_layer(layer_index)
        slots = list(sequence_ids)
        if query.dim() != 4:
            raise ValueError("query must have shape [rows, heads, queries, head_dimension]")
        if query.size(0) != len(slots):
            raise ValueError("query batch must match the number of cache slots")
        if query.size(1) % self.num_kv_heads:
            raise ValueError("query head count must be a multiple of the cache kv heads")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")
        if recency_rates is not None and recency_rates.numel() != query.size(1):
            raise ValueError(
                "recency_rates must hold one rate per query head: got "
                f"{recency_rates.numel()} for {query.size(1)} heads"
            )
        if self.latent_width is not None and latent_projection is None:
            raise PagedAttentionUnsupported(
                "latent (MLA) pages store a compressed KV pair, so paged attention "
                "needs a caller-supplied key/value projection"
            )
        for sequence_id in slots:
            self._ensure_sequence(sequence_id)
        if history_ends is None:
            ends = [self._lengths[sequence_id] for sequence_id in slots]
        else:
            ends = [int(end) for end in history_ends]
            if len(ends) != len(slots):
                raise ValueError("history_ends must match the number of cache slots")
            for sequence_id, end in zip(slots, ends, strict=True):
                start = self.retained_start(sequence_id)
                if end < 0:
                    raise ValueError(f"history_ends must be non-negative, got {end}")
                if end < start:
                    raise ValueError(
                        f"history_ends must be >= the retained start ({start}), got {end}"
                    )
        if suffix_key is not None or suffix_value is not None:
            if suffix_key is None or suffix_value is None:
                raise ValueError("suffix_key and suffix_value must be provided together")
            if suffix_key.shape != suffix_value.shape or suffix_key.dim() != 4:
                raise ValueError("suffix key and value must have the same rank-4 shape")
            if suffix_key.size(0) != query.size(0) or suffix_key.size(2) != query.size(2):
                raise ValueError("suffix must match the query batch and query length")
            if suffix_key.size(1) != self.num_kv_heads:
                raise ValueError("suffix kv head count does not match the cache")
        query_length = query.size(2)
        resolved_scale = 1.0 / math.sqrt(query.size(3)) if scale is None else scale
        if sparse is not None:
            if recency_rates is not None:
                raise PagedAttentionUnsupported(
                    "paged block-sparse attention has no softmax score for the recency "
                    "prior; configure recency.mode: none for a sparse model"
                )
            if top_k is not None:
                raise ValueError(
                    "block-sparse selection and exact top_k attention cannot be combined"
                )
            if self.latent_width is not None:
                raise PagedAttentionUnsupported(
                    "paged block-sparse attention needs full-rank keys: a latent page "
                    "stores a compressed KV pair the block indexer cannot pool"
                )
            return _streamed_attention(
                query,
                self._sparse_chunks(
                    slots,
                    layer_index,
                    history_ends=ends,
                    query=query,
                    suffix_key=suffix_key,
                    suffix_value=suffix_value,
                    sparse=sparse,
                ),
                scale=resolved_scale,
                top_k=None,
                recency_rates=None,
            )
        emit_recency = recency_rates is not None
        tile_pages = 1
        if self.latent_width is None and top_k is None:
            tile_pages = self._tile_pages(query.size(0), query.size(1), query_length)
        if tile_pages > 1:
            tile_chunks: Iterable[PagedKVChunk] = self._history_tiles(
                slots,
                layer_index,
                history_ends=ends,
                query_length=query_length,
                window=window,
                emit_recency=emit_recency,
                tile_pages=tile_pages,
            )
            suffix_tile: PagedKVChunk | None = None
            if suffix_key is not None and suffix_value is not None:
                suffix = self._suffix_tile(
                    suffix_key,
                    suffix_value,
                    window=window,
                    history_ends=ends,
                    emit_recency=emit_recency,
                )
                if query_length == 1 and suffix_key.size(2) == 1:
                    suffix_tile = suffix
                else:
                    tile_chunks = chain(tile_chunks, (suffix,))
            return _streamed_tile_attention(
                query,
                tile_chunks,
                scale=resolved_scale,
                recency_rates=recency_rates,
                suffix_tile=suffix_tile,
            )
        chunks: Iterable[PagedKVChunk] = self._history_chunks(
            slots,
            layer_index,
            history_ends=ends,
            query_length=query_length,
            window=window,
            reconstruct=latent_projection,
            emit_recency=emit_recency,
        )
        if suffix_key is not None and suffix_value is not None:
            chunks = chain(
                chunks,
                (
                    self._suffix_chunk(
                        suffix_key,
                        suffix_value,
                        window=window,
                        history_ends=ends,
                        emit_recency=emit_recency,
                    ),
                ),
            )
        return _streamed_attention(
            query,
            chunks,
            scale=resolved_scale,
            top_k=top_k,
            recency_rates=recency_rates,
        )

    def paged_attention(
        self,
        query: torch.Tensor,
        sequence_id: int,
        layer_index: int,
        *,
        top_k: int | None = None,
        scale: float | None = None,
        window: int | None = None,
        latent_projection: LatentProjector | None = None,
        recency_rates: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if query.dim() == 2:
            batched = query.unsqueeze(0).unsqueeze(2)
        elif query.dim() == 3:
            batched = query.unsqueeze(0)
        else:
            raise ValueError("query must have shape [heads, dim] or [heads, queries, dim]")
        if self.sequence_length(sequence_id) <= 0:
            raise ValueError("paged attention requires a sequence with cached keys")
        output = self.paged_attention_batch(
            batched,
            [sequence_id],
            layer_index,
            scale=scale,
            window=window,
            top_k=top_k,
            latent_projection=latent_projection,
            recency_rates=recency_rates,
        )
        return output[0, :, 0] if query.dim() == 2 else output[0]
