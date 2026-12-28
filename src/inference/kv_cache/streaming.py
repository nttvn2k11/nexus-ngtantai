"""Streaming attention functions over paged KV cache."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import chain

import torch

from inference.kv_cache.constants import (
    PagedKVChunk,
)


@dataclass(frozen=True, eq=False)
class _PagePlan:
    """Layer-independent tensors of one paged attention call.

    Plans are built per **tile**: a tile is ``tile_pages`` consecutive pages of
    the same row, i.e. ``tile_span = tile_pages * block_size`` tokens. The time
    axis of every tensor in the plan is therefore tile, not page.

    ``keeps`` and ``recencies`` hold one entry per tile when the plan fits
    ``_PAGE_PLAN_CACHE_MAX_ELEMENTS``; otherwise they are ``None`` and the caller
    rebuilds tile by tile. ``keeps[i] = None`` (different from ``keeps is None``)
    means tile ``i`` needs no mask: every token is valid for every row and there
    is no sliding window, so softmax masks nothing. The page *table* itself is
    deliberately not cached: block IDs may change across layers (copy-on-write),
    but masks and distances depend only on position. Equality is identity
    comparison: fields are tensors, and a dataclass-generated ``==`` would try to
    reduce a whole mask to a bool.
    """

    valid_counts: torch.Tensor
    first_positions: torch.Tensor
    ends: torch.Tensor
    keeps: list[torch.Tensor | None] | None
    recencies: list[torch.Tensor | None] | None
    skips: tuple[bool, ...]
    max_pages: int
    tile_pages: int
    tile_span: int


@dataclass(frozen=True)
class PagedAttentionSupport:
    """What a cache can serve for paged attention without dense history."""

    available: bool
    reason: str = ""
    page_size: int = 0
    requires_latent_projection: bool = False
    materializes_history: bool = False


_LatentKVPayload = tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor]


@dataclass
class KVCacheStats:
    used_blocks: int
    total_blocks: int
    sequences: int
    peak_blocks: int
    free_blocks: int = 0
    shared_blocks: int = 0
    capacity_blocks: int = 0
    bytes_per_block: int = 0
    persistent_bytes: int = 0
    logical_tokens: int = 0
    bytes_per_token: float = 0.0
    hot_blocks: int = 0
    metadata_bytes: int = 0
    total_bytes: int = 0
    num_groups: int = 0
    group_bytes: int = 0


@dataclass
class KVGroup:
    r"""A physical KV allocation shared by one or more logical layers."""

    group_id: int
    layers: tuple[int, ...] = ()
    mode: str = "FULL"
    main_group: int | None = None
    index_metadata: dict = field(default_factory=dict)


@dataclass
class LayerKVMapping:
    r"""Maps logical layers to physical groups."""

    layer_to_group: dict[int, int]
    modes: dict[int, str] = field(default_factory=dict)
    metadata_groups: dict[int, int] = field(default_factory=dict)

    def group_for(self, layer: int) -> int:
        return self.layer_to_group[layer]


@dataclass
class KVGroupTable:
    groups: list[KVGroup]
    layer_to_group: dict[int, int]
    metadata_groups: dict[int, int] = field(default_factory=dict)

    @property
    def num_groups(self) -> int:
        return len(self.groups)

    def group_for(self, layer: int) -> KVGroup:
        return self.groups[self.layer_to_group[layer]]

    @property
    def group_to_layers(self) -> dict[int, tuple[int, ...]]:
        return {group.group_id: group.layers for group in self.groups}


def _grouped_scores(
    query: torch.Tensor,
    key: torch.Tensor,
    scale: float,
    grouped_query: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""
    Score queries ``[rows, H, T, D]`` against a key page ``[rows, K, C, D]``.

    Query head ``h`` reads kv head ``h // (H // K)`` , in the same group order the model uses,
    and the result is float32 ``[rows, H, T, C]`` .

    The contraction is a plain batched GEMM over the *merged* queries: the head axis is ordered
    by ``(kv_head, repetition)`` , so the repetition axis can be folded into the row axis and
    each query-head group becomes a GEMM with the key page it reads.
    The fold is what makes the shared page readable without a broadcast -- a broadcast form must
    expand the key page along the repetition axis and materialize that expansion before the
    multiplication, i.e. a full extra copy of the page for each page and each layer, and a
    decode step pays that cost once per cached page.

    Use ``torch.matmul`` instead of ``einsum`` : with this GQA contraction, the matmul path is a
    single fused kernel launch that cuBLAS streams as a GEMM, whereas einsum lowers to a
    sequence of reshape/permute/matmul calls whose intermediate allocations add up across every
    page of every layer.
    """
    rows, heads, query_length, head_dimension = query.shape
    kv_heads = key.size(1)
    repetitions = heads // kv_heads
    tokens = key.size(2)
    if grouped_query is None:
        if query.dtype != torch.float32:
            query = query.to(torch.float32)
        grouped = query.reshape(rows * kv_heads, repetitions * query_length, head_dimension)
    else:
        grouped = grouped_query
    if key.dtype != torch.float32:
        key = key.to(torch.float32)
    page = key.transpose(-2, -1).reshape(rows * kv_heads, head_dimension, tokens)
    scores = torch.bmm(grouped, page)
    scores.mul_(scale)
    return scores.reshape(rows, heads, query_length, tokens)


def _grouped_partial(weights: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    r"""Contract the weights ``[rows, H, T, C]`` with the values ``[rows, K, C, D]``."""
    rows, heads, query_length, tokens = weights.shape
    kv_heads = value.size(1)
    head_dimension = value.size(3)
    repetitions = heads // kv_heads
    grouped = weights.reshape(rows * kv_heads, repetitions * query_length, tokens)
    if value.dtype != torch.float32:
        value = value.to(torch.float32)
    page = value.reshape(rows * kv_heads, tokens, head_dimension)
    partial = torch.bmm(grouped, page)
    return partial.reshape(rows, heads, query_length, head_dimension)


def _validate_chunk(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> None:
    if key.dim() != 4 or value.shape != key.shape:
        raise ValueError(
            "paged attention chunks must be matching [rows, kv_heads, tokens, dim] pairs"
        )
    rows, heads, _, head_dimension = query.shape
    if key.size(0) != rows or key.size(3) != head_dimension:
        raise ValueError("paged attention chunk rows and head dimension must match the query")
    if heads % key.size(1):
        raise ValueError("query head count must be a multiple of the chunk kv head count")


def _streamed_rates(rates: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    """Broadcast per-head decay rates to a float32 tensor of shape ``[1, H, 1, 1]``."""

    if rates is None:
        return None
    if rates.device != device or rates.dtype != torch.float32:
        rates = rates.to(device=device, dtype=torch.float32)
    return rates.view(1, -1, 1, 1) if rates.dim() == 1 else rates


def _apply_recency(
    scores: torch.Tensor,
    recency: torch.Tensor | None,
    rates: torch.Tensor | None,
) -> torch.Tensor:
    r"""
    Subtract ``rate_h * log1p(distance)`` from a chunk of scores.

    ``scores`` is float32 ``[rows, heads, queries, tokens]`` and ``recency`` is a position-only
    magnitude with the same shape broadcast across heads. This is exactly the term that dense
    attention adds to its mask, so the streaming and dense paths agree numerically.
    """

    if recency is None:
        return scores
    if rates is None:
        raise ValueError("a page carrying a recency term requires per-head rates")
    if rates.dim() == 1:
        if rates.device != scores.device or rates.dtype != torch.float32:
            rates = rates.to(device=scores.device, dtype=torch.float32)
        rates = rates.view(1, -1, 1, 1)
    elif rates.device != scores.device or rates.dtype != torch.float32:
        rates = rates.to(device=scores.device, dtype=torch.float32)
    if rates.numel() != scores.size(1):
        raise ValueError(
            f"recency_rates must hold one rate per query head: got {rates.numel()} "
            f"for {scores.size(1)} heads"
        )
    if recency.dtype != torch.float32:
        recency = recency.to(torch.float32)
    return scores.sub_(recency * rates)


def _tile_skips(
    valid: Sequence[Sequence[int]],
    first: Sequence[Sequence[int]],
    ends: Sequence[int],
    tile_span: int,
    window: int | None,
) -> tuple[bool, ...]:
    r"""
    Per-tile skip flag, computed on host from absolute positions.

    Two absolute safe cases: a tile with no valid tokens left on any row (nothing to read), and
    a tile whose keys are all older than the sliding window of every row that has a token in the
    tile. Both make the mask cover the whole block, so skipping the tile entirely yields the
    same result as the read-then-mask path, just without reading and without scoring. The
    decision lives on host so tensors do not need to be synced to CPU between layers.
    """

    rows = len(valid)
    tiles = len(valid[0]) if rows else 0
    skips: list[bool] = []
    for index in range(tiles):
        empty = True
        for row in range(rows):
            if valid[row][index] > 0:
                empty = False
                break
        if empty:
            skips.append(True)
            continue
        if window is None:
            skips.append(False)
            continue
        excluded = True
        for row in range(rows):
            count = valid[row][index]
            if count <= 0:
                continue
            newest = first[row][index] + count - 1
            if newest >= ends[row] - window:
                excluded = False
                break
        skips.append(excluded)
    return tuple(skips)


def _streamed_attention(
    query: torch.Tensor,
    chunks: Iterable[PagedKVChunk],
    *,
    scale: float,
    top_k: int | None = None,
    recency_rates: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""
    Softmax attention over one-page-sized chunks uses online softmax.

    Only one running max, one running denominator, and one output accumulator are carried across
    chunks, so peak memory scales with a page rather than with the whole history. ``chunks``
    must already be key-ordered and masked by ``keep`` everywhere a query might not see a key.
    """
    rows, heads, query_length, head_dimension = query.shape
    recency_rates = _streamed_rates(recency_rates, query.device)
    if top_k is not None:
        return _top_k_streamed_attention(
            query,
            chunks,
            scale=scale,
            top_k=top_k,
            recency_rates=recency_rates,
        )
    output_dtype = query.dtype
    if query.dtype != torch.float32:
        query = query.to(torch.float32)
    running_max: torch.Tensor | None = None
    running_sum = torch.zeros((rows, heads, query_length), device=query.device, dtype=torch.float32)
    accumulator = torch.zeros(
        (rows, heads, query_length, head_dimension),
        device=query.device,
        dtype=torch.float32,
    )
    chunk_iterator = iter(chunks)
    first_chunk = next(chunk_iterator, None)
    grouped_query: torch.Tensor | None = None
    if first_chunk is not None:
        _validate_chunk(query, first_chunk[0], first_chunk[1])
        kv_heads = first_chunk[0].size(1)
        repetitions = heads // kv_heads
        grouped_query = query.reshape(rows * kv_heads, repetitions * query_length, head_dimension)
    first_only = () if first_chunk is None else (first_chunk,)
    for key, value, keep, recency in chain(first_only, chunk_iterator):
        _validate_chunk(query, key, value)
        scores = _grouped_scores(query, key, scale, grouped_query)
        if keep is not None:
            scores = scores.masked_fill_(~keep, float("-inf"))
        scores = _apply_recency(scores, recency, recency_rates)
        if running_max is None:
            updated_max = scores.amax(dim=-1)
            shift = updated_max.clamp_min(torch.finfo(torch.float32).min)
            weights = scores.sub_(shift[..., None]).exp_()
            running_sum = weights.sum(dim=-1)
            accumulator = _grouped_partial(weights, value)
            running_max = updated_max
            continue
        updated_max = torch.maximum(running_max, scores.amax(dim=-1))
        shift = updated_max.clamp_min(torch.finfo(torch.float32).min)
        rescale = torch.exp(running_max - shift)
        weights = scores.sub_(shift[..., None]).exp_()
        running_sum.mul_(rescale).add_(weights.sum(dim=-1))
        accumulator.mul_(rescale[..., None]).add_(_grouped_partial(weights, value))
        running_max = updated_max
    denominator = running_sum.clamp_min(torch.finfo(torch.float32).tiny)
    return (accumulator / denominator[..., None]).to(output_dtype)


def _top_k_streamed_attention(
    query: torch.Tensor,
    chunks: Iterable[PagedKVChunk],
    *,
    scale: float,
    top_k: int,
    recency_rates: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Exact top-k attention that never materializes history."""

    _, heads, _, head_dimension = query.shape
    output_dtype = query.dtype
    recency_rates = _streamed_rates(recency_rates, query.device)
    if query.dtype != torch.float32:
        query = query.to(torch.float32)
    best_scores: torch.Tensor | None = None
    best_values: torch.Tensor | None = None
    for key, value, keep, recency in chunks:
        _validate_chunk(query, key, value)
        scores = _grouped_scores(query, key, scale)
        if keep is not None:
            scores = scores.masked_fill(~keep, float("-inf"))
        scores = _apply_recency(scores, recency, recency_rates)
        chunk_scores, indices = scores.topk(min(top_k, scores.size(-1)), dim=-1)
        chunk_values = _gather_values(value, indices, heads)
        merged_scores = (
            chunk_scores if best_scores is None else torch.cat((best_scores, chunk_scores), dim=-1)
        )
        merged_values = (
            chunk_values if best_values is None else torch.cat((best_values, chunk_values), dim=-2)
        )
        best_scores, chosen = merged_scores.topk(min(top_k, merged_scores.size(-1)), dim=-1)
        gather_index = chosen[..., None].expand(-1, -1, -1, -1, head_dimension)
        best_values = merged_values.gather(-2, gather_index)
    if best_scores is None or best_values is None:
        raise ValueError("top_k attention requires at least one key")
    finite = torch.isfinite(best_scores)
    peak = best_scores.amax(dim=-1, keepdim=True)
    peak = torch.where(peak.isfinite(), peak, torch.zeros_like(peak))
    weights = torch.where(finite, torch.exp(best_scores - peak), torch.zeros_like(best_scores))
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    output = torch.einsum("bhtk,bhtkd->bhtd", weights, best_values)
    return output.to(output_dtype)


def _streamed_tile_attention(
    query: torch.Tensor,
    chunks: Iterable[PagedKVChunk],
    *,
    scale: float,
    recency_rates: torch.Tensor | None = None,
    suffix_tile: PagedKVChunk | None = None,
) -> torch.Tensor:
    r"""
    Softmax attention over multi-page tiles with online softmax.

    Unlike ``_streamed_attention`` , a chunk packs multiple pages: the score tensor gains a
    ``pages`` axis and softmax takes max/sum over *two* axes (``pages`` and ``block`` ) at once,
    so the batch size of each GEMM grows with ``pages`` while the number of torch calls stays
    the same. Peak memory therefore scales with a tile -- a configuration constant, not the
    context length.

    The K/V multiplication needs no copy: keys/values already have the contiguous layout
    ``[rows, pages, kv, block, dim]`` from the two gathers in ``_read_tile_pages`` , and the
    head axis is the batch axis so ``torch.matmul`` takes it directly. Queries are expanded
    along the ``pages`` axis; with decode (``queries = 1``) that expansion is only a few tens of
    KiB, and ``_tile_pages`` lowers the pages per tile when ``queries`` is large so it stays
    bounded.
    """

    rows, heads, query_length, head_dimension = query.shape
    rates = _streamed_rates(recency_rates, query.device)
    output_dtype = query.dtype
    if query.dtype != torch.float32:
        query = query.to(torch.float32)
    running_max: torch.Tensor | None = None
    running_sum = torch.zeros((rows, heads, query_length), device=query.device, dtype=torch.float32)
    accumulator = torch.zeros(
        (rows, heads, query_length, head_dimension),
        device=query.device,
        dtype=torch.float32,
    )
    grouped_query: torch.Tensor | None = None
    rates6: torch.Tensor | None = None
    kv_heads = 0
    repetitions = 0
    for key, value, keep, recency in chunks:
        pages = key.size(1)
        kv_heads = key.size(2)
        block = key.size(3)
        if grouped_query is None:
            if heads % kv_heads:
                raise ValueError(
                    f"query heads must be a multiple of kv heads: got {heads} heads "
                    f"for {kv_heads} kv heads"
                )
            repetitions = heads // kv_heads
            grouped_query = query.reshape(
                rows * kv_heads, repetitions * query_length, head_dimension
            )
            if rates is not None:
                rates6 = rates.view(1, 1, kv_heads, repetitions, 1, 1)
        if key.dtype != torch.float32:
            key = key.to(torch.float32)
        if value.dtype != torch.float32:
            value = value.to(torch.float32)
        query_batch = grouped_query.view(
            rows, 1, kv_heads, repetitions * query_length, head_dimension
        )
        if pages > 1:
            query_batch = query_batch.expand(
                rows, pages, kv_heads, repetitions * query_length, head_dimension
            )
        scores = torch.matmul(query_batch, key.transpose(-1, -2))
        scores.mul_(scale)
        scores6 = scores.view(rows, pages, kv_heads, repetitions, query_length, block)
        if keep is not None:
            scores6.masked_fill_(~keep, float("-inf"))
        if recency is not None and rates6 is not None:
            scores6.addcmul_(recency, rates6, value=-1.0)
        tile_max = scores6.amax(dim=(1, 5)).reshape(rows, heads, query_length)
        if running_max is None:
            shift = tile_max.clamp_min(torch.finfo(torch.float32).min)
            weights = scores6.sub_(
                shift.view(rows, 1, kv_heads, repetitions, query_length, 1)
            ).exp_()
            running_sum = weights.sum(dim=(1, 5)).reshape(rows, heads, query_length)
            accumulator = _tile_partial(
                weights, value, rows, pages, kv_heads, repetitions, query_length, head_dimension
            )
            running_max = tile_max
            continue
        updated_max = torch.maximum(running_max, tile_max)
        shift = updated_max.clamp_min(torch.finfo(torch.float32).min)
        rescale = torch.exp(running_max - shift)
        weights = scores6.sub_(shift.view(rows, 1, kv_heads, repetitions, query_length, 1)).exp_()
        running_sum.mul_(rescale).add_(weights.sum(dim=(1, 5)).reshape(rows, heads, query_length))
        accumulator.mul_(rescale[..., None]).add_(
            _tile_partial(
                weights, value, rows, pages, kv_heads, repetitions, query_length, head_dimension
            )
        )
        running_max = updated_max
    if suffix_tile is not None:
        suffix_key, suffix_value, suffix_keep, suffix_recency = suffix_tile
        if (
            query_length != 1
            or suffix_key.size(1) != 1
            or suffix_key.size(3) != 1
            or suffix_keep is not None
            or suffix_recency is not None
        ):
            raise ValueError("suffix_tile fast path expects a single unmasked token")
        if suffix_key.dtype != torch.float32:
            suffix_key = suffix_key.to(torch.float32)
            suffix_value = suffix_value.to(torch.float32)
        if suffix_value.dtype != torch.float32:
            suffix_value = suffix_value.to(torch.float32)
        kv_heads = suffix_key.size(2)
        if not kv_heads or heads % kv_heads:
            raise ValueError(
                f"query heads must be a multiple of kv heads: got {heads} heads "
                f"for {kv_heads} kv heads"
            )
        repetitions = heads // kv_heads
        query_view = query.reshape(rows, kv_heads, repetitions, head_dimension)
        key_view = suffix_key.reshape(rows, kv_heads, head_dimension)
        value_view = suffix_value.reshape(rows, kv_heads, head_dimension)
        scores = torch.matmul(query_view, key_view.unsqueeze(-1)).squeeze(-1)
        scores.mul_(scale)
        scores = scores.reshape(rows, heads, 1)
        if running_max is None:
            values = value_view.unsqueeze(2).expand(rows, kv_heads, repetitions, head_dimension)
            return values.reshape(rows, heads, 1, head_dimension).to(output_dtype)
        updated_max = torch.maximum(running_max, scores)
        rescale = torch.exp(running_max - updated_max)
        weight = torch.exp(scores - updated_max)
        running_sum.mul_(rescale).add_(weight)
        update = (weight.view(rows, kv_heads, repetitions, 1) * value_view.unsqueeze(2)).reshape(
            rows, heads, head_dimension
        )
        accumulator.mul_(rescale.unsqueeze(-1)).add_(update.unsqueeze(2))
        running_max = updated_max
    denominator = running_sum.clamp_min(torch.finfo(torch.float32).tiny)
    return (accumulator / denominator[..., None]).to(output_dtype)


def _tile_partial(
    weights: torch.Tensor,
    value: torch.Tensor,
    rows: int,
    pages: int,
    kv_heads: int,
    repetitions: int,
    query_length: int,
    head_dimension: int,
) -> torch.Tensor:
    r"""
    Multiply weights by values for the whole tile, accumulating the ``pages`` axis.

    Both ``weights`` and ``value`` are already in contiguous layout ``[rows, pages, kv, ...]`` ,
    so the first two ``reshape`` calls (folding ``pages*kv`` into the batch axis, folding
    ``repetition*queries`` into the row axis) are free views and ``torch.bmm`` gets the largest
    possible batch. The result ``[rows, pages, head, queries, head_dim]`` is then summed over
    the ``pages`` axis -- a small tensor, proportional to ``rows * heads * queries * head_dim``
    rather than the context.
    """

    grouped = weights.view(rows * pages * kv_heads, repetitions * query_length, weights.size(-1))
    packed_value = value.reshape(rows * pages * kv_heads, weights.size(-1), head_dimension)
    partial = torch.bmm(grouped, packed_value)
    if pages == 1:
        return partial.view(rows, kv_heads * repetitions, query_length, head_dimension)
    return (
        partial.view(rows, pages, kv_heads, repetitions * query_length, head_dimension)
        .sum(dim=1)
        .view(rows, kv_heads * repetitions, query_length, head_dimension)
    )


def _gather_values(value: torch.Tensor, indices: torch.Tensor, heads: int) -> torch.Tensor:
    r"""Expand the values ``[rows, K, C, D]`` and gather ``[rows, H, T, top_k, D]``."""
    rows, kv_heads, tokens, head_dimension = value.shape
    repetitions = heads // kv_heads
    value_expanded = (
        value.unsqueeze(2)
        .expand(-1, -1, repetitions, -1, -1)
        .reshape(rows, heads, tokens, head_dimension)
    )
    selected_indices = indices.reshape(rows, heads, -1).unsqueeze(-1)
    selected_indices = selected_indices.expand(-1, -1, -1, head_dimension)
    gathered = value_expanded.gather(2, selected_indices)
    return gathered.reshape(*indices.shape, head_dimension)
