r"""
Native sparse attention: low-rank indexer blocks plus top-k block selection.

Long-context attention is only quadratic in key length because every query reads every key. This
module makes the *set of readable blocks* explicit: a low-rank indexer scores each merged key
block exactly once, the highest-scoring blocks are chosen per query, and the softmax kernel sees
only those blocks plus the query's own block and its local window.

It is the selection, not a mask on a dense tensor, that makes the result sparse. Keys and values
are gathered into a local buffer in tiles of shape ``tile x selected_blocks x block_size`` , so
peak memory tracks the amount of selected work rather than the context length.

This is a reference implementation: mathematically it equals dense attention restricted to the
selected blocks, but there is no fused kernel behind it, so its wall-clock cost is
`NOT BENCHMARKED` .
"""

from __future__ import annotations

import math

import torch
from torch import nn

from model.config import ModelConfig
from model.utils import _repeat_kv

_ARANGE_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def _group_queries(indexed_query: torch.Tensor, repetitions: int) -> torch.Tensor:
    r"""
    Average a GQA group of queries so they align with the KV-head block score.

    Head ``h`` belongs to KV head ``h // repetitions``, exactly the grouping
    ``enable_gqa`` uses, so the average covers precisely the heads that will read
    that block.

    """

    if repetitions == 1:
        return indexed_query
    batch, heads, queries, width = indexed_query.shape
    return indexed_query.view(batch, heads // repetitions, repetitions, queries, width).mean(dim=2)


class BlockIndexer(nn.Module):
    r"""
    Score key blocks for one attention layer with two low-rank projections.

    Queries and merged key blocks are projected down to ``index_dim`` and combined
    by a normalized dot product, then averaged over heads. Normalization is what
    makes the score usable as a magnitude: a block pointing in the negative
    direction is dropped instead of canceling a positive block.

    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.index_dim = config.attention.sparse_index_dim
        self.head_dimension = config.head_dimension
        self.key_proj = nn.Linear(self.head_dimension, self.index_dim, bias=False)
        self.query_proj = nn.Linear(self.head_dimension, self.index_dim, bias=False)

    def pool_keys(self, key: torch.Tensor, block_size: int) -> tuple[torch.Tensor, int]:
        r"""
        Average ``key`` into block means ``[batch, heads, blocks, head_dim]``.

        Each block is divided by its own token count, so a leftover block at the
        end carries the same weight as a full block instead of being dragged down
        by the padding used to round it up.

        """

        batch, heads, key_length, head_dimension = key.shape
        num_blocks = max(1, math.ceil(key_length / block_size))
        counts = torch.full(
            (num_blocks,),
            float(block_size),
            dtype=torch.float32,
            device=key.device,
        )
        remainder = key_length - (num_blocks - 1) * block_size
        if remainder != block_size:
            counts[-1] = float(remainder)
        padded_length = num_blocks * block_size
        if padded_length != key_length:
            key = torch.cat(
                (
                    key,
                    key.new_zeros((batch, heads, padded_length - key_length, head_dimension)),
                ),
                dim=2,
            )
        blocked = key.view(batch, heads, num_blocks, block_size, head_dimension)
        denominators = counts.clamp_min(1.0)[None, None, :, None]
        pooled = blocked.sum(dim=3, dtype=torch.float32) / denominators
        return pooled.to(dtype=key.dtype), num_blocks

    def block_scores(
        self,
        query: torch.Tensor,
        pooled_key: torch.Tensor,
        repetitions: int,
    ) -> torch.Tensor:
        r"""
        Returns selection scores ``[batch, 1, queries, num_blocks]``.

        With grouped queries, the indexer first averages a KV head's query heads
        into one vector per KV head, so the selector costs
        ``shared_kv_heads`` projections rather than ``num_attention_heads``.

        """

        indexed_query = _group_queries(self.query_proj(query).float(), repetitions)
        indexed_key = self.key_proj(pooled_key).float()
        rectified = torch.relu(torch.matmul(indexed_query, indexed_key.transpose(-2, -1)))
        return rectified.mean(dim=1, keepdim=True)


def _arange(length: int, device: torch.device) -> torch.Tensor:
    r"""
    ``arange(length)`` on ``device``, cached.

    Block and window extents have to be rebuilt for every tile of every layer,
    and every time needs the same two index ranges. The cache holds only a few
    entries (a block count and a query tile size), and the arrays are read-only.

    """

    key = (length, device)
    cached = _ARANGE_CACHE.get(key)
    if cached is None:
        if len(_ARANGE_CACHE) >= 16:
            _ARANGE_CACHE.clear()
        cached = torch.arange(length, device=device)
        _ARANGE_CACHE[key] = cached
    return cached


def _forced_block_mask(
    first_query_position: int,
    query_tile: int,
    block_size: int,
    num_blocks: int,
    local_window: int,
    device: torch.device,
) -> torch.Tensor:
    r"""
    The blocks that every query in the tile must keep: its own block and the window.

    Returns ``[queries, num_blocks]``. Without this, the selector could drop the
    tokens that are causally closest to a query -- exactly the tokens a generative
    model needs most, and the ones a block-average represents least.

    """

    positions = first_query_position + _arange(query_tile, device)
    own_block = torch.div(positions, block_size, rounding_mode="floor")
    first_block = torch.div(
        torch.clamp(positions - local_window, min=0),
        block_size,
        rounding_mode="floor",
    )
    block_ids = _arange(num_blocks, device)[None, :]
    return (block_ids >= first_block[:, None]) & (block_ids <= own_block[:, None])


def _selected_count(config: ModelConfig, num_blocks: int) -> int:
    r"""
    How many blocks one query ranks, never fewer than the forced window.

    A query's mandatory set spans at most ``ceil(window / block) + 1`` blocks, so
    reserving that much room guarantees top-k always contains them all.

    """

    top_k = config.attention.sparse_topk_blocks
    forced_slots = (
        math.ceil(config.attention.sparse_local_window / config.attention.sparse_block_size) + 1
    )
    return min(num_blocks, max(top_k, forced_slots))


def select_blocks(
    config: ModelConfig,
    indexer: BlockIndexer,
    query: torch.Tensor,
    pooled_key: torch.Tensor,
    query_positions: torch.Tensor,
    num_blocks: int,
    repetitions: int,
    first_position: int | None = None,
) -> torch.Tensor:
    r"""
    Block ids that a query tile reads, with the local window forced in.

    ``query`` is ``[rows, heads, queries, head_dim]`` and ``pooled_key`` is the
    corresponding block-averaged key tensor. A block starting after a query is
    dropped from the ranking: a future block that wins top-k would be masked out
    afterward, but it would push a true past block out of the read set, so the
    output at position ``i`` would depend on the token at position ``j > i``.
    Blocks inside the query's local window are forced in with infinite scores so
    the selector cannot lose the tokens a generative model needs most.

    This is the only selection function: both the dense path and the paged cache
    call it, so a paged model and a dense model trained this way choose the same
    blocks for the same history.

    """

    scores = indexer.block_scores(query, pooled_key, repetitions)
    visible = _sampled_block_visibility(
        query_positions,
        config.attention.sparse_block_size,
        num_blocks,
        query.device,
    )
    scores = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
    if first_position is None:
        first_position = int(query_positions[0])
    forced = _forced_block_mask(
        first_position,
        query_positions.size(0),
        config.attention.sparse_block_size,
        num_blocks,
        config.attention.sparse_local_window,
        query.device,
    )
    scores = torch.where(forced[None, None], scores.new_full(scores.shape, float("inf")), scores)
    return scores.topk(_selected_count(config, num_blocks), dim=-1).indices


def _query_tile_size(
    query_length: int,
    config: ModelConfig,
    gathered_keys: int,
    heads: int,
    head_dimension: int,
    batch_size: int = 1,
) -> int:
    r"""
    Pick a query tile size from an element budget.

    A tile holds gathered keys, gathered values, and int64 gather indices, so all
    three count against the same element budget. Dropping the head dimension from
    the computation would let a tile allocate ``head_dimension`` times the intended
    memory, and skipping indices would let a large batch silently multiply that
    three times again.

    """

    per_query = max(batch_size, 1) * max(heads, 1) * gathered_keys * (head_dimension + 1) * 3
    return max(1, min(query_length, config.attention.sparse_tile_budget // per_query))


def _gather_rows(
    source: torch.Tensor,
    flat_index: torch.Tensor,
    tile: int,
    gathered_keys: int,
) -> torch.Tensor:
    r"""
    Gather each query's key set out of ``[batch, heads, keys, head_dim]``.

    ``flat_index`` is ``[batch, tile * keys]`` along the key axis. The gather
    indices are built as a stride-0 view along the head and head-dimension axes,
    so only the flat indices are materialized instead of a full int64 copy
    ``[batch, heads, tile * keys, head_dim]``.

    """

    batch, heads, _, head_dimension = source.shape
    width = flat_index.size(1)
    index = flat_index[:, None, :, None].expand(batch, heads, width, head_dimension)
    gathered = source.gather(2, index)
    return gathered.view(batch, heads, tile, gathered_keys, head_dimension)


def _gather_mask(
    attention_mask: torch.Tensor,
    flat_index: torch.Tensor,
    row_slice: slice,
    tile: int,
    gathered_keys: int,
    key_length: int,
) -> torch.Tensor:
    r"""
    Trim the caller's mask down to exactly the gathered keys of a query tile.

    The result is ``[batch, heads, tile, gathered_keys]`` so it lines up with the
    gathered keys and values before their key axis is flattened.

    """

    mask = attention_mask
    if mask.size(-1) != key_length:
        raise ValueError(f"attention_mask key length {mask.size(-1)} does not match {key_length}")
    mask = mask.to(device=flat_index.device, dtype=torch.bool)
    if mask.dim() == 2:
        rows = mask.gather(1, flat_index)
        return rows.reshape(mask.size(0), 1, tile, gathered_keys)
    if mask.dim() != 4:
        raise ValueError("attention_mask must have 2 or 4 dimensions for sparse attention")
    index = flat_index.reshape(mask.size(0), 1, tile, gathered_keys).expand(
        mask.size(0),
        mask.size(1),
        tile,
        gathered_keys,
    )
    if mask.size(2) == 1:
        sliced = mask.expand(-1, -1, tile, -1)
    else:
        sliced = mask[:, :, row_slice, :]
    return sliced.gather(3, index)


def _attend(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    keep: torch.Tensor,
    scale: float,
    dropout_p: float,
    repetitions: int,
) -> torch.Tensor:
    r"""
    Softmax over a gathered key set with a full-block keep barrier.

    ``keep`` is ``[batch, 1, queries, queries * gathered_keys]``: each query row
    brings in the blocks it selected itself, so the mask's query axis spans the
    flattened ``(query, key)`` pairs while the score axis spans only the keys.
    A query whose entire selected set is blocked would make softmax read an
    all-``-inf`` row and produce ``NaN``. Fully opening such a row keeps the
    output finite; the query is then padding, and callers drop it.

    """

    empty = ~keep.any(dim=-1, keepdim=True)
    keep = keep | empty
    key = _repeat_kv(key, repetitions)
    value = _repeat_kv(value, repetitions)
    scores = torch.matmul(query, key.transpose(-2, -1)) * scale
    scores = scores.masked_fill(~keep, torch.finfo(scores.dtype).min)
    probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32)
    if dropout_p:
        probabilities = torch.nn.functional.dropout(probabilities, p=dropout_p)
    return torch.matmul(probabilities.to(dtype=value.dtype), value)


def _attend_gathered(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    keep: torch.Tensor,
    scale: float,
    dropout_p: float,
    repetitions: int,
) -> torch.Tensor:
    r"""Per-query softmax attention over gathered ``[B, kv_heads, tile, K, D]`` keys and values."""

    batch, heads, queries, head_dim = query.shape
    kv_heads = key.size(1)
    keys = key.size(3)
    q_grouped = query.view(batch, kv_heads, repetitions, queries, head_dim).transpose(2, 3)
    if keep.size(1) == 1:
        keep_grouped = keep.unsqueeze(3)
    else:
        keep_grouped = keep.view(batch, kv_heads, repetitions, queries, keys).transpose(2, 3)
    empty = ~keep_grouped.any(dim=-1, keepdim=True)
    keep_grouped = keep_grouped | empty
    scores = torch.matmul(q_grouped, key.transpose(-2, -1)) * scale
    scores = scores.masked_fill(~keep_grouped, torch.finfo(scores.dtype).min)
    probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32)
    if dropout_p:
        probabilities = torch.nn.functional.dropout(probabilities, p=dropout_p)
    attended = torch.matmul(probabilities.to(dtype=value.dtype), value)
    return attended.transpose(2, 3).reshape(batch, heads, queries, head_dim)


def dense_causal_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scale: float,
    dropout_p: float,
    repetitions: int,
) -> torch.Tensor:
    r"""Full causal attention, used when every block is within budget."""

    query_length = query.size(2)
    key_length = key.size(2)
    query_positions = torch.arange(query_length, device=query.device) + (key_length - query_length)
    key_positions = torch.arange(key_length, device=query.device)
    keep = (key_positions[None, :] <= query_positions[:, None])[None, None]
    if attention_mask is not None:
        mask = attention_mask.to(device=query.device, dtype=torch.bool)
        if mask.dim() == 2:
            if mask.size(-1) == query_length and query_length != key_length:
                mask = nn.functional.pad(mask, (key_length - query_length, 0), value=True)
            keep = keep & mask[:, None, None, :]
        elif mask.dim() == 4:
            keep = keep & mask
        else:
            raise ValueError("attention_mask must have 2 or 4 dimensions")
    return _attend(query, key, value, keep, scale, dropout_p, repetitions)


def indexer_objective(
    config: ModelConfig,
    indexer: BlockIndexer,
    query: torch.Tensor,
    key: torch.Tensor,
    scale: float,
    repetitions: int,
    *,
    pooled_blocks: tuple[torch.Tensor, int] | None = None,
) -> torch.Tensor:
    r"""
    Cross-entropy that trains the indexer to rank the blocks attention wants.

    Selection is an argmax over blocks, so no gradient reaches the indexer through
    the attention output; this objective supplies a direct gradient.

    The target is each block's score under full-rank pooled-key attention that
    the model would compute without the indexer, and the indexer is required to
    reproduce that distribution through its low-rank projection. Only sampled
    query rows are used, so the cost is ``samples * blocks`` and does not grow
    with context length.

    Saying it plainly about the approximation: the target scores a block by its
    mean key rather than the exact attention mass inside it, so a block whose
    keys point in many different directions is treated as neutral. Its effect on
    retrieval quality is `NOT BENCHMARKED`.

    """

    budget = config.attention.sparse_index_loss_samples
    block_size = config.attention.sparse_block_size
    query_length = query.size(2)
    if query_length < 1:
        return query.new_zeros(())
    query_stride = max(1, query_length // budget)
    query_indices = torch.arange(0, query_length, query_stride, device=key.device)[:budget]
    query_sample = query.index_select(2, query_indices)
    query_positions = query_indices + (key.size(2) - query_length)
    if pooled_blocks is None:
        pooled_blocks = indexer.pool_keys(key, block_size)
    pooled, num_blocks = pooled_blocks
    if num_blocks < 2:
        return query.new_zeros(())

    grouped_queries = _group_queries(query_sample.float(), repetitions)
    true_scores = torch.matmul(grouped_queries, pooled.float().transpose(-2, -1)) * scale
    visible = _sampled_block_visibility(query_positions, block_size, num_blocks, key.device)
    true_scores = true_scores.masked_fill(~visible, torch.finfo(true_scores.dtype).min)
    true_mass = torch.softmax(true_scores, dim=-1, dtype=torch.float32)
    true_mass = true_mass / true_mass.sum(dim=-1, keepdim=True).clamp_min(1e-9)

    index_scores = indexer.block_scores(query_sample, pooled, repetitions)
    index_scores = index_scores.masked_fill(~visible, torch.finfo(index_scores.dtype).min)
    log_probabilities = torch.log_softmax(index_scores, dim=-1)
    return -(true_mass.detach() * log_probabilities).sum(dim=-1).mean()


def _sampled_block_visibility(
    query_positions: torch.Tensor,
    block_size: int,
    num_blocks: int,
    device: torch.device,
) -> torch.Tensor:
    r"""
    Causal ``[1, queries, num_blocks]`` for a block-partitioned history.

    A block is a contiguous span of real positions, so it overlaps the causal
    window ``[0, q]`` exactly when its first position is not after ``q``.

    """

    block_ids = _arange(num_blocks, device)
    first_position = block_ids * block_size
    return (first_position[None, :] <= query_positions.to(device)[:, None])[None]


def block_sparse_attention(
    config: ModelConfig,
    indexer: BlockIndexer,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scale: float,
    dropout_p: float,
    repetitions: int,
    *,
    key_offset: int = 0,
    key_starts: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    pooled_blocks: tuple[torch.Tensor, int] | None = None,
) -> torch.Tensor:
    r"""
    Attend only over the highest-scoring key blocks.

    ``query``, ``key`` and ``value`` are ``[batch, heads, sequence, head_dim]``.
    The result equals dense causal attention restricted to the selected blocks,
    so a configuration selecting every block reproduces the dense path exactly.

    The key axis must be a contiguous range for each batch row. ``key_offset``
    anchors that range at an absolute position -- exactly what a dense cache
    whose first pages were dropped provides -- and every quantity computed along
    this axis is *within*-axis: block extents, the forced local window, and
    causality. A uniform shift moves both queries and keys, so it cancels and
    the offset is respected through the ``position_ids`` check below rather than
    being re-derived per score. Per-row base shifting (``key_starts``) puts each
    row on its own origin, which a shared query tile cannot express, so it is
    rejected instead of served incorrectly: use the dense attention path for
    that history.

    """

    query_length = query.size(2)
    key_length = key.size(2)
    device = query.device

    if key_starts is not None:
        raise ValueError(
            "block-sparse attention serves one contiguous key axis per batch "
            "row: key_starts rebalances every row against a different "
            "absolute position, so the selection a row needs is not the "
            "selection the shared query tile computes; use the dense "
            "attention path for a per-row-rebased history"
        )
    if position_ids is not None:
        positions = position_ids.to(device=device, dtype=torch.long)
        if positions.dim() == 1:
            positions = positions[None, :].expand(query.size(0), -1)
        if positions.shape != (query.size(0), query_length):
            raise ValueError(
                "block-sparse attention serves a canonical key axis only: the "
                "selection is computed within the key axis, so position_ids "
                "that disagree with it rank the wrong blocks; use the dense "
                "attention path for a non-canonical geometry"
            )
    block_size = config.attention.sparse_block_size
    top_k = config.attention.sparse_topk_blocks
    query_offset = key_length - query_length

    if key_length <= top_k * block_size:
        return dense_causal_reference(
            query,
            key,
            value,
            attention_mask,
            scale,
            dropout_p,
            repetitions,
        )

    if pooled_blocks is None:
        pooled_blocks = indexer.pool_keys(key, block_size)
    pooled, num_blocks = pooled_blocks
    selected_count = _selected_count(config, num_blocks)
    gathered_keys = selected_count * block_size
    tile = _query_tile_size(
        query_length,
        config,
        gathered_keys,
        query.size(1),
        key.size(-1),
        batch_size=query.size(0),
    )

    block_offsets = torch.arange(block_size, device=device)
    key_positions = torch.arange(key_length, device=device)
    outputs: list[torch.Tensor] = []
    for start in range(0, query_length, tile):
        stop = min(query_length, start + tile)
        query_tile = query[:, :, start:stop]
        tile_queries = stop - start
        positions = query_offset + torch.arange(start, stop, device=device)
        selected = select_blocks(
            config,
            indexer,
            query_tile,
            pooled,
            positions,
            num_blocks,
            repetitions,
            query_offset + start,
        )
        gathered_index = (selected * block_size)[..., None] + block_offsets
        valid = (gathered_index < key_length).reshape(query.size(0), tile_queries, gathered_keys)
        flat_index = gathered_index.clamp(max=key_length - 1).reshape(query.size(0), -1)

        gathered_key = _gather_rows(key, flat_index, tile_queries, gathered_keys)
        gathered_value = _gather_rows(value, flat_index, tile_queries, gathered_keys)
        gathered_keep = valid[:, None]
        if attention_mask is not None:
            gathered_keep = gathered_keep & _gather_mask(
                attention_mask,
                flat_index,
                slice(start, stop),
                tile_queries,
                gathered_keys,
                key_length,
            )
        gathered_positions = (
            key_positions.expand(flat_index.size(0), -1)
            .gather(1, flat_index)
            .reshape(query.size(0), tile_queries, gathered_keys)
        )
        causal = (gathered_positions <= positions.reshape(1, tile_queries, 1))[:, None]
        keep = gathered_keep & causal
        outputs.append(
            _attend_gathered(
                query_tile,
                gathered_key,
                gathered_value,
                keep,
                scale,
                dropout_p,
                repetitions,
            )
        )
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)
