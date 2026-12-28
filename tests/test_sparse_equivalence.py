r"""
Tests for block-sparse attention equivalence against a dense reference.

`model.sparse.block_sparse_attention` claims to be exactly the dense causal attention restricted
to the selected blocks. These tests check that claim directly instead of going through the
serving layer:

- the sparse path matches `dense_causal_reference` on exactly the blocks `select_blocks` chose,
across different head counts and block sizes;
- it still holds when the query tile budget forces multiple tiles per call, because a tile's
selection depends only on its own query;
- it still holds under a padded key mask;
- the selection always keeps the query's own block and its local window, and never spends a slot
on a future block while a visible block remains;
- a history that fits the top-k budget takes the dense path.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from model.attention import LensAttention
from model.config import (
    AttentionConfig,
    ModelConfig,
    RecencyConfig,
)
from model.sparse import (
    dense_causal_reference,
    select_blocks,
)

_SEED = 7


def _config(**overrides: Any) -> ModelConfig:
    values: dict[str, Any] = {
        "vocab_size": 64,
        "hidden_size": 32,
        "num_layers": 1,
        "num_attention_heads": 4,
        "shared_kv_heads": 2,
        "head_dimension": 8,
        "intermediate_size": 32,
        "max_context_length": 1024,
        "embedding_dropout": 0.0,
        "residual_dropout": 0.0,
        "recency": RecencyConfig(mode="none"),
        "attention": AttentionConfig(
            sparse_enable=True,
            sparse_block_size=4,
            sparse_topk_blocks=2,
            sparse_local_window=4,
            sparse_index_dim=8,
            sparse_tile_budget=1 << 30,
        ),
    }
    values.update(overrides)
    return ModelConfig(**values)


def _layer(config: ModelConfig, seed: int = _SEED) -> LensAttention:
    torch.manual_seed(seed)
    return LensAttention(config).eval()


def _tensors(
    layer: LensAttention, query_length: int, key_length: int, seed: int = 11
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    history = torch.randn(1, key_length, layer.hidden_size)
    query, key, value = layer._project(history, contiguous_value=True)
    return query[:, :, key_length - query_length :], key, value


def _selection(
    config: ModelConfig, layer: LensAttention, query: torch.Tensor, key: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, int]:
    r"""The block ids `select_blocks` returns, plus the merged key average."""

    indexer = layer.block_indexer
    assert indexer is not None
    block_size = config.attention.sparse_block_size
    query_length, key_length = query.size(2), key.size(2)
    pooled, num_blocks = indexer.pool_keys(key, block_size)
    positions = torch.arange(key_length - query_length, key_length, device=query.device)
    selected = select_blocks(
        config,
        indexer,
        query,
        pooled,
        positions,
        num_blocks,
        layer.repetitions,
    )
    return selected[0, 0], positions, num_blocks


def _restricted_reference(
    config: ModelConfig,
    layer: LensAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    selected: torch.Tensor,
    padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Dense causal attention restricted to the blocks `selected` names."""

    block_size = config.attention.sparse_block_size
    query_length, key_length = query.size(2), key.size(2)
    device = query.device
    query_positions = torch.arange(key_length - query_length, key_length, device=device)
    key_positions = torch.arange(key_length, device=device)
    num_blocks = max(1, math.ceil(key_length / block_size))
    membership = torch.zeros(query_length, num_blocks, dtype=torch.bool, device=device)
    membership.scatter_(1, selected, True)
    keep = (key_positions[None, :] <= query_positions[:, None])[None, None]
    keep = keep & membership[:, key_positions // block_size][None, None]
    if padding_mask is not None:
        keep = keep & padding_mask.to(device=device, dtype=torch.bool)[:, None, None, :]
    return dense_causal_reference(
        query,
        key,
        value,
        keep,
        layer._attention_scale(query),
        0.0,
        layer.repetitions,
    )


def test_the_sparse_path_equals_dense_attention_restricted_to_the_selection() -> None:
    r"""
    The reference is dense attention on exactly the blocks the indexer selected.

    Both paths attend to the same tokens, so they must match up to floating-point error
    regardless of how the indexer (random init) ranks the blocks highest.
    """

    config = _config()
    layer = _layer(config)
    query, key, value = _tensors(layer, query_length=48, key_length=48)
    selected, _, _ = _selection(config, layer, query, key)

    sparse = layer._sparse_attention(query, key, value, None, 0.0)
    reference = _restricted_reference(config, layer, query, key, value, selected)
    torch.testing.assert_close(sparse, reference, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    ("block_size", "key_length"),
    [(2, 32), (4, 32), (8, 64), (16, 64)],
)
def test_the_equivalence_holds_across_block_sizes(block_size: int, key_length: int) -> None:
    config = _config(
        attention=AttentionConfig(
            sparse_enable=True,
            sparse_block_size=block_size,
            sparse_topk_blocks=2,
            sparse_local_window=4,
            sparse_index_dim=8,
            sparse_tile_budget=1 << 30,
        )
    )
    layer = _layer(config)
    query, key, value = _tensors(layer, query_length=key_length, key_length=key_length)
    selected, _, _ = _selection(config, layer, query, key)

    sparse = layer._sparse_attention(query, key, value, None, 0.0)
    reference = _restricted_reference(config, layer, query, key, value, selected)
    torch.testing.assert_close(sparse, reference, rtol=1e-4, atol=1e-5)


def test_the_tile_budget_does_not_change_the_result() -> None:
    r"""
    A query's selection depends only on its own score, so tiles can be split.

    With a tile budget of 0 the tile size collapses to a single query, and the tiled call must
    reproduce the single-tile call: the forced window and the ranking are computed per query in
    both cases.
    """

    single = _config()
    tiled = _config(
        attention=AttentionConfig(
            sparse_enable=True,
            sparse_block_size=4,
            sparse_topk_blocks=2,
            sparse_local_window=4,
            sparse_index_dim=8,
            sparse_tile_budget=1,
        )
    )
    single_layer = _layer(single)
    tiled_layer = _layer(tiled)
    tiled_layer.load_state_dict(single_layer.state_dict())
    query, key, value = _tensors(single_layer, query_length=24, key_length=24)

    one_tile = single_layer._sparse_attention(query, key, value, None, 0.0)
    many_tiles = tiled_layer._sparse_attention(query, key, value, None, 0.0)
    torch.testing.assert_close(many_tiles, one_tile, rtol=1e-5, atol=1e-6)


def test_a_padding_mask_matches_the_dense_restricted_reference() -> None:
    r"""
    A padded key never enters a real query's softmax, as in the reference.

    The last eight tokens are padding. A *padded* query row whose entire selected set is blocked
    has no defined output on either path -- both guards of :func:`_attend` keep it finite, but
    they open that row up with different key sets -- so only the real query rows are compared,
    and padded rows are only required to stay finite.
    """

    config = _config()
    layer = _layer(config)
    query, key, value = _tensors(layer, query_length=48, key_length=48)
    key = key.clone()
    value = value.clone()
    key[:, :, 40:] = 0.0
    value[:, :, 40:] = 0.0
    mask = torch.zeros(1, 48, dtype=torch.bool)
    mask[:, :40] = True
    selected, _, _ = _selection(config, layer, query, key)

    sparse = layer._sparse_attention(query, key, value, mask, 0.0)
    reference = _restricted_reference(config, layer, query, key, value, selected, padding_mask=mask)
    assert torch.isfinite(sparse).all()
    torch.testing.assert_close(sparse[:, :, :40], reference[:, :, :40], rtol=1e-4, atol=1e-5)


def test_the_selection_keeps_the_own_block_and_the_local_window() -> None:
    r"""The mandatory blocks: the ones a generative model needs in every case."""

    config = _config()
    layer = _layer(config)
    block_size = config.attention.sparse_block_size
    window = config.attention.sparse_local_window
    query, key, _ = _tensors(layer, query_length=48, key_length=48)
    selected, positions, _ = _selection(config, layer, query, key)

    for row, position in enumerate(positions.tolist()):
        own = position // block_size
        first = max(0, position - window) // block_size
        chosen = set(selected[row].tolist())
        assert own in chosen
        assert set(range(first, own + 1)) <= chosen


def test_no_future_block_wins_a_slot_while_visible_blocks_remain() -> None:
    r"""
    Read causality of the selected set once there are more visible blocks than slots.

    The earliest queries have fewer visible blocks than top-k, so a future block that is masked
    could still take a slot; the output there is still correct because the mask hides the
    causality from it. From the first query with more visible blocks than slots onward, none of
    the blocks is a future block.
    """

    config = _config()
    layer = _layer(config)
    block_size = config.attention.sparse_block_size
    top_k = config.attention.sparse_topk_blocks
    query, key, _ = _tensors(layer, query_length=48, key_length=48)
    selected, positions, _ = _selection(config, layer, query, key)

    threshold = top_k * block_size - 1
    starts = selected[threshold:] * block_size
    torch.testing.assert_close(
        (starts <= positions[threshold:, None]).all(),
        torch.tensor(True),
    )


def test_a_history_that_fits_the_top_k_budget_takes_the_dense_path() -> None:
    r"""The boundary is documented: every block fits, so nothing is merged."""

    config = _config(
        attention=AttentionConfig(
            sparse_enable=True,
            sparse_block_size=4,
            sparse_topk_blocks=64,
            sparse_local_window=4,
            sparse_index_dim=8,
            sparse_tile_budget=1 << 30,
        )
    )
    layer = _layer(config)
    query, key, value = _tensors(layer, query_length=32, key_length=32)

    sparse = layer._sparse_attention(query, key, value, None, 0.0)
    reference = dense_causal_reference(
        query, key, value, None, layer._attention_scale(query), 0.0, layer.repetitions
    )
    torch.testing.assert_close(sparse, reference, rtol=1e-6, atol=1e-6)


def test_selecting_every_block_through_the_sparse_path_reproduces_dense() -> None:
    r"""
    Force the merging path by setting top_k above the block count through the budget.

    `block_sparse_attention` is run for real (not through the early-exit path) by giving the
    forced window enough slots to cover every block, so the selected key set collapses to the
    whole history.
    """

    config = _config(
        attention=AttentionConfig(
            sparse_enable=True,
            sparse_block_size=4,
            sparse_topk_blocks=1,
            sparse_local_window=1024,
            sparse_index_dim=8,
            sparse_tile_budget=1 << 30,
        )
    )
    layer = _layer(config)
    query, key, value = _tensors(layer, query_length=32, key_length=32)
    selected, _, _ = _selection(config, layer, query, key)
    every_block = torch.arange(8, device=query.device)[None, :]
    assert (selected.sort(dim=-1).values == every_block).all()

    sparse = layer._sparse_attention(query, key, value, None, 0.0)
    reference = _restricted_reference(config, layer, query, key, value, selected)
    torch.testing.assert_close(sparse, reference, rtol=1e-4, atol=1e-5)
