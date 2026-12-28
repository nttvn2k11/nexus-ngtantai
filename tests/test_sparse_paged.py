r"""
Tests the paged dispatch for block-sparse attention served from a paged cache.

The sparse path with paging must prove three separate things, each a different kind of failure:

- it selects exactly the *same blocks* the dense sparse path selects, so a densely trained model
served with paging does not change its own attention;
- it only reads those blocks, so unselected pages cannot affect the output;
- it keeps the boundaries the dense path has: the case selecting all blocks with short history,
per-row lengths in a batch, eviction, and quantized pages.

The reference throughout is `model.sparse.block_sparse_attention` -- exactly the procedure the
dense serving path runs -- so the tests compare the served model against itself rather than
against a reimplementation.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from inference.batching import GenerationRequest
from inference.engine.engine import InferenceEngine
from inference.kv_cache import KVQuantizedCache, PagedKVCache
from model.attention import LensAttention, PagedAttentionUnsupported, SparseBlockSelection
from model.config import (
    AttentionConfig,
    InferenceConfig,
    ModelConfig,
    MoEConfig,
    RecencyConfig,
)
from model.sparse import BlockIndexer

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
        "max_context_length": 512,
        "embedding_dropout": 0.0,
        "residual_dropout": 0.0,
        "recency": RecencyConfig(mode="none"),
        "attention": AttentionConfig(
            sparse_enable=True,
            sparse_block_size=4,
            sparse_topk_blocks=2,
            sparse_local_window=4,
            sparse_index_dim=8,
        ),
    }
    values.update(overrides)
    return ModelConfig(**values)


def _layer(config: ModelConfig | None = None, seed: int = _SEED) -> LensAttention:
    torch.manual_seed(seed)
    return LensAttention(config or _config()).eval()


def _fill(
    cache: PagedKVCache, key: torch.Tensor, value: torch.Tensor, sequence_id: int = 0
) -> None:
    cache.append(sequence_id, 0, key[0], value[0])


def _paged_cache(kind: type[PagedKVCache] = PagedKVCache, **kwargs: Any) -> PagedKVCache:
    options: dict[str, Any] = {
        "num_layers": 1,
        "num_kv_heads": 2,
        "head_dimension": 8,
        "block_size": 4,
        "dtype": torch.float32,
    }
    options.update(kwargs)
    cache = kind(**options)
    cache.allocate(2)
    return cache


def test_paged_sparse_matches_the_dense_selection() -> None:
    r"""48 keys with block size 4 is a real top-k, and both paths match."""
    layer = _layer()
    torch.manual_seed(11)
    history = torch.randn(1, 48, 32)
    step = torch.randn(1, 1, 32)
    _, history_key, history_value = layer._project(history, contiguous_value=True)
    query, step_key, step_value = layer._project(step, contiguous_value=True)
    cache = _paged_cache()
    _fill(cache, history_key, history_value)
    view = cache.layer_views([0], history_lengths=[48])[0]

    dense = layer._sparse_attention(
        query,
        torch.cat((history_key, step_key), dim=2),
        torch.cat((history_value, step_value), dim=2),
        None,
        0.0,
    )
    paged = view.attend(
        query,
        step_key,
        step_value,
        scale=layer._attention_scale(query),
        sparse=layer._sparse_selection(),
    )
    torch.testing.assert_close(paged, dense, rtol=2e-4, atol=2e-4)


def test_only_selected_blocks_feed_the_output() -> None:
    r"""Values in unselected pages are not read, not merely down-weighted."""
    layer = _layer()
    torch.manual_seed(13)
    history = torch.randn(1, 24, 32)
    step = torch.randn(1, 1, 32)
    _, history_key, history_value = layer._project(history, contiguous_value=True)
    query, step_key, step_value = layer._project(step, contiguous_value=True)

    def attend(values: torch.Tensor) -> torch.Tensor:
        cache = _paged_cache()
        cache.append(0, 0, history_key[0], values)
        view = cache.layer_views([0], history_lengths=[24])[0]
        selection = SparseBlockSelection(
            block_size=4,
            select=lambda q, pooled, positions: torch.zeros(
                (q.size(0), q.size(2), 1), dtype=torch.long
            ),
        )
        return view.attend(
            query, step_key, step_value, scale=layer._attention_scale(query), sparse=selection
        )

    baseline = attend(history_value[0])
    untouched = history_value[0].clone()
    untouched[:, 8:] = torch.randn_like(untouched[:, 8:])
    torch.testing.assert_close(attend(untouched), baseline, rtol=0.0, atol=0.0)

    selected_touched = history_value[0].clone()
    selected_touched[:, :4] = torch.randn_like(selected_touched[:, :4])
    assert not torch.allclose(attend(selected_touched), baseline)


def test_short_history_still_selects_every_block_like_the_dense_path() -> None:
    r"""Below `top_k * block_size` the dense path is dense attention, and the paged path is too."""
    layer = _layer()
    torch.manual_seed(17)
    history = torch.randn(1, 6, 32)
    step = torch.randn(1, 1, 32)
    _, history_key, history_value = layer._project(history, contiguous_value=True)
    query, step_key, step_value = layer._project(step, contiguous_value=True)
    cache = _paged_cache()
    _fill(cache, history_key, history_value)
    view = cache.layer_views([0], history_lengths=[6])[0]

    dense = layer._sparse_attention(
        query,
        torch.cat((history_key, step_key), dim=2),
        torch.cat((history_value, step_value), dim=2),
        None,
        0.0,
    )
    paged = view.attend(
        query,
        step_key,
        step_value,
        scale=layer._attention_scale(query),
        sparse=layer._sparse_selection(),
    )
    torch.testing.assert_close(paged, dense, rtol=2e-4, atol=2e-4)


def test_each_row_matches_its_own_dense_reference() -> None:
    r"""Rows with different history lengths get their own positions and block counts."""
    layer = _layer()
    torch.manual_seed(19)
    lengths = (20, 45)
    histories = [torch.randn(1, length, 32) for length in lengths]
    steps = [torch.randn(1, 1, 32) for _ in lengths]
    projected = [layer._project(history, contiguous_value=True) for history in histories]
    step_projected = [layer._project(step, contiguous_value=True) for step in steps]

    cache = _paged_cache()
    for row, (_, key, value) in enumerate(projected):
        _fill(cache, key, value, sequence_id=row)
    view = cache.layer_views([0, 1], history_lengths=list(lengths))[0]
    query = torch.cat([item[0] for item in step_projected], dim=0)
    step_key = torch.cat([item[1] for item in step_projected], dim=0)
    step_value = torch.cat([item[2] for item in step_projected], dim=0)

    paged = view.attend(
        query,
        step_key,
        step_value,
        scale=layer._attention_scale(query),
        sparse=layer._sparse_selection(),
    )
    for row, (_, key, value) in enumerate(projected):
        dense = layer._sparse_attention(
            step_projected[row][0],
            torch.cat((key, step_projected[row][1]), dim=2),
            torch.cat((value, step_projected[row][2]), dim=2),
            None,
            0.0,
        )
        torch.testing.assert_close(paged[row : row + 1], dense, rtol=3e-4, atol=3e-4)


def test_an_evicted_history_matches_dense_attention_over_the_retained_keys() -> None:
    r"""Eviction resets the block partition origin; selection must follow the retained keys."""
    layer = _layer()
    torch.manual_seed(23)
    history = torch.randn(1, 40, 32)
    step = torch.randn(1, 1, 32)
    _, history_key, history_value = layer._project(history, contiguous_value=True)
    query, step_key, step_value = layer._project(step, contiguous_value=True)

    cache = _paged_cache()
    _fill(cache, history_key, history_value)
    cache.sliding_window = 16
    assert cache.evict_sliding_window(0) > 0
    start, end = cache.retained_range(0)
    assert start > 0
    view = cache.layer_views([0], history_lengths=[end])[0]
    paged = view.attend(
        query,
        step_key,
        step_value,
        scale=layer._attention_scale(query),
        sparse=layer._sparse_selection(),
    )
    retained_key = history_key[:, :, start:end]
    retained_value = history_value[:, :, start:end]
    dense = layer._sparse_attention(
        query,
        torch.cat((retained_key, step_key), dim=2),
        torch.cat((retained_value, step_value), dim=2),
        None,
        0.0,
    )
    torch.testing.assert_close(paged, dense, rtol=2e-4, atol=2e-4)


def test_quantized_pages_serve_the_same_selection() -> None:
    r"""INT8/FP4 pages dequantize on the read path; the selection still matches the dense one."""
    layer = _layer()
    torch.manual_seed(29)
    history = torch.randn(1, 30, 32)
    step = torch.randn(1, 1, 32)
    _, history_key, history_value = layer._project(history, contiguous_value=True)
    query, step_key, step_value = layer._project(step, contiguous_value=True)

    for quantization in ("int8", "fp4"):
        cache = _paged_cache(KVQuantizedCache, quantization=quantization)
        cache.append(0, 0, history_key[0], history_value[0])
        stored_key, stored_value = cache.get(0, 0)
        view = cache.layer_views([0], history_lengths=[30])[0]
        paged = view.attend(
            query,
            step_key,
            step_value,
            scale=layer._attention_scale(query),
            sparse=layer._sparse_selection(),
        )
        dense = layer._sparse_attention(
            query,
            torch.cat((stored_key.unsqueeze(0), step_key), dim=2),
            torch.cat((stored_value.unsqueeze(0), step_value), dim=2),
            None,
            0.0,
        )
        torch.testing.assert_close(paged, dense, rtol=2e-4, atol=2e-4)


def test_pooled_block_means_match_the_dense_pool() -> None:
    r"""
    The page merge must reproduce the dense indexer's exact block means.

    The naive page merge scatters a page's tokens by `in-page index // block_size` -- a *local*
    block index -- so when a cache page is larger than the sparse block, every page piles its
    tokens into the first blocks of the merged tensor, and the selector ranks garbage. The dense
    comparison is `BlockIndexer.pool_keys` , exactly the procedure the dense path scores with.
    """

    torch.manual_seed(41)
    cache = _paged_cache(block_size=8)
    key = torch.randn(1, 2, 32, 8)
    value = torch.randn(1, 2, 32, 8)
    cache.append(0, 0, key[0], value[0])
    query = torch.randn(1, 4, 1, 8)
    suffix_key = torch.randn(1, 2, 1, 8)
    seen: dict[str, torch.Tensor] = {}

    def select(
        query_tile: torch.Tensor, pooled: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        seen["pooled"] = pooled[0]
        return torch.zeros((1, query_tile.size(2), 2), dtype=torch.long)

    view = cache.layer_views([0], history_lengths=[32])[0]
    view.attend(
        query,
        suffix_key,
        suffix_key.clone(),
        scale=1.0,
        sparse=SparseBlockSelection(block_size=4, select=select),
    )
    indexer = BlockIndexer(_config())
    dense_pooled, dense_blocks = indexer.pool_keys(torch.cat((key, suffix_key), dim=2), 4)
    assert dense_blocks == 9
    torch.testing.assert_close(seen["pooled"], dense_pooled[0], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("page_size", [4, 8, 16])
def test_the_selection_is_invariant_to_the_cache_page_size(page_size: int) -> None:
    r"""
    Only the sparse blocks partition the history; the cache page never intrudes.

    Different page sizes cut the same history differently but must give the selector the same
    block averages, so the selected blocks -- and therefore the output -- do not depend on how
    the cache happens to be paged.
    """

    layer = _layer()
    torch.manual_seed(43)
    history = torch.randn(1, 32, 32)
    step = torch.randn(1, 1, 32)
    _, history_key, history_value = layer._project(history, contiguous_value=True)
    query, step_key, step_value = layer._project(step, contiguous_value=True)
    cache = _paged_cache(block_size=page_size)
    _fill(cache, history_key, history_value)
    view = cache.layer_views([0], history_lengths=[32])[0]
    selections: list[torch.Tensor] = []

    def select(
        query_tile: torch.Tensor, pooled: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        chosen = layer._sparse_selection().select(query_tile, pooled, positions)
        selections.append(chosen.clone())
        return chosen

    paged = view.attend(
        query,
        step_key,
        step_value,
        scale=layer._attention_scale(query),
        sparse=SparseBlockSelection(block_size=4, select=select),
    )
    dense = layer._sparse_attention(
        query,
        torch.cat((history_key, step_key), dim=2),
        torch.cat((history_value, step_value), dim=2),
        None,
        0.0,
    )
    torch.testing.assert_close(paged, dense, rtol=2e-4, atol=2e-4)
    for chosen in selections:
        torch.testing.assert_close(chosen, selections[0], rtol=0.0, atol=0.0)


def test_sparse_paged_rejects_what_it_cannot_serve() -> None:
    layer = _layer()
    torch.manual_seed(31)
    history = torch.randn(1, 12, 32)
    step = torch.randn(1, 1, 32)
    _, history_key, history_value = layer._project(history, contiguous_value=True)
    query, step_key, step_value = layer._project(step, contiguous_value=True)
    cache = _paged_cache()
    _fill(cache, history_key, history_value)
    selection = layer._sparse_selection()
    assert selection is not None

    with pytest.raises(PagedAttentionUnsupported, match="recency"):
        cache.paged_attention_batch(
            query,
            [0],
            0,
            suffix_key=step_key,
            suffix_value=step_value,
            sparse=selection,
            recency_rates=torch.ones(query.size(1)),
        )
    with pytest.raises(ValueError, match="top_k"):
        cache.paged_attention_batch(
            query, [0], 0, suffix_key=step_key, suffix_value=step_value, sparse=selection, top_k=2
        )

    latent = _paged_cache(latent_width=4, decoupled_width=2)
    latent.append(0, 0, (torch.ones(4, 12), torch.ones(2, 12)))
    with pytest.raises(PagedAttentionUnsupported, match="latent"):
        latent.paged_attention_batch(
            query,
            [0],
            0,
            suffix_key=step_key,
            suffix_value=step_value,
            sparse=selection,
            latent_projection=lambda compressed, rope: (compressed, rope),
        )


def test_engine_serves_a_sparse_model_with_paged_attention() -> None:
    r"""End to end: a sparse model decodes through a paged cache, not through a dense past."""
    config = _config(num_layers=2, max_context_length=128, moe=MoEConfig(num_experts=4))
    inference = InferenceConfig(block_size=4, temperature=0.0)
    torch.manual_seed(_SEED)
    paged_engine = InferenceEngine(config, inference, device="cpu", paged_attention=True)
    torch.manual_seed(_SEED)
    dense_engine = InferenceEngine(config, inference, device="cpu")
    torch.manual_seed(3)
    prompt = torch.randint(0, 64, (1, 24))

    def request(name: str) -> GenerationRequest:
        return GenerationRequest(
            request_id=name,
            prompt_ids=prompt[0].tolist(),
            max_new_tokens=4,
            temperature=0.0,
        )

    paged = paged_engine.generate_batch([request("paged")])[0].generated_ids
    dense = dense_engine.generate_batch([request("dense")])[0].generated_ids
    assert len(paged) == 4
    assert all(isinstance(token, int) for token in paged)
    assert paged[0] == dense[0]
    assert paged_engine.cache_stats()["paged_attention"] == "decode"
    assert paged_engine.cache_stats()["peak_blocks"] > 0
