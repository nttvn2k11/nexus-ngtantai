r"""
Tests the tiled paged attention path (multiple pages packed per chunk).

The tiled path is the hot path for long-context decode, so the test pins three
properties it must preserve against the per-page path:

1. **Same result.** The same history, the same query, with different
``tile_tokens`` (including 0 = tiling off) must produce the same output tensor
up to float32 rounding. This is what makes packing a matter of torch call
count rather than arithmetic.
2. **Dropping tiles is safe.** ``_tile_skips`` may only drop tiles that the
read-then-mask path masks out entirely; if it dropped a tile with still
visible tokens, the result would change.
3. **The plan is a per-tile record.** The plan budget decides whether to keep the
mask or rebuild each tile, and both branches must give the same result.
"""

from __future__ import annotations

import pytest
import torch

from inference.engine.engine import InferenceEngine
from inference.kv_cache import KVQuantizedCache, PagedKVCache
from inference.kv_cache.streaming import _tile_skips
from model.config import InferenceConfig, ModelConfig, MoEConfig


def _filled_cache(
    *,
    tile_tokens: int,
    block_size: int,
    lengths: list[int],
    seed: int,
    num_kv_heads: int = 2,
    head_dimension: int = 8,
    num_layers: int = 3,
) -> PagedKVCache:
    generator = torch.Generator().manual_seed(seed)
    cache = PagedKVCache(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dimension=head_dimension,
        block_size=block_size,
        dtype=torch.float32,
        tile_tokens=tile_tokens,
    )
    cache.allocate(len(lengths))
    for slot, length in enumerate(lengths):
        key = torch.randn(num_kv_heads, length, head_dimension, generator=generator)
        value = torch.randn(num_kv_heads, length, head_dimension, generator=generator)
        for layer in range(num_layers):
            cache.append(slot, layer, key, value)
    return cache


def _attend(
    cache: PagedKVCache,
    *,
    rows: int,
    heads: int,
    head_dimension: int,
    ends: list[int],
    query_length: int,
    window: int | None,
    recency_rates: torch.Tensor | None,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    query = torch.randn(rows, heads, query_length, head_dimension, generator=generator)
    suffix_key = torch.randn(
        rows, cache.num_kv_heads, query_length, head_dimension, generator=generator
    )
    suffix_value = torch.randn(
        rows, cache.num_kv_heads, query_length, head_dimension, generator=generator
    )
    return cache.paged_attention_batch(
        query,
        list(range(rows)),
        0,
        history_ends=ends,
        scale=0.5,
        window=window,
        suffix_key=suffix_key,
        suffix_value=suffix_value,
        recency_rates=recency_rates,
    )


@pytest.mark.parametrize(
    ("block_size", "lengths", "query_length", "window"),
    [
        (4, [19], 1, None),
        (4, [19, 25, 8], 1, None),
        (8, [40, 33], 1, 16),
        (4, [21, 21], 5, None),
        (4, [21, 21], 5, 9),
        (32, [257, 190], 1, 64),
    ],
)
def test_tiled_streaming_matches_per_page_streaming(
    block_size: int, lengths: list[int], query_length: int, window: int | None
) -> None:
    r"""Packing multiple pages per chunk must produce the same result as reading page by page."""

    heads, num_kv_heads, head_dimension = 4, 2, 8
    rates = torch.linspace(0.1, 0.9, heads)
    reference = _filled_cache(
        tile_tokens=0,
        block_size=block_size,
        lengths=lengths,
        seed=7,
        num_kv_heads=num_kv_heads,
        head_dimension=head_dimension,
    )
    tiled = _filled_cache(
        tile_tokens=16 * block_size,
        block_size=block_size,
        lengths=lengths,
        seed=7,
        num_kv_heads=num_kv_heads,
        head_dimension=head_dimension,
    )
    expected_tiles = tiled._tile_pages(len(lengths), heads, query_length)
    if block_size < 16:
        assert expected_tiles > 1
    expected = _attend(
        reference,
        rows=len(lengths),
        heads=heads,
        head_dimension=head_dimension,
        ends=lengths,
        query_length=query_length,
        window=window,
        recency_rates=rates,
        seed=11,
    )
    actual = _attend(
        tiled,
        rows=len(lengths),
        heads=heads,
        head_dimension=head_dimension,
        ends=lengths,
        query_length=query_length,
        window=window,
        recency_rates=rates,
        seed=11,
    )
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("tile_tokens", [1, 4, 64, 2048])
def test_tile_size_does_not_change_the_result(tile_tokens: int) -> None:
    r"""Every tile size gives the same result; this is the invariant of the packing."""

    lengths = [70]
    heads, num_kv_heads, head_dimension, block_size = 4, 2, 8, 8
    rates = torch.full((heads,), 0.25)
    reference = _filled_cache(
        tile_tokens=0,
        block_size=block_size,
        lengths=lengths,
        seed=3,
        num_kv_heads=num_kv_heads,
        head_dimension=head_dimension,
    )
    candidate = _filled_cache(
        tile_tokens=tile_tokens,
        block_size=block_size,
        lengths=lengths,
        seed=3,
        num_kv_heads=num_kv_heads,
        head_dimension=head_dimension,
    )
    expected = _attend(
        reference,
        rows=1,
        heads=heads,
        head_dimension=head_dimension,
        ends=lengths,
        query_length=1,
        window=None,
        recency_rates=rates,
        seed=5,
    )
    actual = _attend(
        candidate,
        rows=1,
        heads=heads,
        head_dimension=head_dimension,
        ends=lengths,
        query_length=1,
        window=None,
        recency_rates=rates,
        seed=5,
    )
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("quantization", ["int8", "fp8", "fp4", "fp2"])
def test_quantized_cache_uses_the_same_tiled_stream(quantization: str) -> None:
    r"""The quantized cache only needs to implement ``_read_tile_pages``; the rest is shared."""

    block_size, length, num_kv_heads, head_dimension = 4, 40, 2, 16
    generator = torch.Generator().manual_seed(23)
    key = torch.randn(num_kv_heads, length, head_dimension, generator=generator)
    value = torch.randn(num_kv_heads, length, head_dimension, generator=generator)

    def build(tile_tokens: int) -> KVQuantizedCache:
        cache = KVQuantizedCache(
            num_layers=1,
            num_kv_heads=num_kv_heads,
            head_dimension=head_dimension,
            block_size=block_size,
            dtype=torch.float32,
            quantization=quantization,
            scale_group_size=16,
            tile_tokens=tile_tokens,
        )
        cache.allocate(1)
        cache.append(0, 0, key, value)
        return cache

    reference = build(0)
    tiled = build(8 * block_size)
    assert tiled._tile_pages(1, 4, 1) > 1
    query_generator = torch.Generator().manual_seed(29)
    query = torch.randn(1, 4, 1, head_dimension, generator=query_generator)
    suffix_key = torch.randn(1, num_kv_heads, 1, head_dimension, generator=query_generator)
    suffix_value = torch.randn(1, num_kv_heads, 1, head_dimension, generator=query_generator)
    rates = torch.linspace(0.2, 0.8, 4)

    def run(cache: KVQuantizedCache) -> torch.Tensor:
        return cache.paged_attention_batch(
            query,
            [0],
            0,
            history_ends=[length],
            scale=0.5,
            suffix_key=suffix_key,
            suffix_value=suffix_value,
            recency_rates=rates,
        )

    torch.testing.assert_close(run(tiled), run(reference), rtol=0.0, atol=1e-5)
    assert tiled.stats.bytes_per_block < 2 * num_kv_heads * block_size * head_dimension * 4


def test_tile_skips_only_drops_tiles_that_can_be_masked_out() -> None:
    r"""The drop-tiles flag is only enabled when no row still has a visible key."""

    valid = [[80, 80], [0, 0]]
    first = [[0, 80], [0, 80]]
    ends = [80, 80]
    tile_span = 80
    assert _tile_skips(valid, first, ends, tile_span, None) == (False, False)
    assert _tile_skips(valid, first, ends, tile_span, 1) == (False, False)
    assert _tile_skips(valid, first, [200, 200], tile_span, 1) == (True, True)
    assert _tile_skips([[0, 0], [0, 0]], first, ends, tile_span, None) == (True, True)
    assert _tile_skips([[5, 0], [0, 0]], first, ends, tile_span, None) == (False, True)


def test_page_plan_streams_tile_masks_when_over_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Over the element budget, the plan drops the mask and the tiled path rebuilds each tile."""

    monkeypatch.setattr("inference.kv_cache.constants._PAGE_PLAN_CACHE_MAX_ELEMENTS", 0)
    lengths = [90]
    heads, num_kv_heads, head_dimension, block_size = 4, 2, 8, 8
    rates = torch.full((heads,), 0.3)
    reference = _filled_cache(
        tile_tokens=0,
        block_size=block_size,
        lengths=lengths,
        seed=31,
        num_kv_heads=num_kv_heads,
        head_dimension=head_dimension,
    )
    tiled = _filled_cache(
        tile_tokens=8 * block_size,
        block_size=block_size,
        lengths=lengths,
        seed=31,
        num_kv_heads=num_kv_heads,
        head_dimension=head_dimension,
    )
    expected = _attend(
        reference,
        rows=1,
        heads=heads,
        head_dimension=head_dimension,
        ends=lengths,
        query_length=1,
        window=None,
        recency_rates=rates,
        seed=37,
    )
    actual = _attend(
        tiled,
        rows=1,
        heads=heads,
        head_dimension=head_dimension,
        ends=lengths,
        query_length=1,
        window=None,
        recency_rates=rates,
        seed=37,
    )
    with tiled._page_plan_cache_lock:
        plan = next(iter(tiled._page_plan_cache.values()))
    assert plan.keeps is None
    assert plan.recencies is None
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-5)


def test_tile_plan_is_reused_across_layers() -> None:
    r"""The tile plan is built once per step and reused for every layer."""

    lengths = [37]
    cache = _filled_cache(
        tile_tokens=64, block_size=8, lengths=lengths, seed=41, num_layers=3, num_kv_heads=2
    )
    rates = torch.full((4,), 0.4)
    for layer in range(3):
        generator = torch.Generator().manual_seed(43)
        query = torch.randn(1, 4, 1, 8, generator=generator)
        suffix_key = torch.randn(1, 2, 1, 8, generator=generator)
        suffix_value = torch.randn(1, 2, 1, 8, generator=generator)
        cache.paged_attention_batch(
            query,
            [0],
            layer,
            history_ends=lengths,
            scale=0.5,
            suffix_key=suffix_key,
            suffix_value=suffix_value,
            recency_rates=rates,
        )
    with cache._page_plan_cache_lock:
        assert len(cache._page_plan_cache) == 1
        plan = next(iter(cache._page_plan_cache.values()))
    assert len(plan.skips) == 1
    assert plan.keeps is not None and plan.keeps[0] is not None
    assert plan.keeps[0].shape == (1, 5, 1, 1, 1, 8)
    assert plan.recencies is not None and plan.recencies[0] is not None
    assert plan.recencies[0].shape == (1, 5, 1, 1, 1, 8)


def _engine_config() -> ModelConfig:
    r"""A two-layer model with four query heads and two KV heads: enough for both GQA and paging to
    run."""

    return ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=256,
        moe=MoEConfig(num_experts=4),
    )


@pytest.mark.parametrize("quantization", ["none", "fp8", "fp4"])
def test_engine_forwards_the_kv_tile_size_to_the_cache(quantization: str) -> None:
    """``InferenceConfig.kv_tile_tokens`` must reach both engine cache types."""

    torch.manual_seed(13)
    engine = InferenceEngine(
        _engine_config(),
        InferenceConfig(
            block_size=8,
            kv_cache_quantization=quantization,
            kv_tile_tokens=64,
            default_dtype="float32",
        ),
        device="cpu",
        paged_attention=True,
    )
    assert engine.cache.tile_tokens == 64
    assert engine.cache._tile_pages(1, 4, 1) == 8
    prompt = torch.randint(0, 64, (1, 12))
    output = engine.generate(prompt, max_new_tokens=2, temperature=0.0)
    assert output.shape == (1, 14)
