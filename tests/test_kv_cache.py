from __future__ import annotations

import pytest
import torch

from inference.kv_cache import KVQuantizedCache, PagedKVCache
from model.attention import PagedAttentionUnsupported


@pytest.mark.parametrize("quantization", ["int8", "fp8", "fp4", "fp2"])
def test_quantized_kv_cache_round_trip(quantization: str) -> None:
    cache = KVQuantizedCache(
        num_layers=2,
        num_kv_heads=2,
        head_dimension=4,
        block_size=4,
        dtype=torch.bfloat16,
        quantization=quantization,
    )
    cache.allocate(1)
    key = torch.randn(2, 3, 4)
    value = torch.randn(2, 3, 4)
    cache.append(0, 0, key, value)
    cache.append(0, 1, key, value)

    gathered_key, gathered_value = cache.get(0, 0)
    assert gathered_key.dtype == torch.bfloat16
    assert gathered_value.dtype == torch.bfloat16
    assert torch.isfinite(gathered_key).all()
    assert torch.isfinite(gathered_value).all()
    tolerance = {"int8": 0.02, "fp8": 0.15, "fp4": 1.0, "fp2": 3.0}[quantization]
    assert torch.allclose(gathered_key.float(), key.float(), atol=tolerance, rtol=0.1)
    assert torch.allclose(gathered_value.float(), value.float(), atol=tolerance, rtol=0.1)
    assert cache.stats.bytes_per_block < 2 * 2 * 2 * 4 * 4 * 2


@pytest.mark.parametrize("quantization", ["int8", "fp8", "fp4", "fp2"])
def test_quantized_kv_cache_batched_gather(quantization: str) -> None:
    cache = KVQuantizedCache(
        num_layers=1,
        num_kv_heads=1,
        head_dimension=4,
        block_size=4,
        dtype=torch.float32,
        quantization=quantization,
    )
    cache.allocate(2)
    short = torch.randn(1, 3, 4)
    long = torch.randn(1, 5, 4)
    cache.append(0, 0, short, short)
    cache.append(1, 0, long, long)

    key, value, lengths = cache.get_batch([0, 1], 0)
    assert lengths == [3, 5]
    assert key.shape == (2, 1, 5, 4)
    assert value.shape == (2, 1, 5, 4)
    tolerance = {"int8": 1.0, "fp8": 1.0, "fp4": 1.0, "fp2": 3.0}[quantization]
    assert torch.allclose(key[0, 0, :3], short[0], atol=tolerance, rtol=0.1)
    assert torch.allclose(key[1, 0, :5], long[0], atol=tolerance, rtol=0.1)


def test_quantized_kv_cache_prefix_copy_on_write() -> None:
    cache = KVQuantizedCache(
        num_layers=1,
        num_kv_heads=1,
        head_dimension=4,
        block_size=4,
        dtype=torch.float32,
        quantization="int8",
    )
    cache.allocate(2)
    prefix = torch.randn(1, 4, 4)
    cache.append(0, 0, prefix, prefix)
    cache.attach_blocks(1, cache.block_table(0), 4)
    cache.append(1, 0, torch.randn(1, 1, 4), torch.randn(1, 1, 4))
    assert cache.block_table(0) != cache.block_table(1)
    assert cache.get(0, 0)[0].shape == (1, 4, 4)
    assert cache.get(1, 0)[0].shape == (1, 5, 4)


def test_cross_layer_group_has_a_single_writer() -> None:
    r"""
    A shared group stores a single KV, so only its first layer writes.

    Every other layer in the group reads the owner's history. If it instead
    accepted an aliased append, the owner's key would be overwritten by another
    layer's key, and the owner would read that layer's history too. The membership
    check covers every way of building a group: REUSE/REINDEX modes and an explicit
    layer->group map, which previously had no per-layer mode.

    """

    for modes, mapping in (
        ({0: "FULL", 1: "REUSE", 2: "REUSE"}, None),
        ({0: "FULL", 1: "REINDEX", 2: "REINDEX"}, None),
        (None, {0: 0, 1: 0, 2: 0}),
    ):
        cache = PagedKVCache(
            num_layers=3, num_kv_heads=2, head_dimension=4, block_size=4, dtype=torch.float32
        )
        cache.configure_layer_groups(mapping=mapping, modes=modes)
        cache.allocate(1)
        for layer in range(3):
            generator = torch.Generator().manual_seed(10 + layer)
            cache.append(
                0,
                layer,
                torch.randn(2, 3, 4, generator=generator),
                torch.randn(2, 3, 4, generator=generator),
            )
        owner_key, owner_value = cache.get(0, 0)
        assert owner_key.size(-2) == 3
        for layer in (1, 2):
            key, value = cache.get(0, layer)
            assert torch.equal(key, owner_key)
            assert torch.equal(value, owner_value)
        assert cache.sequence_length(0) == 3


def test_separate_cross_layer_groups_keep_their_own_keys() -> None:
    cache = PagedKVCache(
        num_layers=3, num_kv_heads=2, head_dimension=4, block_size=4, dtype=torch.float32
    )
    cache.configure_layer_groups({0: 0, 1: 1, 2: 2})
    cache.allocate(1)
    keys = []
    for layer in range(3):
        generator = torch.Generator().manual_seed(20 + layer)
        key = torch.randn(2, 3, 4, generator=generator)
        cache.append(0, layer, key, torch.randn(2, 3, 4, generator=generator))
        keys.append(key)
    for layer in range(3):
        gathered = cache.get(0, layer)[0]
        assert torch.allclose(gathered, keys[layer], atol=1e-6)


def test_fp2_pages_halve_fp4_storage() -> None:
    r"""fp2 packs four values into one byte, so a block's value storage halves."""

    fp4 = KVQuantizedCache(
        num_layers=1,
        num_kv_heads=1,
        head_dimension=8,
        block_size=4,
        dtype=torch.float32,
        quantization="fp4",
    )
    fp2 = KVQuantizedCache(
        num_layers=1,
        num_kv_heads=1,
        head_dimension=8,
        block_size=4,
        dtype=torch.float32,
        quantization="fp2",
    )
    assert fp2._values_per_byte == 4
    assert fp2._packed_head_dimension == fp4._packed_head_dimension // 2
    assert fp2.bytes_per_block < fp4.bytes_per_block


def test_fp2_quantization_aliases() -> None:
    r"""The fp2 quantizer accepts both the ``fp2`` and ``i2`` names."""

    assert KVQuantizedCache._quantization_name("fp2") == "fp2"
    assert KVQuantizedCache._quantization_name("i2") == "fp2"
    assert KVQuantizedCache._quantization_name("FP2") == "fp2"


def test_fp8_quantization_aliases_and_footprint() -> None:
    r"""fp8 accepts the OCP ``e4m3`` name and costs exactly one byte per value, like int8."""

    assert KVQuantizedCache._quantization_name("fp8") == "fp8"
    assert KVQuantizedCache._quantization_name("e4m3") == "fp8"
    assert KVQuantizedCache._quantization_name("fp8_e4m3") == "fp8"
    assert KVQuantizedCache._quantization_name("F8") == "fp8"
    assert KVQuantizedCache._quantization_name("bf16") is None

    def build(quantization: str) -> KVQuantizedCache:
        cache = KVQuantizedCache(
            num_layers=2,
            num_kv_heads=2,
            head_dimension=32,
            block_size=8,
            dtype=torch.bfloat16,
            quantization=quantization,
            scale_group_size=16,
        )
        cache.allocate(1)
        return cache

    assert build("fp8").bytes_per_block == build("int8").bytes_per_block
    assert build("fp8").storage_dtype == torch.uint8
    assert build("int8").storage_dtype == torch.int8
    assert build("fp8")._packed_head_dimension == 32


def test_fp2_packs_a_non_aligned_head_dimension() -> None:
    r"""
    A head width that is not a multiple of four still packs and unpacks.

    fp2 stores four codes per byte, so a width of six leaves two empty code slots
    in the final byte; the padding must be written and then trimmed when reading.

    """

    cache = KVQuantizedCache(
        num_layers=1,
        num_kv_heads=1,
        head_dimension=6,
        block_size=4,
        dtype=torch.float32,
        quantization="fp2",
    )
    assert cache._packed_head_dimension == 2
    cache.allocate(1)
    key = torch.randn(1, 3, 6)
    cache.append(0, 0, key, key)
    gathered, _ = cache.get(0, 0)
    assert gathered.shape == (1, 3, 6)
    assert torch.isfinite(gathered).all()
    assert torch.allclose(gathered.float(), key.float(), atol=3.0, rtol=0.1)


def test_fp4_pages_and_grouped_scale_accounting() -> None:
    cache = KVQuantizedCache(
        num_layers=2,
        num_kv_heads=2,
        head_dimension=33,
        block_size=16,
        dtype=torch.float32,
        quantization="fp4",
        scale_group_size=16,
        cross_layer_mode="reindex",
        sliding_window=128,
    )
    cache.allocate(1)
    key = torch.randn(2, 17, 33)
    cache.append(0, 0, key, key)
    pages = list(cache.attention_pages(0, 0))
    assert len(pages) == 2 and pages[0][3] == 16 and pages[1][3] == 1
    assert cache.scales is not None
    assert cache.scales.shape[-1] == 3
    assert cache.stats.persistent_bytes == cache.stats.used_blocks * cache.bytes_per_block


def test_base_cache_attention_pages_is_available() -> None:
    cache = PagedKVCache(num_layers=1, num_kv_heads=1, head_dimension=4, block_size=4)
    cache.allocate(1)
    values = torch.randn(1, 3, 4)
    cache.append(0, 0, values, values)
    pages = list(cache.attention_pages(0, 0))
    assert len(pages) == 1 and pages[0][2] == 3


def test_quantized_latent_cache_lifecycle() -> None:
    cache = KVQuantizedCache(
        num_layers=2,
        num_kv_heads=1,
        head_dimension=4,
        block_size=4,
        dtype=torch.float32,
        quantization="int8",
        latent_width=6,
        decoupled_width=2,
    )
    cache.allocate(1)
    compressed = torch.randn(1, 3, 6)
    rope = torch.randn(1, 3, 2)
    cache.append(0, 0, (compressed, rope))
    assert len(list(cache.attention_pages(0, 0))) == 1
    cache.free(0)
    assert cache.sequence_length(0) == 0
    cache.clear()
    assert cache._latent_cache is None


def test_quantized_latent_cache_copy_prefix() -> None:
    cache = KVQuantizedCache(
        num_layers=1,
        num_kv_heads=1,
        head_dimension=4,
        block_size=4,
        dtype=torch.float32,
        quantization="int8",
        latent_width=6,
        decoupled_width=2,
    )
    cache.allocate(2)
    compressed = torch.randn(1, 4, 6)
    rope = torch.randn(1, 4, 2)
    cache.append(0, 0, (compressed, rope))
    cache.copy_prefix(0, 1)
    assert cache.sequence_length(1) == 4
    assert cache.get(1, 0)[0].shape == (6, 4)


def test_sliding_eviction_preserves_absolute_append_positions() -> None:
    cache = PagedKVCache(num_layers=1, num_kv_heads=1, head_dimension=2, block_size=4)
    cache.sliding_window = 8
    cache.allocate(1)
    values = torch.arange(24, dtype=torch.float32).reshape(1, 12, 2)
    cache.append(0, 0, values, values)
    assert cache.evict_sliding_window(0) == 1
    extra = torch.full((1, 1, 2), 99.0)
    cache.append(0, 0, extra, extra)
    key, _ = cache.get(0, 0)
    assert key.shape == (1, 13, 2)
    assert torch.equal(key[0, 8], extra[0, 0])


def test_quantized_latent_paged_attention_requires_projection() -> None:
    cache = KVQuantizedCache(
        num_layers=1,
        num_kv_heads=1,
        head_dimension=4,
        block_size=4,
        dtype=torch.float32,
        quantization="int8",
        latent_width=3,
        decoupled_width=1,
    )
    cache.allocate(1)
    compressed = torch.randn(1, 3, 3)
    rope = torch.randn(1, 3, 1)
    cache.append(0, 0, (compressed, rope))
    query = torch.randn(1, 4)
    with pytest.raises(PagedAttentionUnsupported):
        cache.paged_attention(query, 0, 0)


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("release", ["free", "free_all"])
def test_sliding_eviction_reuse_resets_state_and_preserves_reads(
    quantized: bool, release: str
) -> None:
    cache: PagedKVCache
    if quantized:
        cache = KVQuantizedCache(
            num_layers=1,
            num_kv_heads=1,
            head_dimension=2,
            block_size=4,
            dtype=torch.float32,
            sliding_window=8,
            quantization="int8",
        )
    else:
        cache = PagedKVCache(
            num_layers=1,
            num_kv_heads=1,
            head_dimension=2,
            block_size=4,
            dtype=torch.float32,
        )
        cache.sliding_window = 8
    cache.allocate(2)
    initial = torch.arange(24, dtype=torch.float32).reshape(1, 12, 2)
    cache.append(0, 0, initial, initial)
    assert cache.evict_sliding_window(0) == 1

    if release == "free":
        cache.free(0)
    else:
        cache.free_all()
    assert cache._window_starts == [0, 0]

    reused = torch.arange(26, dtype=torch.float32).reshape(1, 13, 2)
    cache.append(0, 0, reused, reused)
    assert cache.evict_sliding_window(0) == 1
    key, value = cache.get(0, 0)
    assert key.shape == (1, 13, 2)
    assert torch.isfinite(key).all() and torch.isfinite(value).all()
    torch.testing.assert_close(key[0, :9], reused[0, 4:13], rtol=0.0, atol=0.1)
    assert torch.count_nonzero(key[0, 9:]) == 0

    batch_key, batch_value, lengths = cache.get_batch([0], 0)
    assert lengths == [13]
    assert torch.equal(batch_key[0], key)
    assert torch.equal(batch_value[0], value)

    cache.copy_prefix(0, 1)
    copied_key, _, copied_lengths = cache.get_batch([0, 1], 0)
    assert copied_lengths == [13, 13]
    assert torch.equal(copied_key[0], copied_key[1])


def _dense_paged_reference(
    cache: PagedKVCache,
    slots: list[int],
    layer_index: int,
    query: torch.Tensor,
    *,
    window: int | None = None,
    suffix_key: torch.Tensor | None = None,
    suffix_value: torch.Tensor | None = None,
    top_k: int | None = None,
) -> torch.Tensor:
    r"""
    Softmax attention over a dense cache, one row at a time.

    Rows are batched separately so a row's new token lands exactly at its own
    cache length, and keys are indexed by absolute position so a sliding-window
    history that no longer starts at 0 is masked correctly. Query ``q`` sits at
    absolute position ``cached_length + q``, exactly where a chunk appended after a
    retained history would land.

    """
    heads = query.size(1)
    query_length = query.size(2)
    scale = query.size(3) ** -0.5
    outputs = []
    for row, slot in enumerate(slots):
        past_key, past_value, _ = cache.get_batch([slot], layer_index)
        if suffix_key is None or suffix_value is None:
            raise ValueError("the reference expects a new chunk to place after the history")
        past_key = torch.cat((past_key, suffix_key[row : row + 1]), dim=2)
        past_value = torch.cat((past_value, suffix_value[row : row + 1]), dim=2)
        kv_heads = past_key.size(1)
        key = past_key[0].float().repeat_interleave(heads // kv_heads, dim=0)
        value = past_value[0].float().repeat_interleave(heads // kv_heads, dim=0)
        start, end = cache.retained_range(slot)
        retained = end - start
        suffix_length = suffix_key.size(2)
        suffix_column = past_key.size(2) - suffix_length
        columns = torch.arange(past_key.size(2))
        positions = start + columns
        positions[suffix_column:] = end + torch.arange(suffix_length)
        valid = (columns < retained) | (columns >= suffix_column)
        scores = torch.einsum("hqd,hnd->hqn", query[row].float(), key) * scale
        query_positions = end + torch.arange(query_length)
        keep = valid[None, :] & (positions[None, :] <= query_positions[:, None])
        if window is not None:
            keep = keep & (positions[None, :] >= query_positions[:, None] - window)
        scores = scores.masked_fill(~keep, float("-inf"))
        if top_k is not None:
            scores, index = scores.topk(min(top_k, scores.size(-1)), dim=-1)
            picked = (
                value.unsqueeze(1)
                .expand(-1, query_length, -1, -1)
                .gather(2, index.unsqueeze(-1).expand(-1, -1, -1, value.size(-1)))
                .squeeze(1)
            )
        else:
            picked = value
        weights = torch.softmax(scores, dim=-1)
        outputs.append(torch.einsum("hqn,hnd->hqd", weights, picked))
    return torch.stack(outputs)


def _gqa_cache(
    *,
    heads: int = 4,
    kv_heads: int = 2,
    head_dimension: int = 8,
    block_size: int = 4,
    quantization: str = "none",
) -> PagedKVCache:
    if quantization == "none":
        return PagedKVCache(
            num_layers=1,
            num_kv_heads=kv_heads,
            head_dimension=head_dimension,
            block_size=block_size,
            dtype=torch.float32,
        )
    return KVQuantizedCache(
        num_layers=1,
        num_kv_heads=kv_heads,
        head_dimension=head_dimension,
        block_size=block_size,
        dtype=torch.float32,
        quantization=quantization,
    )


def _fill(cache: PagedKVCache, lengths: list[int], *, seed: int = 0) -> None:
    generator = torch.Generator().manual_seed(seed)
    cache.allocate(len(lengths))
    for slot, length in enumerate(lengths):
        cache.append(
            slot,
            0,
            torch.randn(cache.num_kv_heads, length, cache.head_dimension, generator=generator),
            torch.randn(cache.num_kv_heads, length, cache.head_dimension, generator=generator),
        )


@pytest.mark.parametrize("quantization", ["none", "int8", "fp8", "fp4"])
def test_paged_attention_matches_dense_reference(quantization: str) -> None:
    r"""Paged decode matches dense attention with shared KV, ragged rows, and a new chunk."""
    tolerance = 1e-5 if quantization == "none" else 5e-2
    cache = _gqa_cache(quantization=quantization)
    lengths = [7, 5, 12]
    _fill(cache, lengths, seed=3)
    generator = torch.Generator().manual_seed(4)
    query = torch.randn(len(lengths), 4, 1, 8, generator=generator)
    suffix_key = torch.randn(len(lengths), cache.num_kv_heads, 1, 8, generator=generator)
    suffix_value = torch.randn(len(lengths), cache.num_kv_heads, 1, 8, generator=generator)
    output = cache.paged_attention_batch(
        query,
        list(range(len(lengths))),
        0,
        suffix_key=suffix_key,
        suffix_value=suffix_value,
    )
    expected = _dense_paged_reference(
        cache,
        list(range(len(lengths))),
        0,
        query,
        suffix_key=suffix_key,
        suffix_value=suffix_value,
    )
    assert output.shape == (len(lengths), 4, 1, 8)
    torch.testing.assert_close(output, expected, rtol=0.0, atol=tolerance)


def test_paged_attention_chunk_matches_dense_reference() -> None:
    r"""A multi-token chunk retains the full visible history and stays causal."""
    cache = _gqa_cache()
    _fill(cache, [6, 4], seed=5)
    generator = torch.Generator().manual_seed(6)
    query = torch.randn(2, 4, 3, 8, generator=generator)
    suffix_key = torch.randn(2, cache.num_kv_heads, 3, 8, generator=generator)
    suffix_value = torch.randn(2, cache.num_kv_heads, 3, 8, generator=generator)
    output = cache.paged_attention_batch(
        query, [0, 1], 0, suffix_key=suffix_key, suffix_value=suffix_value
    )
    expected = _dense_paged_reference(
        cache, [0, 1], 0, query, suffix_key=suffix_key, suffix_value=suffix_value
    )
    torch.testing.assert_close(output, expected, rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("top_k", [1, 3, 64])
def test_paged_attention_top_k_matches_dense_reference(top_k: int) -> None:
    cache = _gqa_cache()
    _fill(cache, [9, 5], seed=7)
    generator = torch.Generator().manual_seed(8)
    query = torch.randn(2, 4, 1, 8, generator=generator)
    suffix_key = torch.randn(2, cache.num_kv_heads, 1, 8, generator=generator)
    suffix_value = torch.randn(2, cache.num_kv_heads, 1, 8, generator=generator)
    output = cache.paged_attention_batch(
        query, [0, 1], 0, suffix_key=suffix_key, suffix_value=suffix_value, top_k=top_k
    )
    expected = _dense_paged_reference(
        cache,
        [0, 1],
        0,
        query,
        suffix_key=suffix_key,
        suffix_value=suffix_value,
        top_k=top_k,
    )
    torch.testing.assert_close(output, expected, rtol=0.0, atol=1e-5)


def test_paged_attention_respects_sliding_window_after_eviction() -> None:
    r"""A key evicted from the window stays invisible even when it sits in a retained page."""
    window = 5
    cache = _gqa_cache()
    cache.sliding_window = window
    _fill(cache, [16, 9], seed=9)
    for slot in range(2):
        assert cache.evict_sliding_window(slot) > 0
    generator = torch.Generator().manual_seed(10)
    query = torch.randn(2, 4, 1, 8, generator=generator)
    suffix_key = torch.randn(2, cache.num_kv_heads, 1, 8, generator=generator)
    suffix_value = torch.randn(2, cache.num_kv_heads, 1, 8, generator=generator)
    output = cache.paged_attention_batch(
        query,
        [0, 1],
        0,
        window=window,
        suffix_key=suffix_key,
        suffix_value=suffix_value,
    )
    expected = _dense_paged_reference(
        cache,
        [0, 1],
        0,
        query,
        window=window,
        suffix_key=suffix_key,
        suffix_value=suffix_value,
    )
    torch.testing.assert_close(output, expected, rtol=0.0, atol=1e-5)
    assert cache.retained_start(0) > 0


def test_paged_attention_never_materializes_the_dense_history(monkeypatch) -> None:
    r"""Paged attention must not revert to packing the whole sequence into a dense array."""
    cache = _gqa_cache()
    _fill(cache, [17], seed=11)

    def fail(*args, **kwargs):  # pragma: no cover
        raise AssertionError("paged attention must not materialize a dense history")

    monkeypatch.setattr(cache, "get", fail)
    monkeypatch.setattr(cache, "get_batch", fail)
    monkeypatch.setattr(cache, "iter_blocks", fail)
    generator = torch.Generator().manual_seed(12)
    query = torch.randn(1, 4, 1, 8, generator=generator)
    suffix_key = torch.randn(1, cache.num_kv_heads, 1, 8, generator=generator)
    suffix_value = torch.randn(1, cache.num_kv_heads, 1, 8, generator=generator)
    output = cache.paged_attention_batch(
        query, [0], 0, suffix_key=suffix_key, suffix_value=suffix_value
    )
    assert output.shape == (1, 4, 1, 8)
    assert torch.isfinite(output).all()


def test_page_plan_is_reused_across_layers_and_keyed_by_positions() -> None:
    r"""
    Layer two reuses layer one's mask, and a new length is a new plan.

    The mask and the recency distances depend only on position, so every layer in
    a decode step shares them. The test pins both halves of that contract: layer
    two hits the saved plan, while advancing the history creates a separate plan
    instead of reusing the old mask.

    """

    cache = PagedKVCache(
        num_layers=2, num_kv_heads=2, head_dimension=4, block_size=2, dtype=torch.float32
    )
    cache.allocate(1)
    generator = torch.Generator().manual_seed(31)
    for layer in range(2):
        cache.append(
            0,
            layer,
            torch.randn(2, 5, 4, generator=generator),
            torch.randn(2, 5, 4, generator=generator),
        )
    query = torch.randn(1, 4, 1, 4, generator=generator)
    suffix_key = torch.randn(1, 2, 1, 4, generator=generator)
    suffix_value = torch.randn(1, 2, 1, 4, generator=generator)
    rates = torch.full((4,), 0.5)

    def attend(layer: int, end: int) -> torch.Tensor:
        return cache.paged_attention_batch(
            query,
            [0],
            layer,
            history_ends=[end],
            suffix_key=suffix_key,
            suffix_value=suffix_value,
            recency_rates=rates,
        )

    attend(0, 5)
    with cache._page_plan_cache_lock:
        assert len(cache._page_plan_cache) == 1
        plan = next(iter(cache._page_plan_cache.values()))
    assert plan.keeps is not None and len(plan.keeps) == 1
    assert plan.recencies is not None and len(plan.recencies) == 1
    assert plan.keeps[0] is not None
    assert plan.keeps[0].shape == (1, 3, 1, 1, 1, 2)
    assert plan.recencies[0] is not None
    assert plan.recencies[0].shape == (1, 3, 1, 1, 1, 2)

    attend(1, 5)
    with cache._page_plan_cache_lock:
        assert len(cache._page_plan_cache) == 1
        assert next(iter(cache._page_plan_cache.values())) is plan

    cache.append(
        0,
        0,
        torch.randn(2, 1, 4, generator=generator),
        torch.randn(2, 1, 4, generator=generator),
    )
    attend(0, 6)
    with cache._page_plan_cache_lock:
        assert len(cache._page_plan_cache) == 2
        assert {key[2] for key in cache._page_plan_cache} == {(5,), (6,)}

    cache.free(0)
    with cache._page_plan_cache_lock:
        assert not cache._page_plan_cache


def test_page_plan_streams_masks_when_over_the_budget(monkeypatch) -> None:
    r"""
    A plan that cannot be retained still yields correct attention.

    The per-page mask is a cache, not a requirement: when the element budget is
    exceeded, the plan keeps only the position tables, and the page loop rebuilds
    each mask and each distance page one at a time.

    """

    monkeypatch.setattr("inference.kv_cache.constants._PAGE_PLAN_CACHE_MAX_ELEMENTS", 0)
    cache = _gqa_cache()
    _fill(cache, [7], seed=41)
    generator = torch.Generator().manual_seed(42)
    query = torch.randn(1, 4, 1, 8, generator=generator)
    suffix_key = torch.randn(1, cache.num_kv_heads, 1, 8, generator=generator)
    suffix_value = torch.randn(1, cache.num_kv_heads, 1, 8, generator=generator)
    expected = _dense_paged_reference(
        cache, [0], 0, query, suffix_key=suffix_key, suffix_value=suffix_value
    )
    output = cache.paged_attention_batch(
        query, [0], 0, suffix_key=suffix_key, suffix_value=suffix_value
    )
    torch.testing.assert_close(output, expected, rtol=0.0, atol=1e-5)
    with cache._page_plan_cache_lock:
        plan = next(iter(cache._page_plan_cache.values()))
    assert plan.keeps is None
    assert plan.recencies is None


def test_paged_layer_view_stores_new_tokens_and_reports_positions() -> None:
    cache = _gqa_cache()
    _fill(cache, [3, 6], seed=13)
    lengths = [cache.sequence_length(slot) for slot in (0, 1)]
    views = cache.layer_views([0, 1], history_lengths=lengths)
    assert len(views) == cache.num_layers
    positions = views[0].position_ids(1, device=torch.device("cpu"), dtype=torch.long)
    assert positions.tolist() == [[3], [6]]
    generator = torch.Generator().manual_seed(14)
    query = torch.randn(2, 4, 1, 8, generator=generator)
    suffix_key = torch.randn(2, cache.num_kv_heads, 1, 8, generator=generator)
    suffix_value = torch.randn(2, cache.num_kv_heads, 1, 8, generator=generator)
    expected = _dense_paged_reference(
        cache, [0, 1], 0, query, suffix_key=suffix_key, suffix_value=suffix_value
    )
    output = views[0].attend(query, suffix_key, suffix_value, scale=8**-0.5, window=None)
    assert output.shape == (2, 4, 1, 8)
    assert [cache.sequence_length(slot) for slot in (0, 1)] == [4, 7]
    stored_key, _, _ = cache.get_batch([0, 1], 0)
    torch.testing.assert_close(stored_key[0, :, 3:4], suffix_key[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(stored_key[1, :, 6:7], suffix_key[1], rtol=0.0, atol=0.0)
    torch.testing.assert_close(output, expected, rtol=0.0, atol=1e-5)


def test_paged_attention_support_declares_latent_limitation() -> None:
    dense = _gqa_cache()
    assert dense.paged_attention_support().available is True
    assert dense.paged_attention_support().page_size == dense.block_size
    latent = KVQuantizedCache(
        num_layers=1,
        num_kv_heads=1,
        head_dimension=4,
        block_size=4,
        dtype=torch.float32,
        quantization="int8",
        latent_width=3,
        decoupled_width=1,
    )
    support = latent.paged_attention_support()
    assert support.available is False
    assert support.requires_latent_projection is True
    assert "projection" in support.reason


def test_paged_latent_projection_matches_dense_reference() -> None:
    r"""Latent pages are served correctly when the caller provides the projection."""
    cache = KVQuantizedCache(
        num_layers=1,
        num_kv_heads=1,
        head_dimension=4,
        block_size=4,
        dtype=torch.float32,
        quantization="int8",
        latent_width=3,
        decoupled_width=1,
    )
    cache.allocate(1)
    generator = torch.Generator().manual_seed(15)
    cache.append(
        0,
        0,
        (torch.randn(1, 5, 3, generator=generator), torch.randn(1, 5, 1, generator=generator)),
    )
    cache.evict_sliding_window(0)

    def project(compressed: torch.Tensor, rope: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key = torch.cat((compressed[..., :3], rope), dim=-1)
        return key.unsqueeze(1), key.unsqueeze(1) * 0.5

    query = torch.randn(1, 4, generator=generator)
    output = cache.paged_attention(query, 0, 0, latent_projection=project)
    compressed, rope, _ = cache.get_batch([0], 0)
    key, value = project(compressed, rope)
    scores = torch.einsum("d,td->t", query[0], key[0, 0]) * 4**-0.5
    expected = torch.softmax(scores, dim=-1) @ value[0, 0]
    assert output.shape == (1, 4)
    torch.testing.assert_close(output[0], expected, rtol=0.0, atol=5e-2)


def test_paged_attention_rejects_empty_history_and_bad_queries() -> None:
    cache = _gqa_cache()
    _fill(cache, [4, 0], seed=16)
    with pytest.raises(ValueError):
        cache.paged_attention(torch.randn(4, 8), 1, 0)
    with pytest.raises(ValueError):
        cache.paged_attention(torch.randn(3, 8), 0, 0)
    with pytest.raises(ValueError):
        cache.paged_attention(torch.randn(4), 0, 0)
    with pytest.raises(ValueError):
        cache.paged_attention_batch(
            torch.randn(1, 3, 1, 8), [0], 0, suffix_key=torch.randn(1, 2, 1, 8)
        )
    with pytest.raises(ValueError):
        cache.paged_attention_batch(torch.randn(1, 4, 1, 8), [0], 0, top_k=0)


def test_quantize_values_validates_its_shape_contract() -> None:
    r"""
    ``amax(dim=(-3, -1))`` only means something for the documented shapes.

    A caller that drops or adds a dimension would be quantized along the wrong axis
    and fail far away, inside the ``_scales`` assignment, so both shape errors are
    rejected at the boundary.

    """
    cache = _gqa_cache(quantization="int8")
    stored, scale = cache._quantize_values(torch.randn(2, 2, 4, 8))
    assert stored.shape == (2, 2, 4, 8)
    assert scale.shape == (2, 2, 1, 1)
    blocks, _ = cache._quantize_values(torch.randn(3, 2, 2, 4, 8))
    assert blocks.shape == (3, 2, 2, 4, 8)
    with pytest.raises(ValueError, match=r"\[blocks, 2, K, block, D\]"):
        cache._quantize_values(torch.randn(1, 2, 2, 4, 8, 2))
    with pytest.raises(ValueError, match="block_size=4"):
        cache._quantize_values(torch.randn(2, 2, 3, 8))


def test_pool_growth_leaves_every_free_block_unowned() -> None:
    r"""
    A block in the free list has no owner, whether just grown or reused.

    ``_reserve`` grows the pool straight into the free list, so a newly grown block
    must enter there with refcount zero: any reader that counts owners on a free
    block will see phantom allocation.

    """
    cache = PagedKVCache(
        num_layers=1,
        num_kv_heads=1,
        head_dimension=4,
        block_size=4,
        dtype=torch.float32,
    )
    cache.allocate(1)
    cache.reserve_for_length(0, 4)
    assert len(cache._free_blocks) == 0
    cache.release_blocks(cache.block_table(0))
    cache.reserve_for_length(0, 12)
    assert all(cache._refcounts[block] == 1 for block in cache.block_table(0))
    cache.release_blocks(cache.block_table(0))
    assert cache._free_blocks
    assert all(cache._refcounts[block] == 0 for block in cache._free_blocks)


def test_base_latent_cache_first_append_allocates_its_pages() -> None:
    r"""The first latent append is what allocates the latent pools."""
    cache = PagedKVCache(
        num_layers=2,
        num_kv_heads=1,
        head_dimension=4,
        block_size=4,
        dtype=torch.float32,
        latent_width=6,
        decoupled_width=2,
    )
    cache.allocate(1)
    payload = (torch.randn(6, 7), torch.randn(2, 7))
    for layer_index in range(2):
        cache.append(0, layer_index, payload)
    cache.append(0, 0, (torch.randn(6, 1), torch.randn(2, 1)))
    assert cache.sequence_length(0) == 8
    compressed, rope, lengths = cache.get_batch([0], 0)
    assert lengths == [8]
    assert compressed.shape == (1, 8, 6)
    assert rope.shape == (1, 8, 2)
    assert torch.isfinite(compressed).all() and torch.isfinite(rope).all()


def _single_layer_cache(quantized: bool = False) -> PagedKVCache:
    cache: PagedKVCache
    if quantized:
        cache = KVQuantizedCache(
            num_layers=1,
            num_kv_heads=1,
            head_dimension=2,
            block_size=4,
            dtype=torch.float32,
            quantization="int8",
        )
    else:
        cache = PagedKVCache(
            num_layers=1, num_kv_heads=1, head_dimension=2, block_size=4, dtype=torch.float32
        )
    cache.allocate(2)
    return cache


def test_releasing_a_free_block_raises_instead_of_aliasing_it() -> None:
    r"""
    A block pushed onto the free list twice would be handed to two sequences.

    Both reservation attempts stamp ``refcounts=1`` onto the same physical block,
    so the key/value writes of the two sequences overwrite each other while the
    statistics still count one healthy block.

    """
    cache = _single_layer_cache()
    cache.append(0, 0, torch.ones(1, 8, 2), torch.ones(1, 8, 2))
    blocks = cache.block_table(0)
    cache.release_blocks(blocks)
    free_after = cache.stats.free_blocks
    with pytest.raises(ValueError, match="released more times"):
        cache.release_blocks(blocks)
    assert cache.stats.free_blocks == free_after

    fresh = _single_layer_cache()
    fresh.append(0, 0, torch.ones(1, 8, 2), torch.ones(1, 8, 2))
    owned = fresh.block_table(0)
    fresh.release_blocks(owned + owned)
    assert all(block in fresh._free_blocks for block in owned)


def test_a_shared_block_is_released_once_per_owner() -> None:
    r"""An owning reference is not an error: a block is only free once the last owner releases
    it."""
    cache = _single_layer_cache()
    cache.append(0, 0, torch.ones(1, 8, 2), torch.ones(1, 8, 2))
    blocks = cache.block_table(0)
    cache.retain_blocks(blocks)
    cache.free(0)
    cache.release_blocks(blocks)
    assert cache.stats.free_blocks == 2
    with pytest.raises(ValueError, match="released more times"):
        cache.release_blocks(blocks)


def test_free_all_returns_every_block_to_the_free_list() -> None:
    r"""
    After ``free_all`` every block is available, by definition.

    A caller that keeps the list of those ids will retain a block that is
    simultaneously available to any new sequence, so the two collide. The cache
    cannot clear the caller's list, so the contract is written explicitly on the
    method rather than left to be inferred.

    """
    cache = _single_layer_cache()
    cache.append(0, 0, torch.ones(1, 8, 2), torch.ones(1, 8, 2))
    cache.append(1, 0, torch.ones(1, 8, 2), torch.ones(1, 8, 2))
    assert cache.stats.used_blocks == 4
    cache.free_all()
    assert cache.stats.used_blocks == 0
    assert set(cache._free_blocks) == set(range(4))


def test_free_all_resets_the_peak_high_water_mark() -> None:
    r"""
    An emptied pool has no high-water mark left to report.

    ``clear()`` resets ``peak_blocks`` but ``free_all()`` does not, so a cache
    reused across many requests still reports the previous request's peak in
    ``stats()`` even after it holds very little.

    """
    cache = _single_layer_cache()
    cache.append(0, 0, torch.ones(1, 8, 2), torch.ones(1, 8, 2))
    assert cache.stats.peak_blocks == 2
    cache.free_all()
    assert cache.peak_blocks == 0
    assert cache.stats.peak_blocks == 0


def test_layer_groups_must_be_declared_before_the_pool_exists() -> None:
    r"""
    Grouping changes the pool's physical layer count, so it is not a runtime parameter.

    ``_ensure_capacity`` sizes the flat pool by ``num_groups``, so a cache that
    already holds blocks with a layer axis no longer matches the mapping that a
    later ``configure_layer_groups`` call will install. Silently reinterpreting it
    would make every reader of a group hit another layer's key.

    """
    cache = PagedKVCache(
        num_layers=3, num_kv_heads=1, head_dimension=2, block_size=4, dtype=torch.float32
    )
    cache.allocate(1)
    cache.append(0, 0, torch.ones(1, 4, 2), torch.ones(1, 4, 2))
    with pytest.raises(RuntimeError, match="before cache allocation"):
        cache.configure_layer_groups({0: 0, 1: 0, 2: 1})


def test_an_alias_cannot_overwrite_its_owner_with_different_keys() -> None:
    r"""
    The single-writer rule, as seen from the reader's side.

    Every layer in a step writes to the cache, so an aliased layer still calls
    ``append`` -- with its own key. Accepting that write would replace the owner's
    history with another layer's contents, and every reader of the group would
    see wrong tokens. Instead, the append is a no-op.

    """
    cache = PagedKVCache(
        num_layers=2, num_kv_heads=1, head_dimension=2, block_size=4, dtype=torch.float32
    )
    cache.configure_layer_groups({0: 0, 1: 0})
    cache.allocate(1)
    owner = torch.arange(8, dtype=torch.float32).reshape(1, 4, 2)
    impostor = owner + 100.0
    cache.append(0, 0, owner, owner * 10)
    cache.append(0, 1, impostor, impostor * 10)

    assert torch.equal(cache.get(0, 0)[0], owner)
    assert torch.equal(cache.get(0, 1)[0], owner), "the alias lost the owner's history"
    assert torch.equal(cache.get(0, 1)[1], owner * 10)
    assert cache.sequence_length(0) == 4
