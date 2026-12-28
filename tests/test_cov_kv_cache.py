r"""
Coverage tests for paths that ``tests/test_kv_cache.py`` never touches.

Each test here asserts a contract or a silent regression: parameter checks, latent (MLA) payload
handling, cross-layer group metadata, copy-on-write of a *shared* block, quantization
bookkeeping, and the int8/fp8 codec.
"""

from __future__ import annotations

import math
import re

import pytest
import torch

from inference.kv_cache import (
    KVGroup,
    KVQuantizedCache,
    LayerKVMapping,
    PagedKVCache,
    fp8_e4m3_decode,
    fp8_e4m3_encode,
)
from inference.kv_cache.streaming import _streamed_attention
from model.attention import PagedAttentionUnsupported, SparseBlockSelection


def _kv_cache(**overrides: object) -> PagedKVCache:
    settings: dict[str, object] = {
        "num_layers": 1,
        "num_kv_heads": 1,
        "head_dimension": 4,
        "block_size": 4,
        "dtype": torch.float32,
    }
    settings.update(overrides)
    return PagedKVCache(**settings)  # type: ignore[arg-type]


def _quantized_cache(**overrides: object) -> KVQuantizedCache:
    settings: dict[str, object] = {
        "num_layers": 1,
        "num_kv_heads": 1,
        "head_dimension": 4,
        "block_size": 4,
        "dtype": torch.float32,
        "quantization": "int8",
    }
    settings.update(overrides)
    return KVQuantizedCache(**settings)  # type: ignore[arg-type]


def _latent_cache(*, latent_width: int = 6, decoupled_width: int = 2) -> PagedKVCache:
    return _kv_cache(latent_width=latent_width, decoupled_width=decoupled_width)


def _quantized_latent_cache(
    *, latent_width: int = 6, decoupled_width: int = 2, **overrides: object
) -> KVQuantizedCache:
    return _quantized_cache(latent_width=latent_width, decoupled_width=decoupled_width, **overrides)


def _ones(tokens: int, head_dimension: int = 4) -> torch.Tensor:
    return torch.ones(1, tokens, head_dimension, dtype=torch.float32)


def test_streamed_attention_rejects_a_chunk_that_is_not_a_key_value_pair() -> None:
    r"""A page chunk is ``[rows, kv_heads, tokens, dim]`` for both key and value."""
    query = torch.zeros(2, 2, 1, 4)
    with pytest.raises(ValueError, match="matching \\[rows, kv_heads, tokens, dim\\] pairs"):
        _streamed_attention(
            query, [(torch.zeros(2, 2, 4), torch.zeros(2, 2, 4), None, None)], scale=1.0
        )
    with pytest.raises(ValueError, match="matching"):
        _streamed_attention(
            query,
            [(torch.zeros(2, 1, 4, 4), torch.zeros(2, 1, 5, 4), None, None)],
            scale=1.0,
        )


def test_streamed_attention_rejects_a_chunk_that_does_not_match_the_query() -> None:
    r"""The row count and head dimension come from the query; a mismatch is the caller's fault."""
    query = torch.zeros(2, 2, 1, 4)
    with pytest.raises(ValueError, match="rows and head dimension must match the query"):
        _streamed_attention(
            query, [(torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 4, 4), None, None)], scale=1.0
        )
    with pytest.raises(ValueError, match="rows and head dimension must match the query"):
        _streamed_attention(
            query, [(torch.zeros(2, 1, 4, 8), torch.zeros(2, 1, 4, 8), None, None)], scale=1.0
        )


def test_streamed_attention_requires_query_heads_to_be_a_multiple_of_kv_heads() -> None:
    r"""Grouped-query attention reads the KV head ``h // (H // K)``, so ``K`` must divide ``H``."""
    query = torch.zeros(1, 4, 1, 4)
    with pytest.raises(ValueError, match="multiple of the chunk kv head count"):
        _streamed_attention(
            query, [(torch.zeros(1, 3, 4, 4), torch.zeros(1, 3, 4, 4), None, None)], scale=1.0
        )


def test_a_recency_page_without_per_head_rates_is_rejected() -> None:
    r"""A page carrying a distance term cannot be scored if the model rate is missing."""
    query = torch.zeros(1, 1, 1, 4)
    page = torch.zeros(1, 1, 2, 4)
    recency = torch.zeros(1, 1, 1, 2)
    with pytest.raises(ValueError, match="requires per-head rates"):
        _streamed_attention(query, [(page, page, None, recency)], scale=1.0)


def test_recency_rates_must_hold_one_value_per_query_head() -> None:
    r"""Broadcasting a wrong rate will silently score the wrong heads."""
    query = torch.zeros(1, 2, 1, 4)
    page = torch.zeros(1, 1, 2, 4)
    recency = torch.zeros(1, 1, 1, 2)
    with pytest.raises(ValueError, match="one rate per query head: got 3 for 2 heads"):
        _streamed_attention(
            query, [(page, page, None, recency)], scale=1.0, recency_rates=torch.zeros(3)
        )


def test_top_k_attention_needs_at_least_one_key() -> None:
    r"""An empty history has no candidates, so top-k softmax is undefined."""
    cache = _kv_cache()
    cache.allocate(1)
    with pytest.raises(ValueError, match="top_k attention requires at least one key"):
        cache.paged_attention_batch(torch.zeros(1, 1, 1, 4), [0], 0, top_k=1)


def test_recency_rates_reweight_the_streamed_attention() -> None:
    r"""The distance prior is ``rate * log1p(age)``; a zero rate changes nothing."""
    cache = _kv_cache(head_dimension=2)
    key = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]])
    value = torch.tensor([[[10.0, 0.0], [20.0, 0.0], [30.0, 0.0]]])
    cache.allocate(1)
    cache.append(0, 0, key, value)
    query = torch.tensor([[[[1.0, 0.0]]]])

    plain = cache.paged_attention_batch(query, [0], 0)
    assert torch.equal(
        plain, cache.paged_attention_batch(query, [0], 0, recency_rates=torch.zeros(1))
    )
    recency = cache.paged_attention_batch(query, [0], 0, recency_rates=torch.tensor([10.0]))
    assert plain[0, 0, 0, 0] == pytest.approx(20.0, abs=0.05)
    assert recency[0, 0, 0, 0] == pytest.approx(30.0, abs=0.2)

    suffix = cache.paged_attention_batch(
        query,
        [0],
        0,
        suffix_key=torch.tensor([[[[0.0, 1.0]]]]),
        suffix_value=torch.tensor([[[[40.0, 0.0]]]]),
        recency_rates=torch.tensor([10.0]),
    )
    assert suffix[0, 0, 0, 0] == pytest.approx(40.0, abs=0.2)


def test_fp8_codec_round_trips_exactly_representable_values() -> None:
    r"""E4M3 has enough resolution for 0.5/1/2, so the round trip must be exact."""
    values = torch.tensor([0.5, 1.0, 2.0, -1.5], dtype=torch.float32)
    encoded, encoded_scale = fp8_e4m3_encode(values)
    assert encoded.dtype == torch.uint8 and encoded_scale.dtype == torch.uint8
    assert encoded.shape == values.shape
    assert encoded_scale.ndim == 0, "a scalar scale is packed into a single byte"
    decoded = fp8_e4m3_decode(encoded, encoded_scale)
    torch.testing.assert_close(decoded, values, rtol=0.0, atol=0.0)


def test_fp8_codec_applies_a_scalar_scale_and_keeps_the_output_finite() -> None:
    r"""A non-1 scale is packed into the scale byte, and NaN never survives."""
    values = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float32) * 2.0
    encoded, encoded_scale = fp8_e4m3_encode(values, 2.0)
    torch.testing.assert_close(fp8_e4m3_decode(encoded, encoded_scale), values, rtol=0.0, atol=0.0)
    torch.testing.assert_close(fp8_e4m3_decode(encoded, 2.0), values, rtol=0.0, atol=0.0)
    nan_encoded, _ = fp8_e4m3_encode(torch.tensor([float("nan"), float("inf")]))
    assert torch.isfinite(fp8_e4m3_decode(nan_encoded, 1.0)).all()


def test_fp8_encode_honours_a_tensor_scale_device_and_dtype() -> None:
    values = torch.tensor([1.0, -1.0], dtype=torch.float32)
    encoded, encoded_scale = fp8_e4m3_encode(values, torch.tensor([0.5, 0.5]))
    assert encoded_scale.shape == (2,)
    torch.testing.assert_close(fp8_e4m3_decode(encoded, encoded_scale), values, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_layers": 0},
        {"num_kv_heads": -1},
        {"head_dimension": 0},
        {"block_size": 0},
    ],
)
def test_cache_rejects_a_non_positive_dimension(overrides: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="cache dimensions and block_size must be positive"):
        _kv_cache(**overrides)


def test_cache_rejects_a_non_positive_max_blocks() -> None:
    with pytest.raises(ValueError, match="max_blocks must be positive when provided"):
        _kv_cache(max_blocks=0)


def test_cache_rejects_a_growth_factor_below_one() -> None:
    r"""A shrink factor would copy a larger pool down to a smaller one on every growth."""
    with pytest.raises(ValueError, match=re.escape("growth_factor must be at least 1.0")):
        _kv_cache(growth_factor=0.5)


@pytest.mark.parametrize(
    "overrides",
    [{"latent_width": 6}, {"decoupled_width": 2}, {"latent_width": 0, "decoupled_width": 2}],
)
def test_latent_widths_must_be_given_and_positive_together(overrides: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="must both be positive or both be omitted"):
        _kv_cache(**overrides)


def test_layer_kv_mapping_supplies_both_the_mapping_and_the_modes() -> None:
    r"""``LayerKVMapping`` is a single parameter; both halves must be unpacked."""
    cache = _kv_cache(num_layers=3)
    table = cache.configure_layer_groups(
        LayerKVMapping(layer_to_group={0: 0, 1: 0, 2: 1}, modes={1: "REUSE", 2: "FULL"})
    )
    assert table.num_groups == 2
    assert table.group_to_layers == {0: (0, 1), 1: (2,)}
    assert table.group_for(1).group_id == 0
    assert table.group_for(2).layers == (2,)
    assert cache.layer_to_group == {0: 0, 1: 0, 2: 1}
    mapping = LayerKVMapping(layer_to_group={0: 0, 1: 1, 2: 1}, modes={1: "FULL", 2: "REUSE"})
    assert mapping.group_for(0) == 0 and mapping.group_for(2) == 1


def test_an_unknown_group_mode_is_rejected() -> None:
    cache = _kv_cache(num_layers=2)
    with pytest.raises(ValueError, match="group mode must be FULL, REUSE, or REINDEX"):
        cache.configure_layer_groups(modes={0: "FULL", 1: "SHARE"})


def test_reuse_on_the_first_layer_has_no_group_to_alias() -> None:
    r"""``REUSE`` at layer 0 has no preceding group; silently creating one costs a page."""
    cache = _kv_cache(num_layers=2)
    with pytest.raises(ValueError, match="group mode must be FULL, REUSE, or REINDEX"):
        cache.configure_layer_groups(modes={0: "REUSE", 1: "FULL"})


def test_a_layer_mapping_must_cover_every_layer() -> None:
    r"""An unmapped layer would index into a group that was never allocated."""
    cache = _kv_cache(num_layers=3)
    with pytest.raises(ValueError, match="mapping must specify every layer"):
        cache.configure_layer_groups({0: 0, 1: 1})
    with pytest.raises(ValueError, match="mapping must specify every layer"):
        cache.configure_layer_groups({0: 0, 1: 1, 7: 2})


def test_set_layer_mode_rebuilds_the_table_from_a_full_baseline() -> None:
    cache = _kv_cache(num_layers=3)
    table = cache.set_layer_mode(1, "REUSE")
    assert table.num_groups == 2
    assert table.group_to_layers == {0: (0, 1), 1: (2,)}
    assert cache.num_groups == 2


def test_get_kv_group_without_a_table_describes_a_single_layer() -> None:
    r"""Non-merged layers are their own single-page group, so reads still resolve."""
    cache = _kv_cache(num_layers=2)
    group = cache.get_kv_group(1)
    assert group == KVGroup(1, (1,), "FULL")
    assert cache.group_table is None
    assert cache.num_groups == 2
    assert cache.group_to_layers == {0: (0,), 1: (1,)}


def test_get_kv_group_follows_the_configured_table() -> None:
    cache = _kv_cache(num_layers=2)
    table = cache.set_layer_mode(1, "REUSE")
    assert cache.group_table is table
    assert cache.get_kv_group(1).group_id == 0
    assert cache.group_to_layers == {0: (0, 1)}
    assert cache.layer_to_index_group == {}, "REUSE aliases storage, it adds no metadata"
    with pytest.raises(IndexError, match="layer_index is out of range"):
        cache.get_kv_group(2)


def test_only_reindex_layers_get_index_metadata() -> None:
    r"""REUSE aliases the cache; REINDEX additionally needs its own metadata entry."""
    cache = _kv_cache(num_layers=3)
    assert cache.layer_to_index_group == {}
    table = cache.set_layer_mode(2, "REINDEX")
    assert table.metadata_groups == {2: 2}
    assert cache.layer_to_index_group == {2: 2}
    assert table.group_to_layers == {0: (0,), 1: (1, 2)}
    assert table.groups[0].mode == "FULL"
    assert table.groups[1].mode == "FULL"


def test_the_memory_report_carries_no_index_metric() -> None:
    r"""
    No ``index_bytes`` because nothing is measured to put there.

    Per-layer group indirection has no measured size: no config path fills
    ``KVGroup.index_metadata``, so that entry is a zero constant reported as
    a number of bytes. A number that cannot move is worse than a missing
    entry — a reader has no way to know it isn't real.
    """
    cache = _kv_cache(num_layers=2)
    table = cache.set_layer_mode(1, "REINDEX")
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    assert table.metadata_groups == {1: 1}
    assert table.num_groups == 1
    assert all(not group.index_metadata for group in table.groups)
    assert "index_bytes" not in cache.memory_report()


def test_the_layer_pool_is_unavailable_before_the_first_allocation() -> None:
    cache = _kv_cache()
    with pytest.raises(RuntimeError, match="paged KV cache is not allocated"):
        cache._layer_pool(0)
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    assert cache._layer_pool(0).shape[0] >= 1


def test_iter_blocks_stops_at_the_first_page_past_the_length() -> None:
    r"""A page reserved but never written has no valid tokens and ends the forward pass."""
    cache = _kv_cache()
    cache.allocate(1)
    assert cache.reserve_for_length(0, 8) == 2
    assert len(cache.block_table(0)) == 2
    assert list(cache.iter_blocks(0, 0)) == []


def test_page_table_reports_physical_ids_and_the_logical_length() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(5), _ones(5))
    pages, length = cache.page_table(0)
    assert pages.dtype == torch.int64
    assert pages.tolist() == cache.block_table(0)
    assert length == 5


def test_allocate_rejects_a_negative_slot_count() -> None:
    cache = _kv_cache()
    with pytest.raises(ValueError, match="num_sequences must be non-negative"):
        cache.allocate(-1)
    assert cache.num_sequences == 0


@pytest.mark.parametrize("length", [0, -3])
def test_blocks_for_length_of_a_non_positive_length_is_zero(length: int) -> None:
    assert _kv_cache().blocks_for_length(length) == 0


def test_reserve_for_length_rejects_a_negative_length() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    with pytest.raises(ValueError, match="length must be non-negative"):
        cache.reserve_for_length(0, -1)


@pytest.mark.parametrize("sequence_id", [-1, 1])
def test_an_unallocated_sequence_is_an_index_error(sequence_id: int) -> None:
    cache = _kv_cache()
    cache.allocate(1)
    with pytest.raises(IndexError, match="sequence_id is not allocated"):
        cache.sequence_length(sequence_id)
    with pytest.raises(IndexError, match="sequence_id is not allocated"):
        cache.block_table(sequence_id)


@pytest.mark.parametrize("layer_index", [-1, 1])
def test_a_layer_outside_the_cache_is_an_index_error(layer_index: int) -> None:
    cache = _kv_cache()
    cache.allocate(1)
    with pytest.raises(IndexError, match="layer_index is out of range"):
        cache.get(0, layer_index)
    with pytest.raises(IndexError, match="layer_index is out of range"):
        list(cache.iter_blocks(0, layer_index))


def test_growth_is_clamped_to_max_blocks_and_then_refused() -> None:
    r"""The pool must not exceed ``max_blocks``; the next request must be refused."""
    cache = _kv_cache(max_blocks=3, growth_factor=4.0)
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    assert cache._capacity == 1
    cache.append(0, 0, _ones(8), _ones(8))
    assert cache._capacity == 3, "growth must be clamped to max_blocks"
    assert len(cache.block_table(0)) == 3
    with pytest.raises(MemoryError, match="paged KV cache block limit exceeded"):
        cache.append(0, 0, _ones(4), _ones(4))
    assert cache.sequence_length(0) == 12


def test_growing_a_latent_cache_preserves_the_pages_already_written() -> None:
    r"""Growing the pool must also copy latent pages, or old tokens would be lost."""
    cache = _latent_cache()
    cache.allocate(1)
    cache.append(0, 0, (torch.arange(6, dtype=torch.float32).expand(4, 6), torch.zeros(2, 4)))
    assert cache._capacity == 1
    second = torch.full((6, 4), 2.0)
    cache.append(0, 0, (second, torch.full((2, 4), 3.0)))
    assert cache._capacity == 2
    third = torch.full((6, 4), 4.0)
    cache.append(0, 0, (third, torch.full((2, 4), 5.0)))
    assert cache._capacity == 4, "the third append forces a pool regrow"
    compressed, rope, lengths = cache.get_batch([0], 0)
    assert lengths == [12]
    torch.testing.assert_close(compressed[0, 4:8], second.transpose(0, 1), rtol=0.0, atol=0.0)
    torch.testing.assert_close(compressed[0, 8:12], third.transpose(0, 1), rtol=0.0, atol=0.0)
    torch.testing.assert_close(rope[0, 8:12], torch.full((4, 2), 5.0), rtol=0.0, atol=0.0)


def test_reserving_nothing_allocates_nothing() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    capacity, used = cache._capacity, cache.used_blocks
    assert cache._reserve(0) == []
    assert cache._capacity == capacity and cache.used_blocks == used


@pytest.mark.parametrize("block_id", [-1, 3])
def test_retain_rejects_a_block_that_was_never_allocated(block_id: int) -> None:
    cache = _kv_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(5), _ones(5))
    with pytest.raises(IndexError, match="block_id is not allocated"):
        cache.retain_blocks([block_id])
    assert cache._refcounts[0] == 1


@pytest.mark.parametrize("block_id", [-1, 3])
def test_release_rejects_a_block_that_was_never_allocated(block_id: int) -> None:
    cache = _kv_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(5), _ones(5))
    with pytest.raises(IndexError, match="block_id is not allocated"):
        cache.release_blocks([block_id])
    assert cache._refcounts[0] == 1


def test_attach_blocks_rejects_a_negative_length() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    with pytest.raises(ValueError, match="length must be non-negative"):
        cache.attach_blocks(0, [], -1)


def test_attach_blocks_refuses_a_sequence_that_already_holds_pages() -> None:
    r"""Re-attaching would silently drop the pages the sequence owned."""
    cache = _kv_cache()
    cache.allocate(2)
    cache.append(0, 0, _ones(4), _ones(4))
    with pytest.raises(ValueError, match="attach_blocks requires an empty sequence"):
        cache.attach_blocks(0, cache.block_table(1), 4)


def test_attach_blocks_refuses_a_short_block_list() -> None:
    r"""Too few pages would make the pointer length exceed the block table."""
    cache = _kv_cache()
    cache.allocate(2)
    cache.append(0, 0, _ones(8), _ones(8))
    with pytest.raises(ValueError, match="does not cover the requested length"):
        cache.attach_blocks(1, cache.block_table(0)[:1], 8)
    assert cache.block_table(1) == []
    assert cache._refcounts[cache.block_table(0)[0]] == 1


def test_attach_blocks_of_an_empty_prefix_owns_nothing() -> None:
    cache = _kv_cache()
    cache.allocate(2)
    assert cache.attach_blocks(1, [], 0) == 0
    assert cache.block_table(1) == []
    assert cache.sequence_length(1) == 0


def test_writing_into_a_shared_block_copies_it_first() -> None:
    r"""A shared prefix remains readable by the other owner after a write."""
    cache = _kv_cache(head_dimension=2)
    cache.allocate(2)
    prefix = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2)
    cache.append(0, 0, prefix, prefix)
    cache.attach_blocks(1, cache.block_table(0), 3)
    assert cache._refcounts[0] == 2

    extra = torch.full((1, 1, 2), 99.0)
    cache.append(1, 0, extra, extra, advance=False)
    assert cache.block_table(1)[0] != cache.block_table(0)[0]
    assert cache._refcounts[0] == 1

    source, _ = cache.get(0, 0)
    torch.testing.assert_close(source[0, :3], prefix[0], rtol=0.0, atol=0.0)
    target, _ = cache.get(1, 0)
    torch.testing.assert_close(target[0, :2], prefix[0, :2], rtol=0.0, atol=0.0)
    torch.testing.assert_close(target[0, 2], extra[0, 0], rtol=0.0, atol=0.0)
    assert cache._copy_on_write(1, 0) == cache.block_table(1)[0]


def test_writing_into_a_shared_latent_block_copies_both_components() -> None:
    r"""Both the compressed page *and* the rope page must be copied, or one of them goes stale."""
    cache = _latent_cache()
    cache.allocate(2)
    prefix = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    rope = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    cache.append(0, 0, (prefix, rope))
    cache.attach_blocks(1, cache.block_table(0), 4)
    assert cache._refcounts[cache.block_table(0)[0]] == 2

    extra = torch.full((6, 2), 3.0)
    cache.append(1, 0, (extra, torch.full((1, 2, 2), 4.0)), advance=False)
    assert cache.block_table(1)[0] != cache.block_table(0)[0]

    source, source_rope = cache.get(0, 0)
    torch.testing.assert_close(source, prefix, rtol=0.0, atol=0.0)
    torch.testing.assert_close(source_rope, rope, rtol=0.0, atol=0.0)
    target, target_rope = cache.get(1, 0)
    torch.testing.assert_close(target[:, :2], prefix[:, :2], rtol=0.0, atol=0.0)
    torch.testing.assert_close(target[:, 2:], extra, rtol=0.0, atol=0.0)
    torch.testing.assert_close(target_rope[:, :2], rope[:, :2], rtol=0.0, atol=0.0)
    torch.testing.assert_close(target_rope[:, 2:], torch.full((2, 2), 4.0), rtol=0.0, atol=0.0)


def test_an_explicit_advance_on_an_alias_moves_the_length_without_storing() -> None:
    r"""An aliased layer cannot write into the shared group, but the step has still advanced."""
    cache = _kv_cache(num_layers=2, num_kv_heads=1, head_dimension=2)
    cache.configure_layer_groups({0: 0, 1: 0})
    cache.allocate(1)
    cache.append(0, 0, torch.ones(1, 3, 2), torch.ones(1, 3, 2))
    assert cache.sequence_length(0) == 3

    cache.append(0, 1, torch.full((1, 5, 2), 7.0), torch.full((1, 5, 2), 7.0), advance=True)
    assert cache.sequence_length(0) == 5
    key, _ = cache.get(0, 0)
    torch.testing.assert_close(key[0, :3], torch.ones(3, 2), rtol=0.0, atol=0.0)
    assert torch.count_nonzero(key[0, 3:]) == 0, "the alias wrote into the owner's group"


def test_append_requires_a_value_for_the_shared_kv_cache() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    with pytest.raises(ValueError, match="value is required for the shared-KV cache"):
        cache.append(0, 0, _ones(4))


def test_append_accepts_one_sequence_at_a_time() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    with pytest.raises(ValueError, match="append accepts one sequence at a time"):
        cache.append(0, 0, torch.zeros(2, 1, 4, 4), torch.zeros(2, 1, 4, 4))

    key = torch.arange(4, dtype=torch.float32).reshape(1, 1, 1, 4)
    cache.append(0, 0, key, key * 2)
    stored, value = cache.get(0, 0)
    torch.testing.assert_close(stored[0, 0], key[0, 0, 0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(value[0, 0], key[0, 0, 0] * 2, rtol=0.0, atol=0.0)


def test_append_rejects_a_tensor_that_is_not_rank_three() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    with pytest.raises(ValueError, match=r"shape \[K, T, D\] or \[1, K, T, D\]"):
        cache.append(0, 0, torch.zeros(4, 4), torch.zeros(4, 4))
    with pytest.raises(ValueError, match=r"shape \[K, T, D\] or \[1, K, T, D\]"):
        cache.append(0, 0, torch.zeros(1, 4, 4), torch.zeros(4, 4))


def test_append_checks_the_key_shape_against_the_cache_dimensions() -> None:
    cache = _kv_cache(num_kv_heads=2, head_dimension=4)
    cache.allocate(1)
    with pytest.raises(ValueError, match="key shape does not match cache dimensions"):
        cache.append(0, 0, torch.zeros(1, 4, 4), torch.zeros(1, 4, 4))
    with pytest.raises(ValueError, match="key shape does not match cache dimensions"):
        cache.append(0, 0, torch.zeros(2, 4, 8), torch.zeros(2, 4, 8))


def test_append_rejects_mismatched_key_and_value() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    with pytest.raises(ValueError, match="key and value shapes must match"):
        cache.append(0, 0, torch.zeros(1, 4, 4), torch.zeros(1, 3, 4))


def test_latent_append_requires_a_compressed_and_rope_pair() -> None:
    cache = _latent_cache()
    cache.allocate(1)
    with pytest.raises(ValueError, match=r"MLA append expects \(compressed, key_rope\)"):
        cache.append(0, 0, _ones(4))
    with pytest.raises(ValueError, match=r"MLA append expects \(compressed, key_rope\)"):
        cache.append(0, 0, (torch.zeros(6, 4), torch.zeros(2, 4), torch.zeros(1)))


def test_latent_append_rejects_a_multi_sequence_payload() -> None:
    cache = _latent_cache()
    cache.allocate(1)
    with pytest.raises(ValueError, match="MLA append expects one sequence at a time"):
        cache.append(0, 0, (torch.zeros(2, 4, 6), torch.zeros(2, 4, 2)))
    with pytest.raises(ValueError, match="MLA append expects one sequence at a time"):
        cache.append(0, 0, (torch.zeros(1, 4, 6), torch.zeros(3, 4, 2)))


def test_latent_append_rejects_a_payload_that_is_not_latent_by_tokens() -> None:
    cache = _latent_cache()
    cache.allocate(1)
    with pytest.raises(ValueError, match=r"MLA payload must be \[latent_width,T\]"):
        cache.append(0, 0, (torch.zeros(6), torch.zeros(2)))
    with pytest.raises(ValueError, match=r"MLA payload must be \[latent_width,T\]"):
        cache.append(0, 0, (torch.zeros(6, 1), torch.zeros(2, 4)))


def test_latent_append_rejects_a_wrong_width_or_token_count() -> None:
    r"""A payload that is neither a valid layout nor a transpose of one is ambiguous."""
    cache = _latent_cache()
    cache.allocate(1)
    with pytest.raises(ValueError, match=r"MLA payload must be \[latent_width,T\]"):
        cache.append(0, 0, (torch.zeros(7, 4), torch.zeros(2, 4)))
    with pytest.raises(ValueError, match=r"MLA payload must be \[latent_width,T\]"):
        cache.append(0, 0, (torch.zeros(6, 4), torch.zeros(2, 5)))


def test_latent_append_stores_a_transposed_tokens_by_width_payload() -> None:
    r"""``[T, width]`` is transposed into the stored layout ``[width, T]``."""
    cache = _latent_cache()
    cache.allocate(1)
    compressed = torch.arange(18, dtype=torch.float32).reshape(3, 6)
    rope = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    cache.append(0, 0, (compressed, rope))
    got_compressed, got_rope = cache.get(0, 0)
    assert got_compressed.shape == (6, 3) and got_rope.shape == (2, 3)
    torch.testing.assert_close(got_compressed, compressed.transpose(0, 1), rtol=0.0, atol=0.0)
    torch.testing.assert_close(got_rope, rope.transpose(0, 1), rtol=0.0, atol=0.0)


def test_latent_append_stores_a_batched_payload() -> None:
    cache = _latent_cache()
    cache.allocate(1)
    compressed = torch.randn(1, 3, 6)
    rope = torch.randn(1, 3, 2)
    cache.append(0, 0, (compressed, rope))
    got_compressed, got_rope = cache.get(0, 0)
    torch.testing.assert_close(got_compressed, compressed[0].transpose(0, 1), rtol=0.0, atol=0.0)
    torch.testing.assert_close(got_rope, rope[0].transpose(0, 1), rtol=0.0, atol=0.0)


def test_an_empty_latent_payload_stores_nothing() -> None:
    cache = _latent_cache()
    cache.allocate(1)
    cache.append(0, 0, (torch.zeros(6, 0), torch.zeros(2, 0)))
    assert cache.sequence_length(0) == 0
    assert cache.used_blocks == 0


def test_get_on_an_empty_latent_sequence_returns_empty_pages() -> None:
    cache = _latent_cache()
    cache.allocate(1)
    compressed, rope = cache.get(0, 0)
    assert compressed.shape == (6, 0) and rope.shape == (2, 0)
    assert compressed.dtype == cache.dtype


def test_get_returns_the_transposed_latent_pages() -> None:
    cache = _latent_cache()
    cache.allocate(1)
    payload = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    cache.append(0, 0, (payload, torch.zeros(2, 4)))
    compressed, rope = cache.get(0, 0)
    torch.testing.assert_close(compressed, payload, rtol=0.0, atol=0.0)
    assert rope.shape == (2, 4)


def test_get_batch_on_empty_slots_returns_zero_length_pages() -> None:
    cache = _kv_cache()
    cache.allocate(2)
    key, value, lengths = cache.get_batch([0, 1], 0)
    assert lengths == [0, 0]
    assert key.shape == (2, 1, 0, 4) and value.shape == (2, 1, 0, 4)
    assert value is not key, "the empty value page must be a clone, not the key page"


def test_get_batch_on_empty_latent_slots_returns_zero_width_pages() -> None:
    cache = _latent_cache()
    cache.allocate(2)
    compressed, rope, lengths = cache.get_batch([0, 1], 0)
    assert lengths == [0, 0]
    assert compressed.shape == (2, 0, 6) and rope.shape == (2, 0, 2)


def test_a_shared_kv_cache_has_no_latent_pages_to_read() -> None:
    r"""The base latent reader substitutes a skip instead of indexing into two empty pools."""
    cache = _kv_cache()
    with pytest.raises(PagedAttentionUnsupported, match="no latent KV pages to read"):
        cache._read_latent_pages(torch.zeros(1, dtype=torch.long), 0)


def test_latent_pages_need_a_projection_before_they_can_be_scored() -> None:
    cache = _latent_cache()
    cache.allocate(1)
    cache.append(0, 0, (torch.arange(24, dtype=torch.float32).reshape(6, 4), torch.zeros(2, 4)))
    with pytest.raises(PagedAttentionUnsupported, match="caller-supplied key/value projection"):
        cache._page_key_value(torch.as_tensor([0]), 0, None)


def test_a_fully_evicted_history_returns_zero_filled_pages() -> None:
    r"""``lengths`` are absolute, so a window that has consumed all history still reports it
    correctly."""
    cache = _kv_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    cache._window_starts[0] = 4
    key, value, lengths = cache.get_batch([0], 0)
    assert lengths == [4]
    assert key.shape == (1, 1, 4, 4) and value.shape == (1, 1, 4, 4)
    assert torch.count_nonzero(key) == 0 and torch.count_nonzero(value) == 0


def test_an_orphaned_block_table_refuses_to_read_or_write() -> None:
    r"""A block table outliving its pool must fail loudly, not index ``None``."""
    cache = _kv_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    cache._pool = None
    with pytest.raises(RuntimeError, match="paged KV cache is not allocated"):
        cache.append(0, 0, _ones(4), _ones(4), advance=False)
    with pytest.raises(RuntimeError, match="paged KV cache is not allocated"):
        cache.get_batch([0], 0)


def test_a_shared_block_is_not_copied_into_a_dead_pool() -> None:
    r"""Copy-on-write reserves from the free list, so it still works when there is no pool."""
    cache = _kv_cache()
    cache.allocate(3)
    cache.append(0, 0, _ones(4), _ones(4))
    cache.append(1, 0, _ones(4), _ones(4))
    cache.free(1)
    cache.attach_blocks(2, cache.block_table(0), 4)
    cache._pool = None
    with pytest.raises(RuntimeError, match="paged KV cache is not allocated"):
        cache._copy_on_write(2, 0)


def test_paged_attention_rejects_a_query_that_is_not_rank_four() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    with pytest.raises(ValueError, match=r"query must have shape \[rows, heads, queries"):
        cache.paged_attention_batch(torch.zeros(4, 8), [0], 0)


def test_paged_attention_batch_size_must_match_the_slots() -> None:
    cache = _kv_cache()
    cache.allocate(2)
    cache.append(0, 0, _ones(4), _ones(4))
    cache.append(1, 0, _ones(4), _ones(4))
    with pytest.raises(ValueError, match="query batch must match the number of cache slots"):
        cache.paged_attention_batch(torch.zeros(1, 1, 1, 4), [0, 1], 0)


def test_paged_attention_checks_the_recency_rate_count() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    with pytest.raises(ValueError, match="one rate per query head: got 2 for 1 heads"):
        cache.paged_attention_batch(torch.zeros(1, 1, 1, 4), [0], 0, recency_rates=torch.zeros(2))


def test_history_ends_must_match_the_number_of_slots() -> None:
    cache = _kv_cache()
    cache.allocate(2)
    cache.append(0, 0, _ones(4), _ones(4))
    cache.append(1, 0, _ones(4), _ones(4))
    with pytest.raises(ValueError, match="history_ends must match the number of cache slots"):
        cache.paged_attention_batch(torch.zeros(2, 1, 1, 4), [0, 1], 0, history_ends=[4])


def test_paged_attention_rejects_more_cached_tokens_than_the_cache_holds() -> None:
    r"""
    ``history_ends`` is the caller's snapshot; reading past it would page into
    a block the sequence does not own.
    """
    cache = _kv_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    with pytest.raises(RuntimeError, match="but only 4 are retained"):
        cache.paged_attention_batch(torch.zeros(1, 1, 1, 4), [0], 0, history_ends=[8])


def test_the_new_chunk_must_be_supplied_as_a_key_and_value_pair() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    with pytest.raises(ValueError, match="must be provided together"):
        cache.paged_attention_batch(
            torch.zeros(1, 1, 1, 4), [0], 0, suffix_key=torch.zeros(1, 1, 1, 4)
        )
    with pytest.raises(ValueError, match="must be provided together"):
        cache.paged_attention_batch(
            torch.zeros(1, 1, 1, 4), [0], 0, suffix_value=torch.zeros(1, 1, 1, 4)
        )


def test_the_new_chunk_key_and_value_must_be_the_same_rank_four_shape() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    with pytest.raises(ValueError, match="same rank-4 shape"):
        cache.paged_attention_batch(
            torch.zeros(1, 1, 1, 4),
            [0],
            0,
            suffix_key=torch.zeros(1, 1, 1, 4),
            suffix_value=torch.zeros(1, 1, 1, 5),
        )
    with pytest.raises(ValueError, match="same rank-4 shape"):
        cache.paged_attention_batch(
            torch.zeros(1, 1, 1, 4),
            [0],
            0,
            suffix_key=torch.zeros(1, 1, 4),
            suffix_value=torch.zeros(1, 1, 4),
        )


def test_the_new_chunk_must_match_the_query_batch_and_length() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    with pytest.raises(ValueError, match="must match the query batch and query length"):
        cache.paged_attention_batch(
            torch.zeros(1, 1, 1, 4),
            [0],
            0,
            suffix_key=torch.zeros(2, 1, 1, 4),
            suffix_value=torch.zeros(2, 1, 1, 4),
        )
    with pytest.raises(ValueError, match="must match the query batch and query length"):
        cache.paged_attention_batch(
            torch.zeros(1, 1, 1, 4),
            [0],
            0,
            suffix_key=torch.zeros(1, 1, 2, 4),
            suffix_value=torch.zeros(1, 1, 2, 4),
        )


def test_the_new_chunk_kv_head_count_must_match_the_cache() -> None:
    cache = _kv_cache(num_kv_heads=2)
    cache.allocate(1)
    cache.append(0, 0, torch.ones(2, 4, 4), torch.ones(2, 4, 4))
    with pytest.raises(ValueError, match="suffix kv head count does not match the cache"):
        cache.paged_attention_batch(
            torch.zeros(1, 2, 1, 4),
            [0],
            0,
            suffix_key=torch.zeros(1, 1, 1, 4),
            suffix_value=torch.zeros(1, 1, 1, 4),
        )


def test_paged_attention_accepts_a_query_per_token_position() -> None:
    r"""The 3-D entry point keeps ``[heads, queries, dim]`` and attends causally."""
    cache = _kv_cache(head_dimension=2)
    key = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]])
    value = torch.tensor([[[10.0, 0.0], [20.0, 0.0], [30.0, 0.0]]])
    cache.allocate(1)
    cache.append(0, 0, key, value)
    query = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    output = cache.paged_attention(query, 0, 0)
    assert output.shape == (1, 2, 2)

    scale = 2**-0.5
    scores = torch.einsum("qd,nd->qn", query[0], key[0]) * scale
    expected = torch.einsum("qn,nc->qc", torch.softmax(scores, dim=-1), value[0])
    torch.testing.assert_close(output[0], expected, rtol=0.0, atol=1e-6)


def test_base_latent_pages_are_rebuilt_by_the_caller_projection() -> None:
    r"""A latent cache is only usable when the caller supplies the projection."""
    cache = _latent_cache(latent_width=4, decoupled_width=0 + 4)
    cache.allocate(1)
    compressed = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    cache.append(0, 0, (compressed, torch.zeros(4, 5)))

    def project(c: torch.Tensor, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key = c.unsqueeze(1)
        return key, key * 0.25

    query = torch.arange(4, dtype=torch.float32).reshape(1, 1, 1, 4)
    output = cache.paged_attention_batch(query, [0], 0, latent_projection=project)
    scores = torch.einsum("d,td->t", query[0, 0, 0], compressed) * 4**-0.5
    expected = torch.softmax(scores, dim=-1) @ (compressed * 0.25)
    torch.testing.assert_close(output[0, 0, 0], expected, rtol=0.0, atol=1e-5)


def test_layer_views_default_to_the_current_cached_lengths() -> None:
    cache = _kv_cache(num_layers=2)
    cache.allocate(2)
    cache.append(0, 0, _ones(3), _ones(3))
    cache.append(1, 0, _ones(6), _ones(6))
    views = cache.layer_views([0, 1])
    assert [view.history_lengths for view in views] == [(3, 6), (3, 6)]
    assert [view.layer_index for view in views] == [0, 1]


def test_layer_views_reject_a_history_length_count_mismatch() -> None:
    cache = _kv_cache()
    cache.allocate(2)
    cache.append(0, 0, _ones(3), _ones(3))
    with pytest.raises(ValueError, match="history_lengths must match the number of cache slots"):
        cache.layer_views([0, 1], history_lengths=[3])


def test_a_layer_view_rejects_tensors_that_are_not_rank_four() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(3), _ones(3))
    view = cache.layer_views([0])[0]
    with pytest.raises(ValueError, match="paged attention expects rank-4"):
        view.attend(
            torch.zeros(1, 1, 4), torch.zeros(1, 1, 1, 4), torch.zeros(1, 1, 1, 4), scale=0.5
        )


def test_a_layer_view_rejects_a_new_chunk_that_does_not_match_the_query() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(3), _ones(3))
    view = cache.layer_views([0])[0]
    with pytest.raises(ValueError, match="matching query and new key/value shapes"):
        view.attend(
            torch.zeros(1, 1, 1, 4), torch.zeros(1, 1, 1, 4), torch.zeros(1, 1, 2, 4), scale=0.5
        )
    with pytest.raises(ValueError, match="matching query and new key/value shapes"):
        view.attend(
            torch.zeros(1, 1, 1, 4),
            torch.zeros(1, 1, 2, 4),
            torch.zeros(1, 1, 2, 4),
            scale=0.5,
        )


def test_a_layer_view_cannot_write_latent_pages() -> None:
    r"""A frame view stores keys per head, which a latent page does not accept."""
    cache = _quantized_latent_cache(latent_width=3, decoupled_width=1)
    cache.allocate(1)
    cache.append(0, 0, (torch.randn(1, 3, 3), torch.randn(1, 3, 1)))
    view = cache.layer_views([0])[0]
    with pytest.raises(PagedAttentionUnsupported, match="cannot write latent"):
        view.attend(
            torch.zeros(1, 1, 1, 4), torch.zeros(1, 1, 1, 4), torch.zeros(1, 1, 1, 4), scale=0.5
        )


def test_copy_prefix_refuses_a_target_that_already_holds_pages() -> None:
    cache = _kv_cache()
    cache.allocate(2)
    cache.append(0, 0, _ones(4), _ones(4))
    cache.append(1, 0, _ones(4), _ones(4))
    with pytest.raises(ValueError, match="copy_prefix requires an empty target sequence"):
        cache.copy_prefix(0, 1)


def test_copying_an_empty_source_claims_no_blocks() -> None:
    r"""An empty history still mirrors the source's retained window, for free."""
    cache = _kv_cache()
    cache.allocate(2)
    cache.copy_prefix(0, 1)
    assert cache.sequence_length(1) == 0
    assert cache.block_table(1) == []
    assert cache.used_blocks == 0


def test_copy_prefix_duplicates_a_latent_history() -> None:
    cache = _latent_cache()
    cache.allocate(2)
    compressed = torch.randn(6, 4)
    rope = torch.randn(2, 4)
    cache.append(0, 0, (compressed, rope))
    cache.copy_prefix(0, 1)
    assert cache.block_table(1) != cache.block_table(0)
    copied, copied_rope = cache.get(1, 0)
    torch.testing.assert_close(copied, compressed, rtol=0.0, atol=0.0)
    torch.testing.assert_close(copied_rope, rope, rtol=0.0, atol=0.0)


def test_eviction_that_drops_nothing_reports_zero() -> None:
    cache = _kv_cache()
    cache.sliding_window = 8
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    assert cache.evict_sliding_window(0) == 0
    assert cache.block_table(0) != []


def test_estimate_bytes_per_token_is_zero_for_an_empty_cache() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    assert cache.estimate_bytes_per_token() == 0.0
    assert cache.estimate_bytes_per_token(include_metadata=False) == 0.0


def test_estimate_bytes_per_token_follows_the_stats() -> None:
    cache = _kv_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    stats = cache.stats
    assert stats.logical_tokens == 4
    assert cache.estimate_bytes_per_token() == stats.total_bytes / 4
    assert cache.estimate_bytes_per_token(include_metadata=False) == stats.persistent_bytes / 4
    assert cache.estimate_bytes_per_token(include_metadata=False) < (
        cache.estimate_bytes_per_token()
    )


def test_memory_report_accounts_for_data_index_and_metadata() -> None:
    cache = _kv_cache(num_layers=2)
    cache.set_layer_mode(1, "REINDEX")
    cache.allocate(1)
    cache.append(0, 0, _ones(5), _ones(5))
    stats = cache.stats
    report = cache.memory_report()
    assert report["global_kv_bytes"] == stats.persistent_bytes
    assert report["fp4_data_bytes"] == report["cold_bytes"] == stats.persistent_bytes
    assert report["local_kv_bytes"] == 0 and report["hot_bytes"] == 0
    assert report["scale_bytes"] == 0
    assert "index_bytes" not in report
    assert report["metadata_bytes"] == stats.metadata_bytes
    assert report["runtime_bytes"] == stats.total_bytes - stats.persistent_bytes
    assert report["allocator_bytes"] == cache._capacity * 8
    assert report["logical_tokens"] == 5
    assert report["global_bytes_per_token"] == stats.persistent_bytes / 5
    assert report["total_bytes_per_token"] == cache.estimate_bytes_per_token()
    assert report["num_groups"] == cache.num_groups == 1
    assert report["global_bytes_per_token"] == pytest.approx(cache.bytes_per_block * 2 / 5)


def test_mode_is_an_alias_for_quantization() -> None:
    assert _quantized_cache(mode="fp4").quantization == "fp4"


@pytest.mark.parametrize(
    ("storage_dtype", "expected"),
    [(torch.int8, "int8"), (torch.uint8, "fp4")],
)
def test_a_storage_dtype_selects_the_quantization(
    storage_dtype: torch.dtype, expected: str
) -> None:
    cache = _quantized_cache(quantization=storage_dtype)
    assert cache.quantization == expected
    assert cache.storage_dtype == (torch.int8 if expected == "int8" else torch.uint8)


def test_an_unsupported_storage_dtype_is_rejected() -> None:
    with pytest.raises(
        ValueError, match=re.escape("quantization dtype must be torch.int8 or torch.uint8")
    ):
        _quantized_cache(quantization=torch.float32)


def test_quantization_must_be_a_name_or_a_storage_dtype() -> None:
    with pytest.raises(TypeError, match="quantization must be a string or storage dtype"):
        _quantized_cache(quantization=8)  # type: ignore[arg-type]


def test_an_unknown_quantization_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported KV quantization"):
        _quantized_cache(quantization="float16")


def test_a_quantized_dtype_string_selects_the_quantization_and_the_dequant_dtype() -> None:
    r"""``dtype="fp4"`` selects a quantization scheme, not a storage format; reading dequantizes to
    bf16."""
    cache = _quantized_cache(dtype="fp4-e2m1")
    assert cache.quantization == "fp4"
    assert cache.dtype == torch.bfloat16
    assert _quantized_cache(dtype="i8").quantization == "int8"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("fp32", torch.float32),
        ("float32", torch.float32),
        ("bf16", torch.bfloat16),
        ("bfloat16", torch.bfloat16),
        ("fp16", torch.float16),
        ("float16", torch.float16),
    ],
)
def test_a_float_dtype_string_sets_the_dequantization_dtype(
    name: str, expected: torch.dtype
) -> None:
    r"""
    A dtype string is only a quantization-scheme name when it names exactly one.

    The ``int8``/``fp4`` aliases pick the storage format and pin the dequant
    dtype to bf16 (see the test above); any other string names a dynamic
    dtype and goes to the dequantization dtype table, setting the dtype the
    read produces.
    """
    cache = _quantized_cache(dtype=name)
    assert cache.dtype == expected
    assert cache.quantization == "int8"


def test_an_unknown_dtype_string_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported cache dtype: float8"):
        _quantized_cache(dtype="float8")


def test_an_integer_dtype_is_not_a_dequantization_dtype() -> None:
    with pytest.raises(ValueError, match="dtype must be a floating-point dequantization dtype"):
        _quantized_cache(dtype=torch.int32)  # type: ignore[arg-type]


@pytest.mark.parametrize("scale_group_size", [0, 8, 64])
def test_the_scale_group_size_is_fixed(scale_group_size: int) -> None:
    with pytest.raises(ValueError, match="scale_group_size must be 16 or 32"):
        _quantized_cache(scale_group_size=scale_group_size)


def test_an_unknown_cross_layer_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="cross_layer_mode must be FULL, REUSE, or REINDEX"):
        _quantized_cache(cross_layer_mode="share")


@pytest.mark.parametrize("sliding_window", [0, -4])
def test_a_non_positive_sliding_window_is_rejected(sliding_window: int) -> None:
    with pytest.raises(ValueError, match="sliding_window must be positive"):
        _quantized_cache(sliding_window=sliding_window)


@pytest.mark.parametrize(
    "overrides",
    [{"latent_width": 6}, {"decoupled_width": 2}, {"latent_width": 0, "decoupled_width": 2}],
)
def test_quantized_latent_widths_must_be_both_positive(overrides: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="latent_width and decoupled_width must both be positive"):
        _quantized_cache(**overrides)


def test_sync_latent_state_on_a_shared_kv_cache_changes_nothing() -> None:
    cache = _quantized_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    state = (list(cache._lengths), list(cache._block_tables), cache._next_block)
    cache._sync_latent_state()
    assert (cache._lengths, cache._block_tables, cache._next_block) == state


def test_reserve_for_length_without_a_latent_pair_uses_the_shared_pool() -> None:
    cache = _quantized_cache()
    cache.allocate(1)
    assert cache.reserve_for_length(0, 8) == 2
    assert len(cache.block_table(0)) == 2
    assert cache.quantized_pool is not None


def test_a_latent_cache_reserves_retains_releases_and_attaches_on_both_components() -> None:
    r"""Two component caches share a page table; splitting them would make them alias each other."""
    cache = _quantized_latent_cache()
    cache.allocate(2)
    assert cache.reserve_for_length(0, 8) == 2
    components = cache._latent_cache
    assert components is not None
    for component in components:
        assert component.block_table(0) == cache.block_table(0)
        assert component._next_block == 2

    cache.append(0, 0, (torch.ones(1, 4, 6), torch.ones(1, 4, 2)))
    assert cache.retain_blocks(cache.block_table(0)) == 2
    for component in components:
        assert component._refcounts == [2, 2]
    cache.release_blocks(cache.block_table(0))
    cache.attach_blocks(1, cache.block_table(0), 4)
    for component in components:
        assert component._refcounts[0] == 2
    assert cache._refcounts[0] == 2
    assert cache.release_blocks(cache.block_table(0)) == 2
    for component in components:
        assert component._refcounts[0] == 1
        assert component._refcounts[1] == 0


def test_free_all_drops_the_prefix_owners_too() -> None:
    r"""
    Every block returns an empty list with a zero count, not the old one.

    A bookkeeping entry (the engine's prefix cache) survives ``free_all`` and
    lists the ids that were released; reserving one of them must not revive
    the old owners that had caused it to be shared.
    """
    cache = _kv_cache()
    cache.allocate(2)
    cache.append(0, 0, _ones(4), _ones(4))
    assert cache.retain_blocks(cache.block_table(0)) == 1
    assert cache.shared_blocks == 1

    cache.free_all()
    assert cache.shared_blocks == 0
    assert cache.used_blocks == 0
    assert cache.stats.free_blocks == 1
    assert cache._reserve(1) == [0]
    assert cache.shared_blocks == 0 and cache.used_blocks == 1


def test_free_all_drops_a_registered_prefix_cache_entries() -> None:
    r"""
    A registered prefix cache has its entries cleared before refcounts are rebuilt.

    Without this registration, ``PrefixCache.clear()`` after ``free_all``
    returns blocks according to the stale refcounts of dead entries — raising
    ``ValueError`` midway and leaving entries pointing at reused ids.
    """
    from inference.prefix_cache import PrefixCache, PrefixEntry

    cache = _kv_cache()
    prefix = PrefixCache(cache, enabled=True)
    cache.register_external_owner(prefix.drop_entries_without_release)
    cache.allocate(2)
    cache.append(0, 0, _ones(4), _ones(4))
    table = cache.block_table(0)
    prefix.entries[(1, 2)] = PrefixEntry(token_ids=(1, 2), blocks=list(table), length=4)
    cache.retain_blocks(table)

    cache.free_all()
    assert prefix.entries == {}
    assert prefix.lengths == set()
    prefix.clear()


def test_a_latent_cache_free_all_clears_every_component() -> None:
    cache = _quantized_latent_cache()
    cache.allocate(1)
    cache.append(0, 0, (torch.ones(1, 4, 6), torch.ones(1, 4, 2)))
    cache.free_all()
    components = cache._latent_cache
    assert components is not None
    for component in components:
        assert component.used_blocks == 0
        assert component._lengths == [0]
    assert cache.used_blocks == 0
    assert cache.sequence_length(0) == 0


def test_a_latent_cache_reserves_the_padding_block_on_both_components() -> None:
    r"""
    Reservation must reach the components, not just the outer bookkeeping.

    The outer ``_reserve`` is the path by which the padding block goes in
    latent mode. Reserving only on the outer object hands out an id that the
    components' page tables have never allocated, so the next component-level
    reservation can hand that same physical block to an unrelated sequence.
    """

    cache = _quantized_latent_cache()
    cache.allocate(1)
    padding = cache._ensure_padding_block()
    components = cache._latent_cache
    assert components is not None
    for component in components:
        assert component._next_block == padding + 1
        assert component._refcounts[padding] == 1
        assert padding not in component._free_blocks
    assert cache._next_block == padding + 1
    assert cache._refcounts[padding] == 1
    assert padding not in cache._free_blocks


def test_retain_and_release_without_a_latent_pair_use_the_shared_pool() -> None:
    cache = _quantized_cache()
    cache.allocate(2)
    cache.append(0, 0, _ones(4), _ones(4))
    blocks = cache.block_table(0)
    assert cache.retain_blocks(blocks) == 1
    assert cache.attach_blocks(1, blocks, 4) == 1
    assert cache._refcounts[blocks[0]] == 3
    assert cache.release_blocks(blocks) == 1
    assert cache._refcounts[blocks[0]] == 2
    assert cache.used_blocks == 1, "the block is still owned, so it is not freed"


def test_the_packed_pool_is_exposed_for_fused_kernels() -> None:
    cache = _quantized_cache()
    assert cache.quantized_pool is None and cache.quantized is None
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    assert cache.quantized_pool is cache._pool
    assert cache.quantized is cache._pool
    assert cache._pool is not None
    assert cache._pool.dtype == torch.int8
    assert cache._pool.shape[1:] == cache.storage_block_shape


def test_latent_byte_accounting_sums_both_components() -> None:
    cache = _quantized_cache()
    cache.allocate(1)
    assert cache.bytes_per_block > 0
    assert cache.mla_bytes_per_token == 0.0
    assert cache.mla_payload_width is None

    latent = _quantized_latent_cache()
    components = latent._latent_cache
    assert components is not None
    expected = sum(component.bytes_per_block for component in components)
    assert latent.bytes_per_block == expected
    assert latent.mla_bytes_per_token == expected / latent.block_size
    assert latent.mla_payload_width == 6 + 2


def test_the_quantized_pool_growth_is_clamped_to_max_blocks() -> None:
    cache = _quantized_cache(max_blocks=3, growth_factor=4.0)
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    assert cache._capacity == 1
    cache.append(0, 0, _ones(8), _ones(8))
    assert cache._capacity == 3
    with pytest.raises(MemoryError, match="quantized paged KV cache block limit exceeded"):
        cache.append(0, 0, _ones(4), _ones(4))


def test_quantized_reads_refuse_an_unallocated_cache() -> None:
    cache = _quantized_cache()
    with pytest.raises(RuntimeError, match="quantized KV cache is not allocated"):
        cache._read_block(0, 0)
    with pytest.raises(RuntimeError, match="quantized KV cache is not allocated"):
        cache._read_pages(torch.zeros(1, dtype=torch.long), 0)
    with pytest.raises(RuntimeError, match="quantized KV cache is not allocated"):
        cache._write_block(0, 0, torch.zeros(1, 2, 4, 4))
    cache.allocate(1)
    with pytest.raises(RuntimeError, match="quantized KV cache is not allocated"):
        list(cache.iter_blocks(0, 0))


def test_a_shared_kv_quantized_cache_has_no_latent_pages() -> None:
    cache = _quantized_cache()
    with pytest.raises(PagedAttentionUnsupported, match="no latent KV pages to read"):
        cache._read_latent_pages(torch.zeros(1, dtype=torch.long), 0)


def test_quantized_iter_blocks_stops_at_the_first_unwritten_page() -> None:
    cache = _quantized_cache()
    cache.allocate(1)
    cache.reserve_for_length(0, 8)
    assert len(cache.block_table(0)) == 2
    assert list(cache.iter_blocks(0, 0)) == []


def test_quantized_iter_blocks_yields_every_retained_page_like_the_base_cache() -> None:
    r"""
    Both layers answer ``iter_blocks`` with the same retained pages.

    The quantized override each time sliced the head of the table along a
    sliding window, while the base layer returned every retained page, so the
    same public API returned a different key set per layer and a page-reading
    kernel saw only the window with the quantized cache. The window is the
    kernel's job, not the iterator's, so the two passes now agree.
    """
    cache = _quantized_cache(sliding_window=4)
    cache.allocate(1)
    cache.append(0, 0, _ones(12), _ones(12))
    pages = list(cache.iter_blocks(0, 0))
    assert [page[3] for page in pages] == [4, 4, 4]
    assert [page[0] for page in pages] == cache.block_table(0)
    assert len(list(cache.attention_pages(0, 0))) == 3

    plain = _kv_cache()
    plain.allocate(1)
    plain.append(0, 0, _ones(12), _ones(12))
    plain.sliding_window = 4
    assert [page[2] for page in plain.iter_blocks(0, 0)] == [4, 4, 4]


def test_a_latent_quantized_append_requires_a_compressed_and_rope_pair() -> None:
    cache = _quantized_latent_cache()
    cache.allocate(1)
    with pytest.raises(ValueError, match=r"MLA append expects \(compressed, key_rope\)"):
        cache.append(0, 0, torch.zeros(1, 4, 6))


def test_a_latent_quantized_append_reads_a_payload_the_base_cache_also_reads() -> None:
    r"""
    Both caches steer an MLA payload the same way.

    The latent branch of the quantized append only unsqueezes an extra batch
    axis and never transposes, so a ``[width, tokens]`` payload arrives at the
    internal shared KV cache as ``[tokens, width]`` and is rejected for a
    shape mismatch — the latent-KV-plus-quantization combination cannot append
    at all, while the regular cache accepts exactly that input. The widths
    here differ from the token count to keep the intended case unambiguous.
    """

    latent_width, decoupled_width, tokens = 6, 2, 4
    cache = _quantized_latent_cache(latent_width=latent_width, decoupled_width=decoupled_width)
    cache.allocate(1)
    compressed = torch.arange(latent_width * tokens, dtype=torch.float32).reshape(
        latent_width, tokens
    )
    rope = torch.arange(decoupled_width * tokens, dtype=torch.float32).reshape(
        decoupled_width, tokens
    )

    cache.append(0, 0, (compressed, rope))
    assert cache.sequence_length(0) == tokens

    got_compressed, got_rope, lengths = cache.get_batch([0], 0)
    assert lengths == [tokens]
    assert got_compressed.shape == (1, tokens, latent_width)
    assert got_rope.shape == (1, tokens, decoupled_width)
    torch.testing.assert_close(got_compressed[0].T, compressed, rtol=0.0, atol=0.1)
    torch.testing.assert_close(got_rope[0].T, rope, rtol=0.0, atol=0.1)

    plain = _latent_cache(latent_width=latent_width, decoupled_width=decoupled_width)
    plain.allocate(1)
    plain.append(0, 0, (compressed.clone(), rope.clone()))
    assert plain.sequence_length(0) == tokens


def test_a_quantized_append_requires_a_value() -> None:
    cache = _quantized_cache()
    cache.allocate(1)
    with pytest.raises(ValueError, match="value is required for the shared-KV cache"):
        cache.append(0, 0, _ones(4))


def test_a_quantized_append_accepts_one_sequence_at_a_time() -> None:
    cache = _quantized_cache()
    cache.allocate(1)
    with pytest.raises(ValueError, match="append accepts one sequence at a time"):
        cache.append(0, 0, torch.zeros(2, 1, 4, 4), torch.zeros(2, 1, 4, 4))
    key = torch.arange(4, dtype=torch.float32).reshape(1, 1, 1, 4)
    cache.append(0, 0, key, key)
    stored, _ = cache.get(0, 0)
    torch.testing.assert_close(stored[0, 0], key[0, 0, 0], rtol=0.0, atol=0.01)


def test_a_quantized_append_validates_the_new_chunk_shape() -> None:
    cache = _quantized_cache(num_kv_heads=2)
    cache.allocate(1)
    with pytest.raises(ValueError, match=r"shape \[K, T, D\] or \[1, K, T, D\]"):
        cache.append(0, 0, torch.zeros(2, 4, 4), torch.zeros(4, 4))
    with pytest.raises(ValueError, match="key shape does not match cache dimensions"):
        cache.append(0, 0, torch.zeros(1, 4, 4), torch.zeros(1, 4, 4))
    with pytest.raises(ValueError, match="key shape does not match cache dimensions"):
        cache.append(0, 0, torch.zeros(2, 4, 8), torch.zeros(2, 4, 8))
    with pytest.raises(ValueError, match="key and value shapes must match"):
        cache.append(0, 0, torch.zeros(2, 4, 4), torch.zeros(2, 3, 4))


def test_an_empty_quantized_chunk_stores_nothing() -> None:
    cache = _quantized_cache()
    cache.allocate(1)
    cache.append(0, 0, torch.zeros(1, 0, 4), torch.zeros(1, 0, 4))
    assert cache.sequence_length(0) == 0
    assert cache.used_blocks == 0


def test_get_batch_on_empty_quantized_slots_returns_zero_length_pages() -> None:
    cache = _quantized_cache()
    cache.allocate(2)
    key, value, lengths = cache.get_batch([0, 1], 0)
    assert lengths == [0, 0]
    assert key.shape == (2, 1, 0, 4) and value.shape == (2, 1, 0, 4)
    assert value is not key


def test_writing_into_a_shared_quantized_block_copies_values_and_scales() -> None:
    r"""The copy must carry the block's scales too, or the prefix decodes to all zeros."""
    cache = _quantized_cache(head_dimension=4)
    cache.allocate(2)
    prefix = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4) + 1.0
    cache.append(0, 0, prefix, prefix)
    cache.attach_blocks(1, cache.block_table(0), 3)
    extra = torch.full((1, 1, 4), 99.0)
    cache.append(1, 0, extra, extra, advance=False)
    assert cache.block_table(1)[0] != cache.block_table(0)[0]
    assert cache._refcounts[0] == 1

    source, _ = cache.get(0, 0)
    torch.testing.assert_close(source[0, :3], prefix[0], rtol=0.0, atol=0.5)
    target, _ = cache.get(1, 0)
    torch.testing.assert_close(target[0, :2], prefix[0, :2], rtol=0.0, atol=0.5)
    torch.testing.assert_close(target[0, 2], extra[0, 0], rtol=0.0, atol=0.5)
    assert cache._copy_on_write(1, 0) == cache.block_table(1)[0]


def test_a_fully_evicted_quantized_history_returns_zero_filled_pages() -> None:
    cache = _quantized_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    cache._window_starts[0] = 4
    key, value, lengths = cache.get_batch([0], 0)
    assert lengths == [4]
    assert key.shape == (1, 1, 4, 4) and value.shape == (1, 1, 4, 4)
    assert torch.count_nonzero(key) == 0 and torch.count_nonzero(value) == 0


def test_an_orphaned_quantized_pool_refuses_to_read_or_write() -> None:
    r"""A block table outliving its backing pool must fail loudly."""
    cache = _quantized_cache()
    cache.allocate(1)
    cache.append(0, 0, _ones(4), _ones(4))
    cache._pool = None
    with pytest.raises(RuntimeError, match="quantized KV cache is not allocated"):
        cache.append(0, 0, _ones(4), _ones(4), advance=False)
    with pytest.raises(RuntimeError, match="quantized KV cache is not allocated"):
        cache.get_batch([0], 0)


def test_a_quantized_copy_prefix_refuses_a_occupied_target() -> None:
    cache = _quantized_cache()
    cache.allocate(2)
    cache.append(0, 0, _ones(4), _ones(4))
    cache.append(1, 0, _ones(4), _ones(4))
    with pytest.raises(ValueError, match="copy_prefix requires an empty target sequence"):
        cache.copy_prefix(0, 1)


def test_a_quantized_copy_prefix_of_an_empty_source_claims_no_blocks() -> None:
    cache = _quantized_cache()
    cache.allocate(2)
    cache.copy_prefix(0, 1)
    assert cache.sequence_length(1) == 0
    assert cache.block_table(1) == []
    assert cache.used_blocks == 0
    assert cache.peak_blocks == 0


def test_quantized_storage_block_shape_tracks_the_packing() -> None:
    int8 = _quantized_cache(head_dimension=33, quantization="int8", scale_group_size=16)
    assert int8.storage_block_shape[-1] == 33
    assert int8.storage_dtype == torch.int8
    fp4 = _quantized_cache(head_dimension=33, quantization="fp4", scale_group_size=16)
    assert fp4.storage_block_shape[-1] == 17, "fp4 packs two channels per byte"
    assert fp4.storage_dtype == torch.uint8
    assert fp4._scale_groups == math.ceil(33 / 16)


def test_retaining_a_free_block_takes_it_off_the_free_list() -> None:
    r"""
    A block is on the free list exactly when nobody holds it.

    ``retain_blocks`` increments the refcount without removing it from the
    free list, so a retained block still counts as free: ``used_blocks``
    undercounts, and ``_reserve`` can hand that same id to a second sequence,
    which then aliases the other sequence's KV.
    """

    cache = _kv_cache()
    cache.allocate(1)
    cache.reserve_for_length(0, 4)
    spare = cache._reserve(1)[0]

    cache.release_blocks([spare])
    assert spare in cache._free_blocks
    assert cache.used_blocks == 1

    cache.retain_blocks([spare])
    assert spare not in cache._free_blocks
    assert cache.used_blocks == 2
    assert cache._refcounts[spare] == 1

    again = cache._reserve(1)
    assert spare not in again


def test_retaining_an_already_held_block_leaves_the_free_list_alone() -> None:
    r"""Only the 0 -> 1 transition touches the free list."""

    cache = _kv_cache()
    cache.allocate(1)
    cache.reserve_for_length(0, 4)
    held = cache._reserve(1)[0]

    cache.retain_blocks([held])
    before_blocks = set(cache._free_blocks)
    before_used = cache.used_blocks
    before_refs = cache._refcounts[held]
    cache.retain_blocks([held])
    assert set(cache._free_blocks) == before_blocks
    assert cache._refcounts[held] == before_refs + 1
    assert cache.used_blocks == before_used


def _ramp(tokens: int, width: int) -> torch.Tensor:
    r"""A deterministic, small-magnitude payload: INT8 keeps these values almost exactly."""
    return (torch.arange(tokens * width, dtype=torch.float32) % 11 - 5).reshape(1, tokens, width)


def _evicted_replay_cache(
    *, quantization: str | None = None, block_size: int = 4, window: int = 8, total: int = 24
) -> tuple[PagedKVCache | KVQuantizedCache, int, int]:
    r"""
    A cache whose sequence has lost its first pages to eviction.

    Returns the cache plus the retained window ``(start, end)``. With defaults
    that is ``(16, 24)``: eight retained tokens at positions 16..23.
    """
    cache: PagedKVCache | KVQuantizedCache
    if quantization is None:
        cache = _kv_cache(block_size=block_size)
    else:
        cache = _quantized_cache(block_size=block_size, quantization=quantization)
    cache.allocate(2)
    cache.sliding_window = window
    history = _ramp(total, 4)
    cache.append(0, 0, history, history)
    cache.evict_sliding_window(0)
    start, end = cache.retained_range(0)
    assert start > 0, "the fixture must actually have evicted a page"
    return cache, start, end


def _replay_offset(length: int, token_count: int) -> int:
    r"""The first absolute position that ``append(..., advance=False)`` accepts."""
    return max(0, length - token_count)


def _at(rows: torch.Tensor, base: int, positions: torch.Tensor) -> torch.Tensor:
    r"""
    The rows that one replay supplies for given absolute positions.

    ``append(..., advance=False)`` takes a start at ``base``, so row ``j`` of
    the payload holds absolute position ``base + j``. The token axis is last
    with ``[width, tokens]`` and middle with ``[batch, tokens, dim]``.
    """
    index = positions - base
    if rows.dim() == 2:
        return rows[:, index]
    return rows[0, index, :]


def test_a_replay_write_behind_the_retained_start_is_accepted() -> None:
    r"""
    A layer replaying one step after must not re-index into an evicted page.

    ``advance=False`` means "write exactly the positions the main layer just
    wrote". Eviction frees those pages for *all* layers at once, so a replay
    reaching back before the retained start must skip them. By default the
    physical block index goes negative, and a negative index raises
    ``IndexError`` from ``_private_block_id`` — a frame that does not say
    which cache, layer, or eviction caused it.
    """
    for quantization in (None, "int8"):
        cache, start, end = _evicted_replay_cache(quantization=quantization, block_size=8)
        bystander = _ramp(end, 4) + 40
        cache.append(1, 0, bystander, bystander)

        before, _ = cache.get(1, 0)
        cache.append(0, 0, _ramp(end, 4), _ramp(end, 4), advance=False)

        after, _ = cache.get(1, 0)
        torch.testing.assert_close(after, before, rtol=0.0, atol=0.0)
        assert cache.retained_range(0) == (start, end)


def test_a_clamped_replay_write_lands_on_exactly_the_retained_positions() -> None:
    r"""Every retained position the replay touches holds exactly its own row."""
    for quantization in (None, "int8"):
        cache, start, end = _evicted_replay_cache(quantization=quantization)
        token_count = end + 8
        offset = _replay_offset(end, token_count)
        assert offset < start, "the fixture must actually reach behind the window"
        replay = _ramp(token_count, 4)
        cache.append(0, 0, replay, replay, advance=False)

        new_start, new_end = cache.retained_range(0)
        assert (new_start, new_end) == (start, end + 8)
        retained = new_end - new_start
        positions = torch.arange(new_start, new_end)
        expected = _at(replay, offset, positions)
        key, value = cache.get(0, 0)
        atol = 0.0 if quantization is None else 0.02
        torch.testing.assert_close(key[0, :retained], expected, rtol=0.0, atol=atol)
        torch.testing.assert_close(value[0, :retained], expected, rtol=0.0, atol=atol)


def test_a_replay_write_inside_the_retained_range_is_not_clamped() -> None:
    r"""The clamp is harmless with the single write form the caller produces."""
    for quantization in (None, "int8"):
        cache, start, end = _evicted_replay_cache(quantization=quantization)
        token_count = end - start
        offset = _replay_offset(end, token_count)
        assert offset >= start, "the fixture must stay inside the retained range"
        history = _ramp(end, 4)
        replay = history[:, offset : offset + token_count]
        cache.append(0, 0, replay, replay, advance=False)

        key, _ = cache.get(0, 0)
        positions = torch.arange(offset, end)
        atol = 0.0 if quantization is None else 0.02
        torch.testing.assert_close(
            key[0, : end - start], _at(history, 0, positions), rtol=0.0, atol=atol
        )
        assert cache.retained_range(0) == (start, end)


def test_a_latent_replay_behind_the_retained_start_also_skips_evicted_pages() -> None:
    r"""The latent write path needs the same clamp as the shared KV path."""
    latent, decoupled, block_size, window, total = 6, 2, 4, 8, 24
    cache = PagedKVCache(
        num_layers=1,
        num_kv_heads=1,
        head_dimension=latent,
        block_size=block_size,
        dtype=torch.float32,
        latent_width=latent,
        decoupled_width=decoupled,
    )
    cache.allocate(1)
    cache.sliding_window = window
    compressed = _ramp(total, latent)[0].transpose(0, 1).contiguous()
    rope = _ramp(total, decoupled)[0].transpose(0, 1).contiguous()
    cache.append(0, 0, (compressed, rope))
    cache.evict_sliding_window(0)
    start, end = cache.retained_range(0)
    assert start > 0

    token_count = end + 8
    offset = _replay_offset(end, token_count)
    assert offset < start, "the fixture must actually reach behind the window"
    replay_c = _ramp(token_count, latent)[0].transpose(0, 1).contiguous()
    replay_r = _ramp(token_count, decoupled)[0].transpose(0, 1).contiguous()
    cache.append(0, 0, (replay_c, replay_r), advance=False)

    new_start, new_end = cache.retained_range(0)
    assert (new_start, new_end) == (start, end + 8)
    retained = new_end - new_start
    positions = torch.arange(new_start, new_end)
    stored_c, stored_r = cache.get(0, 0)
    torch.testing.assert_close(stored_c[:, :retained], _at(replay_c, offset, positions))
    torch.testing.assert_close(stored_r[:, :retained], _at(replay_r, offset, positions))


def test_a_latent_alias_reads_the_group_it_shares() -> None:
    r"""
    A layer sharing a group with another reads that group's pages.

    The latent pool holds one slot per *physical group*, and every other read
    of it resolves layers to their group. The latent read indexes the pool by
    logical layer, so an aliased layer reads a slot nobody wrote — the other
    layer's KV, or nothing at all when the layer index passes the last group.
    """

    cache = _kv_cache(num_layers=2, latent_width=6, decoupled_width=2)
    cache.configure_layer_groups({0: 0, 1: 0})
    cache.allocate(1)
    compressed = torch.arange(30, dtype=torch.float32).reshape(5, 6)
    rope = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    cache.append(0, 0, (compressed, rope))

    def project(c: torch.Tensor, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key = c.unsqueeze(1)
        return key, key * 0.25

    query = torch.arange(6, dtype=torch.float32).reshape(1, 1, 1, 6)
    owner = cache.paged_attention_batch(query, [0], 0, latent_projection=project)
    alias = cache.paged_attention_batch(query, [0], 1, latent_projection=project)
    torch.testing.assert_close(alias, owner)


def test_a_quantized_latent_alias_reads_the_group_it_shares() -> None:
    r"""
    The layer-group mapping must reach the latent component caches.

    Latent reads and writes go straight down to the two components with the
    logical layer index. Only configuring the outer object so each component
    carves out its own region per layer fixes it: an aliased layer reads an
    unwritten slot, and capacity is still accounted for in full by
    ``num_layers`` instead of by the number of groups.
    """

    cache = _quantized_latent_cache(num_layers=2)
    cache.configure_layer_groups({0: 0, 1: 0})
    assert cache._latent_cache is not None
    for component in cache._latent_cache:
        assert component.num_groups == 1
        assert component.layer_to_group == {0: 0, 1: 0}
    cache.allocate(1)
    compressed = torch.arange(30, dtype=torch.float32).reshape(1, 5, 6)
    rope = torch.arange(10, dtype=torch.float32).reshape(1, 5, 2)
    cache.append(0, 0, (compressed, rope))
    owner = cache.get(0, 0)
    alias = cache.get(0, 1)
    torch.testing.assert_close(alias[0], owner[0])
    torch.testing.assert_close(alias[1], owner[1])
    assert torch.allclose(owner[0].float(), compressed[0].transpose(0, 1), atol=0.5)


def test_a_ragged_paged_batch_matches_the_row_at_a_time_result() -> None:
    r"""
    Rows of a paged batch carry their own history, so the batch is the rows.

    The page table, valid token count per page, and each page's start position
    are built once for the whole batch and then sliced per page, so a row
    with a shorter history must keep its own visible length and position.
    """

    cache = _kv_cache(head_dimension=2, block_size=4)
    cache.allocate(2)
    long_key = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    long_value = torch.tensor([[[10.0, 0.0], [20.0, 0.0], [30.0, 0.0], [40.0, 0.0], [50.0, 0.0]]])
    short_key = torch.tensor([[[0.0, 1.0], [1.0, 1.0]]])
    short_value = torch.tensor([[[60.0, 0.0], [70.0, 0.0]]])
    cache.append(0, 0, long_key, long_value)
    cache.append(1, 0, short_key, short_value)

    query = torch.tensor([[[[1.0, 0.0]]], [[[0.0, 1.0]]]])
    batched = cache.paged_attention_batch(query, [0, 1], 0, history_ends=[5, 2])
    alone_long = cache.paged_attention_batch(query[:1], [0], 0, history_ends=[5])
    alone_short = cache.paged_attention_batch(query[1:], [1], 0, history_ends=[2])

    torch.testing.assert_close(batched[:1], alone_long)
    torch.testing.assert_close(batched[1:], alone_short)
    assert not torch.allclose(batched[0], batched[1])


def test_a_batched_append_stores_the_same_pages_as_the_row_at_a_time_append() -> None:
    r"""
    The batched write is a scatter; it must land the right values.

    A decode step appends one token per batch row, and the batched write
    resolves each row's block and slot on the host and scatters the batch in
    one go. A row landing in another slot, or another block, must end up in
    exactly the page the row-by-row append would have written.
    """

    batched = _kv_cache(block_size=4)
    batched.allocate(3)
    single = _kv_cache(block_size=4)
    single.allocate(3)
    key = torch.tensor(
        [
            [[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]],
            [[[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]]],
            [[[3.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0]]],
        ]
    )
    value = key + 10.0
    for row in range(3):
        filler = torch.full((1, row, 4), float(row), dtype=torch.float32)
        batched.append(row, 0, filler, filler)
        single.append(row, 0, filler, filler)
    batched.append_batch([0, 1, 2], 0, key, value)
    for row in range(3):
        single.append(row, 0, key[row], value[row])

    for row in range(3):
        batched_key, batched_value, batched_length = batched.get_batch([row], 0)
        single_key, single_value, single_length = single.get_batch([row], 0)
        torch.testing.assert_close(batched_key, single_key)
        torch.testing.assert_close(batched_value, single_value)
        assert batched_length == single_length == [row + 2]
        assert batched.sequence_length(row) == single.sequence_length(row)


def test_a_batched_append_rejects_a_shape_it_cannot_store() -> None:
    cache = _kv_cache()
    cache.allocate(2)
    with pytest.raises(ValueError, match="one key and value row per sequence"):
        cache.append_batch([0, 1], 0, torch.zeros(1, 1, 1, 4), torch.zeros(1, 1, 1, 4))
    with pytest.raises(ValueError, match="rank-4"):
        cache.append_batch([0], 0, torch.zeros(1, 4), torch.zeros(1, 4))


def test_the_paged_selector_is_handed_the_first_query_position() -> None:
    r"""
    The paged cache knows the first query position on the host already.

    The selector reads it from query positions in other cases, and that is a
    device-to-host transfer in the middle of a decode step — one per layer. A
    selector that takes a position gets it handed over; one that does not is
    called exactly as it always was.
    """

    cache = _kv_cache(num_kv_heads=2, head_dimension=8, block_size=4)
    cache.allocate(1)
    key = torch.randn(2, 16, 8)
    value = torch.randn(2, 16, 8)
    cache.append(0, 0, key, value)
    query = torch.randn(1, 4, 1, 8)
    suffix = torch.randn(1, 2, 1, 8)
    seen: dict[str, object] = {}

    def select_with_position(
        query_tile: torch.Tensor,
        pooled: torch.Tensor,
        positions: torch.Tensor,
        first_position: int | None = None,
    ) -> torch.Tensor:
        seen["first_position"] = first_position
        return torch.zeros((1, query_tile.size(2), 2), dtype=torch.long)

    view = cache.layer_views([0], history_lengths=[16])[0]
    view.attend(
        query,
        suffix,
        suffix.clone(),
        scale=1.0,
        sparse=SparseBlockSelection(
            block_size=4, select=select_with_position, accepts_first_position=True
        ),
    )
    assert seen["first_position"] == 16

    def select_without_position(
        query_tile: torch.Tensor, pooled: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        seen["called"] = True
        return torch.zeros((1, query_tile.size(2), 2), dtype=torch.long)

    view.attend(
        query,
        suffix,
        suffix.clone(),
        scale=1.0,
        sparse=SparseBlockSelection(block_size=4, select=select_without_position),
    )
    assert seen.get("called") is True


def test_a_batched_append_survives_an_evicted_window() -> None:
    r"""
    A write reaching back before the retained start is the row path's job.

    Window eviction frees whole pages for every layer of the sequence at once,
    so a layer replaying in the same step must skip the lost positions. The
    batched write cannot do that, so it must hand those rows back to the
    row-by-row append — and both paths must leave exactly those pages.
    """

    def build() -> PagedKVCache:
        cache = _kv_cache(block_size=4, num_layers=2)
        cache.sliding_window = 4
        cache.allocate(2)
        return cache

    batched = build()
    single = build()
    key = torch.randn(1, 8, 4)
    value = torch.randn(1, 8, 4)
    for cache in (batched, single):
        for row in range(2):
            cache.append(row, 0, key, value)
            cache.append(row, 0, key, value)
        cache.evict_sliding_window(0)
        for row in range(2):
            cache.append(row, 1, key, value, advance=False)

    new_key = torch.randn(2, 1, 8, 4)
    new_value = torch.randn(2, 1, 8, 4)
    batched.append_batch([0, 1], 1, new_key, new_value, advance=False)
    for row in range(2):
        single.append(row, 1, new_key[row], new_value[row], advance=False)

    for row in range(2):
        batched_key, batched_value, batched_length = batched.get_batch([row], 1)
        single_key, single_value, single_length = single.get_batch([row], 1)
        torch.testing.assert_close(batched_key, single_key)
        torch.testing.assert_close(batched_value, single_value)
        assert batched_length == single_length
        assert batched.sequence_length(row) == single.sequence_length(row)


@pytest.mark.parametrize(
    ("rows", "heads", "kv_heads", "queries", "tokens"),
    [
        (1, 6, 2, 1, 8),
        (2, 6, 2, 1, 64),
        (1, 8, 8, 4, 16),
        (3, 12, 4, 5, 7),
        (1, 4, 1, 2, 3),
    ],
)
def test_the_grouped_contraction_matches_the_broadcast_form(
    rows: int, heads: int, kv_heads: int, queries: int, tokens: int
) -> None:
    r"""
    The folded batched GEMM must reproduce the broadcast exactly.

    Contracting over the broadcast page key along the repeated axis forced a
    copy of the expanded page. It is now a batched GEMM over a flattened
    query, and the head order of the output must be preserved: query head
    ``h`` reads KV head ``h // (heads // kv_heads)``.
    """

    from inference.kv_cache.streaming import _grouped_scores

    torch.manual_seed(0)
    query = torch.randn(rows, heads, queries, 8)
    key = torch.randn(rows, kv_heads, tokens, 8)
    scale = 0.125

    repetitions = heads // kv_heads
    grouped = query.to(torch.float32).reshape(rows, kv_heads, repetitions, queries, 8)
    key_transposed = key.to(torch.float32).transpose(-2, -1).unsqueeze(2)
    expected = torch.matmul(grouped, key_transposed).reshape(rows, heads, queries, tokens) * scale

    produced = _grouped_scores(query, key, scale)
    torch.testing.assert_close(produced, expected, rtol=1e-5, atol=1e-6)


def test_a_batched_append_copies_a_shared_prefix_block_before_writing_it() -> None:
    r"""
    A prefix reused by another sequence must not be written through.

    The prefix cache hands the same physical block to many sequences, and the
    first write into it must copy first. The batched write resolves each
    row's block on the host, so the copy must happen there too — and a
    sequence that only reads the shared block must not see it change.
    """

    cache = _kv_cache(block_size=4)
    cache.allocate(3)
    key = torch.randn(1, 4, 4)
    value = torch.randn(1, 4, 4)
    cache.append(0, 0, key, value)
    pages, _ = cache.page_table(0)
    cache.attach_blocks(1, pages.tolist(), 4)

    new_key = torch.randn(2, 1, 1, 4)
    new_value = torch.randn(2, 1, 1, 4)
    cache.append_batch([0, 2], 0, new_key, new_value)

    reader_key, reader_value, reader_length = cache.get_batch([1], 0)
    torch.testing.assert_close(reader_key[0], key)
    torch.testing.assert_close(reader_value[0], value)
    assert reader_length == [4]
    assert cache.sequence_length(1) == 4
    assert cache.sequence_length(0) == 5
    assert cache.sequence_length(2) == 1


def test_a_batched_append_works_on_a_cache_that_has_no_pool_yet() -> None:
    r"""
    A new cache has no pool until the first append reserves one.

    The row-by-row append reserves before checking the pool, so it never
    rejects a new cache. The batched append checks the pool first and refuses
    exactly the case it was meant to serve.
    """

    cache = _kv_cache(block_size=4)
    cache.allocate(2)
    key = torch.randn(2, 1, 1, 4)
    value = torch.randn(2, 1, 1, 4)
    cache.append_batch([0, 1], 0, key, value)
    assert cache.sequence_length(0) == 1
    assert cache.sequence_length(1) == 1


def test_a_batched_append_hands_a_latent_payload_to_the_single_row_append() -> None:
    r"""
    A latent payload is a per-row pair of tensors, not a batched tensor.

    The batched write cannot hold it, and the shape check would reject it
    rather than pass it to the append that knows the layout.
    """

    cache = PagedKVCache(
        num_layers=1,
        num_kv_heads=1,
        head_dimension=4,
        block_size=4,
        dtype=torch.float32,
        latent_width=6,
        decoupled_width=2,
    )
    cache.allocate(2)
    payloads = [
        (torch.randn(1, 1, 6), torch.randn(1, 1, 2)),
        (torch.randn(1, 1, 6), torch.randn(1, 1, 2)),
    ]
    cache.append_batch([0, 1], 0, payloads, None)
    assert cache.sequence_length(0) == 1
    assert cache.sequence_length(1) == 1
