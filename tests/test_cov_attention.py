r"""
Tests for the attention variants in :mod:`model.attention` and :mod:`model.sparse`.

Each test here pins a property a class could get wrong plausibly without looking
wrong: an off-by-one mask still yields reasonable logits, a gate applied after
the head merge still yields a reasonable activation, and a retrieval that forgets
a chunk still yields a finite number. The repeated technique is the core test --
prefill the whole sequence, then decode one token at a time through the cache,
and require the two to agree. That is what distinguishes a causal mask from a
near-causal mask.

Configs are built through the public dataclasses so the config checks still apply,
and every class is constructed under a fixed seed.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest
import torch
from torch import nn

import model.sparse as sparse_module
from model.attention import (
    LensAttention,
    MultiHeadLatentAttention,
    PagedAttentionUnsupported,
    SparseBlockSelection,
)
from model.attention.common import _CAUSAL_MASK_CACHE, _CAUSAL_MASK_CACHE_ENTRIES, _causal_keep
from model.config import AttentionConfig, ModelConfig, RecencyConfig
from model.recency import RecencyPrior
from model.sparse import BlockIndexer, _attend, _group_queries
from model.utils import _repeat_kv

_SEED = 1234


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
    }
    values.update(overrides)
    return ModelConfig(**values)


def _lens(config: ModelConfig, seed: int = _SEED) -> LensAttention:
    torch.manual_seed(seed)
    return LensAttention(config).eval()


def _latent(config: ModelConfig, seed: int = _SEED) -> MultiHeadLatentAttention:
    torch.manual_seed(seed)
    return MultiHeadLatentAttention(config).eval()


def _latent_config(**attention: Any) -> ModelConfig:
    recency = attention.pop("recency", RecencyConfig(mode="none"))
    return _config(
        recency=recency,
        shared_kv_heads=1,
        attention=AttentionConfig(
            latent_kv_enable=True, kv_lora_rank=8, decoupled_head_dim=4, **attention
        ),
    )


def _sparse_config(**attention: Any) -> ModelConfig:
    values: dict[str, Any] = {
        "sparse_enable": True,
        "sparse_block_size": 4,
        "sparse_topk_blocks": 2,
        "sparse_local_window": 8,
        "sparse_index_dim": 8,
    }
    values.update(attention)
    return _config(
        recency=RecencyConfig(mode="none"),
        attention=AttentionConfig(**values),
    )


def _hidden(batch: int = 2, length: int = 12, seed: int = 7) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, length, 32, generator=generator)


def _query_key_value(layer: nn.Module, hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
    r"""Exactly the tensors the layer passes into its attention kernel."""

    if isinstance(layer, MultiHeadLatentAttention):
        query_content, query_decoupled, compressed, decoupled = layer._project(hidden)
        key, value = layer._reconstruct(compressed, decoupled)
        return torch.cat((query_content, query_decoupled), dim=-1), key, value
    return layer._project(hidden, contiguous_value=False)  # type: ignore[operator]


def _softmax_reference(
    layer: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    keep: torch.Tensor | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    r"""Pure causal attention softmax, written without its own mask machinery."""

    key = sparse_module._repeat_kv(key, layer.repetitions)  # type: ignore[attr-defined]
    value = sparse_module._repeat_kv(value, layer.repetitions)  # type: ignore[attr-defined]
    scores = torch.matmul(query, key.transpose(-2, -1)) * (
        layer._attention_scale(query) if scale is None else scale  # type: ignore[attr-defined]
    )
    if keep is None:
        query_length, key_length = query.size(2), key.size(2)
        query_positions = torch.arange(query_length) + (key_length - query_length)
        keep = (torch.arange(key_length)[None, :] <= query_positions[:, None])[None, None]
    scores = scores.masked_fill(~keep.to(torch.bool), torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(value.dtype)
    return torch.matmul(weights, value)


def _layer_output_matches_reference(
    layer: nn.Module, hidden: torch.Tensor, keep: torch.Tensor | None = None, **kwargs: Any
) -> None:
    with torch.no_grad():
        produced = layer(hidden, **kwargs)[0]
        query, key, value = _query_key_value(layer, hidden)
        expected = layer._project_output(_softmax_reference(layer, query, key, value, keep))  # type: ignore[attr-defined]
    torch.testing.assert_close(produced, expected, rtol=0.0, atol=1e-6)


def _cached_decode_difference(layer: nn.Module, hidden: torch.Tensor, **kwargs: Any) -> float:
    r"""The maximum absolute difference between a full forward and per-token decode."""

    with torch.no_grad():
        full = layer(hidden)[0]
        past: Any = None
        rows = []
        for index in range(hidden.size(1)):
            row, past = layer(
                hidden[:, index : index + 1],
                past_key_value=past,
                use_cache=True,
                key_offset=index,
                **kwargs,
            )
            rows.append(row)
    return float((torch.cat(rows, dim=1) - full).abs().max())


def _band(query_length: int, key_length: int, window: int, device: torch.device) -> torch.Tensor:
    r"""A causal-and-local keep mask ``[1, 1, queries, keys]``, built independently."""

    query = torch.arange(query_length, device=device) + (key_length - query_length)
    key = torch.arange(key_length, device=device)
    return ((key[None, :] <= query[:, None]) & ((query[:, None] - key[None, :]) <= window))[
        None, None
    ]


def _document_mask(length: int) -> torch.Tensor:
    r"""A two-document block-diagonal ``[1, 1, length, length]`` mask."""

    mask = torch.zeros(1, 1, length, length, dtype=torch.bool)
    half = length // 2
    mask[0, 0, :half, :half] = True
    mask[0, 0, half:, half:] = True
    return mask


@pytest.mark.parametrize(
    "name",
    [
        "lens-recency",
        "lens-no-recency",
        "lens-gated",
        "lens-window",
        "lens-window-recency",
        "lens-linear",
        "lens-manual-kernel",
        "lens-single-token-kv",
        "latent",
        "latent-recency",
        "latent-window",
        "sparse",
    ],
)
def test_cached_decode_reproduces_the_prefill(name: str) -> None:
    r"""
    Every variant must answer one decode step exactly as the prefill did.

    This is the only test that catches an off-by-one causal mask: the logits still
    look reasonable, except that they are the logits of a different history.
    """

    torch.manual_seed(_SEED)
    if name == "lens-recency":
        layer: nn.Module = _lens(_config())
    elif name == "lens-no-recency":
        layer = _lens(_config(recency=RecencyConfig(mode="none")))
    elif name == "lens-gated":
        layer = _lens(_config(attention=AttentionConfig(output_gate=True)))
    elif name == "lens-window":
        layer = _lens(
            _config(
                recency=RecencyConfig(mode="none"),
                attention=AttentionConfig(use_sliding_window=True, sliding_window=4),
            )
        )
    elif name == "lens-window-recency":
        layer = _lens(_config(attention=AttentionConfig(use_sliding_window=True, sliding_window=4)))
    elif name == "lens-linear":
        layer = _lens(
            _config(
                recency=RecencyConfig(mode="none"),
                attention=AttentionConfig(attention_type="linear"),
            )
        )
    elif name == "lens-manual-kernel":
        layer = _lens(
            _config(
                recency=RecencyConfig(mode="none"),
                attention=AttentionConfig(use_flash_attention=False),
            )
        )
    elif name == "lens-single-token-kv":
        layer = _lens(_config(recency=RecencyConfig(mode="none"), shared_kv_heads=4))
    elif name == "latent":
        layer = _latent(_latent_config(recency=RecencyConfig(mode="none")))
    elif name == "latent-recency":
        layer = _latent(_latent_config())
    elif name == "latent-window":
        layer = _latent(
            _latent_config(
                recency=RecencyConfig(mode="none"),
                use_sliding_window=True,
                sliding_window=4,
            )
        )
    else:
        layer = _lens(_sparse_config())
    assert _cached_decode_difference(layer, _hidden()) < 1e-4


def test_kv_expansion_and_query_grouping_are_identity_at_one_repetition() -> None:
    r"""One KV head per query head must not copy any tensor."""

    hidden_states = torch.randn(2, 3, 4, 5)
    assert _repeat_kv(hidden_states, 1) is hidden_states
    assert sparse_module._repeat_kv(hidden_states, 1) is hidden_states
    assert _group_queries(hidden_states, 1) is hidden_states


def test_kv_expansion_repeats_each_kv_head_within_its_own_group() -> None:
    r"""``enable_gqa`` maps query head ``h`` to KV head ``h // repetitions``."""

    hidden_states = torch.randn(2, 3, 4, 5)
    expanded = _repeat_kv(hidden_states, 2)
    assert expanded.shape == (2, 6, 4, 5)
    for head in range(expanded.size(1)):
        torch.testing.assert_close(
            expanded[:, head], hidden_states[:, head // 2], rtol=0.0, atol=0.0
        )
    queries = torch.randn(2, 4, 4, 6)
    grouped = _group_queries(queries, 2)
    assert grouped.shape == (2, 2, 4, 6)
    torch.testing.assert_close(grouped[:, 1], queries[:, 2:4].mean(dim=1), rtol=0.0, atol=1e-6)


def test_causal_mask_cache_stays_within_its_entry_cap() -> None:
    r"""The cache is bounded memory, not a leak: an evicted mask is recomputed identically."""

    device = torch.device("cpu")
    saved = dict(_CAUSAL_MASK_CACHE)
    _CAUSAL_MASK_CACHE.clear()
    try:
        for length in range(1, _CAUSAL_MASK_CACHE_ENTRIES + 4):
            _causal_keep(length, length, 0, device)
        assert len(_CAUSAL_MASK_CACHE) == _CAUSAL_MASK_CACHE_ENTRIES
        newest = _CAUSAL_MASK_CACHE_ENTRIES + 3
        stored = _causal_keep(newest, newest, 0, device)
        assert stored is _causal_keep(newest, newest, 0, device)
        rebuilt = _causal_keep(3, 5, 1, device)
        expected = torch.tensor(
            [
                [
                    [
                        [True, True, False, False, False],
                        [True, True, True, False, False],
                        [True, True, True, True, False],
                    ]
                ]
            ]
        )
        torch.testing.assert_close(rebuilt, expected, rtol=0.0, atol=0.0)
        assert _causal_keep(3, 5, 1, device) is rebuilt
        offset_mask = _causal_keep(2, 2, 5, device)
        assert offset_mask.shape == (1, 1, 2, 2)
        assert bool(offset_mask.all())
        assert not bool(_causal_keep(2, 2, 0, device)[0, 0, 0, 1])
    finally:
        _CAUSAL_MASK_CACHE.clear()
        _CAUSAL_MASK_CACHE.update(saved)


def test_sigmoid_output_gate_scales_every_head_before_the_merge() -> None:
    r"""
    ``sigmoid(0) = 0.5`` at initialization, so the gate halves the attention output.

    The initialization alone doesn't show where the gate is applied: merging the
    heads first and then multiplying the merged vector by 0.5 gives the same
    number. So the gate is also run with weights varying per head and per
    channel, where "per head before the merge" and "per channel after the merge"
    are two different functions, and the ``silu`` case pins the direction of the
    multiplication.
    """

    hidden = _hidden()
    layer = _lens(_config(attention=AttentionConfig(output_gate=True)))
    output_gate = layer.output_gate
    assert output_gate is not None
    gate = layer._output_gate_tensor(hidden)
    assert gate is not None
    assert gate.shape == (2, 12, 4, 8)
    torch.testing.assert_close(gate, torch.full_like(gate, 0.5), rtol=0.0, atol=0.0)
    with torch.no_grad():
        gated = layer(hidden)[0]
        layer.output_gate = None
        ungated = layer(hidden)[0]
        query, key, value = _query_key_value(layer, hidden)
        plain = layer._attention(query, key, value, None, False, 0, False, None, None)
    torch.testing.assert_close(gated, ungated * 0.5, rtol=0.0, atol=0.0)
    torch.testing.assert_close(layer._project_output(plain, None), ungated, rtol=0.0, atol=1e-6)

    layer.output_gate = output_gate
    with torch.no_grad():
        output_gate.weight.uniform_(-1.0, 1.0)
        output_gate.bias.uniform_(-1.0, 1.0)
    trained_gate = layer._output_gate_tensor(hidden)
    assert trained_gate is not None
    assert float(trained_gate.detach().std()) > 1e-2, "the gate must vary for this to count"
    with torch.no_grad():
        produced = layer(hidden)[0]
        expected = layer._project_output(plain * trained_gate.transpose(1, 2), None)
    torch.testing.assert_close(produced, expected, rtol=0.0, atol=1e-6)
    assert float((produced - expected).abs().max()) == 0.0
    collapsed = layer._project_output(
        plain * trained_gate.transpose(1, 2).mean(dim=-1, keepdim=True), None
    )
    assert float((produced.detach() - collapsed.detach()).abs().max()) > 1e-3

    silu = _lens(
        _config(attention=AttentionConfig(output_gate=True, output_gate_activation="silu"))
    )
    silu_gate = silu._output_gate_tensor(hidden)
    assert silu_gate is not None
    torch.testing.assert_close(silu_gate, torch.zeros_like(silu_gate), rtol=0.0, atol=0.0)
    with torch.no_grad():
        output = silu(hidden)[0]
    torch.testing.assert_close(output, torch.zeros_like(output), rtol=0.0, atol=0.0)


def test_sparse_attention_refuses_to_run_without_an_indexer() -> None:
    r"""Selecting nothing at all would silently return the non-selected result, not an error."""

    layer = _lens(_config(recency=RecencyConfig(mode="none")))
    query = torch.randn(1, 4, 3, 8)
    key = torch.randn(1, 2, 3, 8)
    with pytest.raises(PagedAttentionUnsupported, match="requires a block indexer"):
        layer._sparse_attention(query, key, key, None, 0.0)


def test_latent_attention_scale_is_the_override_or_the_head_width_root() -> None:
    r"""The compressed KV layer inherits the scale rule of the base layer, unlike the lens layer."""

    query = torch.zeros(1, 1, 1, 8)
    default = _latent(_latent_config(recency=RecencyConfig(mode="none")))
    assert default._attention_scale(query) == pytest.approx(1.0 / math.sqrt(8), rel=1e-6)
    explicit = _latent(_latent_config(recency=RecencyConfig(mode="none"), softmax_scale=0.25))
    assert explicit._attention_scale(query) == 0.25
    scalar = _latent(_latent_config(recency=RecencyConfig(mode="none"), query_pre_attn_scalar=2.0))
    assert scalar._attention_scale(query) == 2.0
    hidden = _hidden(batch=1, length=6)
    with torch.no_grad():
        scaled = explicit(hidden)[0]
        default_scale = default(hidden)[0]
        query_t, key, value = _query_key_value(explicit, hidden)
        expected = explicit._project_output(
            _softmax_reference(explicit, query_t, key, value, scale=0.25)
        )
    torch.testing.assert_close(scaled, expected, rtol=0.0, atol=1e-6)
    assert float((scaled - default_scale).abs().max()) > 1e-3


def test_one_dimensional_position_ids_equal_the_batched_form() -> None:
    r"""A shared position vector must be broadcast across the batch, not misread."""

    layer = _lens(_config())
    hidden = _hidden()
    positions = torch.arange(hidden.size(1))
    with torch.no_grad():
        flat = layer(hidden, position_ids=positions)[0]
        batched = layer(hidden, position_ids=positions[None, :])[0]
        implicit = layer(hidden)[0]
        shifted = layer(hidden, position_ids=positions + 1)[0]
    torch.testing.assert_close(flat, batched, rtol=0.0, atol=0.0)
    torch.testing.assert_close(flat, implicit, rtol=0.0, atol=0.0)
    assert float((flat - shifted).abs().max()) > 1e-6


def test_per_row_key_starts_only_move_the_prior_as_a_whole() -> None:
    r"""
    ``key_starts`` is the per-row form of absolute positions for the retained prefix.

    A cache that evicted the first three pages gives the model keys packed at the
    front but with absolute positions from 3 onward. A distance-dependent prior
    means that history with absolute query positions must give the same answer as
    the identical history described from zero position with every position shifted
    by ``-3``.
    """

    layer = _lens(_config())
    hidden = _hidden(batch=1, length=12)
    with torch.no_grad():
        cached = layer(hidden[:, :11], use_cache=True)[1]
        retained = (cached[0][:, :, 3:], cached[1][:, :, 3:])
        step = hidden[:, 11:12]
        front_loaded = layer(
            step,
            past_key_value=retained,
            key_starts=torch.tensor([3]),
            position_ids=torch.tensor([[11]]),
        )[0]
        rebased = layer(
            step,
            past_key_value=retained,
            key_starts=torch.tensor([0]),
            position_ids=torch.tensor([[8]]),
        )[0]
        unshifted = layer(
            step,
            past_key_value=retained,
            key_starts=torch.tensor([0]),
            position_ids=torch.tensor([[11]]),
        )[0]
    torch.testing.assert_close(front_loaded, rebased, rtol=0.0, atol=1e-6)
    assert float((front_loaded - unshifted).abs().max()) > 1e-6


def test_sliding_window_band_is_causal_and_bounded() -> None:
    r"""The index band for a windowed layer: at most ``window + 1`` keys, never the future."""

    device = torch.device("cpu")
    window = 3
    for key_offset in (0, 5):
        keep = LensAttention._sliding_window_keep(6, 6, window, device, key_offset)
        assert keep.shape == (1, 1, 6, 6)
        query = torch.arange(6) + (key_offset + 6 - 6)
        key = torch.arange(6) + key_offset
        expected = (key[None, :] <= query[:, None]) & (
            (query[:, None] - key[None, :]).abs() <= window
        )
        torch.testing.assert_close(keep[0, 0], expected, rtol=0.0, atol=0.0)
        assert keep[0, 0].diagonal().all()
        assert int(keep[0, 0].sum(dim=-1).max()) <= window + 1
        decode = LensAttention._sliding_window_keep(1, 4, window, device, 3)
        assert decode.shape == (1, 1, 1, 4)
        assert int(decode.sum()) == 4


@pytest.mark.parametrize("with_recency", [False, True])
def test_window_applied_requires_a_four_dim_mask(with_recency: bool) -> None:
    r"""A 2D padding mask cannot describe a band, and guessing would read into the future."""

    recency = RecencyConfig() if with_recency else RecencyConfig(mode="none")
    layer = _lens(
        _config(
            recency=recency,
            attention=AttentionConfig(use_sliding_window=True, sliding_window=4),
        )
    )
    hidden = _hidden(batch=1, length=8)
    with pytest.raises(ValueError, match="requires a 4D attention mask"):
        layer(hidden, attention_mask=torch.ones(1, 8, dtype=torch.bool), window_applied=True)
    with pytest.raises(ValueError, match="requires a 4D attention mask"):
        layer(
            hidden,
            attention_mask=torch.ones(1, 1, 8, dtype=torch.bool)[0],
            window_applied=True,
        )
    band = _band(8, 8, 4, torch.device("cpu"))
    with torch.no_grad():
        resolved = layer(hidden, attention_mask=band, window_applied=True)[0]
        derived = layer(hidden, attention_mask=band)[0]
    torch.testing.assert_close(resolved, derived, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("with_recency", [False, True])
def test_a_caller_resolved_band_is_authoritative(with_recency: bool) -> None:
    r"""
    With ``window_applied``, the caller's mask replaces the index band.

    A cache that evicted the leading pages gives the model a tensor packed at the
    front that no index-based band can describe, so the engine resolves the window
    itself. Rebuilding the band here would draw it around the wrong position, and
    narrowing or widening it after the caller would silently change what the layer
    is allowed to read.
    """

    recency = RecencyConfig() if with_recency else RecencyConfig(mode="none")
    layer = _lens(
        _config(
            recency=recency,
            attention=AttentionConfig(use_sliding_window=True, sliding_window=2),
        )
    )
    hidden = _hidden(batch=1, length=6)
    full_causal = _band(6, 6, 5, torch.device("cpu"))
    with torch.no_grad():
        from_caller = layer(hidden, attention_mask=full_causal, window_applied=True)[0]
        layer.use_sliding_window = False
        unbounded = layer(hidden, attention_mask=full_causal)[0]
    torch.testing.assert_close(from_caller, unbounded, rtol=0.0, atol=1e-6)

    layer.use_sliding_window = True
    narrow = _band(6, 6, 1, torch.device("cpu"))
    with torch.no_grad():
        narrowed = layer(hidden, attention_mask=narrow, window_applied=True)[0]
        derived = layer(hidden, attention_mask=narrow)[0]
    torch.testing.assert_close(narrowed, derived, rtol=0.0, atol=1e-6)
    assert float((narrowed - from_caller).abs().max()) > 1e-3


def test_windowed_layer_ignores_padded_keys() -> None:
    r"""Left padding must not leak through the tiled local window path."""

    layer = _lens(
        _config(
            recency=RecencyConfig(mode="none"),
            attention=AttentionConfig(use_sliding_window=True, sliding_window=4),
        )
    )
    hidden = _hidden(batch=1, length=10)
    left = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1]])
    with torch.no_grad():
        base = layer(hidden, attention_mask=left)[0]
        edited = hidden.clone()
        edited[:, :2] += 7.0
        after = layer(edited, attention_mask=left)[0]
        unmasked = layer(hidden)[0]
    assert float((base[:, 2:] - after[:, 2:]).abs().max()) == 0.0
    assert float((unmasked[:, 2:6] - base[:, 2:6]).abs().max()) > 1e-6

    right = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0, 0]])
    band = _band(10, 10, 4, torch.device("cpu")) & right[:, None, None, :]
    with torch.no_grad():
        two_dimensional = layer(hidden, attention_mask=right)[0]
        four_dimensional = layer(hidden, attention_mask=band)[0]
    torch.testing.assert_close(two_dimensional, four_dimensional, rtol=0.0, atol=1e-6)


def test_windowed_band_intersects_a_four_dim_document_mask() -> None:
    r"""Packed documents stay separate when a window band is also involved."""

    layer = _lens(
        _config(
            recency=RecencyConfig(mode="none"),
            attention=AttentionConfig(use_sliding_window=True, sliding_window=6),
        )
    )
    hidden = _hidden(batch=1, length=12, seed=19)
    document = _document_mask(12)
    with torch.no_grad():
        base = layer(hidden, attention_mask=document)[0]
        edited = hidden.clone()
        edited[:, 8] += 7.0
        after = layer(edited, attention_mask=document)[0]
    assert float((base[:, :6] - after[:, :6]).abs().max()) == 0.0
    assert float((base[:, 6:] - after[:, 6:]).abs().max()) > 1e-6


def test_windowed_layer_accepts_a_one_dimensional_mask() -> None:
    r"""A 1D mask is a valid key-width form and must still skip key padding."""

    layer = _lens(
        _config(
            recency=RecencyConfig(mode="none"),
            attention=AttentionConfig(use_sliding_window=True, sliding_window=4),
        )
    )
    hidden = _hidden(batch=1, length=8)
    mask = torch.tensor([1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.bool)
    with torch.no_grad():
        base = layer(hidden, attention_mask=mask)[0]
        edited = hidden.clone()
        edited[:, 6:] += 7.0
        after = layer(edited, attention_mask=mask)[0]
        unmasked = layer(hidden)[0]
        two_dimensional = layer(hidden, attention_mask=mask[None, :])[0]
    assert float((base[:, :6] - after[:, :6]).abs().max()) == 0.0
    assert float((unmasked[:, 6:] - base[:, 6:]).abs().max()) > 1e-6
    torch.testing.assert_close(base, two_dimensional, rtol=0.0, atol=1e-6)


def test_dense_softmax_paths_match_an_independent_reference() -> None:
    r"""Prefill, decode, and both mask forms must match the plain softmax."""

    layer = _lens(_config(recency=RecencyConfig(mode="none")))
    hidden = _hidden(batch=1, length=8)
    _layer_output_matches_reference(layer, hidden)

    with torch.no_grad():
        past = layer(hidden[:, :6], use_cache=True)[1]
        step = hidden[:, 6:]
        produced = layer(step, past_key_value=past, use_cache=False)[0]
        query, key, value = _query_key_value(layer, hidden[:, 6:])
        expected = layer._project_output(
            _softmax_reference(
                layer, query, torch.cat((past[0], key), dim=2), torch.cat((past[1], value), dim=2)
            )
        )
    torch.testing.assert_close(produced, expected, rtol=0.0, atol=1e-6)

    mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]])
    keep = _band(8, 8, 8, torch.device("cpu")) & mask[:, None, None, :]
    _layer_output_matches_reference(layer, hidden, keep, attention_mask=mask)
    _layer_output_matches_reference(layer, hidden, keep, attention_mask=mask[0])
    _layer_output_matches_reference(layer, hidden, keep, attention_mask=mask[:, None, :])
    document = _band(8, 8, 8, torch.device("cpu")) & _document_mask(8)
    _layer_output_matches_reference(layer, hidden, document, attention_mask=document)


def test_sdpa_failure_falls_back_to_the_manual_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""A fused kernel refusing a call must not change the answer."""

    layer = _lens(_config(recency=RecencyConfig(mode="none")))
    hidden = _hidden(batch=1, length=8)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]])
    with torch.no_grad():
        reference_prefill = layer(hidden)[0]
        reference_masked = layer(hidden, attention_mask=mask)[0]
        past = layer(hidden[:, :6], use_cache=True)[1]
        reference_decode = layer(hidden[:, 6:], past_key_value=past)[0]

    def refuse(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise TypeError("no fused kernel for this build")

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", refuse)
    with torch.no_grad():
        assert torch.allclose(layer(hidden)[0], reference_prefill, rtol=0.0, atol=1e-6)
        assert torch.allclose(
            layer(hidden, attention_mask=mask)[0], reference_masked, rtol=0.0, atol=1e-6
        )
        assert torch.allclose(
            layer(hidden[:, 6:], past_key_value=past)[0], reference_decode, rtol=0.0, atol=1e-6
        )


def test_grouped_query_uses_the_fused_kernel_without_repeating_kv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""GQA reaches SDPA with the compact KV heads instead of a per-query copy.

    Passing ``enable_gqa`` lets the fused kernel read the shared KV pages directly.
    The old hand-expansion worked but copied the KV range for every layer and step,
    which dominates decode once the cache is long. The math backend and the fused
    kernels agree here, so the flag is safe whenever PyTorch exposes it; older
    builds keep the repetition path through ``_sdpa_supports_gqa``.
    """

    layer = _lens(_config(recency=RecencyConfig(mode="none")))
    hidden = _hidden(batch=1, length=8)
    with torch.no_grad():
        reference = layer(hidden)[0]
    original = torch.nn.functional.scaled_dot_product_attention
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def record(*args: Any, **kwargs: Any) -> torch.Tensor:
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", record)
    with torch.no_grad():
        produced = layer(hidden)[0]

    assert calls, "scaled_dot_product_attention was never called"
    for args, kwargs in calls:
        query, key, value = args[0], args[1], args[2]
        if kwargs.get("enable_gqa"):
            assert key.size(1) == value.size(1)
            assert query.size(1) % key.size(1) == 0
        else:
            assert key.size(1) == query.size(1) == value.size(1), "K/V were not repeated"
    torch.testing.assert_close(produced, reference, rtol=0.0, atol=1e-6)


def test_manual_kernel_agrees_with_the_fused_one_on_every_masking_path() -> None:
    r"""``use_flash_attention=False`` is a kernel choice, never a numerical one."""

    hidden = _hidden(batch=1, length=8)
    config = _config(recency=RecencyConfig(mode="none"))
    fused = _lens(config)
    manual = _lens(replace(config, attention=replace(config.attention, use_flash_attention=False)))
    mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]])
    with torch.no_grad():
        past_fused = fused(hidden[:, :6], use_cache=True)[1]
        past_manual = manual(hidden[:, :6], use_cache=True)[1]
        cases = [
            (fused(hidden)[0], manual(hidden)[0]),
            (fused(hidden, attention_mask=mask)[0], manual(hidden, attention_mask=mask)[0]),
            (fused(hidden, attention_mask=mask[0])[0], manual(hidden, attention_mask=mask[0])[0]),
            (
                fused(hidden[:, 6:], past_key_value=past_fused)[0],
                manual(hidden[:, 6:], past_key_value=past_manual)[0],
            ),
        ]
        recency_fused = _lens(_config())
        recency_manual = _lens(
            _config(attention=replace(_config().attention, use_flash_attention=False))
        )
        cases.append((recency_fused(hidden)[0], recency_manual(hidden)[0]))
    for produced, expected in cases:
        torch.testing.assert_close(produced, expected, rtol=0.0, atol=1e-6)


def test_padding_mask_shapes_are_validated_and_interchangeable() -> None:
    r"""Mask forms are normalized once, and a wrong width is rejected."""

    layer = _lens(_config(recency=RecencyConfig(mode="none")))
    hidden = _hidden(batch=1, length=8)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]])
    with torch.no_grad():
        from_2d = layer(hidden, attention_mask=mask)[0]
        from_1d = layer(hidden, attention_mask=mask[0])[0]
        from_3d = layer(hidden, attention_mask=mask[:, None, :])[0]
    torch.testing.assert_close(from_1d, from_2d, rtol=0.0, atol=0.0)
    torch.testing.assert_close(from_3d, from_2d, rtol=0.0, atol=0.0)

    with pytest.raises(ValueError, match="must have 1, 2, 3, or 4 dimensions"):
        layer(hidden, attention_mask=torch.ones(2, 2, 2, 2, 2, dtype=torch.bool))
    with pytest.raises(ValueError, match="does not match key length"):
        layer(hidden, attention_mask=torch.ones(1, 5, dtype=torch.bool))

    with torch.no_grad():
        past = layer(hidden[:, :6], use_cache=True)[1]
        unmasked = layer(hidden[:, 6:], past_key_value=past)[0]
        query_width = layer(
            hidden[:, 6:], past_key_value=past, attention_mask=torch.ones(1, 2, dtype=torch.bool)
        )[0]
    torch.testing.assert_close(query_width, unmasked, rtol=0.0, atol=0.0)


def test_linear_attention_rejects_a_query_width_mask() -> None:
    r"""Retrieval masks by key, so a mask with a query axis is meaningless."""

    layer = _lens(
        _config(
            recency=RecencyConfig(mode="none"),
            attention=AttentionConfig(attention_type="linear"),
        )
    )
    hidden = _hidden(batch=1, length=6)
    with pytest.raises(ValueError, match="key-only padding mask"):
        layer(hidden, attention_mask=torch.ones(1, 6, 6, dtype=torch.bool))
    with pytest.raises(ValueError, match="does not match key length"):
        layer(hidden, attention_mask=torch.ones(1, 1, 1, 5, dtype=torch.bool))
    with torch.no_grad():
        produced = layer(hidden, attention_mask=torch.ones(6, dtype=torch.bool))[0]
        assert produced.shape == hidden.shape
        four = layer(hidden, attention_mask=torch.ones(1, 1, 1, 6, dtype=torch.bool))[0]
        assert four.shape == hidden.shape
        padded = layer(
            hidden, attention_mask=torch.tensor([[[1, 1, 1, 1, 0, 0]]], dtype=torch.bool)
        )[0]
        edited = hidden.clone()
        edited[:, 4:] += 9.0
        after = layer(
            edited, attention_mask=torch.tensor([[[1, 1, 1, 1, 0, 0]]], dtype=torch.bool)
        )[0]
    torch.testing.assert_close(padded[:, :4], four[:, :4], rtol=0.0, atol=1e-6)
    assert float((padded[:, :4] - after[:, :4]).abs().max()) == 0.0


def test_a_zero_token_step_returns_an_empty_output() -> None:
    r"""An empty chunk with a non-empty cache must return empty, not raise."""

    linear = _linear_layer()
    hidden = _hidden(batch=1, length=6, seed=53)
    with torch.no_grad():
        past = linear(hidden, use_cache=True)[1]
        empty = linear(hidden[:, :0], past_key_value=past)[0]
    assert empty.shape == (1, 0, 32)

    dense = _lens(_config(recency=RecencyConfig(mode="none")))
    with torch.no_grad():
        dense_past = dense(hidden, use_cache=True)[1]
        assert dense(hidden[:, :0], past_key_value=dense_past)[0].shape == (1, 0, 32)
        assert dense(hidden[:, :0])[0].shape == (1, 0, 32)


def _linear_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    repetitions: int,
    keep: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""
    Prefix sum of the elu feature map, one query at a time and without scanning prefixes.

    ``keep`` is a valid ``[batch, keys]`` mask; masked keys contribute to neither
    the numerator nor the denominator.
    """

    keys = sparse_module._repeat_kv(key, repetitions)
    values = sparse_module._repeat_kv(value, repetitions)
    feature_query = nn.functional.elu(query.float().clamp(-10.0, 10.0)) + 1.0
    feature_key = nn.functional.elu(keys.float().clamp(-10.0, 10.0)) + 1.0
    values = values.float()
    if keep is not None:
        key_keep = keep[:, None, :, None]
        feature_key = feature_key * key_keep
        values = values * key_keep
    out = torch.zeros_like(feature_query)
    offset = feature_key.size(2) - feature_query.size(2)
    for index in range(feature_query.size(2)):
        stop = index + offset + 1
        scores = torch.einsum(
            "bhnd,bhqd->bhqn", feature_key[:, :, :stop], feature_query[:, :, index : index + 1]
        )
        numer = torch.einsum("bhqn,bhne->bhqe", scores, values[:, :, :stop])
        denom = scores.sum(dim=-1, keepdim=True)
        out[:, :, index : index + 1] = numer / denom.clamp_min(torch.finfo(torch.float32).eps)
    return out.to(query.dtype)


def _linear_layer() -> LensAttention:
    return _lens(
        _config(
            recency=RecencyConfig(mode="none"),
            attention=AttentionConfig(attention_type="linear"),
        )
    )


def test_linear_attention_matches_an_independent_prefix_sum() -> None:
    r"""The chunked scan must equal the recurrence it implements."""

    layer = _linear_layer()
    hidden = _hidden(batch=1, length=12)
    with torch.no_grad():
        produced = layer(hidden)[0]
        query, key, value = _query_key_value(layer, hidden)
        expected = layer._project_output(_linear_reference(query, key, value, layer.repetitions))
    torch.testing.assert_close(produced, expected, rtol=0.0, atol=1e-5)

    with torch.no_grad():
        past = layer(hidden[:, :10], use_cache=True)[1]
        step = hidden[:, 10:]
        decoded = layer(step, past_key_value=past, key_offset=10)[0]
        query, key, value = _query_key_value(layer, step)
        expected = layer._project_output(
            _linear_reference(
                query,
                torch.cat((past[0], key), dim=2),
                torch.cat((past[1], value), dim=2),
                layer.repetitions,
            )
        )
    torch.testing.assert_close(decoded, expected, rtol=0.0, atol=1e-5)


def test_linear_attention_scans_a_prefix_longer_than_one_chunk() -> None:
    r"""A decode step over a long history skips the key chunks; the state must carry them."""

    layer = _linear_layer()
    hidden = _hidden(batch=1, length=300, seed=11)
    with torch.no_grad():
        past = layer(hidden[:, :299], use_cache=True)[1]
        decoded = layer(hidden[:, 299:], past_key_value=past, key_offset=299)[0]
        query, key, value = _query_key_value(layer, hidden[:, 299:])
        expected = layer._project_output(
            _linear_reference(
                query,
                torch.cat((past[0], key), dim=2),
                torch.cat((past[1], value), dim=2),
                layer.repetitions,
            )
        )
    torch.testing.assert_close(decoded, expected, rtol=0.0, atol=1e-5)


def test_linear_attention_masks_padded_keys_out_of_the_state() -> None:
    r"""A padded key must contribute nothing to the running numerator or denominator."""

    layer = _linear_layer()
    hidden = _hidden(batch=1, length=8, seed=13)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]])
    with torch.no_grad():
        base = layer(hidden, attention_mask=mask)[0]
        edited = hidden.clone()
        edited[:, 6:] += 9.0
        after = layer(edited, attention_mask=mask)[0]
        query, key, value = _query_key_value(layer, hidden)
        expected = layer._project_output(
            _linear_reference(query, key, value, layer.repetitions, keep=mask)
        )
    assert float((base[:, :6] - after[:, :6]).abs().max()) == 0.0
    torch.testing.assert_close(base, expected, rtol=0.0, atol=1e-5)
    with torch.no_grad():
        empty = layer(hidden, attention_mask=torch.zeros(1, 8, dtype=torch.bool))[0]
    assert torch.isfinite(empty).all()
    torch.testing.assert_close(empty, torch.zeros_like(empty), rtol=0.0, atol=0.0)


def test_lens_attention_rejects_an_indivisible_kv_group() -> None:
    r"""An integer division would serve half the query heads and silently drop the rest."""

    config = _config()
    object.__setattr__(config, "num_attention_heads", 3)
    with pytest.raises(ValueError, match="must be divisible by"):
        LensAttention(config)


class _RecordingView:
    r"""A minimal stand-in for :class:`model.attention.PagedKVView` that records what it
    receives."""

    def __init__(self, attended: torch.Tensor) -> None:
        self.attended = attended
        self.calls: list[dict[str, Any]] = []

    def history_lengths(self) -> list[int]:
        return [0]

    def position_ids(
        self, sequence_length: int, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        return torch.zeros(1, sequence_length, device=device, dtype=dtype)

    def attend(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        scale: float,
        window: int | None = None,
        recency_rates: torch.Tensor | None = None,
        sparse: SparseBlockSelection | None = None,
    ) -> torch.Tensor:
        self.calls.append(
            {
                "scale": scale,
                "window": window,
                "recency_rates": recency_rates,
                "sparse": sparse,
                "key_length": key.size(2),
                "query_heads": query.size(1),
                "value_width": value.size(-1),
            }
        )
        return self.attended


def test_paged_view_is_handed_the_scale_window_and_recency_rates() -> None:
    r"""The window owns the online softmax, so the prior must come in as a rate."""

    config = _config(attention=AttentionConfig(use_sliding_window=True, sliding_window=4))
    layer = _lens(config)
    hidden = _hidden(batch=1, length=3)
    with torch.no_grad():
        _query_key_value(layer, hidden)
        attended = torch.randn(1, 4, 3, 8)
        view = _RecordingView(attended)
        output, cache = layer(hidden, past_key_value=view)  # type: ignore[arg-type]
    assert cache is None, "the view owns the KV state; a dense entry would duplicate it"
    torch.testing.assert_close(output, layer._project_output(attended), rtol=0.0, atol=0.0)
    call = view.calls[0]
    assert call["scale"] == pytest.approx(1.0)
    assert call["window"] == 4
    assert call["recency_rates"] is not None
    assert call["recency_rates"].shape == (4,)
    assert call["key_length"] == 3
    assert call["query_heads"] == config.num_attention_heads
    assert call["value_width"] == config.head_dimension
    torch.testing.assert_close(call["recency_rates"], layer.recency.rates().detach())

    plain = _lens(_config(recency=RecencyConfig(mode="none")))
    plain_view = _RecordingView(attended)
    with torch.no_grad():
        plain(hidden, past_key_value=plain_view)  # type: ignore[arg-type]
    assert plain_view.calls[0]["recency_rates"] is None
    assert plain_view.calls[0]["window"] is None
    assert plain_view.calls[0]["sparse"] is None


def test_a_sparse_layer_hands_the_view_its_own_block_selector() -> None:
    r"""Sparse paged decode takes the layer's indexer, not a guess from the cache side."""

    config = _config(
        recency=RecencyConfig(mode="none"),
        attention=AttentionConfig(
            sparse_enable=True,
            sparse_block_size=4,
            sparse_topk_blocks=2,
            sparse_local_window=4,
            sparse_index_dim=8,
        ),
    )
    layer = _lens(config)
    hidden = _hidden(batch=1, length=3)
    view = _RecordingView(torch.randn(1, 4, 3, 8))
    with torch.no_grad():
        layer(hidden, past_key_value=view)  # type: ignore[arg-type]
    selection = view.calls[0]["sparse"]
    assert isinstance(selection, SparseBlockSelection)
    assert selection.block_size == config.attention.sparse_block_size
    query = torch.randn(1, 4, 1, 8)
    pooled = torch.randn(1, 2, 5, 8)
    chosen = selection.select(query, pooled, torch.tensor([[12]]))
    assert chosen.shape[0] == 1 and chosen.shape[1] == 1
    assert int(chosen.max()) < 5


def test_paged_view_is_refused_in_training_mode() -> None:
    r"""The window has no dropout, so a training step must error rather than diverge."""

    layer = _lens(_config(attention=AttentionConfig(dropout=0.5)))
    layer.train()
    with pytest.raises(PagedAttentionUnsupported, match="inference path"):
        layer(_hidden(batch=1, length=3), past_key_value=_RecordingView(torch.zeros(1, 4, 3, 8)))


def test_latent_attention_caches_one_latent_and_shares_the_decoupled_channel() -> None:
    r"""The cache is a compressed latent, and the decoupled slice is a single shared row."""

    config = _latent_config(recency=RecencyConfig(mode="none"))
    layer = _latent(config)
    hidden = _hidden(batch=2, length=5)
    with torch.no_grad():
        output, cache = layer(hidden, use_cache=True)
    assert output.shape == (2, 5, 32)
    assert cache is not None
    compressed, decoupled = cache
    assert compressed.shape == (2, 5, config.attention.kv_lora_rank)
    assert decoupled.shape == (2, 5, config.attention.decoupled_head_dim)
    dense_width = 2 * config.shared_kv_heads * config.head_dimension
    assert compressed.size(-1) + decoupled.size(-1) < dense_width

    with torch.no_grad():
        key, value = layer._reconstruct(compressed, decoupled[:, None])
    assert key.shape == (2, 4, 5, 8)
    assert value.shape == (2, 4, 5, 8)
    shared = key[..., -config.attention.decoupled_head_dim :]
    torch.testing.assert_close(shared, shared[:, :1].expand_as(shared), rtol=0.0, atol=0.0)
    content = key[..., : config.content_head_dim]
    assert float((content - content[:, :1]).abs().max()) > 0.0


def test_latent_attention_output_is_built_from_the_reconstructed_keys() -> None:
    r"""The reconstruction must feed exactly the softmax the lens layer would compute."""

    config = _latent_config(recency=RecencyConfig(mode="none"))
    layer = _latent(config)
    hidden = _hidden(batch=1, length=7, seed=17)
    with torch.no_grad():
        produced = layer(hidden)[0]
        query, key, value = _query_key_value(layer, hidden)
        expected = layer._project_output(_softmax_reference(layer, query, key, value))
    torch.testing.assert_close(produced, expected, rtol=0.0, atol=1e-6)


def test_latent_attention_bounds_what_a_layer_can_see() -> None:
    r"""A windowed latent layer must forget everything outside its window."""

    window = 3
    layer = _latent(
        _latent_config(
            recency=RecencyConfig(mode="none"),
            use_sliding_window=True,
            sliding_window=window,
        )
    )
    length = 10
    hidden = _hidden(batch=1, length=length, seed=19)
    with torch.no_grad():
        base = layer(hidden)[0]
        for offset, visible in ((2, True), (4, False), (8, False)):
            edited = hidden.clone()
            edited[:, length - 1 - offset] += 5.0
            after = layer(edited)[0]
            changed = float((base[:, -1] - after[:, -1]).abs().max()) > 0.0
            assert changed is visible, f"offset {offset} within window={visible}"


def test_latent_attention_rejects_paged_pages() -> None:
    r"""Pages hold latents, and reconstructing keys requires a weight the cache can't reach."""

    layer = _latent(_latent_config(recency=RecencyConfig(mode="none")))
    with pytest.raises(PagedAttentionUnsupported, match="latent"):
        layer(_hidden(batch=1, length=2), past_key_value=_RecordingView(torch.zeros(1, 4, 2, 8)))


def test_block_sparse_attention_honours_a_key_only_padding_mask() -> None:
    r"""A padded key must be outside the group it was ever selected into."""

    layer = _lens(_sparse_config())
    hidden = _hidden(batch=1, length=20, seed=23)
    mask = torch.tensor([[0, 0] + [1] * 18])
    with torch.no_grad():
        base = layer(hidden, attention_mask=mask)[0]
        edited = hidden.clone()
        edited[:, :2] += 9.0
        after = layer(edited, attention_mask=mask)[0]
        unmasked = layer(hidden)[0]
    assert float((base[:, 2:] - after[:, 2:]).abs().max()) == 0.0
    assert float((unmasked[:, 2:] - base[:, 2:]).abs().max()) > 1e-6


def test_block_sparse_attention_honours_a_four_dim_document_mask() -> None:
    r"""Selection is causal, but a block can still span two documents."""

    layer = _lens(_sparse_config(sparse_local_window=16))
    hidden = _hidden(batch=1, length=20, seed=29)
    document = _document_mask(20)
    with torch.no_grad():
        base = layer(hidden, attention_mask=document)[0]
        edited = hidden.clone()
        edited[:, 15] += 9.0
        after = layer(edited, attention_mask=document)[0]
    assert float((base[:, :10] - after[:, :10]).abs().max()) == 0.0
    assert float((base[:, 10:] - after[:, 10:]).abs().max()) > 1e-6


def test_block_sparse_attention_rejects_masks_it_cannot_index() -> None:
    r"""Gathering a key set out of a mask requires its key axis to match exactly."""

    layer = _lens(_sparse_config())
    hidden = _hidden(batch=1, length=20, seed=31)
    with pytest.raises(ValueError, match="does not match"):
        layer(hidden, attention_mask=torch.ones(1, 5, dtype=torch.bool))
    with pytest.raises(ValueError, match="must have 2 or 4 dimensions"):
        layer(hidden, attention_mask=torch.ones(1, 4, 20, dtype=torch.bool))


def test_attend_opens_a_query_row_whose_selected_set_is_empty() -> None:
    r"""
    A row permitted nothing must still score the keys, not blindly average them.

    Blocking the whole row and letting softmax see a constant logit returns the
    unweighted mean of the gathered values; opening the row preserves the query's
    own ranking, as the rest of the model expects.
    """

    query = torch.tensor([[[[1.0, 0.0]]]])
    key = torch.tensor([[[[1.0, 0.0], [10.0, 0.0]]]])
    value = torch.tensor([[[[0.0, 0.0], [1.0, 1.0]]]])
    blocked = _attend(query, key, value, torch.zeros(1, 1, 1, 2, dtype=torch.bool), 1.0, 0.0, 1)
    assert float(blocked.min()) > 0.9
    first_only = _attend(query, key, value, torch.tensor([[[[True, False]]]]), 1.0, 0.0, 1)
    torch.testing.assert_close(first_only, torch.zeros_like(first_only), rtol=0.0, atol=0.0)


def test_block_sparse_dropout_applies_only_in_training() -> None:
    r"""Attention dropout is a training-time regularizer, and it must actually fire."""

    config = _sparse_config(dropout=0.5)
    torch.manual_seed(_SEED)
    layer = LensAttention(config)
    hidden = _hidden(batch=1, length=20, seed=37)
    layer.train()
    torch.manual_seed(0)
    first = layer(hidden)[0].detach()
    second = layer(hidden)[0].detach()
    layer.eval()
    assert float((first - second).abs().max()) > 0.0
    assert torch.isfinite(first).all()
    torch.testing.assert_close(layer(hidden)[0], layer(hidden)[0], rtol=0.0, atol=0.0)


def test_block_sparse_dense_shortcut_equals_causal_softmax() -> None:
    r"""When every block fits its budget, the sparse path is exactly plain causal attention."""

    layer = _lens(_sparse_config(sparse_topk_blocks=8))
    hidden = _hidden(batch=1, length=16, seed=41)
    _layer_output_matches_reference(layer, hidden)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.bool)
    keep = _band(16, 16, 16, torch.device("cpu")) & mask[:, None, None, :]
    _layer_output_matches_reference(layer, hidden, keep, attention_mask=mask)
    document = _band(16, 16, 16, torch.device("cpu")) & _document_mask(16)
    _layer_output_matches_reference(layer, hidden, document, attention_mask=document)
    with pytest.raises(ValueError, match="must have 2 or 4 dimensions"):
        layer(hidden, attention_mask=torch.ones(1, 3, 16, dtype=torch.bool))


def test_indexer_objective_is_zero_without_a_ranking_signal() -> None:
    r"""One block cannot be ranked against another, and no query rows means no loss."""

    config = _sparse_config(sparse_block_size=32, sparse_index_loss_weight=0.5)
    torch.manual_seed(_SEED)
    layer = LensAttention(config)
    layer.train()
    output = layer(_hidden(batch=1, length=8, seed=43))
    assert output[0].shape == (1, 8, 32)
    assert layer.last_indexer_loss is not None
    assert float(layer.last_indexer_loss.detach()) == 0.0
    empty = layer(_hidden(batch=1, length=0, seed=44))
    assert empty[0].shape == (1, 0, 32)
    assert layer.last_indexer_loss is not None
    assert float(layer.last_indexer_loss.detach()) == 0.0


def test_indexer_objective_ranks_blocks_when_there_is_a_signal() -> None:
    r"""With multiple blocks, the objective is a real loss and reaches the indexer."""

    config = _sparse_config(sparse_index_loss_weight=0.5)
    torch.manual_seed(_SEED)
    layer = LensAttention(config)
    layer.train()
    layer(_hidden(batch=1, length=20, seed=47))
    assert layer.last_indexer_loss is not None
    assert torch.isfinite(layer.last_indexer_loss)
    layer.zero_grad()
    layer.last_indexer_loss.backward()
    assert layer.block_indexer is not None
    assert layer.block_indexer.query_proj.weight.grad is not None
    assert float(layer.block_indexer.query_proj.weight.grad.abs().sum()) > 0.0


def test_block_indexer_scores_blocks_at_the_pooled_key_width() -> None:
    r"""A lone block at the end carries its own token count, not the padded number."""

    config = _sparse_config()
    indexer = BlockIndexer(config)
    key = torch.ones(1, 2, 6, 8)
    key[:, :, 4:] = 3.0
    pooled, blocks = indexer.pool_keys(key, 4)
    assert blocks == 2
    torch.testing.assert_close(pooled[:, :, 0], torch.ones(1, 2, 8), rtol=0.0, atol=1e-6)
    torch.testing.assert_close(pooled[:, :, 1], torch.full((1, 2, 8), 3.0), rtol=0.0, atol=1e-6)


def _kernel_pair() -> Any:
    """A small enough ``LensAttention`` to call both kernels directly."""

    from model.attention import LensAttention
    from model.config import ModelConfig

    return LensAttention(
        ModelConfig(
            vocab_size=32,
            hidden_size=16,
            num_layers=1,
            num_attention_heads=2,
            shared_kv_heads=1,
            head_dimension=8,
            intermediate_size=32,
            max_context_length=32,
        )
    )


def test_a_fully_masked_query_row_agrees_across_both_kernels() -> None:
    r"""
    A row that sees no keys must decode identically regardless of which kernel runs.

    ``_manual_attention`` fills masked points with ``finfo.min`` and then softmaxes.
    When *every* point in a row is equal, softmax is uniform, so the result is the
    unweighted mean of all values -- a number built entirely from the context the
    row was not allowed to see. SDPA returns zero for the same input. The two
    kernels are selected by dtype, device, and a ``RuntimeError`` fallback path, so
    without the guard, a padded batch decodes differently depending on which kernel
    the build picked.
    """

    core = _kernel_pair()
    query = torch.zeros(1, 2, 1, 8)
    key = torch.ones(1, 1, 2, 8)
    value = torch.zeros(1, 1, 2, 8)
    value[:, :, 0] = 2.0
    value[:, :, 1] = 4.0

    keep = torch.zeros(1, 1, 1, 2, dtype=torch.bool)
    sdpa = core._sdpa(query, key, value, keep, 0.0, 1.0, is_causal=False)
    manual = core._manual_attention(query, key, value, ~keep, 1.0, 0.0)

    assert torch.allclose(sdpa, manual, atol=1e-6)
    assert torch.count_nonzero(manual) == 0


def test_a_partially_masked_query_row_is_untouched_by_the_empty_row_rule() -> None:
    r"""Only fully masked rows are zeroed; the rest attend normally."""

    core = _kernel_pair()
    query = torch.zeros(1, 2, 1, 8)
    key = torch.ones(1, 1, 2, 8)
    value = torch.zeros(1, 1, 2, 8)
    value[:, :, 0] = 2.0
    value[:, :, 1] = 4.0

    keep = torch.tensor([[[[True, False]]]])
    sdpa = core._sdpa(query, key, value, keep, 0.0, 1.0, is_causal=False)
    manual = core._manual_attention(query, key, value, ~keep, 1.0, 0.0)

    assert torch.allclose(sdpa, manual, atol=1e-6)
    assert torch.allclose(manual, torch.full_like(manual, 2.0), atol=1e-6)


def test_an_additive_mask_also_zeroes_a_fully_masked_row() -> None:
    r"""The recency path hands over a float mask, and it gets the same rule."""

    core = _kernel_pair()
    query = torch.zeros(1, 2, 1, 8)
    key = torch.ones(1, 1, 2, 8)
    value = torch.zeros(1, 1, 2, 8)
    value[:, :, 0] = 2.0
    value[:, :, 1] = 4.0

    blocked = torch.full((1, 1, 1, 2), float("-inf"))
    manual = core._manual_attention(query, key, value, blocked, 1.0, 0.0)
    assert torch.count_nonzero(manual) == 0

    partly = blocked.clone()
    partly[..., 1] = 0.0
    assert torch.count_nonzero(core._manual_attention(query, key, value, partly, 1.0, 0.0)) > 0


def test_the_recency_rates_follow_the_parameter() -> None:
    r"""
    The rates are derived from parameters, so they track every change.

    The rates are recomputed on every call, which is what makes them correct under
    any way a parameter can change: in-place update, swapping the parameter object,
    and writing through ``.data`` -- that last one doesn't bump the parameter's
    version counter, so a version-keyed cache can't detect it.
    """

    prior = RecencyPrior(RecencyConfig(mode="log_distance", rate_init=0.5, rate_max=32.0), 4)
    expected = torch.nn.functional.softplus(prior.rate).clamp_max(32.0)
    torch.testing.assert_close(prior.rates(), expected)

    with torch.no_grad():
        prior.rate.add_(1.0)
        updated = torch.nn.functional.softplus(prior.rate).clamp_max(32.0)
        torch.testing.assert_close(prior.rates(), updated)
        assert not torch.allclose(prior.rates(), expected)

        prior.rate.data.add_(1.0)
        through_data = torch.nn.functional.softplus(prior.rate).clamp_max(32.0)
        torch.testing.assert_close(prior.rates(), through_data)
        assert not torch.allclose(prior.rates(), updated)


def test_the_recency_rates_follow_a_replaced_parameter() -> None:
    """A parameter replaced outside the prior is still picked up."""

    prior = RecencyPrior(RecencyConfig(mode="log_distance", rate_init=0.5, rate_max=32.0), 4)
    with torch.no_grad():
        first = prior.rates().clone()
        prior.rate = torch.nn.Parameter(prior.rate.detach() + 2.0)
        expected = torch.nn.functional.softplus(prior.rate).clamp_max(32.0)
        torch.testing.assert_close(prior.rates(), expected)
        assert not torch.allclose(prior.rates(), first)


def test_the_block_means_are_pooled_once_for_the_selection_and_the_objective() -> None:
    r"""
    The indexer's selection and objective read the same block means.

    Gathering the keys averages the whole history into block means, and the
    training step reads them twice: once for selection and once for the objective
    target. They are the same numbers, so they are gathered once and shared --
    but the objective takes the detached version, otherwise the indexer loss would
    push gradients into the key projection.
    """

    config = _config(
        recency=RecencyConfig(mode="none"),
        attention=AttentionConfig(
            sparse_enable=True,
            sparse_block_size=4,
            sparse_topk_blocks=2,
            sparse_local_window=4,
            sparse_index_dim=8,
            sparse_index_loss_weight=0.1,
        ),
    )
    layer = _lens(config)
    calls: list[int] = []
    indexer = layer.block_indexer
    assert indexer is not None
    original = indexer.pool_keys

    def counted(key: torch.Tensor, block_size: int) -> tuple[torch.Tensor, int]:
        calls.append(1)
        return original(key, block_size)

    indexer.pool_keys = counted  # type: ignore[method-assign]
    layer.train()
    hidden = _hidden(batch=1, length=32)
    loss = layer(hidden)
    assert loss is not None
    assert len(calls) == 1


@pytest.mark.parametrize("attention_bias", [False, True])
def test_the_absorbed_latent_attention_matches_the_rebuilt_one(attention_bias: bool) -> None:
    r"""
    The absorbed path must be the same attention, not a cheaper version of it.

    The compressed KV layer can fold the key mapping into the query and the value
    mapping into the output, so attention runs over the cached latent instead of
    per-head rebuilt keys and values. The two forms are the same computation --
    the folding is exact -- so they must match.
    """

    config = _config(
        recency=RecencyConfig(mode="none"),
        shared_kv_heads=1,
        attention_bias=attention_bias,
        attention=AttentionConfig(latent_kv_enable=True, kv_lora_rank=8, decoupled_head_dim=4),
    )
    layer = _latent(config)
    hidden = _hidden(batch=2, length=12)
    with torch.no_grad():
        absorbed, _ = layer.forward(hidden, use_cache=True)
        layer._can_absorb = lambda mask, window: False  # type: ignore[method-assign]
        rebuilt, _ = layer.forward(hidden, use_cache=True)
    torch.testing.assert_close(absorbed, rebuilt, rtol=2e-4, atol=2e-5)


def test_the_absorbed_latent_attention_never_rebuilds_the_history() -> None:
    r"""
    The point of folding: history must not be rebuilt at every step.

    Rebuilding multiplies the whole cached latent by the per-head width on every
    call -- exactly the cost compression was supposed to remove. The folded path
    must not call it.
    """

    config = _latent_config()
    layer = _latent(config)
    hidden = _hidden(batch=1, length=16)
    with torch.no_grad():
        calls = 0
        original = layer._reconstruct

        def counted(compressed: torch.Tensor, key_decoupled: torch.Tensor) -> Any:
            nonlocal calls
            calls += 1
            return original(compressed, key_decoupled)

        layer._reconstruct = counted  # type: ignore[method-assign]
        layer.forward(hidden, use_cache=True)
    assert calls == 0
