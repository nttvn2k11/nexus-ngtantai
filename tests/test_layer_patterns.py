r"""
Per-layer attention layout: 3:1 window and RoPE/NoPE positions.

These two patterns are what make a stack like Tiny Aya (three local layers using
RoPE plus one full-history layer that carries no position signal) representable
by configuration. They are independent of the default path: without declaring a
pattern, every layer still uses the shared window flag and recency prior as
before.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import nn

from inference.kv_cache import PagedKVCache
from model.attention import AttentionBlock, LensAttention
from model.config import AttentionConfig, ModelConfig, RecencyConfig, load_config
from model.core.model import nexusForCausalLM
from model.layers import DecoderLayer


def _model_config(**attention: Any) -> ModelConfig:
    r"""A small two-layer config, enough to build a real attention block."""

    return ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=16,
        attention=AttentionConfig(**attention),
    )


def test_window_pattern_cycles_over_the_stack() -> None:
    config = AttentionConfig(sliding_window=4, layer_window_pattern="local,local,local,full")
    assert [config.window_for_layer(index) for index in range(8)] == [
        4,
        4,
        4,
        None,
        4,
        4,
        4,
        None,
    ]


def test_window_pattern_validates_its_entries() -> None:
    with pytest.raises(ValueError, match="must be 'local' or 'full'"):
        AttentionConfig(sliding_window=4, layer_window_pattern="local,window")
    with pytest.raises(ValueError, match="at least one 'local'"):
        AttentionConfig(sliding_window=4, layer_window_pattern="full,full")
    with pytest.raises(ValueError, match="replaces use_sliding_window"):
        AttentionConfig(sliding_window=4, use_sliding_window=True, layer_window_pattern="local")
    with pytest.raises(ValueError, match="requires sliding_window"):
        AttentionConfig(layer_window_pattern="local")


def test_position_pattern_cycles_and_rejects_unsupported_stacks() -> None:
    config = AttentionConfig(layer_position_pattern="rope,rope,rope,none")
    assert [config.position_mode_for_layer(index) for index in range(5)] == [
        "rope",
        "rope",
        "rope",
        "none",
        "rope",
    ]
    with pytest.raises(ValueError, match="must be 'rope' or 'none'"):
        AttentionConfig(layer_position_pattern="rope,alibi")
    with pytest.raises(ValueError, match="at least one 'rope'"):
        AttentionConfig(layer_position_pattern="none")
    with pytest.raises(ValueError, match="requires attention_type 'softmax'"):
        AttentionConfig(attention_type="linear", layer_position_pattern="rope")
    with pytest.raises(ValueError, match="latent_kv_enable"):
        AttentionConfig(latent_kv_enable=True, layer_position_pattern="rope")
    with pytest.raises(ValueError, match="sparse_enable"):
        AttentionConfig(sparse_enable=True, layer_position_pattern="rope")
    with pytest.raises(ValueError, match="rope_theta"):
        AttentionConfig(layer_position_pattern="rope", rope_theta=0.0)
    with pytest.raises(ValueError, match="even head_dimension"):
        ModelConfig(
            vocab_size=64,
            hidden_size=14,
            num_layers=2,
            num_attention_heads=2,
            shared_kv_heads=1,
            head_dimension=7,
            intermediate_size=28,
            max_context_length=16,
            attention=AttentionConfig(layer_position_pattern="rope"),
        )


def test_layer_lookup_rejects_a_bad_index() -> None:
    config = AttentionConfig(sliding_window=4, layer_window_pattern="local,full")
    with pytest.raises(TypeError):
        config.window_for_layer(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        config.position_mode_for_layer(-1)


def test_a_rope_layer_scores_on_relative_position_only() -> None:
    layer = LensAttention(_model_config(layer_position_pattern="rope")).eval()
    torch.manual_seed(0)
    query = torch.randn(1, 2, 3, 8)
    key = torch.randn(1, 1, 3, 8)
    near = torch.arange(3)[None, :]
    far = near + 1_000

    def scores(positions: torch.Tensor) -> torch.Tensor:
        rotated_query = layer._apply_rope(query, positions)
        rotated_key = layer._apply_rope(key, positions)
        return rotated_query @ rotated_key.transpose(-2, -1)

    assert torch.allclose(scores(near), scores(far), atol=2e-3)


def test_only_a_local_layer_ignores_a_token_outside_its_window() -> None:
    config = _model_config(
        sliding_window=4,
        layer_window_pattern="local,full",
        layer_position_pattern="rope,none",
    )
    torch.manual_seed(1)
    local = AttentionBlock(config, 0).eval()
    unbounded = AttentionBlock(config, 1).eval()
    hidden = torch.randn(1, 8, 16)
    changed = hidden.clone()
    changed[:, 0] += 3.0
    with torch.no_grad():
        local_same = local(hidden)[0][:, -1]
        local_changed = local(changed)[0][:, -1]
        unbounded_same = unbounded(hidden)[0][:, -1]
        unbounded_changed = unbounded(changed)[0][:, -1]
    assert torch.equal(local_same, local_changed)
    assert not torch.allclose(unbounded_same, unbounded_changed)


def test_a_patterned_stack_decodes_like_one_prefill() -> None:
    config = _model_config(
        sliding_window=4,
        layer_window_pattern="local,full",
        layer_position_pattern="rope,none",
    )
    torch.manual_seed(2)
    model = nexusForCausalLM(config).eval()
    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        prefill = model(input_ids=ids).logits
        past = None
        steps = []
        for position in range(ids.size(1)):
            step = model(
                input_ids=ids[:, position : position + 1],
                past_key_values=past,
                use_cache=True,
                key_offset=position,
            )
            past = step.past_key_values
            steps.append(step.logits[:, -1])
    assert torch.allclose(prefill, torch.stack(steps, dim=1), atol=1e-5)


def test_a_rope_layer_decodes_the_same_from_paged_pages() -> None:
    r"""When keys are rotated before being written to the cache, the two cache paths must match."""

    config = _model_config(
        sliding_window=4,
        layer_window_pattern="local,full",
        layer_position_pattern="rope,none",
    )
    torch.manual_seed(3)
    model = nexusForCausalLM(config).eval()
    prompt = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        prefill = model(prompt, use_cache=True, logits_to_keep=1)
        dense_past = prefill.past_key_values
        assert dense_past is not None
        cache = PagedKVCache(
            num_layers=config.num_layers,
            num_kv_heads=config.shared_kv_heads,
            head_dimension=config.head_dimension,
            block_size=4,
            dtype=torch.float32,
        )
        cache.allocate(1)
        for layer_index, (key, value) in enumerate(dense_past):
            cache.append(0, layer_index, key[0], value[0])
        token = torch.argmax(prefill.logits[:, -1], dim=-1, keepdim=True)
        dense_step = model(token, past_key_values=dense_past, use_cache=True, logits_to_keep=1)
        views = cache.layer_views([0], history_lengths=[cache.sequence_length(0)])
        paged_step = model(token, past_key_values=views, use_cache=True, logits_to_keep=1)
    torch.testing.assert_close(paged_step.logits, dense_step.logits, rtol=0.0, atol=1e-5)


def test_a_parallel_block_sums_both_branches_into_one_residual() -> None:
    config = ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=16,
        parallel_residual=True,
        attention=AttentionConfig(
            sliding_window=4,
            layer_window_pattern="local,full",
            layer_position_pattern="rope,none",
        ),
    )
    torch.manual_seed(4)
    layer = DecoderLayer(config, 0).eval()
    hidden = torch.randn(1, 6, 16)
    with torch.no_grad():
        produced, _ = layer(hidden)
        normed = layer.attention.pre_norm(hidden)
        attention_output, _ = layer.attention.attend_normed(normed)
        expected = (
            hidden
            + layer.attention.residual_scale(attention_output)
            + layer.ffn_residual_scale(layer.mlp(normed))
        )
    assert layer.post_attention_norm is None
    assert torch.allclose(produced, expected, atol=1e-6)


def test_a_parallel_stack_keeps_the_analytic_parameter_count() -> None:
    config = ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=16,
        parallel_residual=True,
    )
    with torch.device("meta"):
        model = nexusForCausalLM(config)
    assert sum(p.numel() for p in model.parameters()) == config.num_parameters


def test_the_rope_frequency_table_stays_out_of_the_checkpoint() -> None:
    legacy = AttentionBlock(_model_config())
    patterned = AttentionBlock(
        _model_config(
            sliding_window=4,
            layer_window_pattern="local,full",
            layer_position_pattern="rope,none",
        ),
        0,
    )
    assert set(legacy.state_dict()) == set(patterned.state_dict())
    assert not any("rope" in key for key in patterned.state_dict())


def test_the_training_config_carries_the_same_model_block() -> None:
    root = Path(__file__).parents[1]
    full = load_config(root / "nexus" / "tiny_aya.yaml")
    model_only = ModelConfig.from_json(root / "nexus" / "config_tiny_aya.json")
    assert full.model.to_dict() == model_only.to_dict()
    assert full.training.sequence_length <= full.model.max_context_length


def test_the_tiny_aya_config_is_a_three_to_one_stack_at_the_published_size() -> None:
    config = ModelConfig.from_json(Path(__file__).parents[1] / "nexus" / "config_tiny_aya.json")
    attention = config.attention
    assert [attention.window_for_layer(index) for index in range(4)] == [4096, 4096, 4096, None]
    assert [attention.position_mode_for_layer(index) for index in range(4)] == [
        "rope",
        "rope",
        "rope",
        "none",
    ]
    assert config.parallel_residual is True
    assert 3.34e9 < config.num_parameters < 3.36e9


def _weight_profile_config(**overrides: Any) -> ModelConfig:
    r"""
    Two layers per the weight profile of an external checkpoint: bounded RMSNorm, sequential.

    The default is the Llama path (one norm after attention, no offset); the two
    flags are enabled only via ``overrides`` so that the same test can be used for
    both paths.

    """

    fields: dict[str, Any] = {
        "vocab_size": 64,
        "hidden_size": 16,
        "num_layers": 2,
        "num_attention_heads": 2,
        "shared_kv_heads": 1,
        "head_dimension": 8,
        "intermediate_size": 32,
        "max_context_length": 16,
        "norm_style": "plain",
        "residual_scale": False,
        "recency": RecencyConfig(mode="none"),
        "attention": AttentionConfig(
            scoring="dot_product",
            key_lens=False,
            qk_norm=True,
            layer_position_pattern="rope",
        ),
    }
    fields.update(overrides)
    return ModelConfig(**fields)


def _hand_norm(x: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    r"""
    A hand-written RMSNorm in float64, so that each norm's placement is what is tested.

    Weights are passed in as the final gain, so ``(1 + w)`` sits on the caller's
    side: a forgotten ``+1`` shows up immediately instead of being masked by the
    real module.

    """

    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * gain


def _weight(module: nn.Module, *, offset: bool) -> torch.Tensor:
    weight = cast(torch.Tensor, module.weight).double()
    return 1.0 + weight if offset else weight


def test_a_normalized_residual_stream_follows_the_gemma_ladder() -> None:
    r"""
    Gemma's four norms must be in the right places, including the first norm on DIFFERENCE.

    Gemma's ``post_attention_layernorm`` normalizes the attention contribution
    BEFORE summing, whereas the same-named tensor in Llama normalizes the row
    after summing to form the feed-forward input. Placing them wrong silently
    changes the whole layer.

    """

    config = _weight_profile_config(normalized_residual_stream=True, norm_offset=True)
    torch.manual_seed(11)
    layer = DecoderLayer(config, 0).eval()
    hidden = torch.randn(1, 5, 16)
    eps = config.rms_norm_eps
    assert layer.post_mlp_norm is not None and layer.pre_mlp_norm is not None

    with torch.no_grad():
        produced, _ = layer(hidden)
        stream_in = hidden.double()
        delta, _ = layer.attention.attend_normed(layer.attention.pre_norm(hidden))
        delta = delta.double()

        after_attention = stream_in + _hand_norm(
            delta, _weight(layer.post_attention_norm, offset=True), eps
        )
        mlp_input = _hand_norm(after_attention, _weight(layer.pre_mlp_norm, offset=True), eps)
        expected = after_attention + _hand_norm(
            layer.mlp(mlp_input.float()).double(), _weight(layer.post_mlp_norm, offset=True), eps
        )
    assert torch.allclose(produced.double(), expected, rtol=1e-4, atol=1e-4)

    with torch.no_grad():
        misplaced_stream = _hand_norm(
            stream_in + delta, _weight(layer.post_attention_norm, offset=True), eps
        )
        misplaced = misplaced_stream + _hand_norm(
            layer.mlp(
                _hand_norm(misplaced_stream, _weight(layer.pre_mlp_norm, offset=True), eps)
            ).double(),
            _weight(layer.post_mlp_norm, offset=True),
            eps,
        )
    assert not torch.allclose(produced.double(), misplaced, rtol=1e-2, atol=1e-2)


def test_a_single_norm_stream_still_reads_the_llama_ladder() -> None:
    r"""The off flag: one norm after attention feeds the MLP, and the residual adds the raw row."""

    config = _weight_profile_config()
    torch.manual_seed(12)
    layer = DecoderLayer(config, 0).eval()
    hidden = torch.randn(1, 5, 16)
    assert layer.pre_mlp_norm is None and layer.post_mlp_norm is None

    with torch.no_grad():
        produced, _ = layer(hidden)
        stream_in = hidden.double()
        delta, _ = layer.attention.attend_normed(layer.attention.pre_norm(hidden))
        after_attention = stream_in + delta.double()
        mlp_input = _hand_norm(
            after_attention, _weight(layer.post_attention_norm, offset=False), config.rms_norm_eps
        )
        expected = after_attention + layer.mlp(mlp_input.float()).double()
    assert torch.allclose(produced.double(), expected, rtol=1e-4, atol=1e-4)


def test_a_normalized_residual_stream_counts_every_norm_it_builds() -> None:
    config = _weight_profile_config(normalized_residual_stream=True, norm_offset=True)
    with torch.device("meta"):
        model = nexusForCausalLM(config)
    assert sum(p.numel() for p in model.parameters()) == config.num_parameters
    stream_norms = {
        name.partition("layers.0.")[2]
        for name in model.state_dict()
        if name.startswith("transformer.layers.0.") and name.endswith("norm.weight")
    }
    assert stream_norms == {
        "attention.input_norm.weight",
        "attention.attention.k_norm.weight",
        "attention.attention.q_norm.weight",
        "post_attention_norm.weight",
        "post_mlp_norm.weight",
        "pre_mlp_norm.weight",
    }


def test_a_normalized_residual_stream_refuses_the_topologies_it_cannot_reach() -> None:
    r"""Two norms around the feed-forward only exist on the sequential bounded-RMSNorm path."""

    with pytest.raises(ValueError, match="normalized_residual_stream"):
        _weight_profile_config(normalized_residual_stream=True, parallel_residual=True)
    with pytest.raises(ValueError, match="normalized_residual_stream"):
        _weight_profile_config(normalized_residual_stream=True, norm_style="layer")
    with pytest.raises(ValueError, match="norm_offset"):
        _weight_profile_config(norm_offset=True, norm_style="layer")


def test_decode_one_token_local_attention_matches_the_tiled_path() -> None:
    r"""
    Decoding one token of a window layer must match the tiled path with a mask.

    The query is the newest token, so every key in the window is valid. Cutting
    that range straight and calling masked SDPA must give the same result as the
    ``_local_attention`` path that builds a mask; if they differ, a greedy answer
    would change with whichever SDPA backend gets chosen.

    """

    config = _model_config(
        sliding_window=4,
        layer_window_pattern="local",
        layer_position_pattern="rope",
    )
    layer = LensAttention(config, layer_index=0).eval()
    query = torch.randn(1, 2, 1, 8)
    key = torch.randn(1, 1, 9, 8)
    value = torch.randn(1, 1, 9, 8)
    with torch.inference_mode():
        served = layer._attention(query, key, value, None, 0.0)
        tiled = layer._local_attention(query, key, value, 4, layer._attention_scale(query), 0.0)
    torch.testing.assert_close(served, tiled, rtol=0.0, atol=0.0)


def test_rope_uses_the_cached_table_without_changing_the_rotation() -> None:
    r"""
    The shared cos/sin table must give the correct direct rotation.

    The table is built once per ``max_position`` and looked up by position; if the
    index or dtype is off, RoPE would silently rotate wrong and still run.

    """

    from model.attention.common import _rope_inverse_frequencies

    layer = LensAttention(_model_config(layer_position_pattern="rope")).eval()
    query = torch.randn(1, 2, 5, 8)
    positions = torch.arange(5)[None, :]
    with torch.inference_mode():
        served = layer._apply_rope(query, positions)
        inverse = _rope_inverse_frequencies(8, layer.rope_theta)
        angles = positions.float().unsqueeze(-1) * inverse
        cos = angles.cos().to(query.dtype).unsqueeze(1)
        sin = angles.sin().to(query.dtype).unsqueeze(1)
        first, second = query[..., :4], query[..., 4:]
        expected = torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)
    torch.testing.assert_close(served, expected, rtol=0.0, atol=0.0)
