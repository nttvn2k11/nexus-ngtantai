r"""
Tests for the branches of ``model.config`` and ``model.embeddings``.

``model/config/`` is the trust boundary of the whole stack: a configuration it
accepts is handed to every layer below, and one it rejects never gets there. So
the tests here are of two kinds -- one test per rejection (invalid values must be
blocked, with a message naming the right field), and one test per accepted
boundary (values just inside the boundary must still be accepted, so a loosened
condition shows up as a red test instead of a silently weaker guard).
``model/embeddings.py`` is the other half: its check is the only thing between a
malformed ``vocab_size`` and a wrongly shaped ``nn.Parameter``.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import nn

from model.config import (
    AttentionConfig,
    InferenceConfig,
    ModelConfig,
    MoEConfig,
    RecencyConfig,
    TrainingConfig,
    load_config,
    nexusConfig,
)
from model.embeddings import TokenEmbedding

ROOT = Path(__file__).parents[1]

_BASE_MODEL: dict[str, Any] = {
    "vocab_size": 32,
    "hidden_size": 8,
    "num_layers": 2,
    "num_attention_heads": 2,
    "shared_kv_heads": 1,
    "head_dimension": 4,
    "intermediate_size": 16,
    "max_context_length": 64,
}


def _model(**overrides: Any) -> ModelConfig:
    return ModelConfig(**{**_BASE_MODEL, **overrides})


def _softmax_attention_flops(config: ModelConfig) -> int:
    r"""
    One set of Q/K/V/O matmuls per layer plus a square lens read of ``head_dim`` per head.

    Written out from the architectural terms rather than by calling the exact
    property under test, so the assertion is a specification rather than a
    tautology.
    """

    width = config.num_attention_heads * config.head_dimension
    core = 2 * (2 * config.hidden_size * width + 2 * config.hidden_size * config.kv_dimension)
    return core + 2 * config.num_attention_heads * config.head_dimension**2


def _moe_expert_flops(config: ModelConfig) -> int:
    r"""Cost of one gated expert: three matmuls of ``hidden x expert_width``."""

    expert_width = config.moe.moe_intermediate_size or config.intermediate_size
    return 2 * 3 * config.hidden_size * expert_width


_FROZEN_CASES: list[tuple[Any, str, Any]] = [
    (RecencyConfig(), "mode", "none"),
    (AttentionConfig(), "dropout", 0.1),
    (MoEConfig(), "num_experts", 4),
    (_model(), "hidden_size", 16),
    (TrainingConfig(), "batch_size", 2),
    (InferenceConfig(), "block_size", 8),
    (nexusConfig(model=_model()), "name", "other"),
]


@pytest.mark.parametrize(
    ("config", "field", "value"),
    _FROZEN_CASES,
    ids=[type(case[0]).__name__ for case in _FROZEN_CASES],
)
def test_every_config_is_frozen(config: Any, field: str, value: Any) -> None:
    with pytest.raises(FrozenInstanceError):
        setattr(config, field, value)
    assert getattr(config, field) != value


@pytest.mark.parametrize("dropout", [-0.1, 1.0, float("nan"), float("inf")])
def test_attention_rejects_dropout_outside_unit_half_open_interval(dropout: float) -> None:
    with pytest.raises(ValueError, match="attention dropout must be finite"):
        AttentionConfig(dropout=dropout)


def test_attention_accepts_the_dropout_endpoints() -> None:
    assert AttentionConfig(dropout=0.0).dropout == 0.0
    assert AttentionConfig(dropout=0.999).dropout == 0.999


@pytest.mark.parametrize("name", ["use_flash_attention", "use_sliding_window", "key_lens"])
def test_attention_rejects_non_boolean_flags(name: str) -> None:
    with pytest.raises(ValueError, match=f"attention {name} must be a boolean"):
        AttentionConfig(**{name: 1})


@pytest.mark.parametrize("value", [0, -4, 2.5, True])
def test_attention_rejects_non_positive_integer_sliding_window(value: Any) -> None:
    with pytest.raises(ValueError, match="sliding_window must be a positive integer"):
        AttentionConfig(sliding_window=value)


def test_sliding_window_is_required_exactly_when_it_is_enabled() -> None:
    with pytest.raises(ValueError, match="sliding_window is required"):
        AttentionConfig(use_sliding_window=True)
    assert AttentionConfig(use_sliding_window=True, sliding_window=1).sliding_window == 1
    assert AttentionConfig(use_sliding_window=False, sliding_window=128).sliding_window == 128


@pytest.mark.parametrize("name", ["latent_kv_enable", "output_gate", "sparse_enable"])
def test_attention_rejects_non_boolean_feature_flags(name: str) -> None:
    with pytest.raises(ValueError, match=f"attention {name} must be a boolean"):
        AttentionConfig(**{name: "yes"})


@pytest.mark.parametrize(
    ("name", "value"),
    [("kv_lora_rank", 0), ("kv_lora_rank", "512"), ("decoupled_head_dim", 0)],
)
def test_attention_rejects_non_positive_latent_widths(name: str, value: Any) -> None:
    with pytest.raises(ValueError, match=f"attention {name} must be a positive integer"):
        AttentionConfig(**{name: value})


def test_attention_rejects_an_unknown_attention_type() -> None:
    with pytest.raises(ValueError, match="attention_type must be softmax or linear"):
        AttentionConfig(attention_type="flash")
    assert AttentionConfig(attention_type="linear").attention_type == "linear"


@pytest.mark.parametrize("activation", ["gelu", "relu", "SIGMOID", ""])
def test_attention_rejects_an_unknown_gate_activation(activation: str) -> None:
    with pytest.raises(ValueError, match="output_gate_activation must be"):
        AttentionConfig(output_gate_activation=activation)


@pytest.mark.parametrize(
    "name",
    [
        "sparse_index_dim",
        "sparse_block_size",
        "sparse_topk_blocks",
        "sparse_local_window",
        "sparse_tile_budget",
        "sparse_index_loss_samples",
    ],
)
@pytest.mark.parametrize("value", [0, -1, 2.5, True])
def test_attention_rejects_non_positive_integer_sparse_fields(name: str, value: Any) -> None:
    with pytest.raises(ValueError, match=f"attention {name} must be a positive integer"):
        AttentionConfig(**{name: value})


@pytest.mark.parametrize("weight", [-0.1, float("nan"), float("inf")])
def test_attention_rejects_a_negative_sparse_index_loss_weight(weight: float) -> None:
    with pytest.raises(ValueError, match="sparse_index_loss_weight must be finite"):
        AttentionConfig(sparse_index_loss_weight=weight)
    assert AttentionConfig(sparse_index_loss_weight=0.0).sparse_index_loss_weight == 0.0


def test_sparse_block_size_must_be_even() -> None:
    with pytest.raises(ValueError, match="sparse_block_size must be even"):
        AttentionConfig(sparse_block_size=63)
    assert AttentionConfig(sparse_block_size=2).sparse_block_size == 2


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"sparse_enable": True, "use_sliding_window": True, "sliding_window": 8},
            "sparse_enable does not implement use_sliding_window",
        ),
        ({"sparse_enable": True, "attention_type": "linear"}, "attention_type 'linear'"),
        (
            {"attention_type": "linear", "use_sliding_window": True, "sliding_window": 8},
            "does not implement use_sliding_window",
        ),
    ],
)
def test_attention_rejects_combinations_it_cannot_implement(
    overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        AttentionConfig(**overrides)


def test_attention_accepts_sparse_alone() -> None:
    config = AttentionConfig(sparse_enable=True, sparse_block_size=128, sparse_topk_blocks=4)
    assert config.sparse_enable is True
    assert config.sparse_block_size == 128


@pytest.mark.parametrize("value", [2.5, "2", True, None])
def test_moe_requires_an_integer_expert_count(value: Any) -> None:
    with pytest.raises(TypeError, match=re.escape("moe.num_experts must be an integer")):
        MoEConfig(num_experts=value)


def test_moe_requires_at_least_two_experts() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        MoEConfig(num_experts=1)
    assert MoEConfig(num_experts=2).num_experts == 2


@pytest.mark.parametrize("value", [2.5, True])
def test_moe_requires_an_integer_top_k(value: Any) -> None:
    with pytest.raises(TypeError, match=re.escape("moe.num_experts_per_tok must be an integer")):
        MoEConfig(num_experts_per_tok=value)


@pytest.mark.parametrize("value", [0, 3, -1])
def test_moe_rejects_a_top_k_outside_the_expert_count(value: int) -> None:
    with pytest.raises(ValueError, match="num_experts_per_tok must be in"):
        MoEConfig(num_experts=2, num_experts_per_tok=value)


def test_moe_accepts_the_top_k_endpoints() -> None:
    assert MoEConfig(num_experts=4, num_experts_per_tok=1).num_experts_per_tok == 1
    assert MoEConfig(num_experts=4, num_experts_per_tok=4).num_experts_per_tok == 4
    assert MoEConfig(num_experts=4, num_experts_per_tok=None).num_experts_per_tok is None


@pytest.mark.parametrize("value", ["big", 2.5, True])
def test_moe_requires_an_integer_expert_intermediate_size(value: Any) -> None:
    with pytest.raises(TypeError, match=re.escape("moe.moe_intermediate_size must be an integer")):
        MoEConfig(moe_intermediate_size=value)


def test_moe_rejects_a_non_positive_expert_intermediate_size() -> None:
    with pytest.raises(ValueError, match=re.escape("moe.moe_intermediate_size must be positive")):
        MoEConfig(moe_intermediate_size=0)


@pytest.mark.parametrize("value", ["every", 1.5, True])
def test_moe_requires_an_integer_expert_layer_step(value: Any) -> None:
    with pytest.raises(TypeError, match=re.escape("moe.expert_layer_step must be an integer")):
        MoEConfig(expert_layer_step=value)


def test_moe_rejects_a_non_positive_expert_layer_step() -> None:
    with pytest.raises(
        ValueError, match=re.escape("moe.expert_layer_step must be a positive integer")
    ):
        MoEConfig(expert_layer_step=0)


@pytest.mark.parametrize("dense_layers", [(0, -1), (0, 1.5), (True,), ("0",)])
def test_moe_rejects_a_malformed_dense_layer_schedule(dense_layers: Any) -> None:
    with pytest.raises(
        ValueError, match=re.escape("moe.dense_layers must contain non-negative integers")
    ):
        MoEConfig(dense_layers=dense_layers)


def test_moe_normalizes_the_dense_layer_schedule_to_a_tuple() -> None:
    assert MoEConfig(dense_layers=[0, 2]).dense_layers == (0, 2)


@pytest.mark.parametrize(
    "name", ["normalize_expert_weights", "output_router_logits", "route_bias_enable"]
)
def test_moe_rejects_non_boolean_flags(name: str) -> None:
    with pytest.raises(ValueError, match=f"moe.{name} must be a boolean"):
        MoEConfig(**{name: 1})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("prototype_repulsion_coef", -0.1, "prototype_repulsion_coef must be finite"),
        ("prototype_repulsion_coef", float("nan"), "prototype_repulsion_coef must be finite"),
        ("route_bias_rate", 0.0, "route_bias_rate must be positive"),
        ("route_bias_rate", float("inf"), "route_bias_rate must be positive"),
        ("route_bias_init", float("nan"), "route_bias_init must be finite"),
        ("route_mode", "greedy", "route_mode must be topk, expert_choice or group_limited"),
        ("expert_choice_capacity_factor", 0.0, "expert_choice_capacity_factor"),
        ("expert_choice_capacity_factor", float("inf"), "expert_choice_capacity_factor"),
    ],
)
def test_moe_rejects_malformed_router_settings(field: str, value: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        MoEConfig(**{field: value})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("encode_active_fraction", 0.0, "encode_active_fraction must be in"),
        ("encode_active_fraction", 1.5, "encode_active_fraction must be in"),
        ("decode_active_fraction", 0.0, "decode_active_fraction must be in"),
        ("decode_active_fraction", 1.5, "decode_active_fraction must be in"),
        ("router_jitter", -0.1, "router_jitter must be in"),
        ("router_jitter", 1.5, "router_jitter must be in"),
    ],
)
def test_moe_rejects_router_fractions_outside_their_range(
    field: str, value: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        MoEConfig(**{field: value})


def test_moe_accepts_the_router_fraction_endpoints() -> None:
    config = MoEConfig(encode_active_fraction=1.0, decode_active_fraction=1.0, router_jitter=1.0)
    assert (config.encode_active_fraction, config.router_jitter) == (1.0, 1.0)
    assert MoEConfig(router_jitter=0.0).router_jitter == 0.0
    assert MoEConfig(route_bias_init=-1.0).route_bias_init == -1.0


def test_moe_refuses_two_balancing_mechanisms_at_once() -> None:
    with pytest.raises(ValueError, match=re.escape("redundant with moe.route_mode")):
        MoEConfig(route_mode="expert_choice", route_bias_enable=True)
    assert MoEConfig(route_mode="expert_choice").route_mode == "expert_choice"
    assert MoEConfig(route_bias_enable=True).route_bias_enable is True


def test_model_rejects_a_non_positive_rms_norm_epsilon() -> None:
    with pytest.raises(ValueError, match="rms_norm_eps must be positive and finite"):
        _model(rms_norm_eps=0.0)
    with pytest.raises(ValueError, match="rms_norm_eps must be positive and finite"):
        _model(rms_norm_eps=float("inf"))


@pytest.mark.parametrize("name", ["embedding_dropout", "residual_dropout"])
def test_model_rejects_dropouts_outside_the_unit_interval(name: str) -> None:
    with pytest.raises(ValueError, match=f"{name} must be finite and in"):
        _model(**{name: 1.0})
    with pytest.raises(ValueError, match=f"{name} must be finite and in"):
        _model(**{name: float("nan")})


def test_model_rejects_a_non_positive_initializer_range() -> None:
    with pytest.raises(ValueError, match="initializer_range must be positive and finite"):
        _model(initializer_range=0.0)
    assert _model(initializer_range=0.5).initializer_range == 0.5


@pytest.mark.parametrize("name", ["tie_embeddings", "attention_bias", "mlp_bias"])
def test_model_rejects_non_boolean_flags(name: str) -> None:
    with pytest.raises(ValueError, match=f"{name} must be a boolean"):
        _model(**{name: 1})


def test_model_rejects_an_unknown_activation() -> None:
    with pytest.raises(ValueError, match="activation must be silu, gelu, gelu_pytorch_tanh"):
        _model(activation="swiglu")
    assert _model(activation="gelu").activation == "gelu"
    assert _model(activation="gelu_pytorch_tanh").activation == "gelu_pytorch_tanh"


def test_model_requires_the_kv_head_count_to_divide_the_query_head_count() -> None:
    with pytest.raises(ValueError, match="must be divisible by shared_kv_heads"):
        _model(num_attention_heads=4, shared_kv_heads=3)
    assert _model(num_attention_heads=4, shared_kv_heads=2).kv_dimension == 2 * 4


def test_latent_kv_needs_a_decoupled_channel_narrower_than_the_head() -> None:
    with pytest.raises(ValueError, match="decoupled_head_dim must be smaller than head_dimension"):
        _model(
            head_dimension=64,
            attention=AttentionConfig(latent_kv_enable=True, decoupled_head_dim=64),
        )
    config = _model(
        head_dimension=64,
        attention=AttentionConfig(latent_kv_enable=True, decoupled_head_dim=63),
    )
    assert config.content_head_dim == 1


def test_moe_dense_layer_indices_must_address_a_layer_of_this_model() -> None:
    with pytest.raises(
        ValueError, match=re.escape("moe.dense_layers indices must be smaller than num_layers")
    ):
        _model(num_layers=2, moe=MoEConfig(dense_layers=(2,)))
    assert _model(num_layers=2, moe=MoEConfig(dense_layers=(1,))).moe.dense_layers == (1,)


@pytest.mark.parametrize(
    "name", ["mtp_num_layers", "ssm_layer_step", "ssm_state_size", "ssm_conv_width"]
)
@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_model_rejects_non_integer_ssm_and_mtp_geometry(name: str, value: Any) -> None:
    with pytest.raises(ValueError, match=f"{name} must be a non-negative integer"):
        _model(**{name: value})


@pytest.mark.parametrize("name", ["ssm_state_size", "ssm_conv_width"])
def test_ssm_geometry_must_be_positive_even_without_ssm_layers(name: str) -> None:
    with pytest.raises(ValueError, match=f"{name} must be positive"):
        _model(ssm_layer_step=0, **{name: 0})
    assert getattr(_model(ssm_layer_step=0), name) > 0


def test_model_rejects_a_malformed_mtp_loss_weight() -> None:
    with pytest.raises(ValueError, match="mtp_loss_weight must be finite and non-negative"):
        _model(mtp_loss_weight=-0.5)
    with pytest.raises(ValueError, match="mtp_loss_weight must be finite and non-negative"):
        _model(mtp_loss_weight=float("inf"))
    assert _model(mtp_loss_weight=0.0).mtp_loss_weight == 0.0


def test_model_rejects_a_malformed_z_loss_coefficient() -> None:
    r"""A negative or non-finite z weight would invert the normalization."""

    with pytest.raises(ValueError, match="z_loss_coef must be finite and non-negative"):
        _model(z_loss_coef=-1e-4)
    with pytest.raises(ValueError, match="z_loss_coef must be finite and non-negative"):
        _model(z_loss_coef=float("nan"))
    assert _model().z_loss_coef == 0.0


def test_mtp_must_be_shallow_and_built_from_attention_layers() -> None:
    with pytest.raises(ValueError, match="mtp_num_layers must be smaller than num_layers"):
        _model(num_layers=2, mtp_num_layers=2)
    with pytest.raises(ValueError, match="requires the last decoder layers to be attention"):
        _model(num_layers=4, ssm_layer_step=2, mtp_num_layers=2)
    assert _model(num_layers=4, ssm_layer_step=2, mtp_num_layers=1).mtp_num_layers == 1


def test_a_hybrid_stack_must_keep_one_attention_layer() -> None:
    with pytest.raises(ValueError, match="must leave at least one attention layer"):
        _model(num_layers=4, ssm_layer_step=1)
    with pytest.raises(ValueError, match="must leave at least one attention layer"):
        _model(num_layers=3, hybrid_layer_pattern="ssm")
    assert _model(num_layers=4, ssm_layer_step=2).ssm_num_layers == 2


def test_hybrid_layer_pattern_is_a_complete_layout() -> None:
    r"""An alternating-step pattern, so ``ssm_num_layers`` must count by it."""

    config = _model(num_layers=4, hybrid_layer_pattern="attn,ssm,ssm")
    assert [config.is_ssm_layer(index) for index in range(4)] == [False, True, True, False]
    assert config.ssm_num_layers == 2
    assert config.first_attention_layer == 0
    shifted = _model(num_layers=4, hybrid_layer_pattern="ssm,attn")
    assert shifted.ssm_num_layers == 2
    assert shifted.first_attention_layer == 1
    with pytest.raises(ValueError, match="mutually exclusive"):
        _model(num_layers=4, ssm_layer_step=2, hybrid_layer_pattern="attn,ssm")


def test_hybrid_layer_pattern_rejects_entries_it_cannot_build() -> None:
    with pytest.raises(TypeError, match="hybrid_layer_pattern must be a string"):
        _model(hybrid_layer_pattern=2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="entries must be 'ssm' or 'attn'"):
        _model(hybrid_layer_pattern="ssm,conv")
    with pytest.raises(ValueError, match="at least one 'ssm' layer"):
        _model(hybrid_layer_pattern="attn,attn")


def test_a_pattern_layout_is_validated_before_mtp_reads_it() -> None:
    r"""MTP reads ``is_ssm_layer``, so the pattern must be validated before that loop."""

    with pytest.raises(TypeError, match="hybrid_layer_pattern must be a string"):
        _model(mtp_num_layers=1, hybrid_layer_pattern=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires the last decoder layers to be attention"):
        _model(num_layers=2, mtp_num_layers=1, hybrid_layer_pattern="attn,ssm")


def test_dense_moe_layers_require_attention_layers() -> None:
    with pytest.raises(ValueError, match="dense_layers requires attention layers"):
        _model(num_layers=3, ssm_layer_step=2, moe=MoEConfig(dense_layers=(1,)))
    with pytest.raises(ValueError, match="dense_layers requires attention layers"):
        _model(
            num_layers=3,
            hybrid_layer_pattern="ssm,attn",
            moe=MoEConfig(dense_layers=(1,)),
        )
    assert _model(num_layers=3, moe=MoEConfig(dense_layers=(1,))).moe.dense_layers == (1,)


def test_sparse_attention_rejects_the_features_it_cannot_index() -> None:
    with pytest.raises(ValueError, match="sparse_enable is not supported with latent_kv_enable"):
        _model(
            head_dimension=64,
            attention=AttentionConfig(
                sparse_enable=True, latent_kv_enable=True, decoupled_head_dim=32
            ),
        )
    with pytest.raises(ValueError, match="does not implement the recency prior"):
        _model(attention=AttentionConfig(sparse_enable=True))
    config = _model(
        recency=RecencyConfig(mode="none"),
        attention=AttentionConfig(sparse_enable=True),
    )
    assert config.attention.sparse_enable and config.recency.mode == "none"


def test_linear_attention_rejects_the_recency_prior() -> None:
    with pytest.raises(ValueError, match="does not implement the recency prior"):
        _model(attention=AttentionConfig(attention_type="linear"))
    assert (
        _model(
            recency=RecencyConfig(mode="none"),
            attention=AttentionConfig(attention_type="linear"),
        ).attention.attention_type
        == "linear"
    )


@pytest.mark.parametrize("method", ["is_sparse_layer", "is_ssm_layer"])
@pytest.mark.parametrize("layer_index", [1.5, True, "0", None])
def test_layer_predicates_reject_a_non_integer_index(method: str, layer_index: Any) -> None:
    config = _model()
    with pytest.raises(TypeError, match="layer_index must be an integer"):
        getattr(config, method)(layer_index)


@pytest.mark.parametrize("method", ["is_sparse_layer", "is_ssm_layer"])
@pytest.mark.parametrize("layer_index", [-1, 2])
def test_layer_predicates_reject_an_index_outside_the_stack(method: str, layer_index: int) -> None:
    config = _model(num_layers=2)
    with pytest.raises(ValueError, match="layer_index must be within the model"):
        getattr(config, method)(layer_index)


def test_layer_predicates_agree_with_the_configured_schedule() -> None:
    hybrid = _model(num_layers=4, ssm_layer_step=3)
    assert [hybrid.is_ssm_layer(index) for index in range(4)] == [True, False, False, True]
    assert hybrid.ssm_num_layers == 2
    assert hybrid.first_attention_layer == 1

    plain = _model(num_layers=4, moe=MoEConfig(expert_layer_step=2, dense_layers=(1,)))
    assert plain.ssm_num_layers == 0
    assert plain.first_attention_layer == 0
    assert not plain.is_ssm_layer(0)
    assert [plain.is_sparse_layer(index) for index in range(4)] == [False, False, False, True]


def test_latent_kv_geometry_derived_from_the_config() -> None:
    plain = _model(num_attention_heads=2, head_dimension=8)
    assert not plain.latent_kv_enabled
    assert plain.content_head_dim == plain.head_dimension
    assert plain.decoupled_head_dim == plain.head_dimension
    assert plain.kv_cache_scalars_per_token_per_layer == 2 * plain.kv_dimension

    latent = _model(
        num_attention_heads=2,
        head_dimension=8,
        attention=AttentionConfig(latent_kv_enable=True, decoupled_head_dim=4, kv_lora_rank=6),
    )
    assert latent.content_head_dim == 4
    assert latent.decoupled_head_dim == 4
    assert latent.latent_kv_dimension == 10
    assert latent.kv_cache_scalars_per_token_per_layer == 10


def test_latent_kv_attention_parameter_count_matches_its_documented_terms() -> None:
    config = _model(
        num_attention_heads=2,
        head_dimension=8,
        attention_bias=True,
        attention=AttentionConfig(latent_kv_enable=True, decoupled_head_dim=4, kv_lora_rank=6),
    )
    width = config.num_attention_heads * config.head_dimension
    latent = config.latent_kv_dimension
    content = config.content_head_dim
    rank = config.attention.kv_lora_rank
    biases = (
        width
        + latent
        + config.num_attention_heads * (content + config.head_dimension)
        + config.hidden_size
    )
    assert config._attention_num_parameters == (
        2 * config.hidden_size * width
        + config.hidden_size * latent
        + rank * config.num_attention_heads * (content + config.head_dimension)
        + biases
        + 2 * config.hidden_size
        + config.head_dimension
        + rank
        + config.num_attention_heads
    )
    without_bias = _model(
        num_attention_heads=2,
        head_dimension=8,
        attention=AttentionConfig(latent_kv_enable=True, decoupled_head_dim=4, kv_lora_rank=6),
    )
    assert config._attention_num_parameters - without_bias._attention_num_parameters == biases


def test_tied_embeddings_are_counted_once_and_untied_twice() -> None:
    tied = _model(tie_embeddings=True)
    untied = _model(tie_embeddings=False)
    assert untied.num_parameters - tied.num_parameters == tied.vocab_size * tied.hidden_size


def test_output_gate_and_sparse_indexer_add_their_documented_parameters() -> None:
    base = _model(num_layers=1)
    gated = _model(num_layers=1, attention=AttentionConfig(output_gate=True))
    width = base.num_attention_heads * base.head_dimension
    assert gated.num_parameters - base.num_parameters == base.hidden_size * width + width

    sparse = _model(
        num_layers=1,
        recency=RecencyConfig(mode="none"),
        attention=AttentionConfig(sparse_enable=True, sparse_index_dim=8),
    )
    assert sparse.num_parameters - base.num_parameters == 2 * 8 * base.head_dimension


@pytest.mark.parametrize("dense_layers", [(), (0,)])
def test_mlp_bias_adds_biases_on_the_scheduled_feed_forward(dense_layers: tuple[int, ...]) -> None:
    base = _model(num_layers=1, mlp_bias=False, moe=MoEConfig(dense_layers=dense_layers))
    biased = _model(num_layers=1, mlp_bias=True, moe=MoEConfig(dense_layers=dense_layers))
    if dense_layers:
        expected = 2 * base.intermediate_size + base.hidden_size
    else:
        expected = base.moe.num_experts * (2 * base.intermediate_size + base.hidden_size)
    assert biased.num_parameters - base.num_parameters == expected


def _decoder_block_cost(config: ModelConfig) -> int:
    r"""
    The cost of one decoder block, read back from a homogeneous stack.

    ``num_parameters`` is the embedding table, the final norm, and the blocks, so
    a stack where every layer is identical gives the per-block cost without asking
    the code under test.
    """

    without_blocks = config.vocab_size * config.hidden_size + config.hidden_size
    assert (config.num_parameters - without_blocks) % config.num_layers == 0
    return (config.num_parameters - without_blocks) // config.num_layers


def test_state_space_layers_replace_the_whole_decoder_block() -> None:
    base = _model(num_layers=2, ssm_layer_step=0)
    hybrid = _model(num_layers=2, ssm_layer_step=2)
    heads, hidden, inner = base.num_attention_heads, base.hidden_size, base.ssm_inner_width
    block = hidden * (2 * inner + 3 * heads)
    block += inner * base.ssm_conv_width + inner
    block += heads * base.ssm_state_size + heads
    block += inner * hidden
    block += hidden + inner
    assert hybrid.ssm_num_parameters == block
    assert hybrid.num_parameters - base.num_parameters == block - _decoder_block_cost(base)


@pytest.mark.parametrize("depth", [1, 2])
def test_multi_token_prediction_heads_are_counted_per_depth(depth: int) -> None:
    base = _model(num_layers=4)
    with_heads = _model(num_layers=4, mtp_num_layers=depth)
    hidden = base.hidden_size
    block = _decoder_block_cost(base)
    expected = depth * (2 * hidden + 2 * hidden * hidden + block) + hidden
    assert with_heads.num_parameters - base.num_parameters == expected
    assert base._mtp_num_parameters == 0


def test_decode_flops_add_the_output_gate_and_the_sparse_indexer() -> None:
    base = _model(num_layers=1)
    width = base.num_attention_heads * base.head_dimension
    gated = _model(num_layers=1, attention=AttentionConfig(output_gate=True))
    assert (
        gated.decode_flops_per_token - base.decode_flops_per_token == 2 * base.hidden_size * width
    )
    sparse = _model(
        num_layers=1,
        recency=RecencyConfig(mode="none"),
        attention=AttentionConfig(sparse_enable=True, sparse_index_dim=8),
    )
    assert (
        sparse.decode_flops_per_token - base.decode_flops_per_token == 2 * base.head_dimension * 8
    )


def test_decode_flops_follow_the_feed_forward_schedule() -> None:
    dense = _model(num_layers=1, moe=MoEConfig(dense_layers=(0,)))
    assert dense.decode_flops_per_token == _softmax_attention_flops(dense) + 2 * 3 * (
        dense.hidden_size * dense.intermediate_size
    )
    moe = _model(num_layers=1, moe=MoEConfig(num_experts=2, decode_active_fraction=0.5))
    assert moe.decode_flops_per_token == (
        _softmax_attention_flops(moe)
        + 2 * moe.hidden_size * moe.moe.num_experts
        + 1 * _moe_expert_flops(moe)
    )


def test_decode_flops_skip_state_space_layers_entirely() -> None:
    config = _model(num_layers=2, ssm_layer_step=2)
    inner = config.ssm_inner_width
    state_space = 2 * config.hidden_size * (2 * inner + 3 * config.num_attention_heads)
    state_space += 2 * inner * config.hidden_size + 2 * config.num_attention_heads * (
        config.ssm_state_size
    )
    assert config.is_ssm_layer(0) and not config.is_ssm_layer(1)
    assert config.decode_flops_per_token == (
        state_space
        + _softmax_attention_flops(config)
        + 2 * config.hidden_size * config.moe.num_experts
        + 1 * _moe_expert_flops(config)
    )


def test_expert_choice_cost_follows_the_capacity_factor_not_the_sequence_length() -> None:
    topk = _model(num_layers=2, moe=MoEConfig(num_experts=4, decode_active_fraction=0.5))
    assert topk.decode_flops_per_token == 2 * (
        _softmax_attention_flops(topk)
        + 2 * topk.hidden_size * topk.moe.num_experts
        + 2 * _moe_expert_flops(topk)
    )

    for capacity_factor, active in ((2.6, 3), (0.4, 1)):
        choice = _model(
            num_layers=2,
            moe=MoEConfig(
                num_experts=4,
                decode_active_fraction=0.5,
                route_mode="expert_choice",
                expert_choice_capacity_factor=capacity_factor,
            ),
        )
        assert choice.decode_flops_per_token == 2 * (
            _softmax_attention_flops(choice)
            + 2 * choice.hidden_size * choice.moe.num_experts
            + active * _moe_expert_flops(choice)
        )


def test_latent_kv_replaces_the_kv_breadth_and_drops_the_read_lens() -> None:
    plain = _model(num_layers=1, head_dimension=8)
    latent = _model(
        num_layers=1,
        head_dimension=8,
        attention=AttentionConfig(latent_kv_enable=True, decoupled_head_dim=4, kv_lora_rank=6),
    )
    heads, head_dim, hidden = 2, 8, plain.hidden_size
    width, latent_width, content, rank = heads * head_dim, 10, 4, 6
    expected_latent_attention = 2 * (
        2 * hidden * width + hidden * latent_width + rank * heads * (content + head_dim)
    )
    per_layer = (
        expected_latent_attention + 2 * hidden * latent.moe.num_experts + _moe_expert_flops(latent)
    )
    assert latent.decode_flops_per_token == per_layer
    assert latent.decode_flops_per_token - plain.decode_flops_per_token == per_layer - (
        _softmax_attention_flops(plain)
        + 2 * hidden * plain.moe.num_experts
        + _moe_expert_flops(plain)
    )


def test_kv_cache_bytes_scale_with_the_quantization_width() -> None:
    config = _model(num_layers=2, num_attention_heads=2, head_dimension=4, shared_kv_heads=1)
    scalars = config.num_layers * config.kv_cache_scalars_per_token_per_layer
    assert scalars == 2 * 2 * 1 * 4
    assert config.kv_cache_bytes_per_token == config.kv_cache_bytes_per_token_for("fp16")
    assert config.kv_cache_bytes_per_token == scalars * 2
    assert config.kv_cache_bytes_per_token_for("int8") == scalars
    assert config.kv_cache_bytes_per_token_for("fp8") == scalars
    assert config.kv_cache_bytes_per_token_for("e4m3") == scalars
    assert config.kv_cache_bytes_per_token_for("FP4") == math.ceil(scalars * 0.5)
    assert config.kv_cache_bytes_per_token_for("e2m1") == math.ceil(scalars * 0.5)
    assert config.kv_cache_bytes_per_token_for("fp2") == math.ceil(scalars * 0.25)
    assert config.kv_cache_bytes_per_token_for("float32") == scalars * 4
    odd = _model(num_layers=1, num_attention_heads=1, head_dimension=2, shared_kv_heads=1)
    assert odd.kv_cache_bytes_per_token_for("fp4") == math.ceil(odd.num_layers * 4 * 0.5)


def test_kv_cache_rejects_an_unknown_quantization() -> None:
    with pytest.raises(ValueError, match="unsupported KV cache quantization"):
        _model().kv_cache_bytes_per_token_for("int3")


def test_context_kv_gib_is_bytes_times_length_over_the_unit_prefix() -> None:
    config = _model(num_layers=2, num_attention_heads=2, head_dimension=4, shared_kv_heads=1)
    length = 1024
    assert config.context_kv_gib(length) == config.kv_cache_bytes_per_token * length / (1024**3)
    gibibyte_of_context = config.context_kv_gib(1024**3)
    assert math.isclose(gibibyte_of_context, config.kv_cache_bytes_per_token, rel_tol=1e-9)
    with pytest.raises(ValueError, match="context_length must be positive"):
        config.context_kv_gib(0)
    with pytest.raises(ValueError, match="context_length must be positive"):
        config.context_kv_gib(-8)


def test_model_config_round_trip_rebuilds_the_nested_configs() -> None:
    config = nexusConfig(
        model=_model(
            num_layers=4,
            ssm_layer_step=2,
            mtp_num_layers=1,
            recency=RecencyConfig(mode="none"),
            attention=AttentionConfig(sparse_enable=True, sparse_topk_blocks=2),
            moe=MoEConfig(num_experts=4, moe_intermediate_size=8, expert_layer_step=2),
        )
    )
    raw = config.to_dict()
    raw["model"]["moe"]["num_experts"] = 99
    assert config.model.moe.num_experts == 4

    restored = nexusConfig.from_dict(config.to_dict())
    assert restored == config
    assert isinstance(restored.model.attention, AttentionConfig)
    assert isinstance(restored.model.moe, MoEConfig)
    assert restored.model.attention.sparse_topk_blocks == 2
    assert restored.model.moe.moe_intermediate_size == 8
    assert restored.model.moe.expert_layer_step == 2
    assert restored.model.recency.mode == "none"

    source = config.to_dict()
    nexusConfig.from_dict(source)
    assert "model" in source and "training" in source


def test_model_config_from_json_requires_a_mapping_root(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError, match="model config root must be a mapping"):
        ModelConfig.from_json(path)

    path.write_text(json.dumps(_model().to_dict()), encoding="utf-8")
    assert ModelConfig.from_json(path) == _model()


def test_load_config_requires_a_mapping_root(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="config root must be a mapping"):
        load_config(path)

    path.write_text("name: tiny\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_config(path)


@pytest.mark.parametrize(
    "field", ["seed", "batch_size", "gradient_accumulation_steps", "sequence_length"]
)
def test_training_rejects_non_integer_counts(field: str) -> None:
    with pytest.raises(TypeError, match=f"training {field} must be an integer"):
        TrainingConfig(**{field: 1.5})


def test_training_rejects_a_negative_weight_decay() -> None:
    with pytest.raises(ValueError, match="weight_decay must be non-negative"):
        TrainingConfig(weight_decay=-0.1)
    assert TrainingConfig(weight_decay=0.0).weight_decay == 0.0


def test_training_rejects_a_negative_warmup() -> None:
    with pytest.raises(ValueError, match="warmup_steps must be non-negative"):
        TrainingConfig(warmup_steps=-1)


def test_warmup_cannot_outlast_the_run() -> None:
    with pytest.raises(ValueError, match="warmup_steps cannot exceed max_steps"):
        TrainingConfig(warmup_steps=10, max_steps=9)
    with pytest.raises(ValueError, match="max_steps must be positive"):
        TrainingConfig(max_steps=0)
    assert TrainingConfig(warmup_steps=9, max_steps=9).warmup_steps == 9


def test_training_rejects_a_malformed_clip_grad_norm() -> None:
    with pytest.raises(ValueError, match="clip_grad_norm must be non-negative"):
        TrainingConfig(clip_grad_norm=-1.0)
    assert TrainingConfig(clip_grad_norm=0.0).clip_grad_norm == 0.0


def test_training_rejects_a_non_positive_adam_epsilon() -> None:
    with pytest.raises(ValueError, match="adam_eps must be positive and finite"):
        TrainingConfig(adam_eps=0.0)
    assert TrainingConfig(adam_eps=1e-6).adam_eps == 1e-6


@pytest.mark.parametrize("betas", [(0.0, 0.95), (1.0, 0.95), (0.9, 1.0), (0.9, -0.1)])
def test_training_rejects_adam_betas_outside_the_unit_interval(betas: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="adam_betas must be in"):
        TrainingConfig(adam_betas=betas)


def test_training_accepts_the_adam_beta_endpoints() -> None:
    assert TrainingConfig(adam_betas=(0.9, 0.0)).adam_betas == (0.9, 0.0)
    assert TrainingConfig(adam_betas=(0.999, 0.999)).adam_betas == (0.999, 0.999)


@pytest.mark.parametrize("precision", ["fp8", "int8", "bfloat", ""])
def test_training_rejects_an_unknown_mixed_precision(precision: str) -> None:
    with pytest.raises(ValueError, match="unsupported training mixed_precision"):
        TrainingConfig(mixed_precision=precision)


@pytest.mark.parametrize("precision", ["none", "fp32", "BF-16", "bfloat16", "amp"])
def test_training_accepts_the_supported_mixed_precisions(precision: str) -> None:
    config = TrainingConfig(mixed_precision=precision)
    assert config.mixed_precision == precision


def test_training_requires_a_non_empty_checkpoint_directory() -> None:
    with pytest.raises(ValueError, match="checkpoint_dir must not be empty"):
        TrainingConfig(checkpoint_dir="")


@pytest.mark.parametrize("field", ["log_every_steps", "eval_every_steps", "save_every_steps"])
def test_training_rejects_a_negative_log_interval(field: str) -> None:
    with pytest.raises(ValueError, match="log/eval/save intervals must be non-negative"):
        TrainingConfig(**{field: -1})
    assert getattr(TrainingConfig(**{field: 0}), field) == 0


def test_training_accepts_the_smallest_legal_run() -> None:
    config = TrainingConfig(
        sequence_length=2,
        warmup_steps=0,
        max_steps=1,
        log_every_steps=0,
        eval_every_steps=0,
        save_every_steps=0,
        num_workers=0,
        gradient_accumulation_steps=1,
        batch_size=1,
        max_batches_per_epoch=None,
    )
    assert config.max_steps == 1
    with pytest.raises(ValueError, match="sequence_length must be at least 2"):
        TrainingConfig(sequence_length=1)


@pytest.mark.parametrize(
    "name",
    ["prefix_cache_enable", "speculative_enable", "cpu_offload", "compile_model", "dequant_cache"],
)
def test_inference_rejects_non_boolean_flags(name: str) -> None:
    with pytest.raises(TypeError, match=f"inference {name} must be a boolean"):
        InferenceConfig(**{name: 1})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("max_batch_size", 0, "max_batch_size must be positive"),
        ("max_total_tokens", 0, "max_total_tokens must be positive"),
        ("max_total_tokens", -1, "max_total_tokens must be positive"),
        ("max_context_length", 0, "max_context_length must be positive"),
        ("max_context_length", -4, "max_context_length must be positive"),
        ("block_size", 0, "block_size must be positive"),
        ("chunked_prefill_tokens", 0, "chunked_prefill_tokens must be positive"),
        ("speculative_num_steps", 0, "speculative_num_steps must be positive"),
        ("quantization", "int2", "unsupported inference quantization"),
        ("tensor_parallel_size", 0, "parallel sizes must be positive"),
        ("pipeline_parallel_size", -1, "parallel sizes must be positive"),
        ("default_dtype", "fp8", "unsupported inference default_dtype"),
        ("max_new_tokens", -1, "max_new_tokens must be non-negative"),
        ("temperature", -0.1, "temperature must be finite and non-negative"),
        ("temperature", float("inf"), "temperature must be finite and non-negative"),
        ("top_p", 0.0, "top_p must be finite and in"),
        ("top_p", 1.5, "top_p must be finite and in"),
        ("top_p", float("nan"), "top_p must be finite and in"),
        ("compile_mode", "reduce-overhead-v2", "unsupported inference compile_mode"),
    ],
)
def test_inference_rejects_malformed_serving_settings(field: str, value: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        InferenceConfig(**{field: value})


def test_inference_rejects_an_invalid_cpu_threads_count() -> None:
    for value in (0, -1, True, 1.5, "4"):
        with pytest.raises((TypeError, ValueError)):
            InferenceConfig(cpu_threads=cast("int | None", value))
    assert InferenceConfig(cpu_threads=None).cpu_threads is None
    assert InferenceConfig(cpu_threads=1).cpu_threads == 1
    assert InferenceConfig(cpu_threads=16).cpu_threads == 16


def test_inference_accepts_boolean_dequant_cache() -> None:
    assert InferenceConfig().dequant_cache is True
    assert InferenceConfig(dequant_cache=False).dequant_cache is False


def test_inference_rejects_a_negative_prefix_cache_capacity() -> None:
    with pytest.raises(ValueError, match="prefix_cache_max_entries must be non-negative"):
        InferenceConfig(prefix_cache_max_entries=-1)
    assert InferenceConfig(prefix_cache_max_entries=0).prefix_cache_enable is True


def test_inference_rejects_a_negative_kv_tile_size_and_allows_zero() -> None:
    r"""``kv_tile_tokens`` allows 0 (turn off tile merging) but must block negatives."""

    with pytest.raises(ValueError, match="kv_tile_tokens must be non-negative"):
        InferenceConfig(kv_tile_tokens=-1)
    assert InferenceConfig(kv_tile_tokens=0).kv_tile_tokens == 0
    assert InferenceConfig().kv_tile_tokens == 2_048


def test_inference_accepts_the_boundary_serving_settings() -> None:
    config = InferenceConfig(
        max_batch_size=1,
        max_total_tokens=None,
        max_context_length=None,
        block_size=1,
        prefix_cache_max_entries=0,
        chunked_prefill_tokens=1,
        speculative_num_steps=1,
        quantization="int4",
        kv_cache_quantization="e2m1",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        default_dtype="float32",
        device=None,
        max_new_tokens=0,
        temperature=0.0,
        top_p=1.0,
        compile_mode="max-autotune",
    )
    assert (config.max_new_tokens, config.temperature, config.top_p) == (0, 0.0, 1.0)
    assert (config.max_total_tokens, config.max_context_length) == (None, None)
    assert InferenceConfig(max_total_tokens=1).max_total_tokens == 1


@pytest.mark.parametrize("num_embeddings", [0, -1, 8.0, True, "8"])
def test_embedding_rejects_a_non_positive_integer_vocabulary(num_embeddings: Any) -> None:
    with pytest.raises(ValueError, match="num_embeddings must be a positive integer"):
        TokenEmbedding(num_embeddings=num_embeddings, embedding_dim=4)


@pytest.mark.parametrize("embedding_dim", [0, -4, 4.0, False])
def test_embedding_rejects_a_non_positive_integer_width(embedding_dim: Any) -> None:
    with pytest.raises(ValueError, match="embedding_dim must be a positive integer"):
        TokenEmbedding(num_embeddings=8, embedding_dim=embedding_dim)


@pytest.mark.parametrize("dropout", [-0.1, 1.0, float("nan")])
def test_embedding_rejects_dropout_outside_the_unit_interval(dropout: float) -> None:
    with pytest.raises(ValueError, match="dropout must be in"):
        TokenEmbedding(num_embeddings=8, embedding_dim=4, dropout=dropout)


@pytest.mark.parametrize("initializer_range", [0.0, -0.02, float("nan")])
def test_embedding_rejects_a_malformed_initializer_range(initializer_range: float) -> None:
    with pytest.raises(ValueError, match="initializer_range must be positive and finite"):
        TokenEmbedding(num_embeddings=8, embedding_dim=4, initializer_range=initializer_range)


def test_embedding_reports_its_vocabulary_size_and_shape() -> None:
    embedding = TokenEmbedding(num_embeddings=12, embedding_dim=6)
    assert embedding.num_embeddings == 12
    assert tuple(embedding.weight.shape) == (12, 6)
    assert isinstance(embedding.weight, nn.Parameter)
    assert 0.005 < float(embedding.weight.detach().std()) < 0.05


def test_embedding_drops_units_only_while_training() -> None:
    torch.manual_seed(0)
    embedding = TokenEmbedding(num_embeddings=16, embedding_dim=8, dropout=0.5).train()
    ids = torch.tensor([0, 1, 2, 3])
    dropped = embedding(ids)
    assert dropped.shape == (4, 8)
    assert bool((dropped == 0.0).any()), "training-mode dropout must zero some entries"
    assert not bool((dropped == 0.0).all()), "training-mode dropout must not erase the batch"

    embedding.eval()
    reference = nn.functional.embedding(ids, embedding.weight)
    assert torch.equal(embedding(ids), reference)
    embedding.dropout.p = 0.0
    embedding.train()
    assert torch.equal(embedding(ids), reference)


def test_a_scaled_embedding_multiplies_at_the_tables_own_precision() -> None:
    r"""
    Gemma multiplies ``sqrt(hidden_size)`` after rounding to the table's dtype, not before.

    In bf16, sqrt(1152) = 33.9411 rounds to exactly 34.0; running the multiply in
    fp32 and rounding the result gives a bit-different tensor, and that discrepancy
    accumulates across all 26 layers instead of vanishing on its own. This is
    exactly where a Gemma port used to drift from the reference implementation
    with no test seeing it.
    """

    embedding = TokenEmbedding(num_embeddings=8, embedding_dim=1152, scale_embeddings=True)
    embedding.weight.data = torch.arange(8 * 1152, dtype=torch.float32).reshape(8, 1152) / 997.0
    ids = torch.tensor([0, 3, 7])
    raw = nn.functional.embedding(ids, embedding.weight)
    assert torch.equal(embedding(ids), raw * math.sqrt(1152))

    scaled = embedding.to(torch.bfloat16)
    assert float(torch.tensor(math.sqrt(1152)).bfloat16()) == 34.0
    assert torch.equal(scaled(ids), nn.functional.embedding(ids, scaled.weight) * 34.0)

    plain = TokenEmbedding(num_embeddings=8, embedding_dim=1152)
    plain.weight.data = scaled.weight.detach().clone()
    assert torch.equal(plain(ids), nn.functional.embedding(ids, plain.weight))

    with pytest.raises(ValueError, match="scale_embeddings must be a boolean"):
        TokenEmbedding(num_embeddings=8, embedding_dim=4, scale_embeddings="sqrt")


@pytest.mark.parametrize("new_num_embeddings", [1.5, "8", True])
def test_resize_rejects_a_non_integer_vocabulary_size(new_num_embeddings: Any) -> None:
    with pytest.raises(TypeError, match="new_num_embeddings must be an integer"):
        TokenEmbedding(num_embeddings=8, embedding_dim=4).resize(new_num_embeddings)


def test_resize_rejects_a_non_positive_vocabulary_size() -> None:
    with pytest.raises(ValueError, match="new_num_embeddings must be positive"):
        TokenEmbedding(num_embeddings=8, embedding_dim=4).resize(0)


def test_resize_keeps_the_existing_rows_and_draws_the_new_ones_from_the_table() -> None:
    torch.manual_seed(0)
    embedding = TokenEmbedding(num_embeddings=4, embedding_dim=8, initializer_range=0.05)
    original = embedding.weight.detach().clone()
    previous = embedding.weight
    embedding.resize(64)
    assert embedding.num_embeddings == 64
    assert tuple(embedding.weight.shape) == (64, 8)
    assert torch.equal(embedding.weight[:4].detach(), original)
    assert embedding.weight is not previous
    assert embedding.weight.requires_grad
    assert 0.02 < float(embedding.weight[4:].detach().std()) < 0.09


def test_resize_shrinking_truncates_the_table() -> None:
    torch.manual_seed(0)
    embedding = TokenEmbedding(num_embeddings=16, embedding_dim=4)
    original = embedding.weight.detach().clone()
    embedding.resize(8)
    assert embedding.num_embeddings == 8
    assert torch.equal(embedding.weight.detach(), original[:8])


def test_resize_without_initialization_repeats_the_last_row() -> None:
    torch.manual_seed(0)
    embedding = TokenEmbedding(num_embeddings=4, embedding_dim=8)
    original = embedding.weight.detach().clone()
    embedding.resize(8, initialize=False)
    assert torch.equal(embedding.weight[:4].detach(), original)
    assert torch.equal(
        embedding.weight[4:].detach(),
        original[-1].expand(4, 8),
    )


def test_resize_falls_back_to_the_initializer_when_the_old_table_has_no_spread() -> None:
    for filler in (0.0, float("nan")):
        torch.manual_seed(0)
        embedding = TokenEmbedding(num_embeddings=4, embedding_dim=8, initializer_range=0.05)
        with torch.no_grad():
            embedding.weight.fill_(filler)
        embedding.resize(64)
        new_rows = embedding.weight[4:].detach()
        assert bool(torch.isfinite(new_rows).all())
        assert 0.02 < float(new_rows.std()) < 0.09


def test_resize_reinitializes_the_whole_table_when_shrinking_then_growing() -> None:
    torch.manual_seed(0)
    embedding = TokenEmbedding(num_embeddings=64, embedding_dim=8, initializer_range=0.05)
    embedding.resize(2)
    embedding.resize(64)
    assert embedding.num_embeddings == 64
    assert 0.02 < float(embedding.weight[2:].detach().std()) < 0.09
