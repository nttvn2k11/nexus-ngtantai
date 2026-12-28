"""Regression tests for the RAM-bound CPU inference optimisations."""

from __future__ import annotations

import torch

from model.config import AttentionConfig, CEDConfig, ModelConfig, MoEConfig
from model.core.model import nexusForCausalLM
from model.moe.moe import Expert


def _tiny_ced_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=4,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=16,
        attention=AttentionConfig(
            sliding_window=4,
            layer_window_pattern="local,full,local,full",
            layer_position_pattern="rope,rope,rope,rope",
        ),
        ced=CEDConfig(enabled=True, encoder_layers=2),
        moe=MoEConfig(num_experts=2, num_experts_per_tok=2, dense_layers=(0,)),
    )


def test_large_expert_does_not_duplicate_gate_up_weights() -> None:
    """A 23 MiB fused copy per expert would add ~2.7 GiB across 30 MoE layers."""

    with torch.device("meta"):
        expert = Expert(2560, 2338)

    with torch.inference_mode():
        expert(torch.randn(1, 2560, device="meta"))

    assert expert._fused_gate_up is None

    assert expert._fused_key is None


def test_small_expert_still_uses_fused_cache() -> None:
    expert = Expert(16, 32)

    with torch.inference_mode():
        expert(torch.randn(2, 16))

    assert expert._fused_gate_up is not None


def test_ced_global_query_only_projection_matches_full_query() -> None:
    torch.manual_seed(0)

    model = nexusForCausalLM(_tiny_ced_config()).eval()

    layer = model.transformer.layers[3].attention.attention  # type: ignore[union-attr]

    hidden = torch.randn(2, 5, 16)

    with torch.inference_mode():
        query, key, value = layer._project(hidden)

        query_only, no_key, no_value = layer._project(hidden, query_only=True)

    assert no_key is None

    assert no_value is None

    assert key is not None and value is not None

    assert torch.allclose(query, query_only, atol=0.0, rtol=0.0)


def test_ced_global_query_only_still_routes_logits_through_encoder_kv() -> None:
    torch.manual_seed(0)

    model = nexusForCausalLM(_tiny_ced_config()).eval()

    ids = torch.tensor([[1, 2, 3, 4, 5]])

    with torch.inference_mode():
        baseline = model(input_ids=ids).logits

    layer = model.transformer.layers[3].attention.attention  # type: ignore[union-attr]

    with torch.inference_mode():
        layer.qkv_proj.weight[16:].zero_()

        if layer.qkv_proj.bias is not None:
            layer.qkv_proj.bias[16:].zero_()

        after = model(input_ids=ids).logits

    assert torch.allclose(baseline, after, atol=1e-6)
