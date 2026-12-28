from __future__ import annotations

from typing import Any

import torch

import model.attention.core_kernels as core_kernels
from model.attention import build_attention
from model.config import AttentionConfig, ModelConfig, RecencyConfig
from model.core.model import nexusForCausalLM


def _recency_attention() -> torch.nn.Module:
    return build_attention(
        ModelConfig(
            vocab_size=32,
            hidden_size=32,
            num_layers=1,
            num_attention_heads=4,
            shared_kv_heads=2,
            head_dimension=8,
            intermediate_size=32,
            max_context_length=1024,
            attention=AttentionConfig(),
            recency=RecencyConfig(mode="log_distance"),
        )
    )


def _tiny_model() -> nexusForCausalLM:
    torch.manual_seed(0)
    return nexusForCausalLM(
        ModelConfig(
            vocab_size=128,
            hidden_size=64,
            num_layers=2,
            num_attention_heads=4,
            shared_kv_heads=2,
            head_dimension=16,
            intermediate_size=128,
            max_context_length=512,
            embedding_dropout=0.0,
            residual_dropout=0.0,
            recency=RecencyConfig(mode="log_distance"),
        )
    ).eval()


def test_single_query_recency_matches_the_tiled_path() -> None:
    layer = _recency_attention()
    layer.eval()
    query = torch.randn(1, 4, 1, 8)
    key = torch.randn(1, 2, 64, 8)
    value = torch.randn(1, 2, 64, 8)
    scale = layer._attention_scale(query)
    with torch.no_grad():
        fast = layer._biased_attention(query, key, value, None, 0.0, scale, 0, False, None)
        tiled = layer._biased_attention_tiled(query, key, value, None, 0.0, scale, 0, False, None)
    torch.testing.assert_close(fast, tiled, rtol=0.0, atol=1e-6)


def test_single_query_recency_with_a_key_offset_matches_the_tiled_path() -> None:
    layer = _recency_attention()
    layer.eval()
    query = torch.randn(2, 4, 1, 8)
    key = torch.randn(2, 2, 37, 8)
    value = torch.randn(2, 2, 37, 8)
    scale = layer._attention_scale(query)
    with torch.no_grad():
        fast = layer._biased_attention(query, key, value, None, 0.0, scale, 5, False, None)
        tiled = layer._biased_attention_tiled(query, key, value, None, 0.0, scale, 5, False, None)
    torch.testing.assert_close(fast, tiled, rtol=0.0, atol=1e-6)


def test_single_query_with_explicit_last_position_matches_the_tiled_path() -> None:
    layer = _recency_attention()
    layer.eval()
    query = torch.randn(2, 4, 1, 8)
    key = torch.randn(2, 2, 37, 8)
    value = torch.randn(2, 2, 37, 8)
    positions = torch.full((2, 1), 36, dtype=torch.long)
    scale = layer._attention_scale(query)
    with torch.no_grad():
        fast = layer._biased_attention(query, key, value, None, 0.0, scale, 0, False, positions)
        tiled = layer._biased_attention_tiled(
            query, key, value, None, 0.0, scale, 0, False, positions
        )
    torch.testing.assert_close(fast, tiled, rtol=0.0, atol=1e-6)


def test_single_query_with_one_dimensional_positions_matches_the_tiled_path() -> None:
    layer = _recency_attention()
    layer.eval()
    query = torch.randn(3, 4, 1, 8)
    key = torch.randn(3, 2, 23, 8)
    value = torch.randn(3, 2, 23, 8)
    positions = torch.full((1,), 22, dtype=torch.long)
    scale = layer._attention_scale(query)
    with torch.no_grad():
        fast = layer._biased_attention(query, key, value, None, 0.0, scale, 0, False, positions)
        tiled = layer._biased_attention_tiled(
            query, key, value, None, 0.0, scale, 0, False, positions
        )
    torch.testing.assert_close(fast, tiled, rtol=0.0, atol=1e-6)


def test_multi_query_still_uses_the_tiled_path() -> None:
    layer = _recency_attention()
    layer.eval()
    query = torch.randn(1, 4, 7, 8)
    key = torch.randn(1, 2, 7, 8)
    value = torch.randn(1, 2, 7, 8)
    scale = layer._attention_scale(query)
    with torch.no_grad():
        dispatched = layer._biased_attention(query, key, value, None, 0.0, scale, 0, False, None)
        tiled = layer._biased_attention_tiled(query, key, value, None, 0.0, scale, 0, False, None)
    torch.testing.assert_close(dispatched, tiled, rtol=0.0, atol=0.0)


def test_decode_matches_a_tiled_reference(monkeypatch: Any) -> None:
    model = _tiny_model()
    prompt = torch.randint(0, 128, (2, 40))
    step = torch.randint(0, 128, (2, 1))
    with torch.inference_mode():
        reference = model(prompt, use_cache=True)
        past = reference.past_key_values
        fast = model(step, past_key_values=past, use_cache=True, logits_to_keep=1).logits

        def tiled_only(self: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
            return self._biased_attention_tiled(*args, **kwargs)

        monkeypatch.setattr(
            core_kernels._AttentionKernelsMixin,
            "_biased_attention",
            tiled_only,
        )
        expected = model(step, past_key_values=past, use_cache=True, logits_to_keep=1).logits

    torch.testing.assert_close(fast, expected, rtol=1e-5, atol=1e-6)
