r"""
Tests for the attention lens compression mechanism (low-rank lens compression).

The compressed version represents each head's lens by a residual form
``A_h = I + B_h @ C_h`` with ``B_h`` (head_dimension, r) and ``C_h``
(r, head_dimension), ``r = lens_rank``. ``C_h`` initializes to 0, so ``A_h = I``:
the initial behavior is identical to the full lens. The test suite pins four
invariants: (1) equivalence at step 0 with the full version, (2) correct shapes
and ``effective_key_lens``, (3) ``num_parameters`` matches the real parameter
count, (4) gradients flow to both factors once ``C_h`` is nonzero, plus (5)
config validation and (6) ``lens_rank`` round-trip.
"""

from __future__ import annotations

from typing import cast

import pytest
import torch

from model.attention import LensAttention
from model.config import AttentionConfig, ModelConfig
from model.core.model import nexusForCausalLM


def _config(lens_rank: int | None, *, lens_gate: bool = False) -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=64,
        attention=AttentionConfig(key_lens=True, lens_gate=lens_gate, lens_rank=lens_rank),
    )


def _inner_attention(model: nexusForCausalLM, layer: int = 0) -> LensAttention:
    block = model.transformer.layers[layer]
    inner = block.attention
    return cast(LensAttention, getattr(inner, "attention", inner))


def test_low_rank_lens_matches_full_at_init() -> None:
    torch.manual_seed(0)
    full_cfg = _config(None)
    full_model = nexusForCausalLM(full_cfg).eval()

    torch.manual_seed(0)
    low_cfg = _config(4)
    low_model = nexusForCausalLM(low_cfg).eval()
    low_model.load_state_dict(full_model.state_dict(), strict=False)

    full_inner = _inner_attention(full_model)
    low_inner = _inner_attention(low_model)
    assert full_inner.key_lens is not None
    assert low_inner.key_lens is None
    assert low_inner.lens_down is not None and low_inner.lens_up is not None
    assert torch.allclose(
        low_inner.effective_key_lens(),
        torch.eye(low_cfg.head_dimension).expand(low_cfg.num_attention_heads, -1, -1),
        atol=1e-6,
    )

    ids = torch.randint(0, low_cfg.vocab_size, (2, 6))
    with torch.no_grad():
        logits_full = full_model(ids).logits
        logits_low = low_model(ids).logits
    assert torch.allclose(logits_full, logits_low, atol=1e-5)


def test_low_rank_lens_shapes_and_effective() -> None:
    cfg = _config(3)
    inner = _inner_attention(nexusForCausalLM(cfg))
    assert inner.key_lens is None
    down = cast(torch.Tensor, inner.lens_down)
    up = cast(torch.Tensor, inner.lens_up)
    assert down.shape == (cfg.num_attention_heads, cfg.head_dimension, 3)
    assert up.shape == (cfg.num_attention_heads, 3, cfg.head_dimension)
    eff = inner.effective_key_lens()
    assert eff is not None
    assert eff.shape == (cfg.num_attention_heads, cfg.head_dimension, cfg.head_dimension)
    assert torch.allclose(
        eff, torch.eye(cfg.head_dimension).expand(cfg.num_attention_heads, -1, -1), atol=1e-6
    )

    with torch.no_grad():
        up.normal_(0.0, 0.1)
    expected = torch.eye(cfg.head_dimension) + down @ up
    assert torch.allclose(inner.effective_key_lens(), expected, atol=1e-6)


def test_low_rank_lens_perturbed_matches_full() -> None:
    cfg = _config(4)
    torch.manual_seed(1)
    low = LensAttention(cfg, 0).eval()
    with torch.no_grad():
        low.lens_up.normal_(0.0, 0.1)

    full = LensAttention(_config(None), 0).eval()
    full.load_state_dict(low.state_dict(), strict=False)
    effective = low.effective_key_lens()
    assert effective is not None
    with torch.no_grad():
        full.key_lens = torch.nn.Parameter(effective.clone())
        full.lens_down = None
        full.lens_up = None

    hidden = torch.randn(2, 5, cfg.hidden_size)
    q_low, k_low, v_low = low._project(hidden)
    q_full, k_full, v_full = full._project(hidden)
    assert torch.allclose(q_low, q_full, atol=1e-5)
    assert torch.allclose(k_low, k_full)
    assert torch.allclose(v_low, v_full)


def test_low_rank_lens_gradients_reach_both_factors() -> None:
    cfg = _config(4)
    inner = LensAttention(cfg, 0)
    hidden = torch.randn(2, 5, cfg.hidden_size)

    q0, _, _ = inner._project(hidden)
    q0.pow(2).sum().backward()
    up_grad0 = inner.lens_up.grad
    down_grad0 = inner.lens_down.grad
    assert up_grad0 is not None and up_grad0.abs().sum() > 0
    assert down_grad0 is not None and down_grad0.abs().sum() == 0
    inner.zero_grad()

    with torch.no_grad():
        inner.lens_up.normal_(0.0, 0.1)
    q1, _, _ = inner._project(hidden)
    q1.pow(2).sum().backward()
    assert inner.lens_down.grad is not None and inner.lens_down.grad.abs().sum() > 0
    assert inner.lens_up.grad is not None and inner.lens_up.grad.abs().sum() > 0


def test_low_rank_lens_parameter_count_matches_config() -> None:
    def count(rank: int | None) -> int:
        cfg = _config(rank)
        model = nexusForCausalLM(cfg)
        assert model.parameter_count() == cfg.num_parameters
        return cfg.num_parameters

    full = count(None)
    assert count(1) < full
    assert count(2) < full
    assert count(4) == full


def test_low_rank_lens_with_gate_still_matches_full_at_init() -> None:
    torch.manual_seed(2)
    full = nexusForCausalLM(_config(None, lens_gate=True)).eval()
    low = nexusForCausalLM(_config(4, lens_gate=True)).eval()
    low.load_state_dict(full.state_dict(), strict=False)

    ids = torch.randint(0, 64, (2, 6))
    with torch.no_grad():
        assert torch.allclose(full(ids).logits, low(ids).logits, atol=1e-5)


def test_lens_rank_round_trip_dict() -> None:
    cfg = _config(5)
    assert cfg.attention.lens_rank == 5
    restored = ModelConfig.from_dict(cfg.to_dict())
    assert restored.attention.lens_rank == 5
    assert restored == cfg

    cfg_none = _config(None)
    assert cfg_none.attention.lens_rank is None
    assert ModelConfig.from_dict(cfg_none.to_dict()).attention.lens_rank is None


def test_lens_rank_validation_errors() -> None:
    with pytest.raises(ValueError, match="lens_rank must be an integer"):
        AttentionConfig(key_lens=True, lens_rank=True)
    with pytest.raises(ValueError, match="lens_rank must be positive"):
        AttentionConfig(key_lens=True, lens_rank=0)
    with pytest.raises(ValueError, match="lens_rank must be positive"):
        AttentionConfig(key_lens=True, lens_rank=-2)
    with pytest.raises(ValueError, match="lens_rank requires key_lens"):
        AttentionConfig(key_lens=False, lens_rank=2)
    with pytest.raises(ValueError, match="lens_rank requires a lens-based scoring"):
        AttentionConfig(
            key_lens=True,
            lens_rank=2,
            scoring="dot_product",
        )
    with pytest.raises(ValueError, match="must be smaller than head_dimension"):
        _config(8)
    with pytest.raises(ValueError, match="must be smaller than head_dimension"):
        _config(16)


def test_decode_flops_reflects_low_rank_lens() -> None:
    full_cfg = _config(None)
    r2_cfg = _config(2)
    r4_cfg = _config(4)
    per_layer_diff = full_cfg.num_attention_heads * (
        2 * full_cfg.head_dimension**2 - 4 * full_cfg.head_dimension * 2
    )
    assert full_cfg.decode_flops_per_token - r2_cfg.decode_flops_per_token == (
        full_cfg.num_layers * per_layer_diff
    )
    assert r4_cfg.decode_flops_per_token == full_cfg.decode_flops_per_token
