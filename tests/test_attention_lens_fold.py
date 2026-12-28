r"""
Tests the fused inference path: lens folding, mixing gates, and temperature.

``LensAttention._project`` has two computation routes for the same transform:

* the reference route runs each discrete operation (lens multiply, gate mix,
  temperature multiply) separately and is the training route, where autograd
  needs to see each op;
* the inference route folds all three into a single effective tensor, so
  decode returns one multiplication per layer.

The two routes must agree to float32 error. Also, the fused tensor cache must
expire when weights change, or the model scores with an old lens after a
checkpoint load.

"""

from __future__ import annotations

import pytest
import torch

from model.attention import LensAttention
from model.config import AttentionConfig, ModelConfig


def _attention(
    *,
    scoring: str = "angular",
    key_lens: bool = True,
    lens_rank: int | None = None,
    lens_gate: bool = False,
    seed: int = 0,
) -> LensAttention:
    torch.manual_seed(seed)
    config = ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=1,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=64,
        attention=AttentionConfig(
            scoring=scoring,
            key_lens=key_lens,
            lens_rank=lens_rank,
            lens_gate=lens_gate,
        ),
    )
    return LensAttention(config, 0).eval()


def _assert_paths_agree(attention: LensAttention, *, tokens: int = 5, seed: int = 1) -> None:
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn(2, tokens, 32, generator=generator)
    reference = attention._project(hidden)
    with torch.no_grad():
        folded = attention._project(hidden)
    for name, expected, actual in zip(("query", "key", "value"), reference, folded, strict=True):
        if expected is None or actual is None:
            assert expected is None and actual is None, name
            continue
        torch.testing.assert_close(
            actual.detach(),
            expected.detach(),
            rtol=0.0,
            atol=1e-5 * max(1.0, float(expected.detach().abs().max())),
        )


@pytest.mark.parametrize(
    ("scoring", "key_lens", "lens_rank", "lens_gate"),
    [
        ("angular", True, None, False),
        ("angular", True, None, True),
        ("angular", True, 4, False),
        ("angular", True, 4, True),
        ("angular", False, None, False),
        ("lens_dot", True, None, True),
        ("lens_dot", True, 4, True),
    ],
)
def test_folded_lens_matches_the_reference_path(
    scoring: str, key_lens: bool, lens_rank: int | None, lens_gate: bool
) -> None:
    r"""The two computation routes must match for every lens/gate/temperature combination."""

    attention = _attention(
        scoring=scoring, key_lens=key_lens, lens_rank=lens_rank, lens_gate=lens_gate
    )
    _assert_paths_agree(attention)
    with torch.no_grad():
        if attention.key_lens is not None:
            attention.key_lens.add_(torch.randn_like(attention.key_lens) * 0.2)
        if attention.lens_down is not None and attention.lens_up is not None:
            attention.lens_down.add_(torch.randn_like(attention.lens_down) * 0.2)
            attention.lens_up.add_(torch.randn_like(attention.lens_up) * 0.2)
        if attention.lens_gate is not None:
            attention.lens_gate.add_(torch.randn_like(attention.lens_gate) * 0.5)
        if attention.log_temperature is not None:
            attention.log_temperature.add_(torch.randn_like(attention.log_temperature) * 0.3)
    _assert_paths_agree(attention, seed=2)
    _assert_paths_agree(attention, tokens=1, seed=3)


def test_folded_lens_cache_is_invalidated_by_parameter_updates() -> None:
    r"""The cache must be rebuilt when weights change, or the model scores with an old lens."""

    attention = _attention(lens_gate=True)
    with torch.no_grad():
        assert attention.key_lens is not None
        attention.key_lens.add_(torch.randn_like(attention.key_lens) * 0.3)
    generator = torch.Generator().manual_seed(5)
    hidden = torch.randn(1, 1, 32, generator=generator)
    with torch.no_grad():
        before = attention._project(hidden)[0]
        first_cache = attention._lens_cache
    with torch.no_grad():
        assert attention.lens_gate is not None
        attention.lens_gate.add_(1.0)
    with torch.no_grad():
        after = attention._project(hidden)[0]
        second_cache = attention._lens_cache
    assert not torch.allclose(before, after)
    assert first_cache is not None and second_cache is not None
    assert first_cache[2][0] is not second_cache[2][0]


def test_folded_lens_cache_is_reused_between_calls() -> None:
    r"""Between two decode steps the weights do not change, so the fused tensor must be reused."""

    attention = _attention()
    with torch.no_grad():
        assert attention.key_lens is not None
        attention.key_lens.add_(torch.randn_like(attention.key_lens) * 0.1)
    with torch.no_grad():
        attention._project(torch.randn(1, 1, 32))
        first = attention._lens_cache
        attention._project(torch.randn(2, 7, 32))
        second = attention._lens_cache
    assert first is not None and second is not None
    assert first[2][0] is second[2][0]


def test_folded_lens_keeps_gradients_on_the_training_path() -> None:
    r"""The training path must still keep gradients on the lens and gate parameters."""

    attention = _attention(lens_gate=True)
    with torch.no_grad():
        assert attention.lens_gate is not None
        attention.lens_gate.fill_(1.0)
        assert attention.key_lens is not None
        attention.key_lens.add_(torch.randn_like(attention.key_lens) * 0.3)
    query = attention._project(torch.randn(1, 3, 32))[0]
    query.square().sum().backward()
    assert attention.key_lens is not None and attention.key_lens.grad is not None
    assert float(attention.key_lens.grad.abs().sum()) > 0.0
    assert attention.lens_gate.grad is not None
    assert float(attention.lens_gate.grad.abs().sum()) > 0.0


def test_folded_lens_skips_zeroed_low_rank_factors() -> None:
    r"""After ``fold_q_lens`` zeroes ``lens_up``, inference skips both low-rank matmuls."""

    attention = _attention(scoring="lens_dot", key_lens=True, lens_rank=4, lens_gate=True)
    with torch.no_grad():
        assert attention.lens_up is not None
        attention.lens_up.normal_(0.0, 0.2)
    assert attention.fold_q_lens() is True
    with torch.no_grad():
        folded, folded_up, base_scale = attention._folded_lens(torch.float32, torch.device("cpu"))
    assert folded is None and folded_up is None and base_scale is None


def test_folded_lens_half_precision_matches_float32_cast() -> None:
    r"""Fused tensor math runs in float32 before casting to the requested dtype."""

    attention = _attention(scoring="angular", key_lens=True, lens_gate=True)
    with torch.no_grad():
        assert attention.key_lens is not None and attention.lens_gate is not None
        assert attention.log_temperature is not None
        attention.key_lens.add_(torch.randn_like(attention.key_lens) * 0.25)
        attention.lens_gate.fill_(0.7)
        attention.log_temperature.fill_(1.5)
        folded_f32 = attention._build_folded_lens(torch.float32, torch.device("cpu"))[0]
        folded_f16 = attention._build_folded_lens(torch.float16, torch.device("cpu"))[0]
    assert folded_f32 is not None and folded_f16 is not None
    torch.testing.assert_close(folded_f16, folded_f32.half(), rtol=0.0, atol=1e-3)


def test_lens_ortho_coef_adds_penalty_and_gradients() -> None:
    r"""``lens_ortho_coef > 0`` must penalize non-orthogonal lenses in ``aux_loss``."""

    from model.core.model import nexusForCausalLM

    def make_model(scoring: str, lens_rank: int | None) -> nexusForCausalLM:
        config = ModelConfig(
            vocab_size=64,
            hidden_size=32,
            num_layers=1,
            num_attention_heads=4,
            shared_kv_heads=2,
            head_dimension=8,
            intermediate_size=64,
            max_context_length=32,
            attention=AttentionConfig(
                scoring=scoring,
                key_lens=True,
                lens_rank=lens_rank,
                lens_ortho_coef=0.1,
            ),
        )
        return nexusForCausalLM(config)

    ids = torch.randint(0, 64, (2, 6))
    full_model = make_model("lens_dot", None)
    out_init = full_model(input_ids=ids, labels=ids)
    assert out_init.aux_loss is not None
    assert float(out_init.aux_loss.detach()) == pytest.approx(0.0, abs=1e-6)

    inner = full_model.transformer.layers[0].attention.attention
    with torch.no_grad():
        inner.key_lens.add_(torch.randn_like(inner.key_lens) * 0.2)
    out_full = full_model(input_ids=ids, labels=ids)
    assert out_full.aux_loss is not None and float(out_full.aux_loss.detach()) > 0.0
    out_full.aux_loss.backward()
    assert inner.key_lens.grad is not None and float(inner.key_lens.grad.abs().sum()) > 0.0

    low_model = make_model("angular", 4)
    low_inner = low_model.transformer.layers[0].attention.attention
    with torch.no_grad():
        low_inner.lens_up.normal_(0.0, 0.2)
    out_low = low_model(input_ids=ids, labels=ids)
    assert out_low.aux_loss is not None and float(out_low.aux_loss.detach()) > 0.0
    out_low.aux_loss.backward()
    assert low_inner.lens_down.grad is not None
    assert float(low_inner.lens_down.grad.abs().sum()) > 0.0
    assert low_inner.lens_up.grad is not None and float(low_inner.lens_up.grad.abs().sum()) > 0.0


def test_freeze_for_surgery_tuning_skips_unused_log_temperature_in_lens_dot() -> None:
    r"""``log_temperature`` is unused in ``lens_dot`` and stays frozen there."""

    from model.core.model import nexusForCausalLM

    def make_model(scoring: str) -> nexusForCausalLM:
        return nexusForCausalLM(
            ModelConfig(
                vocab_size=64,
                hidden_size=32,
                num_layers=1,
                num_attention_heads=4,
                shared_kv_heads=2,
                head_dimension=8,
                intermediate_size=64,
                max_context_length=32,
                attention=AttentionConfig(scoring=scoring, key_lens=True, lens_gate=True),
            )
        )

    lens_dot = make_model("lens_dot")
    lens_dot.freeze_for_surgery_tuning(mode="lens")
    assert not lens_dot.transformer.layers[0].attention.attention.log_temperature.requires_grad

    angular = make_model("angular")
    angular.freeze_for_surgery_tuning(mode="lens")
    assert angular.transformer.layers[0].attention.attention.log_temperature.requires_grad
