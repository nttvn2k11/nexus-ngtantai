from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, cast

import pytest
import torch
from torch import nn

from inference.kv_cache import PagedKVCache
from model.attention import LensAttention, PagedAttentionUnsupported
from model.config import AttentionConfig, ModelConfig, MoEConfig, RecencyConfig
from model.core.model import nexusForCausalLM
from model.layers import DecoderLayer
from model.moe.moe import MoEMLP
from model.recency import RecencyPrior


def _first_layer_qkv_weight(model: nexusForCausalLM) -> torch.Tensor:
    layer = cast(DecoderLayer, model.transformer.layers[0])
    attention = cast(LensAttention, layer.attention.attention)
    return attention.qkv_proj.weight


def _tiny_config(max_context_length: int = 128) -> ModelConfig:
    return ModelConfig(
        vocab_size=128,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=max_context_length,
        embedding_dropout=0.0,
        residual_dropout=0.0,
        moe=MoEConfig(num_experts=8),
    )


def test_moe_routing_handles_expert_dtype_mismatch() -> None:
    mlp = MoEMLP(8, 16, 2, encode_active_fraction=1.0, decode_active_fraction=1.0)
    mlp.experts.to(torch.bfloat16)
    output = mlp(torch.randn(3, 4, 8), is_prefill=True)
    assert output.shape == (3, 4, 8)
    assert output.dtype == torch.float32


def test_rms_norm_preserves_the_activation_dtype() -> None:
    r"""
    Half-precision activations must not be returned as fp32.

    The fallback path multiplies by an fp32 master weight, so the cast hands the
    next layer an fp32 tensor and a dead bf16/fp16 stack inside ``nn.Linear``
    immediately afterward due to the dtype mismatch.
    """

    from model.normalization import RMSNorm

    norm = RMSNorm(8)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    activation = torch.randn(2, 3, 8)
    reference = norm(activation)

    for dtype in (torch.bfloat16, torch.float16):
        assert norm(activation.to(dtype)).dtype == dtype

    projection = nn.Linear(8, 8).to(torch.bfloat16)
    assert projection(norm(activation.bfloat16())).dtype == torch.bfloat16

    for dtype in (torch.bfloat16, torch.float16):
        fallback = norm(activation.to(dtype)).float()
        assert torch.allclose(fallback, reference, rtol=5e-2, atol=5e-2)


def test_the_norm_offset_variant_is_the_same_norm_at_a_gain_of_one() -> None:
    r"""
    ``(1 + w)·x̂`` with ``w = 0`` must equal ``1·x̂`` from plain RMSNorm.

    Gemma stores the normalization gain around 1 rather than exactly 1, and the
    checkpoint stores it in bf16. Folding ``1 + w`` into a bf16 tensor at port time
    would round to steps of ~0.0078 around 1.0, wiping out information the norm
    carries. The two forms can only be separated by arithmetic, so this test pins
    both the init and the values.
    """

    from model.normalization import RMSNorm, RMSNormOffset, residual_norm, rms_norm_module

    offset = RMSNormOffset(8)
    assert torch.count_nonzero(offset.weight) == 0

    plain = RMSNorm(8)
    with torch.no_grad():
        plain.weight.fill_(1.0)
    activation = torch.randn(2, 3, 8)
    with torch.no_grad():
        assert torch.equal(offset(activation), plain(activation))

        offset.weight.uniform_(-0.4, 0.4)
        plain.weight.copy_(1.0 + offset.weight)
        assert torch.allclose(offset(activation), plain(activation), atol=1e-6)

    assert isinstance(residual_norm("plain", 8, 1e-6, offset=True), RMSNormOffset)
    assert isinstance(rms_norm_module(8, 1e-6, offset=True), RMSNormOffset)
    assert not isinstance(residual_norm("plain", 8, 1e-6), RMSNormOffset)
    with pytest.raises(ValueError, match="only defined for norm_style 'plain'"):
        residual_norm("layer", 8, 1e-6, offset=True)


def test_a_scaled_embedding_reaches_the_stack_without_a_new_tensor() -> None:
    r"""
    ``scaled_embeddings`` must reach ``TokenEmbedding`` and not become a parameter.

    Scaling the factor into the embedding table at port time sounds much neater,
    but that table is also the output head for logits when ``tie_embeddings`` --
    multiplying by it multiplies exactly the thing it is meant to fix. So the factor
    must be an attribute of the stack, and since it has no tensor of its own, the
    ``state_dict`` of two stacks differs by exactly one scalar.
    """

    plain_config = _tiny_config()
    scaled_config = replace(plain_config, scaled_embeddings=True)
    plain = nexusForCausalLM(plain_config)
    scaled = nexusForCausalLM(scaled_config)

    assert plain.embed_tokens.embedding_scale is None
    assert scaled.embed_tokens.embedding_scale == math.sqrt(scaled_config.hidden_size)
    assert set(scaled.state_dict()) == set(plain.state_dict())
    assert scaled_config.to_dict()["scaled_embeddings"] is True
    assert plain_config.to_dict()["scaled_embeddings"] is False

    with pytest.raises(ValueError, match="scaled_embeddings must be a boolean"):
        replace(plain_config, scaled_embeddings=1.0)


def test_manual_attention_fallback_honors_flash_setting() -> None:
    config = replace(_tiny_config(), attention=AttentionConfig(use_flash_attention=False))
    model = nexusForCausalLM(config)
    model.eval()
    output = model(torch.randint(0, 128, (1, 4)))
    assert output.logits.shape == (1, 4, 128)
    assert torch.isfinite(output.logits).all()


def test_linear_attention_rejects_sliding_window() -> None:
    r"""
    Linear attention cannot honor a sliding window, so this combination must fail loudly.

    Running it anyway would silently perform unconstrained attention, and that is how
    ``phase2-long-context.yaml`` once read a model with a window it did not have.
    """

    with pytest.raises(ValueError, match="does not implement use_sliding_window"):
        AttentionConfig(attention_type="linear", use_sliding_window=True, sliding_window=4)
    AttentionConfig(attention_type="linear", use_sliding_window=False)
    AttentionConfig(attention_type="softmax", use_sliding_window=True, sliding_window=4)


def test_segment_ids_isolate_packed_documents() -> None:
    model = nexusForCausalLM(_tiny_config())
    model.eval()
    first = model(
        input_ids=torch.tensor([[1, 2, 3, 4, 5, 6]]),
        attention_mask=torch.ones(1, 6, dtype=torch.long),
        segment_ids=torch.tensor([[0, 0, 0, 1, 1, 1]]),
        position_ids=torch.tensor([[0, 1, 2, 0, 1, 2]]),
    )
    second = model(
        input_ids=torch.tensor([[9, 8, 7, 4, 5, 6]]),
        attention_mask=torch.ones(1, 6, dtype=torch.long),
        segment_ids=torch.tensor([[0, 0, 0, 1, 1, 1]]),
        position_ids=torch.tensor([[0, 1, 2, 0, 1, 2]]),
    )
    assert torch.allclose(first.logits[:, 3:], second.logits[:, 3:], atol=1e-5)


def test_model_forward_cache_and_generation() -> None:
    model = nexusForCausalLM(_tiny_config())
    input_ids = torch.randint(0, 128, (2, 7))
    output = model(input_ids, use_cache=True)
    assert output.logits.shape == (2, 7, 128)
    assert len(output.past_key_values) == 2
    assert output.past_key_values[0][0].shape == (2, 2, 7, 8)
    generated = model.generate(input_ids[:1], max_new_tokens=3, temperature=0.0)
    assert generated.shape == (1, 10)


@pytest.mark.parametrize(
    "input_ids",
    [
        torch.tensor([1, 2]),
        torch.empty((0, 2), dtype=torch.long),
        torch.empty((2, 0), dtype=torch.long),
        torch.tensor([[1, 2]], dtype=torch.int32),
        torch.tensor([[128]]),
    ],
)
def test_generate_rejects_invalid_inputs(input_ids: torch.Tensor) -> None:
    model = nexusForCausalLM(_tiny_config())
    with pytest.raises((TypeError, ValueError)):
        model.generate(input_ids)


def test_generate_rejects_invalid_budget_sampling_and_stop_token() -> None:
    model = nexusForCausalLM(_tiny_config())
    prompt = torch.tensor([[1, 2]])
    invalid_arguments: list[dict[str, Any]] = [
        {"max_new_tokens": -1},
        {"max_new_tokens": 1.5},
        {"temperature": -0.1},
        {"temperature": float("nan")},
        {"top_p": 0.0},
        {"top_p": 1.1},
        {"top_p": float("nan")},
        {"pad_token_id": -1},
        {"pad_token_id": 128},
    ]
    for arguments in invalid_arguments:
        with pytest.raises((TypeError, ValueError)):
            model.generate(prompt, **arguments)


def test_generate_enforces_max_context_length() -> None:
    model = nexusForCausalLM(_tiny_config(max_context_length=8))
    with pytest.raises(ValueError, match="prompt length exceeds"):
        model.generate(torch.arange(9).unsqueeze(0), max_new_tokens=0)
    with pytest.raises(ValueError, match="plus max_new_tokens exceeds"):
        model.generate(torch.arange(6).unsqueeze(0), max_new_tokens=3)
    generated = model.generate(torch.arange(4).unsqueeze(0), max_new_tokens=4, temperature=0.0)
    assert generated.shape == (1, 8)


def test_generate_zero_budget_returns_prompt() -> None:
    model = nexusForCausalLM(_tiny_config())
    prompt = torch.tensor([[1, 2, 3]])
    assert model.generate(prompt, max_new_tokens=0).equal(prompt)


def test_default_forward_uses_transformer_hidden_states() -> None:
    model = nexusForCausalLM(_tiny_config())
    input_ids = torch.randint(0, 128, (1, 5))
    output = model(input_ids)
    kept = model(input_ids, logits_to_keep=input_ids.size(1))
    torch.testing.assert_close(output.logits, kept.logits)

    model.train()
    loss = model(input_ids, labels=input_ids).loss
    assert loss is not None
    loss.backward()
    assert _first_layer_qkv_weight(model).grad is not None


def test_logits_to_keep_keeps_labels_loss_aligned() -> None:
    model = nexusForCausalLM(_tiny_config())
    input_ids = torch.randint(0, 128, (1, 7))
    output = model(input_ids, labels=input_ids, logits_to_keep=2)
    assert output.logits.shape[1] == 2
    assert output.loss is not None and torch.isfinite(output.loss)


def test_loss_only_avoids_materializing_full_logits() -> None:
    model = nexusForCausalLM(_tiny_config())
    input_ids = torch.randint(0, 128, (2, 7))
    output = model(input_ids, labels=input_ids, return_logits=False)
    assert output.logits.shape == (2, 0, 128)
    assert output.loss is not None and torch.isfinite(output.loss)


def test_forward_rejects_fully_masked_labels() -> None:
    model = nexusForCausalLM(_tiny_config())
    input_ids = torch.tensor([[1, 2, 3]])

    with pytest.raises(ValueError, match="no supervised tokens"):
        model(input_ids, labels=torch.full_like(input_ids, -100))


def test_parameter_formula_matches_module() -> None:
    config = _tiny_config()
    model = nexusForCausalLM(config)
    assert model.parameter_count() == config.num_parameters


def test_independent_head_dimension_forward_and_parameter_count() -> None:
    config = ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=1,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=6,
        intermediate_size=64,
        max_context_length=64,
        moe=MoEConfig(num_experts=4),
    )
    model = nexusForCausalLM(config).eval()
    with torch.no_grad():
        output = model(torch.tensor([[1, 2, 3]]))
    assert output.logits.shape == (1, 3, config.vocab_size)
    assert model.parameter_count() == config.num_parameters


def test_recency_prior_biases_by_log_distance() -> None:
    prior = RecencyPrior(RecencyConfig(rate_init=0.5), num_heads=3)
    queries = torch.tensor([[0, 1, 4]])
    keys = torch.arange(3).unsqueeze(0)
    bias = prior.bias(queries, keys)
    assert bias.shape == (1, 3, 3, 3)
    rates = prior.rates().detach()
    torch.testing.assert_close(bias[0, :, 0, 0], torch.zeros(3))
    torch.testing.assert_close(
        bias[0, :, 1, 0], -rates * math.log(2.0) * torch.ones(3), rtol=1e-6, atol=1e-6
    )
    assert float(bias[0, 0, 0, 2].detach()) == 0.0
    assert bool((bias[0, :, 2, :] <= bias[0, :, 1, :]).all())
    assert torch.isfinite(bias).all()


def test_recency_prior_survives_far_positions() -> None:
    prior = RecencyPrior(RecencyConfig(), num_heads=2)
    queries = torch.tensor([[1_000_000, 1_000_001]])
    keys = torch.tensor([[999_999, 1_000_000]])
    bias = prior.bias(queries, keys)
    assert torch.isfinite(bias).all()
    assert float(bias[0, 0, 1, 0].detach()) < 0.0


def test_recency_prior_none_mode_keeps_the_parameter_but_disables_the_bias() -> None:
    prior = RecencyPrior(RecencyConfig(mode="none"), num_heads=4)
    assert prior.enabled is False
    assert not bool(prior.rates().detach().any())
    assert set(prior.state_dict()) == {"rate"}


def test_recency_rates_are_bounded_by_rate_max() -> None:
    prior = RecencyPrior(RecencyConfig(rate_init=1.0, rate_max=2.0), num_heads=1)
    with torch.no_grad():
        prior.rate.fill_(50.0)
    assert float(prior.rates().detach()[0]) <= 2.0


def test_recency_prior_is_trainable_end_to_end() -> None:
    model = nexusForCausalLM(_tiny_config())
    model.train()
    ids = torch.randint(0, 128, (1, 6))
    model(ids, labels=ids).loss.backward()
    layer = cast(DecoderLayer, model.transformer.layers[0])
    attention = cast(LensAttention, layer.attention.attention)
    assert attention.recency.rate.grad is not None
    assert bool((attention.recency.rate.grad != 0).any())


def test_repeated_prefill_with_padding_mask_is_bit_identical() -> None:
    r"""Reusing a cached causal mask must not change or break the result."""

    torch.manual_seed(0)
    model = nexusForCausalLM(_tiny_config())
    model.eval()
    input_ids = torch.randint(0, 128, (1, 6))
    mask = torch.tensor([[0, 0, 1, 1, 1, 1]])
    with torch.no_grad():
        first = model(input_ids, attention_mask=mask).logits
        second = model(input_ids, attention_mask=mask).logits
    torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)


def test_causal_future_cache_reuses_masks_and_matches_reference() -> None:
    from model.attention.common import _causal_future

    device = torch.device("cpu")
    first = _causal_future(3, 5, 2, device)
    second = _causal_future(3, 5, 2, device)
    assert first is second
    query_positions = torch.arange(3) + 2
    key_positions = torch.arange(5)
    expected = (key_positions[None, :] > query_positions[:, None]).view(1, 1, 3, 5)
    assert first.dtype == torch.bool
    torch.testing.assert_close(first, expected)


def test_sliding_window_accepts_a_complete_four_dim_mask() -> None:
    r"""
    A 4D mask is a full attention mask, so the sliding window must not reject it.

    ``segment_ids`` produces a 4D block-diagonal mask, and the windowed path passes
    it to the padding mask converter, which only accepts 1-3D masks: packed
    sequences plus a sliding window throw an error instead of running. The window is
    assigned to the mask rather than inferred, so it still bounds the context where
    applicable and the documents stay separated.
    """

    from model.config import AttentionConfig, ModelConfig

    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=128,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=64,
        attention=AttentionConfig(use_sliding_window=True, sliding_window=4),
    )
    model = nexusForCausalLM(config)
    model.eval()
    input_ids = torch.randint(0, 128, (1, 12))
    segments = torch.tensor([[0] * 6 + [1] * 6])
    with torch.no_grad():
        packed = model(input_ids, segment_ids=segments).logits
        single = model(input_ids).logits
    assert torch.isfinite(packed).all()
    torch.testing.assert_close(packed[:, :6], single[:, :6], rtol=1e-5, atol=1e-6)
    with torch.no_grad():
        inside = input_ids.clone()
        inside[0, 3] = (inside[0, 3] + 1) % config.vocab_size
        inside_after = model(inside, segment_ids=segments).logits
    assert not torch.allclose(packed[:, :6], inside_after[:, :6], atol=0.0)
    with torch.no_grad():
        edited = input_ids.clone()
        edited[0, 7] = (edited[0, 7] + 1) % config.vocab_size
        after = model(edited, segment_ids=segments).logits
    assert torch.allclose(packed[:, :6], after[:, :6], atol=0.0)
    assert not torch.allclose(packed[:, 6:], after[:, 6:], atol=0.0)
    assert not torch.allclose(packed, single, atol=0.0)


def test_sliding_window_bounds_what_a_layer_can_see() -> None:
    r"""A layer with a window must not read beyond its window, on any of its paths."""

    from model.attention import LensAttention
    from model.config import AttentionConfig, ModelConfig

    window = 4
    config = ModelConfig(
        vocab_size=128,
        hidden_size=32,
        num_layers=1,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=64,
        attention=AttentionConfig(use_sliding_window=True, sliding_window=window),
    )
    attention = LensAttention(config)
    attention.eval()
    sequence = 12
    torch.manual_seed(0)
    hidden = torch.randn(1, sequence, config.hidden_size)
    position_ids = torch.arange(sequence).unsqueeze(0)
    with torch.no_grad():
        base = attention(hidden, position_ids=position_ids, use_cache=False)[0]
        for offset, visible in ((3, True), (5, False), (9, False)):
            edited = hidden.clone()
            edited[:, sequence - 1 - offset] += 3.0
            after = attention(edited, position_ids=position_ids, use_cache=False)[0]
            changed = float((base[:, -1] - after[:, -1]).abs().max()) > 0.0
            assert changed is visible, f"offset {offset} within window={visible}"


def test_generate_stops_early_on_stop_and_pad_tokens(monkeypatch) -> None:
    r"""Stop and pad IDs end generation early while keeping the end token."""

    model = nexusForCausalLM(_tiny_config())
    model.eval()
    prompt = torch.tensor([[1, 2]])
    stop_script = [5, 6, 9]
    pad_script = [5, 7, 9]
    state: dict[str, Any] = {"script": stop_script, "index": 0}

    def scripted_sampler(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
        del temperature, top_p
        script = state["script"]
        token = script[min(state["index"], len(script) - 1)]
        state["index"] += 1
        return torch.tensor([token], dtype=torch.long, device=logits.device)

    monkeypatch.setattr("model.core.model.sample_next_token_tensor", scripted_sampler)
    stopped = model.generate(prompt, max_new_tokens=10, temperature=0.0, stop_token_ids=[6])
    assert stopped.tolist() == [[1, 2, 5, 6]]
    state["script"] = pad_script
    state["index"] = 0
    padded = model.generate(prompt, max_new_tokens=10, temperature=0.0, pad_token_id=7)
    assert padded.tolist() == [[1, 2, 5, 7]]


def test_batched_generate_tracks_finished_rows_independently(monkeypatch) -> None:
    model = nexusForCausalLM(_tiny_config())
    model.eval()
    script = [[8, 5], [9, 6], [9, 7]]
    state = {"index": 0}

    def scripted_sampler(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
        del temperature, top_p
        index = state["index"]
        state["index"] += 1
        return torch.tensor(script[index], dtype=torch.long, device=logits.device)

    monkeypatch.setattr("model.core.model.sample_next_token_tensor", scripted_sampler)
    generated = model.generate(
        torch.tensor([[1, 2], [3, 4]]),
        max_new_tokens=3,
        temperature=0.0,
        stop_token_ids=[8],
        pad_token_id=0,
    )

    assert generated.tolist() == [[1, 2, 8, 0, 0], [3, 4, 5, 6, 7]]
    assert state["index"] == 3


def _paged_cache(model: nexusForCausalLM, block_size: int = 4) -> PagedKVCache:
    return PagedKVCache(
        num_layers=model.config.num_layers,
        num_kv_heads=model.config.shared_kv_heads,
        head_dimension=model.config.head_dimension,
        block_size=block_size,
        dtype=torch.float32,
    )


def test_model_forward_with_paged_view_matches_dense_cache() -> None:
    r"""A paged cache view reproduces the dense KV path exactly token for token."""
    config = _tiny_config()
    model = nexusForCausalLM(config)
    model.eval()
    prompt = torch.randint(0, config.vocab_size, (1, 6))
    dense_output = model(prompt, use_cache=True, logits_to_keep=1)
    dense_past = dense_output.past_key_values
    assert dense_past is not None

    cache = _paged_cache(model)
    cache.allocate(1)
    for layer_index, (key, value) in enumerate(dense_past):
        cache.append(0, layer_index, key[0], value[0])

    token = torch.argmax(dense_output.logits[:, -1], dim=-1, keepdim=True)
    dense_step = model(token, past_key_values=dense_past, use_cache=True, logits_to_keep=1)
    views = cache.layer_views([0], history_lengths=[cache.sequence_length(0)])
    paged_step = model(token, past_key_values=views, use_cache=True, logits_to_keep=1)
    assert paged_step.past_key_values == []
    assert cache.sequence_length(0) == prompt.size(1) + 1
    torch.testing.assert_close(paged_step.logits, dense_step.logits, rtol=0.0, atol=1e-5)

    stored_key, _, _ = cache.get_batch([0], 0)
    torch.testing.assert_close(stored_key[0, :, 6:7], dense_step.past_key_values[0][0][0, :, 6:7])


def test_model_paged_view_rejects_unsupported_attention_variants() -> None:
    r"""Latent and linear attention must reject a paged view instead of guessing."""
    latent = nexusForCausalLM(
        replace(
            _tiny_config(),
            shared_kv_heads=1,
            attention=replace(
                _tiny_config().attention,
                latent_kv_enable=True,
                kv_lora_rank=8,
                decoupled_head_dim=4,
            ),
        )
    )
    latent.eval()
    latent_cache = PagedKVCache(
        num_layers=latent.config.num_layers,
        num_kv_heads=latent.config.shared_kv_heads,
        head_dimension=latent.config.head_dimension,
        block_size=4,
        dtype=torch.float32,
        latent_width=latent.config.attention.kv_lora_rank,
        decoupled_width=latent.config.attention.decoupled_head_dim,
    )
    latent_cache.allocate(1)
    with pytest.raises(PagedAttentionUnsupported):
        latent(
            torch.randint(0, latent.config.vocab_size, (1, 1)),
            past_key_values=latent_cache.layer_views([0]),
        )

    linear = nexusForCausalLM(
        replace(
            _tiny_config(),
            attention=AttentionConfig(attention_type="linear"),
            recency=RecencyConfig(mode="none"),
        )
    )
    linear.eval()
    linear_cache = _paged_cache(linear)
    linear_cache.allocate(1)
    zeros = torch.zeros(linear.config.shared_kv_heads, 2, linear.config.head_dimension)
    linear_cache.append(0, 0, zeros, zeros)
    with pytest.raises(PagedAttentionUnsupported):
        linear(
            torch.randint(0, linear.config.vocab_size, (1, 1)),
            past_key_values=linear_cache.layer_views([0]),
        )


def test_loss_and_padding_mask_are_finite() -> None:
    config = ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=32,
        residual_dropout=0.0,
        embedding_dropout=0.0,
        moe=MoEConfig(num_experts=4),
    )
    model = nexusForCausalLM(config)
    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 0, 0]])
    labels = input_ids.clone()
    attention_mask = input_ids.ne(0).long()
    output = model(input_ids, attention_mask=attention_mask, labels=labels)
    assert output.loss is not None
    assert torch.isfinite(output.loss)
    assert output.logits.shape == (2, 4, 64)
