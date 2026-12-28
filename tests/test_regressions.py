r"""
Regression tests for bugs correctly found during the review pass.

Each test targets a specific defect that a previous build did not detect: the
SDPA mask flipped, the causal mask axis-shifted during decode with a cache, the
cache length counted per page, the padding label for pad positions, and a few
data/telemetry math bugs.
"""

from __future__ import annotations

import math
from typing import Any, cast

import pytest
import torch
from torch import nn

from evaluation.long_context import evaluate_long_document_qa, evaluate_repository_analysis
from evaluation.perplexity import evaluate_perplexity
from inference.batching import GenerationRequest
from inference.engine.engine import InferenceEngine
from inference.kv_cache import PagedKVCache
from inference.quantization import Int4Linear, Int8WeightLinear
from model.config import InferenceConfig, ModelConfig, MoEConfig, RecencyConfig
from model.core.model import nexusForCausalLM
from model.layers import DecoderLayer
from model.moe.moe import Expert, MoEMLP
from model.recency import RecencyPrior
from tools.profile import profile_module_hooks
from training.checkpoint import load_checkpoint
from training.dataset import (
    DatasetFilter,
    PackedTokenDataset,
    TokenizedRecord,
    pack_sequences,
)
from training.tokenizer import (
    SimpleTokenizer,
    TokenizerConfig,
    load_tokenizer,
    save_tokenizer,
)
from training.trainer.trainer import Trainer, TrainingConfig, supervised_token_count


def _config(**overrides: object) -> ModelConfig:
    values: dict[str, object] = {
        "vocab_size": 64,
        "hidden_size": 32,
        "num_layers": 2,
        "num_attention_heads": 4,
        "shared_kv_heads": 2,
        "head_dimension": 8,
        "intermediate_size": 64,
        "max_context_length": 64,
        "embedding_dropout": 0.0,
        "residual_dropout": 0.0,
        "moe": MoEConfig(num_experts=8),
    }
    values.update(overrides)
    return ModelConfig(**values)  # type: ignore[arg-type]


def _fp32_inference(**overrides: object) -> InferenceConfig:
    values: dict[str, object] = {"default_dtype": "float32", "block_size": 8}
    values.update(overrides)
    return InferenceConfig(**values)  # type: ignore[arg-type]


def _greedy_reference(model: nexusForCausalLM, prompt: torch.Tensor, steps: int) -> list[int]:
    r"""Greedy decoding without a KV cache; the reference for decoding."""

    ids = prompt.clone()
    with torch.no_grad():
        for _ in range(steps):
            logits = model(ids).logits[:, -1, :]
            ids = torch.cat([ids, logits.argmax(-1, keepdim=True)], dim=1)
    return ids[0, prompt.size(1) :].tolist()


def test_left_padding_does_not_change_real_position_logits() -> None:
    r"""Padding tokens must be masked out so attention cannot reach them."""

    torch.manual_seed(0)
    model = nexusForCausalLM(_config())
    model.eval()
    real = torch.tensor([[7, 9, 11, 13]])
    padded_clean = torch.cat([torch.zeros(1, 2, dtype=torch.long), real], dim=1)
    padded_dirty = torch.cat([torch.full((1, 2), 55, dtype=torch.long), real], dim=1)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1]])
    with torch.no_grad():
        clean = model(padded_clean, attention_mask=mask).logits[:, 2:, :]
        dirty = model(padded_dirty, attention_mask=mask).logits[:, 2:, :]
    assert torch.allclose(clean, dirty, atol=1e-6)


def test_cached_decode_matches_full_forward() -> None:
    r"""A single-token step with a KV cache must equal a forward over the whole sequence."""

    torch.manual_seed(0)
    model = nexusForCausalLM(_config())
    model.eval()
    prompt = torch.randint(0, 64, (1, 5))
    with torch.no_grad():
        full = model(prompt).logits
        past = model(prompt[:, :4], use_cache=True).past_key_values
        step = model(prompt[:, 4:], past_key_values=past).logits
        masked = model(
            prompt[:, 4:],
            attention_mask=torch.ones(1, 5, dtype=torch.bool),
            past_key_values=past,
        ).logits
    assert torch.allclose(full[:, -1], step[:, -1], atol=1e-5)
    assert torch.allclose(full[:, -1], masked[:, -1], atol=1e-5)


def test_model_generate_matches_uncached_greedy() -> None:
    torch.manual_seed(0)
    model = nexusForCausalLM(_config())
    model.eval()
    prompt = torch.randint(0, 64, (1, 4))
    expected = _greedy_reference(model, prompt, 4)
    generated = model.generate(prompt, max_new_tokens=4, temperature=0.0)
    assert generated[0, 4:].tolist() == expected


def test_recency_bias_matches_reference_log_distance() -> None:
    r"""Recency is ``-rate * log1p(distance)`` -- one rate per head, not a table."""

    torch.manual_seed(0)
    prior = RecencyPrior(RecencyConfig(rate_init=0.5), num_heads=4)
    queries = torch.tensor([[0, 1, 2, 3]])
    keys = torch.arange(4).unsqueeze(0)
    rates = prior.rates().detach()
    expected = -rates.view(1, -1, 1, 1) * torch.log1p(
        (queries[..., :, None] - keys[..., None, :]).clamp_min(0)
    )
    torch.testing.assert_close(prior.bias(queries, keys), expected)


def test_transformer_positions_agree_with_explicit_positions() -> None:
    torch.manual_seed(0)
    model = nexusForCausalLM(_config())
    model.eval()
    input_ids = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        embedded = model.embed_tokens(input_ids)
        explicit = model.transformer(embedded, position_ids=torch.arange(6).unsqueeze(0)).logits
        default = model.transformer(embedded).logits
    assert torch.allclose(explicit, default, atol=1e-6)


def test_decoder_layer_applies_one_attention_residual() -> None:
    torch.manual_seed(0)
    config = _config(moe=MoEConfig(num_experts=2, dense_layers=(0, 1)))
    layer = DecoderLayer(config).eval()
    hidden_states = torch.randn(1, 5, config.hidden_size)
    position_ids = torch.arange(5).unsqueeze(0)
    with torch.no_grad():
        attention_output, _ = layer.attention(
            hidden_states,
            position_ids=position_ids,
            use_cache=False,
        )
        expected = attention_output + cast(MoEMLP, layer.mlp)(
            layer.post_attention_norm(attention_output)
        )
        actual, _ = layer(
            hidden_states,
            position_ids=position_ids,
            use_cache=False,
        )
    assert torch.allclose(actual, expected)


def test_engine_greedy_matches_uncached_reference() -> None:
    torch.manual_seed(0)
    model = nexusForCausalLM(_config())
    model.eval()
    prompt = torch.randint(0, 64, (1, 5))
    expected = _greedy_reference(model, prompt, 5)
    engine = InferenceEngine(_config(), _fp32_inference(), model=model, device="cpu")
    generated = engine.generate(prompt, max_new_tokens=5, temperature=0.0)
    assert generated[0, 5:].tolist() == expected


@pytest.mark.parametrize(
    ("chunked_prefill", "prefix_cache"),
    [(2, False), (3, False), (2, True), (8, True)],
)
def test_engine_chunked_prefill_and_prefix_cache_match_reference(
    chunked_prefill: int, prefix_cache: bool
) -> None:
    torch.manual_seed(1)
    model = nexusForCausalLM(_config())
    model.eval()
    prompt = torch.randint(0, 64, (1, 7))
    expected = _greedy_reference(model, prompt, 3)
    engine = InferenceEngine(
        _config(),
        _fp32_inference(chunked_prefill_tokens=chunked_prefill, prefix_cache_enable=prefix_cache),
        model=model,
        device="cpu",
    )
    first = engine.generate(prompt, max_new_tokens=3, temperature=0.0)
    second = engine.generate(prompt, max_new_tokens=3, temperature=0.0)
    assert first[0, 7:].tolist() == expected
    assert second[0, 7:].tolist() == expected


def test_engine_batch_with_identical_prompts_matches_reference() -> None:
    r"""The ``RequestState`` equality must never merge distinct cache slots."""

    torch.manual_seed(2)
    model = nexusForCausalLM(_config())
    model.eval()
    prompt = torch.randint(0, 64, (1, 4))
    expected = _greedy_reference(model, prompt, 3)
    engine = InferenceEngine(_config(), _fp32_inference(), model=model, device="cpu")
    requests = [
        GenerationRequest(
            request_id=f"dup-{index}",
            prompt_ids=prompt[0].tolist(),
            max_new_tokens=3,
            temperature=0.0,
        )
        for index in range(3)
    ]
    results = engine.generate_batch(requests)
    for result in results:
        assert result.generated_ids == expected
        assert result.finish_reason == "length"


def test_engine_batched_equals_single_request() -> None:
    torch.manual_seed(4)
    model = nexusForCausalLM(_config())
    model.eval()
    engine = InferenceEngine(_config(), _fp32_inference(), model=model, device="cpu")
    requests = [
        GenerationRequest(
            request_id=f"mixed-{index}",
            prompt_ids=torch.randint(0, 64, (index + 3,)).tolist(),
            max_new_tokens=3,
            temperature=0.0,
        )
        for index in range(3)
    ]
    batched = engine.generate_batch(requests)
    for request, result in zip(requests, batched, strict=True):
        single = engine.generate_batch([request])[0]
        assert single.output_ids == result.output_ids


def test_engine_zero_budget_and_stop_tokens() -> None:
    torch.manual_seed(3)
    model = nexusForCausalLM(_config())
    model.eval()
    prompt = torch.randint(0, 64, (1, 4))
    expected = _greedy_reference(model, prompt, 1)
    engine = InferenceEngine(_config(), _fp32_inference(), model=model, device="cpu")
    empty = engine.generate(prompt, max_new_tokens=0, temperature=0.0)
    assert empty.size(1) == prompt.size(1)
    stopped = engine.generate(
        prompt,
        max_new_tokens=4,
        temperature=0.0,
        stop_token_ids=(expected[0],),
    )
    assert stopped[0, prompt.size(1) :].tolist() == expected[:1]


def test_paged_cache_length_counts_layers_once() -> None:
    cache = PagedKVCache(
        num_layers=2, num_kv_heads=2, head_dimension=4, block_size=4, dtype=torch.float32
    )
    cache.allocate(1)
    key = torch.randn(2, 3, 4)
    value = torch.randn(2, 3, 4)
    cache.append(0, 0, key, value)
    cache.append(0, 1, key, value)
    assert cache.sequence_length(0) == 3
    for layer_index in range(2):
        layer_key, layer_value = cache.get(0, layer_index)
        assert torch.allclose(layer_key, key)
        assert torch.allclose(layer_value, value)


def test_untied_embeddings_keep_independent_output_projection() -> None:
    config = _config(tie_embeddings=False)
    model = nexusForCausalLM(config)
    assert model.lm_head is not None
    assert model.lm_head.weight.data_ptr() != model.embed_tokens.weight.data_ptr()
    assert model.parameter_count() == config.num_parameters
    tied = nexusForCausalLM(_config(tie_embeddings=True))
    assert tied.lm_head is None
    assert tied.parameter_count() == _config(tie_embeddings=True).num_parameters


def test_embedding_initialization_uses_configured_range() -> None:
    config = _config(initializer_range=0.5)
    model = nexusForCausalLM(config)
    assert float(model.embed_tokens.weight.detach().std()) > 0.4


@pytest.mark.parametrize("layer_type", [Int4Linear, Int8WeightLinear])
def test_quantized_linear_caches_dequantized_weight(
    layer_type: type[Int4Linear] | type[Int8WeightLinear],
) -> None:
    torch.manual_seed(0)
    linear = nn.Linear(8, 4)
    quantized = layer_type(linear)
    inputs = torch.randn(2, 8)
    first = quantized(inputs)
    assert quantized._dequant_cache is not None
    second = quantized(inputs)
    assert torch.equal(first, second)
    expected = nn.functional.linear(
        inputs, quantized._dequantize().to(inputs.dtype), quantized.bias
    )
    assert torch.allclose(first, expected, atol=1e-5)


def test_pack_sequences_uses_ignore_index_for_padding() -> None:
    packed = list(pack_sequences([[1, 2, 3]], 5, pad_token_id=0))
    assert len(packed) == 1
    item = packed[0]
    assert item.input_ids == [1, 2, 3, 0, 0]
    assert item.attention_mask == [1, 1, 1, 0, 0]
    assert item.labels == [1, 2, 3, -100, -100]


def test_pack_sequences_never_emits_an_empty_trailing_sample() -> None:
    packed = list(pack_sequences([[1, 2], [3, 4]], 2))
    assert len(packed) == 2
    assert packed[0].input_ids == [1, 2]
    assert packed[1].input_ids == [3, 4]
    assert all(sample.attention_mask == [1, 1] for sample in packed)
    assert packed[0].labels == [1, 2]
    assert packed[1].labels == [3, 4]


def test_perplexity_weights_only_counted_tokens() -> None:
    torch.manual_seed(0)
    model = nexusForCausalLM(_config())
    model.eval()
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    labels = torch.tensor([[-100, -100, -100, 4, 5, 6]])
    with torch.no_grad():
        expected_loss = float(model(input_ids, labels=labels).loss)
    result = evaluate_perplexity(model, [{"input_ids": input_ids, "labels": labels}])
    assert result.status == "BENCHMARKED"
    assert result.tokens == 3
    assert result.loss == pytest.approx(expected_loss, rel=1e-6)
    assert result.perplexity == pytest.approx(math.exp(expected_loss), rel=1e-6)


def test_long_document_qa_accepts_nexus_tokenizer() -> None:
    torch.manual_seed(0)
    model = nexusForCausalLM(_config())
    model.eval()
    tokenizer = SimpleTokenizer(TokenizerConfig())
    tokenizer.train_from_iterator(["the quick brown fox jumps"])
    result = evaluate_long_document_qa(
        model,
        tokenizer,
        [{"prompt": "question", "answer": "", "max_new_tokens": 2}],
    )
    assert result["status"] == "BENCHMARKED"
    assert result["examples"] == 1


def test_repository_analysis_keeps_grader_failures() -> None:
    torch.manual_seed(0)
    model = nexusForCausalLM(_config())
    model.eval()
    tokenizer = SimpleTokenizer(TokenizerConfig())
    tokenizer.train_from_iterator(["repository analysis task"])

    def exploding_grader(_answer: str) -> bool:
        raise ValueError("grader blew up")

    result = evaluate_repository_analysis(
        model,
        tokenizer,
        [{"id": "task-1", "prompt": "task", "max_new_tokens": 1, "grader": exploding_grader}],
    )
    assert result["status"] == "BENCHMARKED"
    assert result["task_completion"] == 0.0
    assert result["traces"][0]["error"].startswith("ValueError")


def test_profile_module_hooks_measure_and_remove_hooks() -> None:
    torch.manual_seed(0)
    model = nexusForCausalLM(_config())
    model.eval()
    inputs = torch.randint(0, 64, (1, 4))
    with profile_module_hooks(model, limit=3) as timings:
        with torch.no_grad():
            model(inputs)
    assert 0 < len(timings) <= 3
    assert all(value >= 0.0 for value in timings.values())
    for module in model.modules():
        assert not module._forward_hooks
        assert not module._forward_pre_hooks


def test_checkpoint_loads_raw_state_dict_file(tmp_path) -> None:
    model = nexusForCausalLM(_config())
    path = tmp_path / "raw_state.pt"
    torch.save(model.state_dict(), path)
    restored = nexusForCausalLM(_config())
    result = load_checkpoint(restored, path=path)
    assert result.metadata.step == 0
    for key, value in model.state_dict().items():
        assert torch.equal(restored.state_dict()[key], value)


def test_trainer_reports_weighted_average_loss(tmp_path) -> None:
    torch.manual_seed(0)
    model = nexusForCausalLM(_config())
    trainer = Trainer(
        model,
        TrainingConfig(
            batch_size=1,
            gradient_accumulation_steps=1,
            activation_checkpointing=False,
            mixed_precision="fp32",
            checkpoint_dir=str(tmp_path / "ckpt"),
        ),
        device="cpu",
    )
    inputs = torch.randint(0, 64, (1, 6))
    batches = [
        {"input_ids": inputs, "labels": inputs.clone()},
        {"input_ids": inputs[:, :4], "labels": inputs[:, :4].clone()},
    ]
    losses = []
    tokens = []
    for batch in batches:
        losses.append(float(trainer.train_step(batch)))
        tokens.append(supervised_token_count(batch["labels"]))
        trainer.optimizer_step()
    expected = sum(loss * count for loss, count in zip(losses, tokens, strict=True)) / sum(tokens)
    result = trainer._result([])
    assert result.loss is not None
    assert result.loss == pytest.approx(expected, rel=1e-9)
    assert tokens == [5, 3]
    assert result.tokens_seen == 0

    packed = list(pack_sequences([[1, 2, 3, 4, 5]], 5, drop_remainder=False))
    assert len(packed) == 1
    assert packed[0].input_ids == [1, 2, 3, 4, 5]
    assert packed[0].labels == [1, 2, 3, 4, 5]


def test_packed_dataset_concatenates_records() -> None:
    dataset = PackedTokenDataset(
        [
            TokenizedRecord(input_ids=[1, 2, 3]),
            TokenizedRecord(input_ids=[4, 5, 6]),
        ],
        6,
    )
    items = list(dataset)
    assert len(items) == 1
    assert items[0].input_ids == [1, 2, 3, 4, 5, 6]
    assert items[0].attention_mask == [1] * 6


def test_dataset_filter_accepts_tokenized_records() -> None:
    filter_by_length = DatasetFilter(min_tokens=2, max_tokens=4)
    assert filter_by_length(TokenizedRecord(input_ids=[1, 2, 3])) is True
    assert filter_by_length(TokenizedRecord(input_ids=[1])) is False
    assert filter_by_length(TokenizedRecord(input_ids=[1, 2, 3, 4, 5])) is False


def test_simple_tokenizer_directory_round_trip(tmp_path) -> None:
    tokenizer = SimpleTokenizer(TokenizerConfig())
    tokenizer.train_from_iterator(["alpha beta gamma"])
    directory = tmp_path / "tokenizer"
    saved = save_tokenizer(tokenizer, directory)
    assert saved == directory / "tokenizer.json"
    assert (directory / "metadata.json").exists()
    restored = load_tokenizer(directory)
    assert isinstance(restored, SimpleTokenizer)
    assert restored.get_vocab_size() == tokenizer.get_vocab_size()
    assert restored.encode("alpha beta gamma") == tokenizer.encode("alpha beta gamma")


def test_simple_tokenizer_file_round_trip(tmp_path) -> None:
    tokenizer = SimpleTokenizer(TokenizerConfig())
    tokenizer.train_from_iterator(["alpha beta gamma"])
    saved = save_tokenizer(tokenizer, tmp_path / "tok.json")
    assert saved == tmp_path / "tok.json"
    restored = load_tokenizer(saved)
    assert restored.encode("alpha gamma") == tokenizer.encode("alpha gamma")


def test_moe_phase_activation_fractions() -> None:
    r"""Encode (prefill) activates 8% of experts, decode activates 16%."""

    from model.moe.moe import MoEMLP

    moe = MoEMLP(32, 64, 50)
    assert moe.active_experts(100) == 4
    assert moe.active_experts(100, is_prefill=False) == 8

    processed = {"count": 0}
    original_stacked = moe._stacked_weights

    def disable_stacked():
        return None

    moe._stacked_weights = disable_stacked  # type: ignore[method-assign]

    def wrap_down(module):
        original = module.forward

        def wrapper(hidden_states):
            processed["count"] += hidden_states.shape[0]
            return original(hidden_states)

        module.forward = wrapper  # type: ignore[method-assign]

    for expert in moe.experts:
        wrap_down(expert.down_proj)

    moe.eval()
    with torch.no_grad():
        processed["count"] = 0
        moe(torch.randn(1, 128, 32))
        assert processed["count"] == 128 * 4
        processed["count"] = 0
        moe(torch.randn(1, 1, 32), is_prefill=False)
        assert processed["count"] == 1 * 8

    tokens = torch.randn(1, 12, 32)
    moe.eval()
    with torch.no_grad():
        moe._stacked_weights = disable_stacked  # type: ignore[method-assign]
        reference = moe(tokens)
        moe._stacked_weights = original_stacked  # type: ignore[method-assign]
        fast = moe(tokens)
    assert torch.allclose(fast, reference, atol=1e-5)


def test_nexus_moe_layer_schedule_width_and_top_k() -> None:
    from model.attention import LensAttention
    from model.config import AttentionConfig
    from model.moe.moe import Expert, MoEMLP

    config = ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=3,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=64,
        attention=AttentionConfig(key_lens=False),
        moe=MoEConfig(
            num_experts=8,
            num_experts_per_tok=3,
            moe_intermediate_size=24,
            dense_layers=(0,),
        ),
    )
    model = nexusForCausalLM(config)
    dense = model.transformer.layers[0].mlp
    sparse = model.transformer.layers[1].mlp
    assert isinstance(dense, Expert)
    assert isinstance(sparse, MoEMLP)
    assert dense.gate_proj.out_features == config.intermediate_size
    assert cast(Expert, sparse.experts[0]).gate_proj.out_features == 24
    assert sparse.active_experts(8, is_prefill=True) == 3
    assert sparse.active_experts(1, is_prefill=False) == 3
    sparse_layer = cast(DecoderLayer, model.transformer.layers[1])
    attention = cast(LensAttention, sparse_layer.attention.attention)
    assert attention.key_lens is None
    assert attention.log_temperature.shape == (config.num_attention_heads,)
    assert attention.recency.enabled
    assert model.parameter_count() == config.num_parameters


def test_nexus_model_from_nexus_schema_config() -> None:
    from model import nexusModel
    from model.moe.moe import Expert, MoEMLP

    model = nexusModel(
        ModelConfig.from_dict(
            {
                "vocab_size": 64,
                "hidden_size": 32,
                "num_layers": 2,
                "num_attention_heads": 4,
                "shared_kv_heads": 2,
                "head_dimension": 8,
                "intermediate_size": 64,
                "max_context_length": 64,
                "tie_embeddings": False,
                "moe": {
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 24,
                    "expert_layer_step": 1,
                    "dense_layers": [0],
                    "normalize_expert_weights": True,
                    "prototype_repulsion_coef": 0.01,
                    "output_router_logits": True,
                },
            }
        )
    )
    assert isinstance(model.transformer.layers[0].mlp, Expert)
    assert isinstance(model.transformer.layers[1].mlp, MoEMLP)
    input_ids = torch.randint(0, 64, (1, 5))
    output = model(input_ids, labels=input_ids, output_router_logits=True)
    assert output.logits.shape == (1, 5, 64)
    assert output.router_logits is not None and len(output.router_logits) == 1
    assert output.prototype_repulsion is not None
    assert model.parameter_count() == model.config.num_parameters


def test_nexus_router_top_k_normalization_flag() -> None:
    from model.moe.moe import MoEMLP

    moe = MoEMLP(
        8,
        16,
        4,
        num_experts_per_tok=2,
        normalize_expert_weights=False,
    ).eval()
    tokens = torch.randn(5, 8)
    router_logits, gates, indices = moe._router_probabilities(tokens, 2, False)
    expected = torch.softmax(router_logits, dim=-1).gather(-1, indices)
    torch.testing.assert_close(gates, expected)

    moe.normalize_expert_weights = True
    _, normalized, _ = moe._router_probabilities(tokens, 2, False)
    torch.testing.assert_close(normalized.sum(dim=-1), torch.ones(5), rtol=0.0, atol=1e-6)


def test_prototype_repulsion_ignores_padding_and_batch_shape() -> None:
    r"""The prototype matrix lives in parameter space: no batch statistic can change it."""

    from model.moe.moe import MoEMLP

    torch.manual_seed(0)
    moe = MoEMLP(
        8,
        16,
        4,
        num_experts_per_tok=2,
        output_router_logits=True,
    ).train()
    tokens = torch.randn(1, 4, 8)
    expected = moe.prototype_repulsion()
    moe(tokens, attention_mask=torch.tensor([[1, 1, 0, 0]]))
    torch.testing.assert_close(moe.last_prototype_repulsion, expected)
    moe(tokens[:, :2])
    torch.testing.assert_close(moe.last_prototype_repulsion, expected)
    moe(torch.randn(3, 7, 8))
    torch.testing.assert_close(moe.last_prototype_repulsion, expected)
    assert moe.last_prototype_repulsion.requires_grad


def test_nexus_moe_aux_loss_and_router_logits_flow_to_model_output() -> None:
    from model.moe.moe import MoEMLP

    config = ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=64,
        moe=MoEConfig(
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            prototype_repulsion_coef=0.01,
            output_router_logits=True,
        ),
    )
    model = nexusForCausalLM(config)
    input_ids = torch.randint(0, config.vocab_size, (1, 5))
    output = model(input_ids, labels=input_ids)
    assert output.router_logits is not None
    assert len(output.router_logits) == 2
    assert output.router_logits[0].shape == (5, 4)
    assert output.prototype_repulsion is not None
    assert output.loss is not None and torch.isfinite(output.loss)
    output.loss.backward()
    sparse_mlp = cast(MoEMLP, model.transformer.layers[1].mlp)
    assert sparse_mlp.expert_prototypes.grad is not None
    assert sparse_mlp.expert_gain.grad is not None

    model.eval()
    with torch.no_grad():
        hidden = model(input_ids, output_router_logits=False)
        with_router_logits = model(input_ids, output_router_logits=True)
    assert hidden.router_logits is None
    assert with_router_logits.router_logits is not None
    assert hidden.prototype_repulsion is None
    assert with_router_logits.prototype_repulsion is None


def test_moe_model_forward_backward_and_kv_decode() -> None:
    r"""The MoE model runs prefill -> KV-cached decode and trains the router."""

    from model.config import ModelConfig, MoEConfig
    from model.core.model import nexusForCausalLM
    from model.moe.moe import MoEMLP

    config = ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=512,
        moe=MoEConfig(num_experts=8, encode_active_fraction=0.25, decode_active_fraction=0.125),
    )
    model = nexusForCausalLM(config)
    model.eval()
    with torch.no_grad():
        prefill = model(
            torch.tensor([[1, 2, 3, 4, 5]]), use_cache=True, logits_to_keep=1, is_prefill=True
        )
        step = model(
            torch.tensor([[6]]),
            past_key_values=prefill.past_key_values,
            use_cache=True,
            logits_to_keep=1,
            is_prefill=False,
        )
        assert step.logits.shape == (1, 1, config.vocab_size)

    model.train()
    for layer in model.transformer.layers:
        cast(MoEMLP, layer.mlp).collect_router_stats = True
    input_ids = torch.randint(0, config.vocab_size, (2, 16))
    output = model(input_ids, labels=input_ids)
    output.loss.backward()
    for layer in model.transformer.layers:
        sparse_mlp = cast(MoEMLP, layer.mlp)
        prototype_grad = sparse_mlp.expert_prototypes.grad
        assert prototype_grad is not None
        assert torch.isfinite(prototype_grad).all()
        assert sparse_mlp.last_load_balance_loss is not None
        assert sparse_mlp.last_router_entropy is not None
        assert sparse_mlp.last_prototype_repulsion is not None


def test_moe_router_scalar_telemetry_is_opt_in() -> None:
    r"""Training keeps the aux loss but skips per-layer device syncs."""

    from model.moe.moe import MoEMLP

    moe = MoEMLP(8, 16, 4, num_experts_per_tok=2, activation="silu").train()
    tokens = torch.randn(1, 6, 8)
    moe(tokens)
    assert moe.last_prototype_repulsion is not None
    assert moe.last_prototype_repulsion.requires_grad
    assert moe.last_load_balance_loss is None
    assert moe.last_router_entropy is None

    moe.collect_router_stats = True
    moe(tokens)
    assert moe.last_load_balance_loss is not None
    assert math.isfinite(moe.last_load_balance_loss)
    assert moe.last_router_entropy is not None
    assert 0.0 <= moe.last_router_entropy <= math.log(4) + 1e-5


def test_moe_router_metrics_stay_finite_for_fully_padded_microbatch() -> None:
    from model.moe.moe import MoEMLP

    moe = MoEMLP(
        8, 16, 4, num_experts_per_tok=2, activation="silu", output_router_logits=True
    ).train()
    moe.collect_router_stats = True
    padded = torch.zeros(1, 5, dtype=torch.long)
    moe(torch.randn(1, 5, 8), attention_mask=padded)
    assert moe.last_prototype_repulsion is not None
    assert torch.isfinite(moe.last_prototype_repulsion)
    torch.testing.assert_close(moe.last_prototype_repulsion, moe.prototype_repulsion())
    assert moe.last_router_entropy == 0.0
    assert moe.last_load_balance_loss == 0.0


def test_moe_router_jitter_stays_finite_in_reduced_precision() -> None:
    r"""Sampling jitter in float16 can round to 1.0 and produce -inf logits."""

    from model.moe.moe import MoEMLP

    moe = MoEMLP(8, 16, 4, num_experts_per_tok=2, activation="silu", router_jitter=0.5).train()
    moe.to(dtype=torch.float16)
    torch.manual_seed(0)
    for _ in range(16):
        output = moe(torch.randn(1, 4, 8, dtype=torch.float16))
        assert torch.isfinite(output).all()
    assert moe.last_prototype_repulsion is not None
    assert torch.isfinite(moe.last_prototype_repulsion)


def test_expert_fused_projection_cache_tracks_bias_and_device() -> None:
    from model.moe.moe import Expert

    expert = Expert(8, 16, bias=True)
    tokens = torch.randn(3, 8)
    with torch.no_grad():
        first_gate, _ = expert._gate_up(tokens)
        torch.testing.assert_close(first_gate, expert.gate_proj(tokens), rtol=0.0, atol=0.0)
        with torch.no_grad():
            expert.gate_proj.bias.add_(1.0)
        second_gate, _ = expert._gate_up(tokens)
        expected = expert.gate_proj(tokens)
        torch.testing.assert_close(second_gate, expected, rtol=0.0, atol=0.0)
        assert not torch.equal(first_gate, second_gate)


def test_moe_model_is_used_by_default() -> None:
    r"""The default configuration now builds an MoE layer with prototypes and experts."""

    config = ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=64,
        moe=MoEConfig(num_experts=4),
    )
    layer = DecoderLayer(config)
    mlp = cast(MoEMLP, layer.mlp)
    assert hasattr(mlp, "experts")
    assert mlp.num_experts == 4
    assert mlp.expert_prototypes.shape == (4, config.hidden_size)
    assert mlp.expert_gain.shape == (4,)


def _audit_config(**overrides: Any) -> ModelConfig:
    moe = MoEConfig(
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        dense_layers=(0,),
    )
    base: dict[str, Any] = dict(
        vocab_size=96,
        hidden_size=48,
        num_layers=3,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=12,
        intermediate_size=96,
        max_context_length=512,
        moe=moe,
    )
    base.update(overrides)
    return ModelConfig(**base)


def test_recency_prior_is_not_a_frequency_table() -> None:
    r"""
    There is nothing left in the stack that carries rotary frequency.

    Regression test for the replacement: a position far beyond any configured context
    still yields a finite and monotone recency bias, and the prior is defined only by
    rate and distance -- no theta, no scaling factor, no trained range.
    """

    prior = RecencyPrior(RecencyConfig(rate_init=0.5), num_heads=2)
    near = prior.bias(torch.tensor([[16]]), torch.arange(16).unsqueeze(0))
    far = prior.bias(torch.tensor([[1_000_000]]), torch.arange(16).unsqueeze(0))
    assert torch.isfinite(near).all() and torch.isfinite(far).all()
    assert near.shape == far.shape
    far_bias = far.detach()
    ratio = float(-far_bias[0, 0, 0, 8] / -far_bias[0, 0, 0, 7])
    assert 0.0 < ratio < 4.0


def test_moe_inference_path_matches_training_path_with_bias() -> None:
    r"""
    The unified inference path must not silently drop the expert bias.

    ``_stacked_path_allowed`` zeroes the byte counters for a model with a bias, so
    both size checks pass and the unified path runs without a bias term while
    training uses the per-expert path.
    """

    from model.moe.moe import MoEMLP

    torch.manual_seed(0)
    mlp = MoEMLP(32, 32, 4, num_experts_per_tok=2, bias=True)
    with torch.no_grad():
        for expert in cast(list[Expert], list(mlp.experts)):
            for projection in (expert.gate_proj, expert.up_proj, expert.down_proj):
                cast(nn.Linear, projection).bias.normal_(0.0, 0.5)
    assert mlp._stacked_weights() is None
    assert mlp._stacked_path_allowed(2) is False

    hidden = torch.randn(2, 7, 32)
    mlp.train()
    trained = mlp(hidden).detach()
    mlp.eval()
    with torch.no_grad():
        served = mlp(hidden)
    assert torch.allclose(served, trained, atol=1e-5)


def test_batched_decode_matches_single_request_decode() -> None:
    r"""
    Continuous batching must not change the tokens a single request produces.

    The dense decode path keys the decode at ``lengths[row]``, but ``torch.cat``
    places it at the width of the gathered past for all rows. Shorter rows therefore
    cache a padded key of zero and lose their newest token, while the dense past
    reused carries a non-canonical layout into the next step.
    """

    torch.manual_seed(0)
    config = _audit_config()
    model = nexusForCausalLM(config).to(torch.float32)
    model.eval()
    prompts = [torch.randint(1, 96, (length,)) for length in (5, 9, 7)]
    counter = 0

    def make(prompt: torch.Tensor) -> GenerationRequest:
        nonlocal counter
        counter += 1
        return GenerationRequest(
            request_id=f"audit-{counter}",
            prompt_ids=prompt.tolist(),
            max_new_tokens=6,
            temperature=0.0,
        )

    def run(requests: list[GenerationRequest]) -> list[list[int]]:
        engine = InferenceEngine(config, InferenceConfig(block_size=4), model=model, device="cpu")
        try:
            return [result.generated_ids for result in engine.generate_batch(requests)]
        finally:
            engine.stop_scheduler()

    singles = [run([make(prompt)])[0] for prompt in prompts]
    batched = run([make(prompt) for prompt in prompts])
    assert singles == batched
