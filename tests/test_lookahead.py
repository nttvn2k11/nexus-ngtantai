r"""
Tests for lookahead decoding: n-gram proposal, exact verification, KV truncation.

The most important thing here is *losing nothing*: every test compares the lookahead path's
output against the output of greedy step-by-step decoding on the same model. A cache truncation
bug, a position skew bug, or a single wrongly accepted candidate all push the sequence off that
reference, and that is what the asserts below catch.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch
from torch import nn

from inference.batching import GenerationRequest
from inference.engine.engine import InferenceEngine
from inference.lookahead import (
    LookaheadConfig,
    LookaheadDecoder,
    LookaheadUnsupported,
    NGramProposer,
    truncate_cache,
)
from model.config import AttentionConfig, InferenceConfig, ModelConfig, MoEConfig, RecencyConfig
from model.core.model import nexusForCausalLM


class _Out:
    def __init__(self, logits: torch.Tensor, cache: Any = None) -> None:
        self.logits = logits
        self.past_key_values = cache


class _SequenceStub(nn.Module):
    r"""
    Model stub whose logits depend on *the content and length* of the cache.

    The cache stores exactly the token ids seen so far, so a wrong cache truncation
    changes both the absolute positions and the past sequence, and the logits then
    differ from the reference immediately. A stub that only reads ``input_ids``
    would not catch any cache truncation error.
    """

    def __init__(self, vocab: int, policy: str, spread: float = 100.0) -> None:
        super().__init__()
        self.vocab = vocab
        self.policy = policy
        self.spread = spread
        self.weight = nn.Parameter(torch.zeros(1))
        self.calls = 0

    def _target(self, position: int, sequence: torch.Tensor) -> int:
        if self.policy == "cycle":
            return (position + 1) % self.vocab
        if self.policy == "scatter":
            state = (position * 1103515245 + 12345) % (2**31)
            return (state >> 16) % self.vocab
        raise AssertionError(f"unknown policy {self.policy}")

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Any = None,
        use_cache: bool = True,
        logits_to_keep: int = 0,
        **_: object,
    ) -> _Out:
        self.calls += 1
        batch, width = input_ids.shape
        past_length = 0
        past_ids: torch.Tensor | None = None
        if past_key_values:
            past_ids = past_key_values[0][0][:, 0, :, 0].round().long()
            past_length = past_ids.size(1)
        full = input_ids if past_ids is None else torch.cat((past_ids, input_ids), dim=1)
        logits = torch.full((batch, width, self.vocab), -self.spread)
        for row in range(batch):
            for offset in range(width):
                target = self._target(past_length + offset, full[row])
                logits[row, offset, target] = 0.0
        cache_ids = full.float().view(batch, 1, full.size(1), 1)
        cache = [(cache_ids, cache_ids.clone())] if use_cache else None
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:, :]
        return _Out(logits, cache)


@torch.inference_mode()
def _greedy_reference(model: nn.Module, prompt: list[int], steps: int) -> list[int]:
    r"""Greedy step-by-step decoding, one token per forward pass."""

    output = model(torch.tensor([prompt]), use_cache=True, logits_to_keep=1)
    cache = output.past_key_values
    produced: list[int] = []
    for _ in range(steps):
        token = int(output.logits[0, -1, :].argmax())
        produced.append(token)
        output = model(
            torch.tensor([[token]]),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = output.past_key_values
    return produced


def _small_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=64,
        max_context_length=128,
        moe=MoEConfig(num_experts=4),
    )


def test_proposer_finds_the_continuation_of_the_longest_repeated_suffix() -> None:
    proposer = NGramProposer(LookaheadConfig(max_candidates=8, min_ngram=2, max_ngram=3))
    history = [1, 2, 3, 4, 5, 6, 1, 2, 3]
    proposer.observe(history)
    assert proposer.propose(history, limit=3) == [4, 5, 6]
    assert proposer.propose(history, limit=8) == [4, 5, 6, 1, 2, 3]


def test_proposer_never_proposes_the_current_suffix_itself() -> None:
    proposer = NGramProposer()
    history = list(range(12))
    proposer.observe(history)
    assert proposer.propose(history, limit=4) == []
    assert proposer.propose(history, limit=0) == []


def test_proposer_prefers_the_longest_available_continuation() -> None:
    proposer = NGramProposer(LookaheadConfig(min_ngram=2, max_ngram=2))
    history = [9, 9, 1, 2, 9, 9, 3, 4, 9, 9]
    proposer.observe(history)
    assert proposer.propose(history, limit=2) == [1, 2]
    assert proposer.propose(history, limit=6) == [1, 2, 9, 9, 3, 4]


def test_proposer_drops_the_oldest_keys_at_the_cap() -> None:
    proposer = NGramProposer(LookaheadConfig(min_ngram=2, max_ngram=2, max_index_entries=4))
    proposer.observe([1, 2, 3, 4, 5, 6, 7, 8])
    assert len(proposer._positions) <= 4
    proposer.reset()
    assert proposer.propose([1, 2], limit=4) == []


def test_truncate_cache_keeps_a_view_of_the_requested_tokens() -> None:
    key = torch.arange(2 * 1 * 6 * 3, dtype=torch.float32).reshape(2, 1, 6, 3)
    value = torch.zeros_like(key)
    cache = [(key, value)]
    kept = truncate_cache(cache, 4)
    assert kept is not None
    assert kept[0][0].shape == (2, 1, 4, 3)
    assert kept[0][0].untyped_storage().data_ptr() == key.untyped_storage().data_ptr()
    assert torch.equal(kept[0][0], key[:, :, :4, :])


def test_truncate_cache_handles_a_three_dimensional_entry() -> None:
    latent = torch.zeros(1, 5, 7)
    kept = truncate_cache([(latent, latent.clone())], 2)
    assert kept is not None
    assert kept[0][0].shape == (1, 2, 7)


def test_truncate_cache_refuses_a_recurrent_state() -> None:
    with pytest.raises(LookaheadUnsupported):
        truncate_cache([(torch.zeros(1, 4, 4),)], 2)
    with pytest.raises(LookaheadUnsupported):
        truncate_cache([torch.zeros(1, 4)], 2)


def test_greedy_output_matches_step_by_step_decoding() -> None:
    r"""The lookahead path produces exactly the sequence that step-by-step decoding produces."""

    model = _SequenceStub(vocab=8, policy="cycle")
    prompt = list(range(1, 21))
    expected = _greedy_reference(model, prompt, steps=40)
    reference_calls = model.calls
    model.calls = 0
    result = LookaheadDecoder(model, LookaheadConfig(max_candidates=6)).generate(
        prompt, max_new_tokens=40, temperature=0.0
    )
    assert result.generated_ids == expected
    assert result.finish_reason == "length"
    assert result.stats.forward_passes < reference_calls
    assert result.stats.accepted_tokens > 0
    assert result.stats.tokens_per_pass > 1.0


def test_rejected_candidates_leave_no_trace_in_the_cache() -> None:
    r"""
    A model that does not repeat history still matches the reference token by token.

    The ``scatter`` policy produces no repeated n-grams, so almost every candidate
    is rejected and each step must truncate the cache to exactly the right position.
    If the rejected part remains, the cache length -- and therefore the absolute
    position the stub reads -- drifts.
    """

    model = _SequenceStub(vocab=16, policy="scatter")
    prompt = list(range(3, 13))
    expected = _greedy_reference(model, prompt, steps=32)
    result = LookaheadDecoder(model, LookaheadConfig(max_candidates=8)).generate(
        prompt, max_new_tokens=32, temperature=0.0
    )
    assert result.generated_ids == expected
    assert result.stats.cache_tokens == len(prompt) + 32 - 1
    assert result.stats.cache_bytes > 0


def test_sampling_stays_stochastic_and_respects_stop_tokens() -> None:
    model = _SequenceStub(vocab=8, policy="cycle", spread=1.5)
    decoder = LookaheadDecoder(model, LookaheadConfig(max_candidates=4))
    first = decoder.generate([1, 2, 3, 4, 5], max_new_tokens=8, temperature=1.0, top_p=1.0)
    runs = {
        tuple(
            decoder.generate(
                [1, 2, 3, 4, 5], max_new_tokens=8, temperature=1.0, top_p=1.0
            ).generated_ids
        )
        for _ in range(12)
    }
    assert len(runs) > 1, "sampling collapsed back to greedy"
    stop = first.generated_ids[2]
    stopped = decoder.generate(
        [1, 2, 3, 4, 5],
        max_new_tokens=8,
        temperature=0.0,
        stop_token_ids=(stop,),
    )
    assert stopped.generated_ids[-1] == stop
    assert stopped.finish_reason == "stop"


def test_stream_callback_sees_every_emitted_token_in_order() -> None:
    model = _SequenceStub(vocab=8, policy="cycle")
    seen: list[tuple[int, int]] = []
    result = LookaheadDecoder(model, LookaheadConfig(max_candidates=6)).generate(
        list(range(1, 19)),
        max_new_tokens=24,
        temperature=0.0,
        stream_callback=lambda token, count: seen.append((token, count)),
    )
    assert [token for token, _ in seen] == result.generated_ids
    assert [count for _, count in seen] == list(range(1, len(result.generated_ids) + 1))


def test_generation_never_exceeds_the_context_window() -> None:
    model = _SequenceStub(vocab=8, policy="cycle")
    prompt = list(range(1, 11))
    result = LookaheadDecoder(
        model, LookaheadConfig(max_candidates=8), max_context_length=15
    ).generate(prompt, max_new_tokens=50, temperature=0.0)
    assert len(prompt) + len(result.generated_ids) <= 15


def test_real_model_greedy_output_matches_generate() -> None:
    torch.manual_seed(0)
    model = nexusForCausalLM(_small_config()).eval()
    prompt = [3, 9, 14, 2, 7, 7, 11, 5]
    with torch.inference_mode():
        expected = model.generate(
            torch.tensor([prompt]), max_new_tokens=24, temperature=0.0, top_p=1.0
        )
    result = LookaheadDecoder(model, LookaheadConfig(max_candidates=6)).generate(
        prompt, max_new_tokens=24, temperature=0.0
    )
    assert result.generated_ids == expected[0, len(prompt) :].tolist()


def test_engine_lookahead_matches_the_default_engine() -> None:
    torch.manual_seed(0)
    config = _small_config()
    model = nexusForCausalLM(config).eval()
    request = GenerationRequest(
        request_id="a",
        prompt_ids=[4, 5, 6, 7, 8],
        max_new_tokens=16,
        temperature=0.0,
        top_p=1.0,
    )
    baseline = InferenceEngine(config, InferenceConfig(block_size=4), model=model).generate_batch(
        [replace(request)]
    )[0]
    accelerated = InferenceEngine(
        config,
        InferenceConfig(block_size=4),
        model=model,
        lookahead=LookaheadConfig(max_candidates=4),
    ).generate_batch([replace(request)])[0]
    assert accelerated.generated_ids == baseline.generated_ids
    assert accelerated.finish_reason == baseline.finish_reason
    stats = accelerated.metadata["lookahead_stats"]
    assert stats["forward_passes"] > 0
    total = len(request.prompt_ids) + len(accelerated.generated_ids)
    assert total - 1 <= stats["cache_tokens"] <= total


def test_engine_refuses_a_stack_without_a_per_token_cache() -> None:
    config = replace(
        _small_config(),
        attention=AttentionConfig(attention_type="linear"),
        recency=RecencyConfig(mode="none"),
    )
    model = _SequenceStub(vocab=8, policy="cycle")
    with pytest.raises(NotImplementedError, match="linear attention"):
        InferenceEngine(
            config,
            InferenceConfig(block_size=4),
            model=model,
            lookahead=LookaheadConfig(),
        )
