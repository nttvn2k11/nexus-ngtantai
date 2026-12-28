r"""
Regression tests for the errors the sweep found.

Each test here pins a bug that was once released in this repository. All of them are red against
the pre-fix code; `docs/coverage_gaps.md` records how much each notable bug cost.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from evaluation.reasoning import evaluate_reasoning
from training.dataset import pack_sequences
from training.tokenizer import (
    TokenizerConfig,
    _iter_training_texts,
    load_tokenizer,
    train_tokenizer,
)


def _write_config(directory: Path) -> Path:
    r"""Write the smallest config the stacked decoder accepts."""

    path = directory / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "vocab_size": 32,
                    "hidden_size": 16,
                    "num_layers": 1,
                    "num_attention_heads": 2,
                    "shared_kv_heads": 1,
                    "head_dimension": 8,
                    "intermediate_size": 32,
                    "max_context_length": 32,
                }
            }
        ),
        encoding="utf-8",
    )
    return path


def test_building_the_nexus_model_from_a_loaded_config_unwraps_the_config(tmp_path: Path) -> None:
    r"""
    `load_config` returns a `nexusConfig`, and the stack needs the model inside it.

    Passing the wrapper straight in makes every call raise
    `AttributeError: 'nexusConfig' object has no attribute 'vocab_size'` .
    """

    from llm.cli import _load_config
    from llm.cli_commands import _build_model

    config = _load_config(str(_write_config(tmp_path)))
    model = _build_model(config)
    assert model.config.vocab_size == 32


def test_building_the_nexus_model_still_accepts_a_bare_model_config(tmp_path: Path) -> None:
    r"""Unwrapping the wrapper is a fallback, not a requirement: a bare config still builds."""

    from llm.cli_commands import _build_model
    from model.config import ModelConfig

    model = _build_model(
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
    assert model.config.vocab_size == 32


@pytest.mark.parametrize("text", ["hello world", "the quick brown fox", "  padded", "a"])
def test_the_byte_pretokenizer_round_trips_text_exactly(tmp_path: Path, text: str) -> None:
    r"""
    `decode(encode(text))` must return exactly `text`.

    `pre_tokenizers.ByteLevel` defaults to `add_prefix_space=True` and marks the first word with
    a word marker, which the decoder then turns back into a space. Every decode of
    `"hello world"` yields `" hello world"` .
    """

    corpus = ["hello world this is a test", "the quick brown fox jumps", "a"]
    path = tmp_path / "tok.json"
    train_tokenizer(
        corpus,
        TokenizerConfig(vocab_size=300, pretokenizer="byte"),
        path,
    )
    tokenizer = load_tokenizer(path)
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_a_json_record_without_a_text_key_is_named_instead_of_becoming_blank(
    tmp_path: Path,
) -> None:
    r"""
    An unusable record is a config error, not an empty training line.

    `value.get("text", value.get("content", ""))` returns `""` for a record carrying neither of
    those keys, so the corpus silently gains one extra blank line.
    """

    path = tmp_path / "records.json"
    path.write_text(json.dumps([{"title": "no text key here"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="neither 'text' nor 'content'"):
        list(_iter_training_texts([str(path)]))


def test_a_jsonl_record_without_a_text_key_is_named(tmp_path: Path) -> None:
    r"""The same error on the streaming path."""

    path = tmp_path / "records.jsonl"
    path.write_text('{"text": "fine"}\n{"title": "no text key"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="neither 'text' nor 'content'"):
        list(_iter_training_texts([str(path)]))


def test_a_list_holding_one_path_and_some_inline_text_reads_the_file(
    tmp_path: Path,
) -> None:
    r"""
    A real path is still read even when the elements beside it are not paths.

    The old check was all-or-nothing, so `[path, "inline text"]` was treated as wholly raw text:
    the file was never opened and the path string itself was fed in as a training line.
    """

    path = tmp_path / "corpus.txt"
    path.write_text("file body\n", encoding="utf-8")
    assert list(_iter_training_texts([str(path), "inline text"])) == [
        "file body",
        "inline text",
    ]


def test_a_list_of_paths_and_a_list_of_texts_are_both_unaffected(tmp_path: Path) -> None:
    r"""The mixed-list fix must not change the two cases that already worked."""

    first = tmp_path / "a.txt"
    first.write_text("alpha\n", encoding="utf-8")
    second = tmp_path / "b.txt"
    second.write_text("beta\n", encoding="utf-8")
    assert list(_iter_training_texts([str(first), str(second)])) == ["alpha", "beta"]
    assert list(_iter_training_texts(["one", "two"])) == ["one", "two"]


def test_a_suite_where_every_example_failed_is_not_reported_as_benchmarked() -> None:
    r"""
    Missing tokenizers used to yield "0 of 3 correct, BENCHMARKED".

    The blanket `except` block was right -- one flaky example should not abort the whole suite
    -- but a run in which no example succeeded means the harness itself is broken, and a
    confident zero is worse than admitting that nothing was measured.
    """

    def missing_tokenizer(_prompt: str) -> str:
        raise ValueError("a tokenizer is required for generative evaluation")

    result = evaluate_reasoning(
        "knowledge", missing_tokenizer, [{"prompt": f"q{i}", "answer": "1"} for i in range(3)]
    )
    assert result.total == 3 and result.correct == 0
    assert result.status == "UNMEASURED"
    assert all(row["error"] is not None for row in result.examples)


def test_a_partly_failing_suite_still_reports_what_it_measured() -> None:
    r"""A successful example means the suite ran; downgrading it would also be a lie."""

    def flaky(prompt: str) -> str:
        if prompt.endswith("0"):
            raise RuntimeError("transient decode failure")
        return "42"

    examples = [
        {"prompt": "p0", "answer": "42"},
        {"prompt": "p1", "answer": "42"},
        {"prompt": "p2", "answer": "42"},
    ]
    result = evaluate_reasoning("knowledge", flaky, examples)
    assert result.correct == 2
    assert result.status == "BENCHMARKED"


def test_a_suite_the_model_merely_answers_wrong_is_still_benchmarked() -> None:
    r"""A zero from real answers is a measurement; a zero from a crash is not."""

    result = evaluate_reasoning("knowledge", lambda _p: "7", [{"prompt": "a", "answer": "1"}] * 2)
    assert result.correct == 0 and result.status == "BENCHMARKED"


def test_an_empty_segment_list_means_one_document_not_no_documents() -> None:
    r"""
    `segment_ids: []` drops every segment id in the record.

    The packed window then trips its own length check with a message that names neither the
    record nor the cause.
    """

    packed = list(
        pack_sequences([{"input_ids": [10, 11, 12, 13], "segment_ids": []}], sequence_length=8)
    )[0]
    assert len(packed.segment_ids) == len(packed.input_ids)
    assert packed.segment_ids[:4] == [0, 0, 0, 0]


def test_a_segment_list_of_the_wrong_length_is_reported_against_its_record() -> None:
    r"""The length check must sit next to the record, not in the later packed window."""

    with pytest.raises(ValueError, match="segment ids for 3 tokens"):
        list(pack_sequences([{"input_ids": [1, 2, 3], "segment_ids": [0, 0]}], sequence_length=8))


def test_real_segment_ids_still_drive_the_document_boundaries() -> None:
    r"""The fix must leave the meaningful case alone."""

    packed = list(
        pack_sequences(
            [{"input_ids": [10, 11, 12, 13], "segment_ids": [0, 0, 1, 1]}], sequence_length=8
        )
    )[0]
    assert packed.segment_ids[:4] == [0, 0, 1, 1]


def _tiny_model() -> Any:
    from model.config import ModelConfig
    from model.core.model import nexusForCausalLM

    return nexusForCausalLM(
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


@pytest.mark.parametrize("payload", [[1, 2, 3], 42, "not a checkpoint"])
def test_a_checkpoint_holding_a_non_mapping_names_the_file(tmp_path: Path, payload: Any) -> None:
    r"""
    The loader is a trust boundary and passes garbage straight through.

    `load_state_dict` then raises torch's "Expected state_dict to be dict-like", a message that
    names neither the file nor what the checkpoint must contain. A bare `model.state_dict()` is
    still valid, so only things that are not mappings get rejected.
    """

    from training.checkpoint import load_checkpoint

    target = tmp_path / "model.pt"
    torch.save(payload, target)
    with pytest.raises(ValueError, match="not a state dict"):
        load_checkpoint(_tiny_model(), path=target)


def test_both_accepted_checkpoint_shapes_still_load(tmp_path: Path) -> None:
    r"""Both accepted checkpoint shapes, the bare state dict and the envelope with a 'model' key,
    still load."""

    from training.checkpoint import load_checkpoint

    model = _tiny_model()
    bare = tmp_path / "bare.pt"
    torch.save(model.state_dict(), bare)
    load_checkpoint(model, path=bare)

    envelope = tmp_path / "envelope.pt"
    torch.save({"model": model.state_dict()}, envelope)
    load_checkpoint(model, path=envelope)


def _linear_attention_module() -> Any:
    from model.attention import build_attention
    from model.config import AttentionConfig, ModelConfig, RecencyConfig

    return build_attention(
        ModelConfig(
            vocab_size=32,
            hidden_size=16,
            num_layers=1,
            num_attention_heads=2,
            shared_kv_heads=1,
            head_dimension=8,
            intermediate_size=32,
            max_context_length=32,
            attention=AttentionConfig(attention_type="linear"),
            recency=RecencyConfig(mode="none"),
        )
    )


@pytest.mark.parametrize(("query_length", "key_length"), [(0, 0), (0, 4), (4, 4)])
def test_linear_attention_survives_an_empty_query_or_key(
    query_length: int, key_length: int
) -> None:
    r"""
    The zero-token sequence used to raise IndexError from state construction.

    `torch.zeros_like(phi_k[:, :, 0])` indexes a zero-length axis, so degenerate input raises
    IndexError from inside the scan instead of returning the empty result the caller asked for.
    """

    batch, heads, kv_heads, head = 1, 2, 1, 8
    output = _linear_attention_module()._linear_attention(
        torch.randn(batch, heads, query_length, head),
        torch.randn(batch, kv_heads, key_length, head),
        torch.randn(batch, kv_heads, key_length, head),
        query_length,
        key_length,
        None,
    )
    assert output.shape == (batch, heads, query_length, head)


def test_a_packed_sequence_refuses_to_guess_the_attention_mask() -> None:
    r"""
    The mask decides which tokens are attended to, so its length must not be inferred.

    A longer mask is silently truncated, a shorter one silently zero-padded, and the record
    still looks valid. `labels` and `segment_ids` already reject that exact kind of mismatch.
    """

    from training.dataset import PackedSequence

    with pytest.raises(ValueError, match="attention_mask has 4 entries for 3 input_ids"):
        PackedSequence(input_ids=[1, 2, 3], attention_mask=[2, 0, 5, 9], labels=[1, 2, 3])
    with pytest.raises(ValueError, match="attention_mask has 1 entries for 3 input_ids"):
        PackedSequence(input_ids=[1, 2, 3], attention_mask=[1], labels=[1, 2, 3])


def test_a_decode_step_routes_the_same_way_at_any_batch_size() -> None:
    r"""
    The capacity rule is per sequence, not per batch.

    `uses_expert_choice` is asked the flat `batch * sequence` count while the line above asks
    `active_experts` by sequence length. So a one-token decode step flips from per-token top-k
    routing to capacity routing the moment a second sequence enters the batch, and tokens from
    different sequences compete for expert capacity -- so the same token with the same history
    returns different logits purely because of the batch.
    """

    from model.config import ModelConfig, MoEConfig
    from model.core.model import nexusForCausalLM

    torch.manual_seed(0)
    model = nexusForCausalLM(
        ModelConfig(
            vocab_size=32,
            hidden_size=16,
            num_layers=2,
            num_attention_heads=2,
            shared_kv_heads=1,
            head_dimension=8,
            intermediate_size=32,
            max_context_length=64,
            moe=MoEConfig(
                num_experts=4,
                route_mode="expert_choice",
                expert_choice_capacity_factor=1.25,
            ),
        )
    ).eval()
    mlp = model.transformer.layers[0].mlp
    assert mlp.uses_expert_choice(1) is False
    prompt = torch.randint(0, 32, (1, 5))
    other = torch.randint(0, 32, (1, 5))
    nxt = torch.tensor([[7]])
    with torch.no_grad():
        alone = model(prompt, use_cache=True, logits_to_keep=1).past_key_values
        together = model(
            torch.cat([prompt, other]), use_cache=True, logits_to_keep=1
        ).past_key_values
        first = model(nxt, past_key_values=alone, use_cache=True, logits_to_keep=1)
        pair = model(nxt.repeat(2, 1), past_key_values=together, use_cache=True, logits_to_keep=1)
    assert float((first.logits[0, -1] - pair.logits[0, -1]).abs().max()) < 1e-3


def test_an_agent_run_where_every_episode_crashed_is_unmeasured() -> None:
    r"""
    A 0.0 rate is a confident measurement of nothing -- but only when the harness runs.

    Every episode failing means the harness itself broke, not that a run scored zero, so the
    suite must read it as unmeasured.
    """

    from evaluation.agent import evaluate_agent_tasks

    def unreachable(_example: Any) -> Any:
        raise RuntimeError("inference server unreachable")

    result = evaluate_agent_tasks(unreachable, [{"id": str(i)} for i in range(5)])
    assert result.status == "UNMEASURED"
    assert result.total == 5
    assert all(trace["error"] is not None for trace in result.traces)


def test_a_coding_run_where_every_patch_failed_is_unmeasured() -> None:
    r"""The same rule applies to HumanEval-style harnesses."""

    from evaluation.coding import evaluate_humaneval_style

    def unreachable(*_args: Any) -> str:
        raise RuntimeError("inference server unreachable")

    result = evaluate_humaneval_style(
        unreachable,
        [{"id": str(i), "prompt": "p"} for i in range(5)],
        lambda _p, _c: True,
    )
    assert result.status == "UNMEASURED"
    assert result.total == 5


def test_a_coding_run_answered_wrongly_is_still_benchmarked() -> None:
    r"""A real zero is a measurement; a zero from a crash is not."""

    from evaluation.coding import evaluate_humaneval_style

    result = evaluate_humaneval_style(
        lambda _p: "x", [{"id": str(i), "prompt": "p"} for i in range(3)], lambda _p, _c: False
    )
    assert result.status == "BENCHMARKED" and result.passed == 0


def test_a_multiple_choice_record_needs_no_prompt_when_it_has_choices() -> None:
    r"""
    A line holding only choices is valid and must still be accepted.

    The fix that counts records as correct when they have neither prompt *nor* answer must not
    break the format that only lacks the prompt.
    """

    from evaluation.benchmark import _knowledge_prompt

    prompt, answer = _knowledge_prompt({"id": "mc", "choices": ["x", "y"], "answer": 1})
    assert prompt.endswith("Answer:")
    assert "A. x" in prompt and "B. y" in prompt
    assert answer == "B"


def test_a_record_with_neither_prompt_nor_choices_is_refused() -> None:
    r"""Nothing to ask and nothing to choose is a broken line, not a question."""

    from evaluation.benchmark import _knowledge_prompt

    with pytest.raises(ValueError, match="has none of"):
        _knowledge_prompt({"id": "empty"})


def test_repeating_a_prompt_does_not_leak_prefix_blocks() -> None:
    r"""
    Each repeated request leaks a block, until the pool runs out.

    `_store_prefix` keeps the old block and only publishes the entry when a new alias key
    appears. With repeated requests every alias already exists, so the entry is skipped and the
    just-taken reference is never released; `_evict_prefixes` cannot help because it only sees
    stored entries.
    """

    from inference.batching import GenerationRequest
    from inference.engine.engine import InferenceEngine
    from model.config import InferenceConfig, ModelConfig
    from model.core.model import nexusForCausalLM

    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=32,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=64,
        tie_embeddings=False,
        initializer_range=0.05,
    )
    engine = InferenceEngine(
        config,
        InferenceConfig(default_dtype="fp32", prefix_cache_enable=True, block_size=4),
        model=nexusForCausalLM(config).eval(),
        max_cache_blocks=12,
    )
    request = GenerationRequest("x", [1, 2, 3, 4, 5, 6, 7, 8], max_new_tokens=4, temperature=0.0)
    used = []
    for _ in range(8):
        engine.generate_batch([request])
        used.append(engine.cache_stats()["used_blocks"])
    assert used[-1] == used[0]
    assert engine.cache_stats()["prefix_hits"] == 7


def test_a_recycled_quantized_block_is_zeroed_and_its_scales_reset() -> None:
    r"""
    `pool[blocks]` is advanced indexing, so it writes into a copy.

    A reused block still holds the packed codes and scales of the previous sequence. The stale
    tail then widens `max_abs` at the next re-quantization, so with quantization enabled the
    same prompt yields different tokens depending on the history of block reuse.
    """

    sys.path.insert(0, str(Path(__file__).parent))
    from test_cov_kv_cache import _quantized_cache

    cache = _quantized_cache()
    cache.allocate(1)
    cache.append(0, 0, torch.randn(1, 3, 4), torch.randn(1, 3, 4))
    assert cache._pool[0].abs().sum() > 0
    cache._refcounts[0] = 0
    cache._free_blocks[0] = None

    assert cache._reserve(1) == [0]
    assert torch.equal(cache._pool[0], torch.zeros_like(cache._pool[0]))
    assert torch.all(cache._scales[0] == 1.0)


def test_batches_in_epoch_counts_replayed_batches(tmp_path: Path) -> None:
    r"""
    The counter is the anchor that a later resume replays from.

    Replayed batches consume an epoch but are not counted, so a checkpoint written after a
    resume records only the training after that. The next resume therefore replays too little,
    trains on data already seen and never reaches the end of the epoch. One resume cannot see
    this; the second one does.
    """

    from test_trainer import _resume_config, _ShuffledMapDataset

    from model.core.model import nexusForCausalLM
    from training.trainer.trainer import Trainer

    config = _resume_config(tmp_path / "run", max_steps=16, save_every_steps=0)
    trainer = Trainer(nexusForCausalLM(config.model), config, device="cpu")
    pulled: list[int] = []
    trainer.train(_ShuffledMapDataset(16, pulled), max_steps=4)
    trainer.train(_ShuffledMapDataset(16, pulled), max_steps=10, resume=True)
    after_first_resume = trainer.state.batches_in_epoch
    assert after_first_resume >= 10
    trainer.train(_ShuffledMapDataset(16, pulled), max_steps=16, resume=True)
    assert trainer.state.batches_in_epoch >= after_first_resume


def test_a_row_of_zero_key_starts_means_exactly_what_a_zero_key_offset_means() -> None:
    r"""
    `key_starts` smooths `key_offset`; it does not compete with it.

    An earlier report claimed these were two conflicting coordinate systems: one side passes a
    scalar `key_offset` with `position_ids` and no `key_starts` , which would put queries and
    keys on different axes. The engine never calls it that way. It assigns `key_offset = 0`
    exactly once and never assigns it otherwise, and it only leaves `key_starts` as None when no
    row has a non-zero retained start -- exactly the case where 0 is a genuine start for every
    row. The measurement that produced that conclusion hand-built that combination.

    This test pins the invariant as design standing on firm ground: where the two
    representations share a domain they must match exactly.
    """

    from model.attention import build_attention
    from model.config import AttentionConfig, ModelConfig, RecencyConfig

    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=32,
        attention=AttentionConfig(),
        recency=RecencyConfig(mode="log_distance"),
    )
    attention = build_attention(config)
    rows, heads, kv_heads, head, tokens = 3, 2, 1, 8, 6
    query = torch.randn(rows, heads, tokens, head)
    key = torch.randn(rows, kv_heads, tokens, head)
    value = torch.randn(rows, kv_heads, tokens, head)
    positions = torch.arange(tokens)[None, :].expand(rows, -1).contiguous()

    scalar = attention._biased_attention(
        query, key, value, None, 0.0, attention._attention_scale(query), 0, False, positions
    )
    per_row = attention._biased_attention(
        query,
        key,
        value,
        None,
        0.0,
        attention._attention_scale(query),
        0,
        False,
        positions,
        torch.zeros(rows, dtype=torch.long),
    )
    torch.testing.assert_close(scalar, per_row, rtol=0.0, atol=0.0)


def test_the_engine_only_skips_key_starts_when_every_row_starts_at_zero() -> None:
    r"""The condition the whole design relies on, pinned right where it is written."""

    import inspect

    from inference.engine.engine import InferenceEngine

    source = inspect.getsource(InferenceEngine)
    assert "key_offset = 0" in source
    assert "if not paged and any(starts):" in source
    assert source.count("key_offset = 0") == 1
    assert "key_offset = 0" in source and "key_offset ==" not in source.replace(
        "key_offset = 0", ""
    )


def test_log_distance_resolves_both_position_axes_onto_one_device() -> None:
    r"""
    Each position axis is cast to the device the other axis starts on.

    `queries` are moved to `key_positions.device` and `keys` to `query_positions.device` , both
    read before either moves, so the two land on different devices whenever the inputs differ.
    They only meet when the caller passes a single position, which is every engine call -- this
    bug never shows up in real runs. It shows up here: the `meta` device is this machine's
    second device, used the same way `tests/test_moe.py` uses it to make a genuine device
    mismatch.
    """

    from model.recency import RecencyPrior

    queries = torch.arange(4.0, device="meta")
    keys = torch.arange(4.0)
    distance = RecencyPrior.log_distance(queries, keys)
    assert distance.device == queries.device
    assert distance.shape == (1, 4, 4)

    on_cpu = RecencyPrior.log_distance(torch.arange(4.0), torch.arange(4.0))
    assert float(on_cpu[0, 3, 0]) == pytest.approx(
        float(torch.log1p(torch.tensor(3.0))), rel=0.0, abs=0.0
    )
    assert float(on_cpu[0].triu(1).abs().sum()) == 0.0


def test_an_expert_layer_step_wider_than_the_stack_is_refused() -> None:
    r"""
    `(index + 1) % step == 0` needs `step <= num_layers`.

    Beyond that, no layer is an expert layer anymore, so the model trains dense while
    `num_experts` , `route_bias_enable` and `prototype_repulsion_coef` are accepted and silently
    do nothing. Rejected, just like `ssm_layer_step` and `mtp_num_layers` , which are rejected
    for the same contradiction. The released fix shipped without any test touching the
    rejection, so this test exists.
    """

    from model.config import ModelConfig, MoEConfig

    with pytest.raises(ValueError, match="no layer would be an expert layer"):
        ModelConfig(
            vocab_size=32,
            hidden_size=16,
            num_layers=2,
            num_attention_heads=2,
            shared_kv_heads=1,
            head_dimension=8,
            intermediate_size=32,
            max_context_length=32,
            moe=MoEConfig(num_experts=4, expert_layer_step=3),
        )


class _SilentTokenizer:
    r"""Decodes to empty: the model only emits special tokens."""

    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1, 2, 3]

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        return ""


class _SilentModel:
    def eval(self) -> _SilentModel:
        return self

    def generate(self, ids: torch.Tensor, **_kwargs: Any) -> torch.Tensor:
        return torch.zeros(1, ids.size(1), dtype=torch.long)


def test_a_qa_row_with_no_answer_is_a_failed_example_not_an_empty_target() -> None:
    r"""
    `str(example.get("answer", ""))` scores a file with no answer as 1.0.

    With no answer the expected string is `""` , and a model that only emits special tokens also
    decodes to `""` , so a JSONL containing only prompts reports `exact_match: 1.0` and
    BENCHMARKED. That same reader also ignores `expected` , the spelling every other reader here
    accepts, so those lines are scored with `""` too. A broken line is a failed example, the way
    coding and reasoning harnesses have always treated a missing field as failure.
    """

    from evaluation.long_context import evaluate_long_document_qa

    rows = [{"id": f"r{i}", "prompt": "p"} for i in range(3)]
    result = evaluate_long_document_qa(_SilentModel(), _SilentTokenizer(), rows)
    assert result["status"] == "BENCHMARKED"
    assert result["examples"] == 0
    assert result["failed"] == 3
    assert "exact_match" not in result or result["exact_match"] == 0.0

    spelled = evaluate_long_document_qa(
        _SilentModel(), _SilentTokenizer(), [{"id": "r", "prompt": "p", "expected": "Paris"}]
    )
    assert spelled["status"] == "BENCHMARKED"
    assert spelled["examples"] == 1
    assert spelled["exact_match"] == 0.0


def test_the_decoder_manifest_accepts_every_spelling() -> None:
    r"""
    `_descriptor_dataset` accepts dataset/path/examples/records/data.

    A manifest written with `examples` measures nothing, while the other spellings still score
    the same file, so a run that has data can be reported as BENCHMARKED.
    """

    from evaluation.benchmark import _descriptor_dataset, _load_records

    for key in ("dataset", "path", "examples", "records", "data"):
        supplied = {key: [{"input_ids": [1, 2, 3]}]}
        assert _load_records(_descriptor_dataset(supplied)) == [{"input_ids": [1, 2, 3]}], key


def test_a_qa_manifest_is_read_through_the_same_key() -> None:
    r"""The QA branch reads `examples` directly, so a `records` manifest gives it nothing."""

    from evaluation.benchmark import _descriptor_dataset, _load_records

    supplied = {"evaluator": "qa", "records": [{"prompt": "p", "answer": "a"}]}
    assert _load_records(_descriptor_dataset(supplied)) == [{"prompt": "p", "answer": "a"}]


def test_a_probe_list_reports_its_own_status_not_the_suites() -> None:
    r"""
    `has_benchmarked_results` must treat a needle sweep as measured.

    A needle lookup returns a list, and the artifact keeps that shape, so a suite-level status
    check counts every successful probe sweep as unmeasured -- which is exactly what a newly
    added exit-code check would turn into a false failure.
    """

    from evaluation.benchmark import has_benchmarked_results

    assert has_benchmarked_results({"results": [[{"status": "BENCHMARKED"}]]})
    assert not has_benchmarked_results(
        {"results": [[{"status": "BENCHMARKED", "reason": "no generation budget remains"}]]}
    )
    assert not has_benchmarked_results({"results": [{"status": "BENCHMARKED"}]})
    assert has_benchmarked_results(
        {"results": [{"status": "BENCHMARKED", "examples": 3, "accuracy": 0.5}]}
    )
    assert not has_benchmarked_results({"results": []})


def _counted_config(**overrides: Any) -> Any:
    from model.config import ModelConfig

    base: dict[str, Any] = {
        "vocab_size": 32,
        "hidden_size": 16,
        "num_layers": 2,
        "num_attention_heads": 4,
        "shared_kv_heads": 2,
        "head_dimension": 8,
        "intermediate_size": 32,
        "max_context_length": 32,
    }
    base.update(overrides)
    return ModelConfig(**base)


def test_num_parameters_equals_the_parameters_that_exist() -> None:
    r"""
    The estimate must equal the exact count, otherwise reporting capacity is a guess.

    The attention block merges Q/K/V into one projection and attaches bias to `o_proj` per
    *hidden* channel, so the bias is `attention_width + 2 * kv_dimension + hidden_size` . Adding
    an extra copy of the query width makes every model's bias read higher than
    `num_attention_heads * head_dimension - hidden_size` per layer. The models without bias do
    not match exactly, so the sweep saw 79 of 106 configs off and none of the 94 configs without
    bias off.
    """

    from model.core.model import nexusForCausalLM

    for attention_bias in (True, False):
        config = _counted_config(attention_bias=attention_bias)
        real = sum(parameter.numel() for parameter in nexusForCausalLM(config).parameters())
        assert config.num_parameters == real, attention_bias


def test_num_parameters_counts_a_latent_kv_layer_too() -> None:
    r"""The latent branch splits its bias into four projections, not two."""

    from model.config import AttentionConfig
    from model.core.model import nexusForCausalLM

    config = _counted_config(
        attention_bias=True,
        attention=AttentionConfig(latent_kv_enable=True, kv_lora_rank=4, decoupled_head_dim=2),
    )
    real = sum(parameter.numel() for parameter in nexusForCausalLM(config).parameters())
    assert config.num_parameters == real


def test_expert_choice_honours_the_gate_normalization_knob() -> None:
    r"""
    `normalize_expert_weights` must mean the same under both routers.

    `_expert_choice_routing` re-normalizes by the mass a token receives regardless of the flag,
    so a configuration that asks for raw gate mass still gets a normalized mixture and no error:
    a knob that checks, is logged, and does nothing.
    """

    from model.moe.moe import MoEMLP

    kwargs = {
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_experts": 4,
        "route_mode": "expert_choice",
    }
    on = MoEMLP(normalize_expert_weights=True, **kwargs)
    off = MoEMLP(normalize_expert_weights=False, **kwargs)
    off.load_state_dict(on.state_dict())
    on.eval()
    off.eval()
    hidden = torch.randn(6, 8)
    assert on.uses_expert_choice(hidden.size(0))
    with torch.no_grad():
        _, _, _, token_ids, gates_on, _ = on._expert_choice_routing(hidden, False)
        _, _, _, off_ids, gates_off, _ = off._expert_choice_routing(hidden, False)
    assert torch.equal(token_ids, off_ids), "the flag must not change the assignment"

    def per_token_totals(gates: torch.Tensor) -> torch.Tensor:
        totals = torch.zeros(hidden.size(0)).index_add_(0, token_ids, gates)
        return totals[token_ids]

    ones = torch.ones_like(gates_on)
    assert torch.allclose(per_token_totals(gates_on), ones, atol=1e-5)
    assert not torch.allclose(per_token_totals(gates_off), ones, atol=1e-5)


def _shared_kv_cache(cls: Any, **kwargs: Any) -> Any:
    from inference.kv_cache import PagedKVCache

    cache_class = PagedKVCache if cls is None else cls
    return cache_class(
        num_layers=3, num_kv_heads=2, head_dimension=4, block_size=4, dtype=torch.float32, **kwargs
    )


def _layer_kv(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.randn(2, 3, 4, generator=generator),
        torch.randn(2, 3, 4, generator=generator),
    )


@pytest.mark.parametrize("quantized", [False, True])
def test_a_quantized_cache_refuses_an_alias_layer_append(quantized: bool) -> None:
    r"""
    The write-once-one-side rule must also hold for the quantized cache.

    `KVQuantizedCache.append` does not check groups, so in a cross-layer group an append by the
    alias layer replaces the owner layer's key: every reader in the group, including the owner,
    then sees another layer's history with no error.
    """

    from inference.kv_cache import KVQuantizedCache

    extra = {"quantization": "int8"} if quantized else {}
    control = _shared_kv_cache(KVQuantizedCache if quantized else None, **extra)
    control.configure_layer_groups(mapping={0: 0, 1: 0, 2: 0})
    control.allocate(1)
    control.append(0, 0, *_layer_kv(10))
    expected, _ = control.get(0, 0)

    cache = _shared_kv_cache(KVQuantizedCache if quantized else None, **extra)
    cache.configure_layer_groups(mapping={0: 0, 1: 0, 2: 0})
    cache.allocate(1)
    for layer in range(3):
        cache.append(0, layer, *_layer_kv(10 + layer))
    owner, _ = cache.get(0, 0)
    assert torch.allclose(owner, expected, atol=1e-2)
    assert torch.equal(cache.get(0, 2)[0], owner)
    assert cache.sequence_length(0) == 3


@pytest.mark.parametrize("quantized", [False, True])
def test_a_latent_cache_reads_every_token_it_stored(quantized: bool) -> None:
    r"""
    `get` on the latent cache returns `[width, tokens]` and tolerates an empty cache.

    The quantized build indexes the token axis of the `[1, T, W]` result, so a five-token
    sequence returns one token, and an empty sequence raises `IndexError` instead of returning
    an empty page. `get_batch` on that same cache is correct, so the two read paths diverge.
    """

    from inference.kv_cache import KVQuantizedCache

    extra = {"quantization": "int8"} if quantized else {}
    cache = _shared_kv_cache(
        KVQuantizedCache if quantized else None, latent_width=6, decoupled_width=2, **extra
    )
    cache.allocate(1)
    cache.append(0, 0, (torch.arange(6.0).reshape(6, 1).repeat(1, 5), torch.zeros(2, 5)))
    key, rope = cache.get(0, 0)
    assert key.shape == (6, 5)
    assert rope.shape == (2, 5)
    assert torch.allclose(key[:, 0], torch.arange(6.0), atol=0.05)
    assert cache.get(0, 0)[0].shape == key.shape

    empty = _shared_kv_cache(
        KVQuantizedCache if quantized else None, latent_width=6, decoupled_width=2, **extra
    )
    empty.allocate(1)
    assert empty.get(0, 0)[0].shape == (6, 0)


def test_a_latent_cache_writes_the_group_its_layer_belongs_to() -> None:
    r"""
    Latent pools are cut by group, like the shared KV pool.

    A latent append indexes by layer, so with two groups over three layers an alias layer writes
    into one slice and reads from another, and a layer index past `num_groups` raises
    `IndexError` on a perfectly valid config.
    """

    cache = _shared_kv_cache(None, latent_width=6, decoupled_width=2)
    cache.configure_layer_groups(mapping={0: 0, 1: 0, 2: 1})
    cache.allocate(1)
    for layer, value in ((0, 1.0), (2, 2.0)):
        payload = torch.full((6, 3), value)
        cache.append(0, layer, (payload, torch.full((2, 3), value)))
        gathered, _, _ = cache.get_batch([0], layer)
        assert torch.allclose(gathered[0, 0, 0], torch.tensor(value)), layer
    alias, _, _ = cache.get_batch([0], 1)
    assert torch.allclose(alias[0, 0, 0], torch.tensor(1.0))


def _multimodal_engine() -> Any:
    from inference.engine.engine import InferenceEngine
    from model.config import ModelConfig

    config = ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=64,
    )
    return InferenceEngine(config, tokenizer=None, device="cpu")


def _multimodal_request(prompt_ids: list[int], prefix: Any, **kwargs: Any) -> Any:
    from inference.batching import GenerationRequest

    return GenerationRequest(request_id="r", prompt_ids=prompt_ids, prefix_embeds=prefix, **kwargs)


def test_a_queued_request_with_a_video_prefix_is_not_served_without_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r"""
    Prefill tokens only read `prompt_ids`, so the prefix must be routed.

    `/v1/multimodal-completions` puts a request with `prefix_embeds` into the same queue that
    `engine.submit` serves, and the token path skips that field: the client gets a confident 200
    completion from a model that never saw the video. What is pinned here is precisely the
    input-condition part, because the argmax of an untrained model does not change when the
    input does.
    """

    torch.manual_seed(0)
    engine = _multimodal_engine()
    seen: list[torch.Tensor] = []
    original = engine.model.forward

    def spy(*args: Any, **kwargs: Any) -> Any:
        embeds = kwargs.get("inputs_embeds")
        if embeds is not None:
            seen.append(embeds.detach().clone())
        return original(*args, **kwargs)

    monkeypatch.setattr(engine.model, "forward", spy)
    prompt = [1, 2, 3]
    prefix = torch.full((1, 4, 16), 3.0)
    engine.generate_batch([_multimodal_request(prompt, prefix, max_new_tokens=2, temperature=0.0)])
    assert seen, "the model was never called with embeddings"
    assert seen[-1].size(1) == 4 + len(prompt)
    assert torch.allclose(seen[-1][0, :4].float(), prefix[0])


def test_the_multimodal_prefill_records_the_token_it_samples() -> None:
    r"""
    A bare assignment of `pending_token_id` drops the first generated token.

    It feeds the token back to the model without appending, so the result is the right sequence
    minus the first element, which is never streamed or stop-checked, and `max_new_tokens=0`
    still returns a token while the text path returns none.
    """

    torch.manual_seed(0)
    engine = _multimodal_engine()
    prompt = [1, 2, 3]
    generated = engine.generate_batch(
        [
            _multimodal_request(
                prompt, torch.full((1, 4, 16), 1.0), max_new_tokens=4, temperature=0.0
            )
        ]
    )[0]
    assert len(generated.generated_ids) == 4

    empty = engine.generate_batch(
        [_multimodal_request(prompt, torch.full((1, 4, 16), 1.0), max_new_tokens=0)]
    )[0]
    assert empty.generated_ids == []
    assert empty.finish_reason == "length"


def test_the_multimodal_path_runs_in_inference_mode() -> None:
    r"""
    That is the only forward path here missing the decorator.

    Once a previous request has allocated a paged pool, its tensors are inference tensors, and
    an in-place `cache.append` on a later call raises
    `Inplace update to inference tensor outside InferenceMode` : the endpoint works once per
    process and then breaks on every later call.
    """

    torch.manual_seed(0)
    engine = _multimodal_engine()
    prompt = [1, 2, 3]
    request = [
        _multimodal_request(prompt, torch.full((1, 4, 16), 1.0), max_new_tokens=3, temperature=0.0)
    ]
    first = engine.generate_batch(request)[0]
    second = engine.generate_batch(request)[0]
    assert first.generated_ids == second.generated_ids
    assert first.generated_ids


def test_generate_multimodal_serves_one_prompt_from_its_public_entry_point() -> None:
    r"""
    A one-prompt API goes through the multimodal batch and returns text.

    `generate_multimodal` builds a request and delegates, returning only the generated tokens
    concatenated onto the prompt shape. The prefix consumes context but occupies no position in
    the output.
    """

    torch.manual_seed(0)
    engine = _multimodal_engine()
    prompt = torch.tensor([[1, 2, 3]])
    prefix = torch.full((1, 4, 16), 1.5)
    output = engine.generate_multimodal(prompt, prefix, max_new_tokens=3, temperature=0.0)
    assert output.shape == (1, 6)


def test_generate_multimodal_rejects_a_malformed_prompt_or_prefix() -> None:
    r"""Shape errors are raised at the entry point, not thrown from inside a matmul."""

    import pytest as _pytest

    torch.manual_seed(0)
    engine = _multimodal_engine()
    prompt = torch.tensor([[1, 2, 3]])
    prefix = torch.full((1, 4, 16), 1.0)
    with _pytest.raises(ValueError, match="one prompt"):
        engine.generate_multimodal(torch.tensor([1, 2, 3]), prefix, max_new_tokens=1)
    with _pytest.raises(ValueError, match="prefix_embeds"):
        engine.generate_multimodal(prompt, torch.full((1, 4, 99), 1.0), max_new_tokens=1)
    with _pytest.raises(ValueError, match=r"\[1, tokens, hidden\]"):
        engine.generate_multimodal(prompt, torch.zeros(4, 16), max_new_tokens=1)


def test_a_multimodal_request_over_the_context_limit_is_reported_not_raised() -> None:
    r"""
    An oversized multimodal request returns a normal `context_length` result.

    The scheduler path reports an oversized prompt as a completed request with a reason; the
    batch path does the same for prefix + prompt + budget.
    """

    import inference.engine.engine as engine_module
    from model.config import ModelConfig

    config = ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=12,
    )
    engine = engine_module.InferenceEngine(config, tokenizer=None, device="cpu")
    prompt = list(range(8))
    request = _multimodal_request(prompt, torch.full((1, 4, 16), 1.0), max_new_tokens=6)
    result = engine.generate_batch([request])[0]
    assert result.finish_reason == "context_length"
    assert result.generated_ids == []


def test_a_prefix_that_pushes_over_the_context_limit_is_refused_by_the_prefill() -> None:
    r"""
    Prefill owns a budget that counts the prefix, which the pre-check does not see.

    The batch pre-check only counts prompt + budget. A request with a medium prompt whose video
    prefix pushes the total over the limit is blocked deeper, in `_prefill_multimodal` , and
    reported -- not raised as an error.
    """

    import inference.engine.engine as engine_module
    from model.config import ModelConfig

    config = ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=12,
    )
    engine = engine_module.InferenceEngine(config, tokenizer=None, device="cpu")
    request = _multimodal_request([1, 2, 3], torch.full((1, 8, 16), 1.0), max_new_tokens=4)
    result = engine.generate_batch([request])[0]
    assert result.finish_reason == "context_length"
    assert result.generated_ids == []


def test_generate_multimodal_falls_back_to_the_configured_defaults() -> None:
    r"""
    The scalar entry point fills missing sampling options from config.

    `max_new_tokens` /`temperature`/`top_p` are optional; when blank they come from the engine's
    `InferenceConfig` rather than a hidden default.
    """

    import inference.engine.engine as engine_module
    from model.config import InferenceConfig, ModelConfig

    config = ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=64,
    )
    engine = engine_module.InferenceEngine(
        config, InferenceConfig(max_new_tokens=3, temperature=0.0), tokenizer=None, device="cpu"
    )
    torch.manual_seed(0)
    prompt = torch.tensor([[1, 2, 3]])
    prefix = torch.full((1, 4, 16), 1.5)
    output = engine.generate_multimodal(prompt, prefix)
    assert output.shape == (1, 6)


def test_a_multimodal_request_with_no_prefix_is_refused_by_name() -> None:
    r"""
    The batch path exists for video prefixes, so a request without one is a caller error.

    Pushing it onto the token path would answer as if no prefix had been supplied; instead the
    batch path refuses and names it.
    """

    import pytest as _pytest

    engine = _multimodal_engine()
    request = _multimodal_request([1, 2, 3], None, max_new_tokens=1)
    with _pytest.raises(ValueError, match="multimodal generation requires prefix_embeds"):
        engine._generate_multimodal_batch([request])


def test_a_latent_model_serves_a_video_prefix() -> None:
    r"""
    The compressed-KV append branch of multimodal prefill runs.

    A latent model (MLA) caches a compressed pair rather than a key/value pair, so multimodal
    prefill has its own append branch. Nothing pins that the branch runs.
    """

    import inference.engine.engine as engine_module
    from model.config import AttentionConfig, ModelConfig, MoEConfig

    config = ModelConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=2,
        shared_kv_heads=1,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=64,
        moe=MoEConfig(num_experts=2),
        attention=AttentionConfig(latent_kv_enable=True, kv_lora_rank=8, decoupled_head_dim=4),
    )
    assert config.latent_kv_enabled
    engine = engine_module.InferenceEngine(config, tokenizer=None, device="cpu")
    torch.manual_seed(0)
    request = _multimodal_request(
        [1, 2, 3], torch.full((1, 4, 16), 1.5), max_new_tokens=3, temperature=0.0
    )
    result = engine.generate_batch([request])[0]
    assert result.finish_reason == "length"
    assert len(result.generated_ids) == 3


def test_an_epoch_budget_is_measured_on_the_epoch_loader_position(tmp_path: Path) -> None:
    r"""
    A replayed microbatch consumes an epoch, so it costs budget.

    The budget was compared only against the number of batches trained. A resuming epoch
    therefore goes deeper into the loader by `replay_batches` than an uninterrupted one: the
    crashing run trains a different slice of the corpus than the same run that did not crash,
    and the gap grows with each resume. What is compared here is the *lines* each run pulls,
    where the divergence shows plainly; the weights follow it.
    """

    from torch.utils.data import Dataset

    from model.config import TrainingConfig, nexusConfig
    from model.core.model import nexusForCausalLM
    from training.trainer.trainer import Trainer

    def build(name: str, **overrides: Any) -> nexusConfig:
        settings: dict[str, Any] = {
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "activation_checkpointing": False,
            "num_workers": 0,
            "mixed_precision": "none",
            "max_steps": 4,
            "warmup_steps": 0,
            "save_every_steps": 1,
            "log_every_steps": 0,
            "eval_every_steps": 0,
            "max_batches_per_epoch": 4,
            "checkpoint_dir": str(tmp_path / name),
        }
        settings.update(overrides)
        return nexusConfig(model=_counted_config(), training=TrainingConfig(**settings))

    class Recording(Dataset[dict[str, torch.Tensor]]):
        def __init__(self, count: int, pulled: list[int]) -> None:
            self.count = count
            self.pulled = pulled

        def __len__(self) -> int:
            return self.count

        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            self.pulled.append(index)
            ids = torch.full((1, 4), index, dtype=torch.long)
            return {"input_ids": ids, "labels": ids.clone()}

    reference_order: list[int] = []
    straight = Trainer(nexusForCausalLM(_counted_config()), build("straight"), device="cpu")
    straight.train(Recording(16, reference_order), max_steps=4)

    pulled: list[int] = []
    crashed = Trainer(nexusForCausalLM(_counted_config()), build("crashed"), device="cpu")
    phase_one = crashed.train(Recording(16, pulled), max_steps=2)
    resumed_pulled: list[int] = []
    Trainer(nexusForCausalLM(_counted_config()), build("crashed"), device="cpu").train(
        Recording(16, resumed_pulled), max_steps=4, resume=True
    )
    assert resumed_pulled[:2] == reference_order[:2]
    assert resumed_pulled[2:] == reference_order[2:]
    assert phase_one.global_step == 2


def test_a_record_with_no_text_key_is_named_rather_than_trained_as_empty() -> None:
    r"""
    `_mapping_text` returns `""`, and the packaging step drops the record entirely.

    A corpus written `question` /`answer` produces zero examples, so the run ends with
    `global_step=0` and no checkpoint -- indistinguishable from a run that finished. The
    tokenizer had already rejected that record and named it.
    """

    from training.dataset import iter_records

    with pytest.raises(ValueError, match="has none of 'text'"):
        list(iter_records([{"id": "r1", "question": "who wrote hamlet"}]))
    records = list(iter_records([{"id": "r1", "text": "who wrote hamlet"}]))
    assert records[0].text == "who wrote hamlet"


def test_the_hf_converter_names_the_hybrid_stack_it_cannot_read() -> None:
    r"""
    State-space layers have no source in the checkpoint, only attention.

    Every expected target is attention, so the schema check reports the hybrid case as a list of
    "missing" parameters -- reading like a model that does not match the schema, rather than a
    converter with nothing to read the mixer from. The rejection now says which is which before
    accepting any attention target.
    """

    from model.config import ModelConfig
    from model.core.model import nexusForCausalLM
    from model.loading import _nexus_moe_load_plan

    def build(ssm_layer_step: int) -> Any:
        return nexusForCausalLM(
            ModelConfig(
                vocab_size=32,
                hidden_size=16,
                num_layers=2,
                num_attention_heads=2,
                shared_kv_heads=1,
                head_dimension=8,
                intermediate_size=32,
                max_context_length=32,
                ssm_layer_step=ssm_layer_step,
            )
        )

    plan, _ = _nexus_moe_load_plan(build(0))
    assert plan
    with pytest.raises(ValueError, match="attention-only checkpoints"):
        _nexus_moe_load_plan(build(2))


def _softmax_layer(*, recency: bool, window: int | None, max_positions: int) -> Any:
    from model.attention import LensAttention
    from model.config import AttentionConfig, ModelConfig, RecencyConfig

    config = ModelConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=1,
        num_attention_heads=4,
        shared_kv_heads=2,
        head_dimension=8,
        intermediate_size=32,
        max_context_length=max_positions,
        embedding_dropout=0.0,
        residual_dropout=0.0,
        attention=AttentionConfig(use_sliding_window=window is not None, sliding_window=window),
        recency=RecencyConfig() if recency else RecencyConfig(mode="none"),
    )
    torch.manual_seed(1234)
    return LensAttention(config).eval()


def test_a_padding_mask_rank_does_not_decide_whether_the_recency_path_answers() -> None:
    r"""
    A wide-enough 3D padding mask is compared against a 512-row query block.

    The recency path splits queries into tiles; `_padding_keep` widens the 3D mask to the full
    query length and leaves 1D/2D masks on a broadcast axis of one. Slicing the query axis is
    necessary for the leading case and breaks broadcasting for the later one, so every prefill
    longer than a tile with a 3D mask -- a rank the class documents as supported -- raises a
    shape error. The answer must depend on what the mask says, not on how many dimensions it was
    written in.
    """

    length = 600
    layer = _softmax_layer(recency=True, window=None, max_positions=length)
    hidden = torch.randn(2, length, 32)
    keys = torch.ones(2, length, dtype=torch.bool)
    keys[1, -7:] = False
    per_query = keys[:, None, :].expand(2, length, length)
    reference = layer(hidden, attention_mask=keys[:, None, None])[0]
    for rank, written in ((2, keys), (3, per_query)):
        torch.testing.assert_close(
            layer(hidden, attention_mask=written)[0], reference, msg=f"rank {rank}"
        )
    out = layer(hidden, attention_mask=per_query)[0]
    assert not torch.allclose(out[1, keys[1].sum() - 1], out[1, 0])


def test_a_key_only_mask_survives_the_second_sliding_window_tile() -> None:
    r"""
    The local path slices the broadcast axis, so every tile after the first is empty.

    `_padding_keep` gives a key-only mask a query axis of one, and slicing `[start:stop]` on an
    axis of one with an offset past the first tile leaves nothing: sliding-window training with
    a 2D padded key mask that the engine generates raises an error past 2048 tokens, under a
    shape error that names neither the mask nor the file.
    """

    length = 2049
    layer = _softmax_layer(recency=False, window=64, max_positions=length)
    hidden = torch.randn(1, length, 32)
    reference = layer(hidden, attention_mask=torch.ones(1, length, dtype=torch.bool))[0]
    torch.testing.assert_close(
        layer(hidden, attention_mask=torch.ones(length, dtype=torch.bool))[0], reference
    )
    keys = torch.ones(1, length, dtype=torch.bool)
    keys[0, -9:] = False
    padded_reference = layer(hidden, attention_mask=keys[:, None, None])[0]
    torch.testing.assert_close(layer(hidden, attention_mask=keys)[0], padded_reference)


def test_a_resume_refuses_a_checkpoint_saved_by_another_schedule(tmp_path: Path) -> None:
    r"""
    Two schedules load into each other with no objection.

    `Optimizer.load_state_dict` maps state by index and never looks at the class, so AdamW
    moment tensors fall into an SGD optimizer like ordinary attributes nobody reads.
    `LRScheduler` restores `last_epoch` onto whatever object it is called on, and `base_lrs` are
    not part of that state, so a StepLR resuming from a LambdaLR checkpoint continues on a
    different curve -- five times smaller after one step in the replay. Class names and base
    learning rates are written at every save; nothing reads them.
    """

    from model.core.model import nexusForCausalLM
    from training.checkpoint import load_checkpoint as restore_checkpoint
    from training.checkpoint import save_checkpoint

    def build(optimizer_name: str, schedule_name: str) -> tuple[Any, Any]:
        params = list(nexusForCausalLM(_counted_config()).parameters())
        optimizer = (
            torch.optim.AdamW(params, lr=3e-4)
            if optimizer_name == "adamw"
            else torch.optim.SGD(params, lr=3e-4)
        )
        schedule = (
            torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 0.5**step)
            if schedule_name == "lambda"
            else torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        )
        return optimizer, schedule

    source_model = nexusForCausalLM(_counted_config())
    source, source_schedule = build("adamw", "lambda")
    path = save_checkpoint(
        source_model,
        checkpoint_dir=tmp_path,
        step=4,
        optimizer=source,
        scheduler=source_schedule,
    )

    same_optimizer, same_schedule = build("adamw", "lambda")
    assert (
        restore_checkpoint(
            nexusForCausalLM(_counted_config()),
            path=path,
            optimizer=same_optimizer,
            scheduler=same_schedule,
        ).path
        == path
    )

    def resume(optimizer_name: str, schedule_name: str) -> None:
        optimizer, schedule = build(optimizer_name, schedule_name)
        restore_checkpoint(
            nexusForCausalLM(_counted_config()),
            path=path,
            optimizer=optimizer,
            scheduler=schedule,
        )

    with pytest.raises(ValueError, match="scheduler does not match"):
        resume("adamw", "step")
    with pytest.raises(ValueError, match="optimizer does not match"):
        resume("sgd", "lambda")


def _slot_engine() -> Any:
    from inference.engine.engine import InferenceEngine
    from model.config import ModelConfig

    return InferenceEngine(
        ModelConfig(
            vocab_size=64,
            hidden_size=16,
            num_layers=2,
            num_attention_heads=2,
            shared_kv_heads=1,
            head_dimension=8,
            intermediate_size=32,
            max_context_length=64,
        ),
        tokenizer=None,
        device="cpu",
    )


def _slot_request(name: str) -> Any:
    from inference.batching import GenerationRequest

    return GenerationRequest(
        request_id=name, prompt_ids=[1, 2, 3], max_new_tokens=2, temperature=0.0
    )


def _failing_allocate(engine: Any, *, fail_on: int) -> Any:
    r"""
    The id leaves the counter before the row after it exists.

    Growing the state table is the only step of an allocation that can fail under memory
    pressure. The id was spent when that happened and nothing returns it, so a workload under
    enough pressure loses a row per failed request until there are no rows left for requests
    that should have fit -- an outage lasting longer than the pressure that caused it. The id
    also cannot go back to an empty list: a slot on that list is a slot whose row was already
    allocated, and the next caller takes it and writes into a row the cache never grew to.
    """

    real = engine.cache.allocate
    calls = {"n": 0}

    def allocate(num_sequences: int) -> Any:
        calls["n"] += 1
        if calls["n"] == fail_on:
            raise MemoryError("simulated host OOM while growing the state table")
        return real(num_sequences)

    return allocate


def test_a_failed_row_growth_does_not_consume_a_sequence_id() -> None:
    r"""
    The allocation runs outside the `try` block that completes the future with an error.

    A MemoryError there escapes the scheduler loop, so the thread dies and every request queued
    after that error waits on a future nothing completes -- the replay hangs at
    `result(timeout=30)` instead of returning an error. Requests that cannot get a row
    eventually fail themselves and the worker continues with the prepared requests.
    """

    engine = _slot_engine()
    batch = [_slot_request(f"r{index}") for index in range(3)]
    engine.cache.allocate = _failing_allocate(engine, fail_on=3)
    with pytest.raises(MemoryError):
        engine.generate_batch(batch)
    assert engine._free_sequence_slots == [] or all(
        slot < engine._next_sequence_id for slot in engine._free_sequence_slots
    )
    assert engine._next_sequence_id == 2
    assert sorted(engine._free_sequence_slots) == [0, 1]
    engine.cache.allocate = engine.cache.__class__.allocate.__get__(engine.cache)
    assert engine.generate_batch([_slot_request("after")])[0].generated_ids


def test_a_failed_row_growth_in_the_scheduler_does_not_take_the_worker_down() -> None:
    r"""
    `.float()` does nothing on fp32 input, so it returns the very same tensor.

    The chain squares in place with `values.pow_(2)` and takes the coefficient with `mul_` to
    avoid a temporary allocation. On fp32 input `values` *is* the caller's activation, so the
    in-place square turns every later residual into `x^2` : same shape, same dtype, no error,
    and the loss still decreases. The upcast copy is the only buffer this call overwrites, and
    that is what the `owned` check decides.
    """

    engine = _slot_engine()
    engine._start_scheduler()
    try:
        engine.cache.allocate = _failing_allocate(engine, fail_on=2)
        first = engine.submit(_slot_request("first"))
        second = engine.submit(_slot_request("second"))
        assert first.result(timeout=60).generated_ids
        with pytest.raises(MemoryError):
            second.result(timeout=60)
        engine.cache.allocate = engine.cache.__class__.allocate.__get__(engine.cache)
        assert engine.submit(_slot_request("third")).result(timeout=60).generated_ids
        assert engine._scheduler_thread is not None
        assert engine._scheduler_thread.is_alive()
    finally:
        engine._scheduler_stop.set()


def test_shift_rms_norm_does_not_write_into_the_activation_it_was_given() -> None:
    r"""
    The extra recency mask is the biggest temporary in a long prefill.

    `_biased_attention` walks the query axis tile by tile and, with no sliding window, gives
    SDPA the whole key axis per tile: a float `[tile, key_length]` mask with everything past the
    tile's causality boundary filled `-inf` . That is `query_length * key_length` computations
    when the causal triangle is only half. The windowed branch already trims to
    `min(key_length, index_offset + query_stop)` ; this test pins that the windowless branch
    does the same, and that trimming does not touch any scored point that can see it.
    """

    from model.normalization import RMSNorm, ShiftRMSNorm

    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        layer = ShiftRMSNorm(8).to(dtype)
        values = torch.randn(3, 5, 8, dtype=dtype)
        keep = values.clone()
        got = layer(values)
        assert torch.equal(values, keep), dtype
        assert got.dtype == dtype, dtype
        source = keep.float()
        centered = source - source.mean(dim=-1, keepdim=True)
        power = source.pow(2).mean(dim=-1, keepdim=True)
        want = (layer.weight.float() * (centered * torch.rsqrt(power + layer.eps))).to(dtype)
        torch.testing.assert_close(got, want, msg=f"dtype {dtype}")

    norm = RMSNorm(8)
    values = torch.randn(2, 3, 8)
    keep = values.clone()
    torch.testing.assert_close(norm(values), norm(keep))


def _recency_layer(**attention: Any) -> Any:
    from model.attention import build_attention
    from model.config import AttentionConfig, ModelConfig, RecencyConfig

    return build_attention(
        ModelConfig(
            vocab_size=32,
            hidden_size=32,
            num_layers=1,
            num_attention_heads=4,
            shared_kv_heads=2,
            head_dimension=8,
            intermediate_size=32,
            max_context_length=4096,
            attention=AttentionConfig(**attention),
            recency=RecencyConfig(mode="log_distance"),
        )
    )


def test_a_recency_prefill_tile_only_scores_the_keys_causality_lets_it_read() -> None:
    r"""
    Trimming must not drop a key the softmax is allowed to read.

    An independent recomputation using the same attention, without tiling and without trimming,
    is the only reference that catches a trim that shortened and dropped a key: a dropped key is
    simply absent from the softmax, and the result is still a plausible weighted average.
    """

    layer = _recency_layer()
    layer.eval()
    query_length = 1300
    query = torch.randn(1, 4, query_length, 8, generator=torch.Generator().manual_seed(0))
    key = torch.randn(1, 2, query_length, 8, generator=torch.Generator().manual_seed(1))
    value = torch.randn(1, 2, query_length, 8, generator=torch.Generator().manual_seed(2))

    widths: list[int] = []
    original = layer._sdpa

    def spy(q, k, v, keep, dropout_p, scale, *, is_causal):  # noqa: ANN001
        widths.append(int(k.size(2)))
        return original(q, k, v, keep, dropout_p, scale, is_causal=is_causal)

    layer._sdpa = spy  # type: ignore[method-assign]
    try:
        with torch.no_grad():
            tiled = layer._biased_attention(
                query, key, value, None, 0.0, layer._attention_scale(query), 0, False, None
            )
    finally:
        del layer._sdpa  # type: ignore[attr-defined]

    assert widths == [512, 1024, 1300], widths
    assert widths[-1] == query_length

    import model.attention.core_kernels as attention_module

    tile = attention_module._RECENCY_QUERY_TILE
    attention_module._RECENCY_QUERY_TILE = query_length
    try:
        with torch.no_grad():
            untiled = layer._biased_attention(
                query, key, value, None, 0.0, layer._attention_scale(query), 0, False, None
            )
    finally:
        attention_module._RECENCY_QUERY_TILE = tile
    torch.testing.assert_close(tiled, untiled, rtol=0.0, atol=1e-5)


def test_the_clipped_tile_span_matches_a_dense_reference_over_the_same_history() -> None:
    r"""A reproducible case (query, key, value, blocked) for the fallback branch."""

    from model.utils import _repeat_kv

    layer = _recency_layer()
    layer.eval()
    length = 1200
    hidden = torch.randn(1, length, 32, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        produced = layer(hidden, use_cache=True)[0]
        query, key, value = layer._project(hidden, contiguous_value=True)
        keys = _repeat_kv(key, layer.repetitions)
        values = _repeat_kv(value, layer.repetitions)
        scores = torch.matmul(query, keys.transpose(-2, -1)) * layer._attention_scale(query)
        positions = torch.arange(length)
        future = positions[None, :] > positions[:, None]
        scores = scores + layer.recency.bias(positions.unsqueeze(0), positions, dtype=scores.dtype)
        attended = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1) @ values
        reference = layer._project_output(attended)
    assert float((produced - reference).abs().max().detach()) < 1e-5


def _manual_case(dtype: torch.dtype, additive: bool) -> tuple[Any, ...]:
    r"""
    `use_flash_attention=False` (the released pilot config) runs this path.

    It merges the mask into the score matrix non-in-place, builds an additional boolean matrix
    just to reduce it to a per-row flag, and negates that boolean matrix in the process. That is
    two temporaries of full size per layer per tile, on the largest tensor the stack holds.
    In-place merging is only allowed to change the answer if the buffer is shared with the
    caller, so this test pins both the numbers and the fact that it does not write into what the
    caller passed.
    """

    generator = torch.Generator().manual_seed(11)
    query = torch.randn(2, 4, 6, 8, dtype=dtype, generator=generator)
    key = torch.randn(2, 2, 9, 8, dtype=dtype, generator=generator)
    value = torch.randn(2, 2, 9, 8, dtype=dtype, generator=generator)
    blocked = torch.rand(2, 4, 6, 9, generator=generator) < 0.4
    blocked[0, 0, 0, :] = True
    blocked[0, 0, 1, :] = False
    if additive:
        blocked = torch.where(
            blocked,
            torch.full((), float("-inf"), dtype=dtype),
            torch.zeros((), dtype=dtype),
        )
    return query, key, value, blocked


@pytest.mark.parametrize("additive", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_numeric_attention_fallback_matches_a_naive_reference(
    dtype: torch.dtype, additive: bool
) -> None:
    r"""
    The numeric fallback branch merges the mask into a buffer, and the backward reads a number.

    `use_flash_attention: false` is what the released pilot config sets, so this path runs in
    training too. In-place *score* merging is safe -- the backward of `matmul` needs its inputs
    while a scalar multiplication needs nothing -- but the all-empty-rows rule overwrites the
    softmax output itself, the thing `SoftmaxBackward` reads. Doing that in place raises "one of
    the variables needed for gradient computation has been modified by an inplace operation"
    right at the first backward, so that rule lives outside, and this test pins both the forward
    and the gradient it produces.
    """

    from model.attention.core import _AttentionCore
    from model.utils import _repeat_kv

    layer = _recency_layer(use_flash_attention=False)
    layer.repetitions = 2
    query, key, value, blocked = _manual_case(dtype, additive)
    kept = (query.clone(), key.clone(), value.clone(), blocked.clone())

    with torch.no_grad():
        got = _AttentionCore._manual_attention(layer, query, key, value, blocked, 0.125, 0.0)

        repeated_key = _repeat_kv(kept[1], 2)
        repeated_value = _repeat_kv(kept[2], 2)
        scores = torch.matmul(kept[0], repeated_key.transpose(-2, -1)) * 0.125
        if additive:
            hidden = kept[3] > torch.finfo(scores.dtype).min
            scores = scores + kept[3].to(scores.dtype)
        else:
            hidden = kept[3].logical_not()
            scores = scores.masked_fill(kept[3], torch.finfo(scores.dtype).min)
        probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(dtype)
        probabilities = probabilities.masked_fill(~hidden.any(dim=-1, keepdim=True), 0.0)
        want = torch.matmul(probabilities, repeated_value)

    torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)
    assert torch.count_nonzero(got[0, 0, 0]) == 0
    for before, after in zip(kept, (query, key, value, blocked), strict=True):
        assert torch.equal(before, after)


def test_the_recency_fallback_attention_keeps_its_gradient() -> None:
    r"""
    A region opened for this device must not decide the dtype of another device.

    The autocast helper asks whether autocast is on for CUDA, then CPU, and answers with
    whichever region is open. The residual line is then cast to that dtype even when the model
    lives on the other device, so the next fp32 projection receives a Half input and raises an
    error.
    """

    from model.attention.core import _AttentionCore
    from model.utils import _repeat_kv

    def naive(query, key, value, blocked, scale):
        r"""Tests for the shared sampling utilities."""

        floor = torch.finfo(torch.float32).min
        scores = torch.matmul(query, key.transpose(-2, -1)) * scale
        if blocked.dtype == torch.bool:
            visible = blocked.logical_not()
            scores = scores.masked_fill(blocked, floor)
        else:
            visible = blocked > floor
            scores = scores + blocked.to(scores.dtype)
        empty_rows = ~visible.any(dim=-1, keepdim=True)
        scores = scores.masked_fill(empty_rows, 0.0)
        probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        probabilities = probabilities.masked_fill(empty_rows, 0.0)
        return torch.matmul(probabilities, value)

    layer = _recency_layer(use_flash_attention=False)
    layer.repetitions = 1
    generator = torch.Generator().manual_seed(6)
    query = torch.randn(2, 4, 6, 8, generator=generator)
    key = _repeat_kv(torch.randn(2, 2, 9, 8, generator=generator), 2)
    value = _repeat_kv(torch.randn(2, 2, 9, 8, generator=generator), 2)
    blocked = torch.rand(2, 4, 6, 9, generator=generator) < 0.4
    blocked[0, 0, 0, :] = True
    scale = 0.125

    gradients = []
    for implementation in (
        lambda q, b: naive(q, key, value, b, scale),
        lambda q, b: _AttentionCore._manual_attention(layer, q, key, value, b, scale, 0.0),
    ):
        current = query.clone().requires_grad_(True)
        for mask in (blocked, torch.where(blocked, float("-inf"), 0.0)):
            output = implementation(current, mask)
            assert torch.isfinite(output).all()
            output.pow(2).mean().backward()
            assert current.grad is not None
            gradients.append(current.grad.detach().clone())
            current.grad = None
    for index in range(2):
        torch.testing.assert_close(
            gradients[2 + index], gradients[index], rtol=0.0, atol=0.0, equal_nan=True
        )

    trainable = _recency_layer(use_flash_attention=False)
    trainable.train()
    hidden = torch.randn(2, 9, 32, requires_grad=True, generator=torch.Generator().manual_seed(4))
    trainable(hidden, use_cache=False)[0].pow(2).mean().backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    for parameter in trainable.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


def test_the_autocast_dtype_is_read_for_the_device_of_the_tensor() -> None:
    r"""The formula written, assembled entirely in non-in-place form."""

    from model.utils import autocast_dtype

    assert autocast_dtype(torch.float32, "cpu") == torch.float32
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert autocast_dtype(torch.float32, "cpu") == torch.bfloat16
        assert autocast_dtype(torch.float32, "cuda") == torch.float32
