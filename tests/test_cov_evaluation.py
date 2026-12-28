r"""
Tests the behavior of the ``evaluation/`` paths the test suite has never run.

Every test here asserts something that can be wrong: a check must reject, a
status must keep ``BENCHMARKED`` because nothing was measured, or a metric
must come out exactly the value the harness reports. No test exists only to
raise the line count.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from evaluation.agent import evaluate_agent_tasks
from evaluation.benchmark import (
    _descriptor_dataset,
    _descriptor_evaluator,
    _has_benchmark_evidence,
    _jsonable,
    _knowledge_prompt,
    _load_records,
    _run_builtin,
    _validated_result,
    run_evaluation,
)
from evaluation.coding import evaluate_swebench_style
from evaluation.long_context import (
    _context_limit,
    _decode_output,
    _encode_prompt,
    _generation_budget,
    evaluate_long_document_qa,
    evaluate_needle_retrieval,
    evaluate_repository_analysis,
    make_needle_prompt,
)
from evaluation.perplexity import evaluate_perplexity
from evaluation.reasoning import (
    evaluate_gsm8k_style,
    evaluate_math_cot,
    evaluate_math_style,
    evaluate_reasoning,
)
from model.config import AttentionConfig, ModelConfig, MoEConfig, RecencyConfig, nexusConfig


def _config() -> Any:
    r"""A small pilot config used by the evaluation tests."""

    return nexusConfig(
        name="colab-pilot",
        model=ModelConfig(
            vocab_size=16384,
            hidden_size=768,
            num_layers=8,
            num_attention_heads=12,
            shared_kv_heads=4,
            head_dimension=64,
            intermediate_size=2048,
            max_context_length=2048,
            tie_embeddings=True,
            attention=AttentionConfig(scoring="lens_dot", key_lens=True, lens_gate=False),
            recency=RecencyConfig(mode="log_distance"),
            moe=MoEConfig(num_experts=2, dense_layers=tuple(range(8))),
        ),
    )


def _checkpoint(tmp_path: Path) -> Path:
    path = tmp_path / "model.pt"
    path.touch()
    return path


def _report(artifact: dict[str, Any], name: str) -> dict[str, Any]:
    return next(item for item in artifact["results"] if item["name"] == name)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


class _RecordingTokenizer:
    r"""Records every prompt the harness builds so the test can assert on it."""

    pad_token_id = 0

    def __init__(self, *, decode: str = "4", encode: Any = None) -> None:
        self.prompts: list[str] = []
        self._decode = decode
        self._encode = encode or (lambda _text: [1, 2])

    def encode(self, text: str, add_special_tokens: bool = False, **_: Any) -> Any:
        self.prompts.append(text)
        return self._encode(text)

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        return self._decode


def _install_runtime(
    monkeypatch: pytest.MonkeyPatch,
    *,
    model: Any = None,
    max_context: int = 128,
    tokenizer: _RecordingTokenizer | None = None,
    decode: str = "4",
    encode: Any = None,
) -> _RecordingTokenizer:
    r"""Replaces the engine and tokenizer that ``run_evaluation`` will load."""

    import inference.engine.engine as engine_module
    import training.tokenizer as tokenizer_module
    from inference.batching import GenerationResult

    active = (
        tokenizer if tokenizer is not None else _RecordingTokenizer(decode=decode, encode=encode)
    )

    class _Engine:
        inference_config = SimpleNamespace(max_new_tokens=1, temperature=0.0, top_p=1.0)

        def __init__(self) -> None:
            self.model = model
            self.max_context = max_context

        def generate_batch(self, requests: Any) -> Any:
            return [
                GenerationResult(request.request_id, list(request.prompt_ids), [2], "length", {})
                for request in requests
            ]

    monkeypatch.setattr(engine_module, "InferenceEngine", lambda *_a, **_k: _Engine())
    monkeypatch.setattr(tokenizer_module, "load_tokenizer", lambda _p: active)
    return active


class _UniformModel(torch.nn.Module):
    r"""The next-token logits are uniform, so the true NLL equals ``log(vocab)``."""

    def __init__(self, vocab: int = 8) -> None:
        super().__init__()
        self.vocab = vocab
        self.calls = 0

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        self.calls += 1
        return SimpleNamespace(logits=torch.zeros(*input_ids.shape, self.vocab))


class _EchoModel:
    r"""A substitute causal LM that appends a token to any prompt it receives."""

    def __init__(self, token: int = 4) -> None:
        self.token = token
        self.calls = 0

    def eval(self) -> _EchoModel:
        return self

    def generate(self, prompt: torch.Tensor, **_kwargs: Any) -> torch.Tensor:
        self.calls += 1
        return torch.cat((prompt, torch.full((1, 1), self.token, dtype=torch.long)), dim=1)


class _WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True, **_: Any) -> list[int]:
        return [1 + (sum(map(ord, word)) % 60) for word in text.split()] or [1]

    def decode(self, ids: Any, **_: Any) -> str:
        return "answer"


def test_agent_harness_scores_selection_separately_from_completion() -> None:
    r"""
    Selecting tools and completing tasks are two different questions.

    A run where the agent picks the right tool on some episodes but completes
    only some tasks must report two independent rates, not one blended number
    that hides the weaker of the two.
    """

    def run_episode(example: dict[str, Any]) -> dict[str, Any]:
        return example["episode"]

    result = evaluate_agent_tasks(
        run_episode,
        [
            {"id": "both", "episode": {"task_completed": True, "tool_selection_correct": True}},
            {
                "id": "wrong-tool",
                "episode": {"task_completed": True, "tool_selection_correct": False},
            },
            {"id": "no-selection", "episode": {"task_completed": False}},
        ],
    )
    assert result.status == "BENCHMARKED"
    assert result.total == 3
    assert result.completed == 2
    assert result.task_completion_rate == pytest.approx(2 / 3)
    assert result.tool_selection_accuracy == pytest.approx(0.5)
    assert [trace["id"] for trace in result.traces] == ["both", "wrong-tool", "no-selection"]


def test_agent_harness_records_a_crashed_episode_and_keeps_scoring() -> None:
    r"""A crashed episode is a scored failure, not a collapsed suite."""

    def run_episode(example: dict[str, Any]) -> dict[str, Any]:
        if example["id"] == "explodes":
            raise RuntimeError("transport closed")
        return {"task_completed": True, "tool_selection_correct": True}

    result = evaluate_agent_tasks(run_episode, [{"id": "ok"}, {"id": "explodes"}, {"id": "ok-2"}])
    assert result.status == "BENCHMARKED"
    assert result.total == 3
    assert result.completed == 2
    assert result.task_completion_rate == pytest.approx(2 / 3)
    assert result.tool_selection_accuracy == pytest.approx(1.0)
    assert "result" in result.traces[0]
    assert result.traces[1] == {"id": "explodes", "error": "RuntimeError: transport closed"}


def test_swebench_harness_distinguishes_a_rejected_patch_from_a_crash() -> None:
    r"""
    A tool-reported rejection and an exception are two different kinds of failure.

    Merging them would let a harness that never ran the patch look like one
    that ran and had the patch rejected.
    """

    def run_patch(example: dict[str, Any]) -> dict[str, Any]:
        if example["instance_id"] == "crash":
            raise RuntimeError("apply failed")
        if example["instance_id"] == "rejected":
            return {"passed": False, "error": "tests failed"}
        return {"passed": True}

    result = evaluate_swebench_style(
        run_patch, [{"instance_id": "ok"}, {"instance_id": "rejected"}, {"instance_id": "crash"}]
    )
    assert result.status == "BENCHMARKED"
    assert (result.suite, result.passed, result.total) == ("SWE-bench-style", 1, 3)
    assert result.details[0]["error"] is None
    assert result.details[1]["error"] == "tests failed"
    assert result.details[2]["error"] == "RuntimeError: apply failed"
    assert [detail["instance_id"] for detail in result.details] == ["ok", "rejected", "crash"]


def test_reasoning_scores_a_broken_example_wrong_instead_of_aborting() -> None:
    r"""A malformed record is a wrong answer, and the reason is kept."""

    def answer_model(prompt: str) -> str:
        if "explode" in prompt:
            raise RuntimeError("generation exploded")
        return "4"

    result = evaluate_reasoning(
        "gsm8k",
        answer_model,
        [
            {"id": "ok", "prompt": "2+2", "answer": "4"},
            {"id": "malformed"},
            {"id": "explodes", "prompt": "explode", "answer": "4"},
        ],
    )
    assert result.status == "BENCHMARKED"
    assert (result.correct, result.total) == (1, 3)
    assert result.examples[0] == {
        "id": "ok",
        "correct": True,
        "actual": "4",
        "error": None,
        "reasoning": None,
    }
    assert result.examples[1]["error"] == "KeyError: 'prompt'"
    assert result.examples[1]["actual"] == ""
    assert result.examples[2]["error"] == "RuntimeError: generation exploded"


def test_named_reasoning_suites_report_their_own_suite_and_score_answers() -> None:
    r"""Each wrapper must carry its own suite name, not the caller's default."""

    gsm8k = evaluate_gsm8k_style(lambda _p: "4", [{"prompt": "2+2", "answer": "4"}])
    math = evaluate_math_style(lambda _p: " 4 ", [{"prompt": "2+2", "answer": "4"}])
    assert gsm8k.suite == "GSM8K-style"
    assert math.suite == "MATH-style"
    assert (gsm8k.correct, math.correct) == (1, 1)
    assert gsm8k.status == math.status == "BENCHMARKED"


def test_math_cot_scores_the_answer_section_not_the_whole_generation() -> None:
    r"""
    CoT grading must read the answer markers, not the reasoning.

    Falling back to a direct comparison would misgrade every correctly formatted
    reasoning string and report the suite as broken at 0.
    """

    generation = "<reasoning>2 and 2 make 4</reasoning><answer>4</answer>"
    result = evaluate_math_cot(lambda _p: generation, [{"prompt": "2+2", "answer": "4"}])
    assert result.suite == "MATH-style (CoT)"
    assert (result.correct, result.total) == (1, 1)
    assert result.examples[0]["reasoning"] == "2 and 2 make 4"
    assert result.examples[0]["actual"] == "4"

    direct = evaluate_reasoning(
        "MATH-style", lambda _p: generation, [{"prompt": "2+2", "answer": "4"}]
    )
    assert direct.correct == 0


def test_perplexity_reads_tuple_pairs_triples_and_bare_tensors() -> None:
    r"""
    A loader can hand back a pair, a triple, or a bare tensor.

    Only the dictionary form is understood, so a loader returning a pair either
    raises or is silently scored as a one-token batch.
    """

    model = _UniformModel()
    ids = torch.tensor([[1, 2, 3, 4]])
    masked = torch.tensor([[1, 1, 1, 0]])
    result = evaluate_perplexity(
        model,
        [
            (ids, ids),
            (ids, ids, masked),
            torch.tensor([[5, 6, 7]]),
        ],
    )
    assert result.status == "BENCHMARKED"
    assert result.tokens == 7
    assert result.loss == pytest.approx(math.log(8.0), rel=1e-6)
    assert model.calls == 3


def test_perplexity_stops_after_max_batches() -> None:
    r"""``max_batches`` caps the data scored, not just the loop."""

    model = _UniformModel()
    ids = torch.tensor([[1, 2, 3, 4]])
    result = evaluate_perplexity(model, [{"input_ids": ids} for _ in range(4)], max_batches=2)
    assert result.status == "BENCHMARKED"
    assert result.tokens == 6
    assert model.calls == 2


def test_perplexity_skips_a_batch_with_no_input_ids() -> None:
    r"""An incomplete batch carries no metric and must not be scored."""

    model = _UniformModel()
    ids = torch.tensor([[1, 2, 3, 4]])
    result = evaluate_perplexity(model, [{"input_ids": None}, {"input_ids": ids}])
    assert result.status == "BENCHMARKED"
    assert result.tokens == 3
    assert model.calls == 1


def test_perplexity_ignores_output_without_shiftable_logits() -> None:
    r"""
    No logits, or only one position, means there is nothing to score.

    Adding over an empty shift would divide by 0; taking ``output.loss`` on the
    surface would report a perplexity for a model that produced no distribution
    at all.
    """

    class _NoLogits(torch.nn.Module):
        def forward(self, input_ids=None, attention_mask=None, labels=None):
            return SimpleNamespace(loss=torch.tensor(0.0))

    class _OnePosition(torch.nn.Module):
        def forward(self, input_ids=None, attention_mask=None, labels=None):
            return SimpleNamespace(logits=torch.zeros(1, 1, 8))

    ids = torch.tensor([[1, 2, 3, 4]])
    for model in (_NoLogits(), _OnePosition()):
        result = evaluate_perplexity(model, [{"input_ids": ids}])
        assert result.status == "UNMEASURED"
        assert result.tokens == 0
        assert result.perplexity is None


def test_context_limit_prefers_the_explicit_limit_and_rejects_a_non_positive_one() -> None:
    r"""An explicit limit is a requirement, and no requirement is a defect."""

    assert _context_limit(object(), 4096) == 4096
    with pytest.raises(ValueError, match="max_context_length must be positive"):
        _context_limit(object(), 0)


def test_context_limit_falls_back_through_the_model_attributes() -> None:
    r"""The limit is read from the model when the caller does not state one."""

    from_config = SimpleNamespace(config=SimpleNamespace(max_context_length=64))
    assert _context_limit(from_config, None) == 64
    assert _context_limit(SimpleNamespace(max_context_length=32), None) == 32
    assert _context_limit(SimpleNamespace(max_context=16), None) == 16
    assert _context_limit(SimpleNamespace(), None) is None


def test_generation_budget_cannot_go_negative_or_past_the_limit() -> None:
    r"""A prompt that already fills the context has no room left to generate."""

    assert _generation_budget(10, 5, None) == 5
    assert _generation_budget(10, 5, 12) == 2
    with pytest.raises(ValueError, match="max_new_tokens must be non-negative"):
        _generation_budget(10, -1, None)
    with pytest.raises(ValueError, match="prompt exceeds model context limit"):
        _generation_budget(10, 5, 8)


def test_decode_output_rejects_a_generation_shorter_than_its_prompt() -> None:
    r"""
    A generation that does not extend the prompt cannot be scored.

    Slicing ``output[0, prompt_tokens:]`` on a shorter row returns an empty
    answer and silently counts the probe as a miss.
    """

    tokenizer = _RecordingTokenizer(decode="")
    with pytest.raises(ValueError, match="invalid output shape"):
        _decode_output(tokenizer, torch.zeros(1, 2, dtype=torch.long), 3)
    with pytest.raises(ValueError, match="invalid output shape"):
        _decode_output(tokenizer, torch.zeros(2, 8, dtype=torch.long), 3)
    assert _decode_output(tokenizer, torch.tensor([[1, 2, 3, 4]]), 2) is not None


def test_make_needle_prompt_validates_its_inputs_and_filler() -> None:
    r"""Every way a needle probe can be malformed is rejected up front."""

    class _Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]

    class _Empty(_Tokenizer):
        def encode(self, text, add_special_tokens=False):
            return []

    class _NoPad(_Tokenizer):
        r"""A tokenizer that has never declared a padding token."""

    with pytest.raises(ValueError, match="context_length must be positive"):
        make_needle_prompt(_Tokenizer(), 0, "needle", 50.0)
    with pytest.raises(ValueError, match="tokenizer produced an empty needle encoding"):
        make_needle_prompt(_Empty(), 16, "needle", 50.0)
    with pytest.raises(ValueError, match="needle encoding exceeds context_length"):
        make_needle_prompt(_Tokenizer(), 2, "needle", 50.0)

    prompt, description = make_needle_prompt(_NoPad(), 8, "needle", 50.0)
    assert prompt.shape == (1, 8)
    assert prompt.dtype == torch.long
    assert description == "needle_position=4;context_length=8"


def test_encode_prompt_accepts_both_tokenizer_shapes() -> None:
    """HuggingFace returns a tensor or a batched mapping; Nexus returns a list."""

    class _HFTensor:
        def encode(self, text, add_special_tokens=True, return_tensors="pt"):
            return torch.tensor([1, 2, 3])

    class _HFScalar:
        def encode(self, text, add_special_tokens=True, return_tensors="pt"):
            return torch.tensor(7)

    class _Encoding:
        ids = [4, 5, 6]

    class _BatchEncoding:
        def encode(self, text, add_special_tokens=True, return_tensors="pt"):
            return _Encoding()

    class _Mapping:
        def encode(self, text, add_special_tokens=True, return_tensors="pt"):
            return {"input_ids": [7, 8]}

    class _Nested:
        def encode(self, text, add_special_tokens=True, return_tensors="pt"):
            return [[9, 10]]

    class _Empty:
        def encode(self, text, add_special_tokens=True, return_tensors="pt"):
            return []

    class _NoTensorArgument:
        r"""A tokenizer whose ``encode`` has no ``return_tensors`` parameter."""

        def encode(self, text, add_special_tokens=True):
            return [1, 2, 3]

    target = torch.device("cpu")
    assert _encode_prompt(_HFTensor(), "p", target).tolist() == [[1, 2, 3]]
    assert _encode_prompt(_NoTensorArgument(), "p", target).tolist() == [[1, 2, 3]]
    assert _encode_prompt(_BatchEncoding(), "p", target).tolist() == [[4, 5, 6]]
    assert _encode_prompt(_Mapping(), "p", target).tolist() == [[7, 8]]
    assert _encode_prompt(_Nested(), "p", target).tolist() == [[9, 10]]
    with pytest.raises(ValueError, match="tokenizer produced a scalar encoding"):
        _encode_prompt(_HFScalar(), "p", target)
    with pytest.raises(ValueError, match="tokenizer produced an empty prompt encoding"):
        _encode_prompt(_Empty(), "p", target)


def test_needle_retrieval_leaves_every_unrun_probe_explicit() -> None:
    r"""
    A probe that cannot run must be reported instead of counted as a miss.

    ``retrieved`` being ``None`` plus the reason is the only thing that
    distinguishes "the model found it and missed" from "nothing was run",
    i.e. the difference between a low score and no score.
    """

    tokenizer = _RecordingTokenizer()
    results = evaluate_needle_retrieval(
        _EchoModel(),
        tokenizer,
        contexts=(0, 16, 64, 128),
        depths=(50.0,),
        max_context_length=64,
    )
    by_length = {result.context_length: result for result in results}
    assert set(by_length) == {0, 16, 64, 128}

    assert by_length[0].status == "UNMEASURED"
    assert by_length[0].retrieved is None
    assert by_length[0].reason == "context_length must be positive"

    assert by_length[16].status == "BENCHMARKED"
    assert by_length[16].retrieved is False
    assert by_length[16].prompt_tokens == 16

    assert by_length[64].status == "BENCHMARKED"
    assert by_length[64].reason == "no generation budget remains within the context limit"

    assert by_length[128].status == "BENCHMARKED"
    assert by_length[128].reason == "context_length 128 exceeds model limit 64"


def test_needle_retrieval_rejects_a_negative_generation_budget() -> None:
    with pytest.raises(ValueError, match="max_new_tokens must be non-negative"):
        evaluate_needle_retrieval(
            _EchoModel(), _RecordingTokenizer(), contexts=(16,), depths=(0.0,), max_new_tokens=-1
        )


def test_long_document_qa_skips_unencodable_and_budgetless_questions() -> None:
    r"""A skipped question is dropped from the denominator, not scored as wrong."""

    class _Tokenizer:
        pad_token_id = 0
        lengths = {"explode": 0, "overlong": 5, "full": 4, "asked": 2}

        def encode(self, text, add_special_tokens=True, return_tensors=None):
            if self.lengths[text] == 0:
                raise ValueError("tokenizer unavailable")
            return list(range(1, self.lengths[text] + 1))

        def decode(self, ids, skip_special_tokens=True):
            return "4"

    model = _EchoModel()
    model.config = SimpleNamespace(max_context_length=4)  # type: ignore[attr-defined]
    result = evaluate_long_document_qa(
        model,
        _Tokenizer(),
        [
            {"id": "explodes", "prompt": "explode", "answer": "4"},
            {"id": "too-long", "prompt": "overlong", "answer": "4"},
            {"id": "no-budget", "prompt": "full", "answer": "4"},
            {"id": "asked", "prompt": "asked", "answer": "4"},
            {"id": "asked-wrong", "prompt": "asked", "answer": "four"},
        ],
    )
    assert result["status"] == "BENCHMARKED"
    assert result["examples"] == 2
    assert result["skipped"] == 3
    assert result["failed"] == 0
    assert result["exact_match"] == 0.5


def test_long_document_qa_with_no_answered_question_is_benchmarked() -> None:
    r"""Answering nothing means there is no accuracy, not zero accuracy."""

    class _DeadModel:
        def eval(self):
            return self

        def generate(self, prompt, **_kwargs):
            raise RuntimeError("out of memory")

    result = evaluate_long_document_qa(
        _DeadModel(),
        _RecordingTokenizer(),
        [{"prompt": "a", "answer": "4"}, {"prompt": "b", "answer": "4"}],
    )
    assert result["status"] == "UNMEASURED"
    assert result["examples"] == 0
    assert result["failed"] == 2
    assert result["exact_match"] == 0.0


def test_repository_analysis_refuses_a_task_with_no_generation_budget() -> None:
    r"""A prompt that fills the whole context cannot be answered, so it fails."""

    class _Tokenizer:
        pad_token_id = 0

        def encode(self, text, add_special_tokens=True, return_tensors=None):
            return [1, 2, 3, 4]

        def decode(self, ids, skip_special_tokens=True):
            return "answer"

    model = _EchoModel()
    model.config = SimpleNamespace(max_context_length=4)  # type: ignore[attr-defined]
    result = evaluate_repository_analysis(
        model,
        _Tokenizer(),
        [{"id": "task", "prompt": "p", "grader": lambda _a: True}],
    )
    assert result["status"] == "UNMEASURED"
    assert result["examples"] == 0
    assert result["failed"] == 1
    assert (
        result["traces"][0]["error"]
        == "ValueError: no generation budget remains within the context limit"
    )


def test_repository_analysis_scores_a_task_with_no_grader_as_failed() -> None:
    r"""A generated answer that nobody grades is not a completed task."""

    def boom(_answer: str) -> bool:
        raise ValueError("grader is broken")

    result = evaluate_repository_analysis(
        _EchoModel(),
        _RecordingTokenizer(decode="answer"),
        [
            {"id": "ungraded", "prompt": "p"},
            {"id": "grader-raised", "prompt": "p", "grader": boom},
            {"id": "passed", "prompt": "p", "grader": lambda _a: True},
        ],
    )
    assert result["status"] == "BENCHMARKED"
    assert result["examples"] == 3
    assert result["task_completion"] == pytest.approx(1 / 3)
    assert result["traces"][0]["error"] == "no grader supplied"
    assert result["traces"][1]["error"] == "ValueError: grader is broken"
    assert result["traces"][2] == {"example_id": "passed", "passed": True, "error": None}


def test_validated_result_refuses_payloads_that_cannot_support_a_claim() -> None:
    r"""An empty list, a scalar, or a missing-label index are not a benchmark."""

    empty = _validated_result("suite", [])
    assert empty["status"] == "UNMEASURED"
    assert empty["reason"] == "evaluator returned no results"

    scalar = _validated_result("suite", "1.0")
    assert scalar["status"] == "UNMEASURED"
    assert scalar["reason"] == "evaluator returned unsupported result type str"

    unlabelled = _validated_result("suite", {"accuracy": 0.5})
    assert unlabelled["status"] == "UNMEASURED"
    assert unlabelled["reason"] == "evaluator result is missing status and benchmark evidence"
    assert "accuracy" not in unlabelled


def test_validated_result_infers_a_benchmarked_status_from_evidence() -> None:
    r"""An evaluator that skips ``status`` is evaluated on exactly what it measured."""

    from_metric = _validated_result("suite", {"accuracy": 0.5, "total": 10})
    assert from_metric["status"] == "BENCHMARKED"
    assert from_metric["name"] == "suite"
    assert from_metric["accuracy"] == 0.5

    from_results = _validated_result("suite", {"results": [{"ok": True}]})
    assert from_results["status"] == "BENCHMARKED"


def test_jsonable_makes_an_artifact_serializable() -> None:
    r"""
    Paths, non-finite floats, and opaque objects must survive the artifact.

    ``allow_nan=False`` turns a NaN perplexity into a write error, and a bare
    ``Path`` into a ``TypeError``; both lose the whole run.
    """

    from dataclasses import dataclass

    class _Opaque:
        def __str__(self) -> str:
            return "opaque-tokenizer"

    @dataclass
    class _Report:
        path: Path
        infinite: float
        missing: float
        payload: Any
        items: Any

    report = _Report(
        path=Path("/tmp/model.pt"),
        infinite=float("inf"),
        missing=float("nan"),
        payload=_Opaque(),
        items={"a", "b"},
    )
    payload = _jsonable(report)
    assert payload["path"] == "/tmp/model.pt"
    assert payload["infinite"] == "inf"
    assert payload["missing"] == "nan"
    assert payload["payload"] == "opaque-tokenizer"
    assert sorted(payload["items"]) == ["a", "b"]
    assert json.loads(json.dumps(payload, allow_nan=False))["infinite"] == "inf"


def test_load_records_reads_every_manifest_shape(tmp_path: Path) -> None:
    r"""A dataset file, a wrapper file, a list, and a bare record all load."""

    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps([{"question": "q"}]), encoding="utf-8")
    for key in ("examples", "records", "data"):
        wrapped = tmp_path / f"{key}.json"
        wrapped.write_text(json.dumps({key: [{"question": "q"}]}), encoding="utf-8")
        assert _load_records(wrapped) == [{"question": "q"}]

    lines = _write_jsonl(tmp_path / "lines.jsonl", [{"question": "a"}, {"question": "b"}])
    assert _load_records(lines) == [{"question": "a"}, {"question": "b"}]
    (tmp_path / "blank.jsonl").write_text(json.dumps({"q": 1}) + "\n\n", encoding="utf-8")
    assert _load_records(tmp_path / "blank.jsonl") == [{"q": 1}]

    assert _load_records([{"q": 1}, {"q": 2}]) == [{"q": 1}, {"q": 2}]
    assert _load_records(({"q": 1},)) == [{"q": 1}]
    assert _load_records({"q": 1}) == [{"q": 1}]


def test_load_records_rejects_a_dataset_it_cannot_read_as_records(tmp_path: Path) -> None:
    r"""A file that is not a record list is an error, not an empty suite."""

    single = tmp_path / "single.json"
    single.write_text(json.dumps({"question": "q"}), encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a list of records"):
        _load_records(single)

    nested = tmp_path / "nested.json"
    nested.write_text(json.dumps([[1, 2]]), encoding="utf-8")
    with pytest.raises(ValueError, match="records must be JSON objects"):
        _load_records(nested)

    for unusable in (17, None, b"not text"):
        with pytest.raises(ValueError, match="must be a JSON path, list, or record"):
            _load_records(unusable)


def test_descriptor_falls_back_to_the_mapping_itself() -> None:
    r"""A manifest embedding its own records is read as a one-record dataset."""

    manifest = {"prompt": "p", "answer": "a"}
    assert _descriptor_dataset(manifest) is manifest
    assert _load_records(_descriptor_dataset(manifest)) == [manifest]
    assert _descriptor_evaluator(manifest) is None
    assert _descriptor_dataset({"path": "p.jsonl", "evaluator": "gsm8k"}) == "p.jsonl"
    assert _descriptor_evaluator({"type": "gsm8k"}) == "gsm8k"


def test_evaluation_without_a_checkpoint_reports_every_selected_suite_unmeasured(
    tmp_path: Path,
) -> None:
    r"""No checkpoint means no measurement for any suite, and it says so."""

    artifact = run_evaluation(
        _config(), None, suite="reasoning", output_dir=tmp_path / "out", write_artifact=False
    )
    assert _report(artifact, "checkpoint")["status"] == "UNMEASURED"
    assert _report(artifact, "checkpoint")["reason"] == "checkpoint was not provided"
    assert _report(artifact, "reasoning")["reason"] == "checkpoint was not provided"
    assert not (tmp_path / "out").exists()


def test_evaluation_rejects_a_manifest_that_is_not_an_object(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be a JSON object"):
        run_evaluation(
            _config(),
            _checkpoint(tmp_path),
            suite="reasoning",
            output_dir=tmp_path / "out",
            datasets=["reasoning"],
        )


def test_evaluation_accepts_a_bare_dataset_path_or_record_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""``datasets`` can name a file or records without a wrapper."""

    _install_runtime(monkeypatch)
    path = _write_jsonl(tmp_path / "records.jsonl", [{"question": "2+2", "answer": "4"}])
    for supplied in (str(path), path, [{"question": "2+2", "answer": "4"}]):
        artifact = run_evaluation(
            _config(),
            _checkpoint(tmp_path),
            suite="reasoning",
            output_dir=tmp_path / "out",
            datasets={"reasoning": supplied},
        )
        report = _report(artifact, "reasoning")
        assert report["status"] == "BENCHMARKED", report
        assert (report["correct"], report["total"]) == (1, 1)


def test_evaluation_rejects_a_suite_specification_it_cannot_read(tmp_path: Path) -> None:
    artifact = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="reasoning",
        output_dir=tmp_path / "out",
        datasets={"reasoning": 17},
    )
    report = _report(artifact, "reasoning")
    assert report["status"] == "UNMEASURED"
    assert report["reason"] == (
        "evaluator failed: ValueError: suite specification must be a mapping, path, or list"
    )


def test_evaluation_records_a_missing_tokenizer_on_every_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    A checkpoint without a tokenizer cannot be asked anything.

    The engine still loads, so only the missing tokenizer stands between the
    run and an answer. The per-example harness records that refusal on each
    record instead of masking it as a real attempt.
    """

    import training.tokenizer as tokenizer_module

    _install_runtime(monkeypatch)
    monkeypatch.setattr(tokenizer_module, "load_tokenizer", lambda _p: None)
    path = _write_jsonl(tmp_path / "records.jsonl", [{"question": "2+2", "answer": "4"}])
    artifact = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="reasoning",
        output_dir=tmp_path / "out",
        datasets={"reasoning": {"path": str(path)}},
    )
    report = _report(artifact, "reasoning")
    assert report["correct"] == 0
    assert report["total"] == 1
    assert report["examples"][0]["error"] == (
        "ValueError: a tokenizer is required for generative evaluation"
    )


def test_language_suite_scores_ids_and_text_without_counting_padding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""Pre-tokenized ids and raw text are both scored; padding never is."""

    model = _UniformModel()
    _install_runtime(monkeypatch, model=model, encode=lambda _text: [7, 8])
    path = _write_jsonl(
        tmp_path / "language.jsonl",
        [{"input_ids": [1, 2, 3, 4]}, {"text": "ab", "attention_mask": [1, 0]}],
    )
    artifact = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="language",
        output_dir=tmp_path / "out",
        datasets={"language": {"path": str(path)}},
    )
    report = _report(artifact, "language")
    assert report["status"] == "BENCHMARKED"
    assert report["tokens"] == 3
    assert report["loss"] == pytest.approx(math.log(8.0), rel=1e-6)
    assert model.calls == 1


def test_language_suite_rejects_an_unknown_evaluator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_runtime(monkeypatch, model=_UniformModel())
    path = _write_jsonl(tmp_path / "language.jsonl", [{"input_ids": [1, 2, 3, 4]}])
    artifact = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="language",
        output_dir=tmp_path / "out",
        datasets={"language": {"path": str(path), "evaluator": "bleu"}},
    )
    report = _report(artifact, "language")
    assert report["status"] == "UNMEASURED"
    assert report["reason"] == "evaluator failed: ValueError: unsupported language evaluator: bleu"


def test_language_suite_reports_text_data_with_no_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import training.tokenizer as tokenizer_module

    _install_runtime(monkeypatch, model=_UniformModel())
    monkeypatch.setattr(tokenizer_module, "load_tokenizer", lambda _p: None)
    path = _write_jsonl(tmp_path / "language.jsonl", [{"text": "hello there"}])
    artifact = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="language",
        output_dir=tmp_path / "out",
        datasets={"language": {"path": str(path)}},
    )
    report = _report(artifact, "language")
    assert report["status"] == "UNMEASURED"
    assert report["reason"] == (
        "evaluator failed: ValueError: a tokenizer is required for text perplexity data"
    )


def test_a_token_id_language_suite_upgrades_the_shared_engine_instead_of_building_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    One engine serves both the token-id language suite and the generation suite.

    A language suite whose records carry pre-tokenized ids needs no tokenizer,
    so the engine built for it carries no tokenizer at all. The generation suite
    that follows must upgrade that record's tokenizer instead of building a
    second engine: both copies stay resident until the run ends, and anyway
    nothing reads the engine's own copy of the tokenizer.
    """

    import inference.engine.engine as engine_module

    model = _UniformModel()
    _install_runtime(monkeypatch, model=model)
    built: list[Any] = []

    class _CountingEngine:
        inference_config = SimpleNamespace(max_new_tokens=1, temperature=0.0, top_p=1.0)

        def __init__(self) -> None:
            built.append(self)
            self.model = model
            self.max_context = 128

        def generate_batch(self, requests: Any) -> Any:
            from inference.batching import GenerationResult

            return [
                GenerationResult(request.request_id, list(request.prompt_ids), [2], "length", {})
                for request in requests
            ]

    monkeypatch.setattr(engine_module, "InferenceEngine", lambda *_a, **_k: _CountingEngine())
    language = _write_jsonl(tmp_path / "language.jsonl", [{"input_ids": [1, 2, 3, 4]}])
    reasoning = _write_jsonl(tmp_path / "reasoning.jsonl", [{"question": "2+2", "answer": "4"}])
    artifact = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="all",
        output_dir=tmp_path / "out",
        datasets={
            "language": {"path": str(language)},
            "reasoning": {"path": str(reasoning)},
        },
    )
    assert _report(artifact, "language")["status"] == "BENCHMARKED"
    reasoning_report = _report(artifact, "reasoning")
    assert (reasoning_report["correct"], reasoning_report["total"]) == (1, 1)
    assert len(built) == 1


def test_knowledge_suite_renders_choices_and_maps_the_expected_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    The choices are rendered into labeled options and the answer is that label.

    The model always answers ``B``, so the correct record has its expected
    answer scored correctly as the second label.
    """

    tokenizer = _install_runtime(monkeypatch, decode="B")
    path = _write_jsonl(
        tmp_path / "knowledge.jsonl",
        [
            {
                "id": "list",
                "question": "Capital of France?",
                "choices": ["Paris", "Berlin"],
                "answer": 1,
            },
            {
                "id": "mapping",
                "question": "Pick",
                "choices": {"alpha": "one", "beta": "two"},
                "expected": "beta",
            },
            {"id": "mapping-index", "question": "Pick", "choices": {"A": "only"}, "answer": 0},
        ],
    )
    artifact = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="knowledge",
        output_dir=tmp_path / "out",
        datasets={"knowledge": {"path": str(path)}},
    )
    report = _report(artifact, "knowledge")
    assert report["status"] == "BENCHMARKED"
    assert (report["correct"], report["total"]) == (1, 3)
    assert "A. Paris\nB. Berlin" in tokenizer.prompts[0]
    assert tokenizer.prompts[0].endswith("Answer with the option label only.\nAnswer:")
    assert "alpha. one\nbeta. two" in tokenizer.prompts[1]
    assert "A. only" in tokenizer.prompts[2]


def test_knowledge_suite_does_not_rewrite_a_prompt_that_ends_in_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    A prompt that already ends with ``Answer:`` must be left alone.

    Appending the choices would still bury the instruction the dataset author
    placed at the end of the prompt.
    """

    tokenizer = _install_runtime(monkeypatch, decode="B")
    path = _write_jsonl(
        tmp_path / "knowledge.jsonl",
        [
            {"id": "verbatim", "prompt": "Pick one\nAnswer:", "choices": ["x", "y"], "answer": 0},
            {"id": "label-only", "question": "True or false", "label": "B"},
            {"id": "no-prompt-key", "input": "text prompt", "answer": "B"},
            {"id": "no-prompt-at-all", "choices": ["x", "y"], "answer": 1},
        ],
    )
    artifact = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="knowledge",
        output_dir=tmp_path / "out",
        datasets={"knowledge": {"path": str(path)}},
    )
    report = _report(artifact, "knowledge")
    assert report["status"] == "BENCHMARKED"
    assert tokenizer.prompts[0] == "Pick one\nAnswer:"
    assert tokenizer.prompts[1] == "True or false"
    assert tokenizer.prompts[2] == "text prompt"
    assert tokenizer.prompts[3] == ("\nA. x\nB. y\nAnswer with the option label only.\nAnswer:")
    assert [example["correct"] for example in report["examples"]] == [False, True, True, True]


def test_cot_evaluators_extract_the_answer_section_from_a_real_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    A CoT run must score the answer markers, not the whole string.

    The engine returns a correctly formatted string whose final answer is ``4``;
    scoring the raw text would report every CoT suite at 0, exactly the number
    this suite exists to avoid.
    """

    _install_runtime(monkeypatch, decode="<reasoning>2 and 2 make 4</reasoning><answer>4</answer>")
    path = _write_jsonl(tmp_path / "records.jsonl", [{"question": "2+2", "answer": "4"}])
    for evaluator, suite, correct in (
        ("gsm8k_cot", "GSM8K-style (CoT)", 1),
        ("math_cot", "MATH-style (CoT)", 1),
        ("math", "MATH-style", 0),
    ):
        artifact = run_evaluation(
            _config(),
            _checkpoint(tmp_path),
            suite="reasoning",
            output_dir=tmp_path / "out",
            datasets={"reasoning": {"path": str(path), "evaluator": evaluator}},
        )
        report = _report(artifact, "reasoning")
        assert report["status"] == "BENCHMARKED", report
        assert report["suite"] == suite
        assert report["correct"] == correct


def test_reasoning_suite_rejects_an_unknown_evaluator_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_runtime(monkeypatch)
    path = _write_jsonl(tmp_path / "records.jsonl", [{"question": "2+2", "answer": "4"}])
    artifact = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="reasoning",
        output_dir=tmp_path / "out",
        datasets={"reasoning": {"path": str(path), "evaluator": "gsm8k_xl"}},
    )
    report = _report(artifact, "reasoning")
    assert report["status"] == "UNMEASURED"
    assert "unknown reasoning evaluator 'gsm8k_xl'" in report["reason"]
    assert "expected one of gsm8k, math" in report["reason"]


def test_coding_suite_runs_the_swebench_and_humaneval_evaluators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_runtime(monkeypatch)
    path = _write_jsonl(tmp_path / "coding.jsonl", [{"id": "task-1", "prompt": "def f(): pass"}])
    seen: list[str] = []

    swe = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="coding",
        output_dir=tmp_path / "out",
        datasets={
            "coding": {
                "path": str(path),
                "evaluator": "swebench",
                "run_patch": lambda record: {"passed": record["id"] == "task-1"},
            }
        },
    )
    swe_report = _report(swe, "coding")
    assert (swe_report["status"], swe_report["suite"]) == ("BENCHMARKED", "SWE-bench-style")
    assert (swe_report["passed"], swe_report["total"]) == (1, 1)

    humaneval = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="coding",
        output_dir=tmp_path / "out",
        datasets={
            "coding": {
                "path": str(path),
                "verify": lambda prompt, completion: seen.append(completion) is None,
            }
        },
    )
    humaneval_report = _report(humaneval, "coding")
    assert (humaneval_report["status"], humaneval_report["suite"]) == (
        "BENCHMARKED",
        "HumanEval-style",
    )
    assert (humaneval_report["passed"], humaneval_report["total"]) == (1, 1)
    assert seen == ["4"]


def test_coding_suite_requires_a_callable_evaluator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_runtime(monkeypatch)
    path = _write_jsonl(tmp_path / "coding.jsonl", [{"id": "task-1", "prompt": "def f(): pass"}])

    def report_for(spec: dict[str, Any]) -> dict[str, Any]:
        artifact = run_evaluation(
            _config(),
            _checkpoint(tmp_path),
            suite="coding",
            output_dir=tmp_path / "out",
            datasets={"coding": {"path": str(path), **spec}},
        )
        return _report(artifact, "coding")

    assert (
        "swebench requires a callable run_patch evaluator"
        in report_for({"evaluator": "swe"})["reason"]
    )
    assert (
        "HumanEval JSON evaluation requires a callable verify evaluator"
        in report_for({"evaluator": "humaneval"})["reason"]
    )
    assert (
        "HumanEval JSON evaluation requires a callable verify evaluator"
        in report_for({"evaluator": "mbpp", "verify": lambda _p, _c: True})["reason"]
    )


def test_agent_suite_requires_a_callable_episode_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_runtime(monkeypatch)
    path = _write_jsonl(tmp_path / "agent.jsonl", [{"id": "task-1"}])

    missing = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="agent",
        output_dir=tmp_path / "out",
        datasets={"agent": {"path": str(path)}},
    )
    assert (
        "agent evaluation requires a callable run_episode evaluator"
        in _report(missing, "agent")["reason"]
    )

    ran = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="agent",
        output_dir=tmp_path / "out",
        datasets={
            "agent": {
                "path": str(path),
                "run_episode": lambda _record: {
                    "task_completed": True,
                    "tool_selection_correct": True,
                },
            }
        },
    )
    report = _report(ran, "agent")
    assert report["status"] == "BENCHMARKED"
    assert report["task_completion_rate"] == 1.0
    assert report["tool_selection_accuracy"] == 1.0
    assert report["total"] == 1


def test_long_context_needle_suite_keeps_the_documented_context_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""
    The needle suite runs at the lengths it documents, or reports nothing.

    Shrinking the 128k-1M down to a size a small model can hold would report a
    "needle in a haystack" score for a different experiment.
    """

    _install_runtime(monkeypatch, max_context=128)
    path = _write_jsonl(tmp_path / "long_context.jsonl", [{"id": "probe"}])
    artifact = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="long_context",
        output_dir=tmp_path / "out",
        datasets={"long_context": {"path": str(path), "evaluator": "needle"}},
    )
    report = _report(artifact, "long_context")
    assert report["status"] == "UNMEASURED"
    assert report["reason"] == "no probe was benchmarked (12 unrun probes were reported)"


def test_long_context_qa_suite_scores_supplied_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_runtime(monkeypatch, model=_EchoModel())
    path = _write_jsonl(tmp_path / "long_context.jsonl", [{"prompt": "summarize", "answer": "4"}])
    artifact = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="long_context",
        output_dir=tmp_path / "out",
        datasets={"long_context": {"path": str(path), "evaluator": "long_document_qa"}},
    )
    report = _report(artifact, "long_context")
    assert report["status"] == "BENCHMARKED"
    assert report["examples"] == 1
    assert report["exact_match"] == 1.0


def test_repository_suite_uses_expected_answers_or_a_supplied_grader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""The repository branch must grade the answer it actually produced."""

    engine = _EchoModel()
    _install_runtime(monkeypatch, model=engine)
    records = [{"id": "task-1", "prompt": "p", "expected": "4"}]
    engine_stub = SimpleNamespace(model=engine, max_context=128)
    result = _run_builtin(
        "long_context", "repository", {}, records, engine_stub, _RecordingTokenizer()
    )
    assert result["status"] == "BENCHMARKED"
    assert result["examples"] == 1
    assert result["task_completion"] == 1.0

    seen: list[tuple[str, dict[str, Any]]] = []

    def grader(answer: str, record: dict[str, Any]) -> bool:
        seen.append((answer, record))
        return False

    graded = _run_builtin(
        "long_context",
        "repository_analysis",
        {"grader": grader},
        records,
        engine_stub,
        _RecordingTokenizer(),
    )
    assert graded["task_completion"] == 0.0
    assert seen == [("4", records[0])]


def test_repository_suite_rejects_a_dataset_with_nothing_to_grade_against(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_runtime(monkeypatch, model=_EchoModel())
    path = _write_jsonl(tmp_path / "long_context.jsonl", [{"id": "task-1", "prompt": "p"}])
    artifact = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="long_context",
        output_dir=tmp_path / "out",
        datasets={"long_context": {"path": str(path), "evaluator": "repository"}},
    )
    report = _report(artifact, "long_context")
    assert report["status"] == "UNMEASURED"
    assert report["reason"] == (
        "evaluator failed: ValueError: repository analysis requires a callable grader "
        "or expected answers"
    )


def test_long_context_suite_rejects_an_unknown_evaluator_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_runtime(monkeypatch, model=_EchoModel())
    path = _write_jsonl(tmp_path / "long_context.jsonl", [{"id": "probe", "prompt": "p"}])
    artifact = run_evaluation(
        _config(),
        _checkpoint(tmp_path),
        suite="long_context",
        output_dir=tmp_path / "out",
        datasets={"long_context": {"path": str(path), "evaluator": "summary"}},
    )
    report = _report(artifact, "long_context")
    assert report["status"] == "UNMEASURED"
    assert "unsupported long-context evaluator: summary" in report["reason"]


def test_run_builtin_refuses_a_suite_it_does_not_implement() -> None:
    r"""
    An unregistered suite must raise, not silently fall through to a ``None``.

    Every name in ``SUITES`` is handled, so this guard is only reachable by a
    caller going around ``SUITES``; a silent ``None`` there would be checked
    into a plausible-looking result.
    """

    with pytest.raises(ValueError, match="unsupported evaluation suite: video"):
        _run_builtin("video", None, {}, [], None, None)


def test_a_mapping_of_choices_resolves_to_the_chosen_value() -> None:
    r"""
    An integer answer selects the *value* of a choice, not a character of the key.

    The prompt displays ``key. value``, so an index must pick a value. Reading
    the first key and indexing into it returns a letter of that key, which for
    any key longer than one character is a wrong answer rather than an error
    -- and a one-key mapping whose key happens to equal its label makes it look
    correct.
    """

    record = {"question": "2+2?", "choices": {"alpha": "4", "beta": "3"}, "answer": 1}
    assert _knowledge_prompt(record)[1] == "3"
    assert _knowledge_prompt({**record, "answer": 0})[1] == "4"
    assert _knowledge_prompt({"question": "q", "choices": [10, 20], "answer": 1})[1] == "B"


def test_a_prompt_that_already_ends_with_answer_is_left_alone() -> None:
    r"""The choice block is appended exactly once, not to a prompt that already has it."""

    record = {
        "question": "2+2?\nAnswer:",
        "choices": {"alpha": "4", "beta": "3"},
        "answer": 1,
    }
    prompt, answer = _knowledge_prompt(record)
    assert answer == "3"
    assert prompt.count("Answer with the option label only.") == 0


def test_a_real_repository_result_counts_as_benchmark_evidence() -> None:
    r"""
    A suite that ran and returned a score must not be downgraded.

    ``evaluate_repository_analysis`` reports ``task_completion``; the evidence
    set only lists ``task_completion_rate``, so a repository suite with real
    examples, real traces and real scores gets reported as BENCHMARKED. In a
    tool built to refuse fabricating numbers, that hides exactly what it
    measured.
    """

    measured = {
        "status": "BENCHMARKED",
        "task_completion": 0.5,
        "examples": [{"task_id": "t1", "passed": True}],
        "traces": [],
        "failed": [],
    }
    assert _has_benchmark_evidence(measured)
    assert not _has_benchmark_evidence({"status": "BENCHMARKED", "task_completion": 0.0})
    assert not _has_benchmark_evidence({"status": "BENCHMARKED"})
