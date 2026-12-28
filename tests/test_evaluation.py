from __future__ import annotations

import json
import math
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from evaluation.benchmark import _validated_result, has_benchmarked_results, run_evaluation
from model.config import AttentionConfig, ModelConfig, MoEConfig, RecencyConfig, nexusConfig


def _config() -> nexusConfig:
    r"""A small pilot config used by the evaluation test suite."""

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


def test_evaluation_missing_data_is_explicit(tmp_path) -> None:
    config = _config()
    result = run_evaluation(config, tmp_path / "missing.ckpt", output_dir=tmp_path / "out")
    assert result["results"][0]["status"] == "UNMEASURED"
    assert (tmp_path / "out" / "evaluation.json").exists()


def test_evaluation_serializes_dataclass_callable_results(tmp_path) -> None:
    @dataclass
    class Report:
        total: int
        accuracy: float
        status: str

    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    result = run_evaluation(
        _config(),
        checkpoint,
        suite="reasoning",
        output_dir=tmp_path / "out",
        datasets={
            "reasoning": lambda _checkpoint: Report(
                total=2,
                accuracy=0.5,
                status="BENCHMARKED",
            )
        },
    )
    report = next(item for item in result["results"] if item["name"] == "reasoning")
    assert report["total"] == 2
    assert report["accuracy"] == 0.5
    assert report["status"] == "BENCHMARKED"


def test_evaluation_rejects_unvalidated_callable_status(tmp_path) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    result = run_evaluation(
        _config(),
        checkpoint,
        suite="reasoning",
        output_dir=tmp_path / "out",
        datasets={
            "reasoning": lambda _checkpoint: {
                "status": "DEFINITELY BENCHMARKED",
                "accuracy": 1.0,
            }
        },
    )
    report = next(item for item in result["results"] if item["name"] == "reasoning")
    assert report["status"] == "UNMEASURED"
    assert "invalid status" in report["reason"]


def test_evaluation_rejects_benchmark_status_without_sample_evidence(tmp_path) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    result = run_evaluation(
        _config(),
        checkpoint,
        suite="reasoning",
        output_dir=tmp_path / "out",
        datasets={
            "reasoning": lambda _checkpoint: {
                "status": "BENCHMARKED",
                "accuracy": 1.0,
            }
        },
    )
    report = next(item for item in result["results"] if item["name"] == "reasoning")
    assert report["status"] == "UNMEASURED"
    assert "missing benchmark evidence" in report["reason"]


def test_evaluation_runs_json_reasoning_manifest_with_builtin_evaluator(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inference.engine.engine as engine_module
    import training.tokenizer as tokenizer_module
    from inference.batching import GenerationResult

    class Tokenizer:
        pad_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return [1, 2]

        def decode(self, ids, skip_special_tokens=True):
            return "4"

    class Engine:
        inference_config = SimpleNamespace(
            max_new_tokens=1,
            temperature=0.0,
            top_p=1.0,
        )
        max_context = 128

        def generate_batch(self, requests):
            return [
                GenerationResult(
                    request.request_id,
                    list(request.prompt_ids),
                    [2],
                    "length",
                    {},
                )
                for request in requests
            ]

    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    dataset_path = tmp_path / "reasoning.jsonl"
    dataset_path.write_text(json.dumps({"question": "2+2", "answer": "4"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(engine_module, "InferenceEngine", lambda *_args, **_kwargs: Engine())
    monkeypatch.setattr(tokenizer_module, "load_tokenizer", lambda _path: Tokenizer())
    result = run_evaluation(
        _config(),
        checkpoint,
        suite="reasoning",
        output_dir=tmp_path / "out",
        datasets={
            "reasoning": {
                "path": str(dataset_path),
                "evaluator": "gsm8k",
                "tokenizer": str(tmp_path / "tokenizer.json"),
            }
        },
    )
    report = next(item for item in result["results"] if item["name"] == "reasoning")
    assert report["status"] == "BENCHMARKED"
    assert report["correct"] == 1
    assert report["total"] == 1


def test_perplexity_empty_loader_returns_benchmarked() -> None:
    from evaluation.perplexity import evaluate_perplexity

    class EmptyOutput:
        loss: None = None

    class EmptyModel(torch.nn.Module):
        def forward(self, *args: object, **kwargs: object) -> EmptyOutput:
            return EmptyOutput()

    model = EmptyModel()
    result = evaluate_perplexity(model, [], device="cpu")
    assert result.status == "UNMEASURED"
    assert result.loss is None


def test_long_context_needle_prompt_construction_invalid_depth() -> None:
    from evaluation.long_context import make_needle_prompt

    class T:
        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]

        pad_token_id = 0

    tokenizer = T()
    with pytest.raises(ValueError, match="depth_percent must be between"):
        make_needle_prompt(tokenizer, context_length=100, needle="x", depth_percent=101)


def test_needle_tokenizer_failure_returns_explicit_result() -> None:
    from evaluation.long_context import evaluate_needle_retrieval

    class Tokenizer:
        pad_token_id = 0

        def encode(self, text, add_special_tokens=False):
            raise ValueError("tokenizer unavailable")

    class Model:
        def eval(self):
            return self

    result = evaluate_needle_retrieval(
        Model(),
        Tokenizer(),
        contexts=(8,),
        depths=(50.0,),
    )
    assert len(result) == 1
    assert result[0].status == "UNMEASURED"
    assert result[0].prompt_tokens == 0
    assert "tokenizer unavailable" in (result[0].reason or "")


def test_long_document_qa_failed_generations_stay_out_of_the_accuracy_denominator() -> None:
    r"""An OOM is operational information, not a wrong answer."""

    from evaluation.long_context import evaluate_long_document_qa

    class Tokenizer:
        pad_token_id = 0

        def encode(self, text, add_special_tokens=True, return_tensors=None):
            return [1, 2, 3]

        def decode(self, ids, skip_special_tokens=True):
            return "4"

    class Model:
        def __init__(self) -> None:
            self.calls = 0

        def eval(self):
            return self

        def generate(self, prompt, **kwargs):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("generation failed")
            return torch.cat((prompt, torch.tensor([[4]])), dim=1)

    result = evaluate_long_document_qa(
        Model(),
        Tokenizer(),
        [
            {"prompt": "first", "answer": "4"},
            {"prompt": "second", "answer": "4"},
        ],
    )
    assert result["status"] == "BENCHMARKED"
    assert result["examples"] == 1
    assert result["failed"] == 1
    assert result["exact_match"] == 1.0


def _auxiliary_loss_model(auxiliary: float, vocab: int = 8):
    r"""
    A model whose ``loss`` adds an auxiliary term to the cross-entropy.

    ``nexusForCausalLM`` does exactly that when MoE routing or multi-token
    prediction is enabled, so using ``loss`` as NLL makes perplexity depend on the
    training corpus. All-zero logits still give a true NLL of ``log(vocab)``.

    """

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.auxiliary = auxiliary
            self.vocab = vocab
            self.calls = 0

        def forward(self, input_ids=None, attention_mask=None, labels=None):
            self.calls += 1
            logits = torch.zeros(*input_ids.shape, self.vocab)
            nll = torch.nn.functional.cross_entropy(
                logits[..., :-1, :].reshape(-1, self.vocab),
                labels[..., 1:].reshape(-1),
                reduction="mean",
            )
            return SimpleNamespace(logits=logits, loss=nll + self.auxiliary)

    return Model()


def test_perplexity_scores_cross_entropy_without_the_auxiliary_loss() -> None:
    from evaluation.perplexity import evaluate_perplexity

    ids = torch.tensor([[1, 2, 3, 4]])
    result = evaluate_perplexity(
        _auxiliary_loss_model(auxiliary=5.0), [{"input_ids": ids, "labels": ids.clone()}]
    )
    assert result.status == "BENCHMARKED"
    assert result.tokens == 3
    assert result.loss == pytest.approx(math.log(8.0), rel=1e-6)
    assert result.perplexity == pytest.approx(8.0, rel=1e-6)


def test_perplexity_excludes_padding_from_loss_and_token_count() -> None:
    from evaluation.perplexity import evaluate_perplexity

    ids = torch.tensor([[1, 2, 3, 9]])
    mask = torch.tensor([[1, 1, 1, 0]])
    result = evaluate_perplexity(
        _auxiliary_loss_model(auxiliary=0.0, vocab=16),
        [{"input_ids": ids, "attention_mask": mask, "labels": ids.clone()}],
    )
    assert result.status == "BENCHMARKED"
    assert result.tokens == 2
    assert result.loss == pytest.approx(math.log(16.0), rel=1e-6)


def test_perplexity_skips_a_padding_only_batch_instead_of_calling_the_model() -> None:
    from evaluation.perplexity import evaluate_perplexity

    model = _auxiliary_loss_model(auxiliary=0.0)
    ids = torch.zeros(1, 4, dtype=torch.long)
    result = evaluate_perplexity(
        model,
        [{"input_ids": ids, "attention_mask": torch.zeros(1, 4, dtype=torch.long), "labels": ids}],
    )
    assert result.status == "UNMEASURED"
    assert result.tokens == 0
    assert result.perplexity is None
    assert model.calls == 0


def test_needle_retrieval_rejects_a_distractor_that_only_contains_the_needle() -> None:
    from evaluation.long_context import evaluate_needle_retrieval

    class CharTokenizer:
        pad_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return [ord(character) for character in text]

        def decode(self, ids, skip_special_tokens=True):
            return "".join(chr(token) for token in ids)

    class Model:
        def __init__(self, text: str) -> None:
            self.text = text

        def eval(self):
            return self

        def generate(self, prompt, **kwargs):
            ids = [ord(character) for character in self.text]
            return torch.cat((prompt, torch.tensor([ids], dtype=torch.long)), dim=1)

    tokenizer = CharTokenizer()
    distractor = evaluate_needle_retrieval(
        Model("the distractor is NEEDLEMAN-90 not the target"),
        tokenizer,
        contexts=(64,),
        depths=(50.0,),
        needle="NEEDLEMAN-9",
    )
    assert distractor[0].status == "BENCHMARKED"
    assert distractor[0].retrieved is False

    retrieved = evaluate_needle_retrieval(
        Model("found it: NEEDLEMAN-9"),
        tokenizer,
        contexts=(64,),
        depths=(50.0,),
        needle="NEEDLEMAN-9",
    )
    assert retrieved[0].retrieved is True


def test_repository_analysis_with_no_answered_task_is_benchmarked() -> None:
    from evaluation.long_context import evaluate_repository_analysis

    class Tokenizer:
        pad_token_id = 0

        def encode(self, text, add_special_tokens=True, return_tensors=None):
            return [1, 2, 3]

        def decode(self, ids, skip_special_tokens=True):
            return ""

    class Model:
        def eval(self):
            return self

        def generate(self, prompt, **kwargs):
            raise RuntimeError("generation failed")

    result = evaluate_repository_analysis(
        Model(),
        Tokenizer(),
        [
            {"id": "task-1", "prompt": "task", "grader": lambda _answer: True},
            {"id": "task-2", "prompt": "task", "grader": lambda _answer: True},
        ],
    )
    assert result["status"] == "UNMEASURED"
    assert result["examples"] == 0
    assert result["failed"] == 2
    assert "task_completion" not in result
    assert result["traces"][0]["error"].startswith("RuntimeError")


def _fake_tokenizer():
    class T:
        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]

        def decode(self, ids, skip_special_tokens=True):
            return ""

        pad_token_id = 0

    return T()


def test_long_context_qa_empty_examples_returns_benchmarked() -> None:
    from evaluation.long_context import evaluate_long_document_qa

    result = evaluate_long_document_qa(
        lambda **kwargs: torch.zeros(1, 0, dtype=torch.long), _fake_tokenizer(), []
    )
    assert result["status"] == "UNMEASURED"


def test_repository_analysis_empty_examples_returns_benchmarked() -> None:
    from evaluation.long_context import evaluate_repository_analysis

    result = evaluate_repository_analysis(
        lambda **kwargs: torch.zeros(1, 0, dtype=torch.long), _fake_tokenizer(), []
    )
    assert result["status"] == "UNMEASURED"


def test_coding_human_eval_empty_returns_benchmarked() -> None:
    from evaluation.coding import evaluate_humaneval_style

    result = evaluate_humaneval_style(lambda x: "", [], lambda p, c: True)
    assert result.status == "UNMEASURED"


def test_coding_swe_bench_empty_returns_benchmarked() -> None:
    from evaluation.coding import evaluate_swebench_style

    result = evaluate_swebench_style(lambda x: {"passed": False}, [])
    assert result.status == "UNMEASURED"


def test_reasoning_empty_examples_returns_benchmarked() -> None:
    from evaluation.reasoning import evaluate_reasoning

    result = evaluate_reasoning("gsm", lambda x: "", [])
    assert result.status == "UNMEASURED"


def test_agent_empty_examples_returns_benchmarked() -> None:
    from evaluation.agent import evaluate_agent_tasks

    result = evaluate_agent_tasks(lambda x: {"task_completed": False}, [])
    assert result.status == "UNMEASURED"


def _touch_checkpoint(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    return checkpoint


def test_evaluation_manifest_entry_may_not_declare_a_status(tmp_path) -> None:
    result = run_evaluation(
        _config(),
        _touch_checkpoint(tmp_path),
        suite="reasoning",
        output_dir=tmp_path / "out",
        datasets={
            "reasoning": {"status": "BENCHMARKED", "accuracy": 1.0, "examples": 9, "total": 9}
        },
    )
    report = next(item for item in result["results"] if item["name"] == "reasoning")
    assert report["status"] == "UNMEASURED"
    assert "may not declare a result status" in report["reason"]
    assert report.get("accuracy") is None


def test_evaluation_allows_declared_status_only_when_requested(tmp_path) -> None:
    result = run_evaluation(
        _config(),
        _touch_checkpoint(tmp_path),
        suite="reasoning",
        output_dir=tmp_path / "out",
        allow_declared_status=True,
        datasets={
            "reasoning": {"status": "BENCHMARKED", "accuracy": 1.0, "examples": 9, "total": 9}
        },
    )
    report = next(item for item in result["results"] if item["name"] == "reasoning")
    assert report["status"] == "BENCHMARKED"
    assert report["accuracy"] == 1.0


def test_evaluation_probe_list_without_any_success_is_benchmarked(tmp_path) -> None:
    from evaluation.long_context import NeedleResult

    probes = [
        NeedleResult(4096, 0.0, None, "UNMEASURED", 0, "context_length exceeds model limit"),
        NeedleResult(4096, 50.0, None, "UNMEASURED", 0, "context_length exceeds model limit"),
    ]
    result = run_evaluation(
        _config(),
        _touch_checkpoint(tmp_path),
        suite="long_context",
        output_dir=tmp_path / "out",
        datasets={"long_context": lambda _checkpoint: probes},
    )
    report = next(item for item in result["results"] if item["name"] == "long_context")
    assert report["status"] == "UNMEASURED"
    assert "no probe was benchmarked" in report["reason"]
    assert has_benchmarked_results(result) is False


def test_evaluation_probe_list_with_one_success_is_benchmarked(tmp_path) -> None:
    from evaluation.long_context import NeedleResult

    probes = [
        NeedleResult(4096, 0.0, None, "UNMEASURED", 0, "no generation budget remains"),
        NeedleResult(4096, 50.0, True, "BENCHMARKED", 4096, None),
    ]
    result = run_evaluation(
        _config(),
        _touch_checkpoint(tmp_path),
        suite="long_context",
        output_dir=tmp_path / "out",
        datasets={"long_context": lambda _checkpoint: probes},
    )
    report = next(item for item in result["results"] if item["name"] == "long_context")
    assert report["status"] == "BENCHMARKED"
    assert report["examples"] == 1
    assert report["unbenchmarked"] == 1
    assert has_benchmarked_results(result) is True


def test_evaluation_rejects_invalid_per_probe_status(tmp_path) -> None:
    result = run_evaluation(
        _config(),
        _touch_checkpoint(tmp_path),
        suite="long_context",
        output_dir=tmp_path / "out",
        datasets={"long_context": lambda _checkpoint: [{"context_length": 8, "status": "ALMOST"}]},
    )
    report = next(item for item in result["results"] if item["name"] == "long_context")
    assert report["status"] == "UNMEASURED"
    assert "invalid per-example status" in report["reason"]


def test_evaluation_rejects_unknown_suite_name() -> None:
    with pytest.raises(ValueError, match="unsupported evaluation suite"):
        run_evaluation(_config(), suite="speed")


def test_evaluation_rejects_unknown_manifest_suite(tmp_path) -> None:
    with pytest.raises(ValueError, match="unknown evaluation suites"):
        run_evaluation(
            _config(),
            _touch_checkpoint(tmp_path),
            suite="reasoning",
            output_dir=tmp_path / "out",
            datasets={"speed": {"dataset": []}},
        )


def test_evaluation_rejects_manifest_suite_that_is_not_selected(tmp_path) -> None:
    with pytest.raises(ValueError, match="not selected"):
        run_evaluation(
            _config(),
            _touch_checkpoint(tmp_path),
            suite="reasoning",
            output_dir=tmp_path / "out",
            datasets={"coding": {"dataset": []}},
        )


def test_evaluation_without_artifact_flag_creates_no_directory(tmp_path) -> None:
    output_dir = tmp_path / "artifacts"
    result = run_evaluation(
        _config(),
        _touch_checkpoint(tmp_path),
        suite="reasoning",
        output_dir=output_dir,
        write_artifact=False,
    )
    assert not output_dir.exists()
    assert result["results"]


def test_evaluation_missing_dataset_file_is_reported_per_suite(tmp_path) -> None:
    result = run_evaluation(
        _config(),
        _touch_checkpoint(tmp_path),
        suite="reasoning",
        output_dir=tmp_path / "out",
        datasets={"reasoning": {"path": str(tmp_path / "absent.jsonl")}},
    )
    report = next(item for item in result["results"] if item["name"] == "reasoning")
    assert report["status"] == "UNMEASURED"
    assert "FileNotFoundError" in report["reason"]
    assert "evaluation dataset not found" in report["reason"]


def test_evaluation_rejects_unsupported_dataset_extension(tmp_path) -> None:
    dataset = tmp_path / "corpus.csv"
    dataset.write_text("a,b\n1,2\n", encoding="utf-8")
    result = run_evaluation(
        _config(),
        _touch_checkpoint(tmp_path),
        suite="reasoning",
        output_dir=tmp_path / "out",
        datasets={"reasoning": {"path": str(dataset)}},
    )
    report = next(item for item in result["results"] if item["name"] == "reasoning")
    assert report["status"] == "UNMEASURED"
    assert ".json or .jsonl" in report["reason"]


def test_evaluation_builtin_reasoning_manifest_is_measured(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""A JSON manifest naming an available benchmark suite will produce real measurements."""

    import inference.engine.engine as engine_module
    import training.tokenizer as tokenizer_module
    from inference.batching import GenerationResult

    class Tokenizer:
        pad_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return [1, 2]

        def decode(self, ids, skip_special_tokens=True):
            return "4"

    class Engine:
        inference_config = SimpleNamespace(max_new_tokens=1, temperature=0.0, top_p=1.0)
        max_context = 128
        model = None

        def generate_batch(self, requests):
            return [
                GenerationResult(request.request_id, list(request.prompt_ids), [2], "length", {})
                for request in requests
            ]

    manifest = {
        "reasoning": {
            "path": str(_write_examples(tmp_path)),
            "evaluator": "gsm8k",
            "device": "cpu",
        }
    }
    monkeypatch.setattr(engine_module, "InferenceEngine", lambda *_a, **_k: Engine())
    monkeypatch.setattr(tokenizer_module, "load_tokenizer", lambda _path: Tokenizer())
    result = run_evaluation(
        _config(),
        _touch_checkpoint(tmp_path),
        suite="reasoning",
        output_dir=tmp_path / "out",
        datasets=manifest,
    )
    report = next(item for item in result["results"] if item["name"] == "reasoning")
    assert report["status"] == "BENCHMARKED"
    assert report["total"] == 2
    assert has_benchmarked_results(result) is True


def _write_examples(tmp_path):
    path = tmp_path / "examples.jsonl"
    path.write_text(
        json.dumps({"question": "2+2", "answer": "4"})
        + "\n"
        + json.dumps({"question": "3+3", "answer": "6"})
        + "\n",
        encoding="utf-8",
    )
    return path


def test_coding_suite_reports_a_bad_record_instead_of_aborting() -> None:
    r"""
    One malformed sample is a failed sample, not a failed whole suite.

    The prompt-reading and generation parts each sat outside the harness's error
    handling, so a single record without a ``prompt`` took down every remaining
    sample.

    """

    from evaluation.coding import evaluate_humaneval_style

    def generate(prompt: str) -> str:
        if "explode" in prompt:
            raise RuntimeError("generation exploded")
        return prompt

    result = evaluate_humaneval_style(
        generate,
        [
            {"id": "first", "prompt": "one"},
            {"id": "malformed"},
            {"id": "explodes", "prompt": "explode"},
            {"id": "last", "prompt": "two"},
        ],
        lambda prompt, completion: prompt == completion,
    )

    assert result.total == 4
    assert result.passed == 2
    assert result.status == "BENCHMARKED"
    assert [detail["id"] for detail in result.details] == [
        "first",
        "malformed",
        "explodes",
        "last",
    ]
    assert result.details[1]["error"] == "KeyError: 'prompt'"
    assert result.details[2]["error"] == "RuntimeError: generation exploded"
    assert all(detail["passed"] is False for detail in result.details[1:3])


def test_evaluation_examples_count_only_benchmarked_probes(tmp_path) -> None:
    r"""A run that mostly times out must not report a large ``examples`` count."""

    result = run_evaluation(
        _config(),
        _touch_checkpoint(tmp_path),
        suite="long_context",
        output_dir=tmp_path / "out",
        datasets={
            "long_context": lambda _checkpoint: [
                {"context_length": 8, "status": "UNMEASURED", "reason": "timeout"},
                {"context_length": 8, "status": "UNMEASURED", "reason": "out of memory"},
                {"context_length": 8, "status": "UNMEASURED", "reason": "transport"},
                {"context_length": 8, "status": "BENCHMARKED", "found": True},
            ]
        },
    )
    report = next(item for item in result["results"] if item["name"] == "long_context")
    assert report["status"] == "BENCHMARKED"
    assert report["examples"] == 1
    assert report["unbenchmarked"] == 3
    assert len(report["results"]) == 4


def test_probe_list_without_derivable_status_is_benchmarked() -> None:
    r"""
    A probe list whose status the harness cannot read must not be counted.

    ``_entry_status`` returns ``None`` for per-example raw data, so falling through
    to per-item indexing would index a non-mapping and lose the whole suite's
    result with a TypeError, instead of reporting a partial measurement.

    """

    measured = _validated_result(
        "probe", [{"status": "BENCHMARKED", "score": 1.0}, {"status": "UNMEASURED"}]
    )
    assert measured["status"] == "BENCHMARKED"
    assert measured["examples"] == 1
    assert measured["unbenchmarked"] == 1

    for payload in ([{"status": "BENCHMARKED", "score": 1.0}, "not a mapping"], [{"score": 1.0}]):
        result = _validated_result("probe", payload)
        assert result["status"] == "UNMEASURED"
        assert "examples" not in result


def test_repository_analysis_and_long_document_qa_share_one_denominator() -> None:
    r"""
    Two long-context harnesses must score errors the same way, the same way.

    An OOM is operational information, not a wrong answer. The QA harness already
    divides by the number of questions answered; if the repository analyzer still
    divides by every attempt, a mixed run would report two different completion
    rates.

    """

    from evaluation.long_context import (
        evaluate_long_document_qa,
        evaluate_repository_analysis,
    )

    class Mixed:
        def __init__(self) -> None:
            self.calls = 0

        def eval(self) -> Mixed:
            return self

        def generate(self, ids: torch.Tensor, **_: object) -> torch.Tensor:
            self.calls += 1
            if self.calls == 1:
                raise MemoryError("out of memory")
            return torch.cat([ids, torch.zeros(1, 4, dtype=torch.long)], dim=1)

    class Tokenizer:
        def encode(self, text: str, **_: object) -> torch.Tensor:
            return torch.tensor([[1, 2, 3]])

        def decode(self, ids: list[int], **_: object) -> str:
            return "the answer"

    tasks = [{"id": key, "prompt": "p", "grader": lambda answer: True} for key in "abc"]
    repository = evaluate_repository_analysis(Mixed(), Tokenizer(), tasks)
    assert repository["examples"] == 2
    assert repository["failed"] == 1
    assert repository["task_completion"] == pytest.approx(1.0)

    documents = [
        {"id": key, "document": "d", "question": "q", "answer": "the answer"} for key in "abc"
    ]
    qa = evaluate_long_document_qa(Mixed(), Tokenizer(), documents)
    assert qa["examples"] == repository["examples"]
    assert qa["exact_match"] == pytest.approx(repository["task_completion"])
