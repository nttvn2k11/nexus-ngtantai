"""Evaluation benchmark orchestration."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, cast

from model.config import nexusConfig

SUITES: tuple[str, ...] = (
    "agent",
    "coding",
    "knowledge",
    "language",
    "long_context",
    "reasoning",
)
_ALLOWED_RESULT_STATUSES = {"BENCHMARKED", "UNMEASURED"}
_COUNT_EVIDENCE_KEYS = {"examples", "results", "tokens", "total"}
_METRIC_EVIDENCE_KEYS = {
    "accuracy",
    "correct",
    "exact_match",
    "loss",
    "passed",
    "perplexity",
    "task_completion",
    "task_completion_rate",
    "token_accuracy",
    "tool_selection_accuracy",
}


def _status(name: str, reason: str) -> dict[str, Any]:
    """Returns an unmeasured record with the given reason."""

    return {"name": name, "status": "UNMEASURED", "reason": reason}


def _has_benchmark_evidence(result: Mapping[str, Any]) -> bool:
    """Whether the record has at least one real evaluation metric."""

    has_results = bool(result.get("results"))
    return bool(
        _COUNT_EVIDENCE_KEYS.intersection(result)
        and (_METRIC_EVIDENCE_KEYS.intersection(result) or has_results)
    )


def _entry_status(entries: Sequence[Any]) -> str | None:
    """Summarizes pre-declared probe entry statuses.

    Returns ``None`` when no entry declares a status, since such a list is raw
    per-example data from which status cannot be inferred from entries.
    """

    statuses: list[str] = []
    real = False
    for entry in entries:
        if not isinstance(entry, Mapping):
            return None
        status = entry.get("status")
        if status is None:
            return None
        statuses.append(str(status))
        if status == "BENCHMARKED" and entry.get("reason") is None:
            real = True
    if not statuses:
        return None
    if any(s == "BENCHMARKED" for s in statuses) and not real:
        return "UNMEASURED"
    return "BENCHMARKED" if any(s == "BENCHMARKED" for s in statuses) else "UNMEASURED"


def _invalid_entry_status(entries: Sequence[Any]) -> str | None:
    """Checks whether any entry status is outside the two allowed statuses."""

    for entry in entries:
        if isinstance(entry, Mapping) and "status" in entry:
            status = entry["status"]
            if not isinstance(status, str) or status not in _ALLOWED_RESULT_STATUSES:
                return f"evaluator returned invalid per-example status: {status!r}"
    return None


def _jsonable(value: Any) -> Any:
    """Converts any value to JSON-safe form for artifact writing."""

    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and (value != value or value in {float("inf"), float("-inf")}):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _validated_result(name: str, value: Any) -> dict[str, Any]:
    """Normalizes and validates a raw evaluation result into a standard record."""

    payload = _jsonable(value)
    if isinstance(payload, list):
        if not payload:
            return _status(name, "evaluator returned no results")
        invalid = _invalid_entry_status(payload)
        if invalid is not None:
            return _status(name, invalid)
        derived = _entry_status(payload)
        if derived is None:
            return _status(
                name,
                f"probe list reports no status ({len(payload)} entries, "
                "so no measurement could be counted)",
            )
        if derived == "UNMEASURED":
            return _status(
                name,
                f"no probe was benchmarked ({len(payload)} unrun probes were reported)",
            )
        benchmarked = sum(
            1
            for entry in payload
            if entry["status"] == "BENCHMARKED" and entry.get("reason") is None
        )
        payload = {
            "status": "BENCHMARKED",
            "examples": benchmarked,
            "unbenchmarked": len(payload) - benchmarked,
            "results": payload,
        }
    if not isinstance(payload, Mapping):
        return _status(name, f"evaluator returned unsupported result type {type(value).__name__}")
    result = dict(payload)
    status = result.get("status")
    if status is None:
        if _has_benchmark_evidence(result):
            result["status"] = "BENCHMARKED"
        else:
            return _status(name, "evaluator result is missing status and benchmark evidence")
    elif not isinstance(status, str) or status not in _ALLOWED_RESULT_STATUSES:
        return _status(name, f"evaluator returned invalid status: {status!r}")
    elif status == "BENCHMARKED" and not _has_benchmark_evidence(result):
        return _status(name, "BENCHMARKED result is missing benchmark evidence")
    result["name"] = name
    return result


def has_benchmarked_results(artifact: Mapping[str, Any]) -> bool:
    """Reports whether the artifact has at least one suite with real measurement.

    A probe list is a suite reported per probe rather than a single status:
    needle retrieval returns a list, and the artifact keeps that shape.
    Summarizing it with the same rules as a list keeps a successful probe sweep
    from being read as unmeasured.
    """

    for item in artifact.get("results", ()):
        if (
            isinstance(item, Mapping)
            and item.get("status") == "BENCHMARKED"
            and _has_benchmark_evidence(item)
        ):
            return True
        if isinstance(item, (list, tuple)) and _entry_status(item) == "BENCHMARKED":

            def _has_real_probe(obj: Any) -> bool:
                if isinstance(obj, Mapping):
                    return obj.get("status") == "BENCHMARKED" and obj.get("reason") is None
                if isinstance(obj, (list, tuple)):
                    return any(_has_real_probe(x) for x in obj)
                return False

            if _has_real_probe(item):
                return True
    return False


def _load_records(dataset: Any) -> list[dict[str, Any]]:
    """Reads evaluation examples from a JSON/JSONL path, list, or record."""

    records: Any
    if isinstance(dataset, (str, Path)):
        path = Path(dataset)
        if not path.is_file():
            raise FileNotFoundError(f"evaluation dataset not found: {path}")
        if path.suffix.lower() == ".jsonl":
            lines = path.read_text(encoding="utf-8").splitlines()
            records = [json.loads(line) for line in lines if line.strip()]
        elif path.suffix.lower() == ".json":
            records = json.loads(path.read_text(encoding="utf-8"))
        else:
            raise ValueError(
                f"evaluation dataset must be a .json or .jsonl file: {path}",
            )
        if isinstance(records, Mapping):
            for key in ("examples", "records", "data"):
                if key in records:
                    records = records[key]
                    break
        if not isinstance(records, list):
            raise ValueError("evaluation dataset JSON must contain a list of records")
    elif isinstance(dataset, Sequence) and not isinstance(dataset, (str, bytes, bytearray)):
        records = list(dataset)
    elif isinstance(dataset, Mapping):
        records = [dataset]
    else:
        raise ValueError("evaluation dataset must be a JSON path, list, or record")
    if not all(isinstance(record, Mapping) for record in records):
        raise ValueError("evaluation dataset records must be JSON objects")
    return [dict(record) for record in records]


def _descriptor_dataset(supplied: Mapping[str, Any]) -> Any:
    """Extracts the dataset object from a suite manifest."""

    for key in ("dataset", "path", "examples", "records", "data"):
        if key in supplied:
            return supplied[key]
    return supplied


def _descriptor_evaluator(supplied: Mapping[str, Any]) -> Any:
    """Extracts the evaluator function from a suite manifest."""

    for key in ("evaluator", "type", "kind"):
        if key in supplied:
            return supplied[key]
    return None


def _answer_model(engine: Any, tokenizer: Any) -> Any:
    """Returns a shared answer-generation function for generative evaluators."""

    from inference.batching import GenerationRequest

    def generate(prompt: str) -> str:
        if tokenizer is None:
            raise ValueError("a tokenizer is required for generative evaluation")
        eos_id = getattr(tokenizer, "eos_token_id", None)
        stop_ids = (eos_id,) if isinstance(eos_id, int) and not isinstance(eos_id, bool) else ()
        request = GenerationRequest(
            request_id="evaluation",
            prompt_ids=tokenizer.encode(prompt, add_special_tokens=False),
            max_new_tokens=engine.inference_config.max_new_tokens,
            temperature=engine.inference_config.temperature,
            top_p=engine.inference_config.top_p,
            stop_token_ids=stop_ids,
        )
        result = engine.generate_batch([request])[0]
        return tokenizer.decode(result.generated_ids)

    return generate


def _record_text(record: Mapping[str, Any], *keys: str) -> str:
    """Reads a text field from a record, or names exactly which record lacks it.

    Returns ``""`` so a record with neither prompt nor answer is compared against
    the model's empty output, meaning a malformed line is scored as a *correct*
    answer: an all-garbage suite reports 1 out of 1, BENCHMARKED.
    ``evaluation/coding.py`` and ``evaluate_reasoning`` treat a missing field as a
    failed example. A corrupt dataset line is worth stopping rather than averaging.
    """

    for key in keys:
        value = record.get(key)
        if value is not None:
            return str(value)
    raise ValueError(
        f"dataset record {record.get('id', '<no id>')!r} has none of "
        f"{', '.join(repr(key) for key in keys)}: {dict(record)!r}"
    )


def _knowledge_prompt(record: Mapping[str, Any]) -> tuple[str, str]:
    """Builds a multiple-choice question and expected answer from a record."""

    choices = record.get("choices", record.get("options"))
    try:
        prompt = _record_text(record, "prompt", "question", "text", "input")
    except ValueError:
        if choices is None:
            raise
        prompt = ""
    if choices is not None and not prompt.rstrip().endswith("Answer:"):
        if isinstance(choices, Mapping):
            rendered = "\n".join(f"{key}. {value}" for key, value in choices.items())
        else:
            labels = [chr(ord("A") + index) for index in range(len(choices))]
            rendered = "\n".join(
                f"{label}. {value}" for label, value in zip(labels, choices, strict=False)
            )
        prompt = f"{prompt}\n{rendered}\nAnswer with the option label only.\nAnswer:"
    answer = record.get("answer", record.get("expected", record.get("label", "")))
    if answer is None:
        answer = ""
    if (
        choices is not None
        and isinstance(answer, int)
        and not isinstance(answer, bool)
        and 0 <= answer < len(choices)
    ):
        if isinstance(choices, Mapping):
            answer = list(choices.values())[answer]
        else:
            answer = chr(ord("A") + answer)
    return prompt, str(answer)


def _exact_grader(response: str, example: Mapping[str, Any]) -> bool:
    expected = str(example.get("answer", example.get("expected", "")))
    return response.strip().lower() == expected.strip().lower()


def _run_builtin(
    suite: str,
    evaluator: Any,
    supplied: Mapping[str, Any],
    records: list[dict[str, Any]],
    engine: Any,
    tokenizer: Any,
) -> Any:
    r"""Run a built-in suite and return the raw results for ``_validated_result`` to check."""

    from evaluation.agent import evaluate_agent_tasks
    from evaluation.coding import evaluate_humaneval_style, evaluate_swebench_style
    from evaluation.long_context import (
        evaluate_long_document_qa,
        evaluate_needle_retrieval,
        evaluate_repository_analysis,
    )
    from evaluation.perplexity import evaluate_perplexity
    from evaluation.reasoning import (
        evaluate_gsm8k_cot,
        evaluate_math_cot,
        evaluate_math_style,
        evaluate_reasoning,
    )

    answer_model = _answer_model(engine, tokenizer)
    device = str(supplied.get("device") or getattr(engine, "device", "cpu"))
    if suite == "language":
        if evaluator not in {None, "perplexity", "ppl"}:
            raise ValueError(f"unsupported language evaluator: {evaluator}")

        def batches() -> Any:
            import torch

            for record in records:
                input_ids = record.get("input_ids")
                if input_ids is None:
                    if tokenizer is None:
                        raise ValueError("a tokenizer is required for text perplexity data")
                    text = _record_text(record, "text", "content", "document", "prompt")
                    input_ids = tokenizer.encode(text, add_special_tokens=False)
                labels = record.get("labels", input_ids)
                ids = torch.tensor([list(input_ids)], dtype=torch.long, device=device)
                target = torch.tensor([list(labels)], dtype=torch.long, device=device)
                mask = torch.tensor(
                    [list(record.get("attention_mask", [1] * ids.size(1)))],
                    dtype=torch.long,
                    device=device,
                )
                target.masked_fill_(mask == 0, -100)
                yield {"input_ids": ids, "attention_mask": mask, "labels": target}

        return evaluate_perplexity(
            engine.model,
            batches(),
            device=device,
            max_batches=supplied.get("max_batches"),
        )

    if suite == "knowledge":
        examples = []
        for record in records:
            prompt, answer = _knowledge_prompt(record)
            examples.append({"prompt": prompt, "answer": answer})
        return evaluate_reasoning("knowledge", answer_model, examples)

    if suite == "reasoning":
        name = str(evaluator or "gsm8k").lower()
        reasoning_examples = [
            {
                "id": record.get("id"),
                "prompt": _record_text(record, "prompt", "question", "text", "input"),
                "answer": _record_text(record, "answer", "expected", "label"),
            }
            for record in records
        ]
        if name in {"math", "math_style"}:
            return evaluate_math_style(answer_model, reasoning_examples)
        if name in {"math_cot", "cot"}:
            return evaluate_math_cot(answer_model, reasoning_examples)
        if name in {"gsm8k_cot"}:
            return evaluate_gsm8k_cot(answer_model, reasoning_examples)
        if name != "gsm8k":
            raise ValueError(
                f"unknown reasoning evaluator {name!r}; expected one of gsm8k, math, "
                "math_style, math_cot, gsm8k_cot, cot"
            )
        return evaluate_reasoning(name, answer_model, reasoning_examples)

    if suite == "coding":
        if evaluator in {"swe", "swebench"}:
            run_patch = supplied.get("run_patch")
            if not callable(run_patch):
                raise ValueError("swebench requires a callable run_patch evaluator")
            return evaluate_swebench_style(cast(Any, run_patch), records)
        if evaluator not in {None, "humaneval", "human_eval"} or not callable(
            supplied.get("verify")
        ):
            raise ValueError("HumanEval JSON evaluation requires a callable verify evaluator")
        return evaluate_humaneval_style(answer_model, records, supplied["verify"])

    if suite == "agent":
        run_episode = supplied.get("run_episode")
        if not callable(run_episode):
            raise ValueError("agent evaluation requires a callable run_episode evaluator")
        return evaluate_agent_tasks(cast(Any, run_episode), records)

    if suite != "long_context":
        raise ValueError(f"unsupported evaluation suite: {suite}")

    name = str(evaluator or "long_document").lower()
    if name in {"needle", "needle_retrieval"}:
        return evaluate_needle_retrieval(
            engine.model,
            tokenizer,
            contexts=supplied.get("contexts", (128_000, 256_000, 512_000, 1_048_576)),
            depths=supplied.get("depths", (0.0, 50.0, 100.0)),
            needle=str(supplied.get("needle", "nexus-Needle-7f3c")),
            max_new_tokens=int(supplied.get("max_new_tokens", 32)),
            device=device,
            max_context_length=engine.max_context,
        )
    if name in {"long_document", "long_document_qa", "qa"}:
        return evaluate_long_document_qa(
            engine.model,
            tokenizer,
            records,
            device=device,
            max_context_length=engine.max_context,
        )
    if name in {"repository", "repository_analysis"}:
        grader = supplied.get("grader")
        if grader is None and not all(
            "answer" in record or "expected" in record for record in records
        ):
            raise ValueError("repository analysis requires a callable grader or expected answers")
        repository_records: list[dict[str, Any]] = []
        for record in records:

            def record_grader(answer: str, expected_record: dict[str, Any] = record) -> bool:
                if grader is not None:
                    return bool(grader(answer, expected_record))
                return _exact_grader(answer, expected_record)

            repository_records.append({**record, "grader": record_grader})
        return evaluate_repository_analysis(
            engine.model,
            tokenizer,
            repository_records,
            device=device,
            max_context_length=engine.max_context,
        )
    raise ValueError(f"unsupported long-context evaluator: {evaluator}")


def _validate_supplied_datasets(datasets: Mapping[str, Any], selected: set[str]) -> None:
    """Rejects manifests naming unknown test suites rather than silently skipping them."""

    unknown = sorted(set(datasets) - set(SUITES))
    if unknown:
        raise ValueError(
            f"unknown evaluation suites in the dataset manifest: {unknown}; "
            f"expected any of {list(SUITES)} or 'all'"
        )
    unselected = sorted(set(datasets) - selected)
    if unselected:
        raise ValueError(
            f"dataset manifest supplies suites that are not selected: {unselected}; "
            f"selected suites: {sorted(selected)}"
        )


def run_evaluation(
    config: nexusConfig,
    checkpoint: str | Path | None = None,
    *,
    suite: str = "all",
    output_dir: str | Path = "evaluation_artifacts",
    datasets: Mapping[str, Any] | None = None,
    write_artifact: bool = True,
    allow_declared_status: bool = False,
) -> dict[str, Any]:
    """Runs registered evaluation suites and persists only validated results.

    ``write_artifact`` controls side effects on ``output_dir``: pass ``False``
    when the caller already owns an explicit output file, so no artifact directory
    is created behind its back.

    ``allow_declared_status`` allows a *data* mapping to self-declare its own
    ``status``. It is off by default so a JSON manifest cannot self-declare
    ``BENCHMARKED`` for a suite that nothing has run; callables always run and are
    still checked for evidence.
    """

    if suite != "all" and suite not in SUITES:
        raise ValueError(f"unsupported evaluation suite: {suite}")
    selected = {suite} if suite != "all" else set(SUITES)
    supplied_datasets: Mapping[str, Any] = datasets or {}
    if not isinstance(supplied_datasets, Mapping):
        raise ValueError("evaluation dataset manifest must be a JSON object")
    _validate_supplied_datasets(supplied_datasets, selected)
    output_path = Path(output_dir)
    if write_artifact:
        output_path.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    checkpoint_path = Path(checkpoint) if checkpoint is not None else None
    if checkpoint_path is None:
        results.append(_status("checkpoint", "checkpoint was not provided"))
        results.extend(_status(name, "checkpoint was not provided") for name in sorted(selected))
    elif not checkpoint_path.exists():
        results.append(_status("checkpoint", f"checkpoint does not exist: {checkpoint_path}"))
        results.extend(_status(name, "checkpoint does not exist") for name in sorted(selected))
    else:
        results.append(
            {
                "name": "checkpoint",
                "status": "READY",
                "path": str(checkpoint_path.resolve()),
            }
        )
        engine_cache: dict[Any, Any] = {}
        tokenizer_cache: dict[str, Any] = {}

        def _runtime(supplied: Mapping[str, Any], *, require_tokenizer: bool) -> tuple[Any, Any]:
            from inference.engine.engine import InferenceEngine
            from training.tokenizer import load_tokenizer

            device = supplied.get("device")
            resolved = (supplied.get("tokenizer") or checkpoint_path) if require_tokenizer else None
            if require_tokenizer and resolved is None:
                raise ValueError("a tokenizer path is required")
            active_tokenizer = None
            if resolved is not None:
                tok_key = str(resolved)
                active_tokenizer = tokenizer_cache.get(tok_key)
                if active_tokenizer is None:
                    active_tokenizer = load_tokenizer(resolved)
                    tokenizer_cache[tok_key] = active_tokenizer
            active_engine = engine_cache.get(device)
            if active_engine is None:
                active_engine = InferenceEngine(
                    config,
                    checkpoint=str(checkpoint_path),
                    tokenizer=active_tokenizer,
                    device=device,
                )
                engine_cache[device] = active_engine
            return active_engine, active_tokenizer

        for name in sorted(selected):
            if name not in supplied_datasets:
                results.append(_status(name, "dataset/evaluator was not supplied"))
                continue
            supplied = supplied_datasets[name]
            try:
                if isinstance(supplied, Mapping) and "status" in supplied:
                    if not allow_declared_status:
                        raise ValueError(
                            "a suite manifest may not declare a result status; "
                            "supply a callable evaluator so the result is measured"
                        )
                    results.append(_validated_result(name, supplied))
                    continue
                if callable(supplied):
                    results.append(_validated_result(name, supplied(checkpoint_path)))
                    continue
                if not isinstance(supplied, Mapping):
                    if isinstance(supplied, (str, Path, list, tuple)):
                        supplied = {"dataset": supplied}
                    else:
                        raise ValueError("suite specification must be a mapping, path, or list")
                records = _load_records(_descriptor_dataset(supplied))
                evaluator = _descriptor_evaluator(supplied)
                require_tokenizer = name != "language" or any(
                    "input_ids" not in record for record in records
                )
                engine, tokenizer = _runtime(supplied, require_tokenizer=require_tokenizer)
                raw_result = _run_builtin(
                    name,
                    evaluator,
                    supplied,
                    records,
                    engine,
                    tokenizer,
                )
                results.append(_validated_result(name, raw_result))
            except Exception as exc:
                results.append(_status(name, f"evaluator failed: {type(exc).__name__}: {exc}"))

    artifact = {
        "schema_version": 1,
        "config": config.to_dict(),
        "suite": suite,
        "results": results,
    }
    if write_artifact:
        (output_path / "evaluation.json").write_text(
            json.dumps(artifact, indent=2, allow_nan=False),
            encoding="utf-8",
        )
    return artifact
