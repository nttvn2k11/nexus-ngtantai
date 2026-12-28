"""Reasoning capability evaluation harnesses."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from model.reasoning import ReasoningConfig, build_reasoning_prompt, split_reasoning_text


@dataclass
class ReasoningResult:
    suite: str
    correct: int
    total: int
    status: str
    examples: list[dict[str, Any]]


def _normalize_answer(value: str) -> str:
    value = value.lower().strip()
    value = value.replace(",", "")
    return re.sub(r"\s+", " ", value)


def evaluate_reasoning(
    suite: str,
    answer_model: Callable[[str], str],
    examples: Iterable[dict[str, Any]],
    *,
    answer_extractor: Callable[[str], str] | None = None,
    prompt_template: Callable[[str], str] | None = None,
    reasoning_config: ReasoningConfig | None = None,
) -> ReasoningResult:
    """Scores a model's answers on reasoning examples.

    ``prompt_template`` rewrites each prompt before it reaches the model; helper
    chain-of-thought :func:`build_reasoning_prompt` is the common choice. When
    ``reasoning_config`` is given, the model output is parsed by
    :func:`split_reasoning_text`: only the answer is scored while the reasoning
    is recorded alongside each example.
    """

    details: list[dict[str, Any]] = []
    correct = 0
    total = 0
    failed = 0
    extractor = answer_extractor or _normalize_answer
    for example in examples:
        total += 1
        reasoning_text: str | None = None
        exc_text: str | None
        try:
            prompt = str(example["prompt"])
            if prompt_template is not None:
                prompt = prompt_template(prompt)
            output = answer_model(prompt)
            if reasoning_config is not None:
                trace = split_reasoning_text(output, reasoning_config)
                reasoning_text = trace.reasoning
                output = trace.answer if trace.used_reasoning else output
            actual = extractor(output)
            expected = extractor(str(example["answer"]))
            ok = actual == expected
        except Exception as exc:
            actual = ""
            ok = False
            exc_text = f"{type(exc).__name__}: {exc}"
        else:
            exc_text = None
        correct += int(ok)
        failed += int(exc_text is not None)
        details.append(
            {
                "id": example.get("id"),
                "correct": ok,
                "actual": actual,
                "error": exc_text,
                "reasoning": reasoning_text,
            }
        )
    status = "UNMEASURED" if total == 0 or failed == total else "BENCHMARKED"
    return ReasoningResult(suite, correct, total, status, details)


def evaluate_gsm8k_style(
    answer_model: Callable[[str], str],
    examples: Iterable[dict[str, Any]],
) -> ReasoningResult:
    return evaluate_reasoning("GSM8K-style", answer_model, examples)


def evaluate_math_style(
    answer_model: Callable[[str], str],
    examples: Iterable[dict[str, Any]],
) -> ReasoningResult:
    return evaluate_reasoning("MATH-style", answer_model, examples)


def _evaluate_cot(
    suite: str,
    answer_model: Callable[[str], str],
    examples: Iterable[dict[str, Any]],
    config: ReasoningConfig | None,
) -> ReasoningResult:
    selected = config or ReasoningConfig(enable=True)
    return evaluate_reasoning(
        suite,
        answer_model,
        examples,
        prompt_template=lambda prompt: build_reasoning_prompt(prompt, selected),
        reasoning_config=selected,
    )


def evaluate_gsm8k_cot(
    answer_model: Callable[[str], str],
    examples: Iterable[dict[str, Any]],
    config: ReasoningConfig | None = None,
) -> ReasoningResult:
    """GSM8K-style CoT test suite with chain-of-thought prompting and answer extraction."""

    return _evaluate_cot("GSM8K-style (CoT)", answer_model, examples, config)


def evaluate_math_cot(
    answer_model: Callable[[str], str],
    examples: Iterable[dict[str, Any]],
    config: ReasoningConfig | None = None,
) -> ReasoningResult:
    """MATH-style CoT test suite with chain-of-thought prompting and answer extraction."""

    return _evaluate_cot("MATH-style (CoT)", answer_model, examples, config)
