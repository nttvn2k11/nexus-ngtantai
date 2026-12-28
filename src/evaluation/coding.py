"""Programming capability evaluation harnesses."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any


@dataclass
class CodingResult:
    suite: str
    passed: int
    total: int
    status: str
    details: list[dict[str, Any]]


def evaluate_humaneval_style(
    generate_completion: Callable[[str], str],
    examples: Iterable[dict[str, Any]],
    verifier: Callable[[str, str], bool],
) -> CodingResult:
    """Scores HumanEval: each example sends the prompt through ``generate_completion`` then
    ``verifier`` says whether the answer is correct.

    An errored example counts as wrong, not crashing the harness; a fully failed
    run reports ``UNMEASURED``.
    """

    details: list[dict[str, Any]] = []
    passed = 0
    total = 0
    failed = 0
    for example in examples:
        total += 1
        prompt = ""
        ok = False
        error = None
        try:
            prompt = str(example["prompt"])
            completion = generate_completion(prompt)
            ok = bool(verifier(prompt, completion))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        failed += int(error is not None)
        passed += int(ok)
        details.append({"id": example.get("id"), "passed": ok, "error": error})
    return CodingResult(
        "HumanEval-style",
        passed,
        total,
        "UNMEASURED" if total == 0 or failed == total else "BENCHMARKED",
        details,
    )


def evaluate_swebench_style(
    run_patch: Callable[[dict[str, Any]], dict[str, Any]],
    examples: Iterable[dict[str, Any]],
) -> CodingResult:
    """Scores SWE-bench-style: each example runs ``run_patch`` and reads ``passed``.

    A failed patch is a scored miss, not a harness crash.
    """

    details: list[dict[str, Any]] = []
    passed = 0
    total = 0
    for example in examples:
        total += 1
        try:
            result = run_patch(example)
            ok = bool(result.get("passed", False))
            error = result.get("error")
        except Exception as exc:
            ok = False
            error = f"{type(exc).__name__}: {exc}"
        passed += int(ok)
        details.append({"instance_id": example.get("instance_id"), "passed": ok, "error": error})
    return CodingResult(
        "SWE-bench-style",
        passed,
        total,
        "BENCHMARKED" if total else "UNMEASURED",
        details,
    )
