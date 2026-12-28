"""Agent evaluation and tool use."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentResult:
    tool_selection_accuracy: float | None
    task_completion_rate: float | None
    completed: int
    total: int
    status: str
    traces: list[dict[str, Any]] = field(default_factory=list)


def evaluate_agent_tasks(
    run_episode: Callable[[dict[str, Any]], dict[str, Any]],
    examples: Iterable[dict[str, Any]],
) -> AgentResult:
    """Runs ``run_episode`` on each example and returns agent metrics.

    An errored example is logged with ``error`` without crashing the whole harness,
    and a fully failed run reports ``UNMEASURED`` instead of an unreliable 0.0 rate.
    """

    traces: list[dict[str, Any]] = []
    completed = 0
    total = 0
    selection_correct = 0
    selection_total = 0
    failed = 0
    for example in examples:
        total += 1
        try:
            result = run_episode(example)
            completed += int(bool(result.get("task_completed", False)))
            if "tool_selection_correct" in result:
                selection_total += 1
                selection_correct += int(bool(result["tool_selection_correct"]))
            traces.append({"id": example.get("id"), "result": result})
        except Exception as exc:
            failed += 1
            traces.append({"id": example.get("id"), "error": f"{type(exc).__name__}: {exc}"})
    if total == 0 or failed == total:
        return AgentResult(None, None, 0, total, "UNMEASURED", traces)
    return AgentResult(
        tool_selection_accuracy=(selection_correct / selection_total if selection_total else None),
        task_completion_rate=completed / total,
        completed=completed,
        total=total,
        status="BENCHMARKED",
        traces=traces,
    )
