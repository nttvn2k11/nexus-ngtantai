"""Long-context evaluation harnesses."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class NeedleResult:
    context_length: int
    depth_percent: float
    retrieved: bool | None
    status: str
    prompt_tokens: int = 0
    reason: str | None = None


def _context_limit(model: Any, explicit: int | None) -> int | None:
    """Determines the context budget: explicit argument, model config, or None."""

    if explicit is not None:
        if explicit <= 0:
            raise ValueError("max_context_length must be positive")
        return explicit
    config = getattr(model, "config", None)
    value = getattr(config, "max_context_length", None)
    if value is None:
        value = getattr(model, "max_context_length", None)
    if value is None:
        value = getattr(model, "max_context", None)
    return int(value) if value is not None else None


def _benchmarked(
    context_length: int,
    depth_percent: float,
    reason: str,
) -> NeedleResult:
    return NeedleResult(context_length, depth_percent, None, "UNMEASURED", 0, reason)


def make_needle_prompt(
    tokenizer: Any,
    context_length: int,
    needle: str,
    depth_percent: float,
    *,
    fill_token: int | None = None,
) -> tuple[torch.Tensor, str]:
    """Builds a deterministic needle-retrieval prompt.

    The caller passes a tokenizer with ``encode`` and ``decode`` methods. The
    fill section is repeated up to the requested token budget; no quality result
    is inferred from prompt construction.
    """

    if not math.isfinite(depth_percent) or not 0.0 <= depth_percent <= 100.0:
        raise ValueError("depth_percent must be between 0 and 100")
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    needle_ids = list(tokenizer.encode(needle, add_special_tokens=False))
    if not needle_ids:
        raise ValueError("tokenizer produced an empty needle encoding")
    if len(needle_ids) > context_length:
        raise ValueError("needle encoding exceeds context_length")
    if fill_token is None:
        fill_token = getattr(tokenizer, "pad_token_id", None)
        if fill_token is None:
            fill_token = 0
    needle_position = max(
        0,
        min(context_length - len(needle_ids), int(context_length * depth_percent / 100.0)),
    )
    ids = [fill_token] * needle_position + needle_ids
    ids += [fill_token] * max(0, context_length - len(ids))
    return torch.tensor(
        [ids[:context_length]],
        dtype=torch.long,
    ), f"needle_position={needle_position};context_length={context_length}"


def _generation_budget(
    prompt_tokens: int,
    requested_tokens: int,
    limit: int | None,
) -> int:
    """Number of tokens generated after subtracting prompt and context budget."""

    if requested_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if limit is None:
        return requested_tokens
    remaining = limit - prompt_tokens
    if remaining < 0:
        raise ValueError("prompt exceeds model context limit")
    return min(requested_tokens, remaining)


def _decode_output(tokenizer: Any, output: torch.Tensor, prompt_tokens: int) -> str:
    if output.dim() != 2 or output.size(0) != 1 or output.size(1) < prompt_tokens:
        raise ValueError("model.generate returned an invalid output shape")
    return tokenizer.decode(output[0, prompt_tokens:].tolist(), skip_special_tokens=True)


def _encode_prompt(tokenizer: Any, prompt: str, device: torch.device) -> torch.Tensor:
    """Encodes a prompt with HuggingFace-style or nexus-style tokenizer."""

    try:
        encoded = tokenizer.encode(prompt, add_special_tokens=True, return_tensors="pt")
    except TypeError:
        encoded = tokenizer.encode(prompt, add_special_tokens=True)
    if isinstance(encoded, torch.Tensor):
        if encoded.dim() == 0:
            raise ValueError("tokenizer produced a scalar encoding")
        if encoded.dim() == 1:
            encoded = encoded.unsqueeze(0)
        return encoded[:1].to(device)
    if hasattr(encoded, "ids"):
        encoded = encoded.ids
    if isinstance(encoded, Mapping):
        encoded = encoded.get("input_ids", encoded.get("ids", []))
    if isinstance(encoded, Sequence) and encoded and isinstance(encoded[0], Sequence):
        encoded = encoded[0]
    ids = list(encoded)
    if not ids:
        raise ValueError("tokenizer produced an empty prompt encoding")
    return torch.tensor([ids], dtype=torch.long, device=device)


def _needle_retrieved(needle: str, text: str) -> bool:
    """Reports whether the needle appears in text as a whole token.

    A plain substring check scores a needle just for containing it: needle
    ``NEEDLEMAN-9`` lies inside ``NEEDLEMAN-90``. Anchoring both ends to a
    non-word boundary makes a hit mean the model itself produced the needle.
    """

    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", text, re.IGNORECASE) is not None


def evaluate_needle_retrieval(
    model: Any,
    tokenizer: Any,
    contexts: Sequence[int] = (128_000, 256_000, 512_000, 1_048_576),
    depths: Sequence[float] = (0.0, 50.0, 100.0),
    *,
    needle: str = "nexus-Needle-7f3c",
    device: torch.device | str = "cpu",
    max_new_tokens: int = 32,
    max_context_length: int | None = None,
) -> list[NeedleResult]:
    """Runs Needle-in-a-Haystack probes and leaves unrun probes undeclared."""

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    target = torch.device(device)
    limit = _context_limit(model, max_context_length)
    results: list[NeedleResult] = []
    modes = [(m, m.training) for m in model.modules()] if hasattr(model, "modules") else []
    eval_model = model.eval() if callable(getattr(model, "eval", None)) else model
    try:
        for context_length in contexts:
            if context_length <= 0:
                results.append(_benchmarked(context_length, 0.0, "context_length must be positive"))
                continue
            for depth in depths:
                if limit is not None and context_length > limit:
                    results.append(
                        NeedleResult(
                            context_length,
                            depth,
                            None,
                            "BENCHMARKED",
                            0,
                            f"context_length {context_length} exceeds model limit {limit}",
                        )
                    )
                    continue
                reason: str | None
                prompt: torch.Tensor | None = None
                try:
                    prompt, _ = make_needle_prompt(tokenizer, context_length, needle, depth)
                    prompt = prompt.to(target)
                    budget = _generation_budget(prompt.size(1), max_new_tokens, limit)
                    if budget <= 0:
                        results.append(
                            NeedleResult(
                                context_length,
                                depth,
                                None,
                                "BENCHMARKED",
                                0,
                                "no generation budget remains within the context limit",
                            )
                        )
                        continue
                    with torch.no_grad():
                        output = eval_model.generate(prompt, max_new_tokens=budget, temperature=0.0)
                    text = _decode_output(tokenizer, output, prompt.size(1))
                    retrieved = _needle_retrieved(needle, text)
                    status = "BENCHMARKED"
                except (MemoryError, RuntimeError, NotImplementedError, OSError, ValueError) as exc:
                    retrieved = None
                    status = "UNMEASURED"
                    reason = f"{type(exc).__name__}: {exc}"
                else:
                    reason = None
                prompt_tokens = 0 if prompt is None else prompt.size(1)
                results.append(
                    NeedleResult(context_length, depth, retrieved, status, prompt_tokens, reason)
                )
        return results
    finally:
        for m, mode in modes:
            m.train(mode)


def evaluate_long_document_qa(
    model: Any,
    tokenizer: Any,
    examples: Iterable[dict[str, Any]],
    *,
    device: torch.device | str = "cpu",
    max_context_length: int | None = None,
) -> dict[str, Any]:
    """Evaluates QA on long documents when examples are provided."""

    target = torch.device(device)
    limit = _context_limit(model, max_context_length)
    modes = [(m, m.training) for m in model.modules()] if hasattr(model, "modules") else []
    eval_model = model.eval() if callable(getattr(model, "eval", None)) else model
    answered = 0
    failed = 0
    model_failed = 0
    skipped = 0
    exact = 0
    try:
        for example in examples:
            prompt = example.get("prompt") or example.get("text", "")
            expected = next(
                (
                    str(example[key])
                    for key in ("answer", "expected")
                    if example.get(key) is not None
                ),
                None,
            )
            if expected is None:
                failed += 1
                continue
            try:
                ids = _encode_prompt(tokenizer, prompt, target)
                budget = _generation_budget(
                    ids.size(1), int(example.get("max_new_tokens", 256)), limit
                )
            except ValueError:
                skipped += 1
                continue
            if budget <= 0:
                skipped += 1
                continue
            try:
                with torch.no_grad():
                    generated = eval_model.generate(ids, max_new_tokens=budget, temperature=0.0)
                answer = _decode_output(tokenizer, generated, ids.size(1)).strip()
            except (MemoryError, RuntimeError, NotImplementedError, ValueError, OSError):
                failed += 1
                model_failed += 1
                continue
            answered += 1
            exact += int(answer.lower() == expected.strip().lower())
    finally:
        for m, mode in modes:
            m.train(mode)
    attempted = answered + model_failed
    if attempted == 0:
        return {
            "status": "BENCHMARKED" if failed > 0 else "UNMEASURED",
            "examples": 0,
            "failed": failed,
            "skipped": skipped,
        }
    if answered == 0:
        return {
            "status": "UNMEASURED",
            "examples": 0,
            "failed": failed,
            "skipped": skipped,
            "exact_match": 0.0,
        }
    return {
        "status": "BENCHMARKED",
        "examples": answered,
        "failed": failed,
        "skipped": skipped,
        "exact_match": exact / answered,
    }


def evaluate_repository_analysis(
    model: Any,
    tokenizer: Any,
    examples: Iterable[dict[str, Any]],
    *,
    device: torch.device | str = "cpu",
    max_context_length: int | None = None,
) -> dict[str, Any]:
    """Evaluates reasoning on repositories using caller-supplied tasks and graders."""

    target = torch.device(device)
    limit = _context_limit(model, max_context_length)
    modes = [(m, m.training) for m in model.modules()] if hasattr(model, "modules") else []
    eval_model = model.eval() if callable(getattr(model, "eval", None)) else model
    completed = 0
    total = 0
    failed = 0
    traces: list[dict[str, Any]] = []
    try:
        for example in examples:
            total += 1
            prompt = example.get("prompt", "")
            try:
                ids = _encode_prompt(tokenizer, prompt, target)
                budget = _generation_budget(
                    ids.size(1), int(example.get("max_new_tokens", 512)), limit
                )
                if budget <= 0:
                    raise ValueError("no generation budget remains within the context limit")
                with torch.no_grad():
                    generated = eval_model.generate(ids, max_new_tokens=budget, temperature=0.0)
                answer = _decode_output(tokenizer, generated, ids.size(1))
            except (MemoryError, RuntimeError, NotImplementedError, ValueError, OSError) as exc:
                failed += 1
                traces.append(
                    {
                        "example_id": example.get("id"),
                        "passed": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            grader = example.get("grader")
            error = None
            if callable(grader):
                try:
                    passed = bool(grader(answer))
                except Exception as exc:
                    passed = False
                    error = f"{type(exc).__name__}: {exc}"
            else:
                passed = False
                error = "no grader supplied"
            completed += int(passed)
            traces.append({"example_id": example.get("id"), "passed": passed, "error": error})
    finally:
        for m, mode in modes:
            m.train(mode)
    if total == 0:
        return {"status": "UNMEASURED", "examples": 0}
    answered = total - failed
    if answered == 0:
        return {
            "status": "UNMEASURED",
            "examples": 0,
            "failed": failed,
            "traces": traces,
        }
    return {
        "status": "BENCHMARKED",
        "examples": answered,
        "failed": failed,
        "task_completion": completed / answered,
        "traces": traces,
    }
