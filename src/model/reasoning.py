"""Prompt chain-of-thought, decode per phase, and output analysis.

Reasoning is a decode-time contract, not a model weight change:
a request asks the model to write intermediate steps inside clear markers, then
emit the final answer inside the second marker pair. This module owns the marker
contract, prompt building, and parsing functions used by
:meth:`model.core.model.nexusForCausalLM.generate_with_reasoning`, serving classes,
and evaluation harnesses.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ReasoningConfig",
    "ReasoningGeneration",
    "ReasoningTrace",
    "build_answer_prompt",
    "build_reasoning_prompt",
    "encode_marker_ids",
    "extract_final_answer",
    "split_reasoning_text",
    "strip_answer_markers",
    "validate_marker_ids",
    "validate_marker_sequences",
]


@dataclass(frozen=True)
class ReasoningConfig:
    """Marker contract and token budget for chain-of-thought decoding."""

    enable: bool = False
    max_reasoning_tokens: int = 1024
    instruction: str | None = None
    reasoning_open: str = "<reasoning>"
    reasoning_close: str = "</reasoning>"
    answer_open: str = "<answer>"
    answer_close: str = "</answer>"

    def __post_init__(self) -> None:
        if not isinstance(self.enable, bool):
            raise ValueError("reasoning enable must be a boolean")
        if (
            isinstance(self.max_reasoning_tokens, bool)
            or not isinstance(self.max_reasoning_tokens, int)
            or self.max_reasoning_tokens < 0
        ):
            raise ValueError("reasoning max_reasoning_tokens must be a non-negative integer")
        markers = {
            "reasoning_open": self.reasoning_open,
            "reasoning_close": self.reasoning_close,
            "answer_open": self.answer_open,
            "answer_close": self.answer_close,
        }
        for name, value in markers.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"reasoning {name} must be a non-empty string")
        if len(set(markers.values())) != len(markers):
            raise ValueError("reasoning markers must be distinct")
        if (
            self.reasoning_open in self.reasoning_close
            or self.reasoning_close in self.reasoning_open
        ):
            raise ValueError("reasoning open/close markers must not contain each other")
        if self.answer_open in self.answer_close or self.answer_close in self.answer_open:
            raise ValueError("answer open/close markers must not contain each other")
        if self.instruction is not None and not isinstance(self.instruction, str):
            raise ValueError("reasoning instruction must be a string when provided")

    def resolved_instruction(self) -> str:
        """Return the configured instruction, or the default marker contract."""

        if self.instruction is not None and self.instruction.strip():
            return self.instruction.strip()
        return (
            "Think through the problem step by step and write the reasoning between "
            f"{self.reasoning_open} and {self.reasoning_close}. Then write only the "
            f"final answer between {self.answer_open} and {self.answer_close}."
        )


@dataclass
class ReasoningTrace:
    """The reasoning and answer portions split out from generated text."""

    reasoning: str = ""
    answer: str = ""
    used_reasoning: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "reasoning": self.reasoning,
            "answer": self.answer,
            "used_reasoning": self.used_reasoning,
        }


@dataclass
class ReasoningGeneration:
    """Token-level result of ``nexusForCausalLM.generate_with_reasoning``."""

    input_ids: list[int]
    reasoning_ids: list[int]
    answer_ids: list[int]
    full_ids: list[int]
    reasoning_exhausted: bool = False
    finish_reason: str = "length"
    marker_ids: list[int] = field(default_factory=list)

    @property
    def generated_ids(self) -> list[int]:
        """Ids generated after the prompt, including closing markers."""

        return self.full_ids[len(self.input_ids) :]

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_ids": self.input_ids,
            "reasoning_ids": self.reasoning_ids,
            "answer_ids": self.answer_ids,
            "full_ids": self.full_ids,
            "generated_ids": self.generated_ids,
            "reasoning_exhausted": self.reasoning_exhausted,
            "finish_reason": self.finish_reason,
            "marker_ids": self.marker_ids,
        }


def build_reasoning_prompt(prompt: str, config: ReasoningConfig | None = None) -> str:
    """Wrap the user prompt with chain-of-thought instruction and open marker."""

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    selected = config or ReasoningConfig()
    return (
        f"{selected.resolved_instruction()}\n\n"
        f"Question: {prompt.strip()}\n\n"
        f"{selected.reasoning_open}\n"
    )


def _answer_section(text: str, config: ReasoningConfig) -> str:
    """Remove answer markers from ``text`` and return the portion between them."""

    answer = text
    if config.answer_open in answer:
        _, _, answer = answer.partition(config.answer_open)
    if config.answer_close in answer:
        answer, _, _ = answer.partition(config.answer_close)
    return answer


def split_reasoning_text(text: str, config: ReasoningConfig | None = None) -> ReasoningTrace:
    """Split generated text into reasoning and answer parts.

    The parser is lenient so that imperfectly formatted text still yields a
    usable answer: if the open marker is missing, everything before the close
    marker counts as reasoning, and a response with no markers is reported as
    the answer with ``used_reasoning`` set to false.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    selected = config or ReasoningConfig()
    used_reasoning = selected.reasoning_open in text or selected.reasoning_close in text
    reasoning = ""
    remainder = text
    if selected.reasoning_open in text:
        _, _, after_open = text.partition(selected.reasoning_open)
        if selected.reasoning_close in after_open:
            reasoning, _, remainder = after_open.partition(selected.reasoning_close)
        else:
            remainder = after_open
        used_reasoning = True
    elif selected.reasoning_close in text:
        reasoning, _, remainder = text.partition(selected.reasoning_close)
        used_reasoning = True
    if selected.answer_open in remainder:
        used_reasoning = True
    answer = _answer_section(remainder, selected)
    return ReasoningTrace(
        reasoning=reasoning.strip(),
        answer=answer.strip(),
        used_reasoning=used_reasoning,
    )


def extract_final_answer(text: str, config: ReasoningConfig | None = None) -> str:
    """Return the answer part, or fall back to the entire text if none."""

    trace = split_reasoning_text(text, config)
    if trace.used_reasoning:
        return trace.answer
    return text.strip()


def strip_answer_markers(text: str, config: ReasoningConfig | None = None) -> str:
    """Remove answer markers from text that contains only the answer phase."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return _answer_section(text, config or ReasoningConfig()).strip()


def build_answer_prompt(
    cot_prompt: str,
    generated_text: str,
    config: ReasoningConfig | None = None,
) -> str:
    """Append a chain-of-thought record to force the model to continue answering.

    Only ``generated_text`` is inspected for existing markers: the instruction in
    ``cot_prompt`` also references them, and a marker mentioned in the instruction
    is not a marker the model actually emitted. Closing markers already present in
    generated text are not duplicated, so this function works both when the
    reasoning phase hits the token budget and when it stops after emitting the
    closing marker.
    """

    if not isinstance(cot_prompt, str) or not isinstance(generated_text, str):
        raise TypeError("cot_prompt and generated_text must be strings")
    selected = config or ReasoningConfig()
    base = f"{cot_prompt}{generated_text}"
    if selected.reasoning_close not in generated_text:
        base = f"{base}\n{selected.reasoning_close}"
    if selected.answer_open not in generated_text:
        base = f"{base}\n{selected.answer_open}"
    return f"{base}\n"


def encode_marker_ids(tokenizer: Any, text: str) -> list[int]:
    """Encode marker text with the tokenizer, without special tokens when supported."""

    if tokenizer is None or not hasattr(tokenizer, "encode"):
        raise ValueError("a tokenizer with an encode method is required")
    if not isinstance(text, str) or not text:
        raise ValueError("marker text must be a non-empty string")
    try:
        encoded = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        encoded = tokenizer.encode(text)
    ids = [int(token) for token in encoded]
    if not ids:
        raise ValueError("marker text encoded to zero tokens")
    return ids


def validate_marker_sequences(
    sequences: Sequence[Sequence[int]],
    name: str,
    vocab_size: int,
) -> list[tuple[int, ...]]:
    """Validate a sequence of non-empty token id sequences within the vocabulary."""

    if isinstance(sequences, (str, bytes)) or not isinstance(sequences, Sequence):
        raise TypeError(f"{name} must be a sequence of token id sequences")
    validated: list[tuple[int, ...]] = []
    for sequence in sequences:
        if isinstance(sequence, (str, bytes)) or not isinstance(sequence, Sequence) or not sequence:
            raise ValueError(f"{name} must contain non-empty token id sequences")
        tokens: list[int] = []
        for token in sequence:
            if (
                isinstance(token, bool)
                or not isinstance(token, int)
                or token < 0
                or token >= vocab_size
            ):
                raise ValueError(f"{name} must contain token ids within the model vocabulary")
            tokens.append(token)
        validated.append(tuple(tokens))
    return validated


def validate_marker_ids(ids: Sequence[int], name: str, vocab_size: int) -> list[int]:
    """Validate a flat sequence of token ids within the model vocabulary."""

    if isinstance(ids, (str, bytes)) or not isinstance(ids, Sequence):
        raise TypeError(f"{name} must be a sequence of token ids")
    validated: list[int] = []
    for token in ids:
        if (
            isinstance(token, bool)
            or not isinstance(token, int)
            or token < 0
            or token >= vocab_size
        ):
            raise ValueError(f"{name} must contain token ids within the model vocabulary")
        validated.append(token)
    return validated
