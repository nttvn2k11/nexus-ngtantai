"""Primitives for dynamic batching and continuous batching."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from threading import Condition
from typing import Any

import torch

StreamCallback = Callable[[str, int, int], None]


@dataclass
class GenerationRequest:
    """A text generation request sent to the engine scheduler."""

    request_id: str
    prompt_ids: Sequence[int]
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 0.95
    stop_token_ids: tuple[int, ...] = ()
    stream: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    stream_callback: StreamCallback | None = None
    prefix_embeds: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        if isinstance(self.prompt_ids, (str, bytes)) or not isinstance(self.prompt_ids, Sequence):
            raise ValueError("prompt_ids must be a sequence of token ids")
        if not self.prompt_ids:
            raise ValueError("prompt_ids must not be empty")
        if any(
            not isinstance(token, int) or isinstance(token, bool) or token < 0
            for token in self.prompt_ids
        ):
            raise ValueError("prompt_ids must contain non-negative integers")
        if not isinstance(self.max_new_tokens, int) or isinstance(self.max_new_tokens, bool):
            raise ValueError("max_new_tokens must be an integer")
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if not math.isfinite(self.top_p) or not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be finite and in (0, 1]")
        if any(
            not isinstance(token, int) or isinstance(token, bool) or token < 0
            for token in self.stop_token_ids
        ):
            raise ValueError("stop_token_ids must contain non-negative integers")
        if not isinstance(self.stream, bool):
            raise ValueError("stream must be a boolean")
        if self.stream_callback is not None and not callable(self.stream_callback):
            raise ValueError("stream_callback must be callable when provided")

    @property
    def prompt_tokens(self) -> int:
        return len(self.prompt_ids)


@dataclass
class GenerationResult:
    """The final result of a generation request."""

    request_id: str
    input_ids: list[int]
    generated_ids: list[int]
    finish_reason: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def output_ids(self) -> list[int]:
        return [*self.input_ids, *self.generated_ids]


@dataclass
class RequestState:
    """Tracking state of a request being served by the engine."""

    request: GenerationRequest
    input_ids: list[int]
    generated_ids: list[int] = field(default_factory=list)
    finished: bool = False
    finish_reason: str = "length"
    error: str | None = None
    pending_token_id: int | None = None

    @property
    def total_length(self) -> int:
        return len(self.input_ids) + len(self.generated_ids)

    def to_result(self) -> GenerationResult:
        return GenerationResult(
            request_id=self.request.request_id,
            input_ids=list(self.input_ids),
            generated_ids=list(self.generated_ids),
            finish_reason=self.finish_reason,
            metadata=dict(self.request.metadata),
        )


def _reserved_tokens(state: RequestState) -> int:
    """Number of tokens a request can still occupy: stored length plus unused budget.

    ``max_new_tokens`` caps the growth a state has not yet generated, and a
    budget measured only on stored length would be exceeded as soon as decode
    starts appending. A state that has finished generating is allowed to count
    only stored tokens.
    """

    remaining = state.request.max_new_tokens - len(state.generated_ids)
    return state.total_length + max(0, remaining)


class DynamicBatcher:
    """Queues waiting requests into a continuous batch with limits."""

    def __init__(
        self,
        max_batch_size: int = 32,
        max_total_tokens: int | None = None,
        max_queue: int | None = None,
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if max_total_tokens is not None and max_total_tokens <= 0:
            raise ValueError("max_total_tokens must be positive when provided")
        if max_queue is not None and max_queue <= 0:
            raise ValueError("max_queue must be positive when provided")
        self.max_batch_size = max_batch_size
        self.max_total_tokens = max_total_tokens
        self.max_queue = max_queue
        self._queue: deque[RequestState] = deque()
        self._condition = Condition()

    @property
    def pending(self) -> int:
        with self._condition:
            return len(self._queue)

    def add(self, request: GenerationRequest) -> RequestState:
        state = RequestState(request=request, input_ids=list(request.prompt_ids))
        with self._condition:
            if self.max_queue is not None and len(self._queue) >= self.max_queue:
                raise RuntimeError(f"request queue is full: max_queue={self.max_queue}")
            self._queue.append(state)
            self._condition.notify_all()
        return state

    def extend(self, requests: Iterable[GenerationRequest]) -> list[RequestState]:
        return [self.add(request) for request in requests]

    def admit(self, active: Sequence[RequestState]) -> list[RequestState]:
        """Moves requests that just got a slot into the next scheduling round.

        A strict FIFO ``break`` when a prompt exceeds budget creates a queue bottleneck:
        a long context can block short requests behind it from entering the decode batch.
        Instead rotate the queue by one turn, keeping the token budget firm while
        independent requests still make progress. Requests that don't fit remain in
        the queue in their relative order.

        The token budget is calculated per state's reserved footprint -- stored length
        plus not-yet-generated portion -- so a prompt that fits on its own cannot exceed
        the budget once decode starts extending the chain. A budget-exceeding candidate
        costs one check, not a batch slot, so an oversized prompt can no longer leave
        a batch slot unused.
        """

        admitted: list[RequestState] = []
        with self._condition:
            active_tokens = sum(_reserved_tokens(state) for state in active)
            available_slots = self.max_batch_size - len(active)
            rotations = len(self._queue)
            while rotations and available_slots > 0:
                candidate = self._queue.popleft()
                rotations -= 1
                if (
                    self.max_total_tokens is not None
                    and active_tokens + _reserved_tokens(candidate) > self.max_total_tokens
                ):
                    self._queue.append(candidate)
                    continue
                admitted.append(candidate)
                active_tokens += _reserved_tokens(candidate)
                available_slots -= 1
        return admitted

    def pop(self) -> RequestState | None:
        """Pop and return a queued state without blocking."""
        with self._condition:
            if not self._queue:
                return None
            return self._queue.popleft()

    def wait_for_work(self, timeout: float | None = None) -> bool:
        """Wait until a request is queued; return whether there is work to do."""
        with self._condition:
            if self._queue:
                return True
            return self._condition.wait(timeout) and bool(self._queue)

    def clear(self) -> None:
        with self._condition:
            self._queue.clear()

    def wake(self) -> None:
        """Wake a scheduler waiting for work in the queue."""
        with self._condition:
            self._condition.notify_all()


def pad_token_batch(
    sequences: Sequence[Sequence[int]],
    *,
    pad_token_id: int,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, list[int]]:
    """Pads a list of token sequences to the longest sequence.

    Uses a single allocation + scatter instead of a Python loop per sequence,
    which eliminates kernel launch overhead per sequence and enables batched
    memory initialization. For large batches, this is significantly faster.
    """
    if not sequences:
        return torch.empty(0, 0, dtype=torch.long, device=device), []

    lengths = [len(seq) for seq in sequences]
    max_length = max(lengths)
    batch_size = len(sequences)

    tensor = torch.full((batch_size, max_length), pad_token_id, dtype=torch.long, device=device)

    total_tokens = sum(lengths)
    if total_tokens == 0:
        return tensor, lengths

    flat_values = torch.empty(total_tokens, dtype=torch.long, device=device)
    flat_indices = torch.empty(total_tokens, dtype=torch.long, device=device)

    pos = 0
    for i, (seq, seq_len) in enumerate(zip(sequences, lengths, strict=True)):
        if seq_len == 0:
            continue
        offsets = torch.arange(seq_len, dtype=torch.long, device=device)
        flat_indices[pos : pos + seq_len] = i * max_length + offsets
        flat_values[pos : pos + seq_len] = torch.as_tensor(seq, dtype=torch.long, device=device)
        pos += seq_len

    tensor.view(-1).index_copy_(0, flat_indices[:pos], flat_values[:pos])

    return tensor, lengths


def attention_mask_from_lengths(
    lengths: Sequence[int],
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Causal mask from sequence lengths in the batch: True if position < length.

    The result is ``[batch, max_length]`` used to merge into the model's attention mask.
    """

    max_length = max(lengths, default=0)
    positions = torch.arange(max_length, device=device)
    length_tensor = torch.as_tensor(lengths, device=device)
    return positions[None, :] < length_tensor[:, None]


__all__ = [
    "DynamicBatcher",
    "GenerationRequest",
    "GenerationResult",
    "RequestState",
    "attention_mask_from_lengths",
    "pad_token_batch",
]
