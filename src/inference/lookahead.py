"""Lookahead decoding: accelerates token generation without loss and without a draft model.

Three properties of this module, each a constraint rather than a marketing promise:

**No quality loss.** Every emitted token is decided by the target model. Candidates
are only guesses; at each position in the verification pass, the target model picks
its own token (``argmax`` at temperature 0, one draw from its own distribution when
temperature > 0). If the candidate matches that choice, it is kept; if it diverges,
it is replaced by that very choice. So the output distribution is the target model's
distribution, and at temperature 0 output matches greedy step-by-step decoding. No
weights are changed, no tokens are dropped, no layers are skipped.

**No extra model memory.** Unlike classical speculative decoding, here there is no
draft model: candidates come from n-gram lookup in the prompt history plus generated
text. A workload that quotes, edits code, or QA over documents repeats passages of
text already present, so a token sequence just appeared tends to appear again
immediately after.

**No recomputation.** The dense KV cache is kept across steps and truncated to the
right position when a candidate is rejected, so each forward pass of the target model
feeds more than one token and no history is recomputed. The truncated part is a
``narrow`` on the token axis (view, not copy), not a lossy compression.

Deliberate limitation: verification uses one forward pass on ``[pending token] +
candidates`` with a single batch, so the module serves one request at a time. For
continuous batching, the engine still uses its paging path; see
``InferenceEngine(..., lookahead=LookaheadConfig())``.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch
from torch import nn

from model.sampling import sample_next_token_tensor


class LookaheadUnsupported(NotImplementedError):
    """This stack has no per-token cache cell to truncate after verification.

    State-space and linear attention layers store a recurrent state instead of a
    per-token key/value pair. Truncating that state to a length is meaningless, so
    the module rejects rather than truncating blindly and returning a plausible
    sequence.
    """


@dataclass(frozen=True)
class LookaheadConfig:
    """Parameters of the lookahead path.

    ``max_candidates`` is the maximum number of tokens proposed per verification
    pass; one forward returns at most ``max_candidates + 1`` tokens. ``min_ngram`` /
    ``max_ngram`` are lookup window lengths: short windows match more but often
    suggest garbage, long windows match less but are almost always correct.
    ``max_index_entries`` caps n-gram index memory, which is the only thing here
    that grows with session length.
    """

    max_candidates: int = 8
    min_ngram: int = 2
    max_ngram: int = 3
    max_index_entries: int = 200_000

    def __post_init__(self) -> None:
        for name in ("max_candidates", "min_ngram", "max_ngram", "max_index_entries"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"lookahead {name} must be an integer")
        if self.max_candidates <= 0:
            raise ValueError("lookahead max_candidates must be positive")
        if self.min_ngram < 1:
            raise ValueError("lookahead min_ngram must be at least 1")
        if self.max_ngram < self.min_ngram:
            raise ValueError("lookahead max_ngram must be at least min_ngram")
        if self.max_index_entries <= 0:
            raise ValueError("lookahead max_index_entries must be positive")


class NGramProposer:
    """Proposes next tokens using n-grams seen in its own history.

    The index stores, for each n-gram, a few of the most recent ending positions.
    It is updated incrementally as new tokens are emitted, so per-step cost is
    O(max_ngram) rather than a full history rescan. When ``max_entries`` is
    exceeded, the least recently used entry is dropped: a long sequence is not
    allowed to turn the index into a second copy of the whole session.

    ``propose`` returns the longest candidate found from the longest matching
    window, reading the continuation directly from history. It never proposes the
    current suffix itself (a match ending exactly at the last position has no
    continuation), and it re-verifies the n-gram at the stored position before
    using it, so a stale entry cannot suggest the continuation of a different
    sequence.
    """

    def __init__(self, config: LookaheadConfig | None = None) -> None:
        self.config = config or LookaheadConfig()
        self._positions: OrderedDict[tuple[int, ...], deque[int]] = OrderedDict()
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._positions.clear()

    def observe(self, token_ids: Sequence[int], start: int = 0) -> None:
        """Records every n-gram ending at positions ``start..len(token_ids)-1``."""

        ids = token_ids
        length = len(ids)
        first = max(0, start)
        if length < self.config.min_ngram or first > length:
            return
        with self._lock:
            for end in range(max(first, self.config.min_ngram), length + 1):
                for size in range(self.config.min_ngram, self.config.max_ngram + 1):
                    if end < size:
                        continue
                    key = tuple(int(token) for token in ids[end - size : end])
                    slot = self._positions.get(key)
                    if slot is None:
                        slot = deque(maxlen=4)
                        self._positions[key] = slot
                        while len(self._positions) > self.config.max_index_entries:
                            self._positions.popitem(last=False)
                    else:
                        self._positions.move_to_end(key)
                    if slot and slot[-1] == end:
                        continue
                    slot.append(end)

    def propose(self, token_ids: Sequence[int], limit: int) -> list[int]:
        """Longest continuation (up to ``limit`` tokens) of a seen suffix."""

        if limit <= 0:
            return []
        ids = token_ids
        if len(ids) < self.config.min_ngram:
            return []
        longest = min(self.config.max_ngram, len(ids))
        with self._lock:
            for size in range(longest, self.config.min_ngram - 1, -1):
                key = tuple(int(token) for token in ids[-size:])
                positions = self._positions.get(key)
                if not positions:
                    continue
                candidates = [
                    end
                    for end in positions
                    if end < len(ids)
                    and tuple(int(token) for token in ids[end - size : end]) == key
                ]
                if candidates:
                    continuation = ids[min(candidates) :][:limit]
                    if continuation:
                        return [int(token) for token in continuation]
        return []


def _truncate_entry(entry: Any, keep: int) -> Any:
    tensor = entry[0]
    axis = 2 if tensor.dim() == 4 else 1
    if tensor.dim() not in (3, 4):
        raise LookaheadUnsupported(
            "a dense KV entry must have shape [batch, heads, tokens, width] or "
            f"[batch, tokens, width]; got {tuple(tensor.shape)}"
        )
    if keep < 0 or keep > tensor.size(axis):
        raise ValueError(f"cannot keep {keep} cached tokens out of {tensor.size(axis)}")
    return tuple(
        piece.narrow(axis, 0, keep) if isinstance(piece, torch.Tensor) else piece for piece in entry
    )


def truncate_cache(cache: Sequence[Any] | None, keep: int) -> list[Any] | None:
    """Truncates dense KV cache to exactly ``keep`` leading tokens, keeping everything else.

    Used to roll back candidates rejected by the target model: a verification pass
    writes key/value for both ``[pending token] + candidates``, and the rejected
    portion must leave the cache before the next step -- otherwise the subsequent
    sequence would attend to tokens it never generated.
    """

    if cache is None:
        return None
    truncated: list[Any] = []
    for entry in cache:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise LookaheadUnsupported(
                "the model returned a cache entry without a per-token key/value pair; "
                "lookahead decoding cannot roll a recurrent state back"
            )
        truncated.append(_truncate_entry(entry, keep))
    return truncated


def _cache_bytes(cache: Sequence[Any] | None) -> int:
    if not cache:
        return 0
    total = 0
    for entry in cache:
        for piece in entry:
            if isinstance(piece, torch.Tensor):
                total += piece.numel() * piece.element_size()
    return total


@dataclass
class LookaheadStats:
    """Log of one generation: measured, not estimated.

    ``forward_passes`` counts target model forward passes (including prefill), so
    ``emitted_tokens / forward_passes`` is the real tokens per pass -- the quantity
    that determines speed. ``cache_bytes`` is the actual KV memory held.
    """

    forward_passes: int = 0
    proposed_tokens: int = 0
    accepted_tokens: int = 0
    emitted_tokens: int = 0
    cache_tokens: int = 0
    cache_bytes: int = 0
    verification_modes: dict[str, int] = field(default_factory=dict)

    @property
    def acceptance_rate(self) -> float:
        return 0.0 if self.proposed_tokens == 0 else self.accepted_tokens / self.proposed_tokens

    @property
    def tokens_per_pass(self) -> float:
        passes = max(1, self.forward_passes)
        return self.emitted_tokens / passes


@dataclass
class LookaheadResult:
    generated_ids: list[int]
    finish_reason: str
    stats: LookaheadStats

    @property
    def output_length(self) -> int:
        return len(self.generated_ids)


class LookaheadDecoder:
    """Generates tokens using n-gram candidates with exact target model verification.

    State of one generation:

    - ``_tokens``: every emitted token (prompt + generated), in order.
    - ``_covered``: number of leading tokens of ``_tokens`` that the KV cache holds.
    - ``_pending``: emitted token not yet in cache (at most one token).
    - ``_logits``: logit predicting the next token, only when no pending token.

    The invariant is ``len(_tokens) == _covered + (1 if pending token)``. Each
    verification pass consumes the pending token, writes cache for ``1 + k``
    positions, truncates cache to the number of accepted candidates, and leaves
    exactly one pending token. No step re-forwards history.
    """

    def __init__(
        self,
        model: nn.Module,
        config: LookaheadConfig | None = None,
        *,
        max_context_length: int | None = None,
        proposer: NGramProposer | None = None,
    ) -> None:
        self.model = model
        self.config = config or LookaheadConfig()
        self.max_context_length = (
            max_context_length
            if max_context_length is not None
            else getattr(getattr(model, "config", None), "max_context_length", None)
        )
        if self.max_context_length is not None and self.max_context_length <= 0:
            raise ValueError("max_context_length must be positive when provided")
        self.proposer = proposer or NGramProposer(self.config)
        self._tokens: list[int] = []
        self._generated: list[int] = []
        self._cache: list[Any] | None = None
        self._covered = 0
        self._pending: int | None = None
        self._logits: torch.Tensor | None = None
        self.stats = LookaheadStats()

    def reset(self) -> None:
        """Drops all state from the previous generation, including cache and n-gram index."""

        self._tokens = []
        self._generated = []
        self._cache = None
        self._covered = 0
        self._pending = None
        self._logits = None
        self.stats = LookaheadStats()
        self.proposer.reset()

    def _emit(
        self,
        token: int,
        *,
        max_new_tokens: int,
        stop_tokens: frozenset[int],
        callback: Callable[[int, int], None] | None,
    ) -> str | None:
        """Emits a token; returns stop reason, or ``None`` to continue."""

        self._generated.append(token)
        self._tokens.append(token)
        self.proposer.observe(self._tokens, start=len(self._tokens))
        if callback is not None:
            callback(token, len(self._generated))
        if token in stop_tokens:
            return "stop"
        if len(self._generated) >= max_new_tokens:
            return "length"
        return None

    def _choose(self, logits: torch.Tensor, temperature: float, top_p: float) -> int:
        drawn = sample_next_token_tensor(logits.unsqueeze(0), temperature, top_p)
        return int(drawn[0])

    def _plan(self, remaining_new_tokens: int | None = None) -> int:
        """Number of candidates that fit in the context and remaining generation budget.

        The reward token (continuation after the last candidate) is outside cache at
        the next step, so it must also fit ``max_context_length`` and ``max_new_tokens``;
        hence the ceiling is ``room - 1``, not ``room``.
        """

        limit = self.config.max_candidates
        if self.max_context_length is not None:
            room = self.max_context_length - len(self._tokens)
            limit = min(limit, max(0, room - 1))
        if remaining_new_tokens is not None:
            limit = min(limit, max(0, remaining_new_tokens - 1))
        return limit

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop_token_ids: Sequence[int] = (),
        stream_callback: Callable[[int, int], None] | None = None,
    ) -> LookaheadResult:
        """Generates at most ``max_new_tokens`` tokens after ``prompt_ids``.

        The prompt is prefilled in exactly one forward pass; the rest of the loop
        is verification passes. ``stream_callback`` receives ``(token, count)``
        in emission order, including batch-accepted tokens, so a streaming caller
        sees no difference from the step-by-step path.
        """

        if not prompt_ids:
            raise ValueError("prompt_ids must not be empty")
        model_config = getattr(self.model, "config", None)
        if getattr(model_config, "ssm_num_layers", 0):
            raise LookaheadUnsupported(
                "lookahead decoding cannot serve a hybrid state-space stack: "
                "recurrent state cannot be truncated per token"
            )
        attention_cfg = getattr(model_config, "attention", None)
        if getattr(attention_cfg, "attention_type", None) == "linear":
            raise LookaheadUnsupported(
                "lookahead decoding cannot serve linear attention: "
                "recurrent state cannot be truncated per token"
            )
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise TypeError("max_new_tokens must be an integer")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be finite and in (0, 1]")
        stops = frozenset(int(token) for token in stop_token_ids)
        self.reset()
        tokens = [int(token) for token in prompt_ids]
        if self.max_context_length is not None and len(tokens) > self.max_context_length:
            raise ValueError("prompt length exceeds max_context_length")
        self._tokens = tokens
        self.proposer.observe(tokens)
        self.stats.emitted_tokens = 0
        if max_new_tokens == 0 or len(tokens) >= (self.max_context_length or len(tokens) + 1):
            self.stats.cache_tokens = 0
            self.stats.cache_bytes = 0
            return LookaheadResult([], "length", self.stats)

        prompt = torch.tensor([tokens], dtype=torch.long, device=self._device())
        output = self.model(prompt, use_cache=True, logits_to_keep=1, is_prefill=True)
        self.stats.forward_passes += 1
        self._cache = list(output.past_key_values or [])
        self._covered = len(tokens)
        self._logits = output.logits[0, -1, :]

        reason: str | None = None
        while reason is None:
            if self._logits is not None:
                token = self._choose(self._logits, temperature, top_p)
                self._logits = None
                self._pending = token
                reason = self._emit(
                    token,
                    max_new_tokens=max_new_tokens,
                    stop_tokens=stops,
                    callback=stream_callback,
                )
                if reason is not None:
                    break
            pending = self._pending
            assert pending is not None
            remaining_new = max_new_tokens - len(self._generated)
            limit = self._plan(remaining_new)
            if limit <= 0 and (
                self.max_context_length is not None and len(self._tokens) >= self.max_context_length
            ):
                reason = "length"
                break
            candidates = self.proposer.propose(self._tokens, limit) if limit > 0 else []
            feed = torch.tensor([[pending, *candidates]], dtype=torch.long, device=self._device())
            output = self.model(
                feed,
                past_key_values=self._cache,
                use_cache=True,
                logits_to_keep=feed.size(1),
                is_prefill=False,
            )
            self.stats.forward_passes += 1
            self.stats.proposed_tokens += len(candidates)
            rows = output.logits[0]
            picks = sample_next_token_tensor(rows, temperature, top_p).tolist()
            accepted = 0
            for index, candidate in enumerate(candidates):
                if int(picks[index]) != candidate:
                    correction = int(picks[index])
                    break
                accepted += 1
            else:
                correction = int(picks[len(candidates)])
            keep = self._covered + 1 + accepted
            self._cache = truncate_cache(output.past_key_values, keep)
            self._covered = keep
            self._accepted_update(accepted, temperature)
            self._pending = correction
            for token in [*candidates[:accepted], correction]:
                reason = self._emit(
                    token,
                    max_new_tokens=max_new_tokens,
                    stop_tokens=stops,
                    callback=stream_callback,
                )
                if reason is not None:
                    break

        if self._covered > len(self._tokens):
            self._cache = truncate_cache(self._cache, len(self._tokens))
            self._covered = len(self._tokens)
        self.stats.emitted_tokens = len(self._generated)
        self.stats.cache_tokens = self._covered
        self.stats.cache_bytes = _cache_bytes(self._cache)
        return LookaheadResult(list(self._generated), reason or "length", self.stats)

    def _accepted_update(self, accepted: int, temperature: float) -> None:
        self.stats.accepted_tokens += accepted
        mode = "greedy" if temperature <= 0.0 else "sampled"
        self.stats.verification_modes[mode] = self.stats.verification_modes.get(mode, 0) + 1

    def _device(self) -> torch.device:
        try:
            return cast(torch.Tensor, next(cast(nn.Module, self.model).parameters())).device
        except (StopIteration, AttributeError):
            return torch.device("cpu")


__all__ = [
    "LookaheadConfig",
    "LookaheadDecoder",
    "LookaheadResult",
    "LookaheadStats",
    "LookaheadUnsupported",
    "NGramProposer",
    "truncate_cache",
]
