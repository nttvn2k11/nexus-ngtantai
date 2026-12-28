"""Primitives for speculative decoding."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

import torch
from torch import nn

from model.sampling import sample_next_token


class _DecoderOutput(Protocol):
    logits: torch.Tensor


class _DecoderModule(Protocol):
    def eval(self) -> _DecoderModule: ...

    def __call__(self, input_ids: torch.Tensor, **kwargs: Any) -> _DecoderOutput: ...

    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> torch.Tensor: ...


@dataclass
class SpeculativeConfig:
    num_steps: int = 4
    temperature: float = 0.0
    top_p: float = 1.0
    max_candidates: int = 8

    def __post_init__(self) -> None:
        if self.num_steps <= 0:
            raise ValueError("num_steps must be positive")
        if self.max_candidates <= 0:
            raise ValueError("max_candidates must be positive")


@dataclass
class SpeculativeResult:
    accepted_ids: list[int]
    candidate_ids: list[int]
    acceptance_rate: float
    verification_mode: str


def _sample_next(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    r"""Samples a token from logits at the final position, in float32."""

    return torch.tensor(
        sample_next_token(logits, temperature, top_p),
        dtype=torch.long,
        device=logits.device,
    ).reshape(-1, 1)


class SpeculativeDecoder:
    """Drafts/verifies, returning exactly the target model's distribution.

    At temperature 0, the verification step is argmax, which is an exact check and
    makes this path deterministic. Above 0, verification tokens are sampled from the
    target model instead of taking its argmax, so the result preserves the
    distribution rather than silently becoming greedy.
    """

    def __init__(
        self,
        draft_model: nn.Module,
        config: SpeculativeConfig | None = None,
        *,
        draft_is_target: bool = False,
    ) -> None:
        self.draft_model = cast(_DecoderModule, draft_model)
        self.config = config or SpeculativeConfig()
        self.draft_is_target = draft_is_target
        self._step_budget: int | None = None
        self.draft_model.eval()

    def propose(self, input_ids: torch.Tensor, *, max_steps: int | None = None) -> torch.Tensor:
        draft_module = cast(nn.Module, self.draft_model)
        try:
            draft_device = next(draft_module.parameters()).device
        except StopIteration:
            draft_device = input_ids.device
        if draft_device != input_ids.device:
            draft_module.to(input_ids.device)
        self.draft_model.eval()
        steps = min(self.config.num_steps, self.config.max_candidates)
        if max_steps is not None:
            steps = min(steps, max(0, max_steps))
        draft_config = getattr(draft_module, "config", None)
        draft_max_ctx = getattr(draft_config, "max_context_length", None)
        if isinstance(draft_max_ctx, int) and draft_max_ctx > 0:
            steps = min(steps, max(0, draft_max_ctx - input_ids.size(1)))
        if steps <= 0:
            return input_ids
        with torch.inference_mode():
            return self.draft_model.generate(
                input_ids,
                max_new_tokens=steps,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
            )

    def decode_step(
        self,
        target_model: nn.Module,
        input_ids: torch.Tensor,
        *,
        max_steps: int | None = None,
    ) -> SpeculativeResult:
        decoder = cast(_DecoderModule, target_model)
        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.size(0) != 1:
            raise ValueError("speculative decode_step currently accepts batch size 1")
        prompt_length = input_ids.size(1)
        budget = max_steps if max_steps is not None else self._step_budget
        candidate_limit = min(self.config.num_steps, self.config.max_candidates)
        if budget is not None:
            candidate_limit = min(candidate_limit, max(0, budget - 1))
        target_config = getattr(target_model, "config", None)
        target_max_ctx = getattr(target_config, "max_context_length", None)
        if isinstance(target_max_ctx, int) and target_max_ctx > 0:
            candidate_limit = min(candidate_limit, max(0, target_max_ctx - prompt_length))
        draft_output = (
            self.propose(input_ids, max_steps=candidate_limit) if candidate_limit > 0 else input_ids
        )
        candidates = draft_output[:, prompt_length : prompt_length + candidate_limit]
        candidate_ids = cast(list[int], candidates[0].tolist())
        decoder.eval()
        if not candidate_ids:
            with torch.inference_mode():
                target_logits = decoder(input_ids).logits[:, -1, :]
            fallback_token = int(
                _sample_next(target_logits, self.config.temperature, self.config.top_p)[0]
            )
            return SpeculativeResult([fallback_token], [], 0.0, "fallback")
        verification_input = torch.cat((input_ids, candidates), dim=1)
        with torch.inference_mode():
            keep = len(candidate_ids) + 1
            target_logits = decoder(verification_input, logits_to_keep=keep).logits[0]
        verification_length = verification_input.size(1)
        logits_offset = verification_length - keep

        def verify_token(row: int) -> int:
            """A token sampled from the target model's own distribution at ``row``.

            At temperature 0, the distribution is a point mass and this is argmax, so the
            greedy path is untouched. Above 0, it must be a sample rather than argmax:
            ``propose`` already sampled candidates from the draft at the same temperature,
            so comparing a sampled draft against the target model's argmax compares two
            different distributions. That mismatch pins acceptance near 0 -- the caller pays
            for a draft model at every token and only gets the target model's greedy output.

            This is one-sample form of modified rejection sampling: the output distribution
            is the target model's, which is exactly the property that makes speculation worthwhile.

            ponytail: optimal rule to take the replacement from
            ``normalize(max(0, p_target - p_draft))`` and accept with
            ``min(1, p(x)/q(x))``, which accepts far more. It needs per-position ``q``
            distribution from the draft, but ``propose`` only returns token IDs from
            ``generate``. Upgrade when the draft returns logits with IDs.
            """

            logits = target_logits[row - logits_offset]
            if self.config.temperature == 0.0:
                return int(torch.argmax(logits, dim=-1))
            drawn = _sample_next(logits.unsqueeze(0), self.config.temperature, self.config.top_p)
            return int(drawn[0])

        mode = "greedy" if self.config.temperature == 0.0 else "sampled"
        accepted: list[int] = []
        for offset, candidate in enumerate(candidate_ids):
            position = prompt_length + offset - 1
            target_token = verify_token(position)
            if target_token != int(candidate):
                accepted.append(target_token)
                return SpeculativeResult(
                    accepted,
                    candidate_ids,
                    offset / max(1, len(candidate_ids)),
                    mode,
                )
            accepted.append(int(candidate))
        final_position = prompt_length + len(candidate_ids) - 1
        accepted.append(verify_token(final_position))
        return SpeculativeResult(accepted, candidate_ids, 1.0, mode)

    def generate(
        self,
        target_model: nn.Module,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        max_length: int | None = None,
        stop_token_ids: Sequence[int] = (),
        stream_callback: Callable[[int, int], None] | None = None,
    ) -> torch.Tensor:
        if input_ids.dim() != 2 or input_ids.size(0) != 1:
            raise ValueError("input_ids must have shape [1, sequence]")
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool):
            raise ValueError("max_new_tokens must be an integer")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if max_length is not None:
            if not isinstance(max_length, int) or isinstance(max_length, bool):
                raise ValueError("max_length must be an integer when provided")
            if input_ids.size(1) > max_length:
                raise ValueError("input_ids exceed max_length")
            max_new_tokens = min(max_new_tokens, max_length - input_ids.size(1))
        stops = frozenset(stop_token_ids)
        if any(
            not isinstance(token, int) or isinstance(token, bool) or token < 0 for token in stops
        ):
            raise ValueError("stop_token_ids must contain non-negative integers")
        output = input_ids
        while output.size(1) - input_ids.size(1) < max_new_tokens:
            remaining = max_new_tokens - (output.size(1) - input_ids.size(1))
            self._step_budget = remaining
            try:
                result = self.decode_step(target_model, output)
            finally:
                self._step_budget = None
            tokens = result.accepted_ids[:remaining]
            if not tokens:
                break
            stopped = False
            for token in tokens:
                output = torch.cat(
                    (output, torch.tensor([[token]], dtype=output.dtype, device=output.device)),
                    dim=1,
                )
                if stream_callback is not None:
                    stream_callback(token, output.size(1) - input_ids.size(1))
                if token in stops:
                    stopped = True
                    break
            if stopped:
                break
        return output


__all__ = ["SpeculativeConfig", "SpeculativeDecoder", "SpeculativeResult"]
