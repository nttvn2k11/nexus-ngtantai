"""Helper sinh token (sampling, dừng, logit processor) cho nexusForCausalLM."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from model.core.model_state import _ModelState


class _ModelGenerationHelpersMixin(_ModelState):
    def _validate_input_ids(self, input_ids: torch.Tensor) -> None:
        r"""Validates the prompt tensor shared by all generation entry points."""

        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor")
        if input_ids.dim() != 2 or input_ids.size(0) == 0 or input_ids.size(1) == 0:
            raise ValueError("input_ids must be a non-empty 2D tensor")
        if input_ids.dtype != torch.long:
            raise ValueError("input_ids must have dtype torch.long")
        if bool(((input_ids < 0) | (input_ids >= self.config.vocab_size)).any()):
            raise ValueError("input_ids contains token IDs outside the model vocabulary")

    def _validate_sampling_options(
        self,
        temperature: float,
        top_p: float,
        pad_token_id: int | None,
    ) -> None:
        r"""Validates optional temperature, top-p, and pad token."""

        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be finite and in (0, 1]")
        if pad_token_id is None:
            return
        if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int):
            raise TypeError("pad_token_id must be an integer when provided")
        if pad_token_id < 0 or pad_token_id >= self.config.vocab_size:
            raise ValueError("pad_token_id must be within the model vocabulary")

    def _validate_stop_token_ids(self, stop_token_ids: Sequence[int]) -> None:
        r"""Validates the stop token sequence shared by the generation entry points."""

        if isinstance(stop_token_ids, (str, bytes)) or not isinstance(stop_token_ids, Sequence):
            raise TypeError("stop_token_ids must be a sequence of token ids")
        if any(
            isinstance(token, bool)
            or not isinstance(token, int)
            or token < 0
            or token >= self.config.vocab_size
            for token in stop_token_ids
        ):
            raise ValueError("stop_token_ids must contain valid token ids")

    def _validate_generation_inputs(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        pad_token_id: int | None,
        stop_token_ids: Sequence[int],
    ) -> None:
        r"""Validates the argument bundle shared by all generation entry points."""

        self._validate_input_ids(input_ids)
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise TypeError("max_new_tokens must be an integer")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        self._validate_sampling_options(temperature, top_p, pad_token_id)
        self._validate_stop_token_ids(stop_token_ids)

    def _stop_token_tensor(
        self,
        stop_token_ids: Sequence[int],
        input_ids: torch.Tensor,
    ) -> torch.Tensor | None:
        r"""Materializes the stop ids once per request instead of per decode step."""

        if not stop_token_ids:
            return None
        return torch.tensor(list(stop_token_ids), dtype=input_ids.dtype, device=input_ids.device)

    def _validate_prefix_embeds(
        self,
        prefix_embeds: torch.Tensor | None,
        input_ids: torch.Tensor,
    ) -> int:
        r"""Validates a contiguous prefix embedding and returns its token count."""

        if prefix_embeds is None:
            return 0
        if not isinstance(prefix_embeds, torch.Tensor):
            raise TypeError("prefix_embeds must be a torch.Tensor")
        if prefix_embeds.dim() != 3:
            raise ValueError("prefix_embeds must have shape [batch, tokens, hidden]")
        if prefix_embeds.size(0) != input_ids.size(0):
            raise ValueError("prefix_embeds batch must match input_ids batch")
        if prefix_embeds.size(1) < 1:
            raise ValueError("prefix_embeds must contain at least one position")
        if prefix_embeds.size(2) != self.config.hidden_size:
            raise ValueError("prefix_embeds width must equal the model hidden size")
        if not prefix_embeds.is_floating_point():
            raise ValueError("prefix_embeds must be a floating point tensor")
        return prefix_embeds.size(1)

    def _build_first_embeds(
        self,
        prefix_embeds: torch.Tensor | None,
        input_ids: torch.Tensor,
    ) -> torch.Tensor | None:
        r"""Builds embeddings for the prompt, appended to a validated contiguous prefix."""

        if prefix_embeds is None:
            return None
        prompt_embeds = self.embed_tokens(input_ids)
        return torch.cat(
            (
                prefix_embeds.to(device=prompt_embeds.device, dtype=prompt_embeds.dtype),
                prompt_embeds,
            ),
            dim=1,
        )
