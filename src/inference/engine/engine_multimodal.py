"""Media preprocessing and multimodal prefill for InferenceEngine."""

from __future__ import annotations

from typing import Any, cast

import torch

from inference.batching import (
    GenerationRequest,
    GenerationResult,
    RequestState,
)
from inference.engine.engine_state import _EngineState


class _EngineMultimodalMixin(_EngineState):
    def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        if input_ids.dim() != 2 or input_ids.size(0) != 1:
            raise ValueError("generate expects one prompt with shape [1, sequence]")
        if kwargs.get("max_new_tokens") is None:
            kwargs["max_new_tokens"] = self.inference_config.max_new_tokens
        if kwargs.get("temperature") is None:
            kwargs["temperature"] = self.inference_config.temperature
        if kwargs.get("top_p") is None:
            kwargs["top_p"] = self.inference_config.top_p
        request = GenerationRequest(
            request_id=kwargs.pop("request_id", "request-0"),
            prompt_ids=input_ids[0].tolist(),
            **kwargs,
        )
        result = self.generate_batch([request])[0]
        return torch.tensor([result.output_ids], dtype=input_ids.dtype, device=input_ids.device)

    def generate_multimodal(
        self,
        input_ids: torch.Tensor,
        prefix_embeds: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        if input_ids.dim() != 2 or input_ids.size(0) != 1:
            raise ValueError("generate_multimodal expects one prompt with shape [1, sequence]")
        if prefix_embeds.dim() != 3 or prefix_embeds.size(0) != 1:
            raise ValueError("prefix_embeds must have shape [1, tokens, hidden]")
        if prefix_embeds.size(2) != self.model_config.hidden_size:
            raise ValueError(
                f"prefix_embeds last dimension must be "
                f"hidden_size={self.model_config.hidden_size}, got {prefix_embeds.size(2)}"
            )
        if kwargs.get("max_new_tokens") is None:
            kwargs["max_new_tokens"] = self.inference_config.max_new_tokens
        if kwargs.get("temperature") is None:
            kwargs["temperature"] = self.inference_config.temperature
        if kwargs.get("top_p") is None:
            kwargs["top_p"] = self.inference_config.top_p
        request = GenerationRequest(
            request_id=kwargs.pop("request_id", "request-0"),
            prompt_ids=input_ids[0].tolist(),
            prefix_embeds=prefix_embeds,
            **kwargs,
        )
        result = self.generate_batch([request])[0]
        return torch.tensor([result.output_ids], dtype=input_ids.dtype, device=input_ids.device)

    @torch.inference_mode()
    def _generate_multimodal_batch(
        self,
        request_list: list[GenerationRequest],
    ) -> list[GenerationResult]:
        states = [
            RequestState(request=request, input_ids=list(request.prompt_ids))
            for request in request_list
        ]
        slots: list[int] = []
        try:
            for _ in states:
                slots.append(self._acquire_sequence_slot())
            for slot, state in zip(slots, states, strict=True):
                if state.request.prefix_embeds is None:
                    raise ValueError(
                        "multimodal generation requires prefix_embeds on every request"
                    )
                if state.total_length + state.request.max_new_tokens > self.max_context:
                    state.finished = True
                    state.finish_reason = "context_length"
                    state.error = "prompt plus max_new_tokens exceeds configured max context"
                    continue
                self._prefill_multimodal(state, slot)
            active: list[tuple[int, RequestState]] = []
            for slot, state in zip(slots, states, strict=True):
                if not state.finished and state.pending_token_id is not None:
                    active.append((slot, state))
            dense_past: list[tuple[torch.Tensor, torch.Tensor]] | None = None
            dense_ids: list[int] | None = None
            dense_offset: int | None = None
            while active:
                dense_past, dense_offset = self._decode_batch(
                    active,
                    dense_past=dense_past,
                    dense_ids=dense_ids,
                    dense_offset=dense_offset,
                )
                dense_ids = [sequence_id for sequence_id, _ in active]
                active = [
                    (slot, state)
                    for slot, state in active
                    if not state.finished and state.pending_token_id is not None
                ]
            return [state.to_result() for state in states]
        finally:
            for slot in slots:
                self._release_sequence_slot(slot)

    @torch.inference_mode()
    def _prefill_multimodal(self, state: RequestState, sequence_id: int) -> None:
        prefix_embeds = state.request.prefix_embeds
        if not isinstance(prefix_embeds, torch.Tensor):
            raise TypeError("prefix_embeds must be a torch.Tensor")
        if prefix_embeds.dim() != 3 or prefix_embeds.size(0) != 1:
            raise ValueError("prefix_embeds must have shape [1, tokens, hidden]")
        if prefix_embeds.size(2) != self.model_config.hidden_size:
            raise ValueError(
                f"prefix_embeds last dimension must be "
                f"hidden_size={self.model_config.hidden_size}, got {prefix_embeds.size(2)}"
            )
        prefix_length = prefix_embeds.size(1)
        token_ids = state.request.prompt_ids
        if not token_ids:
            raise ValueError("prompt_ids must not be empty")
        total_length = prefix_length + len(token_ids)
        if total_length + state.request.max_new_tokens > self.max_context:
            state.finished = True
            state.finish_reason = "context_length"
            state.error = "prefix plus prompt plus max_new_tokens exceeds configured max context"
            return
        try:
            self.cache.reserve_for_length(sequence_id, total_length)
        except MemoryError:
            if not self._free_prefix_blocks_for(total_length):
                raise
            self.cache.reserve_for_length(sequence_id, total_length)
        prefix_embeds = prefix_embeds.to(device=self.device, dtype=self.dtype)
        token_tensor = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        embed_tokens = cast(Any, self.model.embed_tokens)
        token_embeds = embed_tokens(token_tensor)
        combined_embeds = torch.cat([prefix_embeds, token_embeds], dim=1)
        output = self.model(
            inputs_embeds=combined_embeds,
            use_cache=True,
            logits_to_keep=1,
            is_prefill=True,
        )
        if state.request.max_new_tokens == 0:
            state.finished = True
            state.finish_reason = "length"
            state.pending_token_id = None
            return
        request = state.request
        sampled = self._deps.sample_next_token_tensor(
            output.logits[0:1, -1, :],
            request.temperature,
            request.top_p,
        )
        self._accept_token(state, int(sampled[0].item()))
        for layer_index, payload in enumerate(output.past_key_values):
            if self.model_config.latent_kv_enabled:
                self.cache.append(
                    sequence_id,
                    layer_index,
                    (payload[0][0:1], payload[1][0:1]),
                )
            else:
                self.cache.append(
                    sequence_id,
                    layer_index,
                    payload[0][0],
                    payload[1][0],
                )
        if self.cache.sliding_window is not None:
            self.cache.evict_sliding_window(sequence_id)
        self.stats.prefills += 1
