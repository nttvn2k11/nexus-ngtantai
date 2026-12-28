"""Sinh token (decode, speculative, lookahead) cho InferenceEngine."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import torch

from inference.batching import (
    GenerationRequest,
    GenerationResult,
    RequestState,
)
from inference.engine.engine_state import _EngineState


def _prefill_groups(states: Sequence[RequestState], ratio: float) -> list[list[int]]:
    r"""Group same-length prompts so prefill does not pad to the longest request.

    A mixed batch processed as one padded prefill runs attention/FFN over the
    longest prompt for every row. Splitting by length (ratios up to ``ratio``)
    removes that padding while keeping one prefill call for homogeneous batches.
    ``ratio <= 0`` disables grouping. The returned values are indices into
    ``states``, so callers can keep their own slot/prefix alignment.
    """

    if not states or ratio <= 0:
        return [list(range(len(states)))]
    if len(states) < 2:
        return [list(range(len(states)))]
    order = sorted(range(len(states)), key=lambda index: len(states[index].request.prompt_ids))
    groups: list[list[int]] = []
    current: list[int] = []
    minimum = 0
    for index in order:
        length = len(states[index].request.prompt_ids)
        if not current:
            current = [index]
            minimum = length
        elif length <= minimum * ratio:
            current.append(index)
        else:
            groups.append(current)
            current = [index]
            minimum = length
    if current:
        groups.append(current)
    return groups


class _EngineDecodeMixin(_EngineState):
    def generate_batch(
        self,
        requests: Iterable[GenerationRequest] | None = None,
    ) -> list[GenerationResult]:
        with self._generation_lock:
            request_list = list(requests) if requests is not None else []
            if not request_list:
                return []
            if any(request.prefix_embeds is not None for request in request_list):
                return self._generate_multimodal_batch(request_list)
            if self.lookahead_config is not None and len(request_list) == 1:
                return self._generate_lookahead(request_list[0])
            if self._can_use_speculative(request_list):
                assert self.speculative is not None
                return self._generate_speculative(request_list[0])
            return self._generate_batched(request_list)

    def _generate_lookahead(self, request: GenerationRequest) -> list[GenerationResult]:
        assert self.lookahead_config is not None
        metadata = dict(request.metadata)
        metadata["lookahead"] = True
        if len(request.prompt_ids) + request.max_new_tokens > self.max_context:
            return [
                GenerationResult(
                    request.request_id,
                    list(request.prompt_ids),
                    [],
                    "context_length",
                    metadata,
                )
            ]
        decoder = self._deps.lookahead_decoder(
            self.model,
            self.lookahead_config,
            max_context_length=self.max_context,
        )
        callback = request.stream_callback or self.stream_callback
        stream_cb: Callable[[int, int], None] | None = None
        if callback is not None:

            def _stream(token: int, count: int) -> None:
                callback(request.request_id, token, count)

            stream_cb = _stream

        result = decoder.generate(
            request.prompt_ids,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            stop_token_ids=request.stop_token_ids,
            stream_callback=stream_cb,
        )
        stats = result.stats
        metadata["lookahead_stats"] = {
            "forward_passes": stats.forward_passes,
            "proposed_tokens": stats.proposed_tokens,
            "accepted_tokens": stats.accepted_tokens,
            "acceptance_rate": stats.acceptance_rate,
            "tokens_per_pass": stats.tokens_per_pass,
            "cache_tokens": stats.cache_tokens,
            "cache_bytes": stats.cache_bytes,
        }
        return [
            GenerationResult(
                request.request_id,
                list(request.prompt_ids),
                result.generated_ids,
                result.finish_reason,
                metadata,
            )
        ]

    def _can_use_speculative(self, request_list: list[GenerationRequest]) -> bool:
        if self.speculative is None or len(request_list) != 1:
            return False
        request = request_list[0]
        if request.stream_callback is not None or self.stream_callback is not None:
            return False
        if self.inference_config.prefix_cache_enable:
            return False
        return request.temperature <= 0.0

    def _generate_speculative(self, request: GenerationRequest) -> list[GenerationResult]:
        assert self.speculative is not None
        metadata = dict(request.metadata)
        metadata["speculative"] = True
        metadata["paged_cache_bypassed"] = True
        if len(request.prompt_ids) + request.max_new_tokens > self.max_context:
            return [
                GenerationResult(
                    request.request_id,
                    list(request.prompt_ids),
                    [],
                    "context_length",
                    metadata,
                )
            ]
        prompt = torch.tensor([request.prompt_ids], dtype=torch.long, device=self.device)
        stop_token_ids = set(request.stop_token_ids)
        output = self.speculative.generate(
            self.model,
            prompt,
            max_new_tokens=request.max_new_tokens,
            max_length=self.max_context,
            stop_token_ids=tuple(stop_token_ids),
        )
        generated = output[0, prompt.size(1) :].tolist()
        finish_reason = "stop" if generated and generated[-1] in stop_token_ids else "length"
        return [
            GenerationResult(
                request.request_id,
                list(request.prompt_ids),
                generated,
                finish_reason,
                metadata,
            )
        ]

    def _generate_batched(self, request_list: list[GenerationRequest]) -> list[GenerationResult]:
        states = [
            RequestState(request=request, input_ids=list(request.prompt_ids))
            for request in request_list
        ]
        slots: list[int] = []
        try:
            for _ in states:
                slots.append(self._acquire_sequence_slot())
            active: list[tuple[int, RequestState]] = []
            valid_states: list[RequestState] = []
            valid_slots: list[int] = []
            for slot, state in zip(slots, states, strict=True):
                if state.total_length + state.request.max_new_tokens > self.max_context:
                    state.finished = True
                    state.finish_reason = "context_length"
                    state.error = "prompt plus max_new_tokens exceeds configured max context"
                    continue
                valid_states.append(state)
                valid_slots.append(slot)
            ratio = self.inference_config.prefill_length_ratio
            for group in _prefill_groups(valid_states, ratio):
                group_states = [valid_states[index] for index in group]
                group_slots = [valid_slots[index] for index in group]
                group_prefixes = [
                    self._longest_prefix(state.request.prompt_ids) for state in group_states
                ]
                self._prefill(group_states, group_slots, group_prefixes)
            for slot, state in zip(valid_slots, valid_states, strict=True):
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
