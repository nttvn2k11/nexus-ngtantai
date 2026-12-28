"""Prompt prefill (dense and paged) and KV cache writing for InferenceEngine."""

from __future__ import annotations

import time
from collections.abc import Sequence

import torch

from inference.batching import (
    RequestState,
    attention_mask_from_lengths,
)
from inference.engine.engine_state import _EngineState
from inference.engine.engine_support import _mla_slice, _mla_tail, _sequence_tail
from inference.prefix_cache import PrefixEntry


class _EnginePrefillMixin(_EngineState):
    def _materialize_past(
        self,
        sequence_ids: Sequence[int],
        *,
        dense: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        dense_ids: list[int] | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if (
            dense is not None
            and dense_ids is not None
            and len(dense_ids) == len(sequence_ids)
            and all(left == right for left, right in zip(dense_ids, sequence_ids, strict=True))
        ):
            return dense
        if not sequence_ids:
            return []
        if all(self.cache.sequence_length(sequence_id) == 0 for sequence_id in sequence_ids):
            return []
        past: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer_index in range(self.model_config.num_layers):
            key, value, _ = self.cache.get_batch(sequence_ids, layer_index)
            past.append((key, value))
        return past

    @torch.inference_mode()
    def _prefill(
        self,
        states: RequestState | Sequence[RequestState],
        sequence_ids: int | Sequence[int],
        prefixes: PrefixEntry | Sequence[PrefixEntry | None] | None,
    ) -> None:
        state_list = [states] if isinstance(states, RequestState) else list(states)
        id_list = [sequence_ids] if isinstance(sequence_ids, int) else list(sequence_ids)
        prefix_list = (
            [prefixes] if prefixes is None or isinstance(prefixes, PrefixEntry) else list(prefixes)
        )
        if not (len(state_list) == len(id_list) == len(prefix_list)):
            raise ValueError("states, sequence_ids, and prefixes must have equal lengths")
        if not state_list:
            return
        started = time.perf_counter()
        attached_starts: list[int] = []
        for state, sequence_id, prefix in zip(state_list, id_list, prefix_list, strict=True):
            token_ids = list(state.request.prompt_ids)
            start = 0
            if prefix is not None:
                start = min(len(prefix.token_ids), len(token_ids) - 1)
                if start > 0:
                    self.cache.attach_blocks(sequence_id, prefix.blocks, start)
                    self.stats.prefix_hits += 1
                else:
                    start = 0
            attached_starts.append(start)
        for state, sequence_id, start in zip(state_list, id_list, attached_starts, strict=True):
            target_length = len(state.request.prompt_ids)
            if start < target_length:
                try:
                    self.cache.reserve_for_length(sequence_id, target_length)
                except MemoryError:
                    if not self._free_prefix_blocks_for(target_length - start):
                        raise
                    self.cache.reserve_for_length(sequence_id, target_length)
        chunk_size = max(1, self.inference_config.chunked_prefill_tokens)
        cursors = [
            min(len(state.request.prompt_ids), self.cache.sequence_length(sequence_id))
            for state, sequence_id in zip(state_list, id_list, strict=True)
        ]
        logits: list[torch.Tensor | None] = [None] * len(state_list)
        while any(
            cursor < len(state.request.prompt_ids)
            for state, cursor in zip(state_list, cursors, strict=True)
        ):
            ends = [
                min(len(state.request.prompt_ids), cursor + chunk_size)
                for state, cursor in zip(state_list, cursors, strict=True)
            ]
            width = max(
                (end - cursor for end, cursor in zip(ends, cursors, strict=True)),
                default=0,
            )
            if width == 0:
                break
            padded: list[list[int]] = []
            lengths: list[int] = []
            past_lengths: list[int] = []
            for state, sequence_id, cursor, end in zip(
                state_list,
                id_list,
                cursors,
                ends,
                strict=True,
            ):
                token_slice = list(state.request.prompt_ids[cursor:end])
                padded.append(token_slice + [0] * (width - len(token_slice)))
                lengths.append(len(token_slice))
                past_lengths.append(self.cache.sequence_length(sequence_id))
            chunks = torch.as_tensor(padded, dtype=torch.long, device=self.device)
            past_values: list[tuple[list[tuple[torch.Tensor, torch.Tensor]], int]] = []
            variable_past = any(length != past_lengths[0] for length in past_lengths)
            variable_query = any(length != width for length in lengths)
            evicted = any(self.cache.retained_start(sequence_id) != 0 for sequence_id in id_list)
            rowwise = (
                variable_past
                or evicted
                or (self.model_config.attention.attention_type == "linear" and variable_query)
            )
            if rowwise:
                past_values = []
                for sequence_id in id_list:
                    past_row = (
                        self._materialize_past([sequence_id])
                        if self.cache.sequence_length(sequence_id)
                        else []
                    )
                    start = self.cache.retained_start(sequence_id)
                    if start and past_row:
                        retained = self.cache.sequence_length(sequence_id) - start
                        if self.model_config.latent_kv_enabled:
                            past_row = [
                                (key[:, :retained], value[:, :retained]) for key, value in past_row
                            ]
                        else:
                            past_row = [
                                (key[:, :, :retained], value[:, :, :retained])
                                for key, value in past_row
                            ]
                    past_values.append((past_row, start))
            if rowwise:
                for row, (_, sequence_id, cursor, end) in enumerate(
                    zip(state_list, id_list, cursors, ends, strict=True)
                ):
                    if cursor >= end:
                        continue
                    past_row, start = past_values[row]
                    if past_row:
                        row_past_len = past_row[0][0].shape[
                            1 if self.model_config.latent_kv_enabled else 2
                        ]
                    else:
                        row_past_len = 0
                    position_ids = (
                        torch.arange(cursor, cursor + lengths[row], device=self.device)
                        .unsqueeze(0)
                        .to(dtype=torch.long)
                    )
                    output = self.model(
                        chunks[row : row + 1, : lengths[row]],
                        past_key_values=past_row or None,
                        use_cache=True,
                        logits_to_keep=1,
                        is_prefill=True,
                        key_offset=start,
                        position_ids=position_ids,
                    )
                    logits[row] = output.logits[:, -1, :]
                    for layer_index, payload in enumerate(output.past_key_values):
                        if self.model_config.latent_kv_enabled:
                            self.cache.append(
                                sequence_id,
                                layer_index,
                                _mla_tail(payload, row_past_len),
                            )
                        else:
                            self.cache.append(
                                sequence_id,
                                layer_index,
                                _sequence_tail(payload[0], row_past_len),
                                _sequence_tail(payload[1], row_past_len),
                            )
            else:
                model_rows = [row for row, length in enumerate(lengths) if length]
                model_lengths = [lengths[row] for row in model_rows]
                model_past_lengths = [past_lengths[row] for row in model_rows]
                model_ids = [id_list[row] for row in model_rows]
                model_chunks = chunks[model_rows]
                past = self._materialize_past(model_ids) if model_past_lengths[0] else []
                all_valid = all(length == width for length in model_lengths)
                mask = (
                    None
                    if all_valid
                    else attention_mask_from_lengths(model_lengths, device=self.device)
                )
                if mask is not None and model_past_lengths[0] > 0:
                    past_mask = torch.ones(
                        (mask.size(0), model_past_lengths[0]),
                        dtype=mask.dtype,
                        device=mask.device,
                    )
                    mask = torch.cat((past_mask, mask), dim=1)
                output = self.model(
                    model_chunks,
                    attention_mask=mask,
                    past_key_values=past,
                    use_cache=True,
                    logits_to_keep=(
                        1 if all_valid else [max(0, length - 1) for length in model_lengths]
                    ),
                    is_prefill=True,
                )
                for model_row, row in enumerate(model_rows):
                    sequence_id = id_list[row]
                    past_length = past_lengths[row]
                    length = lengths[row]
                    logit_index = -1 if all_valid else 0
                    logits[row] = output.logits[model_row : model_row + 1, logit_index, :]
                    for layer_index, payload in enumerate(output.past_key_values):
                        if self.model_config.latent_kv_enabled:
                            self.cache.append(
                                sequence_id,
                                layer_index,
                                _mla_slice(payload, model_row, past_length, past_length + length),
                            )
                        else:
                            self.cache.append(
                                sequence_id,
                                layer_index,
                                payload[0][model_row, :, past_length : past_length + length],
                                payload[1][model_row, :, past_length : past_length + length],
                            )
            if self.cache.sliding_window is not None:
                for sequence_id in id_list:
                    self.cache.evict_sliding_window(sequence_id)
            cursors = ends
            self.stats.prefills += 1

        ready: list[tuple[int, RequestState, torch.Tensor]] = []
        for index, (state, sequence_id, row_logits) in enumerate(
            zip(state_list, id_list, logits, strict=True)
        ):
            self._store_prefix(state.request.prompt_ids, sequence_id)
            if row_logits is None or state.request.max_new_tokens == 0:
                state.finished = True
                state.finish_reason = "length"
                state.pending_token_id = None
                continue
            ready.append((index, state, row_logits))
        groups: dict[tuple[float, float], list[tuple[int, RequestState, torch.Tensor]]] = {}
        for item in ready:
            state = item[1]
            groups.setdefault((state.request.temperature, state.request.top_p), []).append(item)
        sampled_groups: list[tuple[list[tuple[int, RequestState, torch.Tensor]], torch.Tensor]] = []
        for (temperature, top_p), items in groups.items():
            stacked = torch.cat([item[2] for item in items], dim=0)
            tokens = self._deps.sample_next_token_tensor(stacked, temperature, top_p)
            sampled_groups.append((items, tokens))
        if sampled_groups:
            sampled_tokens = torch.cat([tokens for _, tokens in sampled_groups]).tolist()
            cursor = 0
            for items, _ in sampled_groups:
                for _, state, _ in items:
                    self._accept_token(state, sampled_tokens[cursor])
                    cursor += 1
        self.stats.prefill_seconds += time.perf_counter() - started

    def _sample(self, logits: torch.Tensor, temperature: float, top_p: float) -> list[int]:
        return self._deps.sample_next_token(logits, temperature, top_p)

    def _accept_token(self, state: RequestState, token: int) -> None:
        state.generated_ids.append(token)
        callback = state.request.stream_callback or self.stream_callback
        if callback is not None:
            callback(state.request.request_id, token, len(state.generated_ids))
        if token in state.request.stop_token_ids:
            state.finished = True
            state.finish_reason = "stop"
            state.pending_token_id = None
        elif len(state.generated_ids) >= state.request.max_new_tokens:
            state.finished = True
            state.finish_reason = "length"
            state.pending_token_id = None
        else:
            state.pending_token_id = token
