"""Inference engine with paged KV cache, prefix cache, and dynamic batching.

The engine serves a real MoE-LLM stack. Prefill and decode run in a continuous
scheduler: requests submitted via ``submit`` are accepted even while other sequences
are decoding, so short requests are not blocked by earlier batches. KV state lives
in the paged cache and can be reused through the prefix cache.

Decode has two KV paths: the default materializes a dense view of cached history
for merged SDPA on contiguous tensors; the ``paged_attention=True`` path hands the
model a per-layer paged view and reads KV pages directly, without copying dense
history each step. Prefill always materializes since chunked prefill already does
work proportional to context.

``paged_attention`` is off by default because the merged kernel-switch loop has
bounded memory, faster on CPU but unproven on CUDA (small block_size means many
kernel launches). Configs not supporting paging (latent/MLA, linear attention) are
rejected rather than falling back to the dense path.
"""

from __future__ import annotations

import time
from typing import Any

import torch

from inference.batching import RequestState
from inference.engine.engine_decode import _EngineDecodeMixin
from inference.engine.engine_deps import EngineDependencies
from inference.engine.engine_lifecycle import _EngineLifecycleMixin
from inference.engine.engine_multimodal import _EngineMultimodalMixin
from inference.engine.engine_prefill import _EnginePrefillMixin
from inference.engine.engine_prefix import _EnginePrefixMixin
from inference.engine.engine_scheduler import _EngineSchedulerMixin
from inference.engine.engine_support import (
    EngineStats,
    _mla_slice,
    resolve_torch_dtype,
)
from inference.kv_cache import KVQuantizedCache, PagedKVCache
from inference.lookahead import LookaheadDecoder
from inference.prefix_cache import PrefixCache, PrefixEntry
from inference.quantization import clear_quantization_caches
from model.config import InferenceConfig, ModelConfig, nexusConfig
from model.core.model import nexusForCausalLM
from model.sampling import sample_next_token, sample_next_token_tensor


class _EngineDependencies:
    def nexus_model(self, config: Any) -> Any:
        return nexusForCausalLM(config)

    def paged_kv_cache(self, *args: Any, **kwargs: Any) -> Any:
        return PagedKVCache(*args, **kwargs)

    def quantized_kv_cache(self, *args: Any, **kwargs: Any) -> Any:
        return KVQuantizedCache(*args, **kwargs)

    def prefix_cache(self, *args: Any, **kwargs: Any) -> Any:
        return PrefixCache(*args, **kwargs)

    def lookahead_decoder(self, *args: Any, **kwargs: Any) -> Any:
        return LookaheadDecoder(*args, **kwargs)

    def sample_next_token_tensor(self, logits: Any, temperature: float, top_p: float) -> Any:
        return sample_next_token_tensor(logits, temperature, top_p)

    def sample_next_token(self, logits: Any, temperature: float, top_p: float) -> Any:
        return sample_next_token(logits, temperature, top_p)


class InferenceEngine(
    _EngineLifecycleMixin,
    _EngineSchedulerMixin,
    _EnginePrefixMixin,
    _EnginePrefillMixin,
    _EngineDecodeMixin,
    _EngineMultimodalMixin,
):
    _deps: EngineDependencies = _EngineDependencies()

    @torch.inference_mode()
    def _decode_batch(
        self,
        active: list[tuple[int, RequestState]],
        *,
        dense_past: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        dense_ids: list[int] | None = None,
        dense_offset: int | None = None,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]] | None, int | None]:
        sequence_ids = [sequence_id for sequence_id, _ in active]
        step_tokens = torch.tensor(
            [[state.pending_token_id] for _, state in active],
            dtype=torch.long,
            device=self.device,
        )
        lengths = [self.cache.sequence_length(sequence_id) for sequence_id in sequence_ids]
        paged = self.paged_attention
        uniform = len(set(lengths)) == 1
        starts = [self.cache.retained_start(sequence_id) for sequence_id in sequence_ids]
        if (
            not paged
            and not uniform
            and (
                bool(self.model_config.attention.layer_window_pattern.strip())
                or self.model_config.attention.sparse_enable
            )
        ):
            buckets: dict[tuple[int, int], list[tuple[int, RequestState]]] = {}
            for item, length, row_start in zip(active, lengths, starts, strict=True):
                buckets.setdefault((length, row_start), []).append(item)
            for bucket in buckets.values():
                self._decode_batch(bucket)
            return None, None
        past: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        if not paged:
            reuse = (
                uniform
                and dense_past is not None
                and dense_ids is not None
                and dense_offset is not None
                and dense_offset == starts[0]
            )
            past = self._materialize_past(
                sequence_ids,
                dense=dense_past if reuse else None,
                dense_ids=dense_ids if reuse else None,
            )
        batch_size = len(active)
        start = lengths[0] if lengths else 0
        if any(length != start for length in lengths):
            position_ids = torch.tensor(list(lengths), dtype=torch.long, device=self.device)[
                :, None
            ]
        else:
            position_ids = torch.full((batch_size, 1), start, dtype=torch.long, device=self.device)
        key_width = max(lengths, default=0) + 1
        mask: torch.Tensor | None = None
        views: list[Any] | None = None
        if paged:
            window = (
                self.model_config.attention.sliding_window
                if self.model_config.attention.use_sliding_window
                else None
            )
            views = self.cache.layer_views(sequence_ids, history_lengths=lengths, window=window)
        elif not uniform:
            positions = torch.arange(key_width, device=self.device)
            retained = torch.as_tensor(
                [length - row_start for length, row_start in zip(lengths, starts, strict=True)],
                dtype=torch.long,
                device=self.device,
            )
            mask = positions.unsqueeze(0) < retained.unsqueeze(1)
            mask[:, -1] = True
        window = (
            self.model_config.attention.sliding_window
            if self.model_config.attention.use_sliding_window
            else 0
        )
        window_applied = False
        key_offset = 0
        key_starts: torch.Tensor | None = None
        if not paged and any(starts):
            key_starts = torch.tensor(starts, dtype=torch.long, device=self.device)
        if window and not paged and (any(starts) or not uniform):
            bounds = torch.tensor(
                [[length, start] for length, start in zip(lengths, starts, strict=True)],
                dtype=torch.long,
                device=self.device,
            )
            row_lengths = bounds[:, 0]
            row_starts = bounds[:, 1]
            indices = torch.arange(key_width, device=self.device)
            distances = row_lengths[:, None] - (row_starts[:, None] + indices[None, :])
            retained = (row_lengths - row_starts)[:, None]
            band = (distances >= 0) & (distances <= window) & (indices[None, :] < retained)
            band[:, -1] = True
            mask = band.view(batch_size, 1, 1, key_width)
            window_applied = True
        started = time.perf_counter()
        output = self.model(
            input_ids=step_tokens,
            attention_mask=mask,
            position_ids=position_ids,
            past_key_values=views if paged else past,
            use_cache=True,
            logits_to_keep=1,
            is_prefill=False,
            position_offset=None if paged else (start if uniform else None),
            key_offset=key_offset,
            window_applied=window_applied,
            key_starts=key_starts,
        )
        logits = output.logits[:, -1, :]
        groups: dict[tuple[float, float], list[int]] = {}
        for index, (_, state) in enumerate(active):
            key = (state.request.temperature, state.request.top_p)
            groups.setdefault(key, []).append(index)
        sampled_groups: list[tuple[list[int], torch.Tensor]] = []
        for (temperature, top_p), row_indices in groups.items():
            stacked = (
                logits[row_indices]
                if len(row_indices) > 1
                else logits[row_indices[0] : row_indices[0] + 1]
            )
            sampled_groups.append(
                (row_indices, self._deps.sample_next_token_tensor(stacked, temperature, top_p))
            )
        sampled_tokens = torch.cat([tokens for _, tokens in sampled_groups]).tolist()
        self.stats.decode_seconds += time.perf_counter() - started
        sampled_by_index: dict[int, int] = {}
        cursor = 0
        for row_indices, _ in sampled_groups:
            for index in row_indices:
                sampled_by_index[index] = sampled_tokens[cursor]
                cursor += 1
        if not paged:
            base = key_width - 1
            slots = [sequence_id for sequence_id, _ in active]
            for layer_index, payload in enumerate(output.past_key_values):
                if self.model_config.latent_kv_enabled:
                    for index, sequence_id in enumerate(slots):
                        self.cache.append(
                            sequence_id,
                            layer_index,
                            _mla_slice(payload, index, base, base + 1),
                        )
                else:
                    self.cache.append_batch(
                        slots,
                        layer_index,
                        payload[0][:, :, base : base + 1],
                        payload[1][:, :, base : base + 1],
                    )
        for index, (sequence_id, state) in enumerate(active):
            if self.cache.sliding_window is not None:
                self.cache.evict_sliding_window(sequence_id)
            self.stats.decodes += 1
            token = sampled_by_index[index]
            self._accept_token(state, token)
        self.stats.peak_blocks = max(self.stats.peak_blocks, self.cache.used_blocks)
        if paged or getattr(self.cache, "quantization", "none") != "none":
            return None, None
        if not uniform:
            return None, None
        return output.past_key_values, key_offset


def build_inference_engine(
    config: ModelConfig | nexusConfig,
    inference_config: InferenceConfig | None = None,
    **kwargs: Any,
) -> InferenceEngine:
    return InferenceEngine(config, inference_config, **kwargs)


__all__ = [
    "EngineStats",
    "InferenceEngine",
    "PrefixEntry",
    "build_inference_engine",
    "clear_quantization_caches",
    "resolve_torch_dtype",
]
