"""Initialization, model/checkpoint loading, quantization, and cleanup of InferenceEngine."""

from __future__ import annotations

import warnings
from collections import OrderedDict, deque
from concurrent.futures import Future
from pathlib import Path
from threading import Event, Lock, RLock, Thread
from typing import Any, cast

import torch
from torch import nn

from inference.batching import (
    DynamicBatcher,
    GenerationResult,
)
from inference.engine.engine_state import _EngineState
from inference.engine.engine_support import (
    EngineStats,
    StreamCallback,
    _CacheKwargs,
    _safetensors_checkpoint,
    resolve_torch_dtype,
)
from inference.lookahead import LookaheadConfig
from inference.quantization import _CachedDequantMixin, _replace_linear
from inference.speculative import SpeculativeConfig, SpeculativeDecoder
from model.config import InferenceConfig, ModelConfig, nexusConfig


class _EngineLifecycleMixin(_EngineState):
    def __init__(
        self,
        model_config: ModelConfig | nexusConfig,
        inference_config: InferenceConfig | None = None,
        *,
        model: nn.Module | None = None,
        checkpoint: str | None = None,
        tokenizer: Any | None = None,
        device: torch.device | str | None = None,
        draft_model: nn.Module | None = None,
        max_cache_blocks: int | None = None,
        stream_callback: StreamCallback | None = None,
        paged_attention: bool = False,
        lookahead: LookaheadConfig | None = None,
    ) -> None:
        if isinstance(model_config, nexusConfig):
            nexus_config = model_config
            self.model_config = nexus_config.model
            self.inference_config = inference_config or nexus_config.inference
        else:
            self.model_config = model_config
            self.inference_config = inference_config or InferenceConfig()
        if (
            self.inference_config.tensor_parallel_size != 1
            or self.inference_config.pipeline_parallel_size != 1
        ):
            raise NotImplementedError(
                "tensor_parallel_size and pipeline_parallel_size are metadata-only settings"
            )
        if self.model_config.ssm_num_layers:
            raise NotImplementedError(
                f"this engine cannot serve a hybrid state-space stack: "
                f"{self.model_config.ssm_num_layers} of {self.model_config.num_layers} "
                "layers are state-space blocks, whose cache entry is a recurrent state "
                "rather than a key/value page. Use nexusForCausalLM.generate for a "
                "model with model.ssm_layer_step or model.hybrid_layer_pattern set."
            )
        if self.inference_config.cpu_offload:
            device = "cpu"
        elif device is None and self.inference_config.device not in {None, "auto"}:
            device = self.inference_config.device
        if device is None or device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.tokenizer = tokenizer
        self.stream_callback = stream_callback
        self.dtype = resolve_torch_dtype(self.inference_config.default_dtype, self.device)
        self.quantization = self.inference_config.quantization.lower()
        self.kv_cache_quantization = self.inference_config.kv_cache_quantization.lower()
        if self.kv_cache_quantization == "e2m1":
            self.kv_cache_quantization = "fp4"
        if self.kv_cache_quantization in {"e4m3", "f8", "float8"}:
            self.kv_cache_quantization = "fp8"
        self._quantization_applied = False
        self._meta_load = False
        if model is not None:
            self.model = model
        elif _safetensors_checkpoint(checkpoint):
            with torch.device("meta"):
                self.model = self._deps.nexus_model(self.model_config)
            self._meta_load = True
        else:
            self.model = self._deps.nexus_model(self.model_config)
        self.stats = EngineStats()
        if checkpoint is not None:
            self._load_checkpoint(checkpoint)
        if self._meta_load:
            self.model.to(dtype=self.dtype)
        self.model.to(self.device)
        if self.quantization in {"int8", "int4"}:
            quantize_device = (
                "cpu" if self.quantization == "int8" and self.device.type == "cuda" else self.device
            )
            if quantize_device == "cpu" and self.device.type == "cuda":
                warnings.warn(
                    "int8 weight quantization has no CUDA kernel, so the model is being "
                    "moved to the CPU; use quantization=int4 on CUDA, or int8 on a CPU "
                    "deployment",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.model.to("cpu")
                self.device = torch.device("cpu")
            _replace_linear(self.model, mode=self.quantization)
            if not self.inference_config.dequant_cache:
                for module in self.model.modules():
                    if isinstance(module, _CachedDequantMixin):
                        module.dequant_cache_enabled = False
            self._quantization_applied = True
        elif model is None and self.dtype != torch.float32:
            self.model.to(dtype=self.dtype)
        self.model.eval()
        if self.inference_config.compile_model and hasattr(torch, "compile"):
            self.model = cast(
                nn.Module,
                torch.compile(self.model, mode=self.inference_config.compile_mode),
            )
        if self.inference_config.cpu_offload and self.device.type != "cpu":
            self.device = torch.device("cpu")
            self.model.to("cpu")
        if self.inference_config.cpu_threads is not None and self.device.type == "cpu":
            torch.set_num_threads(self.inference_config.cpu_threads)
        self.max_context = (
            self.inference_config.max_context_length or self.model_config.max_context_length
        )
        token_budget = self.inference_config.max_total_tokens
        if token_budget is None:
            token_budget = self.max_context * self.inference_config.max_batch_size
        token_budget = max(token_budget, self.max_context)
        if max_cache_blocks is not None and max_cache_blocks <= 0:
            raise ValueError("max_cache_blocks must be positive")
        cache_block_limit = (
            max_cache_blocks
            or (token_budget + self.inference_config.block_size - 1)
            // self.inference_config.block_size
        )
        cache_dtype = (
            self.dtype
            if self.dtype in {torch.float32, torch.bfloat16, torch.float16}
            else torch.float32
        )
        cache_kwargs: _CacheKwargs = {
            "num_layers": self.model_config.num_layers,
            "num_kv_heads": self.model_config.shared_kv_heads,
            "head_dimension": self.model_config.head_dimension,
            "block_size": self.inference_config.block_size,
            "tile_tokens": self.inference_config.kv_tile_tokens,
            "dtype": cache_dtype,
            "device": self.device,
            "max_blocks": cache_block_limit,
        }
        latent_width = self.model_config.attention.kv_lora_rank
        decoupled_width = self.model_config.attention.decoupled_head_dim
        if self.kv_cache_quantization == "none":
            if self.model_config.latent_kv_enabled:
                self.cache = self._deps.paged_kv_cache(
                    **cache_kwargs,
                    latent_width=latent_width,
                    decoupled_width=decoupled_width,
                )
            else:
                self.cache = self._deps.paged_kv_cache(**cache_kwargs)
        elif self.model_config.latent_kv_enabled:
            self.cache = self._deps.quantized_kv_cache(
                **cache_kwargs,
                quantization=self.kv_cache_quantization,
                latent_width=latent_width,
                decoupled_width=decoupled_width,
            )
        else:
            self.cache = self._deps.quantized_kv_cache(
                **cache_kwargs,
                quantization=self.kv_cache_quantization,
            )
        self.cache.sliding_window = (
            self.model_config.attention.sliding_window
            if self.model_config.attention.use_sliding_window
            else None
        )
        self.paged_attention = self._resolve_paged_attention(paged_attention)
        self.lookahead_config = lookahead
        if lookahead is not None:
            if self.model_config.ssm_num_layers:
                raise NotImplementedError(
                    "lookahead decoding cannot serve a hybrid state-space stack: its "
                    f"{self.model_config.ssm_num_layers} state-space layers keep a recurrent "
                    "state instead of a per-token key/value cache to roll back"
                )
            if self.model_config.attention.attention_type == "linear":
                raise NotImplementedError(
                    "lookahead decoding cannot serve linear attention: its cache entry is "
                    "a recurrent state, not a key/value page per token"
                )
        self.draft_model: nn.Module | None = None
        if draft_model is not None:
            draft_model.to(self.device)
            if self.quantization not in {"int8", "int4"} and self.dtype != torch.float32:
                draft_model.to(dtype=self.dtype)
            draft_model.eval()
            self.draft_model = draft_model
        self._max_prefix_aliases = 16
        self._prefix_cache = self._deps.prefix_cache(
            self.cache,
            enabled=self.inference_config.prefix_cache_enable,
            max_entries=self.inference_config.prefix_cache_max_entries,
            max_aliases=self._max_prefix_aliases,
        )
        register_owner = getattr(self.cache, "register_external_owner", None)
        if callable(register_owner):
            register_owner(self._prefix_cache.drop_entries_without_release)
        self.speculative: Any | None = None
        if self.draft_model is not None and self.inference_config.speculative_enable:
            self.speculative = SpeculativeDecoder(
                self.draft_model,
                config=SpeculativeConfig(
                    num_steps=self.inference_config.speculative_num_steps,
                    max_candidates=self.inference_config.speculative_num_steps,
                ),
            )
        self.batcher = DynamicBatcher(
            max_batch_size=self.inference_config.max_batch_size,
            max_total_tokens=self.inference_config.max_total_tokens,
            max_queue=self.inference_config.max_queue,
        )
        self._init_runtime()

    def _init_runtime(self) -> None:
        self._generation_lock = RLock()
        self._slot_lock = Lock()
        self._result_lock = Lock()
        self._free_sequence_slots: deque[int] = deque()
        self._next_sequence_id = 0
        self._scheduler_lock = Lock()
        self._scheduler_stop = Event()
        self._scheduler_wakeup = Event()
        self._scheduler_thread: Thread | None = None
        self._scheduler_slots: deque[int] = deque()
        self._pending_results: dict[str, Future[GenerationResult]] = {}
        self._completed_results: OrderedDict[str, Future[GenerationResult]] = OrderedDict()
        self.parallelism = {
            "tensor_parallel_size": self.inference_config.tensor_parallel_size,
            "pipeline_parallel_size": self.inference_config.pipeline_parallel_size,
            "requires_distributed_runtime": self.inference_config.tensor_parallel_size > 1
            or self.inference_config.pipeline_parallel_size > 1,
        }

    def _resolve_paged_attention(self, paged_attention: bool) -> bool:
        if not paged_attention:
            self.stats.metadata["paged_attention"] = "dense"
            return False
        if self.model_config.latent_kv_enabled:
            raise NotImplementedError(
                "paged attention cannot serve latent (MLA) KV pages: the cache holds a "
                "compressed KV pair that needs the model's kv_b projection to rebuild "
                "per-head keys and values. Use paged_attention=False for latent models."
            )
        if self.model_config.attention.attention_type == "linear":
            raise NotImplementedError(
                "paged attention cannot serve linear attention, which needs the full key "
                "history for its prefix scan. Use paged_attention=False for linear models."
            )
        if self.model_config.ced.enabled:
            raise NotImplementedError(
                "paged attention cannot serve a CED stack: global decoder layers read "
                "key/value from the encoder hidden state, not from their own KV pages. "
                "Use paged_attention=False for ced.enabled models."
            )
        support = self.cache.paged_attention_support()
        if not support.available:
            raise NotImplementedError(
                f"paged attention is unavailable for this cache: {support.reason}"
            )
        self.stats.metadata["paged_attention"] = "decode"
        return True

    def _load_checkpoint(self, checkpoint: str) -> None:
        checkpoint_path = Path(checkpoint)
        if checkpoint_path.suffix == ".safetensors" or (
            checkpoint_path.is_dir() and (checkpoint_path / "model.safetensors").is_file()
        ):
            from model.loading import load_hf_nexus_moe_safetensors

            hf_result = load_hf_nexus_moe_safetensors(
                self.model,
                checkpoint_path,
                map_location=self.device,
            )
            self.stats.metadata["checkpoint"] = str(hf_result.path)
            return
        from training.checkpoint import load_checkpoint

        checkpoint_result = load_checkpoint(self.model, checkpoint_dir=checkpoint, trusted=False)
        self.stats.metadata["checkpoint"] = str(checkpoint_result.path)

    def _acquire_sequence_slot(self) -> int:
        with self._slot_lock:
            if self._free_sequence_slots:
                return self._free_sequence_slots.popleft()
        with self._generation_lock:
            with self._slot_lock:
                slot = self._next_sequence_id
                self._next_sequence_id += 1
            try:
                self.cache.allocate(slot + 1)
            except BaseException:
                with self._slot_lock:
                    self._next_sequence_id = slot
                raise
        return slot

    def _release_sequence_slot(self, slot: int) -> None:
        with self._generation_lock:
            self.cache.free(slot)
        with self._slot_lock:
            self._free_sequence_slots.append(slot)
