"""Declares shared state between InferenceEngine mixins."""

from __future__ import annotations

from typing import Any

from inference.engine.engine_deps import EngineDependencies


class _EngineState:
    def __getattr__(self, name: str) -> Any:
        """Returns ``Any`` for other mixin attributes/methods and forwards to the next class.

        Mixins are composed into a complete class at runtime, so each mixin can
        call attributes of other mixins that mypy cannot see; at the same time
        ``nn.Module.__getattr__`` (if present in the MRO) must still receive queries
        so parameters, buffers, and submodules keep working.
        """

        parent = getattr(super(), "__getattr__", None)
        if parent is None:
            raise AttributeError(name)
        return parent(name)

    _completed_results: Any
    _deps: EngineDependencies
    _active: Any
    _finished: Any
    _free_sequence_slots: Any
    _generation_lock: Any
    _max_prefix_aliases: Any
    _meta_load: Any
    _next_sequence_id: Any
    _pending: Any
    _pending_results: Any
    _prefix_cache: Any
    _quantization_applied: Any
    _result_lock: Any
    _scheduler_events: Any
    _scheduler_lock: Any
    _scheduler_slots: Any
    _scheduler_stop: Any
    _scheduler_thread: Any
    _scheduler_wakeup: Any
    _slot_available: Any
    _slot_lock: Any
    _stop_scheduler: Any
    batcher: Any
    cache: Any
    config: Any
    device: Any
    draft_model: Any
    dtype: Any
    inference_config: Any
    kv_cache_quantization: Any
    lookahead_config: Any
    max_context: Any
    model: Any
    model_config: Any
    paged_attention: Any
    parallelism: Any
    prefix_cache: Any
    prefix_dense: Any
    quantization: Any
    speculative: Any
    stats: Any
    stream_callback: Any
    tokenizer: Any
