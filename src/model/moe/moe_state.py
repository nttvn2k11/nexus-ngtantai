"""Declare shared state used across MoEMLP mixins."""

from __future__ import annotations

from typing import Any


class _MoEState:
    def __getattr__(self, name: str) -> Any:
        """Return ``Any`` for other mixin attributes/methods and forward to the next class.

        Mixins are composed into a complete class at runtime, so each mixin can
        call attributes of other mixins that mypy cannot see; at the same time,
        ``nn.Module.__getattr__`` (if present in the MRO) must still receive the
        query so parameters, buffers, and submodules keep working.
        """

        parent = getattr(super(), "__getattr__", None)
        if parent is None:
            raise AttributeError(name)
        return parent(name)

    _assignment_token_cache: Any
    _dense_equivalent_cache: Any
    _dense_equivalent_key: Any
    _expert_probe_cache: Any
    _fast_experts: Any
    _fast_shared: Any
    _pending_load: Any
    _pending_tokens: Any
    _router_constants_cache: Any
    _router_constants_key: Any
    _stacked_cache: Any
    _stacked_key: Any
    _stacked_size_cache: Any
    activation: Any
    bias: Any
    collect_router_stats: Any
    config: Any
    decode_active_fraction: Any
    dense_equivalent_fast_path: Any
    dense_equivalent_min_tokens: Any
    encode_active_fraction: Any
    expert_choice_capacity_factor: Any
    expert_choice_top_k: Any
    expert_gain: Any
    expert_prototypes: Any
    experts: Any
    gate: Any
    group_size: Any
    hidden_size: Any
    intermediate_size: Any
    last_router_logits: Any
    layer_index: Any
    normalize_expert_weights: Any
    num_experts: Any
    num_experts_per_tok: Any
    num_groups: Any
    output_router_logits: Any
    route_bias: Any
    route_bias_enable: Any
    route_bias_init: Any
    route_bias_mode: Any
    route_bias_rate: Any
    route_mode: Any
    router_gain: Any
    router_jitter: Any
    shared_expert: Any
    shared_expert_gate: Any
    shared_expert_gate_init: Any
    shared_expert_intermediate_size: Any
    shared_expert_skip_threshold: Any
    shared_gate: Any
