r"""
Sparse feed-forward Mixture-of-Experts layer (sparse MoE).

The router is prototype-based: each expert owns a learned direction, and a token scores that
direction by the cosine between the normalized hidden state and that direction, multiplied by a
learned gain per expert (see :meth:`MoEMLP._router_logits`). Specialization is encouraged by a
repulsion term in parameter space between the prototype directions
(:meth:`MoEMLP.prototype_repulsion`), not by a load-balancing auxiliary loss, so nothing in
routing depends on batch statistics.

There are two expert assignment policies operating on those scores, and they are mutually
exclusive:

``topk``
Each token selects its ``k`` experts. Tokens compete for experts, so the
measured load drifts; ``route_bias_enable`` corrects that drift with a per
expert bias, which is shifted opposite to the load after each optimizer
step (published origin: DeepSeek-V3 style, with no auxiliary loss term in
the objective).

``group_limited``
Each token selects top-k *groups* of experts and then uses all experts in
the selected groups. Used when splitting a coarse stack into smaller
experts: duplicating prototype/gain/bias per group makes routing and the
gate match the coarse stack.

``expert_choice``
Each expert selects a fixed capacity number of tokens. Load is uniform by
construction, and tokens that no expert selects are dropped.

Capacity is a property of the whole routing *set*, so this is a batch-level
policy: the same token is mixed differently depending on how many tokens
arrive with it. That set contains only real tokens: padding rows are
removed before routing so they do not expand an expert's capacity. Prefill
therefore cannot reproduce an increasing decode step of exactly that
sequence; this is intrinsic to the mode, not a cache error. A decode step
carries a single token, at which point the capacity rule assigns the token
to every expert, so this layer routes per token with
:attr:`expert_choice_top_k` experts (see :meth:`uses_expert_choice`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
from torch import nn

from model.moe.moe_common import DECODE_ACTIVE_FRACTION, ENCODE_ACTIVE_FRACTION, ROUTE_MODES
from model.moe.moe_dispatch import _MoEDispatchMixin
from model.moe.moe_expert import (
    Expert,
)
from model.moe.moe_routing import _MoERoutingMixin


class MoEMLP(_MoERoutingMixin, _MoEDispatchMixin, nn.Module):
    r"""
    Sparse Mixture-of-Experts feed-forward network.

    ``num_experts_per_tok`` is used as fixed when provided. Otherwise the number of
    active experts follows the configured prefill or decode ratio. At
    ``route_mode="expert_choice"`` neither number applies: assignment comes from
    each expert's token capacity (see :meth:`_expert_choice_assignment`).
    """

    route_bias: torch.Tensor | None

    _pending_load: torch.Tensor | None

    _pending_tokens: torch.Tensor | None

    last_load_balance_tensor: torch.Tensor | None

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        *,
        num_experts_per_tok: int | None = None,
        normalize_expert_weights: bool = True,
        output_router_logits: bool = False,
        encode_active_fraction: float = ENCODE_ACTIVE_FRACTION,
        decode_active_fraction: float = DECODE_ACTIVE_FRACTION,
        router_jitter: float = 0.0,
        activation: str = "silu",
        bias: bool = False,
        route_mode: str = "topk",
        route_bias_enable: bool = False,
        route_bias_rate: float = 1e-3,
        route_bias_init: float = 0.0,
        route_bias_mode: str = "sign",
        group_size: int = 1,
        expert_choice_capacity_factor: float = 1.25,
        shared_expert: bool = False,
        shared_expert_intermediate_size: int | None = None,
        shared_expert_gate: bool = False,
        shared_expert_gate_init: float = 2.0,
        shared_expert_skip_threshold: float | None = None,
        dense_equivalent_fast_path: bool = True,
        dense_equivalent_min_tokens: int = 32,
    ) -> None:
        super().__init__()
        if num_experts < 2:
            raise ValueError("MoEMLP requires at least 2 experts")
        if num_experts_per_tok is not None and not 1 <= num_experts_per_tok <= num_experts:
            raise ValueError("num_experts_per_tok must be in [1, num_experts]")
        if not 0.0 < encode_active_fraction <= 1.0:
            raise ValueError("encode_active_fraction must be in (0, 1]")
        if not 0.0 < decode_active_fraction <= 1.0:
            raise ValueError("decode_active_fraction must be in (0, 1]")
        if router_jitter < 0.0 or router_jitter > 1.0:
            raise ValueError("router_jitter must be in [0, 1]")
        if route_mode not in ROUTE_MODES:
            raise ValueError(f"route_mode must be one of {ROUTE_MODES}")
        if isinstance(group_size, bool) or not isinstance(group_size, int):
            raise TypeError("group_size must be an integer")
        if group_size <= 0:
            raise ValueError("group_size must be positive")
        if route_mode == "group_limited" and num_experts % group_size != 0:
            raise ValueError("group_size must divide num_experts")
        if route_mode == "group_limited" and (num_experts_per_tok or 1) > num_experts // group_size:
            raise ValueError("num_experts_per_tok cannot exceed num_groups")
        if route_bias_mode not in {"sign", "proportional"}:
            raise ValueError("route_bias_mode must be 'sign' or 'proportional'")
        if not math.isfinite(expert_choice_capacity_factor) or expert_choice_capacity_factor <= 0:
            raise ValueError("expert_choice_capacity_factor must be positive and finite")
        if not math.isfinite(route_bias_rate) or route_bias_rate <= 0:
            raise ValueError("route_bias_rate must be positive and finite")
        if not math.isfinite(route_bias_init):
            raise ValueError("route_bias_init must be finite")
        if route_bias_enable and route_mode == "expert_choice":
            raise ValueError(
                "route_bias_enable is redundant with route_mode 'expert_choice'; the "
                "capacity already fixes the load"
            )
        if shared_expert_gate and not shared_expert:
            raise ValueError("shared_expert_gate requires shared_expert")
        if shared_expert_skip_threshold is not None and not (shared_expert and shared_expert_gate):
            raise ValueError(
                "shared_expert_skip_threshold requires shared_expert and shared_expert_gate"
            )
        if not math.isfinite(shared_expert_gate_init):
            raise ValueError("shared_expert_gate_init must be finite")
        if shared_expert_skip_threshold is not None and not (
            0.0 <= shared_expert_skip_threshold <= 1.0
        ):
            raise ValueError("shared_expert_skip_threshold must be in [0, 1]")
        if dense_equivalent_min_tokens < 1:
            raise ValueError("dense_equivalent_min_tokens must be >= 1")
        self.shared_expert_gate = shared_expert_gate
        self.shared_expert_gate_init = shared_expert_gate_init
        self.shared_expert_skip_threshold = shared_expert_skip_threshold
        self.dense_equivalent_fast_path = dense_equivalent_fast_path
        self.dense_equivalent_min_tokens = dense_equivalent_min_tokens
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.normalize_expert_weights = normalize_expert_weights
        self.output_router_logits = output_router_logits
        self.encode_active_fraction = encode_active_fraction
        self.decode_active_fraction = decode_active_fraction
        self.router_jitter = router_jitter
        self.route_mode = route_mode
        self.group_size = group_size
        self.num_groups = num_experts // group_size
        self.route_bias_enable = route_bias_enable
        self.route_bias_rate = route_bias_rate
        self.route_bias_mode = route_bias_mode
        self.expert_choice_capacity_factor = expert_choice_capacity_factor
        object.__setattr__(self, "last_load_balance_tensor", None)
        self.expert_choice_top_k = max(1, min(num_experts, round(expert_choice_capacity_factor)))
        self.expert_prototypes = nn.Parameter(torch.empty(num_experts, hidden_size))
        self.expert_gain = nn.Parameter(torch.zeros(num_experts))
        nn.init.normal_(self.expert_prototypes, mean=0.0, std=1.0)
        self.experts = nn.ModuleList(
            Expert(hidden_size, intermediate_size, activation=activation, bias=bias)
            for _ in range(num_experts)
        )
        self.shared_expert: Expert | None = None
        self.shared_gate: nn.Linear | None = None
        if shared_expert:
            shared_width = (
                shared_expert_intermediate_size
                if shared_expert_intermediate_size is not None
                else intermediate_size
            )
            if shared_width <= 0:
                raise ValueError("shared_expert_intermediate_size must be positive")
            self.shared_expert = Expert(hidden_size, shared_width, activation=activation, bias=bias)
            if shared_expert_gate:
                self.shared_gate = nn.Linear(hidden_size, 1, bias=True)
                nn.init.zeros_(self.shared_gate.weight)
                nn.init.constant_(self.shared_gate.bias, float(shared_expert_gate_init))
        if route_bias_enable:
            self.register_buffer(
                "route_bias",
                torch.full((num_experts,), float(route_bias_init), dtype=torch.float32),
            )
            self.register_buffer(
                "_pending_load",
                torch.zeros(num_experts, dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "_pending_tokens",
                torch.zeros((), dtype=torch.float32),
                persistent=False,
            )
        else:
            self.route_bias = None
            self._pending_load = None
            self._pending_tokens = None
        self.collect_router_stats: bool = False
        self._telemetry: tuple[
            torch.Tensor | None,
            torch.Tensor | None,
            float | None,
            float | None,
        ] = (None, None, None, None)
        self._router_constants_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._router_constants_key: (
            tuple[int, int, int, int, int, int, torch.dtype, torch.device] | None
        ) = None
        self._stacked_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._stacked_key: tuple[int | torch.device | torch.dtype, ...] | None = None
        self._stacked_size_cache: tuple[tuple[torch.device, torch.dtype], int, int] | None = None
        self._dense_equivalent_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._dense_equivalent_key: tuple[object, ...] | None = None
        self._expert_probe_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
        self._assignment_token_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}


def route_bias_layers(module: nn.Module | Sequence[MoEMLP]) -> list[MoEMLP]:
    r"""
    Layers whose router bias needs correction, in the order they run.

    Takes a list of layers directly when the caller already has one: walking the
    module tree to find them would not change the result, so the optimizer step
    does not pay for it.
    """

    if isinstance(module, nn.Module):
        return [child for child in module.modules() if isinstance(child, MoEMLP)]
    if isinstance(module, Sequence) and not isinstance(module, (str, bytes)):
        return [layer for layer in module if isinstance(layer, MoEMLP)]
    return []


def update_route_biases(
    module: nn.Module | Sequence[MoEMLP],
    *,
    reducer: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> int:
    r"""
    Shifts every enabled router bias in ``module`` opposite to the measured load.

    Call this once per optimizer step, after that step has been applied. The
    correction is measured on the routed tokens since the previous call, so an
    accumulated gradient window contributes one correction instead of one per
    microbatch.

    ``reducer`` accumulates each expert's counts across ranks; passing it is what
    makes the biases identical across ranks, because otherwise each rank only
    measures the tokens it routed and the replicated buffers would drift apart.
    Returns the number of layers whose bias was shifted.

    All layers share *one* ``reducer`` call: their loads and token counts are
    combined into a single vector and reduced once, instead of two collectives
    per layer. For a model with dozens of MoE layers, that is dozens of device
    synchronizations and dozens of collectives per step collapsed into one.
    """

    layers = route_bias_layers(module)
    pending = [(layer, state) for layer in layers if (state := layer.pending_route_state())]
    if not pending:
        return 0
    if reducer is None or len(pending) == 1:
        return sum(1 for layer, _ in pending if layer.update_route_bias(reducer=reducer))
    loads = [state[0].to(dtype=torch.float32).reshape(-1) for _, state in pending]
    counts = torch.stack([state[1].to(dtype=torch.float32).reshape(()) for _, state in pending])
    reduced = reducer(torch.cat([*loads, counts]))
    sizes = [load.numel() for load in loads]
    split = torch.split(reduced, [*sizes, len(loads)])
    moved = split[-1].tolist()
    return sum(
        int(layer.apply_route_bias(split[index], moved[index]))
        for index, (layer, _) in enumerate(pending)
    )


def clear_inference_caches(module: nn.Module) -> int:
    r"""
    Frees the inference-only caches of every :class:`MoEMLP` in ``module``.

    The per-layer ``train()`` hook handles ordinary mode transitions; this function
    is for callers that want to reclaim memory without changing module mode, or
    want a number to report. Returns the number of layers freed.
    """

    cleared = 0
    for child in module.modules():
        if isinstance(child, MoEMLP):
            child.clear_inference_caches()
            cleared += 1
    return cleared
