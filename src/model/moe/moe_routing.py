"""Routing, telemetry, and bias management for MoEMLP."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from model.moe.moe_expert import Expert
from model.moe.moe_state import _MoEState

if TYPE_CHECKING:
    from model.moe.moe import MoEMLP
from model.utils import is_checkpoint_recomputing, normalize_l2


class _MoERoutingMixin(_MoEState):
    @property
    def last_router_logits(self) -> torch.Tensor | None:
        """Router logits from the most recent forward pass (float32), for reference only."""

        return self._telemetry[0]

    @last_router_logits.setter
    def last_router_logits(self, value: torch.Tensor | None) -> None:
        _, repulsion, loss, entropy = self._telemetry
        object.__setattr__(self, "_telemetry", (value, repulsion, loss, entropy))

    @property
    def last_prototype_repulsion(self) -> torch.Tensor | None:
        """Prototype repulsion term from the most recent forward pass, for reference only."""

        return self._telemetry[1]

    @last_prototype_repulsion.setter
    def last_prototype_repulsion(self, value: torch.Tensor | None) -> None:
        logits, _, loss, entropy = self._telemetry
        object.__setattr__(self, "_telemetry", (logits, value, loss, entropy))

    @property
    def last_load_balance_loss(self) -> float | None:
        """Switch load-balance loss from the most recent forward pass, for reference only."""

        return self._telemetry[2]

    @last_load_balance_loss.setter
    def last_load_balance_loss(self, value: float | None) -> None:
        logits, repulsion, _, entropy = self._telemetry
        object.__setattr__(self, "_telemetry", (logits, repulsion, value, entropy))

    @property
    def last_router_entropy(self) -> float | None:
        """Routing entropy from the most recent forward pass, for reference only."""

        return self._telemetry[3]

    @last_router_entropy.setter
    def last_router_entropy(self, value: float | None) -> None:
        logits, repulsion, loss, _ = self._telemetry
        object.__setattr__(self, "_telemetry", (logits, repulsion, loss, value))

    def _publish_router_telemetry(
        self,
        *,
        repulsion: torch.Tensor | None = None,
        loss: float | None = None,
        entropy: float | None = None,
    ) -> None:
        """Publish part of router telemetry as an atomic snapshot."""

        logits, _, _, _ = self._telemetry
        object.__setattr__(self, "_telemetry", (logits, repulsion, loss, entropy))

    def _uniform_activation(self) -> bool:
        """Whether all experts use the same activation function as expert 0.

        Batched inference kernels run a single activation for every assignment,
        so a layer built with different activations can never enter that path:
        reusing expert 0's function would silently activate every other expert
        incorrectly.
        """

        first = self.experts[0]
        return all(expert.activation_name == first.activation_name for expert in self.experts)

    def clear_inference_caches(self) -> None:
        """Release caches built by the serving path that training does not read.

        ``_stacked_weights`` keeps a full second copy of every expert weight,
        ``_router_constants`` a second copy of the prototype table, and
        ``_fused_gate_up`` of each expert a second copy of that expert's gate/up
        projections. All are lazily rebuilt from parameter versions, so dropping
        them costs one rebuild and nothing else -- but a model moving from
        serving back to training otherwise keeps those duplicates resident
        alongside gradients, optimizer state, and activations.
        """

        self._router_constants_cache = None
        self._router_constants_key = None
        self._stacked_cache = None
        self._stacked_key = None
        self._stacked_size_cache = None
        self._dense_equivalent_cache = None
        self._dense_equivalent_key = None
        self._expert_probe_cache.clear()
        self._assignment_token_cache.clear()
        for raw_expert in self.experts:
            expert = cast(Expert, raw_expert)
            expert._fused_gate_up = None
            expert._fused_key = None

    def train(self, mode: bool = True) -> MoEMLP:
        """Enter training mode, dropping inference-only caches.

        Overridden rather than merely documented so the release cannot be
        forgotten: every training path in this repo calls ``model.train()`` on
        the stack, and no path reads merged weights or router constants.
        """

        if mode:
            self.clear_inference_caches()
        return super().train(mode)  # type: ignore[misc]

    def active_experts(self, sequence_length: int, *, is_prefill: bool | None = None) -> int:
        if self.num_experts_per_tok is not None:
            return self.num_experts_per_tok
        prefill = sequence_length > 1 if is_prefill is None else is_prefill
        fraction = self.encode_active_fraction if prefill else self.decode_active_fraction
        count = max(1, round(self.num_experts * fraction))
        return min(self.num_experts, count)

    def _prototype_directions(self) -> torch.Tensor:
        """Unit-normalized expert prototypes, ``[num_experts, hidden_size]``.

        Raw parameters are never used directly: only direction matters, so an
        optimizer step cannot change routing by inflating prototype length.
        """

        return normalize_l2(self.expert_prototypes, 1e-6)

    def prototype_repulsion(self) -> torch.Tensor:
        """Mean squared cosine off-diagonal between prototypes.

        Load-balancing regularizer for prototype routing: it pushes directions
        apart so experts specialize rather than collapsing onto the same region
        of the sphere. This is a term in *parameter space* -- it depends only on
        prototypes and is identical across batches -- so unlike a load-balance
        auxiliary loss, it adds no batch statistics to the objective and cannot
        conflict with measured-load telemetry.
        """

        directions = self._prototype_directions().to(torch.float32)
        similarities = directions @ directions.transpose(0, 1)
        off_diagonal = similarities - torch.diag_embed(torch.diagonal(similarities))
        pairs = self.num_experts * (self.num_experts - 1)
        return (off_diagonal**2).sum() / pairs

    def _router_constants(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Two per-layer router constant tensors: directions and gains.

        Both are pure functions of parameters, but the router reads them once
        per token per layer, so recomputing them on the decode path would
        renormalize a ``[num_experts, hidden_size]`` table and take exp of a
        gain vector for every token instead of once. Off the gradient path, they
        are cached by parameter version, like the merged expert weights below:
        one optimizer step, one ``load_state_dict``, or one device/dtype move
        invalidates the cache. Under autograd, the pair is rebuilt on every
        call so routing logits keep a path back to prototypes and gains.
        """

        if torch.is_grad_enabled():
            return (
                self._prototype_directions().to(torch.float32),
                torch.exp(self.expert_gain.to(torch.float32)),
            )
        prototypes = self.expert_prototypes
        gain = self.expert_gain
        key = (
            id(prototypes),
            prototypes.data_ptr(),
            id(gain),
            gain.data_ptr(),
            prototypes._version,
            gain._version,
            prototypes.dtype,
            prototypes.device,
        )
        if self._router_constants_cache is None or self._router_constants_key != key:
            with torch.no_grad():
                self._router_constants_cache = (
                    self._prototype_directions().to(torch.float32),
                    torch.exp(gain.to(torch.float32)),
                )
            self._router_constants_key = key
        return self._router_constants_cache

    def _router_logits(self, hidden_states: torch.Tensor, training: bool) -> torch.Tensor:
        tokens = normalize_l2(hidden_states.to(torch.float32), 1e-6)
        directions, gain = self._router_constants()
        logits = (tokens @ directions.transpose(0, 1)) * gain
        if training and self.router_jitter > 0.0:
            noise = torch.rand(logits.shape, dtype=torch.float32, device=logits.device)
            noise.clamp_(1e-6, 1.0 - 1e-6)
            jitter = torch.log(noise) - torch.log1p(-noise)
            logits = logits + self.router_jitter * jitter.to(dtype=logits.dtype)
        return logits

    def _routing(
        self,
        hidden_states: torch.Tensor,
        top_k: int,
        training: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (logits, float32 probabilities, gates, top-k indices).

        The float32 probability table is also returned because load-balance
        telemetry reduces over exactly these values; computing a second softmax
        over router logits per layer per step is pure overhead.

        With ``route_bias_enable``, bias shifts *which expert is chosen* and
        nothing else: gate weights remain the softmax of unbiased logits, so no
        gradient is used to learn the adjustment term and the layer keeps the
        output scale of an unbiased router.
        """

        logits = self._router_logits(hidden_states, training)
        probabilities = F.softmax(logits, dim=-1, dtype=torch.float32)
        bias = self.route_bias
        scores = (
            probabilities if bias is None else probabilities + bias.to(device=probabilities.device)
        )
        if self.route_mode == "group_limited":
            grouped_scores = scores.reshape(scores.size(0), self.num_groups, self.group_size)
            grouped_probs = probabilities.reshape(
                probabilities.size(0),
                self.num_groups,
                self.group_size,
            )
            best_in_group = grouped_scores.max(dim=-1)
            group_top = torch.topk(best_in_group.values, top_k, dim=-1).indices
            group_gates = grouped_probs.sum(dim=-1).gather(-1, group_top)
            if self.normalize_expert_weights:
                group_gates = group_gates / group_gates.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            members = torch.arange(self.group_size, device=scores.device)
            top_indices = (group_top.unsqueeze(-1) * self.group_size + members).reshape(
                scores.size(0),
                -1,
            )
            gates = (
                group_gates.unsqueeze(-1).expand(-1, -1, self.group_size).reshape_as(top_indices)
            )
        else:
            top_indices = torch.topk(scores, top_k, dim=-1).indices
            gates = probabilities.gather(-1, top_indices)
            if self.normalize_expert_weights:
                gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        activation_dtype = hidden_states.dtype
        return logits, probabilities, gates.to(dtype=activation_dtype), top_indices

    def _router_probabilities(
        self,
        hidden_states: torch.Tensor,
        top_k: int,
        training: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, _, gates, top_indices = self._routing(hidden_states, top_k, training)
        return logits, gates, top_indices

    def expert_capacity(self, token_count: int) -> int:
        r"""
        Number of tokens each expert can receive under expert-choice routing.

        ``token_count`` is the number of *real* tokens to be routed; an all-padding
        window has nothing to divide, so the capacity is 0, not a floor of 1.
        """

        if token_count <= 0:
            return 0
        fair_share = self.expert_choice_capacity_factor * token_count / self.num_experts
        return max(1, min(token_count, math.ceil(fair_share)))

    def uses_expert_choice(self, token_count: int) -> bool:
        r"""
        Is capacity-based routing still a real decision for each of these tokens?

        Capacity is bounded by the number of tokens, so as the window shrinks the rule
        hits ``capacity == token_count``: at that point every expert receives every
        token, which is no longer a routing decision but a dense mixture with a
        renormalized gate. It also makes the cost scale with ``num_experts`` rather
        than with the capacity factor, which a decode step hits every time. Below
        that length, the layer routes per token with top-k using the average number
        of experts that the capacity rule implies, preserving sparsity and matching
        the model's FLOP count.
        """

        return (
            self.route_mode == "expert_choice" and self.expert_capacity(token_count) < token_count
        )

    def _expert_choice_assignment(
        self,
        probabilities: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        r"""
        Assigns tokens to experts by each expert's capacity.

        Returns ``(expert_ids, token_ids, capacity)`` for the flattened assignment. Each
        expert takes ``capacity`` of the highest-scoring tokens it scored; a token
        can land in several experts, and a token no expert wants is absent -- that
        coverage is what this mode trades away to get uniform load. Gate weights of
        an assignment remain differentiable because they are gathered from
        ``probabilities`` afterwards.
        """

        token_count = probabilities.size(0)
        capacity = self.expert_capacity(token_count)
        scores = probabilities.t()
        token_ids = torch.topk(scores, capacity, dim=-1).indices
        expert_ids = torch.arange(self.num_experts, device=probabilities.device)
        expert_ids = expert_ids.unsqueeze(-1).expand(-1, capacity).reshape(-1)
        return expert_ids, token_ids.reshape(-1), capacity

    def _expert_choice_routing(
        self,
        hidden_states: torch.Tensor,
        training: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        r"""
        Routes by capacity instead of per-token top-k.

        Returns ``(logits, probabilities, expert_ids, token_ids, gates, capacity)``
        where the three assignment tensors are flattened assignments (one entry per
        routed token/expert pair).
        """

        logits = self._router_logits(hidden_states, training)
        probabilities = F.softmax(logits, dim=-1, dtype=torch.float32)
        expert_ids, token_ids, capacity = self._expert_choice_assignment(probabilities)
        gates = probabilities[token_ids, expert_ids]
        if self.normalize_expert_weights:
            totals = torch.zeros(
                probabilities.size(0),
                dtype=probabilities.dtype,
                device=probabilities.device,
            )
            totals.index_add_(0, token_ids, gates)
            gates = gates / totals[token_ids].clamp_min(1e-20)
        return (
            logits,
            probabilities,
            expert_ids,
            token_ids,
            gates.to(dtype=hidden_states.dtype),
            capacity,
        )

    def pending_route_state(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        r"""
        Per-expert load and token count measured since the last correction.

        ``None`` when this layer has no router bias to fix. The accumulated buffers are
        returned in place rather than copied: the caller reads them and then lets
        :meth:`apply_route_bias` consume them.
        """

        load = self._pending_load
        tokens = self._pending_tokens
        if self.route_bias is None or load is None or tokens is None:
            return None
        return load, tokens

    def apply_route_bias(self, load_sum: torch.Tensor, token_count: torch.Tensor | float) -> bool:
        r"""
        Shifts the bias by a pre-reduced load, and consumes the accumulator.

        Split out of :meth:`update_route_bias` so several layers share one collective:
        one reduction over a merged tensor of all layers instead of two reductions
        per layer.
        """

        bias = self.route_bias
        if bias is None:
            return False
        moved = bool(token_count > 0)
        with torch.no_grad():
            if moved:
                fair_share = load_sum.sum() / self.num_experts
                deviation = load_sum - fair_share
                if self.route_bias_mode == "proportional":
                    step = (deviation / fair_share.clamp_min(1.0)).clamp(-1.0, 1.0)
                else:
                    step = deviation.sign()
                bias.sub_(step * self.route_bias_rate)
        load = self._pending_load
        tokens = self._pending_tokens
        if load is not None:
            load.zero_()
        if tokens is not None:
            tokens.zero_()
        return moved

    def update_route_bias(
        self,
        *,
        reducer: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> bool:
        r"""
        Shifts this layer's router bias opposite to the measured load since the last
        call.

        Returns whether the bias was shifted. The correction is the sign of each
        expert's deviation from an even share, so an overloaded expert is lowered
        and an idle expert raised by the same step, regardless of how large the
        deviation is: this is a step per optimizer step, not a least-squares fit,
        and a proportional term would let an overheated expert overshoot and then
        oscillate.

        ``reducer`` accumulates counts across ranks, so every rank shifts its own bias
        from the same global load; without it each rank corrects only for the tokens
        it routed.
        """

        state = self.pending_route_state()
        if state is None:
            return False
        load_sum = state[0].to(dtype=torch.float32)
        token_count = state[1].to(dtype=torch.float32)
        if reducer is not None:
            load_sum = reducer(load_sum)
            token_count = reducer(token_count)
        return self.apply_route_bias(load_sum, token_count)

    def _record_route_load(
        self,
        load: torch.Tensor,
        token_count: torch.Tensor,
    ) -> None:
        r"""Accumulates expert assignments that the bias update will read."""

        if (
            is_checkpoint_recomputing()
            or self.route_bias is None
            or self._pending_load is None
            or self._pending_tokens is None
        ):
            return
        self._pending_load.add_(load.to(device=self._pending_load.device, dtype=torch.float32))
        self._pending_tokens.add_(
            token_count.to(device=self._pending_tokens.device, dtype=torch.float32)
        )

    def _load_and_importance(
        self,
        probabilities: torch.Tensor,
        attention_mask: torch.Tensor | None,
        token_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        r"""Routing volume per expert and the valid-token mask, without any host sync."""

        valid = self._valid_token_rows(attention_mask, token_count)
        if valid is not None:
            if valid.device != probabilities.device:
                valid = valid.to(device=probabilities.device)
            importance = torch.where(
                valid.unsqueeze(-1),
                probabilities,
                torch.zeros((), dtype=probabilities.dtype, device=probabilities.device),
            ).sum(dim=0)
            valid_count = valid.sum()
        else:
            importance = probabilities.sum(dim=0)
            valid_count = probabilities.new_tensor(float(token_count))
        return importance, valid, valid_count

    def _update_router_metrics(
        self,
        importance: torch.Tensor,
        valid: torch.Tensor | None,
        valid_count: torch.Tensor,
        selected: torch.Tensor,
        probabilities: torch.Tensor,
        want_scalars: bool,
        assignments_per_token: torch.Tensor,
    ) -> None:
        r"""
        Tracks router load balance without syncing to device.

        ``selected`` is the flattened assignment with padding rows, if any, placed in a
        scratch slot, so every reduction stays on device and the only thing copied
        to host is the optional telemetry pair requested through
        ``collect_router_stats``.

        ``assignments_per_token`` is each token's number of real assignments. The
        estimate derived from it below is ``total assignments / valid token count``,
        exactly the quantity the Switch formula's denominator divides by.
        """

        if not self.training and not want_scalars:
            return
        load = torch.zeros(self.num_experts + 1, dtype=torch.float32, device=probabilities.device)
        counts = torch.bincount(selected.to(dtype=torch.int64), minlength=self.num_experts + 1)
        if counts.numel() > self.num_experts + 1:
            raise ValueError("selected expert id is out of range")
        load.copy_(counts.to(dtype=torch.float32))
        denominator = valid_count.to(dtype=torch.float32).clamp_min(1.0)
        count = assignments_per_token.to(device=probabilities.device, dtype=torch.float32)
        divisor = (count.sum() / denominator).clamp_min(1.0)
        balance = self.num_experts * torch.sum(
            (importance / denominator) * (load[: self.num_experts] / (denominator * divisor))
        )
        if self.training:
            object.__setattr__(self, "last_load_balance_tensor", balance)
        self._record_route_load(load[: self.num_experts], valid_count)
        repulsion = self.prototype_repulsion() if self.training else None
        if not want_scalars:
            self._publish_router_telemetry(repulsion=repulsion)
            return
        entropy = 0.0
        with torch.no_grad():
            balance_scalar = float(balance.detach())
            rows = probabilities if valid is None else probabilities[valid]
            if rows.shape[0] > 0:
                log_probabilities = torch.log(rows.clamp_min(1e-9))
                entropy = float(-(rows * log_probabilities).sum(dim=-1).mean())
        self._publish_router_telemetry(repulsion=repulsion, loss=balance_scalar, entropy=entropy)

    def _topk_selection(
        self,
        top_indices: torch.Tensor,
        valid: torch.Tensor | None,
    ) -> torch.Tensor:
        r"""Top-k flattened assignment with padding rows placed in a scratch slot."""

        flat_top = top_indices.reshape(-1)
        if valid is None:
            return flat_top
        assignment_valid = valid.unsqueeze(-1).expand_as(top_indices).reshape(-1)
        return torch.where(
            assignment_valid,
            flat_top,
            torch.full_like(flat_top, self.num_experts),
        )

    def _assignments_per_token(
        self,
        selected: torch.Tensor,
        token_ids: torch.Tensor,
        token_count: int,
    ) -> torch.Tensor:
        r"""
        Number of assignments each token receives, as real rows per token.

        The load-balancing term is multiplied by the number of assignments, the quantity
        that top-k policies define but capacity routing derives per token from its
        own assignment rows. ``selected`` is the flattened assignment indexed by
        ``token_ids``, in top-k order (token-major) or capacity order
        (expert-major). The top-k path puts padding rows in a scratch slot, so a
        padding-dropped token contributes only its scratch entry; the capacity path
        filters padding before routing, so every row there is real. The mean of the
        returned counts is the estimate the Switch formula expects: the average
        real (token, expert) pair per token, i.e. ``top_k`` with top-k policies and
        ``num_experts * capacity / token_count`` with capacity routing.

        The function returns a *count*, not a ratio of a token's real rows. It returns
        ``counts / covered`` as the mean, valid-token-weighted, so for a partially
        padded batch it collapses to the ``clamp_min(1.0)`` floor and inflates the
        reported balance by ``top_k`` times.
        """

        real = (selected < self.num_experts).to(dtype=torch.float32)
        counts = torch.zeros(token_count, dtype=torch.float32, device=selected.device)
        counts.scatter_add_(0, token_ids, real)
        return counts

    @staticmethod
    def _valid_token_rows(
        attention_mask: torch.Tensor | None,
        token_count: int,
    ) -> torch.Tensor | None:
        r"""
        Per-token validity of the flattened batch, or ``None``.

        The mask convention is the one the attention layers used: nonzero means a real
        token. A per-token mask (``[tokens]`` or ``[batch, sequence]``) is read
        directly; a full ``[batch, heads, queries, keys]`` mask is read on the
        diagonal, i.e. the query's own token. If the shape is unrecognized, return
        ``None`` so routing runs over all rows as before, rather than guessing a
        layout.
        """

        if attention_mask is None:
            return None
        validity = attention_mask != 0
        if validity.dim() in (1, 2) and validity.numel() == token_count:
            return validity.reshape(-1)
        if validity.dim() == 4:
            diagonal = torch.diagonal(validity, dim1=-2, dim2=-1)
            rows = diagonal.reshape(diagonal.size(0), -1, diagonal.size(-1))
            valid = rows.all(dim=1).reshape(-1)
            if valid.numel() == token_count:
                return valid
        return None
