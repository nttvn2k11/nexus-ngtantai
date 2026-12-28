r"""Forward computation and expert dispatch for MoEMLP."""

from __future__ import annotations

from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from model.moe.moe_common import (
    _STACKED_MAX_ASSIGNMENTS,
    _STACKED_MAX_BYTES,
    _STACKED_MAX_SELECTED_BYTES,
)
from model.moe.moe_expert import Expert, _expert_ranges
from model.moe.moe_state import _MoEState
from model.utils import autocast_dtype


class _MoEDispatchMixin(_MoEState):
    @staticmethod
    def _compute_dtype(expert: nn.Module, fallback: torch.dtype) -> torch.dtype:
        r"""
        The dtype the expert projections run in.

        Autocast overrides the parameter dtype. Under AMP, the parameters stay fp32
        while the surrounding graph runs in fp16, so following the parameter dtype
        would push the expert inputs to fp32 only to have autocast cast them back
        down for the GEMM -- once per expert per microbatch. Outside of a training
        step autocast is off and the parameter dtype is still the correct answer,
        which is what inference relies on.

        Autocast state is read for the expert's own device: a region opened for a
        different device says nothing about this one.
        """

        first_parameter = next(expert.parameters(), None)
        parameter_dtype = fallback if first_parameter is None else first_parameter.dtype
        device_type = None if first_parameter is None else first_parameter.device.type
        return autocast_dtype(parameter_dtype, device_type)

    def _shared_contribution(
        self,
        shared: Expert,
        hidden_states: torch.Tensor,
        gate_value: torch.Tensor | None,
        output: torch.Tensor,
    ) -> torch.Tensor:
        compute_dtype = self._compute_dtype(shared, hidden_states.dtype)
        shared_output = shared(hidden_states.to(compute_dtype)).to(output.dtype)
        if gate_value is None:
            return shared_output
        return shared_output * gate_value.to(output.dtype)

    def _gated_shared_contribution(
        self,
        shared: Expert,
        hidden_states: torch.Tensor,
        gate_value: torch.Tensor,
        threshold: float,
        output: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Shared expert contribution, running the shared FFN only for tokens above the
        threshold.

        At inference a low gate (< threshold) means the token does not need the shared
        path: skipping the shared FFN saves exactly that compute. Tokens above the
        threshold are gathered, run through the shared FFN once, then scattered
        back to their exact positions. If every token is above the threshold, fall
        back to the dense path to avoid gather/scatter cost.
        """

        flat_hidden = hidden_states.reshape(-1, hidden_states.size(-1))
        flat_gate = gate_value.reshape(-1)
        active = (flat_gate >= threshold).nonzero(as_tuple=False).squeeze(-1)
        if active.numel() == 0:
            return torch.zeros_like(output)
        if active.numel() == flat_gate.numel():
            return self._shared_contribution(shared, hidden_states, gate_value, output)
        shared_dtype = self._compute_dtype(shared, hidden_states.dtype)
        selected = flat_hidden.index_select(0, active).to(shared_dtype)
        shared_out = shared(selected).to(output.dtype)
        gated = shared_out * flat_gate.index_select(0, active).unsqueeze(-1).to(output.dtype)
        result = torch.zeros_like(flat_hidden, dtype=output.dtype)
        result.index_copy_(0, active, gated)
        return result.reshape(output.shape)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        is_prefill: bool | None = None,
        attention_mask: torch.Tensor | None = None,
        output_router_logits: bool | None = None,
    ) -> torch.Tensor:
        r"""The routed experts, plus the gated shared expert."""

        output = self._routed_output(
            hidden_states,
            is_prefill=is_prefill,
            attention_mask=attention_mask,
            output_router_logits=output_router_logits,
        )
        shared = self.shared_expert
        if shared is None:
            return output
        gate = self.shared_gate
        if gate is None:
            return output + self._shared_contribution(shared, hidden_states, None, output)
        compute_dtype = self._compute_dtype(gate, hidden_states.dtype)
        gate_value = torch.sigmoid(gate(hidden_states.to(compute_dtype)))
        threshold = self.shared_expert_skip_threshold
        if threshold is not None and not self.training and not torch.is_grad_enabled():
            contribution = self._gated_shared_contribution(
                shared,
                hidden_states,
                gate_value,
                threshold,
                output,
            )
        else:
            contribution = self._shared_contribution(shared, hidden_states, gate_value, output)
        return output + contribution

    def _dense_equivalent_forward(
        self,
        tokens: torch.Tensor,
        probabilities: torch.Tensor,
    ) -> torch.Tensor | None:
        r"""
        Evaluates every expert as a single dense SwiGLU (inference only).

        When ``top_k == num_experts``, each token passes through every expert and
        ``probabilities`` are weights in exactly the expert order. Merging the
        projections along the intermediate dimension yields one dense SwiGLU:

            y_t = sum_e p_{t,e} * down_e(act(gate_e x_t) * up_e x_t)
                = down_all( (p_t * act(gate_all x_t)) * up_all x_t )

        Returns ``None`` if any expert is not ``nn.Linear`` (quantized), if experts
        use different activations, or if there is a bias -- in which case the
        caller falls back to the per-expert path, which remains correct.
        """

        experts = [cast(Expert, expert) for expert in self.experts]
        if not self._uniform_activation():
            return None
        linears: list[tuple[nn.Linear, nn.Linear, nn.Linear]] = []
        for expert in experts:
            if not (
                isinstance(expert.gate_proj, nn.Linear)
                and isinstance(expert.up_proj, nn.Linear)
                and isinstance(expert.down_proj, nn.Linear)
            ):
                return None
            gate = cast(nn.Linear, expert.gate_proj)
            up = cast(nn.Linear, expert.up_proj)
            down = cast(nn.Linear, expert.down_proj)
            if gate.bias is not None or up.bias is not None or down.bias is not None:
                return None
            linears.append((gate, up, down))

        compute_dtype = self._compute_dtype(experts[0], tokens.dtype)
        hidden = tokens.to(compute_dtype)
        flat_weights = tuple(
            weight for gate, up, down in linears for weight in (gate.weight, up.weight, down.weight)
        )
        total_bytes = sum(weight.numel() * weight.element_size() for weight in flat_weights)
        cached: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if not torch.is_grad_enabled() and total_bytes <= _STACKED_MAX_BYTES:
            key = tuple(
                (id(weight), weight.data_ptr(), weight._version, weight.dtype, weight.device)
                for weight in flat_weights
            )
            if self._dense_equivalent_cache is not None and self._dense_equivalent_key == key:
                cached = self._dense_equivalent_cache
            else:
                with torch.no_grad():
                    cached = (
                        torch.cat([gate.weight for gate, _, _ in linears], dim=0),
                        torch.cat([up.weight for _, up, _ in linears], dim=0),
                        torch.cat([down.weight for _, _, down in linears], dim=1),
                    )
                self._dense_equivalent_cache = cached
                self._dense_equivalent_key = key
        if cached is None:
            gate_weight = torch.cat([gate.weight for gate, _, _ in linears], dim=0)
            up_weight = torch.cat([up.weight for _, up, _ in linears], dim=0)
            down_weight = torch.cat([down.weight for _, _, down in linears], dim=1)
        else:
            gate_weight, up_weight, down_weight = cached

        gate_out = F.linear(hidden, gate_weight)
        up_out = F.linear(hidden, up_weight)
        activated = experts[0]._activate(gate_out) * up_out
        width = gate_out.size(-1) // self.num_experts
        activated = activated.reshape(tokens.size(0), self.num_experts, width)
        activated = activated * probabilities.to(activated.dtype).unsqueeze(-1)
        activated = activated.reshape(tokens.size(0), self.num_experts * width)
        return F.linear(activated, down_weight).to(tokens.dtype)

    def _routed_output(
        self,
        hidden_states: torch.Tensor,
        *,
        is_prefill: bool | None = None,
        attention_mask: torch.Tensor | None = None,
        output_router_logits: bool | None = None,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape
        object.__setattr__(self, "last_load_balance_tensor", None)
        tokens = hidden_states.reshape(-1, input_shape[-1])
        token_count = tokens.size(0)
        sequence_length = token_count if len(input_shape) < 3 else input_shape[1]
        top_k = self.active_experts(sequence_length, is_prefill=is_prefill)
        if self.route_mode == "expert_choice":
            top_k = self.expert_choice_top_k
        elif self.route_mode == "group_limited":
            top_k = min(top_k, self.num_groups)
        return_router_logits = (
            self.output_router_logits if output_router_logits is None else output_router_logits
        )
        self._publish_router_telemetry()
        want_scalars = self.collect_router_stats or return_router_logits
        collect = self.training or want_scalars
        if self.uses_expert_choice(sequence_length):
            route_tokens = tokens
            active_rows: torch.Tensor | None = None
            valid_rows = self._valid_token_rows(attention_mask, token_count)
            if valid_rows is not None:
                if valid_rows.device != tokens.device:
                    valid_rows = valid_rows.to(device=tokens.device)
                active_rows = valid_rows.nonzero(as_tuple=False).squeeze(-1)
                if active_rows.numel() == 0:
                    self._publish_router_telemetry(
                        repulsion=self.prototype_repulsion() if self.training else None
                    )
                    self.last_router_logits = None
                    return hidden_states * 0
                route_tokens = tokens.index_select(0, active_rows)
            router_logits, probabilities, expert_ids, token_ids, gates, capacity = (
                self._expert_choice_routing(route_tokens, self.training)
            )
            if collect:
                importance, valid, valid_count = self._load_and_importance(
                    probabilities,
                    None,
                    route_tokens.size(0),
                )
                assignments = self._assignments_per_token(
                    expert_ids,
                    token_ids,
                    route_tokens.size(0),
                )
                self._update_router_metrics(
                    importance,
                    valid,
                    valid_count,
                    expert_ids,
                    probabilities,
                    want_scalars,
                    assignments,
                )
            self.last_router_logits = router_logits if return_router_logits else None
            routed = self._dispatch_assignment(
                route_tokens,
                expert_ids,
                token_ids,
                gates,
                route_tokens.shape,
            )
            if active_rows is None:
                return routed.reshape(input_shape)
            output = torch.zeros_like(tokens).index_copy(0, active_rows, routed)
            return output.reshape(input_shape)

        router_logits, probabilities, gates, top_indices = self._routing(
            tokens,
            top_k,
            self.training,
        )
        if self.route_mode == "group_limited":
            top_k *= self.group_size
        self.last_router_logits = router_logits if return_router_logits else None
        if (
            not collect
            and self.dense_equivalent_fast_path
            and self.route_mode == "topk"
            and top_k == self.num_experts
            and token_count >= self.dense_equivalent_min_tokens
        ):
            dense = self._dense_equivalent_forward(tokens, probabilities)
            if dense is not None:
                return dense.reshape(input_shape)
        assignment_tokens: torch.Tensor | None = None
        if collect:
            importance, valid, valid_count = self._load_and_importance(
                probabilities,
                attention_mask,
                token_count,
            )
            selection = self._topk_selection(top_indices, valid)
            assignment_tokens = self._assignment_token_ids(token_count, top_k, tokens.device)
            assignments = self._assignments_per_token(selection, assignment_tokens, token_count)
            self._update_router_metrics(
                importance,
                valid,
                valid_count,
                selection,
                probabilities,
                want_scalars,
                assignments,
            )
        if (
            not self.training
            and not torch.is_grad_enabled()
            and top_k == 1
            and token_count == 1
            and tokens.device.type == "cpu"
        ):
            expert_id = int(top_indices[0, 0])
            expert = self.experts[expert_id]
            compute_dtype = self._compute_dtype(expert, hidden_states.dtype)
            result = expert(tokens.to(compute_dtype)).to(hidden_states.dtype)
            return (result * gates.to(hidden_states.dtype)).reshape(input_shape)

        if (
            not self.training
            and not torch.is_grad_enabled()
            and top_k > 1
            and token_count == 1
            and self.route_mode == "topk"
            and not collect
            and tokens.device.type == "cpu"
        ):
            slots = torch.argsort(top_indices[0], stable=True)
            result = torch.zeros_like(tokens)
            for slot in slots.tolist():
                expert = self.experts[int(top_indices[0, slot])]
                compute_dtype = self._compute_dtype(expert, hidden_states.dtype)
                contribution = expert(tokens.to(compute_dtype)).to(result.dtype)
                result += contribution * gates[0, slot].to(result.dtype)
            return result.reshape(input_shape)

        flat_expert = top_indices.reshape(-1)
        flat_gate = gates.reshape(-1)
        if assignment_tokens is None:
            assignment_tokens = self._assignment_token_ids(token_count, top_k, tokens.device)
        token_ids = assignment_tokens

        assignment_count = token_count * top_k
        if (
            not self.training
            and not torch.is_grad_enabled()
            and tokens.device.type == "cuda"
            and assignment_count <= _STACKED_MAX_ASSIGNMENTS
            and self._stacked_path_allowed(assignment_count)
            and self._uniform_activation()
        ):
            stacked = self._stacked_weights()
            if stacked is not None:
                fused_weight, down_weight = stacked
                selected_fused = fused_weight.index_select(0, flat_expert)
                hidden = tokens.index_select(0, token_ids).to(fused_weight.dtype)
                fused = torch.einsum("ah,aih->ai", hidden, selected_fused)
                width = fused.size(-1) // 2
                activated = (
                    cast(Expert, self.experts[0])._activate(fused[:, :width]) * fused[:, width:]
                )
                selected_down = down_weight.index_select(0, flat_expert)
                result = torch.einsum("ai,ahi->ah", activated, selected_down)
                output = torch.zeros_like(tokens)
                output.index_add_(0, token_ids, (result * flat_gate[:, None]).to(output.dtype))
                return output.reshape(input_shape)

        order = self._stable_assignment_order(flat_expert)
        return self._dispatch_sorted(
            tokens,
            flat_expert[order],
            token_ids[order],
            flat_gate[order],
            input_shape,
            one_assignment_per_token=top_k == 1,
        ).reshape(input_shape)

    def _stable_assignment_order(self, assignments: torch.Tensor) -> torch.Tensor:
        r"""
        Stable order of assignment ids, without a kernel launch for tiny batches.

        Decode steps sort two or a few expert ids per MoE layer; ``argsort`` costs
        more in launch overhead than the comparison it performs. The Python path
        is stable exactly like ``torch.argsort(..., stable=True)`` and is limited
        to CPU tensors with at most eight assignments so a device sync never
        replaces the sort it avoids.
        """

        if assignments.device.type == "cpu" and assignments.numel() <= 8:
            values = assignments.tolist()
            return torch.tensor(
                sorted(range(len(values)), key=values.__getitem__),
                dtype=torch.long,
                device=assignments.device,
            )
        return torch.argsort(assignments, stable=True)

    def _dispatch_assignment(
        self,
        tokens: torch.Tensor,
        expert_ids: torch.Tensor,
        token_ids: torch.Tensor,
        gates: torch.Tensor,
        input_shape: torch.Size,
    ) -> torch.Tensor:
        r"""Runs the experts on a flattened capacity assignment."""

        order = self._stable_assignment_order(expert_ids)
        return self._dispatch_sorted(
            tokens,
            expert_ids[order],
            token_ids[order],
            gates[order],
            input_shape,
        )

    def _dispatch_sorted(
        self,
        tokens: torch.Tensor,
        sorted_expert: torch.Tensor,
        sorted_token: torch.Tensor,
        sorted_gate: torch.Tensor,
        input_shape: torch.Size,
        *,
        one_assignment_per_token: bool = False,
    ) -> torch.Tensor:
        r"""
        Evaluates the experts on an assignment sorted by expert id.

        ``one_assignment_per_token`` says that no token is routed twice, as a single
        top-1 routing produces. In that case the output is overwritten rather than
        accumulated, and the write operation is far cheaper than the accumulation
        it replaces.
        """

        del input_shape
        stacked = None
        if not self.training and not torch.is_grad_enabled() and self._stacked_path_allowed(1):
            with torch.no_grad():
                stacked = self._stacked_weights()
        if stacked is not None:
            fused_weight, down_weight = stacked
            boundaries, expert_ids = self._expert_boundaries(sorted_expert)
            output = torch.zeros_like(tokens)
            for start, end, expert_id in _expert_ranges(boundaries, expert_ids):
                rows = sorted_token[start:end]
                hidden = tokens.index_select(0, rows).to(fused_weight.dtype)
                fused = F.linear(hidden, fused_weight[expert_id])
                width = fused.size(-1) // 2
                expert = cast(Expert, self.experts[expert_id])
                activated = expert._activate(fused[..., :width]) * fused[..., width:]
                result = F.linear(activated, down_weight[expert_id])
                self._accumulate(
                    output,
                    rows,
                    (result * sorted_gate[start:end, None]).to(output.dtype),
                    one_assignment_per_token,
                )
            return output

        output = torch.zeros_like(tokens)
        boundaries, _ = self._expert_boundaries(sorted_expert)
        for expert_index, raw_expert in enumerate(self.experts):
            expert = cast(Expert, raw_expert)
            start = boundaries[expert_index]
            end = boundaries[expert_index + 1]
            if end <= start:
                continue
            rows = sorted_token[start:end]
            compute_dtype = self._compute_dtype(expert, tokens.dtype)
            selected = tokens.index_select(0, rows).to(compute_dtype)
            gate_out, up_out = expert._gate_up(selected)
            result = expert.down_proj(expert._activate(gate_out) * up_out)
            self._accumulate(
                output,
                rows,
                (result * sorted_gate[start:end, None]).to(output.dtype),
                one_assignment_per_token,
            )
        return output

    @staticmethod
    def _accumulate(
        output: torch.Tensor,
        rows: torch.Tensor,
        values: torch.Tensor,
        one_assignment_per_token: bool,
    ) -> None:
        r"""
        Adds the result of a group of experts into the routed output.

        A token routed only once is overwritten rather than accumulated, and the write
        is far cheaper: the accumulation follows a sequential path with such a
        small tensor, and it is paid for once per group of experts.
        """

        if one_assignment_per_token:
            output.index_copy_(0, rows, values)
        else:
            output.index_add_(0, rows, values)

    def _assignment_token_ids(
        self,
        token_count: int,
        top_k: int,
        device: torch.device,
    ) -> torch.Tensor:
        r"""
        The token each ``(token, slot)`` assignment belongs to.

        Routing produces ``top_k`` assignments per token, laid out token-major, so the
        vector is the token index repeated ``top_k`` times. It is a pure function of
        three arguments and callers only read it, so a per-class small cache
        replaces one allocation and a ``repeat_interleave`` kernel per MoE layer per
        decode step.
        """

        key = (token_count, top_k, device)
        cached = self._assignment_token_cache.get(key)
        if cached is None:
            if len(self._assignment_token_cache) >= 8:
                self._assignment_token_cache.clear()
            cached = torch.arange(token_count, device=device).repeat_interleave(top_k)
            self._assignment_token_cache[key] = cached
        return cached

    def _expert_boundaries(self, sorted_expert: torch.Tensor) -> tuple[list[int], list[int]]:
        r"""
        Expert boundaries on host for a sorted assignment, and the ids present.

        ``boundaries[e]`` is the first row expert ``e`` owns and ``boundaries[e + 1]``
        is the first row of the next expert, so the boundaries state which expert
        owns a row: expert ``e`` is present exactly when
        ``boundaries[e + 1] > boundaries[e]``. Reading the present ids from there
        keeps the call to a single device-to-host transfer -- a decode step drains
        the queue once per transfer, and dispatch runs once per MoE layer per step.
        """

        device = sorted_expert.device
        if sorted_expert.numel() <= 64:
            # Small assignment lists are dominated by launch overhead; counting
            # them on the host avoids a searchsorted kernel per MoE layer.
            counts = [0] * self.num_experts
            for expert_id in sorted_expert.tolist():
                counts[expert_id] += 1
            boundaries: list[int] = []
            total = 0
            for count in counts:
                boundaries.append(total)
                total += count
            boundaries.append(total)
            expert_ids = [index for index, count in enumerate(counts) if count]
            return boundaries, expert_ids
        probe_key = (self.num_experts, device)
        probes = self._expert_probe_cache.get(probe_key)
        if probes is None:
            probes = torch.arange(self.num_experts + 1, device=device)
            self._expert_probe_cache[probe_key] = probes
        boundaries = torch.searchsorted(sorted_expert, probes).tolist()
        expert_ids = [
            index for index in range(self.num_experts) if boundaries[index + 1] > boundaries[index]
        ]
        return boundaries, expert_ids

    def _stacked_path_allowed(self, assignment_count: int) -> bool:
        r"""
        Whether the batched inference path can gather each of these assignments.

        The byte bounds are exactly what this path actually allocates: each assignment
        gathers the merged ``[gate; up]`` projection and the ``down`` of one expert,
        so the gathered stack is ``assignment_count`` expert weights and the
        per-expert bound must be the largest expert, not any expert.
        """

        first_member = self.experts[0].gate_proj
        if not isinstance(first_member, nn.Linear):
            return False
        first_weight = first_member.weight
        key = (first_weight.device, first_weight.dtype)
        cached = self._stacked_size_cache
        if cached is None or cached[0] != key:
            total_bytes = 0
            max_expert_bytes = 0
            experts = [cast(Expert, expert) for expert in self.experts]
            supported = all(
                isinstance(member, nn.Linear) and member.bias is None
                for expert in experts
                for member in (expert.gate_proj, expert.up_proj, expert.down_proj)
            )
            if not supported:
                self._stacked_size_cache = (key, -1, -1)
                return False
            for expert in experts:
                projections = (
                    cast(nn.Linear, expert.gate_proj),
                    cast(nn.Linear, expert.up_proj),
                    cast(nn.Linear, expert.down_proj),
                )
                expert_bytes = sum(
                    member.weight.numel() * member.weight.element_size() for member in projections
                )
                total_bytes += expert_bytes
                max_expert_bytes = max(max_expert_bytes, expert_bytes)
            self._stacked_size_cache = (key, total_bytes, max_expert_bytes)
            cached = self._stacked_size_cache
        if cached[1] < 0:
            return False
        return (
            cached[1] <= _STACKED_MAX_BYTES
            and assignment_count * cached[2] <= _STACKED_MAX_SELECTED_BYTES
        )

    def _stacked_weights(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        r"""
        Caches merged [gate; up] stacks and down for the batched inference path.

        Built lazily from version counters, so optimizer updates and quantized
        projections (members that are not ``nn.Linear``) automatically fall back to
        the per-expert path. The key also carries the identity of each weight, so a
        ``load_state_dict`` installing new Parameters rebuilds the stacks instead of
        serving the merged copy of tensors that were replaced.
        """

        experts = [cast(Expert, expert) for expert in self.experts]
        if not all(
            isinstance(member, nn.Linear) and member.bias is None
            for expert in experts
            for member in (expert.gate_proj, expert.up_proj, expert.down_proj)
        ):
            return None
        linear_experts = [
            (
                cast(nn.Linear, expert.gate_proj),
                cast(nn.Linear, expert.up_proj),
                cast(nn.Linear, expert.down_proj),
            )
            for expert in experts
        ]
        key = (
            tuple(id(gate.weight) for gate, _, _ in linear_experts)
            + tuple(gate.weight.data_ptr() for gate, _, _ in linear_experts)
            + tuple(id(up.weight) for _, up, _ in linear_experts)
            + tuple(up.weight.data_ptr() for _, up, _ in linear_experts)
            + tuple(id(down.weight) for _, _, down in linear_experts)
            + tuple(down.weight.data_ptr() for _, _, down in linear_experts)
            + tuple(gate.weight._version for gate, _, _ in linear_experts)
            + tuple(up.weight._version for _, up, _ in linear_experts)
            + tuple(down.weight._version for _, _, down in linear_experts)
            + tuple(gate.weight.device for gate, _, _ in linear_experts)
            + tuple(gate.weight.dtype for gate, _, _ in linear_experts)
        )
        if self._stacked_key != key or self._stacked_cache is None:
            with torch.no_grad():
                self._stacked_cache = (
                    torch.stack(
                        [
                            torch.cat((gate.weight, up.weight), dim=0)
                            for gate, up, _ in linear_experts
                        ]
                    ),
                    torch.stack([down.weight for _, _, down in linear_experts]),
                )
            self._stacked_key = key
        return self._stacked_cache
