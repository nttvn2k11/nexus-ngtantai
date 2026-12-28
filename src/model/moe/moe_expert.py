r"""SwiGLU experts and helpers that split token assignments for MoE."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

_FUSED_GATE_UP_MAX_BYTES = 16 * 1024 * 1024


def _expert_ranges(boundaries: list[int], expert_ids: Sequence[int]):
    r"""
    Yields (start, end, expert_id) slices of a sorted assignment vector.

    ``boundaries`` and ``expert_ids`` are already host values, so the loop only
    indexes integers instead of forcing one device-to-host sync per expert per
    layer.
    """

    for expert_id in expert_ids:
        start = boundaries[expert_id]
        end = boundaries[expert_id + 1]
        if end > start:
            yield start, end, expert_id


class Expert(nn.Module):
    r"""A SwiGLU expert, kept as explicit linears so experts can be sharded."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        activation: str = "silu",
        bias: bool = False,
    ) -> None:
        super().__init__()
        if activation not in {"silu", "gelu", "gelu_pytorch_tanh", "relu", "swish"}:
            raise ValueError(f"unsupported activation: {activation}")
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)
        self.activation_name = activation
        self._fused_gate_up: tuple[torch.Tensor, torch.Tensor | None] | None = None
        self._fused_key: tuple[Any, ...] | None = None

    def _activate(self, value: torch.Tensor) -> torch.Tensor:
        if self.activation_name == "silu":
            return F.silu(value)
        if self.activation_name == "gelu":
            return F.gelu(value)
        if self.activation_name == "gelu_pytorch_tanh":
            return F.gelu(value, approximate="tanh")
        if self.activation_name == "relu":
            return F.relu(value)
        return F.silu(value)

    def _gate_up(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate = self.gate_proj
        up = self.up_proj
        if not isinstance(gate, nn.Linear) or not isinstance(up, nn.Linear):
            return gate(hidden_states), up(hidden_states)
        key = (
            id(gate.weight),
            gate.weight.data_ptr(),
            id(up.weight),
            up.weight.data_ptr(),
            gate.weight._version,
            up.weight._version,
            -1 if gate.bias is None else gate.bias._version,
            -1 if up.bias is None else up.bias._version,
            gate.weight.shape,
            gate.weight.device,
            gate.weight.dtype,
        )
        bias: torch.Tensor | None
        if torch.is_grad_enabled():
            weight = torch.cat((gate.weight, up.weight), dim=0)
            bias = None if gate.bias is None else torch.cat((gate.bias, up.bias), dim=0)
            fused = F.linear(hidden_states, weight, bias)
            width = fused.size(-1) // 2
            return fused[..., :width], fused[..., width:]
        if 2 * gate.weight.numel() * gate.weight.element_size() > _FUSED_GATE_UP_MAX_BYTES:
            return gate(hidden_states), up(hidden_states)
        if self._fused_gate_up is None or self._fused_key != key:
            weight = torch.cat((gate.weight, up.weight), dim=0)
            bias = None
            if gate.bias is not None:
                bias = torch.cat((gate.bias, up.bias), dim=0)
            self._fused_gate_up = (weight, bias)
            self._fused_key = key
        weight, bias = self._fused_gate_up
        if weight.dtype != hidden_states.dtype:
            return gate(hidden_states), up(hidden_states)
        fused = F.linear(hidden_states, weight, bias)
        width = fused.size(-1) // 2
        return fused[..., :width], fused[..., width:]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_out, up_out = self._gate_up(hidden_states)
        return self.down_proj(self._activate(gate_out) * up_out)
