"""Per-head output gate.

nexus-Next scales each attention head by its own gate before the output
projection, so attention logits do not grow large enough to saturate softmax in
deep mixture-of-experts stacks.
"""

from __future__ import annotations

import torch
from torch import nn

GATE_ACTIVATIONS = ("sigmoid", "silu", "softplus")


def activate_gate(value: torch.Tensor, name: str) -> torch.Tensor:
    """Map a raw gate projection to its multiplicative activation.

    ``sigmoid`` is the reference gate: it is bounded in ``(0, 1)``, so a gate can
    only attenuate a head. ``softplus`` is always positive but unbounded, while
    ``silu`` allows a head to be amplified beyond its attention value.
    """

    if name == "sigmoid":
        return torch.sigmoid(value)
    if name == "softplus":
        return nn.functional.softplus(value)
    if name == "silu":
        return nn.functional.silu(value)
    raise ValueError(f"unsupported gate activation: {name}")


class OutputGate(nn.Module):
    """Per-head zero-initialized gate applied to attended values.

    Weight and bias are raw parameters rather than ``nn.Linear`` so that
    ``Module.apply`` never touches them: ``nexusForCausalLM._initialize_weights``
    initializes every ``nn.Linear`` with the configured scale, which would
    destroy the zero starting point this module relies on. This is similar to how
    ``TokenEmbedding`` keeps its own raw parameters.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dimension: int,
        activation: str = "sigmoid",
    ) -> None:
        super().__init__()
        if activation not in GATE_ACTIVATIONS:
            raise ValueError(f"unsupported gate activation: {activation}")
        for name, value in (
            ("hidden_size", hidden_size),
            ("num_heads", num_heads),
            ("head_dimension", head_dimension),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"OutputGate {name} must be a positive integer")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dimension = head_dimension
        self.activation = activation
        self.output_width = num_heads * head_dimension
        self.weight = nn.Parameter(torch.empty(self.output_width, hidden_size))
        self.bias = nn.Parameter(torch.empty(self.output_width))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Set every gate equal to its activation value at 0.

        For the reference ``sigmoid`` this is ``0.5``, so an on gate halves the
        attention output before training shifts it. The gate is a pretraining
        feature: turning it on trained weights without it will change the
        residual stream ratio.
        """

        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return per-head gates of shape ``[batch, sequence, heads, head_dim]``."""

        projected = nn.functional.linear(hidden_states, self.weight, self.bias)
        batch_size, sequence_length, _ = projected.shape
        gates = projected.view(batch_size, sequence_length, self.num_heads, self.head_dimension)
        return activate_gate(gates, self.activation).to(dtype=gates.dtype)


class ResidualScale(nn.Module):
    """Per-channel gain on a residual branch, initialized exactly to one.

    Using ``1 + scale`` with ``scale`` initialized to 0, the block starts as a
    pure residual formula and only learns to reweight a branch if doing so
    reduces loss. A ``sigmoid`` gate is bounded above by one unless its bias is
    pushed positive, and that attenuates the branch at initialization, turning
    the gate into a fixed decaying factor in the first training steps.

    The gain is intentionally unbounded: a branch that needs amplification must
    be able to ask for more than one, and the optimizer decides whether it does.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("ResidualScale hidden_size must be a positive integer")
        self.hidden_size = hidden_size
        self.scale = nn.Parameter(torch.zeros(hidden_size))
        self._gain_cache: tuple[tuple[object, ...], torch.Tensor] | None = None

    @torch.no_grad()
    def reset_parameters(self) -> None:
        nn.init.zeros_(self.scale)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        scale = self.scale
        if not torch.is_inference_mode_enabled():
            gain = 1.0 + scale
            if gain.dtype != hidden_states.dtype:
                gain = gain.to(dtype=hidden_states.dtype)
            return hidden_states * gain
        key = (
            id(scale),
            scale.data_ptr(),
            scale._version,
            scale.dtype,
            scale.device,
            hidden_states.dtype,
        )
        cached = self._gain_cache
        if cached is None or cached[0] != key:
            gain = 1.0 + scale.to(dtype=hidden_states.dtype)
            self._gain_cache = (key, gain)
        else:
            gain = cached[1]
        return hidden_states * gain
