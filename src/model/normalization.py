r"""Normalization layers."""

from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.dtype == torch.float32 and self.weight.dtype == torch.float32:
            return nn.functional.rms_norm(hidden_states, self.weight.shape, self.weight, self.eps)
        input_dtype = hidden_states.dtype
        values = hidden_states.float()
        variance = values.pow(2).mean(dim=-1, keepdim=True)
        normalized = values * torch.rsqrt(variance + self.eps)
        return (self.weight.float() * normalized).to(dtype=input_dtype)


class RMSNormOffset(RMSNorm):
    r"""
    RMSNorm whose gain is stored as an offset around 1: the true scale is ``1 + w``.

    Gemma stores its norm this way. Do not fold ``1 + w`` into a bf16 tensor when
    porting, because the rounding around 1.0 destroys information in the weight itself.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__(hidden_size, eps=eps)
        nn.init.zeros_(self.weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.dtype == torch.float32 and self.weight.dtype == torch.float32:
            weight = 1.0 + self.weight
            return nn.functional.rms_norm(hidden_states, weight.shape, weight, self.eps)
        input_dtype = hidden_states.dtype
        values = hidden_states.float()
        variance = (values * values).mean(dim=-1, keepdim=True)
        normalized = values * torch.rsqrt(variance + self.eps)
        weight = 1.0 + self.weight.float()
        return (weight * normalized).to(dtype=input_dtype)


class ShiftRMSNorm(RMSNorm):
    r"""
    nexus residual-stream normalization block: ``weight * (x - mean(x)) / rms(x)``.

    The two published normalization blocks sit on either side of this one and neither
    is it. ``LayerNorm`` removes the per-token mean and divides by the *centered*
    standard deviation, so a channel with a large mean but almost no variance gets
    unboundedly amplified. ``RMSNorm`` divides by the uncentered root mean square,
    keeping a large-magnitude anchor but preserving a constant per-channel offset:
    adding a constant to a channel shifts its RMS while not its direction, so a
    sub-layer that needs a bias to pass through the residual stream has to spend all
    of the normalization's scale to cancel it.

    Dropping the mean and scaling by uncentered RMS preserves both properties: the
    sub-layer is invariant to translation along the constant direction, and a channel
    with a large mean is not amplified by its own deviation.

    Inherits ``RMSNorm`` so that ``isinstance(module, RMSNorm)`` checks still match,
    and keeps the same parameter name so a checkpoint written by either normalization
    class loads without changing keys.
    """

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        values = hidden_states if hidden_states.dtype == torch.float32 else hidden_states.float()
        mean = values.mean(dim=-1, keepdim=True)
        centered = values - mean
        power = (values * values).mean(dim=-1, keepdim=True)
        normalized = centered * torch.rsqrt(power + self.eps)
        weight: torch.Tensor = self.weight
        if weight.dtype != normalized.dtype:
            weight = weight.to(dtype=normalized.dtype)
        output = normalized * weight
        return output if output.dtype == input_dtype else output.to(dtype=input_dtype)


def residual_norm(style: str, hidden_size: int, eps: float, *, offset: bool = False) -> RMSNorm:
    r"""
    Residual-stream normalization block per model profile.

    ``offset=True`` only means something for ``"plain"``: that is the form Gemma
    stores as ``1 + w``. ``"layer"`` is a bias-free :class:`LayerNorm` -- the form
    Cohere2 stacks use.
    """
    if offset and style != "plain":
        raise ValueError("norm_offset is only defined for norm_style 'plain'")
    if style == "shift":
        return ShiftRMSNorm(hidden_size, eps=eps)
    if style == "plain":
        return RMSNormOffset(hidden_size, eps=eps) if offset else RMSNorm(hidden_size, eps=eps)
    if style == "layer":
        return LayerNorm(hidden_size, eps=eps)
    raise ValueError(f"unsupported norm_style: {style}")


def rms_norm_module(hidden_size: int, eps: float, *, offset: bool = False) -> RMSNorm:
    r"""Plain RMSNorm (or the Gemma offset form), independent of the residual profile."""
    return RMSNormOffset(hidden_size, eps=eps) if offset else RMSNorm(hidden_size, eps=eps)


class LayerNorm(RMSNorm):
    r"""
    Bias-free LayerNorm: ``weight * (x - mean) / sqrt(var + eps)``.

    No bias because the source checkpoint has no such tensor, and inherits
    ``RMSNorm`` to keep a single weight like every other normalizer here.
    """

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        if input_dtype == torch.float32 and self.weight.dtype == torch.float32:
            return nn.functional.layer_norm(
                hidden_states, self.weight.shape, self.weight, None, self.eps
            )
        values = hidden_states.float()
        weight = self.weight.float()
        return nn.functional.layer_norm(values, weight.shape, weight, None, self.eps).to(
            dtype=input_dtype
        )
