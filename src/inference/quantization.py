"""Weight quantization for inference: linear INT4/INT8 and cache dequantization.

These classes replace ``nn.Linear`` in the model after the engine loads a checkpoint
and keep dequantized weights between forward passes so decoding does not repeat.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn


class _CachedDequantMixin:
    """Caches dequantized weights instead of rebuilding every forward pass."""

    _dequant_cache: torch.Tensor | None = None
    _dequant_cache_key: tuple[object, ...] | None = None
    dequant_cache_enabled: bool = True

    def _packed_identity(self) -> tuple[int, ...]:
        raise NotImplementedError

    def _weight_for(self, reference: torch.Tensor) -> torch.Tensor:
        if not self.dequant_cache_enabled:
            return self._dequantize().to(device=reference.device, dtype=reference.dtype)
        key = (*self._packed_identity(), reference.device, reference.dtype)
        if self._dequant_cache is None or self._dequant_cache_key != key:
            self._dequant_cache = self._dequantize().to(
                device=reference.device,
                dtype=reference.dtype,
            )
            self._dequant_cache_key = key
        return self._dequant_cache

    def clear_cache(self) -> None:
        self._dequant_cache = None
        self._dequant_cache_key = None

    def _dequantize(self) -> torch.Tensor:
        raise NotImplementedError


class Int4Linear(_CachedDequantMixin, nn.Module):
    """INT4 Linear, weight-quantized, per-output-channel scales."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        weight = linear.weight.detach().float()
        scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 7.0
        quantized = torch.round(weight / scale).clamp(-8, 7).to(torch.int8)
        self.register_buffer("packed", self._pack(quantized), persistent=True)
        self.register_buffer("scales", scale, persistent=True)
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self._source_dtype = linear.weight.dtype
        self._dequant_cache = None
        self._dequant_cache_key = None
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    @staticmethod
    def _pack(values: torch.Tensor) -> torch.Tensor:
        if values.size(1) % 2 != 0:
            values = torch.nn.functional.pad(values, (0, 1))
        low = values[:, 0::2].to(torch.int16) & 0xF
        high = (values[:, 1::2].to(torch.int16) & 0xF) << 4
        return (low | high).to(torch.uint8)

    def _dequantize(self) -> torch.Tensor:
        packed = cast(torch.Tensor, self.packed)
        scales = cast(torch.Tensor, self.scales)
        values = packed.to(torch.int16)
        low = (values & 0xF).to(torch.int8)
        high = ((values >> 4) & 0xF).to(torch.int8)
        low = torch.where(low > 7, low - 16, low)
        high = torch.where(high > 7, high - 16, high)
        interleaved = torch.stack((low, high), dim=-1).reshape(self.out_features, -1)
        interleaved = interleaved[:, : self.in_features]
        return interleaved.float() * scales

    def _packed_identity(self) -> tuple[int, ...]:
        packed = cast(torch.Tensor, self.packed)
        scales = cast(torch.Tensor, self.scales)
        return (packed.data_ptr(), scales.data_ptr(), packed._version, scales._version)

    @property
    def weight(self) -> torch.Tensor:
        return self._dequantize().to(self._source_dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bias = (
            None
            if self.bias is None
            else self.bias.to(device=hidden_states.device, dtype=hidden_states.dtype)
        )
        return nn.functional.linear(hidden_states, self._weight_for(hidden_states), bias)


def _replace_linear(module: nn.Module, *, mode: str) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            if mode == "int4":
                setattr(module, name, Int4Linear(child))
            elif mode == "int8":
                setattr(module, name, Int8WeightLinear(child))
        else:
            _replace_linear(child, mode=mode)


def clear_quantization_caches(module: nn.Module) -> int:
    cleared = 0
    for child in module.modules():
        if isinstance(child, _CachedDequantMixin):
            child.clear_cache()
            cleared += 1
    return cleared


class Int8WeightLinear(_CachedDequantMixin, nn.Module):
    r"""INT8 Linear, weight-quantized, with per-output-channel scaling."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        weight = linear.weight.detach().float()
        scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        self.register_buffer(
            "quantized",
            torch.round(weight / scale).clamp(-127, 127).to(torch.int8),
            persistent=True,
        )
        self.register_buffer("scales", scale, persistent=True)
        self._source_dtype = linear.weight.dtype
        self._dequant_cache = None
        self._dequant_cache_key = None
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    def _dequantize(self) -> torch.Tensor:
        quantized = cast(torch.Tensor, self.quantized)
        scales = cast(torch.Tensor, self.scales)
        return quantized.float() * scales

    def _packed_identity(self) -> tuple[int, ...]:
        quantized = cast(torch.Tensor, self.quantized)
        scales = cast(torch.Tensor, self.scales)
        return (quantized.data_ptr(), scales.data_ptr(), quantized._version, scales._version)

    @property
    def weight(self) -> torch.Tensor:
        return self._dequantize().to(self._source_dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bias = (
            None
            if self.bias is None
            else self.bias.to(device=hidden_states.device, dtype=hidden_states.dtype)
        )
        return nn.functional.linear(hidden_states, self._weight_for(hidden_states), bias)
