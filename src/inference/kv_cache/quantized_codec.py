"""Quantization codecs for KV cache.

Provides FP4/FP2 lookup tables, FP8 encoding, and encode/decode mixins.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch

from inference.kv_cache.quantized_ops import _QuantizedOpsMixin

_E2M1_MAGNITUDES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


@lru_cache(maxsize=16)
def _rademacher_signs(dim: int, device: torch.device) -> torch.Tensor:
    """Fixed deterministic Rademacher (+1/-1) diagonal sign vector for randomized Hadamard."""
    gen = torch.Generator(device="cpu").manual_seed(0x5EED_CAFE)
    bits = torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int8)
    signs = torch.where(bits == 1, 1.0, -1.0).to(dtype=torch.float32, device=device)
    return signs


def _walsh_hadamard(x: torch.Tensor) -> torch.Tensor:
    """Apply orthonormal Walsh-Hadamard transform along the last dimension.

    Requires ``x.size(-1)`` to be a power of 2. Because the normalized transform
    is symmetric and orthogonal (``H @ H == I``), calling it twice recovers ``x``.
    """
    dim = x.size(-1)
    if dim <= 1:
        return x
    if dim & (dim - 1) != 0:
        raise ValueError(f"Walsh-Hadamard transform requires power-of-2 head_dim, got {dim}")
    y = x.contiguous().reshape(-1, 1, dim)
    step = 1
    while step < dim:
        y = y.reshape(-1, dim // (2 * step), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
        step *= 2
    return (y.reshape(*x.shape) * (1.0 / math.sqrt(dim))).contiguous()


def _hadamard_rotate(x: torch.Tensor) -> torch.Tensor:
    """Randomized orthonormal Hadamard rotation: ``H @ D @ x``."""
    return _walsh_hadamard(x * _rademacher_signs(x.size(-1), x.device))


def _hadamard_unrotate(x: torch.Tensor) -> torch.Tensor:
    """Inverse randomized Hadamard rotation: ``D @ H @ x``."""
    return _walsh_hadamard(x) * _rademacher_signs(x.size(-1), x.device)


@lru_cache(maxsize=8)
def _fp4_code_lut(device: torch.device) -> torch.Tensor:
    levels = _E2M1_MAGNITUDES.to(device=device)
    return torch.cat((levels, -levels))


@lru_cache(maxsize=8)
def _fp2_code_lut(device: torch.device) -> torch.Tensor:
    return torch.tensor([0.0, 1.0, -0.0, -1.0], dtype=torch.float32, device=device)


def fp8_e4m3_encode(
    values: torch.Tensor,
    scale: torch.Tensor | float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    scale_t = torch.as_tensor(scale, device=values.device, dtype=torch.float32)
    safe = torch.nan_to_num(values.to(torch.float32) / scale_t.float())
    encoded = safe.to(torch.float8_e4m3fn).view(torch.uint8)
    encoded_scale = scale_t.to(torch.float8_e4m3fn).view(torch.uint8)
    return encoded, encoded_scale


def fp8_e4m3_decode(
    encoded: torch.Tensor,
    scale: torch.Tensor | float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if isinstance(scale, torch.Tensor) and scale.dtype == torch.uint8:
        scale_t = scale.view(torch.float8_e4m3fn).to(torch.float32)
    else:
        scale_t = torch.as_tensor(scale, device=encoded.device, dtype=torch.float32)
    return encoded.view(torch.float8_e4m3fn).to(dtype) * scale_t.to(dtype)


class _QuantizedCodecMixin(_QuantizedOpsMixin):
    def _quantize_values(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if values.dim() not in (4, 5):
            raise ValueError(
                f"_quantize_values expects [blocks, 2, K, block, D] or [2, K, block, D], "
                f"got {tuple(values.shape)}"
            )
        if values.shape[-2] != self.block_size:
            raise ValueError(
                f"_quantize_values expects block_size={self.block_size} at dim -2, "
                f"got {values.shape[-2]}"
            )
        raw = values.to(device=self.device, dtype=torch.float32)
        if getattr(self, "use_hadamard", False):
            raw = _hadamard_rotate(raw)
        groups = self._scale_groups
        group_size = self.scale_group_size
        padding = groups * group_size - self.head_dimension
        scale_source = torch.nn.functional.pad(raw, (0, padding)) if padding > 0 else raw
        grouped = scale_source.reshape(*scale_source.shape[:-1], groups, group_size)
        if getattr(self, "per_token_scale", False):
            max_abs = grouped.abs().amax(dim=-1, keepdim=True).squeeze(-1)
        else:
            max_abs = grouped.abs().amax(dim=(-3, -1), keepdim=True).squeeze(-1)
        if self.quantization == "int8":
            max_code = 127.0
        elif self.quantization == "fp8":
            max_code = 448.0
        elif self.quantization == "fp2":
            max_code = 1.5
        else:
            max_code = 6.0
        min_scale = float(
            torch.nextafter(
                torch.zeros((), dtype=self._scale_dtype),
                torch.ones((), dtype=self._scale_dtype),
            )
        )
        scale = torch.where(
            max_abs > 0,
            (max_abs / max_code).clamp_min(min_scale),
            torch.ones_like(max_abs),
        ).to(dtype=self._scale_dtype)
        if padding == 0:
            hidden = grouped
            divisor = scale.to(torch.float32).unsqueeze(-1)
        else:
            hidden = raw
            divisor = scale.repeat_interleave(group_size, dim=-1)[..., : self.head_dimension].to(
                torch.float32
            )
        if self.quantization == "fp8":
            safe = torch.nan_to_num(
                hidden / divisor,
                nan=0.0,
                posinf=448.0,
                neginf=-448.0,
            )
            encoded = safe.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return encoded.reshape(raw.shape).view(torch.uint8), scale
        if self.quantization == "int8":
            quantized = torch.round(hidden / divisor).clamp(-127, 127)
            return quantized.reshape(raw.shape).to(self.storage_dtype), scale
        if self.quantization == "fp2":
            normalized = torch.nan_to_num(
                hidden / divisor,
                nan=0.0,
                posinf=1.5,
                neginf=-1.5,
            )
            magnitude = (normalized.abs() >= 0.5).to(torch.uint8)
            sign = (normalized < 0).to(torch.uint8)
            codes = (magnitude | (sign << 1)).reshape(raw.shape)
            if codes.size(-1) % 4:
                zero_padding = torch.zeros(
                    (*codes.shape[:-1], 4 - codes.size(-1) % 4),
                    device=codes.device,
                    dtype=codes.dtype,
                )
                codes = torch.cat((codes, zero_padding), dim=-1)
            packed = (
                codes[..., 0::4]
                | (codes[..., 1::4] << 2)
                | (codes[..., 2::4] << 4)
                | (codes[..., 3::4] << 6)
            ).to(torch.uint8)
            return packed, scale

        safe = torch.nan_to_num(hidden, nan=0.0, posinf=6.0, neginf=-6.0)
        levels = _E2M1_MAGNITUDES.to(device=raw.device)
        boundaries = (levels[:-1] + levels[1:]) / 2
        magnitude = safe.abs() / divisor
        indices = torch.searchsorted(boundaries, magnitude, right=True).clamp(0, 7)
        encoded = (indices.to(torch.uint8) | ((safe < 0).to(torch.uint8) << 3)).reshape(raw.shape)
        if encoded.size(-1) % 2:
            zero_padding = torch.zeros(
                (*encoded.shape[:-1], 1),
                device=encoded.device,
                dtype=encoded.dtype,
            )
            encoded = torch.cat((encoded, zero_padding), dim=-1)
        packed = (encoded[..., 0::2] | (encoded[..., 1::2] << 4)).to(torch.uint8)
        return packed, scale

    def _unpack_values(self, stored: torch.Tensor) -> torch.Tensor:
        head = self.head_dimension
        if self.quantization == "fp8":
            return stored.view(torch.float8_e4m3fn).to(
                torch.float32, memory_format=torch.contiguous_format
            )
        if self.quantization == "int8":
            return stored.to(torch.float32, memory_format=torch.contiguous_format)
        packed = stored.contiguous()
        if self.quantization == "fp2":
            codes = torch.stack(
                (
                    packed & 0x03,
                    (packed >> 2) & 0x03,
                    (packed >> 4) & 0x03,
                    (packed >> 6) & 0x03,
                ),
                dim=-1,
            ).reshape((*packed.shape[:-1], -1))[..., :head]
            return _fp2_code_lut(packed.device)[codes.long()]
        low = packed & 0x0F
        high = (packed >> 4) & 0x0F
        encoded = torch.stack((low, high), dim=-1).reshape((*packed.shape[:-1], -1))[..., :head]
        return _fp4_code_lut(packed.device)[encoded.long()]

    def _scale_values(
        self,
        values: torch.Tensor,
        scales: torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        head = self.head_dimension
        scale = scales.to(torch.float32, memory_format=torch.contiguous_format)
        groups = self._scale_groups
        group_size = self.scale_group_size
        if values.size(-1) == groups * group_size:
            shaped = values.reshape(*values.shape[:-1], groups, group_size)
            shaped.mul_(scale.unsqueeze(-1))
            values = shaped.reshape(*values.shape[:-1], groups * group_size)[..., :head]
        else:
            expanded = scale.repeat_interleave(group_size, dim=-1)[..., : values.size(-1)]
            values.mul_(expanded)
        if getattr(self, "use_hadamard", False):
            values = _hadamard_unrotate(values)
        target_dtype = self.dtype if out_dtype is None else out_dtype
        return values.to(dtype=target_dtype, memory_format=torch.contiguous_format)

    def _dequantize_stored(
        self,
        stored: torch.Tensor,
        scales: torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return self._scale_values(
            self._unpack_values(stored),
            scales,
            out_dtype=out_dtype,
        )
