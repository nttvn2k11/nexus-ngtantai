"""Public types, tensor utilities, and dtypes for inference engine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

import torch

StreamCallback = Callable[[str, int, int], None]


class _CacheKwargs(TypedDict):
    num_layers: int
    num_kv_heads: int
    head_dimension: int
    block_size: int
    tile_tokens: int
    dtype: torch.dtype
    device: torch.device
    max_blocks: int | None


def _sequence_tail(tensor: torch.Tensor, start: int) -> torch.Tensor:
    """Slices the sequence axis of a ``[K, T, D]`` or ``[1, K, T, D]`` tensor."""
    return tensor[:, :, start:, :] if tensor.dim() == 4 else tensor[:, start:, :]


def _mla_tail(payload: tuple[torch.Tensor, torch.Tensor], start: int):
    return (_sequence_tail(payload[0], start), _sequence_tail(payload[1], start))


def _mla_slice(
    payload: tuple[torch.Tensor, torch.Tensor],
    row: int,
    start: int,
    stop: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Latent payload for one row as ``[1, tokens, width]``.

    A rank-2 ``[width, tokens]`` slice of a latent cache entry is rejected by the
    cache whenever the two dimensions are equal, because shape alone cannot tell
    which axis is which; the rank-3 form makes the axis explicit.

    The latent entry is ``[batch, tokens, width]`` -- token on axis 1 -- so the
    slice runs along axis 1. Slicing axis 2 instead would cut the *width* and hand
    the cache a ``[1, tokens, tokens]`` tensor, which transposes into a square
    payload the cache rejects (or, when the slice is clamped inside width,
    silently stores wrong history).
    """
    return (payload[0][row : row + 1, start:stop, :], payload[1][row : row + 1, start:stop, :])


def _safetensors_checkpoint(checkpoint: str | Path | None) -> bool:
    """True if ``checkpoint`` is safetensors served by the meta-device loader."""

    if checkpoint is None:
        return False
    source = Path(checkpoint)
    if source.suffix == ".safetensors":
        return True
    return source.is_dir() and (source / "model.safetensors").is_file()


def resolve_torch_dtype(name: str, device: torch.device | str = "cpu") -> torch.dtype:
    """Maps config dtype name to standard torch dtype, with device guard."""

    selected = name.lower().replace("-", "")
    target = torch.device(device)
    if selected in {"fp32", "float32", "none", "int8", "int4"}:
        return torch.float32
    if selected in {"bf16", "bfloat16"}:
        if target.type == "cuda" and not torch.cuda.is_bf16_supported():
            return torch.float16
        return torch.bfloat16
    if selected in {"fp16", "float16"}:
        return torch.float16
    raise ValueError(f"unsupported dtype: {name}")


@dataclass
class EngineStats:
    prefills: int = 0
    decodes: int = 0
    prefix_hits: int = 0
    peak_blocks: int = 0
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
