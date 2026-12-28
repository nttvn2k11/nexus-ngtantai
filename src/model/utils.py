r"""
Small shared helpers for the model package.

This module contains utility functions that many child modules of the model
share, so those children do not import each other and create circular
dependencies.

"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

import torch

_RECOMPUTE_STATE = threading.local()


def is_checkpoint_recomputing() -> bool:
    """Whether the current thread is inside activation-checkpoint backward recomputation."""

    return getattr(_RECOMPUTE_STATE, "depth", 0) > 0


@contextmanager
def checkpoint_recomputing() -> Iterator[None]:
    """Mark activation-checkpoint backward recomputation so side-effect counters skip repeats."""

    depth = getattr(_RECOMPUTE_STATE, "depth", 0)
    _RECOMPUTE_STATE.depth = depth + 1
    try:
        yield
    finally:
        _RECOMPUTE_STATE.depth = depth


def autocast_dtype(fallback: torch.dtype, device_type: str | None = None) -> torch.dtype:
    r"""
    The dtype an active autocast region computes in, or ``fallback``.

    ``torch.autocast`` only rewrites operations on its list. Everything else keeps
    the dtype of the *parameters*, and under AMP that is fp32 while the rest of
    the graph runs fp16: ``F.embedding`` returns fp32, so the residual stream is
    promoted to fp32 at the very first addition and stays that way through the
    whole stack. Every code path must decide its own computation dtype -- the
    embedding lookup and the Mixture-of-Experts projections included -- and must
    match the enclosing region rather than the parameter, or the graph will
    alternate between the two dtypes at every boundary.

    Autocast is per device type, so ``device_type`` is the device of the tensor
    being cast. A region opened for CUDA says nothing about a tensor on CPU: casting
    that tensor to the CUDA region's dtype would feed a Half input to the next
    fp32 ``Linear`` and fail. Omit ``device_type`` and the current device is used.

    """

    if device_type is None:
        device_type = torch.empty(0).device.type
    try:
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
    except (TypeError, RuntimeError):  # pragma: no cover
        pass
    return fallback


def normalize_l2(hidden_states: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    r"""L2 normalization along the last axis, same result as ``F.normalize`` but with less
    dispatch."""

    norm = torch.linalg.vector_norm(hidden_states, dim=-1, keepdim=True)
    return hidden_states / norm.clamp_min(eps)


def _repeat_kv(hidden_states: torch.Tensor, repetitions: int) -> torch.Tensor:
    r"""
    Expand ``[B, kv_heads, N, D]`` to ``[B, kv_heads * r, N, D]``.

    The repeat count comes from the ``enable_gqa`` grouping that both the dense and
    the sparse attention paths use, so this helper lives here rather than in one
    of the two attention implementations. When repeating once, the original tensor
    is returned without any copy.

    """

    if repetitions == 1:
        return hidden_states
    batch, kv_heads, sequence_length, head_dimension = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, kv_heads, repetitions, sequence_length, head_dimension)
        .reshape(batch, kv_heads * repetitions, sequence_length, head_dimension)
    )
