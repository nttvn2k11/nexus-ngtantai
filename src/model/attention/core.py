r"""Shared attention core: mask application, kernel selection, and position joining."""

from __future__ import annotations

from model.attention.core_helpers import _AttentionHelpersMixin
from model.attention.core_kernels import _AttentionKernelsMixin


class _AttentionCore(_AttentionHelpersMixin, _AttentionKernelsMixin):
    r"""
    Masking, kernel selection, and position joining, shared across attention variants.

    Subclasses fill in ``config`` , ``num_heads`` , ``head_dimension`` , ``repetitions`` ,
    ``dropout`` , ``use_sliding_window`` , ``sliding_window`` , ``softmax_scale`` and
    ``recency`` and reuse the helpers below, so every variant shares one attention kernel path
    that has been numerically tested. The shared list of attributes lives in
    :mod:`model.attention.state`.
    """
