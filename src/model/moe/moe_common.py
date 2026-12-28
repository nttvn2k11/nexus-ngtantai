r"""Shared routing constants used by MoE."""

from __future__ import annotations

ENCODE_ACTIVE_FRACTION = 0.08
DECODE_ACTIVE_FRACTION = 0.16
ROUTE_MODES = ("topk", "expert_choice", "group_limited")

_STACKED_MAX_ASSIGNMENTS = 32
_STACKED_MAX_BYTES = 64 * 1024 * 1024
_STACKED_MAX_SELECTED_BYTES = 32 * 1024 * 1024
