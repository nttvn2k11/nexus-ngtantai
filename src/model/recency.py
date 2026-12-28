r"""
Recency prior in log-distance: the position mechanism of nexus.

Why this module exists
----------------------

The nexus stack carries no rotary frequency table, no scaling policy, and no learned position
embedding. Position enters attention as an additive term on the attention score:

``bias(t, s) = -rate[h] * log1p(t - s)`` with key position ``s <= t``

with a learned ``rate[h] > 0`` for each attention head. A head with a large rate is tightly
anchored to recency; a head with a small rate is almost position-independent.

What this buys over the rotary stack it replaces:

- The prior is defined for every distance. There is no trained frequency band that needs
extrapolation, so no scaling factor is needed, no ``original`` context to anchor into, and no
configured context limit baked hard into the mechanism. The generation cap in
``ModelConfig.max_context_length`` is a runtime budget, not a property of the position
mechanism.
- It is logarithmic, so the prior's pull decays with the *ratio* of distances rather than their
difference. A token 4K away is penalized about twice as much as a token 64 away, not 64 times.
Far evidence still has a finite seat at the table; softmax, not an eviction history, decides
whether it ever wins.
- The parameter is one scalar per head. Nothing needs precomputing, no table needs caching, and
there are no block bookkeeping tables at serving time: the paged engine folds that rank into its
own online softmax one page at a time, so the bias is never materialized over the full history.

The form follows the published log-distance kernel family (KERPLE: Chi et al., "KERPLE:
Kernelized Relative Positional Embedding for Length Extrapolation"; and the ALiBi it grows out
of), received here with a per-head learned rate and the paged-cache handling described above,
and those are the pieces this repo contributes. The mechanism itself makes no quality claim: it
is ``NOT BENCHMARKED`` until the CLI benchmark records a result.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from model.config import RecencyConfig


def _inverse_softplus(value: float) -> float:
    r"""The parameter has ``softplus`` equal to ``value`` (``value > 0``)."""

    return math.log(math.expm1(value))


class RecencyPrior(nn.Module):
    r"""
    Head-wise additive recency bias, derived from token distance.

    With ``mode="none"`` the parameter is still kept (so checkpoints share one schema) but
    reports ``enabled=False`` : in that case callers follow the existing no-bias path, exactly
    what a state-space or recurrent layer wants.

    """

    def __init__(self, config: RecencyConfig, num_heads: int) -> None:
        super().__init__()
        if isinstance(num_heads, bool) or not isinstance(num_heads, int) or num_heads <= 0:
            raise ValueError("RecencyPrior requires a positive number of heads")
        self.config = config
        self.num_heads = num_heads
        initial = _inverse_softplus(config.rate_init)
        self.rate = nn.Parameter(torch.full((num_heads,), initial, dtype=torch.float32))

    @property
    def enabled(self) -> bool:
        r"""Whether the prior contributes a nonzero bias."""

        return self.config.mode != "none"

    def rates(self) -> torch.Tensor:
        r"""Per-head rate ``[heads]``, always positive and bounded by ``rate_max``."""

        if not self.enabled:
            return torch.zeros_like(self.rate)
        rates = nn.functional.softplus(self.rate).clamp_max(self.config.rate_max)
        if not self.config.trainable:
            rates = rates.detach()
        return rates

    @staticmethod
    def log_distance(
        query_positions: torch.Tensor,
        key_positions: torch.Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        r"""
        ``log1p(max(t - s, 0))`` broadcastable to ``[rows, queries, keys]``.

        Positions are computed per row: ``[rows, queries]`` aligns with
        ``[rows, keys]``, and a leading dimension of one broadcasts so that a
        key position of one sequence serves the whole batch. Negative distances
        (a key after the query) are clamped to 0; the causal mask, not the prior,
        is what hides those keys, so the bias stays finite everywhere and never
        turns a masked logit into ``inf - inf``.

        Both sides are moved to the same device -- the query's, which is also
        the device the resulting bias is added to -- before they meet, so
        callers passing positions from two different places still get a result
        instead of a device mismatch error.

        In-place operations reduce peak memory by reusing the distance buffer
        for the log1p computation instead of allocating a second tensor.

        """
        device = query_positions.device
        queries = query_positions.to(device=device, dtype=torch.float32)
        keys = key_positions.to(device=device, dtype=torch.float32)
        if queries.dim() == 1:
            queries = queries.unsqueeze(0)
        if keys.dim() == 1:
            keys = keys.unsqueeze(0)
        if queries.size(0) == 1 and keys.size(0) > 1:
            queries = queries.expand(keys.size(0), -1)
        elif keys.size(0) == 1 and queries.size(0) > 1:
            keys = keys.expand(queries.size(0), -1)
        elif queries.size(0) != keys.size(0):
            raise ValueError("query and key position rows must match or broadcast")

        distance = queries.unsqueeze(-1) - keys.unsqueeze(-2)
        distance.clamp_min_(0.0)
        return distance.log1p_().to(dtype)

    def bias(
        self,
        query_positions: torch.Tensor,
        key_positions: torch.Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        r"""Bias added to the score, shape ``[rows, heads, queries, keys]``."""

        distance = self.log_distance(query_positions, key_positions, dtype=torch.float32)
        rates = self.rates().to(device=distance.device, dtype=torch.float32).view(1, -1, 1, 1)
        return (-rates * distance.unsqueeze(1)).to(dtype)
