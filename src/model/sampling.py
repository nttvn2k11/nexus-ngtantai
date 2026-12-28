r"""
Shared sampling utilities used by the token-generation paths.

Every sampling operation is done in float32 to avoid the NaN/inf instability that occurs when
applying top-p masking to extreme bf16/fp16 logits.
"""

from __future__ import annotations

import torch

_NUCLEUS_CANDIDATES = (64, 512)


def _candidate_nucleus(
    logits: torch.Tensor,
    top_p: float,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    r"""
    Find the nucleus among the top few hundred candidates.

    Returns ``(probabilities, candidate_indices, keep)``; the latter two are
    ``None`` when the nucleus cannot be settled within top-k and a full sort is
    required. The cumulative probability is still computed over the whole
    vocabulary (``probabilities`` is the full softmax), so the stopping condition
    ``cumulative[-1] > top_p`` guarantees that every token outside top-k has been
    excluded exactly as it would be under a full sort.

    """

    probabilities = torch.softmax(logits, dim=-1)
    vocabulary = logits.size(-1)
    for candidates in _NUCLEUS_CANDIDATES:
        if candidates >= vocabulary:
            break
        _, candidate_indices = torch.topk(logits, candidates, dim=-1)
        cumulative = probabilities.gather(-1, candidate_indices).cumsum(dim=-1)
        if not bool((cumulative[..., -1] > top_p).all()):
            continue
        keep = torch.ones_like(cumulative, dtype=torch.bool)
        keep[..., 1:] = cumulative[..., :-1] <= top_p
        return probabilities, candidate_indices, keep
    return probabilities, None, None


def _sorted_nucleus_probabilities(
    probabilities: torch.Tensor,
    top_p: float,
) -> torch.Tensor:
    r"""Nucleus-filtered probabilities from a full-vocabulary sort."""

    sorted_probabilities, sorted_indices = torch.sort(probabilities, descending=True, dim=-1)
    cumulative = sorted_probabilities.cumsum(dim=-1)
    keep = torch.ones_like(cumulative, dtype=torch.bool)
    keep[..., 1:] = cumulative[..., :-1] <= top_p
    filtered = sorted_probabilities.masked_fill(~keep, 0.0)
    return filtered.scatter(-1, sorted_indices, filtered)


def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    r"""Returns float32 logits with everything outside the nucleus masked."""

    if top_p >= 1.0:
        return logits.clone()
    minimum = torch.finfo(logits.dtype).min
    _, candidate_indices, keep = (
        _candidate_nucleus(logits, top_p)
        if logits.size(-1) > _NUCLEUS_CANDIDATES[0]
        else (torch.empty(0), None, None)
    )
    if candidate_indices is not None and keep is not None:
        candidate_logits = logits.gather(-1, candidate_indices)
        filtered = torch.full_like(logits, minimum)
        filtered.scatter_(-1, candidate_indices, candidate_logits.masked_fill(~keep, minimum))
        return filtered
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative = torch.softmax(sorted_logits, dim=-1).cumsum_(dim=-1)
    remove = cumulative > top_p
    tail = remove[..., :-1].clone()
    remove[..., 0] = False
    remove[..., 1:] = tail
    sorted_logits = sorted_logits.masked_fill_(remove, minimum)
    return torch.empty_like(sorted_logits).scatter_(-1, sorted_indices, sorted_logits)


def _sample_from_probabilities(probabilities: torch.Tensor) -> torch.Tensor:
    r"""One sample per row using the inverse CDF (``cumsum`` + ``searchsorted``)."""

    cumulative = probabilities.cumsum(dim=-1)
    totals = cumulative[..., -1:]
    draws = (
        torch.rand(
            (probabilities.size(0), 1),
            device=probabilities.device,
            dtype=probabilities.dtype,
        )
        * totals
    )
    upper = torch.nextafter(totals, torch.zeros_like(totals))
    draws = torch.minimum(draws, upper)
    indices = torch.searchsorted(cumulative, draws, right=True).squeeze(-1)
    return indices.clamp_(max=probabilities.size(-1) - 1)


def sample_next_token_tensor(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> torch.Tensor:
    r"""
    Sample one token per row and keep the result on the device of ``logits``.

    This is the primitive of the decode loop: it avoids the round-trip ``tolist``
    from device to host that a sampler returning a list would have to do for
    every token generated.

    """

    if logits.dim() == 1:
        logits = logits.unsqueeze(0)
    if temperature <= 0.0:
        return torch.argmax(logits.float(), dim=-1).reshape(-1)
    scaled = logits.float() if temperature == 1.0 else logits.float() / temperature
    if top_p < 1.0:
        probabilities, candidate_indices, keep = (
            _candidate_nucleus(scaled, top_p) if scaled.size(-1) > 64 else (None, None, None)
        )
        if candidate_indices is not None and keep is not None:
            assert probabilities is not None
            candidate_probabilities = probabilities.gather(-1, candidate_indices) * keep
            positions = _sample_from_probabilities(candidate_probabilities).unsqueeze(-1)
            return candidate_indices.gather(-1, positions).squeeze(-1)
        if probabilities is None:
            probabilities = torch.softmax(scaled, dim=-1)
        probabilities = _sorted_nucleus_probabilities(probabilities, top_p)
    else:
        probabilities = torch.softmax(scaled, dim=-1)
    row_sums = probabilities.sum(dim=-1, keepdim=True)
    valid = torch.isfinite(row_sums) & (row_sums > 0)
    if not bool(valid.all()):
        probabilities = torch.nan_to_num(probabilities, nan=0.0, posinf=0.0, neginf=0.0)
        greedy = torch.argmax(logits.float(), dim=-1, keepdim=True)
        fallback = torch.zeros_like(probabilities).scatter_(-1, greedy, 1.0)
        probabilities = torch.where(valid, probabilities, fallback)
    return _sample_from_probabilities(probabilities)


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> list[int]:
    r"""
    Sample one token per row of ``logits`` according to temperature and top-p.

    Returns a list of token ids, one element per batch row.

    """

    return sample_next_token_tensor(logits, temperature, top_p).tolist()


__all__ = ["sample_next_token", "sample_next_token_tensor"]
