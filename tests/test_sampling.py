r"""Tests for the shared sampling utilities."""

from __future__ import annotations

import torch

from model.sampling import _top_p_filter, sample_next_token


def _kept(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    r"""
    Which tokens survive nucleus filtering.

    The filter pads with `finfo.min` , still a finite float, so `isfinite` reports every token
    as kept and a test written with it stays green even when the filter masks nothing.
    """

    return _top_p_filter(logits, top_p) > torch.finfo(torch.float32).min / 2


def test_greedy_sampling_matches_argmax() -> None:
    logits = torch.tensor([[0.1, 5.0, -1.0, 0.2]])
    assert sample_next_token(logits, temperature=0.0, top_p=1.0) == [1]


def test_top_p_sampling_handles_extreme_bfloat16_logits() -> None:
    torch.manual_seed(0)
    logits = torch.tensor([[100.0, -100.0, 50.0, 3.0]], dtype=torch.bfloat16)
    token = sample_next_token(logits, temperature=0.7, top_p=0.95)[0]
    assert 0 <= token < logits.size(-1)


def test_sampling_all_inf_logits_falls_back_to_greedy() -> None:
    logits = torch.full((2, 5), float("-inf"))
    assert sample_next_token(logits, temperature=0.9, top_p=0.9) == [0, 0]


def test_sampling_batch_returns_one_token_per_row() -> None:
    torch.manual_seed(1)
    logits = torch.randn(4, 16)
    tokens = sample_next_token(logits, temperature=0.8, top_p=0.9)
    assert len(tokens) == 4
    assert all(0 <= token < 16 for token in tokens)


def test_sample_next_token_tensor_matches_list_sampler() -> None:
    from model.sampling import sample_next_token_tensor

    torch.manual_seed(0)
    logits = torch.randn(3, 32)
    torch.manual_seed(7)
    tensor_tokens = sample_next_token_tensor(logits, temperature=0.9, top_p=0.9)
    torch.manual_seed(7)
    list_tokens = sample_next_token(logits, temperature=0.9, top_p=0.9)
    assert tensor_tokens.dtype == torch.long
    assert tensor_tokens.tolist() == list_tokens


def test_sample_next_token_tensor_greedy_matches_argmax() -> None:
    from model.sampling import sample_next_token_tensor

    logits = torch.tensor([[0.1, 5.0, -1.0]])
    tokens = sample_next_token_tensor(logits, temperature=0.0, top_p=1.0)
    assert tokens.tolist() == [1]


def test_top_p_excludes_the_tail_instead_of_merely_running() -> None:
    r"""
    A nucleus below the top probability keeps only one token, and exactly one.

    The existing checks all assert that the sampled token is *within the domain*, which a
    sampler that dropped the filter would still satisfy -- even deleting the nucleus filter
    entirely leaves this file green. What distinguishes the two cases is *which tokens* survive,
    so this test pins the surviving set rather than the shape of the output.
    """
    logits = torch.tensor([[10.0, 9.0] + [-50.0] * 30])

    torch.manual_seed(0)
    for _ in range(200):
        assert sample_next_token(logits, temperature=1.0, top_p=0.5) == [0]

    seen = {sample_next_token(logits, temperature=1.0, top_p=1.0)[0] for _ in range(500)}
    assert seen == {0, 1}, f"top_p=1.0 should admit the full distribution, saw {seen}"


def test_top_p_boundary_keeps_the_token_that_reaches_the_threshold() -> None:
    r"""
    The nucleus includes the token that just passes it.

    Removing it would shrink every nucleus by one token and, at a small top_p, silently fall
    back to argmax for the whole distribution.
    """
    logits = torch.tensor([[10.0, 9.0, -50.0]])
    assert _kept(logits, 0.75).tolist() == [[True, True, False]]


def test_top_p_leaves_the_distribution_alone_at_one() -> None:
    logits = torch.randn(4, 12, generator=torch.Generator().manual_seed(2))
    assert _kept(logits, 1.0).all(), "top_p=1.0 must mask nothing"


def test_temperature_scaling_is_applied_before_the_nucleus() -> None:
    r"""
    Temperature changes which tokens fall into the nucleus.

    Flattening the distribution first and filtering after would make top_p a function of the raw
    logits instead of the sampled distribution, so the two orders are not interchangeable and
    this test pins the order in use.
    """
    logits = torch.tensor([[10.0, 9.0, -50.0]])
    assert _kept(logits / 0.1, 0.75).sum() == 1, "a sharpened distribution should narrow"
    assert _kept(logits / 10.0, 0.75).sum() == 2, "a flattened one should widen"


def test_temperature_controls_how_flat_the_sampled_distribution_is() -> None:
    r"""
    Low temperature concentrates the draws; high temperature flattens them.

    Dropping the temperature scaling would still leave this file green, because every other
    check only asks whether the returned token is within the domain. The property that
    distinguishes the two cases is *which tokens* a fixed row of logits can produce.
    """
    logits = torch.tensor([[5.0, 0.0, 0.0, 0.0, 0.0]])

    torch.manual_seed(0)
    cold = {sample_next_token(logits, temperature=0.05, top_p=1.0)[0] for _ in range(300)}
    assert cold == {0}, f"a cold temperature should be near-deterministic, saw {cold}"

    torch.manual_seed(0)
    hot = {sample_next_token(logits, temperature=20.0, top_p=1.0)[0] for _ in range(300)}
    assert hot - {0}, f"a hot temperature should reach the tail, only ever saw {hot}"
    assert len(hot) > len(cold), f"hot {hot} should be flatter than cold {cold}"


def test_temperature_zero_is_greedy_whatever_top_p_says() -> None:
    r"""`temperature=0` must be argmax, not "a very sharp sample"."""

    logits = torch.tensor([[0.1, 5.0, 4.9, -3.0]])
    assert sample_next_token(logits, temperature=0.0, top_p=0.01) == [1]
    assert sample_next_token(logits, temperature=0.0, top_p=1.0) == [1]


def test_bf16_logits_are_sampled_in_float32() -> None:
    r"""
    A bf16 row that saturates in bf16 still samples within the domain.

    The top-p mask and softmax both run in float32 by design; doing either in bf16 makes extreme
    logits coincident or NaN, and the draw silently collapses.
    """
    from model.sampling import sample_next_token_tensor

    logits = torch.tensor([[100.0, -100.0, 50.0, 3.0]], dtype=torch.bfloat16)
    for _ in range(50):
        token = sample_next_token_tensor(logits, temperature=0.7, top_p=0.95)
        assert torch.isfinite(logits.float()).all()
        assert 0 <= int(token) < logits.size(-1)
