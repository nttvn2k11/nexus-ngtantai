r"""
Tests for speculative draft/verify decoding.

``SpeculativeDecoder`` had no test file before: nothing but ``engine.py`` produced an instance,
so the verify rules were whatever the code happened to do. That matters more here than for most
other code, because the two ways this can go wrong -- verifying a sampled draft against an
argmax, and falling back to greedy when the draft goes silent -- both produce plausible-looking
text. Only the distribution or the acceptance rate can expose them.
"""

from __future__ import annotations

import torch
from torch import nn

from inference.speculative import SpeculativeConfig, SpeculativeDecoder


class _Out:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _Stub(nn.Module):
    r"""
    A target that returns fixed logits and reports the mode it was asked for.

    ``generate`` never samples: it returns a pre-made continuation, so a
    test can put exactly the candidate string in front of the verifier and
    see how the verifier handles it.

    """

    def __init__(self, logits: torch.Tensor, continuation: list[int]) -> None:
        super().__init__()
        self.register_buffer("fixed_logits", logits)
        self.continuation = continuation
        self.generate_calls: list[tuple[float, float]] = []

    def forward(self, input_ids: torch.Tensor, *, logits_to_keep: int = 0, **_: object) -> _Out:
        logits = self.fixed_logits.unsqueeze(0)
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:, :]
        return _Out(logits)

    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> torch.Tensor:
        self.generate_calls.append((temperature, top_p))
        tail = self.continuation[:max_new_tokens]
        return torch.cat((input_ids, torch.tensor([tail], dtype=input_ids.dtype)), dim=1)


def _target(
    preferred: int, vocab: int = 8, length: int = 6, continuation: list[int] | None = None
) -> _Stub:
    r"""Logits peak at ``preferred`` but do not collapse, so sampling can actually be observed."""

    logits = torch.full((length, vocab), -4.0)
    logits[:, preferred] = 4.0
    return _Stub(logits, continuation=continuation or [])


def test_the_draft_is_asked_for_tokens_at_the_configured_temperature() -> None:
    r"""
    The draft and the target must sample the same way.

    A draft sampled at temperature 0.8 but verified against a target that reads as
    argmax is comparing two different distributions, so the candidate is rejected
    almost every time and the caller pays for a draft model on every token.

    """

    decoder = SpeculativeDecoder(
        _target(3, continuation=[1, 2, 3, 4]),
        SpeculativeConfig(temperature=0.8, top_p=0.95, num_steps=4),
    )
    draft = _target(0, continuation=[1, 2, 3, 4])
    decoder.draft_model = draft  # type: ignore[assignment]
    decoder.decode_step(_target(3), torch.zeros(1, 5, dtype=torch.long))
    assert draft.generate_calls == [(0.8, 0.95)]


def _flat(vocab: int = 8, length: int = 6, continuation: list[int] | None = None) -> _Stub:
    r"""Logits are uniform, so a sample and an argmax are easy to tell apart."""

    return _Stub(torch.zeros(length, vocab), continuation=continuation or [])


def test_the_empty_candidate_fallback_honours_the_configured_temperature() -> None:
    r"""
    A silent draft must not silently turn a sampled request into greedy.

    The fallback path hard-coded ``(0.0, 1.0)``, so a request at temperature 0.8
    whose draft returned empty produced argmax, while every other step of that
    same request still sampled.

    """

    decoder = SpeculativeDecoder(_flat(), SpeculativeConfig(temperature=1.0, top_p=1.0))
    result = decoder.decode_step(_flat(), torch.zeros(1, 5, dtype=torch.long))
    assert result.verification_mode == "fallback"
    assert result.candidate_ids == []
    assert any(
        decoder.decode_step(_flat(), torch.zeros(1, 5, dtype=torch.long)).accepted_ids
        != [result.accepted_ids[0]]
        for _ in range(20)
    ), "the fallback ignored the configured temperature"


def test_greedy_verification_stays_argmax_and_deterministic() -> None:
    r"""Temperature 0 is a hard point, so verification really is argmax."""

    target = _target(5, continuation=[])
    decoder = SpeculativeDecoder(
        _target(5, continuation=[5, 5, 5, 5]), SpeculativeConfig(temperature=0.0)
    )
    first = decoder.decode_step(target, torch.zeros(1, 5, dtype=torch.long))
    second = decoder.decode_step(target, torch.zeros(1, 5, dtype=torch.long))
    assert first.accepted_ids == second.accepted_ids
    assert first.verification_mode == "greedy"
    assert len(first.accepted_ids) == 5
    assert set(first.accepted_ids) == {5}


def test_a_rejected_candidate_stops_at_the_first_mismatch() -> None:
    r"""
    The first mismatch ends the step; only the correction token is emitted.

    A rejected draft token is dropped, not kept alongside the replacement: that is
    exactly the token the target did not want to produce, so returning it would hand
    the caller a text that no single-model decode step could produce for that request.

    """

    decoder = SpeculativeDecoder(
        _target(9, vocab=16, continuation=[2, 3, 4, 5]), SpeculativeConfig(temperature=0.0)
    )
    result = decoder.decode_step(_target(5, vocab=16), torch.zeros(1, 5, dtype=torch.long))
    assert result.accepted_ids == [5]
    assert result.acceptance_rate < 1.0
    assert result.verification_mode == "greedy"


def test_sampled_verification_can_accept_a_candidate() -> None:
    r"""
    A sample can land on the draft's candidate; argmax never can.

    The target here peaks at token 5 and is nearly as likely to emit token 3, while
    the draft emits 3. So argmax verification rejects the very first candidate every
    time, while a sample accepts about half the time. That gap is the bug: under
    argmax-style verification the acceptance rate is pinned at 0 no matter how good
    the draft model is.

    """

    logits = torch.full((6, 8), -10.0)
    logits[:, 5] = 4.0
    logits[:, 3] = 3.9
    target = _Stub(logits, continuation=[])
    decoder = SpeculativeDecoder(
        _Stub(logits, continuation=[3, 3, 3, 3]),
        SpeculativeConfig(temperature=1.0, top_p=1.0, num_steps=4),
    )
    prompt = torch.zeros(1, 5, dtype=torch.long)
    accepted = sum(len(decoder.decode_step(target, prompt).accepted_ids) > 1 for _ in range(30))
    assert accepted > 0, "sampled verification never accepted the draft's candidate"


def test_generated_tokens_come_from_the_target_distribution() -> None:
    r"""
    A fully sampled request must not be reproducible like a greedy request.

    The strongest statement of the fix: at temperature 1, the same prompt yields
    different answers across runs, which is correct only if sampling actually reaches
    the output instead of being overwritten by argmax at verification time.

    """

    decoder = SpeculativeDecoder(
        _flat(continuation=[1, 2, 3, 4]),
        SpeculativeConfig(temperature=1.0, top_p=1.0, num_steps=4),
    )
    target = _flat()
    prompt = torch.zeros(1, 5, dtype=torch.long)
    seen = {tuple(decoder.decode_step(target, prompt).accepted_ids) for _ in range(30)}
    assert len(seen) > 1, "every sampled run returned the same tokens"
