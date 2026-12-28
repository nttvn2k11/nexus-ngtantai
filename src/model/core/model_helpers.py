"""Types, loss functions, stopping helpers, and projections for the language model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
from torch import nn

from model.layers import TransformerOutput

CacheEntry = tuple[torch.Tensor, torch.Tensor]

_LOSS_CHUNK_SIZE = 1024

_LOSS_CHUNK_ELEMENTS = 1 << 26


def _loss_chunk_size(vocab_size: int) -> int:
    """Number of tokens per loss chunk, chosen so a chunk's logits fit ``_LOSS_CHUNK_ELEMENTS``.

    A small vocabulary keeps all ``_LOSS_CHUNK_SIZE`` tokens, so the memory-capping
    loop does not become hundreds of tiny projections on a model with cheap heads;
    a large vocabulary shrinks the chunk instead of letting a ``chunk_size * vocab_size``
    logit tensor blow the budget.
    """

    if vocab_size <= 0:
        return _LOSS_CHUNK_SIZE
    return max(1, min(_LOSS_CHUNK_SIZE, _LOSS_CHUNK_ELEMENTS // vocab_size))


_FINISHED_ROW_FILL = -100


def _build_transformer_output(
    logits: torch.Tensor,
    past_key_values: list[CacheEntry] | None,
    output: TransformerOutput,
    loss: torch.Tensor | None,
    ce_loss: torch.Tensor | None,
    aux_loss: torch.Tensor | None,
    mtp_logits: tuple[torch.Tensor, ...] | None = None,
    mtp_loss: torch.Tensor | None = None,
) -> TransformerOutput:
    return TransformerOutput(
        logits=logits,
        past_key_values=past_key_values,
        loss=loss,
        ce_loss=ce_loss,
        aux_loss=aux_loss,
        router_logits=output.router_logits,
        prototype_repulsion=output.prototype_repulsion,
        load_balance_loss=output.load_balance_loss,
        indexer_aux_loss=output.indexer_aux_loss,
        mtp_logits=mtp_logits if mtp_logits is not None else output.mtp_logits,
        mtp_loss=mtp_loss if mtp_loss is not None else output.mtp_loss,
    )


def _logit_z_loss(logits: torch.Tensor, shift_labels: torch.Tensor) -> torch.Tensor:
    """Mean square of the log-partition function over supervised targets.

    z-loss penalizes the magnitude of ``logsumexp(logits)`` without shifting argmax,
    so it leaves predictions alone while capping how far logits may drift. That drift
    is what makes a low-accuracy run fragile: the softmax saturation it causes is
    invisible until one step blows up the gradient. It is computed in fp32 for the
    same reason as cross-entropy -- the reduce over the vocabulary is the only place
    fp16 cannot carry the sum.
    """

    flat_logits = logits.reshape(-1, logits.size(-1)).float()
    valid = shift_labels.reshape(-1) != -100
    log_partition = torch.logsumexp(flat_logits, dim=-1)
    squared = log_partition * log_partition
    total = torch.where(valid, squared, torch.zeros_like(squared)).sum()
    return total / valid.sum().clamp_min(1)


def _match_end_sequence(
    generated_tail: torch.Tensor,
    sequences: Sequence[torch.Tensor],
) -> torch.Tensor | None:
    """Return the end sequence matching the tail of generated tokens.

    ``generated_tail`` only contains tokens generated after the prompt, so a prompt
    that happens to end with marker ids never ends the phase early.
    """

    for sequence in sequences:
        length = sequence.size(0)
        if generated_tail.numel() >= length and torch.equal(generated_tail[-length:], sequence):
            return sequence
    return None


def _append_token_ids(generated: torch.Tensor, cursor: int, token_ids: torch.Tensor) -> int:
    """Write ``token_ids`` into the buffer at ``cursor`` and return the new cursor."""

    generated[:, cursor : cursor + token_ids.size(0)] = token_ids
    return cursor + token_ids.size(0)


def _stop_mask(
    sampled: torch.Tensor,
    stop_tensor: torch.Tensor | None,
    pad_token_id: int | None,
) -> torch.Tensor:
    """Return per-row stop mask for sampled tokens."""

    finished = torch.zeros_like(sampled, dtype=torch.bool)
    if stop_tensor is not None:
        finished |= (sampled[:, None] == stop_tensor).any(dim=1)
    if pad_token_id is not None:
        finished |= sampled == pad_token_id
    return finished


def _stop_hit(
    sampled: torch.Tensor,
    stop_tensor: torch.Tensor | None,
    pad_token_id: int | None,
) -> bool:
    """Whether the sampled token ends generation (stop sequence or pad)."""

    return bool(_stop_mask(sampled, stop_tensor, pad_token_id).any())


def _validate_reasoning_budget(max_reasoning_tokens: int) -> None:
    """Validate the reasoning phase budget (answer budget is shared)."""

    if isinstance(max_reasoning_tokens, bool) or not isinstance(max_reasoning_tokens, int):
        raise TypeError("max_reasoning_tokens must be an integer")
    if max_reasoning_tokens < 0:
        raise ValueError("max_reasoning_tokens must be non-negative")


def _validate_single_prompt(input_ids: torch.Tensor) -> None:
    """Require exactly one prompt so chain-of-thought phase state is unambiguous."""

    if input_ids.size(0) != 1:
        raise ValueError("generate_with_reasoning supports one prompt at a time")


class _TiedProjection(nn.Module):
    """Vocabulary projection that reads the shared embedding table.

    Kept as a module rather than a bare closure so prediction heads always receive
    exactly one ``nn.Module`` regardless of whether the model's embeddings are tied.
    """

    weight: torch.Tensor

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        object.__setattr__(self, "weight", weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(hidden_states, self.weight)


class _ScaledProjection(nn.Module):
    """Vocabulary projection with the source stack's logit scale.

    Cohere2 multiplies logits by ``logit_scale`` (0.0625) right before sampling and
    loss computation. The coefficient has no parameters, but dropping it changes
    sampling temperature and loss values, so it must travel with the projection on
    every shared path.
    """

    def __init__(self, projection: nn.Module, scale: float) -> None:
        super().__init__()
        self.projection = projection
        self.scale = scale

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return cast(nn.Module, self.projection).forward(hidden_states) * self.scale
