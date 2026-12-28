"""Perplexity evaluation."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass
class PerplexityResult:
    loss: float | None
    perplexity: float | None
    tokens: int
    status: str


def evaluate_perplexity(
    model: nn.Module,
    data_loader: Iterable[Any],
    *,
    device: torch.device | str = "cpu",
    max_batches: int | None = None,
    ignore_index: int = -100,
) -> PerplexityResult:
    """Evaluates held-out token loss without fabricating a score.

    The result is average perplexity (e^loss) over supervised tokens in the
    loader; a batch that is entirely padding is skipped instead of crashing eval,
    and the model's train/eval mode is restored when done.
    """

    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    target = torch.device(device)
    total_loss = 0.0
    total_tokens = 0
    batches = 0
    try:
        with torch.no_grad():
            for batch in data_loader:
                if max_batches is not None and batches >= max_batches:
                    break
                if isinstance(batch, dict):
                    input_ids = batch.get("input_ids")
                    labels = batch.get("labels", input_ids)
                    attention_mask = batch.get("attention_mask")
                elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
                    input_ids, labels = batch[:2]
                    attention_mask = batch[2] if len(batch) > 2 else None
                else:
                    input_ids = batch
                    labels = batch
                    attention_mask = None
                if input_ids is None:
                    continue
                if not isinstance(input_ids, torch.Tensor):
                    raise TypeError("batch input_ids must be a torch.Tensor")
                input_ids = input_ids.to(target)
                if isinstance(labels, torch.Tensor):
                    labels = labels.to(target)
                elif labels is not None:
                    labels = torch.as_tensor(labels, dtype=torch.long, device=target)
                else:
                    labels = input_ids
                if attention_mask is not None:
                    attention_mask = attention_mask.to(target)
                shifted = labels[..., 1:]
                if attention_mask is not None:
                    shifted = shifted.masked_fill(attention_mask[..., 1:] == 0, ignore_index)
                counted = int((shifted != ignore_index).sum())
                if counted == 0:
                    continue
                output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                logits = getattr(output, "logits", None)
                if logits is None or logits.size(-2) < 2:
                    continue
                total_loss += float(
                    torch.nn.functional.cross_entropy(
                        logits[..., :-1, :].reshape(-1, logits.size(-1)).float(),
                        shifted.reshape(-1),
                        ignore_index=ignore_index,
                        reduction="sum",
                    )
                )
                total_tokens += counted
                batches += 1
        if total_tokens == 0:
            return PerplexityResult(None, None, 0, "UNMEASURED")
        loss = total_loss / total_tokens
        try:
            ppl = math.exp(loss)
        except OverflowError:
            ppl = math.inf
        return PerplexityResult(
            loss,
            ppl,
            total_tokens,
            "BENCHMARKED",
        )
    finally:
        for module, mode in modes:
            module.train(mode)
