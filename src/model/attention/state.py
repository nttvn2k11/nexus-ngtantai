r"""Shared attribute declarations for the attention mixins."""

from __future__ import annotations

from typing import Any

from torch import nn

from model.config import ModelConfig
from model.gating import OutputGate
from model.recency import RecencyPrior
from model.sparse import BlockIndexer


class _AttentionMixinState:
    def __getattr__(self, name: str) -> Any:
        r"""
        Return ``Any`` for attributes/methods of other mixins and defer to the next class.

        Mixins are composed into a single complete class at runtime, so each mixin can call an
        attribute of another mixin that mypy does not see; meanwhile ``nn.Module.__getattr__``
        (if present in the MRO) must still receive the lookup so parameters, buffers, and child
        modules keep working.
        """

        parent = getattr(super(), "__getattr__", None)
        if parent is None:
            raise AttributeError(name)
        return parent(name)

    config: ModelConfig
    num_heads: int
    head_dimension: int
    dropout: float
    repetitions: int
    recency: RecencyPrior | None
    use_recency: bool
    sliding_window: int | None
    softmax_scale: float | None
    use_sliding_window: bool
    o_proj: nn.Linear
    output_gate: OutputGate | None
    block_indexer: BlockIndexer | None
    training: bool
