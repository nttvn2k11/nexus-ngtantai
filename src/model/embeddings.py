"""Embedding layers."""

from __future__ import annotations

import math

import torch
from torch import nn


class TokenEmbedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dropout: float = 0.0,
        initializer_range: float = 0.02,
        scale_embeddings: bool = False,
    ) -> None:
        super().__init__()
        if (
            isinstance(num_embeddings, bool)
            or not isinstance(num_embeddings, int)
            or num_embeddings <= 0
        ):
            raise ValueError("num_embeddings must be a positive integer")
        if (
            isinstance(embedding_dim, bool)
            or not isinstance(embedding_dim, int)
            or embedding_dim <= 0
        ):
            raise ValueError("embedding_dim must be a positive integer")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not initializer_range > 0.0 or math.isnan(initializer_range):
            raise ValueError("initializer_range must be positive and finite")
        if not isinstance(scale_embeddings, bool):
            raise ValueError("scale_embeddings must be a boolean")
        self.dropout = nn.Dropout(dropout)
        self.initializer_range = float(initializer_range)
        self.embedding_scale: float | None = math.sqrt(embedding_dim) if scale_embeddings else None
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Initialize the table with the configured scale instead of a hardcoded value."""

        nn.init.normal_(self.weight, mean=0.0, std=self.initializer_range)

    @property
    def num_embeddings(self) -> int:
        return int(self.weight.size(0))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeddings = nn.functional.embedding(input_ids, self.weight)
        if self.embedding_scale is not None:
            scale = torch.tensor(
                self.embedding_scale,
                dtype=embeddings.dtype,
                device=embeddings.device,
            )
            embeddings = embeddings * scale
        if self.training and self.dropout.p:
            return self.dropout(embeddings)
        return embeddings

    @torch.no_grad()
    def resize(self, new_num_embeddings: int, *, initialize: bool = True) -> None:
        if isinstance(new_num_embeddings, bool) or not isinstance(new_num_embeddings, int):
            raise TypeError("new_num_embeddings must be an integer")
        if new_num_embeddings <= 0:
            raise ValueError("new_num_embeddings must be positive")
        old_weight = self.weight
        new_weight = old_weight.new_empty(new_num_embeddings, old_weight.size(1))
        rows = min(old_weight.size(0), new_num_embeddings)
        new_weight[:rows].copy_(old_weight[:rows])
        if rows < new_num_embeddings:
            if initialize:
                spread = float(old_weight[:rows].float().std()) if rows > 0 else 0.0
                if not (spread > 0.0) or math.isnan(spread):
                    spread = self.initializer_range
                nn.init.normal_(new_weight[rows:], mean=0.0, std=spread)
            else:
                new_weight[rows:].copy_(old_weight[-1].expand(new_num_embeddings - rows, -1))
        self.weight = nn.Parameter(new_weight)
