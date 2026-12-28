r"""
Multi-token prediction heads.

The main head only ever supervises the next token. Otherwise, a multi-token head
predicts the token ``d`` positions away, which both thickens the training signal
on hard tokens and gives the model heads that had already looked further.

A head ``d`` cannot see token ``t + d + 1`` from position ``t`` alone, so its
input is a fusion of two aligned sequences: the main model's hidden state at
``t``, and the embedding of token ``t + d`` -- the token just before the target,
never the target itself. That way the head is not shown the embedding of the
token it must predict. A head of depth ``d`` needs both ``t + d`` as input and
``t + d + 1`` as target, so it predicts fewer positions than the main head by
``d + 1``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

from model.config import ModelConfig
from model.layers import DecoderLayer
from model.normalization import residual_norm


class MultiTokenPredictionHead(nn.Module):
    r"""
    Prediction heads for tokens one to ``depth`` steps away.

    Each depth owns an embedding norm, a hidden norm, a fused projection and a
    decoder block. The block is initialized from the corresponding decoder layer
    (see :meth:`load_from_layers`): depth ``d`` continues the representation at
    position ``t`` toward token ``t + d + 1``, so it should start from exactly the
    block that produced that representation.

    The vocabulary projection is supplied by the caller instead of owned here, so
    heads and the main head share one table instead of training a second table that
    would drift from the original.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.mtp_num_layers <= 0:
            raise ValueError("MultiTokenPredictionHead requires mtp_num_layers > 0")
        if config.mtp_num_layers >= config.num_layers:
            raise ValueError("mtp_num_layers must be smaller than num_layers")
        self.config = config
        self.depth = config.mtp_num_layers
        self.embedding_norm = nn.ModuleList(
            residual_norm(
                config.norm_style,
                config.hidden_size,
                config.rms_norm_eps,
                offset=config.norm_offset,
            )
            for _ in range(self.depth)
        )
        self.hidden_norm = nn.ModuleList(
            residual_norm(
                config.norm_style,
                config.hidden_size,
                config.rms_norm_eps,
                offset=config.norm_offset,
            )
            for _ in range(self.depth)
        )
        self.fusion = nn.ModuleList(
            nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
            for _ in range(self.depth)
        )
        self.first_layer_index = config.num_layers - 1
        self.layers = nn.ModuleList(
            DecoderLayer(config, self.first_layer_index - offset) for offset in range(self.depth)
        )
        self.final_norm = residual_norm(
            config.norm_style,
            config.hidden_size,
            config.rms_norm_eps,
            offset=config.norm_offset,
        )
        object.__setattr__(self, "_fast_layers", self.layers)

    @torch.no_grad()
    def load_from_layers(self, layers: nn.ModuleList) -> None:
        r"""
        Copies the final decoder blocks into the prediction heads.

        The exact equality is the point here: heads are bound to a specific
        representation, so a freshly randomized block would predict from noise until
        it relearned what the main layers had already learned.
        """

        for offset, head_layer in enumerate(self.layers):
            head_layer.load_state_dict(layers[self.first_layer_index - offset].state_dict())

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_ids: torch.Tensor,
        embedding_weight: torch.Tensor,
        projection: Callable[[torch.Tensor], torch.Tensor],
        *,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        r"""
        Returns a logit tensor for each depth.

        ``hidden_states`` is the main model's hidden state before its output norm,
        ``token_ids`` are the input token ids, and ``embedding_weight`` is the shared
        embedding table. ``projection`` is the caller's own vocabulary projection, so
        heads and the main head share one table instead of training a second table
        that would drift from the original.

        ``token_ids`` cover exactly the positions that ``hidden_states`` cover: head ``d``
        reads the hidden state at ``t`` along with the embedding at ``t + d`` and
        supervises ``t + d + 1``, so it needs a token id after every hidden position
        and skips the final hidden state, which has no target behind its embedding.
        """

        if token_ids.dim() != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        sequence_length = hidden_states.size(1)
        if token_ids.size(1) < sequence_length:
            raise ValueError(
                "token_ids must cover every hidden position multi-token prediction "
                f"reads; got {token_ids.size(1)} ids for {sequence_length} hidden "
                "positions"
            )
        if token_ids.size(0) != hidden_states.size(0):
            raise ValueError("token_ids and hidden_states must share a batch size")
        embedding = F.embedding(token_ids, embedding_weight)
        layers = cast(nn.ModuleList, self._fast_layers)
        outputs: list[torch.Tensor] = []
        for offset in range(self.depth):
            step = offset + 1
            usable = sequence_length - step - 1
            if usable <= 0:
                break
            shifted_hidden = self.hidden_norm[offset](hidden_states[:, :usable])
            shifted_embedding = self.embedding_norm[offset](embedding[:, step : step + usable])
            fused = self.fusion[offset](torch.cat((shifted_hidden, shifted_embedding), dim=-1))
            head_mask: torch.Tensor | None = None
            if attention_mask is not None:
                if attention_mask.dim() == 4:
                    q_slice = slice(None, usable) if attention_mask.size(2) > 1 else slice(None)
                    head_mask = attention_mask[:, :, q_slice, :usable]
                elif attention_mask.dim() == 3:
                    head_mask = attention_mask[:, :usable, :usable]
                elif attention_mask.dim() == 2:
                    head_mask = attention_mask[:, :usable]
                elif attention_mask.dim() == 1:
                    head_mask = attention_mask[:usable]
            output, _ = layers[offset](fused, attention_mask=head_mask, use_cache=False)
            outputs.append(projection(self.final_norm(output)))
        return tuple(outputs)

    @staticmethod
    def loss(
        logits: tuple[torch.Tensor, ...],
        labels: torch.Tensor,
        label_masks: Sequence[torch.Tensor] | None = None,
    ) -> torch.Tensor | None:
        r"""
        Mean cross-entropy over the heads that produced logits.

        ``label_masks`` carries one mask per depth, aligned to that depth's target rather
        than to ``labels``: on packed input a target is only supervised while it
        still lies inside the document the head's position belongs to, and the
        distance to check grows with depth, so a shared mask cannot express that.
        Each head is averaged over its own supervised tokens, and the depths are
        averaged with equal weights.
        """

        if not logits:
            return None
        losses: list[torch.Tensor] = []
        for offset, head_logits in enumerate(logits):
            step = offset + 1
            targets = labels[:, step + 1 :]
            if targets.size(1) != head_logits.size(1):
                raise ValueError(
                    "multi-token prediction target length does not match its logits; "
                    f"expected {head_logits.size(1)} labels, got {targets.size(1)}"
                )
            flat_logits = head_logits.reshape(-1, head_logits.size(-1)).float()
            if label_masks is not None:
                mask = label_masks[offset]
                if mask.shape != targets.shape:
                    raise ValueError("multi-token prediction label mask does not match its targets")
                flat_targets = targets.masked_fill(~mask.bool(), -100).reshape(-1)
            else:
                flat_targets = targets.reshape(-1)
            denominator = (flat_targets != -100).sum().clamp_min(1.0).to(dtype=torch.float32)
            losses.append(
                F.cross_entropy(
                    flat_logits,
                    flat_targets,
                    ignore_index=-100,
                    reduction="sum",
                )
                / denominator
            )
        return torch.stack(losses).mean()
