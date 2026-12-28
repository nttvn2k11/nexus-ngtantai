r"""Masking helpers and position utilities for _AttentionCore."""

import math
from typing import cast

import torch
from torch import nn

from model.attention.common import (
    PagedAttentionUnsupported,
)
from model.attention.state import _AttentionMixinState
from model.config import ModelConfig
from model.gating import OutputGate
from model.sparse import BlockIndexer, block_sparse_attention, indexer_objective
from model.utils import _repeat_kv


class _AttentionHelpersMixin(_AttentionMixinState):
    def _output_gate_tensor(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        r"""Per-head gate for this layer, or ``None`` when gating is disabled."""

        if self.output_gate is None:
            return None
        return self.output_gate(hidden_states)

    def _project_output(
        self,
        attended: torch.Tensor,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""
        Fuses the attended heads, applies the optional output gate, then projects.

        The gate multiplies into each head in the ``[batch, heads, sequence, head_dim]`` space,
        so it is applied before the head-fusion step; doing it afterwards would broadcast one
        gate across the entire attention width instead of per head.
        """

        if gate is not None:
            attended = attended * gate.transpose(1, 2)
        batch_size, _, sequence_length, _ = attended.shape
        hidden_states = (
            attended.transpose(1, 2)
            .contiguous()
            .view(batch_size, sequence_length, self.num_heads * self.head_dimension)
        )
        return cast(nn.Linear, self.o_proj)(hidden_states)

    def _build_gating(self, config: ModelConfig) -> None:
        r"""Attaches the optional output gate and block indexer to this layer."""

        self.output_gate = (
            OutputGate(
                config.hidden_size,
                self.num_heads,
                self.head_dimension,
                activation=config.attention.output_gate_activation,
            )
            if config.attention.output_gate
            else None
        )
        self.block_indexer = BlockIndexer(config) if config.attention.sparse_enable else None
        self.last_indexer_loss: torch.Tensor | None = None

    def _sparse_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        dropout_p: float,
        *,
        key_offset: int = 0,
        position_ids: torch.Tensor | None = None,
        key_starts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Block-sparse softmax attention over the blocks selected by the indexer."""

        indexer = self.block_indexer
        if indexer is None:
            raise PagedAttentionUnsupported("sparse attention requires a block indexer")
        loss: torch.Tensor | None = None
        weight = self.config.attention.sparse_index_loss_weight
        training_objective = self.training and torch.is_grad_enabled() and weight > 0.0
        pooled: tuple[torch.Tensor, int] | None = None
        if training_objective:
            pooled = indexer.pool_keys(
                key.detach(),
                block_size=self.config.attention.sparse_block_size,
            )
        attended = block_sparse_attention(
            self.config,
            indexer,
            query,
            key,
            value,
            attention_mask,
            self._attention_scale(query),
            dropout_p,
            self.repetitions,
            key_offset=key_offset,
            key_starts=key_starts,
            position_ids=position_ids,
            pooled_blocks=pooled,
        )
        if training_objective:
            loss = indexer_objective(
                self.config,
                indexer,
                query.detach(),
                key.detach(),
                self._attention_scale(query),
                self.repetitions,
                pooled_blocks=pooled,
            )
        self.last_indexer_loss = loss
        return attended

    def _attention_scale(self, query: torch.Tensor) -> float:
        return self._attention_scale_for_dim(query.size(-1))

    def _attention_scale_for_dim(self, head_dimension: int) -> float:
        r"""
        Softmax scale for a head of width ``head_dimension``.

        The scale is set by the *full* head width, not by the content-carrying part: a
        KV-compressed layer condenses content into a latent of different width, and its scores
        are still the scores of a head of the configured width.
        """

        scale = self.softmax_scale
        if scale is None:
            scale = self.config.attention.query_pre_attn_scalar or (1.0 / math.sqrt(head_dimension))
        return scale

    def _expand_kv(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""
        Expands the shared KV heads to query heads, once.

        The expansion materializes a copy, so it must sit outside the query-block loop. An
        earlier chunked prefill re-expanded the key range for each chunk, and chunks overlap
        (chunk *i* reads the first *(i+1)* key chunks), so copies grew quadratically with
        sequence length: an 8K prefill copied 65K key units when only 8K were needed. Peak
        memory did not change -- the final chunk expands the whole range anyway -- but bandwidth
        differs.
        """

        if self.repetitions <= 1 or key.size(1) == self.num_heads:
            return key, value
        return _repeat_kv(key, self.repetitions), _repeat_kv(value, self.repetitions)

    def _query_positions(
        self,
        query_length: int,
        key_length: int,
        key_offset: int,
        position_ids: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Absolute positions of the query rows, shape ``[batch, queries]``.

        Explicit ``position_ids`` take priority. Otherwise the queries continue the current
        retained key block: the last query is at ``key_offset + key_length - 1`` , exactly what
        a dense cache with a removed prefix returns and what a paged batch reconstructs row by
        row from its own explicit positions.
        """

        if position_ids is not None:
            positions = position_ids.to(device=reference.device, dtype=torch.long)
            if positions.dim() == 1:
                positions = positions[None, :].expand(reference.size(0), -1)
            return positions
        start = key_offset + key_length - query_length
        offsets = torch.arange(query_length, device=reference.device)
        return (offsets + start)[None, :].expand(reference.size(0), -1)

    def _tile_keep(
        self,
        attention_mask: torch.Tensor | None,
        *,
        query_start: int,
        query_stop: int,
        query_length: int,
        key_length: int,
        key_offset: int,
        window_applied: bool,
        device: torch.device,
        key_starts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int, int]:
        r"""
        Masks a query block to its own key range ``[first, last)``.

        Reflects the masking rules of :meth:`_attention` -- causal, padding, and sliding window,
        in that order (a full 4D mask replaces the window bands when the caller has already
        resolved them). The key range narrows to the causal extent of the block, so a chunked
        prefill preserves the temporary mask bound that ``_local_attention`` has.

        ``key_starts`` is the absolute position of index 0's key per row, needed when a gathered
        cache has had its leading pages dropped and the retained keys are stored at the front
        while indices no longer equal positions.
        """

        base: torch.Tensor | int
        if key_starts is not None:
            base = key_starts.to(device=device, dtype=torch.long).view(-1, 1)
        else:
            base = key_offset
        if window_applied:
            if attention_mask is None or attention_mask.dim() != 4:
                raise ValueError("window_applied=True requires a 4D attention mask")
            if attention_mask.size(2) not in (1, query_length):
                raise ValueError(
                    "window_applied=True requires a 4D attention mask whose query "
                    f"axis is 1 or {query_length}, got "
                    f"{tuple(attention_mask.shape)}"
                )
            mask_bool = attention_mask.to(device=device, dtype=torch.bool)
            keep = (
                mask_bool[:, :, query_start:query_stop, :]
                if mask_bool.size(2) == query_length
                else mask_bool
            )
            return keep, 0, key_length
        index_offset = key_length - query_length
        query_positions = torch.arange(query_start, query_stop, device=device) + base + index_offset
        window = self.sliding_window or key_length if self.use_sliding_window else None
        first_key = max(0, query_start + index_offset - window) if window is not None else 0
        last_key = min(key_length, max(1, query_stop + index_offset))
        key_positions = torch.arange(first_key, last_key, device=device) + base
        keep = key_positions.unsqueeze(-2) <= query_positions.unsqueeze(-1)
        if window is not None:
            keep = keep & (key_positions.unsqueeze(-2) >= query_positions.unsqueeze(-1) - window)
        keep = keep.reshape(-1, 1, query_stop - query_start, last_key - first_key)
        if attention_mask is not None:
            mask = attention_mask.to(device=device, dtype=torch.bool)
            if mask.dim() == 4:
                if mask.size(2) == query_length:
                    mask = mask[:, :, query_start:query_stop, :]
                keep = keep & mask[:, :, :, first_key:last_key]
            else:
                padded = self._padding_keep(mask, query_length, key_length)
                if padded.size(2) > 1:
                    padded = padded[:, :, query_start:query_stop, :]
                keep = keep & padded[:, :, :, first_key:last_key]
        return keep, first_key, last_key
