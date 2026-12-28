r"""Forward pass of nexusForCausalLM: embeddings, decoder stack, cache, and logits."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
from torch import nn

from model.attention import PagedKVView, is_paged_kv_view
from model.core.model_helpers import (
    CacheEntry,
    _build_transformer_output,
    _logit_z_loss,
    _ScaledProjection,
    _TiedProjection,
)
from model.core.model_state import _ModelState
from model.layers import TransformerOutput
from model.utils import autocast_dtype


class _ModelForwardMixin(_ModelState):
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        past_key_values: Sequence[CacheEntry] | Sequence[PagedKVView] | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool = False,
        logits_to_keep: int | Sequence[int] | torch.Tensor = 0,
        return_logits: bool = True,
        is_prefill: bool | None = None,
        position_offset: int | None = None,
        output_router_logits: bool | None = None,
        key_offset: int = 0,
        window_applied: bool = False,
        key_starts: torch.Tensor | None = None,
        supervised_count: int | None = None,
    ) -> TransformerOutput:
        ce_loss: torch.Tensor | None = None
        aux_loss: torch.Tensor | None = None
        if input_ids is None and inputs_embeds is None:
            raise ValueError("input_ids or inputs_embeds must be provided")
        if inputs_embeds is None:
            if not isinstance(input_ids, torch.Tensor):
                raise TypeError(f"input_ids must be a torch.Tensor, got {type(input_ids).__name__}")
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds
            if hidden_states.dim() != 3:
                raise ValueError(
                    "inputs_embeds must have shape [batch, sequence, hidden], got "
                    f"{tuple(hidden_states.shape)}"
                )
            if hidden_states.size(-1) != self.config.hidden_size:
                raise ValueError(
                    f"inputs_embeds last dimension must be hidden_size="
                    f"{self.config.hidden_size}, got {hidden_states.size(-1)}"
                )
        if segment_ids is not None:
            if not isinstance(segment_ids, torch.Tensor) or segment_ids.dim() != 2:
                raise ValueError("segment_ids must have shape [batch, sequence]")
            if segment_ids.shape != hidden_states.shape[:2]:
                raise ValueError("segment_ids must match hidden_states batch and sequence")
            if segment_ids.dtype != torch.long:
                raise TypeError("segment_ids must have dtype torch.long")
            if past_key_values:
                raise ValueError("segment_ids are only supported without a KV cache")
            if self.config.ssm_num_layers > 0:
                raise ValueError(
                    "segment_ids are not supported by hybrid state-space layers: "
                    "the recurrent state would run across document boundaries "
                    "of a packed batch"
                )
            attention_mask = self._segment_attention_mask(
                segment_ids,
                attention_mask,
                hidden_states.device,
            )
        hidden_states = hidden_states.to(
            autocast_dtype(hidden_states.dtype, hidden_states.device.type)
        )
        sequence_length = hidden_states.size(1)
        paged_past = self._paged_past(past_key_values)
        if position_ids is None:
            past_length = position_offset
            if past_length is None:
                past_length = 0
                if paged_past is not None:
                    position_ids = paged_past.position_ids(
                        sequence_length,
                        device=hidden_states.device,
                        dtype=torch.long,
                    )
                elif past_key_values is not None and not is_paged_kv_view(past_key_values):
                    dense_past = cast(
                        Sequence[tuple[torch.Tensor, torch.Tensor]],
                        past_key_values,
                    )
                    if len(dense_past) > 0:
                        past_tensor = dense_past[self.config.first_attention_layer][0]
                        past_length = (
                            past_tensor.size(-2) if past_tensor.dim() == 4 else past_tensor.size(1)
                        )
            if position_ids is None:
                if key_starts is not None and position_offset is None:
                    starts = key_starts.to(device=hidden_states.device, dtype=torch.long).view(
                        -1, 1
                    )
                    offsets = torch.arange(
                        past_length,
                        past_length + sequence_length,
                        device=hidden_states.device,
                        dtype=torch.long,
                    )[None, :]
                    position_ids = starts + offsets
                elif sequence_length == 1:
                    position_ids = torch.full(
                        (hidden_states.size(0), 1),
                        past_length,
                        device=hidden_states.device,
                        dtype=torch.long,
                    )
                else:
                    position_ids = (
                        torch.arange(
                            past_length,
                            past_length + sequence_length,
                            device=hidden_states.device,
                        )[None, :]
                        .expand(hidden_states.size(0), -1)
                        .contiguous()
                    )
        output = self.transformer(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            is_prefill=is_prefill,
            output_router_logits=output_router_logits,
            key_offset=key_offset,
            window_applied=window_applied,
            key_starts=key_starts,
        )
        hidden_states = output.logits
        loss: torch.Tensor | None
        if labels is not None and not isinstance(logits_to_keep, int):
            raise ValueError("logits_to_keep must be an integer when labels are provided")
        if not return_logits:
            if labels is None:
                raise ValueError("return_logits=False requires labels")
            aux_kwargs = {"attention_mask": attention_mask} if attention_mask is not None else {}
            auxiliary, mtp_loss, mtp_logits = self._auxiliary_losses(
                output,
                hidden_states,
                input_ids,
                labels,
                segment_ids,
                **aux_kwargs,
            )
            loss_states, loss_labels, loss_segments = self.norm(hidden_states), labels, segment_ids
            if isinstance(logits_to_keep, int) and logits_to_keep > 0:
                keep = min(logits_to_keep, hidden_states.size(1) - 1)
                if keep < 1:
                    raise ValueError("labels contain no supervised tokens after shifting")
                loss_states = loss_states[:, -(keep + 1) :, :]
                loss_labels = labels[:, -(keep + 1) :].contiguous()
                loss_segments = None if segment_ids is None else segment_ids[:, -(keep + 1) :]
            ce_loss, z_loss = self._chunked_ce_and_z(
                loss_states,
                loss_labels,
                segment_ids=loss_segments,
                z_loss=self.config.z_loss_coef > 0.0,
                supervised_count=supervised_count,
            )
            aux_loss_total = auxiliary
            if z_loss is not None:
                aux_loss_total = aux_loss_total + self.config.z_loss_coef * z_loss
            if (
                output.prototype_repulsion is not None
                and self.config.moe.prototype_repulsion_coef > 0.0
            ):
                aux_loss_total = (
                    aux_loss_total
                    + self.config.moe.prototype_repulsion_coef * output.prototype_repulsion
                )
            aux_loss = aux_loss_total
            return _build_transformer_output(
                logits=hidden_states.new_empty((hidden_states.size(0), 0, self.config.vocab_size)),
                past_key_values=output.past_key_values,
                output=output,
                loss=ce_loss + aux_loss_total,
                ce_loss=ce_loss,
                aux_loss=aux_loss,
                mtp_logits=mtp_logits,
                mtp_loss=mtp_loss,
            )
        if labels is not None and isinstance(logits_to_keep, int) and logits_to_keep > 0:
            keep = min(logits_to_keep, sequence_length - 1)
            if keep < 1:
                raise ValueError("labels contain no supervised tokens after shifting")
            projected = self._project_vocab(self.norm(hidden_states[:, -(keep + 1) :, :]))[
                :, :-1, :
            ]
            shift_labels = labels[:, -keep:].contiguous()
            if segment_ids is not None:
                shift_labels = shift_labels.masked_fill(
                    segment_ids[:, -keep:] != segment_ids[:, -keep - 1 : -1],
                    -100,
                )
            if not bool((shift_labels != -100).any()):
                raise ValueError("labels contain no supervised tokens after shifting")
            ce_loss = nn.functional.cross_entropy(
                projected.reshape(-1, self.config.vocab_size).float(),
                shift_labels.reshape(-1),
                ignore_index=-100,
            )
            aux_kwargs = {"attention_mask": attention_mask} if attention_mask is not None else {}
            auxiliary, mtp_loss, mtp_logits = self._auxiliary_losses(
                output,
                hidden_states,
                input_ids,
                labels,
                segment_ids,
                **aux_kwargs,
            )
            aux_loss = auxiliary
            if self.config.z_loss_coef > 0.0:
                aux_loss = aux_loss + self.config.z_loss_coef * _logit_z_loss(
                    projected,
                    shift_labels,
                )
            if (
                output.prototype_repulsion is not None
                and self.config.moe.prototype_repulsion_coef > 0.0
            ):
                aux_loss = (
                    aux_loss + self.config.moe.prototype_repulsion_coef * output.prototype_repulsion
                )
            assert aux_loss is not None
            return _build_transformer_output(
                logits=projected,
                past_key_values=output.past_key_values,
                output=output,
                loss=ce_loss + aux_loss,
                ce_loss=ce_loss,
                aux_loss=aux_loss,
                mtp_logits=mtp_logits,
                mtp_loss=mtp_loss,
            )
        mtp_hidden_states = hidden_states
        if labels is None:
            if isinstance(logits_to_keep, int):
                if logits_to_keep > 0:
                    hidden_states = hidden_states[:, -logits_to_keep:, :]
            else:
                if isinstance(logits_to_keep, torch.Tensor):
                    selected_indices = logits_to_keep.to(
                        device=hidden_states.device,
                        dtype=torch.long,
                    )
                else:
                    selected_indices = torch.as_tensor(
                        list(logits_to_keep),
                        device=hidden_states.device,
                        dtype=torch.long,
                    )
                if selected_indices.dim() != 1 or selected_indices.numel() != hidden_states.size(0):
                    raise ValueError("per-row logits_to_keep must match the batch size")
                hidden_states = hidden_states[
                    torch.arange(hidden_states.size(0), device=hidden_states.device),
                    selected_indices,
                ].unsqueeze(1)
        hidden_states = self.norm(hidden_states)
        full_logits = self._project_vocab(hidden_states)
        loss = None
        full_shift_logits: torch.Tensor | None = None
        full_shift_labels: torch.Tensor | None = None
        if labels is not None:
            full_shift_logits = full_logits[..., :-1, :].contiguous()
            full_shift_labels = labels[..., 1:].contiguous()
            if segment_ids is not None:
                full_shift_labels = full_shift_labels.masked_fill(
                    segment_ids[..., 1:] != segment_ids[..., :-1],
                    -100,
                )
            if not bool((full_shift_labels != -100).any()):
                raise ValueError("labels contain no supervised tokens after shifting")
            ce_loss = nn.functional.cross_entropy(
                full_shift_logits.reshape(-1, self.config.vocab_size).float(),
                full_shift_labels.reshape(-1),
                ignore_index=-100,
            )
        aux_kwargs = {"attention_mask": attention_mask} if attention_mask is not None else {}
        auxiliary, mtp_loss, mtp_logits = self._auxiliary_losses(
            output,
            mtp_hidden_states,
            input_ids,
            labels,
            segment_ids,
            **aux_kwargs,
        )
        if ce_loss is not None:
            aux_loss_final = auxiliary
            if (
                self.config.z_loss_coef > 0.0
                and full_shift_logits is not None
                and full_shift_labels is not None
            ):
                aux_loss_final = aux_loss_final + self.config.z_loss_coef * _logit_z_loss(
                    full_shift_logits,
                    full_shift_labels,
                )
            if (
                output.prototype_repulsion is not None
                and self.config.moe.prototype_repulsion_coef > 0.0
            ):
                aux_loss_final = (
                    aux_loss_final
                    + self.config.moe.prototype_repulsion_coef * output.prototype_repulsion
                )
            aux_loss = aux_loss_final
            loss = ce_loss + aux_loss_final
        logits = full_logits
        return _build_transformer_output(
            logits=logits,
            past_key_values=output.past_key_values,
            output=output,
            loss=loss,
            ce_loss=ce_loss,
            aux_loss=aux_loss,
            mtp_logits=mtp_logits,
            mtp_loss=mtp_loss,
        )

    @staticmethod
    def _paged_past(
        past_key_values: Sequence[CacheEntry] | Sequence[PagedKVView] | None,
    ) -> PagedKVView | None:
        r"""Returns this call's paged view, if the cache provides one."""
        if not past_key_values:
            return None
        for entry in past_key_values:
            if is_paged_kv_view(entry):
                return cast(PagedKVView, entry)
        return None

    def _project_vocab(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            logits = nn.functional.linear(hidden_states, self.embed_tokens.weight)
        else:
            logits = self.lm_head(hidden_states)
        return logits * self.config.logit_scale

    def _vocab_projection(self) -> nn.Module:
        r"""
        The vocabulary projection as a module, for the prediction heads.

        The heads deliberately do not own their own projection: a second table would train
        independently from the main head and the two would drift apart, so they share the table
        this model uses.
        """

        if self.lm_head is not None:
            projection: nn.Module = self.lm_head
        else:
            projection = _TiedProjection(self.embed_tokens.weight)
        if self.config.logit_scale == 1.0:
            return projection
        return _ScaledProjection(projection, self.config.logit_scale)
