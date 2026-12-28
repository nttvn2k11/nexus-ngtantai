r"""Computes the primary loss, the vocabulary-chunked loss, and the auxiliary losses for
nexusForCausalLM."""

from __future__ import annotations

import torch
from torch import nn

from model.core.model_helpers import _loss_chunk_size
from model.core.model_state import _ModelState
from model.layers import TransformerOutput


class _ModelLossesMixin(_ModelState):
    def _auxiliary_losses(
        self,
        output: TransformerOutput,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
        labels: torch.Tensor | None,
        segment_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, ...] | None]:
        r"""
        Training losses for the mechanisms the primary target does not touch.

        Returns ``(total, mtp_loss, mtp_logits)`` . The total is 0 when no auxiliary term
        applies, so callers can add it unconditionally.
        """

        terms: list[torch.Tensor] = []
        if (
            output.indexer_aux_loss is not None
            and self.config.attention.sparse_index_loss_weight > 0.0
        ):
            terms.append(self.config.attention.sparse_index_loss_weight * output.indexer_aux_loss)
        if output.load_balance_loss is not None and self.config.moe.load_balance_coef > 0.0:
            terms.append(self.config.moe.load_balance_coef * output.load_balance_loss)
        if self.config.attention.lens_ortho_coef > 0.0:
            ortho_loss = self._lens_ortho_loss(hidden_states.device)
            if ortho_loss is not None:
                terms.append(self.config.attention.lens_ortho_coef * ortho_loss)
        mtp_logits: tuple[torch.Tensor, ...] | None = None
        mtp_loss: torch.Tensor | None = None
        head = self.mtp_head
        if head is not None and labels is not None and input_ids is not None:
            label_masks = self._mtp_label_masks(labels, head.depth, segment_ids)
            aligned = (
                labels.size(1) == input_ids.size(1) == hidden_states.size(1)
                and len(label_masks) == head.depth
            )
            if aligned and any(bool(mask.any()) for mask in label_masks):
                mtp_logits = head(
                    hidden_states,
                    input_ids,
                    self.embed_tokens.weight,
                    self._vocab_projection(),
                    attention_mask=attention_mask,
                )
                assert mtp_logits is not None
                mtp_loss = head.loss(mtp_logits, labels, label_masks)
                if mtp_loss is not None and self.config.mtp_loss_weight > 0.0:
                    terms.append(self.config.mtp_loss_weight * mtp_loss)
        if not terms:
            return (
                torch.zeros((), dtype=torch.float32, device=hidden_states.device),
                mtp_loss,
                mtp_logits,
            )
        return torch.stack(terms).sum(), mtp_loss, mtp_logits

    def _lens_ortho_loss(self, device: torch.device) -> torch.Tensor | None:
        r"""Mean squared deviation of ``A_h @ A_h^T`` from identity across lens layers."""

        from model.attention import LensAttention

        penalties: list[torch.Tensor] = []
        for module in self.transformer.modules():
            if not isinstance(module, LensAttention):
                continue
            lens = module.effective_key_lens()
            if lens is None:
                continue
            effective = lens.float()
            eye = torch.eye(
                effective.size(-1),
                dtype=effective.dtype,
                device=effective.device,
            )
            gram = effective @ effective.transpose(-1, -2)
            penalties.append((gram - eye).square().mean().to(device=device))
        if not penalties:
            return None
        return torch.stack(penalties).mean()

    @staticmethod
    def _mtp_label_masks(
        labels: torch.Tensor,
        depth: int,
        segment_ids: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        r"""
        Per-depth supervision masks for the prediction heads.

        Head ``d`` reads the representation at ``t`` plus the token's embedding at ``t + d`` and
        predicts ``t + d + 1`` , so its target is ``labels[:, d + 1:]`` read against the
        document at position ``t`` . The distance the target must fall within therefore grows
        with depth, which is why a shared mask cannot express depths: it would let a depth-3
        head be supervised on a target falling into the next packed document.

        One mask is returned per depth so the list always aligns with the head's logits; a depth
        with no supervised target gets an all-false mask, contributing 0 to the sum instead of
        dividing by zero.
        """

        sequence_length = labels.size(1)
        masks: list[torch.Tensor] = []
        for step in range(1, depth + 1):
            usable = sequence_length - step - 1
            if usable <= 0:
                break
            targets = labels[:, step + 1 : step + 1 + usable]
            mask = targets != -100
            if segment_ids is not None:
                mask = mask & (
                    segment_ids[:, step + 1 : step + 1 + usable] == segment_ids[:, :usable]
                )
            masks.append(mask)
        return masks

    def _chunked_loss(
        self,
        normalized_hidden_states: torch.Tensor,
        labels: torch.Tensor,
        *,
        segment_ids: torch.Tensor | None,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        r"""
        Standard token-normalized cross-entropy with no auxiliary term.

        The MoE load-balance factor is folded in here; it is added to :meth:`_auxiliary_losses`
        at the call site instead, so the model can return two separate terms for gradient
        accumulation.
        """

        return self._chunked_ce_and_z(
            normalized_hidden_states,
            labels,
            segment_ids=segment_ids,
            chunk_size=chunk_size,
            z_loss=False,
        )[0]

    def _chunked_ce_and_z(
        self,
        normalized_hidden_states: torch.Tensor,
        labels: torch.Tensor,
        *,
        segment_ids: torch.Tensor | None,
        chunk_size: int | None = None,
        z_loss: bool = False,
        supervised_count: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        r"""
        Chunked additive cross-entropy with optional logit z-loss.

        Both terms are summed over the same supervised tokens and divided by the same count, so
        the caller can weight the z-loss and add it to the cross-entropy without re-deriving the
        denominator. The log-partition function that z-loss needs is the softmax function itself
        that was already built, so when requested it is read straight from the same chunk
        instead of a second projection over the vocabulary.

        ``supervised_count`` is the number of targets the loss averages over: labels after the
        shift, with the document boundaries of a packed batch removed. The caller knows the
        number -- the trainer counts targets on the host before they reach the device -- and
        passes it in, so the count is never read back from the accelerator, which would be one
        synchronization per microbatch the pipeline cannot afford.
        """

        shift_hidden = normalized_hidden_states[..., :-1, :]
        shift_labels = labels[..., 1:].contiguous()
        if segment_ids is not None:
            shift_labels = shift_labels.masked_fill(
                segment_ids[..., 1:] != segment_ids[..., :-1],
                -100,
            )
        if supervised_count is None:
            valid = shift_labels != -100
            valid_count = int(valid.sum())
        else:
            valid_count = int(supervised_count)
        if valid_count == 0:
            raise ValueError("labels contain no supervised tokens after shifting")
        vocab_size = self.config.vocab_size
        if chunk_size is None:
            chunk_size = _loss_chunk_size(vocab_size)
        device = normalized_hidden_states.device
        total = torch.zeros((), dtype=torch.float32, device=device)
        z_total = torch.zeros((), dtype=torch.float32, device=device) if z_loss else None
        rows = shift_hidden.reshape(-1, shift_hidden.size(-1))
        row_targets = shift_labels.reshape(-1)
        sequence_length = rows.size(0)
        for start in range(0, sequence_length, chunk_size):
            stop = min(sequence_length, start + chunk_size)
            chunk_logits = self._project_vocab(rows[start:stop])
            target = row_targets[start:stop]
            flat_logits = chunk_logits.reshape(-1, vocab_size).float()
            flat_target = target.reshape(-1)
            if z_total is None:
                total = total + nn.functional.cross_entropy(
                    flat_logits,
                    flat_target,
                    ignore_index=-100,
                    reduction="sum",
                ).to(dtype=torch.float32)
                continue
            log_partition = torch.logsumexp(flat_logits, dim=-1)
            gathered = flat_logits.gather(-1, flat_target.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            supervised = flat_target != -100
            token_loss = log_partition - gathered
            total = total + torch.where(supervised, token_loss, torch.zeros_like(token_loss)).sum()
            z_total = (
                z_total
                + torch.where(
                    supervised,
                    log_partition * log_partition,
                    torch.zeros_like(log_partition),
                ).sum()
            )
        ce_loss = total / float(valid_count)
        if z_total is None:
            return ce_loss, None
        return ce_loss, z_total / float(valid_count)

    @staticmethod
    def _segment_attention_mask(
        segment_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        batch_size, sequence_length = segment_ids.shape
        segments = segment_ids.to(device=device, dtype=torch.long)
        causal = (
            torch.ones((sequence_length, sequence_length), dtype=torch.bool, device=device)
            .tril()
            .unsqueeze(0)
            .unsqueeze(0)
        )
        if attention_mask is None:
            valid = None
        elif attention_mask.dim() == 2:
            if attention_mask.shape != segments.shape:
                raise ValueError("2D attention_mask must match segment_ids shape")
            valid = attention_mask.to(device=device, dtype=torch.bool)
        elif attention_mask.dim() == 4:
            keep = attention_mask.to(device=device, dtype=torch.bool)
            if keep.size(-1) != sequence_length or keep.size(-2) != sequence_length:
                raise ValueError("4D attention_mask must match segment_ids sequence length")
            return keep & (segments[:, :, None] == segments[:, None, :]).unsqueeze(1) & causal
        else:
            raise ValueError("attention_mask must be 2D or 4D when segment_ids are used")
        uniform_rows = batch_size == 1 or bool(
            torch.equal(segments, segments[:1].expand(batch_size, -1))
        )
        if valid is not None:
            uniform_rows = uniform_rows and bool(
                torch.equal(valid, valid[:1].expand(batch_size, -1))
            )
        if not uniform_rows:
            row_segments, row_valid = segments, valid
        else:
            row_segments, row_valid = segments[:1], None if valid is None else valid[:1]
        pattern = (row_segments[:, :, None] == row_segments[:, None, :]).unsqueeze(1)
        if row_valid is None:
            return pattern & causal
        keep = row_valid[:, None, None, :] & row_valid[:, None, :, None]
        return keep & pattern & causal
