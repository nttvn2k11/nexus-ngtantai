r"""Attention kernel paths (SDPA, manual, sliding window, recency) for _AttentionCore."""

import torch
from torch import nn

from model.attention.common import (
    _LINEAR_ATTENTION_CHUNK_SIZE,
    _LOCAL_ATTENTION_TILE,
    _RECENCY_QUERY_TILE,
    _causal_keep,
)
from model.attention.state import _AttentionMixinState
from model.recency import RecencyPrior


def _sdpa_supports_gqa() -> bool:
    r"""Whether this PyTorch build exposes ``enable_gqa`` on SDPA.

    The argument landed in PyTorch 2.5. Older builds must keep the explicit K/V
    expansion path, so probe the version instead of catching a ``TypeError`` from
    a real attention call.
    """

    version = getattr(torch, "__version__", "")
    try:
        major, minor = (int(part) for part in version.split("+")[0].split(".")[:2])
    except ValueError:
        return False
    return (major, minor) >= (2, 5)


class _AttentionKernelsMixin(_AttentionMixinState):
    def _biased_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        dropout_p: float,
        scale: float,
        key_offset: int,
        window_applied: bool,
        position_ids: torch.Tensor | None,
        key_starts: torch.Tensor | None = None,
        decoupled: tuple[torch.Tensor, torch.Tensor] | None = None,
        key_bias: torch.Tensor | None = None,
        key_bias_scale: float = 1.0,
    ) -> torch.Tensor:
        r"""Dispatch a decode step to the single-query fast path when it is exact.

        The tiled path below is the general implementation. A decode step with one
        query, no padding/window/key-gathering mask, and no extra bias terms only
        needs the recency bias for the keys in front of that query, which is a
        function of the relative distance alone. Taking that path avoids building
        the per-tile query positions and key ranges and the full additive mask,
        which dominates a single-token step on short contexts.
        """
        if (
            query.size(2) == 1
            and attention_mask is None
            and not window_applied
            and not self.use_sliding_window
            and key_starts is None
            and decoupled is None
            and key_bias is None
            and dropout_p == 0.0
            and not self.training
            and key.size(2) > 0
        ):
            return self._biased_attention_single_query(
                query, key, value, scale, key_offset, position_ids
            )
        return self._biased_attention_tiled(
            query,
            key,
            value,
            attention_mask,
            dropout_p,
            scale,
            key_offset,
            window_applied,
            position_ids,
            key_starts,
            decoupled,
            key_bias,
            key_bias_scale,
        )

    def _biased_attention_single_query(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scale: float,
        key_offset: int,
        position_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        r"""Recency attention for one query against ``key``.

        The query is the last key in the common dense/decode case, so key ``i``
        sits at distance ``key_length - 1 - i``. When explicit positions are
        available they are used directly, which keeps this path valid for a
        single-token chunk whose absolute position is not zero-based. The bias
        is a vector (or one row per batch element) over the key axis, rebuilt
        once instead of a tiled ``[batch, heads, 1, keys]`` mask.
        """
        key_length = key.size(2)
        assert self.recency is not None
        rates = self.recency.rates().to(device=query.device, dtype=torch.float32)
        if position_ids is None:
            distances = torch.log1p(
                torch.arange(key_length - 1, -1, -1, device=query.device, dtype=torch.float32)
            )
            distance = distances.view(1, 1, 1, key_length)
        else:
            positions = position_ids.to(device=query.device, dtype=torch.float32)
            if positions.dim() == 1:
                positions = positions[None, :].expand(query.size(0), -1)
            query_positions = positions[:, :1]
            key_positions = (
                torch.arange(key_length, device=query.device, dtype=torch.float32) + key_offset
            )
            distance = (query_positions - key_positions).clamp_min(0.0).log1p()
            distance = distance.view(query.size(0), 1, 1, key_length)
        additive = (-rates.view(1, -1, 1, 1) * distance).to(query.dtype)
        return self._sdpa(query, key, value, additive, 0.0, scale, is_causal=False)

    def _biased_attention_tiled(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        dropout_p: float,
        scale: float,
        key_offset: int,
        window_applied: bool,
        position_ids: torch.Tensor | None,
        key_starts: torch.Tensor | None = None,
        decoupled: tuple[torch.Tensor, torch.Tensor] | None = None,
        key_bias: torch.Tensor | None = None,
        key_bias_scale: float = 1.0,
    ) -> torch.Tensor:
        r"""
        Dense softmax attention with fused reduction bias baked into the mask.

        Bias is materialized one query row at a time, so a long prefill never holds a full float
        ``[batch, heads, queries, keys]`` tensor. Each row's mask is an additive float mask
        (``0`` where kept, ``-inf`` where blocked) with ``-rate * log1p(distance)`` of the fused
        prior added on: the form fused kernels take in place of the causal flag. A call narrows
        keys to a window around the current row, so the temporary tensor still scales with the
        window.

        ``decoupled`` carries the query and key parts of a channel shared across heads and not
        in the keys: its contribution to the score is an additive term, computed per row so that
        the full ``[batch, heads, queries, keys]`` product is never held.

        Scores and bias are cast to ``query.dtype`` for the SDPA call, while the paged cache
        path keeps both in float32; expect small deviations between paged and dense with an
        fp16/bf16 cache.
        """

        query_length = query.size(2)
        key_length = key.size(2)
        assert self.recency is not None
        if not self.config.attention.use_flash_attention:
            key, value = self._expand_kv(key, value)
        rates = self.recency.rates().to(device=query.device, dtype=torch.float32)
        query_positions = self._query_positions(
            query_length,
            key_length,
            key_offset,
            position_ids,
            query,
        )
        index_offset = key_length - query_length
        outputs: list[torch.Tensor] = []
        for start in range(0, query_length, _RECENCY_QUERY_TILE):
            stop = min(query_length, start + _RECENCY_QUERY_TILE)
            unmasked = (
                attention_mask is None
                and not window_applied
                and not self.use_sliding_window
                and key_starts is None
                and key_length > 0
                and index_offset + start >= key_length - 1
            )
            if unmasked:
                keep: torch.Tensor | None = None
                first_key, last_key = 0, key_length
            else:
                keep, first_key, last_key = self._tile_keep(
                    attention_mask,
                    query_start=start,
                    query_stop=stop,
                    query_length=query_length,
                    key_length=key_length,
                    key_offset=key_offset,
                    window_applied=window_applied,
                    device=query.device,
                    key_starts=key_starts,
                )
            if key_starts is not None:
                key_positions = torch.arange(
                    first_key,
                    last_key,
                    device=query.device,
                ) + key_starts.to(device=query.device, dtype=torch.long).view(-1, 1)
            else:
                key_positions = torch.arange(first_key, last_key, device=query.device) + key_offset
            distance = RecencyPrior.log_distance(
                query_positions[:, start:stop],
                key_positions,
                dtype=torch.float32,
            )
            additive = (-rates.view(1, -1, 1, 1) * distance.unsqueeze(1)).to(query.dtype)
            if decoupled is not None:
                decoupled_query, decoupled_key = decoupled
                contribution = torch.matmul(
                    decoupled_query[:, :, start:stop].to(torch.float32),
                    decoupled_key[:, :, first_key:last_key].to(torch.float32).transpose(-2, -1),
                )
                additive = additive + (contribution * scale).to(additive.dtype)
            if key_bias is not None:
                additive = additive + (key_bias[:, :, start:stop] * key_bias_scale).to(
                    additive.dtype
                ).unsqueeze(-1)
            if keep is not None:
                additive = additive.masked_fill_(~keep, float("-inf"))
            outputs.append(
                self._sdpa(
                    query[:, :, start:stop],
                    key[:, :, first_key:last_key],
                    value[:, :, first_key:last_key],
                    additive,
                    dropout_p,
                    scale,
                    is_causal=False,
                )
            )
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)

    def _attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        dropout: bool,
        key_offset: int = 0,
        window_applied: bool = False,
        position_ids: torch.Tensor | None = None,
        key_starts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query_length = query.size(2)
        key_length = key.size(2)
        query_offset = key_length - query_length
        scale = self._attention_scale(query)
        dropout_p = self.dropout if dropout else 0.0
        if self.use_recency:
            return self._biased_attention(
                query,
                key,
                value,
                attention_mask,
                dropout_p,
                scale,
                key_offset,
                window_applied,
                position_ids,
                key_starts,
            )
        if self.block_indexer is not None:
            return self._sparse_attention(
                query,
                key,
                value,
                attention_mask,
                dropout_p,
                key_offset=key_offset,
                position_ids=position_ids,
                key_starts=key_starts,
            )
        if self.config.attention.attention_type == "linear":
            return self._linear_attention(
                query,
                key,
                value,
                query_length,
                key_length,
                attention_mask,
            )
        if window_applied and attention_mask is not None and attention_mask.dim() != 4:
            raise ValueError(
                "window_applied=True requires a 4D attention mask "
                f"of shape [batch, 1, queries, keys], got {tuple(attention_mask.shape)}"
            )
        if self.use_sliding_window and (
            attention_mask is None or (attention_mask.dim() in (2, 3) and not window_applied)
        ):
            return self._local_attention(
                query,
                key,
                value,
                self.sliding_window or key_length,
                scale,
                dropout_p,
                attention_mask,
                key_offset,
            )
        if (
            not self.use_sliding_window
            and attention_mask is None
            and query_length == 1
            and key_length > 1
        ):
            return self._sdpa(query, key, value, None, dropout_p, scale, is_causal=False)
        if self.use_sliding_window:
            window = self.sliding_window or key_length
            keep = self._sliding_window_keep(
                query_length,
                key_length,
                window,
                query.device,
                key_offset,
            )
            if window_applied:
                assert attention_mask is not None
                keep = attention_mask.to(device=query.device, dtype=torch.bool)
                return self._manual_attention(query, key, value, ~keep, scale, dropout_p)
            if attention_mask is not None:
                mask = attention_mask.to(device=query.device, dtype=torch.bool)
                if mask.dim() == 4:
                    keep = keep & mask
                else:
                    keep = keep & self._padding_keep(mask, query_length, key_length)
            return self._manual_attention(query, key, value, ~keep, scale, dropout_p)

        if attention_mask is None:
            if query_length == key_length:
                try:
                    return self._sdpa(query, key, value, None, dropout_p, scale, is_causal=True)
                except (RuntimeError, NotImplementedError, TypeError):
                    causal_keep = _causal_keep(query_length, key_length, query_offset, query.device)
                    return self._manual_attention(query, key, value, ~causal_keep, scale, dropout_p)
            causal_keep = _causal_keep(query_length, key_length, query_offset, query.device)
            keep = causal_keep
        else:
            mask = attention_mask.to(device=query.device, dtype=torch.bool)
            if mask.dim() == 4:
                keep = mask
            else:
                causal_keep = _causal_keep(query_length, key_length, query_offset, query.device)
                keep = causal_keep & self._padding_keep(mask, query_length, key_length)
        try:
            return self._sdpa(query, key, value, keep, dropout_p, scale, is_causal=False)
        except (RuntimeError, NotImplementedError, TypeError):
            return self._manual_attention(query, key, value, ~keep, scale, dropout_p)

    def _local_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        window: int,
        scale: float,
        dropout_p: float,
        attention_mask: torch.Tensor | None = None,
        key_offset: int = 0,
    ) -> torch.Tensor:
        r"""Causal sliding-window attention without a full second mask."""
        query_length, key_length = query.size(2), key.size(2)
        key, value = self._expand_kv(key, value)
        outputs = []
        for start in range(0, query_length, _LOCAL_ATTENTION_TILE):
            stop = min(query_length, start + _LOCAL_ATTENTION_TILE)
            index_offset = key_length - query_length
            query_offset = key_offset + index_offset
            first_key = max(0, start + index_offset - window)
            last_key = min(key_length, stop + index_offset)
            q_positions = torch.arange(start, stop, device=query.device) + query_offset
            k_positions = torch.arange(first_key, last_key, device=query.device) + key_offset
            keep = (k_positions[None, :] <= q_positions[:, None]) & (
                k_positions[None, :] >= q_positions[:, None] - window
            )
            keep = keep.view(1, 1, stop - start, last_key - first_key)
            if attention_mask is not None:
                mask = self._padding_keep(
                    attention_mask.to(device=query.device, dtype=torch.bool),
                    query_length,
                    key_length,
                )
                if mask.size(2) > 1:
                    mask = mask[:, :, start:stop, :]
                keep = keep & mask[:, :, :, first_key:last_key]
            outputs.append(
                self._sdpa(
                    query[:, :, start:stop],
                    key[:, :, first_key:last_key],
                    value[:, :, first_key:last_key],
                    keep,
                    dropout_p,
                    scale,
                    is_causal=False,
                )
            )
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)

    def _linear_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        query_length: int,
        key_length: int,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""
        Causal linear attention kernel using prefix sums (linear in the number of tokens).

        The positive feature map ``elu(x)+1`` turns softmax attention into a normalized
        associative recall. The KV state is accumulated once over the whole sequence; with
        decode using a cache, the last query rows are selected after the prefix scan. This
        deliberately trades exact softmax attention for O(N) prefill memory and compute.
        """
        key, value = self._expand_kv(key, value)
        phi_q = nn.functional.elu(query.float().clamp(-10.0, 10.0)) + 1.0
        phi_k = nn.functional.elu(key.float().clamp(-10.0, 10.0)) + 1.0
        values = value.float()
        if attention_mask is not None:
            keep = self._padding_keep(attention_mask, query_length, key_length).to(
                device=query.device,
                dtype=torch.bool,
            )
            if keep.size(2) != 1:
                raise ValueError("linear attention requires a key-only padding mask")
            key_keep = keep[:, :, 0, :].unsqueeze(-1)
            phi_k = phi_k * key_keep
            values = values * key_keep
        state = torch.zeros(
            query.size(0),
            query.size(1),
            query.size(-1),
            values.size(-1),
            device=query.device,
            dtype=torch.float32,
        )
        normalizer_state = phi_k.new_zeros((phi_k.size(0), phi_k.size(1), phi_k.size(-1)))
        outputs = []
        query_offset = key_length - query_length
        for start in range(0, key_length, _LINEAR_ATTENTION_CHUNK_SIZE):
            stop = min(key_length, start + _LINEAR_ATTENTION_CHUNK_SIZE)
            k_chunk = phi_k[:, :, start:stop]
            v_chunk = values[:, :, start:stop]
            q_start = max(0, start - query_offset)
            q_stop = min(query_length, stop - query_offset)
            if q_start >= q_stop:
                state = state + torch.matmul(k_chunk.transpose(-2, -1), v_chunk)
                normalizer_state = normalizer_state + k_chunk.sum(dim=2)
                continue
            local_kv = torch.cumsum(k_chunk.unsqueeze(-1) * v_chunk.unsqueeze(-2), dim=2)
            local_norm = torch.cumsum(k_chunk, dim=2)
            q_positions = torch.arange(
                q_start + query_offset,
                q_stop + query_offset,
                device=query.device,
            )
            local_indices = q_positions - start
            prefix_kv = state.unsqueeze(2) + local_kv.index_select(2, local_indices)
            prefix_norm = normalizer_state.unsqueeze(2) + local_norm.index_select(2, local_indices)
            q_chunk = phi_q[:, :, q_start:q_stop]
            numer = torch.matmul(q_chunk.unsqueeze(-2), prefix_kv).squeeze(-2)
            denom = (q_chunk * prefix_norm).sum(dim=-1, keepdim=True)
            outputs.append((q_start, numer / denom.clamp_min(torch.finfo(torch.float32).eps)))
            state = state + local_kv[:, :, -1]
            normalizer_state = normalizer_state + local_norm[:, :, -1]
        if outputs:
            output = torch.cat([item[1] for item in outputs], dim=2)
        else:
            output = phi_q.new_empty(query.shape)
        return output.to(dtype=query.dtype)

    @staticmethod
    def _padding_keep(
        attention_mask: torch.Tensor,
        query_length: int,
        key_length: int,
    ) -> torch.Tensor:
        r"""
        Convert a 1D/2D/3D valid mask into a broadcastable keep mask.

        The public convention (shared with the trainer, the collate function, and the inference
        engine) is ``True`` /``1`` for real tokens and ``False`` /``0`` for padding. A mask that
        covers only the current query window is aligned to the nearest keys so that it still
        matches a key sequence that has been cached and extended.
        """

        mask = attention_mask
        already_4d = mask.dim() == 4
        if mask.dim() == 1:
            mask = mask[None, None, None, :]
        elif mask.dim() == 2:
            mask = mask[:, None, None, :]
        elif mask.dim() == 3:
            mask = mask[:, None, :, :]
        elif not already_4d:
            raise ValueError("attention_mask must have 1, 2, 3, or 4 dimensions")
        if already_4d:
            if mask.size(-1) != key_length:
                raise ValueError(
                    f"attention_mask last dimension {mask.size(-1)} does not match "
                    f"key length {key_length}"
                )
            return mask
        if mask.size(-1) == query_length and query_length != key_length:
            mask = nn.functional.pad(mask, (key_length - query_length, 0), value=True)
        if mask.size(-1) != key_length:
            raise ValueError(
                f"attention_mask last dimension {mask.size(-1)} does not match "
                f"key length {key_length}"
            )
        return mask

    @staticmethod
    def _sliding_window_keep(
        query_length: int,
        key_length: int,
        window: int,
        device: torch.device,
        key_offset: int = 0,
    ) -> torch.Tensor:
        query_positions = torch.arange(query_length, device=device) + (
            key_offset + key_length - query_length
        )
        key_positions = torch.arange(key_length, device=device) + key_offset
        causal = key_positions[None, :] <= query_positions[:, None]
        local = (query_positions[:, None] - key_positions[None, :]).abs() <= window
        return (causal & local).view(1, 1, query_length, key_length)

    def _sdpa(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        keep: torch.Tensor | None,
        dropout_p: float,
        scale: float,
        *,
        is_causal: bool,
    ) -> torch.Tensor:
        r"""Run SDPA, preferring a kernel that understands grouped-query before repeating K/V."""

        if not self.config.attention.use_flash_attention:
            if keep is None:
                if is_causal:
                    blocked = ~_causal_keep(
                        query.size(2),
                        key.size(2),
                        key.size(2) - query.size(2),
                        query.device,
                    )
                else:
                    blocked = torch.zeros(
                        (1, 1, query.size(2), key.size(2)),
                        dtype=torch.bool,
                        device=query.device,
                    )
            elif keep.dtype == torch.bool:
                blocked = ~keep
            else:
                blocked = keep
            return self._manual_attention(query, key, value, blocked, scale, dropout_p)

        use_gqa = (
            self.repetitions > 1
            and key.size(1) != self.num_heads
            and self.num_heads % key.size(1) == 0
            and _sdpa_supports_gqa()
        )
        if not use_gqa:
            key, value = self._expand_kv(key, value)
        if use_gqa:
            return nn.functional.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=keep,
                dropout_p=dropout_p,
                scale=scale,
                is_causal=is_causal,
                enable_gqa=True,
            )
        return nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=keep,
            dropout_p=dropout_p,
            scale=scale,
            is_causal=is_causal,
        )

    def _manual_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        blocked: torch.Tensor,
        scale: float,
        dropout_p: float,
    ) -> torch.Tensor:
        r"""
        Numerically stable fallback path when no fused kernel is available.

        ``blocked`` is either a boolean mask (True = blocked) or an additive float mask built by
        the reduction path (``-inf`` where blocked, the prior value elsewhere).

        The score matrix is the largest temporary tensor at prefill length, so the in-place
        writes into buffers owned by this call are done in place: ``scores`` is this call's own
        ``matmul`` product. The empty-row rule is an exception -- it overwrites the softmax
        output itself, which ``SoftmaxBackward`` reads -- and it is kept out of place.
        """

        key, value = self._expand_kv(key, value)
        scores = torch.matmul(query, key.transpose(-2, -1)) * scale
        if blocked.dtype == torch.bool:
            empty_rows = blocked.all(dim=-1, keepdim=True)
            scores.masked_fill_(blocked, torch.finfo(scores.dtype).min)
        else:
            empty_rows = blocked.amax(dim=-1, keepdim=True) <= torch.finfo(scores.dtype).min
            scores.add_(blocked.to(scores.dtype))
        scores = scores.masked_fill(empty_rows, 0.0)
        probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        probabilities = probabilities.masked_fill(empty_rows, 0.0)
        probabilities = nn.functional.dropout(probabilities, p=dropout_p)
        return torch.matmul(probabilities, value)
