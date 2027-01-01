"""Lens attention (LensAttention)."""

from __future__ import annotations

import math
from typing import Literal, cast, overload

import torch
import torch.nn.functional as F
from torch import nn

from model.attention.common import (
    _NORM_EPS,
    CacheEntry,
    PagedAttentionUnsupported,
    PagedKVView,
    SparseBlockSelection,
    _rope_inverse_frequencies,
    is_paged_kv_view,
)
from model.attention.core import _AttentionCore
from model.attention.lens_fold import _LensFoldMixin
from model.config import ModelConfig
from model.normalization import RMSNorm
from model.recency import RecencyPrior
from model.sparse import select_blocks
from model.utils import normalize_l2


class LensAttention(_LensFoldMixin, _AttentionCore, nn.Module):
    """Angular attention with a per-head read lens over shared KV width.

    Three mechanisms replace what the stack used to inherit: rotary position,
    shared key repetition, and normalized scoring.

    * **Angular scoring.** Query and key are L2-normalized onto the unit sphere
      before every cache write, and each head carries a learned temperature. Logits
      are ``temperature_h * q_hat . k_hat``, scale-free, so Q/K don't need
      normalization to keep pre-softmax scores in range and there's no fixed
      ``1/sqrt(head_dimension)``: temperature is learned per head, initialized at
      ``sqrt(head_dimension)``.
    * **Read lens.** Cache stores ``shared_kv_heads`` shared key/value heads, but
      each query head ``h`` reads shared keys through its own learned square lens
      of size ``head_dimension`` ``A_h``: ``q'_h = A_h^T q_hat_h``. An identity
      lens reproduces plain sharing at init, and training pushes it toward the
      directions the head actually needs, so cache width remains a memory knob
      rather than a ceiling on scoring expressivity.
    * **Decay prior.** Position enters as the additive log-distance bias of
      :class:`model.recency.RecencyPrior`. Nothing rotates, and no frequency table
      ties the model to a pretrained context range.

    ``layer_position_pattern`` can switch some layers to **RoPE** (rotate query
    and key by absolute position, applied before cache write) or **NoPE** (no
    position signal), while the rest keep using the decay prior. No pattern
    declared and every layer keeps the behavior above.
    """

    def __init__(self, config: ModelConfig, layer_index: int = 0) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.shared_kv_heads = config.shared_kv_heads
        self.head_dimension = config.head_dimension
        self.kv_dimension = config.kv_dimension
        self.repetitions = self.num_heads // self.shared_kv_heads
        if self.num_heads % self.shared_kv_heads != 0:
            raise ValueError(
                f"num_heads={self.num_heads} must be divisible by "
                f"shared_kv_heads={self.shared_kv_heads}"
            )
        self.dropout = config.attention.dropout
        self.layer_index = layer_index
        self.sliding_window = config.attention.window_for_layer(layer_index)
        self.use_sliding_window = self.sliding_window is not None
        self.position_mode = config.attention.position_mode_for_layer(layer_index)
        self.use_recency = self.position_mode == "recency" and config.recency.mode != "none"
        self.rope_theta = config.attention.rope_theta
        self.softmax_scale = config.attention.softmax_scale
        self.qkv_proj = nn.Linear(
            self.hidden_size,
            (self.num_heads + 2 * self.shared_kv_heads) * self.head_dimension,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dimension,
            self.hidden_size,
            bias=config.attention_bias,
        )
        self.scoring = config.attention.scoring
        if self.scoring == "dot_product":
            self.key_lens = None
            self.lens_down = None
            self.lens_up = None
            self.log_temperature = None
            self.q_norm: RMSNorm | None = (
                RMSNorm(self.head_dimension, eps=config.rms_norm_eps)
                if config.attention.qk_norm
                else None
            )
            self.k_norm: RMSNorm | None = (
                RMSNorm(self.head_dimension, eps=config.rms_norm_eps)
                if config.attention.qk_norm
                else None
            )
            self.recency = None
            self.lens_gate = None
        else:
            lens_rank = config.attention.lens_rank
            if not config.attention.key_lens:
                self.key_lens = None
                self.lens_down = None
                self.lens_up = None
            elif lens_rank is not None and 0 < lens_rank < self.head_dimension:
                self.key_lens = None
                down = torch.empty(self.num_heads, self.head_dimension, lens_rank)
                nn.init.normal_(down, mean=0.0, std=1.0 / math.sqrt(self.head_dimension))
                self.lens_down = nn.Parameter(down)
                self.lens_up = nn.Parameter(
                    torch.zeros(self.num_heads, lens_rank, self.head_dimension)
                )
            else:
                self.key_lens = nn.Parameter(
                    torch.eye(self.head_dimension).repeat(self.num_heads, 1, 1)
                )
                self.lens_down = None
                self.lens_up = None
            self.log_temperature = nn.Parameter(
                torch.full((self.num_heads,), 0.5 * math.log(self.head_dimension))
            )
            self.recency = RecencyPrior(config.recency, self.num_heads)
            self.lens_gate = (
                nn.Parameter(torch.zeros(self.num_heads))
                if config.attention.lens_gate
                and (self.key_lens is not None or self.lens_down is not None)
                else None
            )
            self.temperature_max = config.attention.temperature_max
        self._lens_cache: tuple[tuple, tuple, tuple] | None = None
        self._ced_kv_cache: tuple[tuple[int, int], torch.Tensor, torch.Tensor] | None = None
        self._build_gating(config)
        self.ced_shared_kv = bool(
            config.ced.enabled
            and config.ced.share_global_kv
            and config.is_ced_kv_layer(layer_index)
        )
        self.ced_kv_proj: nn.Module | None = (
            nn.Linear(
                self.hidden_size,
                2 * self.kv_dimension,
                bias=config.attention_bias,
            )
            if config.ced.enabled
            and config.is_ced_kv_layer(layer_index)
            and not config.ced.share_global_kv
            else None
        )
        self.ced_value_lens: nn.Parameter | None = (
            nn.Parameter(
                torch.eye(self.head_dimension).unsqueeze(0).repeat(self.shared_kv_heads, 1, 1)
            )
            if config.ced.enabled and config.ced.value_lens and config.is_ced_kv_layer(layer_index)
            else None
        )

    def _attention_scale(self, query: torch.Tensor) -> float:
        """Logit scale.

        Learned temperature carries it in angular mode; ``1/sqrt(d)`` in
        dot-product mode.
        """

        scale = self.softmax_scale
        if scale is None:
            base = (
                1.0 / math.sqrt(self.head_dimension)
                if self.scoring in {"dot_product", "lens_dot"}
                else 1.0
            )
            scale = self.config.attention.query_pre_attn_scalar or base
        return scale

    @overload
    def _project(
        self,
        hidden_states: torch.Tensor,
        *,
        contiguous_value: bool = True,
        query_only: Literal[False] = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    @overload
    def _project(
        self,
        hidden_states: torch.Tensor,
        *,
        contiguous_value: bool = True,
        query_only: Literal[True],
    ) -> tuple[torch.Tensor, None, None]: ...

    @overload
    def _project(
        self,
        hidden_states: torch.Tensor,
        *,
        contiguous_value: bool = True,
        query_only: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]: ...

    def _project(
        self,
        hidden_states: torch.Tensor,
        *,
        contiguous_value: bool = True,
        query_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if query_only and isinstance(self.qkv_proj, nn.Linear):
            query_width = self.num_heads * self.head_dimension
            weight = self.qkv_proj.weight[:query_width]
            bias = None if self.qkv_proj.bias is None else self.qkv_proj.bias[:query_width]
            projected = F.linear(hidden_states, weight, bias)
        else:
            projected = self.qkv_proj(hidden_states)
        batch_size, sequence_length, _ = projected.shape
        head_dimension = self.head_dimension
        query_width = self.num_heads * head_dimension
        key: torch.Tensor | None
        value: torch.Tensor | None
        if query_only:
            query_part = (
                projected[..., :query_width] if projected.size(-1) != query_width else projected
            )
            query = query_part.view(
                batch_size,
                sequence_length,
                self.num_heads,
                head_dimension,
            ).transpose(1, 2)
            key = None
            value = None
        else:
            query, kv = projected.split(
                [query_width, 2 * self.shared_kv_heads * head_dimension],
                dim=-1,
            )
            query = query.view(
                batch_size,
                sequence_length,
                self.num_heads,
                head_dimension,
            ).transpose(1, 2)
            key, value = kv.view(
                batch_size,
                sequence_length,
                2,
                self.shared_kv_heads,
                head_dimension,
            ).unbind(dim=2)
        if self.scoring == "dot_product":
            if key is not None:
                key = key.transpose(1, 2)
            if self.q_norm is not None:
                query = self.q_norm(query)
            if self.k_norm is not None:
                key = self.k_norm(key)
        else:
            if self.scoring == "angular":
                query = normalize_l2(query, _NORM_EPS)
                if key is not None:
                    key = normalize_l2(key.transpose(1, 2), _NORM_EPS)
            elif key is not None:
                key = key.transpose(1, 2)
            if not torch.is_grad_enabled() and (
                self.key_lens is not None
                or self.lens_down is not None
                or self.log_temperature is not None
            ):
                folded, folded_up, base_scale = self._folded_lens(query.dtype, query.device)
                if folded_up is None:
                    if folded is not None:
                        query = query @ folded
                else:
                    assert folded is not None and folded_up is not None
                    correction = (query @ folded) @ folded_up
                    if base_scale is None:
                        query = query + correction
                    else:
                        correction.addcmul_(query, base_scale)
                        query = correction
                if folded is None and folded_up is None and base_scale is not None:
                    query = query * base_scale
            else:
                if self.key_lens is not None:
                    lensed = query @ self.key_lens.to(dtype=query.dtype, device=query.device)
                    if self.lens_gate is not None:
                        gate = torch.sigmoid(
                            self.lens_gate.to(dtype=query.dtype, device=query.device)
                        ).view(1, -1, 1, 1)
                        query = torch.lerp(query, lensed, gate)
                    else:
                        query = lensed
                elif self.lens_down is not None and self.lens_up is not None:
                    down = query @ self.lens_down.to(dtype=query.dtype, device=query.device)
                    correction = down @ self.lens_up.to(dtype=query.dtype, device=query.device)
                    if self.lens_gate is not None:
                        gate = torch.sigmoid(
                            self.lens_gate.to(dtype=query.dtype, device=query.device)
                        ).view(1, -1, 1, 1)
                        query = query + gate * correction
                    else:
                        query = query + correction
                if self.scoring == "angular" and self.log_temperature is not None:
                    temperature = torch.exp(
                        self.log_temperature.to(dtype=query.dtype, device=query.device)
                    ).clamp(max=self.temperature_max)
                    query = query * temperature.view(1, -1, 1, 1)
        value = None if value is None else value.transpose(1, 2)
        return (
            query,
            key,
            value.contiguous() if contiguous_value and value is not None else value,
        )

    def _apply_rope(self, tensor: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Rotate ``tensor`` by each token's absolute position (RoPE).

        Rotation is orthogonal, so it preserves vector norms and the ``q . k`` score
        depends only on position difference. It runs on half pairs
        (``rotate_half``) and is applied *before* cache write, so a cached key
        carries its own position's rotation and a decode step doesn't rotate
        history again.
        """

        inv_freq = _rope_inverse_frequencies(self.head_dimension, self.rope_theta).to(
            device=tensor.device
        )
        half = inv_freq.numel()
        angles = positions.to(device=tensor.device, dtype=torch.float32).unsqueeze(-1) * inv_freq
        cos = angles.cos().to(dtype=tensor.dtype).unsqueeze(1)
        sin = angles.sin().to(dtype=tensor.dtype).unsqueeze(1)
        first, second = tensor[..., :half], tensor[..., half:]
        return torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)

    def _paged_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        view: PagedKVView,
    ) -> torch.Tensor:
        """Serve a decode/prefill step straight from the paged cache.

        The view owns KV state: it attends over cached pages plus new tokens and
        concatenates them, so the layer returns no dense cache entry. The decay
        prior comes along as a per-head rate: the view knows the absolute position
        of every cached token, so it folds bias into its own online softmax one
        page at a time instead of materializing a dense distance matrix.
        """
        if self.training:
            raise PagedAttentionUnsupported(
                "paged attention is an inference path and does not apply attention dropout"
            )
        if self.config.attention.attention_type == "linear":
            raise PagedAttentionUnsupported(
                "paged attention does not support linear attention; use the dense "
                "prefix-scan path for attention_type='linear'"
            )
        window = self.sliding_window if self.use_sliding_window else None
        rates = self.recency.rates() if self.use_recency and self.recency is not None else None
        return view.attend(
            query,
            key,
            value,
            scale=self._attention_scale(query),
            window=window,
            recency_rates=rates,
            sparse=self._sparse_selection(),
        )

    def _sparse_selection(self) -> SparseBlockSelection | None:
        """Block selection a sparse paged decode runs.

        Built here, in the class owning the indexer: the paged cache can't touch
        model weights, so it receives a closure over exactly
        :func:`model.sparse.select_blocks` that the dense path calls. This is what
        keeps a paged decode selecting the same blocks as a dense decode the model
        was trained with.
        """

        indexer = self.block_indexer
        if indexer is None:
            return None
        config = self.config
        repetitions = self.repetitions

        def select(
            query: torch.Tensor,
            pooled_key: torch.Tensor,
            query_positions: torch.Tensor,
            first_position: int | None = None,
        ) -> torch.Tensor:
            return select_blocks(
                config,
                indexer,
                query,
                pooled_key,
                query_positions[0],
                pooled_key.size(2),
                repetitions,
                first_position,
            ).squeeze(1)

        return SparseBlockSelection(
            block_size=config.attention.sparse_block_size,
            select=select,
            accepts_first_position=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_value: CacheEntry | PagedKVView | None = None,
        use_cache: bool = False,
        key_offset: int = 0,
        window_applied: bool = False,
        key_starts: torch.Tensor | None = None,
        ced_kv_hidden: torch.Tensor | None = None,
        ced_kv_proj: nn.Module | None = None,
    ) -> tuple[torch.Tensor, CacheEntry | None]:
        use_ced_kv = ced_kv_hidden is not None and (
            self.ced_kv_proj is not None or self.ced_shared_kv
        )
        if use_ced_kv and is_paged_kv_view(past_key_value):
            raise PagedAttentionUnsupported("paged attention does not support CED shared KV layers")
        query, key, value = self._project(
            hidden_states,
            contiguous_value=use_cache,
            query_only=use_ced_kv,
        )
        if use_ced_kv:
            projection = ced_kv_proj if self.ced_shared_kv else self.ced_kv_proj
            if projection is None:
                raise ValueError("CED shared KV projection was not provided")
            assert ced_kv_hidden is not None
            batch, sequence_length = ced_kv_hidden.shape[:2]
            ced_input = (
                ced_kv_hidden.to(dtype=projection.weight.dtype)
                if isinstance(projection, nn.Linear)
                and ced_kv_hidden.dtype != projection.weight.dtype
                else ced_kv_hidden
            )
            fused = projection(ced_input)
            if fused.dtype != query.dtype:
                fused = fused.to(dtype=query.dtype)
            key_part, value_part = fused.split([self.kv_dimension, self.kv_dimension], -1)
            key = key_part.view(
                batch, sequence_length, self.shared_kv_heads, self.head_dimension
            ).transpose(1, 2)
            value = (
                value_part.view(batch, sequence_length, self.shared_kv_heads, self.head_dimension)
                .transpose(1, 2)
                .contiguous()
            )
            if self.scoring == "angular":
                key = normalize_l2(key, _NORM_EPS)
            if self.ced_value_lens is not None:
                value = value @ self.ced_value_lens.to(dtype=value.dtype, device=value.device)
        if key is None or value is None:
            raise ValueError("query-only projection requires a CED KV source")
        gate = self._output_gate_tensor(hidden_states)
        dense_past = (
            None if is_paged_kv_view(past_key_value) else cast(CacheEntry | None, past_key_value)
        )
        if self.position_mode == "rope":
            if is_paged_kv_view(past_key_value):
                positions = past_key_value.position_ids(
                    query.size(2),
                    device=query.device,
                    dtype=torch.long,
                )
            else:
                past_length = 0 if dense_past is None else dense_past[0].size(2)
                positions = self._query_positions(
                    query.size(2),
                    past_length + key.size(2),
                    key_offset,
                    position_ids,
                    query,
                )
            query = self._apply_rope(query, positions)
            key = self._apply_rope(key, positions)
        if is_paged_kv_view(past_key_value):
            attended = self._paged_attention(query, key, value, past_key_value)
            return self._project_output(attended, gate), None
        if dense_past is not None:
            key = torch.cat((dense_past[0], key), dim=2)
            value = torch.cat((dense_past[1], value), dim=2)
        cache = (key, value) if use_cache else None
        output = self._attention(
            query,
            key,
            value,
            attention_mask,
            dropout=self.training,
            key_offset=key_offset,
            window_applied=window_applied,
            position_ids=position_ids,
            key_starts=key_starts,
        )
        return self._project_output(output, gate), cache
