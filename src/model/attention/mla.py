"""Latent KV compressed attention (MultiHeadLatentAttention)."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from model.attention.common import (
    CacheEntry,
    PagedAttentionUnsupported,
    PagedKVView,
    is_paged_kv_view,
)
from model.attention.core import _AttentionCore
from model.config import ModelConfig
from model.normalization import RMSNorm
from model.recency import RecencyPrior


class MultiHeadLatentAttention(_AttentionCore, nn.Module):
    """Latent (compressed) KV attention whose cache keeps one latent per token.

    An optional extension (origin: DeepSeek multi-head latent attention, cited in
    ``docs/architecture_specification.md`` ), kept as the stack's compressed cache variant. Instead
    of caching one key and one value per KV head, the layer stores a single ``kv_lora_rank`` -wide
    latent plus one shared ``decoupled_head_dim`` channel. Key and value are reconstructed from
    latent via ``kv_b_proj`` each time attention runs, so the paged cache stores
    ``kv_lora_rank + decoupled_head_dim`` scalars per token per layer instead of
    ``2 * shared_kv_heads * head_dimension`` . Normalizations are applied before caching, so the
    latent is stored with nothing extra needed on read.

    Nothing rotates here: position info comes from the shared :class:`model.recency.RecencyPrior`
    like every other variant, and the decoupled channel is pure content, not a rotary slice.
    """

    def __init__(self, config: ModelConfig, layer_index: int = 0) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dimension = config.head_dimension
        self.kv_lora_rank = config.attention.kv_lora_rank
        self.decoupled_head_dim = config.attention.decoupled_head_dim
        self.content_head_dim = config.content_head_dim
        self.repetitions = 1
        self.dropout = config.attention.dropout
        self.layer_index = layer_index
        self.sliding_window = config.attention.window_for_layer(layer_index)
        self.use_sliding_window = self.sliding_window is not None
        self.position_mode = config.attention.position_mode_for_layer(layer_index)
        self.use_recency = self.position_mode == "recency" and config.recency.mode != "none"
        self.softmax_scale = config.attention.softmax_scale
        self.q_proj = nn.Linear(
            self.hidden_size,
            self.num_heads * self.head_dimension,
            bias=config.attention_bias,
        )
        self.q_norm = RMSNorm(self.head_dimension, eps=config.rms_norm_eps)
        self.kv_a_proj = nn.Linear(
            self.hidden_size,
            config.latent_kv_dimension,
            bias=config.attention_bias,
        )
        self.kv_a_norm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.content_head_dim + self.head_dimension),
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dimension,
            self.hidden_size,
            bias=config.attention_bias,
        )
        self.recency = RecencyPrior(config.recency, self.num_heads)
        self._build_gating(config)

    def _project(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dimension,
        )
        query = self.q_norm(query).transpose(1, 2)
        query_content, query_decoupled = query.split(
            [self.content_head_dim, self.decoupled_head_dim],
            dim=-1,
        )
        latent = self.kv_a_proj(hidden_states)
        compressed, key_decoupled = latent.split(
            [self.kv_lora_rank, self.decoupled_head_dim],
            dim=-1,
        )
        compressed = self.kv_a_norm(compressed)
        return (
            query_content.contiguous(),
            query_decoupled.contiguous(),
            compressed.contiguous(),
            key_decoupled.view(batch_size, 1, sequence_length, self.decoupled_head_dim),
        )

    def _reconstruct(
        self,
        compressed: torch.Tensor,
        key_decoupled: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct per-head key and value from cached latent."""

        batch_size, key_length, _ = compressed.shape
        projected = self.kv_b_proj(compressed)
        key_content, value = projected.split(
            [self.num_heads * self.content_head_dim, self.num_heads * self.head_dimension],
            dim=-1,
        )
        key_content = key_content.view(
            batch_size,
            key_length,
            self.num_heads,
            self.content_head_dim,
        ).transpose(1, 2)
        value = value.view(batch_size, key_length, self.num_heads, self.head_dimension).transpose(
            1,
            2,
        )
        key = torch.cat((key_content, key_decoupled.expand(-1, self.num_heads, -1, -1)), dim=-1)
        return key, value

    def _folded_projections(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-head key and value mappings split out of ``kv_b_proj``.

        ``kv_b_proj`` maps cached latent to per-head keys and per-head values. Scoring only needs
        the key side and output only the value side, and both can fold into small tensors: key
        mapping into query, value mapping into attention output. Attention then runs on latent
        itself, so history is never reconstructed -- that's the difference between a memory-saving
        cache and a cache that also saves the work of reading it.

        The mappings are views of weights, so they're rebuilt each call instead of cached: a
        version-keyed cache would miss a write through ``.data`` , which doesn't touch that version
        counter.
        """

        weight = self.kv_b_proj.weight
        heads = self.num_heads
        with torch.no_grad():
            key_weight, value_weight = weight.detach().split(
                [heads * self.content_head_dim, heads * self.head_dimension],
                dim=0,
            )
            folded_key = key_weight.view(heads, self.content_head_dim, -1)
            folded_value = value_weight.view(heads, self.head_dimension, -1)
        return folded_key, folded_value

    def _folded_biases(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Key and value biases of ``kv_b_proj``, split per head.

        A bias doesn't survive folding: it's a constant added to every key, shifting a head's score
        by a constant, and a constant added to every value, shifting a head's output by a constant.
        Both are added back in place instead.
        """

        bias = self.kv_b_proj.bias
        if bias is None:
            return None
        heads = self.num_heads
        with torch.no_grad():
            key_bias, value_bias = bias.detach().split(
                [heads * self.content_head_dim, heads * self.head_dimension],
                dim=0,
            )
            return (
                key_bias.view(heads, self.content_head_dim),
                value_bias.view(heads, self.head_dimension),
            )

    def _absorbed_attention(
        self,
        query_content: torch.Tensor,
        query_decoupled: torch.Tensor,
        compressed: torch.Tensor,
        key_decoupled: torch.Tensor,
        attention_mask: torch.Tensor | None,
        dropout_p: float,
        scale: float,
        key_offset: int,
        window_applied: bool,
        position_ids: torch.Tensor | None,
        key_starts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""
        Attention over the cached latent instead of over reconstructed keys.

        A head's reconstructed key is ``compressed @ W_key[h].T`` , so the score ``q . key`` is
        ``(q @ W_key[h]) . compressed`` : the key map can be absorbed into the query, which is a
        tensor the size of the query. A head's reconstructed value is
        ``compressed @ W_value[h].T`` , so the weighted sum of values is a weighted sum of
        latents followed by the value map, which is a tensor the size of the output.

        What remains is attention over one key of width ``kv_lora_rank`` per token instead of a
        key of width ``head_dimension`` per head, and it reconstructs no history at all: work
        scales with the latent width rather than with the number of heads, and decode alone
        rebuilds the entire past at each step.

        Decoupled channels are shared across heads and not in the latent, so they contribute an
        additive term to the score instead of being absorbed.
        """

        folded_key, folded_value = self._folded_projections()
        query = torch.einsum("bhqd,hdr->bhqr", query_content, folded_key.to(query_content.dtype))
        latent = compressed.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
        biases = self._folded_biases()
        key_bias: torch.Tensor | None = None
        if biases is not None:
            head_bias, value_bias = biases
            key_bias = torch.einsum(
                "bhqd,hd->bhq",
                query_content,
                head_bias.to(query_content.dtype),
            )
            attended_value_bias = value_bias
        else:
            attended_value_bias = None
        attended = self._biased_attention(
            query,
            latent,
            latent,
            attention_mask,
            dropout_p,
            scale,
            key_offset,
            window_applied,
            position_ids,
            key_starts,
            decoupled=(query_decoupled, key_decoupled),
            key_bias=key_bias,
            key_bias_scale=scale,
        )
        output = torch.einsum("bhqr,hdr->bhqd", attended, folded_value.to(attended.dtype))
        if attended_value_bias is not None:
            output = output + attended_value_bias.view(1, self.num_heads, 1, -1).to(output.dtype)
        return output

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
        if ced_kv_hidden is not None or ced_kv_proj is not None:
            raise ValueError("CED shared KV is not supported with latent (MLA) attention")
        if is_paged_kv_view(past_key_value):
            raise PagedAttentionUnsupported(
                "paged attention does not support latent (MLA) KV pages; the dense "
                "reconstruction path must be used for latent_kv_enabled models"
            )
        query_content, query_decoupled, compressed, key_decoupled = self._project(hidden_states)
        gate = self._output_gate_tensor(hidden_states)
        dense_past = cast(CacheEntry | None, past_key_value)
        if dense_past is not None:
            compressed = torch.cat((dense_past[0], compressed), dim=1)
            key_decoupled = torch.cat((dense_past[1].unsqueeze(1), key_decoupled), dim=2)
        cache = (compressed, key_decoupled.squeeze(1)) if use_cache else None
        if self._can_absorb(attention_mask, window_applied):
            output = self._absorbed_attention(
                query_content,
                query_decoupled,
                compressed,
                key_decoupled,
                attention_mask,
                dropout_p=self.dropout if self.training else 0.0,
                scale=self._attention_scale_for_dim(self.head_dimension),
                key_offset=key_offset,
                window_applied=window_applied,
                position_ids=position_ids,
                key_starts=key_starts,
            )
        else:
            key, value = self._reconstruct(compressed, key_decoupled)
            query = torch.cat((query_content, query_decoupled), dim=-1)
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

    def _can_absorb(self, attention_mask: torch.Tensor | None, window_applied: bool) -> bool:
        r"""
        Whether the absorbed path can serve this call.

        The absorbed path runs dense causal attention with fused reduction bias baked into the
        mask, which is the stack default. A sliding window narrows keys to a preceding range,
        and that range is a property of the reconstructed key's position, so that case keeps
        reconstruction.
        """

        if torch.is_grad_enabled():
            return False
        if self.use_sliding_window:
            return False
        if self.config.attention.attention_type == "linear" or self.block_indexer is not None:
            return False
        if window_applied and attention_mask is not None and attention_mask.dim() != 4:
            return False
        return True
