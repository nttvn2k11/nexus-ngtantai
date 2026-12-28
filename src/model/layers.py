r"""Decoder layers and the Transformer stack."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import nn

from model.attention import AttentionBlock, CacheEntry
from model.config import ModelConfig
from model.gating import ResidualScale
from model.moe.moe import Expert, MoEMLP
from model.normalization import residual_norm
from model.ssm import StateSpaceBlock


def _scaled(module: nn.Module | None, value: torch.Tensor) -> torch.Tensor:
    r"""Apply an optional residual scale; ``None`` means a scale of exactly one."""

    return value if module is None else module.forward(value)


@dataclass
class TransformerOutput:
    logits: torch.Tensor
    past_key_values: list[CacheEntry] | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    loss: torch.Tensor | None = None
    ce_loss: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    router_logits: tuple[torch.Tensor, ...] | None = None
    prototype_repulsion: torch.Tensor | None = None
    load_balance_loss: torch.Tensor | None = None
    indexer_aux_loss: torch.Tensor | None = None
    mtp_logits: tuple[torch.Tensor, ...] | None = None
    mtp_loss: torch.Tensor | None = None


def _state_keep_mask(
    attention_mask: torch.Tensor | None,
    sequence_length: int,
) -> torch.Tensor | None:
    r"""
    Per-token validity of the current chunk, shape ``[batch, sequence]``.

    The mask convention is the one the attention layers used: ``1`` or ``True`` marks a real
    token and ``0`` or ``False`` marks padding, at any broadcast shape (``[s]``, ``[batch, s]``
    , ``[batch, 1, s]`` ) or as a full mask ``[batch, heads, queries, keys]`` . A full mask is
    read along the diagonal, i.e. the query's own token, and a key-only mask is read on the
    trailing columns, which is what makes a decode step joining the cache and a full prefill
    give the same result. Unsupported rank returns ``None`` so the scan runs unmasked instead of
    guessing a layout.
    """

    if attention_mask is None:
        return None
    validity = attention_mask != 0
    if validity.dim() == 4:
        if validity.size(2) == 1:
            return validity[:, 0, 0, -sequence_length:]
        return validity.diagonal(dim1=-2, dim2=-1)[:, 0, -sequence_length:]
    if validity.dim() == 2:
        return validity[:, -sequence_length:]
    if validity.dim() == 1:
        return validity[-sequence_length:].unsqueeze(0)
    if validity.dim() == 3:
        if validity.size(1) == 1:
            return validity[:, 0, -sequence_length:]
        return validity.diagonal(dim1=-2, dim2=-1)[:, -sequence_length:]
    return None


class DecoderLayer(nn.Module):
    r"""
    A decoder block.

    When ``ssm_layer_step`` is set, some layers contain a selective state-space child block
    instead of attention. Those layers have no separate feed-forward and cache a recall state
    instead of key/value history; everything else of the block, including the cache slot and how
    residuals are handled, is identical to an attention layer.
    """

    def __init__(self, config: ModelConfig, layer_index: int = 0) -> None:
        super().__init__()
        self.config = config
        self.layer_index = layer_index
        self.is_ssm = config.is_ssm_layer(layer_index)
        self.attention: nn.Module = (
            StateSpaceBlock(config) if self.is_ssm else AttentionBlock(config, layer_index)
        )
        self.is_sparse_moe = config.is_sparse_layer(layer_index)
        self.parallel_residual = config.parallel_residual
        self.normalized_residual_stream = config.normalized_residual_stream
        self.mlp: nn.Module | None = None
        self.ffn_residual_scale: nn.Module | None = None
        self.post_attention_norm: nn.Module | None = None
        self.pre_mlp_norm: nn.Module | None = None
        self.post_mlp_norm: nn.Module | None = None
        if not self.is_ssm:
            if not self.parallel_residual:
                self.post_attention_norm = residual_norm(
                    config.norm_style,
                    config.hidden_size,
                    config.rms_norm_eps,
                    offset=config.norm_offset,
                )
            if self.normalized_residual_stream:
                self.pre_mlp_norm = residual_norm(
                    "plain",
                    config.hidden_size,
                    config.rms_norm_eps,
                    offset=config.norm_offset,
                )
                self.post_mlp_norm = residual_norm(
                    "plain",
                    config.hidden_size,
                    config.rms_norm_eps,
                    offset=config.norm_offset,
                )
            self.ffn_residual_scale = (
                ResidualScale(config.hidden_size) if config.residual_scale else None
            )
            if self.is_sparse_moe:
                self.mlp = MoEMLP(
                    config.hidden_size,
                    config.moe.moe_intermediate_size or config.intermediate_size,
                    config.moe.num_experts,
                    num_experts_per_tok=config.moe.num_experts_per_tok,
                    normalize_expert_weights=config.moe.normalize_expert_weights,
                    output_router_logits=config.moe.output_router_logits,
                    encode_active_fraction=config.moe.encode_active_fraction,
                    decode_active_fraction=config.moe.decode_active_fraction,
                    router_jitter=config.moe.router_jitter,
                    route_mode=config.moe.route_mode,
                    route_bias_enable=config.moe.route_bias_enable,
                    route_bias_rate=config.moe.route_bias_rate,
                    route_bias_init=config.moe.route_bias_init,
                    route_bias_mode=config.moe.route_bias_mode,
                    group_size=config.moe.group_size,
                    expert_choice_capacity_factor=config.moe.expert_choice_capacity_factor,
                    shared_expert=config.moe.shared_expert,
                    shared_expert_intermediate_size=config.moe.shared_expert_intermediate_size,
                    shared_expert_gate=config.moe.shared_expert_gate,
                    shared_expert_gate_init=config.moe.shared_expert_gate_init,
                    shared_expert_skip_threshold=config.moe.shared_expert_skip_threshold,
                    dense_equivalent_fast_path=config.moe.dense_equivalent_fast_path,
                    dense_equivalent_min_tokens=config.moe.dense_equivalent_min_tokens,
                    activation=config.activation,
                    bias=config.mlp_bias,
                )
            else:
                self.mlp = Expert(
                    config.hidden_size,
                    config.intermediate_size,
                    activation=config.activation,
                    bias=config.mlp_bias,
                )
        self.residual_dropout = nn.Dropout(config.residual_dropout)
        object.__setattr__(self, "_fast_mlp", self.mlp)
        object.__setattr__(self, "_fast_attention", self.attention)
        object.__setattr__(self, "_fast_post_norm", self.post_attention_norm)
        object.__setattr__(self, "_fast_pre_mlp", self.pre_mlp_norm)
        object.__setattr__(self, "_fast_post_mlp", self.post_mlp_norm)
        object.__setattr__(self, "_fast_ffn_scale", self.ffn_residual_scale)

    _FAST_ATTRS = {
        "mlp": "_fast_mlp",
        "attention": "_fast_attention",
        "post_attention_norm": "_fast_post_norm",
        "pre_mlp_norm": "_fast_pre_mlp",
        "post_mlp_norm": "_fast_post_mlp",
        "ffn_residual_scale": "_fast_ffn_scale",
    }

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        fast_name = self._FAST_ATTRS.get(name)
        if fast_name is not None:
            object.__setattr__(self, fast_name, value)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_value: CacheEntry | None = None,
        use_cache: bool = False,
        is_prefill: bool | None = None,
        output_router_logits: bool | None = None,
        return_router_outputs: bool = False,
        key_offset: int = 0,
        window_applied: bool = False,
        key_starts: torch.Tensor | None = None,
        ced_kv_hidden: torch.Tensor | None = None,
        ced_kv_proj: nn.Module | None = None,
    ) -> (
        tuple[torch.Tensor, CacheEntry | None]
        | tuple[torch.Tensor, CacheEntry | None, torch.Tensor | None, torch.Tensor | None]
    ):
        attention = cast(nn.Module, self._fast_attention)
        if self.is_ssm:
            keep = _state_keep_mask(attention_mask, hidden_states.size(1))
            hidden_states, cache = cast(
                tuple[torch.Tensor, CacheEntry | None],
                attention.forward(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    use_cache=use_cache,
                    keep=keep,
                ),
            )
            return (
                (hidden_states, cache, None, None)
                if return_router_outputs
                else (
                    hidden_states,
                    cache,
                )
            )
        layer_router_logits: torch.Tensor | None = None
        layer_prototype_repulsion: torch.Tensor | None = None
        residual = hidden_states
        if self.parallel_residual:
            block = cast(AttentionBlock, attention)
            residual = hidden_states
            mlp_input = block.pre_norm(hidden_states)
            attention_output, cache = block.attend_normed(
                mlp_input,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                use_cache=use_cache,
                key_offset=key_offset,
                window_applied=window_applied,
                key_starts=key_starts,
                ced_kv_hidden=ced_kv_hidden,
                ced_kv_proj=ced_kv_proj,
            )
        else:
            if self.normalized_residual_stream:
                block = cast(AttentionBlock, attention)
                attention_delta, cache = block.attend_normed(
                    block.pre_norm(hidden_states),
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    use_cache=use_cache,
                    key_offset=key_offset,
                    window_applied=window_applied,
                    key_starts=key_starts,
                    ced_kv_hidden=ced_kv_hidden,
                    ced_kv_proj=ced_kv_proj,
                )
                post_norm = cast(nn.Module, self._fast_post_norm)
                attention_output = hidden_states + post_norm.forward(attention_delta)
                mlp_input = cast(nn.Module, self._fast_pre_mlp).forward(attention_output)
            else:
                attention_output, cache = attention.forward(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    use_cache=use_cache,
                    key_offset=key_offset,
                    window_applied=window_applied,
                    key_starts=key_starts,
                    ced_kv_hidden=ced_kv_hidden,
                    ced_kv_proj=ced_kv_proj,
                )
                post_norm = cast(nn.Module, self._fast_post_norm)
                mlp_input = post_norm.forward(attention_output)
        if self.is_sparse_moe:
            sparse_mlp = cast(MoEMLP, self._fast_mlp)
            mlp_output = sparse_mlp.forward(
                mlp_input,
                is_prefill=is_prefill,
                attention_mask=attention_mask,
                output_router_logits=output_router_logits,
            )
            layer_router_logits = sparse_mlp.last_router_logits
            layer_prototype_repulsion = sparse_mlp.last_prototype_repulsion
        else:
            dense_mlp = cast(nn.Module, self._fast_mlp)
            mlp_output = dense_mlp.forward(mlp_input)
        if self.normalized_residual_stream:
            mlp_output = cast(nn.Module, self._fast_post_mlp).forward(mlp_output)
        if self.training:
            mlp_output = self.residual_dropout(mlp_output)
        ffn_scale = cast(nn.Module | None, self._fast_ffn_scale)
        if self.parallel_residual:
            block = cast(AttentionBlock, attention)
            hidden_states = (
                residual + block.scale_residual(attention_output) + _scaled(ffn_scale, mlp_output)
            )
        else:
            hidden_states = attention_output + _scaled(ffn_scale, mlp_output)
        if return_router_outputs:
            return hidden_states, cache, layer_router_logits, layer_prototype_repulsion
        return hidden_states, cache


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            DecoderLayer(config, layer_index) for layer_index in range(config.num_layers)
        )
        self.ced_kv_proj: nn.Module | None = (
            nn.Linear(
                config.hidden_size,
                2 * config.kv_dimension,
                bias=config.attention_bias,
            )
            if config.ced.enabled and config.ced.share_global_kv
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Sequence[CacheEntry] | None = None,
        use_cache: bool = False,
        is_prefill: bool | None = None,
        output_router_logits: bool | None = None,
        key_offset: int = 0,
        window_applied: bool = False,
        key_starts: torch.Tensor | None = None,
    ) -> TransformerOutput:
        cache_values: list[CacheEntry] | None = [] if use_cache else None
        router_logits: list[torch.Tensor] = []
        prototype_repulsions: list[torch.Tensor] = []
        indexer_aux_losses: list[torch.Tensor] = []
        load_balances: list[torch.Tensor] = []
        ced_encoder_hidden: torch.Tensor | None = None
        for index, layer in enumerate(self.layers):
            past = past_key_values[index] if past_key_values else None
            ced_kv_hidden = (
                ced_encoder_hidden
                if self.config.is_ced_kv_layer(index) and ced_encoder_hidden is not None
                else None
            )
            hidden_states, cache, layer_router_logits, layer_prototype_repulsion = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past,
                use_cache=use_cache,
                is_prefill=is_prefill,
                output_router_logits=output_router_logits,
                return_router_outputs=True,
                key_offset=key_offset,
                window_applied=window_applied,
                key_starts=key_starts,
                ced_kv_hidden=ced_kv_hidden,
                ced_kv_proj=self.ced_kv_proj,
            )
            if self.config.ced.enabled and index + 1 == self.config.encoder_layers:
                ced_encoder_hidden = hidden_states
            if cache_values is not None and cache is not None:
                cache_values.append(cache)
            if layer_router_logits is not None:
                router_logits.append(layer_router_logits)
            if layer_prototype_repulsion is not None:
                prototype_repulsions.append(layer_prototype_repulsion)
            indexer_loss = _layer_indexer_loss(layer)
            if indexer_loss is not None:
                indexer_aux_losses.append(indexer_loss)
            layer_balance = _layer_load_balance(layer)
            if layer_balance is not None:
                load_balances.append(layer_balance)
        prototype_repulsion = (
            torch.stack(prototype_repulsions).mean() if prototype_repulsions else None
        )
        indexer_aux_loss = torch.stack(indexer_aux_losses).mean() if indexer_aux_losses else None
        load_balance_loss = torch.stack(load_balances).sum() if load_balances else None
        return TransformerOutput(
            logits=hidden_states,
            past_key_values=cache_values,
            router_logits=tuple(router_logits) if router_logits else None,
            prototype_repulsion=prototype_repulsion,
            load_balance_loss=load_balance_loss,
            indexer_aux_loss=indexer_aux_loss,
        )


def _layer_load_balance(layer: nn.Module) -> torch.Tensor | None:
    r"""
    The differentiable load balance of an MoE layer, or ``None`` if the layer is not sparse.

    Only reads tensors the layer published during the forward pass just run; it does not
    recompute them, so an eval layer (or a layer with contained routing that does not measure
    load) contributes no term to the auxiliary loss.
    """

    mlp = getattr(layer, "_fast_mlp", None)
    if mlp is None:
        mlp = getattr(layer, "mlp", None)
    balance = getattr(mlp, "last_load_balance_tensor", None)
    return balance if isinstance(balance, torch.Tensor) else None


def _layer_indexer_loss(layer: nn.Module) -> torch.Tensor | None:
    r"""The indexer loss for a layer, or ``None`` when the layer has no sparse indexer."""

    inner = getattr(layer, "_fast_attention", None)
    if inner is None:
        inner = getattr(layer, "attention", None)
    attention = getattr(inner, "_fast_attention", None)
    if attention is None:
        attention = getattr(inner, "attention", None)
    loss = getattr(attention, "last_indexer_loss", None)
    return loss if isinstance(loss, torch.Tensor) else None
