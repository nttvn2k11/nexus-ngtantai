r"""Attention block and factory that selects the variant by configuration."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn

from model.attention.common import CacheEntry, PagedKVView
from model.attention.lens import LensAttention
from model.attention.mla import MultiHeadLatentAttention
from model.config import ModelConfig
from model.gating import ResidualScale
from model.normalization import residual_norm


def build_attention(config: ModelConfig, layer_index: int = 0) -> nn.Module:
    r"""Returns the attention variant the model configuration selected for a layer."""

    if config.latent_kv_enabled:
        return MultiHeadLatentAttention(config, layer_index)
    return LensAttention(config, layer_index)


class AttentionBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_index: int = 0) -> None:
        super().__init__()
        self.layer_index = layer_index
        self.input_norm = residual_norm(
            config.norm_style,
            config.hidden_size,
            config.rms_norm_eps,
            offset=config.norm_offset,
        )
        self.attention = build_attention(config, layer_index)
        self.residual_scale: nn.Module | None = (
            ResidualScale(config.hidden_size) if config.residual_scale else None
        )
        self.residual_dropout = nn.Dropout(config.residual_dropout)
        object.__setattr__(self, "_fast_input_norm", self.input_norm)
        object.__setattr__(self, "_fast_attention", self.attention)

    _FAST_ATTRS = {
        "input_norm": "_fast_input_norm",
        "attention": "_fast_attention",
    }

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        fast_name = self._FAST_ATTRS.get(name)
        if fast_name is not None:
            object.__setattr__(self, fast_name, value)

    def pre_norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        r"""
        The normalized input that both branches of a parallel block read.

        A sequential block lets ``forward`` normalize itself; a parallel block needs this exact
        tensor for both attention and feed-forward, so it is pulled out here instead of
        normalizing twice into two different inputs.
        """

        return cast(nn.Module, self._fast_input_norm).forward(hidden_states)

    def attend_normed(
        self,
        normed: torch.Tensor,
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
        r"""Raw attention output (before the residual is added) on a normalized input."""

        attention = cast(nn.Module, self._fast_attention)
        output, cache = attention.forward(
            normed,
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
        if self.training:
            output = self.residual_dropout(output)
        return output, cache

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
        residual = hidden_states
        attention_output, cache = self.attend_normed(
            self.pre_norm(hidden_states),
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
        return residual + self.scale_residual(attention_output), cache

    def scale_residual(self, value: torch.Tensor) -> torch.Tensor:
        r"""Applies the attention branch's residual scale; ``None`` means a scale of one."""

        scale = self.residual_scale
        return value if scale is None else cast(nn.Module, scale).forward(value)
