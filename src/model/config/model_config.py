r"""Overall architecture configuration of the nexus model."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from model.config.component_configs import (
    AttentionConfig,
    CEDConfig,
    MoEConfig,
    RecencyConfig,
    _pattern_entries,
)


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_attention_heads: int
    shared_kv_heads: int
    head_dimension: int
    intermediate_size: int
    max_context_length: int
    rms_norm_eps: float = 1e-6
    embedding_dropout: float = 0.0
    residual_dropout: float = 0.0
    tie_embeddings: bool = True
    initializer_range: float = 0.02
    attention_bias: bool = False
    mlp_bias: bool = False
    parallel_residual: bool = False
    norm_style: str = "shift"
    residual_scale: bool = True
    logit_scale: float = 1.0
    norm_offset: bool = False
    normalized_residual_stream: bool = False
    scaled_embeddings: bool = False
    ced: CEDConfig = CEDConfig()
    activation: str = "silu"
    recency: RecencyConfig = RecencyConfig()
    attention: AttentionConfig = AttentionConfig()
    moe: MoEConfig = MoEConfig()
    mtp_num_layers: int = 0
    mtp_loss_weight: float = 0.1
    z_loss_coef: float = 0.0
    ssm_layer_step: int = 0
    hybrid_layer_pattern: str = ""
    ssm_state_size: int = 16
    ssm_conv_width: int = 4

    def __post_init__(self) -> None:
        integer_fields = (
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("num_layers", self.num_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("shared_kv_heads", self.shared_kv_heads),
            ("head_dimension", self.head_dimension),
            ("intermediate_size", self.intermediate_size),
            ("max_context_length", self.max_context_length),
        )
        for name, value in integer_fields:
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.rms_norm_eps <= 0 or not math.isfinite(self.rms_norm_eps):
            raise ValueError("rms_norm_eps must be positive and finite")
        for name, dropout in (
            ("embedding_dropout", self.embedding_dropout),
            ("residual_dropout", self.residual_dropout),
        ):
            if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1)")
        if self.initializer_range <= 0 or not math.isfinite(self.initializer_range):
            raise ValueError("initializer_range must be positive and finite")
        if not isinstance(self.tie_embeddings, bool):
            raise ValueError("tie_embeddings must be a boolean")
        if not isinstance(self.attention_bias, bool):
            raise ValueError("attention_bias must be a boolean")
        if not isinstance(self.mlp_bias, bool):
            raise ValueError("mlp_bias must be a boolean")
        if not isinstance(self.parallel_residual, bool):
            raise ValueError("parallel_residual must be a boolean")
        if self.norm_style not in {"shift", "plain", "layer"}:
            raise ValueError("norm_style must be shift, plain, or layer")
        if not isinstance(self.residual_scale, bool):
            raise ValueError("residual_scale must be a boolean")
        for name in ("norm_offset", "normalized_residual_stream", "scaled_embeddings"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        if self.norm_offset and self.norm_style != "plain":
            raise ValueError("norm_offset requires norm_style 'plain'")
        if self.normalized_residual_stream and self.parallel_residual:
            raise ValueError("normalized_residual_stream cannot be combined with parallel_residual")
        if self.normalized_residual_stream and self.norm_style != "plain":
            raise ValueError("normalized_residual_stream requires norm_style 'plain'")
        if not isinstance(self.ced, CEDConfig):
            raise TypeError("ced must be a CEDConfig")
        if self.ced.enabled and self.ced.encoder_layers >= self.num_layers:
            raise ValueError("ced.encoder_layers must be smaller than num_layers")
        if self.ced.enabled and (self.ssm_layer_step or self.hybrid_layer_pattern):
            raise ValueError("ced cannot be combined with state-space layers")
        if self.ced.enabled and self.attention.latent_kv_enable:
            raise ValueError("ced does not support attention.latent_kv_enable")
        if self.ced.enabled and self.attention.attention_type == "linear":
            raise ValueError("ced requires attention_type 'linear' to be off")
        if self.ced.share_global_kv and self.mtp_num_layers:
            raise ValueError("ced.share_global_kv is incompatible with mtp_num_layers")
        if not math.isfinite(self.logit_scale) or self.logit_scale <= 0:
            raise ValueError("logit_scale must be positive and finite")
        if self.activation not in {"silu", "gelu", "gelu_pytorch_tanh", "relu"}:
            raise ValueError("activation must be silu, gelu, gelu_pytorch_tanh or relu")
        if self.num_attention_heads % self.shared_kv_heads != 0:
            raise ValueError("num_attention_heads must be divisible by shared_kv_heads")
        if self.attention.latent_kv_enable and (
            self.attention.decoupled_head_dim >= self.head_dimension
        ):
            raise ValueError(
                "attention decoupled_head_dim must be smaller than head_dimension in latent KV mode"
            )
        if (
            self.attention.key_lens
            and self.attention.lens_rank is not None
            and self.attention.lens_rank >= self.head_dimension
        ):
            raise ValueError(
                f"attention lens_rank {self.attention.lens_rank} must be smaller than "
                f"head_dimension {self.head_dimension}"
            )
        if any(layer_index >= self.num_layers for layer_index in self.moe.dense_layers):
            raise ValueError("moe.dense_layers indices must be smaller than num_layers")
        if self.moe.expert_layer_step > self.num_layers:
            raise ValueError(
                f"moe.expert_layer_step {self.moe.expert_layer_step} is larger than "
                f"num_layers {self.num_layers}, so no layer would be an expert layer"
            )
        for name, value in (
            ("mtp_num_layers", self.mtp_num_layers),
            ("ssm_layer_step", self.ssm_layer_step),
            ("ssm_state_size", self.ssm_state_size),
            ("ssm_conv_width", self.ssm_conv_width),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.ssm_state_size == 0:
            raise ValueError("ssm_state_size must be positive")
        if self.ssm_conv_width == 0:
            raise ValueError("ssm_conv_width must be positive")
        if not math.isfinite(self.mtp_loss_weight) or self.mtp_loss_weight < 0:
            raise ValueError("mtp_loss_weight must be finite and non-negative")
        if not math.isfinite(self.z_loss_coef) or self.z_loss_coef < 0:
            raise ValueError("z_loss_coef must be finite and non-negative")
        if self.mtp_num_layers >= self.num_layers:
            raise ValueError("mtp_num_layers must be smaller than num_layers")
        if not isinstance(self.hybrid_layer_pattern, str):
            raise TypeError("hybrid_layer_pattern must be a string")
        if self.hybrid_layer_pattern:
            entries = [
                entry.strip() for entry in self.hybrid_layer_pattern.split(",") if entry.strip()
            ]
            unknown = sorted(set(entries) - {"ssm", "attn"})
            if unknown:
                raise ValueError(
                    "hybrid_layer_pattern entries must be 'ssm' or 'attn'; "
                    f"got {', '.join(unknown)}"
                )
            if "ssm" not in entries:
                raise ValueError("hybrid_layer_pattern must name at least one 'ssm' layer")
        if self.ssm_layer_step and self.hybrid_layer_pattern:
            raise ValueError(
                "ssm_layer_step and hybrid_layer_pattern are mutually exclusive; "
                "set only one hybrid layout"
            )
        for depth in range(1, self.mtp_num_layers + 1):
            if self.is_ssm_layer(self.num_layers - depth):
                raise ValueError(
                    "mtp_num_layers requires the last decoder layers to be attention "
                    "layers; depth "
                    f"{depth} would reuse state-space layer {self.num_layers - depth}"
                )
        if self.ssm_num_layers >= self.num_layers:
            raise ValueError(
                "ssm_layer_step/hybrid_layer_pattern must leave at least one attention layer"
            )
        if self.ssm_num_layers and self.moe.dense_layers:
            raise ValueError("dense_layers requires attention layers")
        if self.attention.sparse_enable and self.attention.latent_kv_enable:
            raise ValueError(
                "sparse_enable is not supported with latent_kv_enable; use the shared-KV "
                "lens attention for block-sparse attention"
            )
        if self.attention.sparse_enable and self.recency.mode != "none":
            raise ValueError(
                "sparse_enable does not implement the recency prior; set "
                "recency.mode='none' for block-sparse attention"
            )
        if self.attention.attention_type == "linear" and self.recency.mode != "none":
            raise ValueError(
                "attention_type 'linear' does not implement the recency prior; set "
                "recency.mode='none' for linear attention"
            )
        if (
            "rope" in _pattern_entries(self.attention.layer_position_pattern)
            and self.head_dimension % 2 != 0
        ):
            raise ValueError(
                "attention layer_position_pattern 'rope' requires an even head_dimension"
            )
        if self.attention.scoring == "dot_product" and self.recency.mode != "none":
            raise ValueError(
                "attention scoring 'dot_product' does not implement the recency prior; "
                "set recency.mode='none'"
            )

    def is_sparse_layer(self, layer_index: int) -> bool:
        if isinstance(layer_index, bool) or not isinstance(layer_index, int):
            raise TypeError("layer_index must be an integer")
        if layer_index < 0 or layer_index >= self.num_layers:
            raise ValueError("layer_index must be within the model")
        return (
            layer_index not in self.moe.dense_layers
            and (layer_index + 1) % self.moe.expert_layer_step == 0
        )

    def is_ssm_layer(self, layer_index: int) -> bool:
        r"""Whether ``layer_index`` is a state-space block rather than attention."""

        if isinstance(layer_index, bool) or not isinstance(layer_index, int):
            raise TypeError("layer_index must be an integer")
        if layer_index < 0 or layer_index >= self.num_layers:
            raise ValueError("layer_index must be within the model")
        pattern = self.hybrid_layer_pattern
        if pattern:
            entries = tuple(entry.strip() for entry in pattern.split(",") if entry.strip())
            return entries[layer_index % len(entries)] == "ssm"
        if self.ssm_layer_step == 0:
            return False
        return layer_index % self.ssm_layer_step == 0

    @property
    def encoder_layers(self) -> int:
        r"""Number of causal encoder layers of CED (0 when the feature is off)."""
        return self.ced.encoder_layers if self.ced.enabled else 0

    def is_ced_decoder_layer(self, layer_index: int) -> bool:
        if isinstance(layer_index, bool) or not isinstance(layer_index, int):
            raise TypeError("layer_index must be an integer")
        return self.ced.enabled and layer_index >= self.encoder_layers

    def is_ced_kv_layer(self, layer_index: int) -> bool:
        """Decoder global nhận K/V chiếu từ hidden state cuối encoder."""
        if not self.is_ced_decoder_layer(layer_index):
            return False
        return self.attention.window_for_layer(layer_index) is None

    @property
    def _shared_ced_kv_parameters(self) -> int:
        if not (self.ced.enabled and self.ced.share_global_kv):
            return 0
        return 2 * self.kv_dimension * self.hidden_size + (
            2 * self.kv_dimension if self.attention_bias else 0
        )

    @property
    def first_attention_layer(self) -> int:
        r"""
        Index of the lowest layer that has a K/V entry in the cache.

        A hybrid stack may begin with state-space layers, so the cached length used to set the
        query position cannot be read blindly from layer 0: it comes from the first layer whose
        cache entry is a K/V pair.
        """

        for layer_index in range(self.num_layers):
            if not self.is_ssm_layer(layer_index):
                return layer_index
        raise AssertionError("no attention layer: __post_init__ requires one")

    @property
    def ssm_num_layers(self) -> int:
        """Number of state-space layers in the stack, evenly or by pattern."""

        return sum(1 for index in range(self.num_layers) if self.is_ssm_layer(index))

    @property
    def kv_dimension(self) -> int:
        return self.shared_kv_heads * self.head_dimension

    @property
    def ssm_inner_width(self) -> int:
        r"""
        Channel width inside a state-space block.

        Recall needs the content split by channels per head, so this value follows the head
        geometry rather than being a multiple of ``hidden_size`` .
        """

        return self.num_attention_heads * self.head_dimension

    @property
    def latent_kv_enabled(self) -> bool:
        r"""
        Whether attention stores a compressed latent vector per token.

        With latent KV, the cache never holds key and value per head: it holds ``kv_lora_rank``
        latent values plus a shared ``decoupled_head_dim`` channel per token and layer, and
        keys/values are rebuilt on read.
        """

        return self.attention.latent_kv_enable

    @property
    def content_head_dim(self) -> int:
        r"""Per-head content key width (this is the part reconstructed by latent KV)."""

        if not self.latent_kv_enabled:
            return self.head_dimension
        return self.head_dimension - self.attention.decoupled_head_dim

    @property
    def decoupled_head_dim(self) -> int:
        r"""Width of the decoupled channel: shared across heads in width mode."""

        return self.attention.decoupled_head_dim if self.latent_kv_enabled else self.head_dimension

    @property
    def latent_kv_dimension(self) -> int:
        r"""Number of scalars cached per token and per layer in latent KV mode."""

        return self.attention.kv_lora_rank + self.attention.decoupled_head_dim

    @property
    def kv_cache_scalars_per_token_per_layer(self) -> int:
        r"""KV payload width of each token and each layer according to the configured attention
        variant."""

        if self.latent_kv_enabled:
            return self.latent_kv_dimension
        return 2 * self.shared_kv_heads * self.head_dimension

    @property
    def _attention_num_parameters(self) -> int:
        attention_width = self.num_attention_heads * self.head_dimension
        if self.latent_kv_enabled:
            weights = (
                2 * self.hidden_size * attention_width
                + self.hidden_size * self.latent_kv_dimension
                + self.attention.kv_lora_rank
                * self.num_attention_heads
                * (self.content_head_dim + self.head_dimension)
            )
            biases = (
                attention_width
                + self.latent_kv_dimension
                + self.num_attention_heads * (self.content_head_dim + self.head_dimension)
                + self.hidden_size
            )
            norms = 2 * self.hidden_size + self.head_dimension + self.attention.kv_lora_rank
            temperatures = 0
        else:
            weights = (
                2 * self.hidden_size * attention_width + 2 * self.hidden_size * self.kv_dimension
            )
            if self.attention.key_lens:
                weights += self.num_attention_heads * self.head_dimension * self.head_dimension
                if (
                    self.attention.lens_rank is not None
                    and self.attention.lens_rank < self.head_dimension
                ):
                    weights -= self.num_attention_heads * self.head_dimension * self.head_dimension
                    weights += (
                        2
                        * self.num_attention_heads
                        * self.head_dimension
                        * self.attention.lens_rank
                    )
            biases = attention_width + 2 * self.kv_dimension + self.hidden_size
            norms = 2 * self.hidden_size
            temperatures = self.num_attention_heads
        total = weights + (biases if self.attention_bias else 0) + norms + temperatures
        if self.attention.scoring == "dot_product":
            total -= temperatures
            if self.attention.qk_norm:
                total += 2 * self.head_dimension
        else:
            total += self.num_attention_heads
        if self.attention.output_gate:
            total += self.hidden_size * attention_width + attention_width
        if (
            self.attention.scoring != "dot_product"
            and self.attention.key_lens
            and self.attention.lens_gate
        ):
            total += self.num_attention_heads
        if self.attention.sparse_enable:
            total += 2 * self.attention.sparse_index_dim * self.head_dimension
        return total

    def _layer_num_parameters(self, layer_index: int) -> int:
        r"""Number of parameters of a decoder block, per the configured layout."""

        total = self._attention_num_parameters
        expert_width = self.moe.moe_intermediate_size or self.intermediate_size
        if self.is_ssm_layer(layer_index):
            return self.ssm_num_parameters
        if self.ced.enabled and self.is_ced_kv_layer(layer_index) and not self.ced.share_global_kv:
            total += 2 * self.kv_dimension * self.hidden_size
            if self.attention_bias:
                total += 2 * self.kv_dimension
        if self.ced.enabled and self.ced.value_lens and self.is_ced_kv_layer(layer_index):
            total += self.shared_kv_heads * self.head_dimension * self.head_dimension
        if self.normalized_residual_stream:
            total += 2 * self.hidden_size
        if self.parallel_residual:
            total -= self.hidden_size
        if self.residual_scale:
            total += 2 * self.hidden_size
        if self.is_sparse_layer(layer_index):
            total += self.hidden_size * self.moe.num_experts + self.moe.num_experts
            total += 3 * self.moe.num_experts * self.hidden_size * expert_width
            if self.mlp_bias:
                total += self.moe.num_experts * (2 * expert_width + self.hidden_size)
            if self.moe.shared_expert:
                shared_width = (
                    self.moe.shared_expert_intermediate_size
                    if self.moe.shared_expert_intermediate_size is not None
                    else expert_width
                )
                total += 3 * self.hidden_size * shared_width
                if self.mlp_bias:
                    total += 2 * shared_width + self.hidden_size
                if self.moe.shared_expert_gate:
                    total += self.hidden_size + 1
        else:
            total += 3 * self.hidden_size * self.intermediate_size
            if self.mlp_bias:
                total += 2 * self.intermediate_size + self.hidden_size
        return total

    @property
    def _mtp_num_parameters(self) -> int:
        r"""
        Number of parameters of the multi-token prediction heads.

        Depth ``d`` adds one embedding normalization, one hidden normalization, one
        ``2 * hidden -> hidden`` merge between the prior hidden state and the embedding of the
        token ``d`` steps ahead, and a decoder block taken from layer ``num_layers - d`` . The
        output normalization is shared across depths and counted once. The vocabulary projection
        is NOT counted here: the head owns no projection at all, the model supplies
        ``_vocab_projection()`` and passes it in, and that ``lm_head`` has already been counted
        by the term ``vocab_size * hidden_size * (1 if tie_embeddings else 2)`` .
        """

        if self.mtp_num_layers == 0:
            return 0
        per_depth = 2 * self.hidden_size + 2 * self.hidden_size * self.hidden_size
        blocks = sum(
            self._layer_num_parameters(self.num_layers - depth)
            for depth in range(1, self.mtp_num_layers + 1)
        )
        return per_depth * self.mtp_num_layers + blocks + self.hidden_size

    @property
    def ssm_num_parameters(self) -> int:
        r"""
        Number of parameters of a selective state-space decoder block.

        Mirrors :class:`model.ssm.StateSpaceBlock`: input normalization, gated block
        normalization, an input projection to ``(content, gate, b, c, log_dt)`` , a causal
        depthwise convolution along depth, the log-state matrix with a direct term, and an
        output projection.
        """

        heads = self.num_attention_heads
        inner = self.ssm_inner_width
        input_projection = self.hidden_size * (2 * inner + 3 * heads)
        convolution = inner * self.ssm_conv_width + inner
        selective = heads * self.ssm_state_size + heads
        output_projection = inner * self.hidden_size
        norms = self.hidden_size + inner
        return input_projection + convolution + selective + output_projection + norms

    @property
    def num_parameters(self) -> int:
        embeddings = self.vocab_size * self.hidden_size * (1 if self.tie_embeddings else 2)
        layer_parameters = sum(
            self._layer_num_parameters(layer_index) for layer_index in range(self.num_layers)
        )
        return (
            embeddings
            + layer_parameters
            + self.hidden_size
            + self._shared_ced_kv_parameters
            + self._mtp_num_parameters
        )

    @property
    def decode_flops_per_token(self) -> int:
        attention_width = self.num_attention_heads * self.head_dimension
        if self.latent_kv_enabled:
            attention = 2 * (
                2 * self.hidden_size * attention_width
                + self.hidden_size * self.latent_kv_dimension
                + self.attention.kv_lora_rank
                * self.num_attention_heads
                * (self.content_head_dim + self.head_dimension)
            )
        else:
            attention = 2 * (
                2 * self.hidden_size * attention_width + 2 * self.hidden_size * self.kv_dimension
            )
        expert_width = self.moe.moe_intermediate_size or self.intermediate_size
        expert = 2 * 3 * self.hidden_size * expert_width
        if self.moe.route_mode == "expert_choice":
            active_experts = max(1, round(self.moe.expert_choice_capacity_factor))
        else:
            active_experts = self.moe.num_experts_per_tok or max(
                1,
                round(self.moe.num_experts * self.moe.decode_active_fraction),
            )
        dense = 2 * 3 * self.hidden_size * self.intermediate_size
        if self.attention.output_gate:
            attention += 2 * self.hidden_size * attention_width
        if not self.latent_kv_enabled and self.attention.key_lens:
            rank = self.attention.lens_rank
            if rank is not None and 0 < rank < self.head_dimension:
                attention += 4 * self.num_attention_heads * self.head_dimension * rank
            else:
                attention += 2 * self.num_attention_heads * self.head_dimension**2
        if self.attention.sparse_enable:
            attention += 2 * self.head_dimension * self.attention.sparse_index_dim
        state_space = self.decode_flops_per_token_per_ssm_layer
        total = 0
        for layer_index in range(self.num_layers):
            total += state_space if self.is_ssm_layer(layer_index) else attention
            if self.is_ssm_layer(layer_index):
                continue
            if self.is_sparse_layer(layer_index):
                total += 2 * self.hidden_size * self.moe.num_experts + active_experts * expert
                if self.moe.shared_expert:
                    shared_width = (
                        self.moe.shared_expert_intermediate_size
                        if self.moe.shared_expert_intermediate_size is not None
                        else expert_width
                    )
                    total += 2 * 3 * self.hidden_size * shared_width
                    if self.moe.shared_expert_gate:
                        total += 2 * self.hidden_size
            else:
                total += dense
        return total

    @property
    def decode_flops_per_token_per_ssm_layer(self) -> int:
        r"""
        Decode cost of state-space: one GEMM pair plus an O(state) recall.

        Recall is an elementwise operation, so it is reported under the same add-multiply
        convention as the projections, with ``state`` counted once per head.
        """

        heads = self.num_attention_heads
        inner = self.ssm_inner_width
        projections = 2 * self.hidden_size * (2 * inner + 3 * heads)
        projections += 2 * inner * self.hidden_size
        recurrence = 2 * heads * self.ssm_state_size
        return projections + recurrence

    @property
    def kv_cache_bytes_per_token(self) -> int:
        return self.kv_cache_bytes_per_token_for("fp16")

    def kv_cache_bytes_per_token_for(self, quantization: str) -> int:
        """Estimate bytes of K/V payload per token for one inference cache mode."""

        normalized = quantization.lower()
        if normalized == "int8":
            bytes_per_value = 1.0
        elif normalized in {"fp8", "fp8e4m3", "e4m3", "f8", "float8"}:
            bytes_per_value = 1.0
        elif normalized in {"fp4", "e2m1"}:
            bytes_per_value = 0.5
        elif normalized == "fp2":
            bytes_per_value = 0.25
        elif normalized in {"fp32", "float32"}:
            bytes_per_value = 4.0
        elif normalized in {"none", "fp16", "float16", "bf16", "bfloat16"}:
            bytes_per_value = 2.0
        else:
            raise ValueError(f"unsupported KV cache quantization: {quantization}")
        values = self.num_layers * self.kv_cache_scalars_per_token_per_layer
        return math.ceil(values * bytes_per_value)

    def context_kv_gib(self, context_length: int) -> float:
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        return self.kv_cache_bytes_per_token * context_length / (1024**3)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelConfig:
        data = dict(value)
        recency = dict(data.pop("recency", {}))
        attention = dict(data.pop("attention", {}))
        moe = dict(data.pop("moe", {}))
        ced = data.pop("ced", None)
        if isinstance(ced, Mapping):
            ced = CEDConfig(**dict(ced))
        return cls(
            **data,
            recency=RecencyConfig(**recency),
            attention=AttentionConfig(**attention),
            moe=MoEConfig(**moe),
            ced=ced if ced is not None else CEDConfig(),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> ModelConfig:
        r"""Loads the model config per the nexus schema written by :meth:`to_dict`."""

        with Path(path).open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        if not isinstance(value, Mapping):
            raise ValueError("model config root must be a mapping")
        return cls.from_dict(value)
