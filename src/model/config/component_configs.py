r"""Configurations of the component blocks: recency, attention, MoE, and CED."""

from __future__ import annotations

import math
from dataclasses import dataclass


def _pattern_entries(pattern: str) -> tuple[str, ...]:
    r"""Entries of a class layout written as ``"a,b,c"``; empty when disabled."""

    return tuple(entry.strip() for entry in pattern.split(",") if entry.strip())


@dataclass(frozen=True)
class RecencyConfig:
    r"""
    Recency prior configured by log-distance (see :mod:`model.recency`).

    ``mode="log_distance"`` enables the learned additive prior; ``mode="none"`` leaves every
    score unshifted, which is what a state-space layer underneath does: recency is then a
    property of the recall within the layer rather than of a positional mechanism.
    """

    mode: str = "log_distance"
    rate_init: float = 0.5
    rate_max: float = 32.0
    trainable: bool = True

    def __post_init__(self) -> None:
        if self.mode not in {"log_distance", "none"}:
            raise ValueError(f"unsupported recency mode: {self.mode}")
        if not math.isfinite(self.rate_init) or self.rate_init <= 0:
            raise ValueError("recency rate_init must be positive and finite")
        if not math.isfinite(self.rate_max) or self.rate_max <= 0:
            raise ValueError("recency rate_max must be positive and finite")
        if self.rate_init > self.rate_max:
            raise ValueError("recency rate_init cannot exceed rate_max")
        if not isinstance(self.trainable, bool):
            raise ValueError("recency trainable must be a boolean")


@dataclass(frozen=True)
class AttentionConfig:
    dropout: float = 0.0
    use_flash_attention: bool = True
    use_sliding_window: bool = False
    sliding_window: int | None = None
    layer_window_pattern: str = ""
    layer_position_pattern: str = ""
    rope_theta: float = 10_000.0
    softmax_scale: float | None = None
    query_pre_attn_scalar: float | None = None
    key_lens: bool = True
    latent_kv_enable: bool = False
    kv_lora_rank: int = 512
    decoupled_head_dim: int = 64
    attention_type: str = "softmax"
    scoring: str = "angular"
    rope_local_theta: float | None = None
    lens_gate: bool = False
    lens_ortho_coef: float = 0.0
    lens_rank: int | None = None
    temperature_max: float = 16.0
    qk_norm: bool = False
    output_gate: bool = False
    output_gate_activation: str = "sigmoid"
    sparse_enable: bool = False
    sparse_index_dim: int = 64
    sparse_block_size: int = 64
    sparse_topk_blocks: int = 16
    sparse_local_window: int = 512
    sparse_tile_budget: int = 1 << 26
    sparse_index_loss_samples: int = 32
    sparse_index_loss_weight: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.dropout) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("attention dropout must be finite and in [0, 1)")
        for name in ("use_flash_attention", "use_sliding_window", "key_lens"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"attention {name} must be a boolean")
        if self.use_sliding_window and self.sliding_window is None:
            raise ValueError("sliding_window is required when use_sliding_window is true")
        if self.sliding_window is not None and (
            isinstance(self.sliding_window, bool)
            or not isinstance(self.sliding_window, int)
            or self.sliding_window <= 0
        ):
            raise ValueError("sliding_window must be a positive integer")
        if not isinstance(self.layer_window_pattern, str):
            raise TypeError("attention layer_window_pattern must be a string")
        if not isinstance(self.layer_position_pattern, str):
            raise TypeError("attention layer_position_pattern must be a string")
        window_entries = _pattern_entries(self.layer_window_pattern)
        if window_entries:
            unknown = sorted(set(window_entries) - {"local", "full"})
            if unknown:
                raise ValueError(
                    "attention layer_window_pattern entries must be 'local' or 'full'; "
                    f"got {', '.join(unknown)}"
                )
            if "local" not in window_entries:
                raise ValueError(
                    "attention layer_window_pattern must name at least one 'local' layer"
                )
            if self.use_sliding_window:
                raise ValueError(
                    "attention layer_window_pattern replaces use_sliding_window; "
                    "enable one of them, not both"
                )
            if self.sliding_window is None:
                raise ValueError("attention layer_window_pattern requires sliding_window to be set")
        position_entries = _pattern_entries(self.layer_position_pattern)
        if position_entries:
            unknown = sorted(set(position_entries) - {"rope", "none"})
            if unknown:
                raise ValueError(
                    "attention layer_position_pattern entries must be 'rope' or 'none'; "
                    f"got {', '.join(unknown)}"
                )
            if "rope" not in position_entries:
                raise ValueError(
                    "attention layer_position_pattern must name at least one 'rope' layer"
                )
            if self.attention_type != "softmax":
                raise ValueError(
                    "attention layer_position_pattern 'rope' requires attention_type 'softmax'"
                )
            if self.latent_kv_enable:
                raise ValueError(
                    "attention layer_position_pattern is not supported with latent_kv_enable"
                )
            if self.sparse_enable:
                raise ValueError(
                    "attention layer_position_pattern is not supported with sparse_enable"
                )
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError("attention rope_theta must be positive and finite")
        for name in ("softmax_scale", "query_pre_attn_scalar"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"attention {name} must be positive and finite")
        if not isinstance(self.latent_kv_enable, bool):
            raise ValueError("attention latent_kv_enable must be a boolean")
        if (
            isinstance(self.kv_lora_rank, bool)
            or not isinstance(self.kv_lora_rank, int)
            or self.kv_lora_rank <= 0
        ):
            raise ValueError("attention kv_lora_rank must be a positive integer")
        if (
            isinstance(self.decoupled_head_dim, bool)
            or not isinstance(self.decoupled_head_dim, int)
            or self.decoupled_head_dim <= 0
        ):
            raise ValueError("attention decoupled_head_dim must be a positive integer")
        if self.attention_type not in {"softmax", "linear"}:
            raise ValueError("attention_type must be softmax or linear")
        if self.scoring not in {"angular", "dot_product", "lens_dot"}:
            raise ValueError("attention scoring must be angular, lens_dot or dot_product")
        if not isinstance(self.lens_gate, bool):
            raise ValueError("attention lens_gate must be a boolean")
        if self.lens_gate and self.scoring == "dot_product":
            raise ValueError("attention lens_gate requires a lens-based scoring mode")
        if not math.isfinite(self.lens_ortho_coef) or self.lens_ortho_coef < 0:
            raise ValueError("attention lens_ortho_coef must be finite and non-negative")
        if self.lens_rank is not None:
            if isinstance(self.lens_rank, bool) or not isinstance(self.lens_rank, int):
                raise ValueError("attention lens_rank must be an integer or None")
            if self.lens_rank <= 0:
                raise ValueError("attention lens_rank must be positive")
            if not self.key_lens:
                raise ValueError("attention lens_rank requires key_lens enabled")
            if self.scoring == "dot_product":
                raise ValueError("attention lens_rank requires a lens-based scoring mode")
        if not math.isfinite(self.temperature_max) or self.temperature_max <= 0:
            raise ValueError("attention temperature_max must be positive and finite")
        if self.rope_local_theta is not None and (
            not math.isfinite(self.rope_local_theta) or self.rope_local_theta <= 0
        ):
            raise ValueError("attention rope_local_theta must be positive when provided")
        if not isinstance(self.qk_norm, bool):
            raise ValueError("attention qk_norm must be a boolean")
        if self.qk_norm and self.scoring != "dot_product":
            raise ValueError("attention qk_norm requires scoring 'dot_product'")
        if self.scoring == "dot_product":
            if self.key_lens:
                raise ValueError("attention scoring 'dot_product' requires key_lens false")
            if self.attention_type != "softmax":
                raise ValueError(
                    "attention scoring 'dot_product' requires attention_type 'softmax'"
                )
            if self.latent_kv_enable:
                raise ValueError(
                    "attention scoring 'dot_product' is not supported with latent_kv_enable"
                )
            if self.sparse_enable:
                raise ValueError(
                    "attention scoring 'dot_product' is not supported with sparse_enable"
                )
        if not isinstance(self.output_gate, bool):
            raise ValueError("attention output_gate must be a boolean")
        if self.output_gate_activation not in {"sigmoid", "silu", "softplus"}:
            raise ValueError("attention output_gate_activation must be sigmoid, silu, or softplus")
        for name, value in (
            ("sparse_index_dim", self.sparse_index_dim),
            ("sparse_block_size", self.sparse_block_size),
            ("sparse_topk_blocks", self.sparse_topk_blocks),
            ("sparse_local_window", self.sparse_local_window),
            ("sparse_tile_budget", self.sparse_tile_budget),
            ("sparse_index_loss_samples", self.sparse_index_loss_samples),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"attention {name} must be a positive integer")
        if not isinstance(self.sparse_enable, bool):
            raise ValueError("attention sparse_enable must be a boolean")
        if not math.isfinite(self.sparse_index_loss_weight) or self.sparse_index_loss_weight < 0:
            raise ValueError("attention sparse_index_loss_weight must be finite and non-negative")
        if self.sparse_block_size % 2 != 0:
            raise ValueError("attention sparse_block_size must be even")
        if self.sparse_enable and self.use_sliding_window:
            raise ValueError(
                "sparse_enable does not implement use_sliding_window; set "
                "attention.sparse_local_window instead"
            )
        if self.attention_type == "linear" and self.sparse_enable:
            raise ValueError(
                "sparse_enable does not implement attention_type 'linear'; choose "
                "attention_type 'softmax' for block-sparse attention"
            )
        if self.attention_type == "linear" and self.use_sliding_window:
            raise ValueError(
                "attention_type 'linear' does not implement use_sliding_window; "
                "choose attention_type 'softmax' for windowed attention"
            )
        if self.attention_type == "linear" and window_entries:
            raise ValueError(
                "attention_type 'linear' does not implement layer_window_pattern; "
                "choose attention_type 'softmax' for windowed attention"
            )

    def window_for_layer(self, layer_index: int) -> int | None:
        r"""Sliding window of a layer, or ``None`` when the layer reads the full history."""

        if isinstance(layer_index, bool) or not isinstance(layer_index, int):
            raise TypeError("layer_index must be an integer")
        if layer_index < 0:
            raise ValueError("layer_index must be non-negative")
        entries = _pattern_entries(self.layer_window_pattern)
        if not entries:
            return self.sliding_window if self.use_sliding_window else None
        return self.sliding_window if entries[layer_index % len(entries)] == "local" else None

    def position_mode_for_layer(self, layer_index: int) -> str:
        r"""Position mode of a layer: ``"recency"``, ``"rope"``, or ``"none"``."""

        if isinstance(layer_index, bool) or not isinstance(layer_index, int):
            raise TypeError("layer_index must be an integer")
        if layer_index < 0:
            raise ValueError("layer_index must be non-negative")
        entries = _pattern_entries(self.layer_position_pattern)
        if not entries:
            return "recency"
        return "rope" if entries[layer_index % len(entries)] == "rope" else "none"


@dataclass(frozen=True)
class MoEConfig:
    num_experts: int = 2
    num_experts_per_tok: int | None = None
    moe_intermediate_size: int | None = None
    expert_layer_step: int = 1
    dense_layers: tuple[int, ...] = ()
    normalize_expert_weights: bool = True
    prototype_repulsion_coef: float = 0.0
    output_router_logits: bool = False
    shared_expert: bool = False
    shared_expert_intermediate_size: int | None = None
    shared_expert_gate: bool = False
    shared_expert_gate_init: float = 2.0
    shared_expert_skip_threshold: float | None = None
    dense_equivalent_fast_path: bool = True
    dense_equivalent_min_tokens: int = 32
    encode_active_fraction: float = 0.08
    decode_active_fraction: float = 0.16
    router_jitter: float = 0.0
    route_bias_enable: bool = False
    route_bias_rate: float = 1e-3
    route_bias_init: float = 0.0
    route_bias_mode: str = "sign"
    load_balance_coef: float = 0.0
    route_mode: str = "topk"
    group_size: int = 1
    expert_choice_capacity_factor: float = 1.25

    def __post_init__(self) -> None:
        if isinstance(self.num_experts, bool) or not isinstance(self.num_experts, int):
            raise TypeError("moe.num_experts must be an integer")
        if self.num_experts < 2:
            raise ValueError("moe.num_experts must be at least 2")
        if self.num_experts_per_tok is not None and (
            isinstance(self.num_experts_per_tok, bool)
            or not isinstance(self.num_experts_per_tok, int)
        ):
            raise TypeError("moe.num_experts_per_tok must be an integer")
        if self.num_experts_per_tok is not None and not (
            1 <= self.num_experts_per_tok <= self.num_experts
        ):
            raise ValueError("moe.num_experts_per_tok must be in [1, moe.num_experts]")
        if self.moe_intermediate_size is not None and (
            isinstance(self.moe_intermediate_size, bool)
            or not isinstance(self.moe_intermediate_size, int)
        ):
            raise TypeError("moe.moe_intermediate_size must be an integer")
        if self.moe_intermediate_size is not None and self.moe_intermediate_size <= 0:
            raise ValueError("moe.moe_intermediate_size must be positive")
        if not isinstance(self.shared_expert, bool):
            raise TypeError("moe.shared_expert must be a boolean")
        if self.shared_expert_intermediate_size is not None and (
            isinstance(self.shared_expert_intermediate_size, bool)
            or not isinstance(self.shared_expert_intermediate_size, int)
        ):
            raise TypeError("moe.shared_expert_intermediate_size must be an integer")
        if self.shared_expert_intermediate_size is not None and (
            self.shared_expert_intermediate_size <= 0
        ):
            raise ValueError("moe.shared_expert_intermediate_size must be positive")
        if not isinstance(self.shared_expert_gate, bool):
            raise TypeError("moe.shared_expert_gate must be a boolean")
        if not math.isfinite(self.shared_expert_gate_init):
            raise ValueError("moe.shared_expert_gate_init must be finite")
        if self.shared_expert_skip_threshold is not None and (
            not math.isfinite(self.shared_expert_skip_threshold)
            or not 0.0 <= self.shared_expert_skip_threshold <= 1.0
        ):
            raise ValueError("moe.shared_expert_skip_threshold must be in [0, 1] or None")
        if not isinstance(self.dense_equivalent_fast_path, bool):
            raise TypeError("moe.dense_equivalent_fast_path must be a boolean")
        if (
            isinstance(self.dense_equivalent_min_tokens, bool)
            or not isinstance(self.dense_equivalent_min_tokens, int)
            or self.dense_equivalent_min_tokens < 1
        ):
            raise ValueError("moe.dense_equivalent_min_tokens must be a positive integer")
        if self.shared_expert_gate and not self.shared_expert:
            raise ValueError("moe.shared_expert_gate requires moe.shared_expert")
        if self.shared_expert_skip_threshold is not None and not (
            self.shared_expert and self.shared_expert_gate
        ):
            raise ValueError(
                "moe.shared_expert_skip_threshold requires moe.shared_expert and "
                "moe.shared_expert_gate"
            )
        if isinstance(self.expert_layer_step, bool) or not isinstance(self.expert_layer_step, int):
            raise TypeError("moe.expert_layer_step must be an integer")
        if self.expert_layer_step <= 0:
            raise ValueError("moe.expert_layer_step must be a positive integer")
        dense_layers = tuple(self.dense_layers)
        if any(
            isinstance(layer_index, bool) or not isinstance(layer_index, int) or layer_index < 0
            for layer_index in dense_layers
        ):
            raise ValueError("moe.dense_layers must contain non-negative integers")
        object.__setattr__(self, "dense_layers", dense_layers)
        if not isinstance(self.normalize_expert_weights, bool):
            raise ValueError("moe.normalize_expert_weights must be a boolean")
        if not math.isfinite(self.prototype_repulsion_coef) or self.prototype_repulsion_coef < 0.0:
            raise ValueError("moe.prototype_repulsion_coef must be finite and non-negative")
        if not isinstance(self.output_router_logits, bool):
            raise ValueError("moe.output_router_logits must be a boolean")
        if not 0.0 < self.encode_active_fraction <= 1.0:
            raise ValueError("moe.encode_active_fraction must be in (0, 1]")
        if not 0.0 < self.decode_active_fraction <= 1.0:
            raise ValueError("moe.decode_active_fraction must be in (0, 1]")
        if not 0.0 <= self.router_jitter <= 1.0:
            raise ValueError("moe.router_jitter must be in [0, 1]")
        if not isinstance(self.route_bias_enable, bool):
            raise ValueError("moe.route_bias_enable must be a boolean")
        if not math.isfinite(self.route_bias_rate) or self.route_bias_rate <= 0:
            raise ValueError("moe.route_bias_rate must be positive and finite")
        if not math.isfinite(self.route_bias_init):
            raise ValueError("moe.route_bias_init must be finite")
        if self.route_bias_mode not in {"sign", "proportional"}:
            raise ValueError("moe.route_bias_mode must be 'sign' or 'proportional'")
        if not math.isfinite(self.load_balance_coef) or self.load_balance_coef < 0.0:
            raise ValueError("moe.load_balance_coef must be finite and non-negative")
        if self.route_mode not in {"topk", "expert_choice", "group_limited"}:
            raise ValueError("route_mode must be topk, expert_choice or group_limited")
        if isinstance(self.group_size, bool) or not isinstance(self.group_size, int):
            raise TypeError("moe.group_size must be an integer")
        if self.group_size <= 0:
            raise ValueError("moe.group_size must be positive")
        if self.route_mode == "group_limited":
            if self.num_experts % self.group_size != 0:
                raise ValueError("group_size must divide num_experts")
            if (self.num_experts_per_tok or 1) > self.num_experts // self.group_size:
                raise ValueError("num_experts_per_tok cannot exceed num_groups")
        if (
            not math.isfinite(self.expert_choice_capacity_factor)
            or self.expert_choice_capacity_factor <= 0
        ):
            raise ValueError("moe.expert_choice_capacity_factor must be positive and finite")
        if self.route_bias_enable and self.route_mode == "expert_choice":
            raise ValueError(
                "moe.route_bias_enable is redundant with moe.route_mode 'expert_choice'; "
                "enable one balancing strategy, not both"
            )


@dataclass(frozen=True)
class CEDConfig:
    r"""
    Schema of the CED block in a nexus checkpoint.

    This part defines only the configuration; the nexus-3b-chat checkpoint carries
    ``enabled: false`` , so no CED tensors or code path are built here.
    """

    enabled: bool = False
    encoder_layers: int = 0
    share_global_kv: bool = False
    value_lens: bool = False

    def __post_init__(self) -> None:
        for name in ("enabled", "share_global_kv", "value_lens"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"ced.{name} must be a boolean")
        if isinstance(self.encoder_layers, bool) or not isinstance(self.encoder_layers, int):
            raise TypeError("ced.encoder_layers must be an integer")
        if self.enabled and self.encoder_layers <= 0:
            raise ValueError("ced.encoder_layers must be positive when ced is enabled")
        if not self.enabled and self.encoder_layers != 0:
            raise ValueError("ced.encoder_layers must be 0 when ced is disabled")
        if self.share_global_kv and not self.enabled:
            raise ValueError("ced.share_global_kv requires ced.enabled")
        if self.value_lens and not self.enabled:
            raise ValueError("ced.value_lens requires ced.enabled")
