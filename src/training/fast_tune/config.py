r"""Configuration and optimizer for FastTune."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass
class FastTuneConfig:
    mode: str = "lora_lens_ced"
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    lora_targets: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "qkv_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    train_norms: bool = False
    learning_rate: float = 2e-4
    lens_learning_rate: float | None = None
    weight_decay: float = 0.01
    warmup_steps: int = 10
    max_steps: int = 100
    micro_batch_size: int = 4
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    precision: str = "auto"
    activation_checkpointing: bool = False
    compile_model: bool = False
    merge_on_finish: bool = True
    isolate_documents: bool = True
    use_chunked_loss: bool = True
    max_wall_seconds: float = 0.0
    log_every: int = 0
    device: str | None = None


@dataclass
class FastTuneResult:
    steps: int
    tokens_seen: int
    elapsed_s: float
    tokens_per_sec: float
    initial_loss: float
    final_loss: float
    trainable_params: int
    total_params: int
    trainable_pct: float
    merged: dict[str, int] = field(default_factory=dict)
    loss_history: list[float] = field(default_factory=list)
    eval_history: list[tuple[int, float]] = field(default_factory=list)


def configure_fast_backend(
    device: torch.device,
    precision: str = "auto",
) -> tuple[torch.dtype | None, bool]:
    """Configure TF32/cuDNN fast paths and resolve autocast dtype + GradScaler usage.

    On CUDA ``precision="auto"`` picks BF16 only on Ampere+ (sm_80+) where
    BF16 Tensor Cores exist in hardware; on Turing (Tesla T4, sm_75) and Volta
    it selects native FP16 Tensor Cores + GradScaler (5-8x faster than software
    BF16 emulation).
    """
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        major = torch.cuda.get_device_capability(device)[0]
        hw_bf16 = major >= 8 and torch.cuda.is_bf16_supported()
        if precision == "bf16" or (precision == "auto" and hw_bf16):
            return torch.bfloat16, False
        if precision in {"fp16", "auto"}:
            return torch.float16, True
        return None, False
    if precision == "bf16":
        return torch.bfloat16, False
    return None, False


def build_fast_optimizer(
    model: nn.Module,
    *,
    lr: float,
    lens_lr: float | None,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.Optimizer:
    """Build AdamW over trainable params only, separating decay/no-decay and lens/CED LR."""
    no_decay_tokens = ("bias", "norm", "lens_gate", "log_temperature")
    lens_tokens = ("key_lens", "lens_down", "lens_up", "lens_gate", "log_temperature", "ced_")
    eff_lens_lr = lr if lens_lr is None else lens_lr

    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = p.ndim < 2 or any(tok in name for tok in no_decay_tokens)
        wd = 0.0 if is_no_decay else weight_decay
        param_lr = eff_lens_lr if any(tok in name for tok in lens_tokens) else lr
        groups.setdefault((param_lr, wd), []).append(p)

    param_groups = [
        {"params": params, "lr": g_lr, "weight_decay": g_wd}
        for (g_lr, g_wd), params in groups.items()
    ]
    if not param_groups:
        raise ValueError("No trainable parameters found; check FastTuneConfig.mode")

    kwargs: dict[str, Any] = {}
    if device.type == "cuda":
        kwargs["fused"] = True
        try:
            return torch.optim.AdamW(param_groups, **kwargs)
        except (TypeError, RuntimeError):
            kwargs.pop("fused", None)
    try:
        return torch.optim.AdamW(param_groups, foreach=True)
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(param_groups)
