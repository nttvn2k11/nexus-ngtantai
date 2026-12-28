"""Data types, configuration, and decoder layer access helpers for K2P."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import cast

import torch
from torch import nn

from model.moe.moe import Expert, MoEMLP
from training.fast_tune import FastLoRALinear


@dataclass(frozen=True)
class KnowledgeFact:
    """Single factual knowledge item `(prompt_ids -> target_ids)` for AlphaEdit."""

    prompt_ids: list[int]
    target_ids: list[int]
    label: str = ""


@dataclass
class NullSpaceStats:
    total_dim: int
    null_dim: int
    preserved_energy_ratio: float
    null_leak_ratio: float


@dataclass
class AlphaEditConfig:
    edit_layers: tuple[int, ...] = (12, 14, 16, 18)
    v_steps: int = 25
    v_lr: float = 0.15
    v_weight_decay: float = 1e-3
    clamp_norm_factor: float = 2.0
    ridge_lambda: float = 0.05
    null_threshold: float = 1e-2
    min_null_ratio: float = 0.05
    max_null_ratio: float = 0.90
    progress_every: int = 25


@dataclass
class AlphaEditReport:
    num_facts: int
    edit_layers: tuple[int, ...]
    mean_prob_before: float
    mean_prob_after: float
    mean_logprob_gain: float
    max_preserved_drift: float
    null_ratios: dict[str, float] = field(default_factory=dict)
    elapsed_s: float = 0.0


def set_lora_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle all FastLoRALinear modules on/off without copying base weights."""
    count = 0
    for mod in model.modules():
        if isinstance(mod, FastLoRALinear):
            mod.enabled = enabled
            count += 1
    return count


@contextmanager
def lora_disabled(model: nn.Module):
    """Temporarily run the underlying frozen base model as a zero-VRAM teacher."""
    prev: list[tuple[FastLoRALinear, bool]] = []
    for mod in model.modules():
        if isinstance(mod, FastLoRALinear):
            prev.append((mod, mod.enabled))
            mod.enabled = False
    try:
        yield
    finally:
        for mod, state in prev:
            mod.enabled = state


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    for owner in (getattr(model, "transformer", None), getattr(model, "model", None), model):
        layers = getattr(owner, "layers", None)
        if layers is not None:
            return cast(nn.ModuleList, layers)
    raise AttributeError("Could not locate decoder layers on model")


def get_layer_down_projs(layer: nn.Module) -> list[tuple[str, nn.Linear]]:
    """Return `(subname, nn.Linear)` for MLP `down_proj` modules in a decoder layer."""
    mlp = getattr(layer, "mlp", None)
    if isinstance(mlp, Expert) and isinstance(mlp.down_proj, nn.Linear):
        return [("mlp.down_proj", mlp.down_proj)]
    if isinstance(mlp, MoEMLP):
        out: list[tuple[str, nn.Linear]] = []
        for idx, exp in enumerate(mlp.experts):
            if isinstance(exp.down_proj, nn.Linear):
                out.append((f"mlp.experts.{idx}.down_proj", exp.down_proj))
        return out
    return []


def _expert_down_input(expert: Expert, x: torch.Tensor) -> torch.Tensor:
    """Exact input to `expert.down_proj`, even when MoEMLP uses fast-path merged."""
    g = expert.gate_proj(x)
    u = expert.up_proj(x)
    return expert._activate(g) * u
