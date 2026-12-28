r"""High-speed LoRA for FastTune: inject, merge, and fold."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

from model.core.model import nexusForCausalLM


class FastLoRALinear(nn.Module):
    """Identity-initialized low-rank adapter wrapping an existing nn.Linear."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base = base
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        self.enabled: bool = True
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        for p in self.base.parameters():
            p.requires_grad_(False)

        in_features = base.in_features
        out_features = base.out_features
        device = base.weight.device

        self.lora_a = nn.Parameter(
            torch.empty((rank, in_features), dtype=torch.float32, device=device)
        )
        self.lora_b = nn.Parameter(
            torch.zeros((out_features, rank), dtype=torch.float32, device=device)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from model.utils import autocast_dtype

        compute_dtype = autocast_dtype(self.base.weight.dtype, x.device.type)
        x_in = x if x.dtype == compute_dtype else x.to(dtype=compute_dtype)
        base_out = self.base(x_in)
        if not self.enabled:
            return base_out
        target_dtype = base_out.dtype
        x_lora = x_in if x_in.dtype == target_dtype else x_in.to(dtype=target_dtype)
        a = self.lora_a.to(dtype=target_dtype)
        b = self.lora_b.to(dtype=target_dtype)
        delta = nn.functional.linear(nn.functional.linear(self.dropout(x_lora), a), b)
        return base_out + delta * self.scaling

    def merge_to_linear(self) -> nn.Linear:
        """Merge LoRA delta permanently into base nn.Linear and return it."""
        with torch.no_grad():
            delta = torch.matmul(self.lora_b.float(), self.lora_a.float()) * self.scaling
            weight = self.base.weight
            weight.add_(delta.to(dtype=weight.dtype, device=weight.device))
        return self.base


def inject_fast_lora(
    model: nn.Module,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
    target_suffixes: Sequence[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "qkv_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
    layer_indices: Sequence[int] | None = None,
) -> int:
    """Replace matching nn.Linear submodules with FastLoRALinear in-place.

    When ``layer_indices`` is provided, only submodules under matching
    ``layers.<idx>.`` prefixes are wrapped, leaving earlier/later or dense
    layers completely frozen.
    """
    replaced = 0
    targets = tuple(target_suffixes)
    allowed_layers = {int(i) for i in layer_indices} if layer_indices is not None else None
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, FastLoRALinear):
                continue
            full_name = f"{parent_name}.{child_name}" if parent_name else child_name
            if allowed_layers is not None:
                parts = full_name.split(".")
                layer_idx: int | None = None
                for i, part in enumerate(parts[:-1]):
                    if part == "layers" and parts[i + 1].isdigit():
                        layer_idx = int(parts[i + 1])
                        break
                if layer_idx is None or layer_idx not in allowed_layers:
                    continue
            if isinstance(child, nn.Linear) and any(
                child_name == suffix or full_name.endswith(f".{suffix}") for suffix in targets
            ):
                setattr(
                    parent,
                    child_name,
                    FastLoRALinear(child, rank=rank, alpha=alpha, dropout=dropout),
                )
                replaced += 1
    return replaced


def merge_and_fold_all(model: nn.Module) -> dict[str, int]:
    """Merge all FastLoRALinear adapters into base weights and fold Lens/CED weights."""
    lora_merged = 0
    for _, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, FastLoRALinear):
                setattr(parent, child_name, child.merge_to_linear())
                lora_merged += 1

    folded = {"q_folded": 0, "v_folded": 0}
    if isinstance(model, nexusForCausalLM):
        folded = model.fold_for_inference()
    return {"lora_merged": lora_merged, **folded}
