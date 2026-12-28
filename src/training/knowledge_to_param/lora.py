"""NullSpaceLoRAProjector cho Knowledge-to-Parameter."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import cast

import torch
from torch import nn

from training.fast_tune import FastLoRALinear
from training.knowledge_to_param.common import NullSpaceStats
from training.knowledge_to_param.projector import (
    collect_module_covariances,
    compute_nullspace_projector,
)


class NullSpaceLoRAProjector:
    """AlphaEdit-style null-space constraint for FastLoRALinear training.

    Projects `lora_a.grad` and `lora_a.data` into the preserved-knowledge null
    space `P_null` (`P_null K_0 ≈ 0`) so `Delta_W K_0 = B (A P_null) K_0 ≈ 0`
    is preserved mathematically throughout K2P / Doc-to-LoRA distillation.
    """

    def __init__(
        self,
        model: nn.Module,
        preserved_batches: Sequence[torch.Tensor],
        *,
        target_suffixes: Sequence[str] = ("down_proj", "o_proj"),
        null_threshold: float = 1e-2,
        min_null_ratio: float = 0.05,
        max_null_ratio: float = 0.90,
        device: torch.device | None = None,
        projector_device: torch.device | str | None = None,
        progress_every: int = 0,
    ) -> None:
        self.device = device or next(model.parameters()).device
        self.projector_device = (
            torch.device(projector_device) if projector_device is not None else self.device
        )
        self.lora_modules: dict[str, FastLoRALinear] = {}
        suffixes = tuple(target_suffixes)
        for name, mod in model.named_modules():
            if isinstance(mod, FastLoRALinear) and any(
                name == s or name.endswith(f".{s}") for s in suffixes
            ):
                self.lora_modules[name] = mod

        covs = collect_module_covariances(
            model,
            cast(dict[str, nn.Module], self.lora_modules),
            preserved_batches,
            device=self.device,
        )
        self.projectors: dict[str, torch.Tensor] = {}
        self.covs: dict[str, torch.Tensor] = covs
        self.stats: dict[str, NullSpaceStats] = {}
        total_mods = len(covs)
        t_start = time.perf_counter()
        for idx, (name, cov) in enumerate(covs.items(), start=1):
            proj, st = compute_nullspace_projector(
                cov,
                null_threshold=null_threshold,
                min_null_ratio=min_null_ratio,
                max_null_ratio=max_null_ratio,
            )
            self.projectors[name] = proj.to(dtype=torch.float32, device=self.projector_device)
            self.stats[name] = st
            with torch.no_grad():
                mod = self.lora_modules[name]
                self._project_tensor_inplace(mod.lora_a, self.projectors[name])
            if progress_every > 0 and (idx == 1 or idx % progress_every == 0 or idx == total_mods):
                print(
                    f"[NullSpaceLoRA] projectors {idx}/{total_mods} "
                    f"(last_null={st.null_dim}/{st.total_dim}, "
                    f"elapsed={time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

    @staticmethod
    def _project_tensor_inplace(tensor: torch.Tensor, proj: torch.Tensor) -> None:
        if tensor.device == proj.device:
            tensor.copy_(tensor @ proj)
        else:
            projected = tensor.detach().to(device=proj.device, dtype=proj.dtype) @ proj
            tensor.copy_(projected.to(device=tensor.device, dtype=tensor.dtype))

    @torch.no_grad()
    def project_grads(self) -> None:
        """Project `lora_a.grad` right-multiplied by `P_null` before `optimizer.step()`."""
        for name, mod in self.lora_modules.items():
            if mod.lora_a.grad is not None:
                self._project_tensor_inplace(mod.lora_a.grad, self.projectors[name])

    @torch.no_grad()
    def project_weights(self) -> None:
        """Re-project `lora_a.data` after `optimizer.step()` to eliminate floating/WD drift."""
        for name, mod in self.lora_modules.items():
            self._project_tensor_inplace(mod.lora_a, self.projectors[name])

    @torch.no_grad()
    def max_preserved_drift(self) -> float:
        """Measure max relative perturbation `||Delta_W K_0||_F / ||W K_0||_F`."""
        worst = 0.0
        for name, mod in self.lora_modules.items():
            c0 = self.covs[name]
            dw = (
                torch.matmul(mod.lora_b.detach().float(), mod.lora_a.detach().float()) * mod.scaling
            ).to(dtype=torch.float64, device="cpu")
            w0 = mod.base.weight.detach().to(dtype=torch.float64, device="cpu")
            num = float((dw @ c0 * dw).sum().clamp(min=0.0).sqrt().item())
            den = float((w0 @ c0 * w0).sum().clamp(min=1e-12).sqrt().item())
            worst = max(worst, num / den)
        return worst
