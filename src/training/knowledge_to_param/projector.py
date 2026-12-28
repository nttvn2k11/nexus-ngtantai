"""Covariance estimation and null-space projector for K2P."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch
from torch import nn

from model.moe.moe import Expert, MoEMLP
from training.fast_tune import FastLoRALinear
from training.knowledge_to_param.common import NullSpaceStats, _expert_down_input


def compute_nullspace_projector(
    cov: torch.Tensor,
    *,
    null_threshold: float = 1e-2,
    min_null_ratio: float = 0.05,
    max_null_ratio: float = 0.90,
) -> tuple[torch.Tensor, NullSpaceStats]:
    """Compute AlphaEdit null-space projector `P = U_null U_null^T` in FP64.

    `cov` is the symmetric PSD uncentered covariance `K_0 K_0^T` of preserved
    background activations. Eigenvectors whose eigenvalue is at or below
    `null_threshold * max_eigval` form the null space where parameter updates
    produce near-zero perturbation on preserved inputs (`P K_0 ≈ 0`).
    """
    cov64 = cov.detach().to(dtype=torch.float64, device="cpu")
    c64 = 0.5 * (cov64 + cov64.T)
    dim = c64.size(0)
    eigvals, eigvecs = torch.linalg.eigh(c64)
    eigvals = eigvals.clamp(min=0.0)
    max_ev = float(eigvals[-1].item()) if dim > 0 else 0.0
    total_energy = float(eigvals.sum().item())

    if max_ev <= 1e-18 or total_energy <= 1e-18:
        eye = torch.eye(dim, dtype=torch.float64)
        return eye, NullSpaceStats(dim, dim, 0.0, 0.0)

    cutoff = null_threshold * max_ev
    natural_null = int((eigvals <= cutoff).sum().item())
    lo = max(1, int(round(dim * min_null_ratio)))
    hi = max(lo, min(dim - 1, int(round(dim * max_null_ratio))))
    null_dim = max(lo, min(hi, natural_null))

    u_null = eigvecs[:, :null_dim]
    proj = u_null @ u_null.T
    null_energy = float(eigvals[:null_dim].sum().item())
    stats = NullSpaceStats(
        total_dim=dim,
        null_dim=null_dim,
        preserved_energy_ratio=(total_energy - null_energy) / total_energy,
        null_leak_ratio=null_energy / total_energy,
    )
    return proj, stats


@torch.no_grad()
def collect_module_covariances(
    model: nn.Module,
    named_modules: dict[str, nn.Module],
    token_batches: Sequence[torch.Tensor],
    *,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Stream uncentered input covariances `C_0 = mean(k k^T)` for target modules.

    Handles both direct `nn.Linear`/`FastLoRALinear` modules AND `MoEMLP` expert
    `down_proj` layers whose stacked fast path bypasses `Expert.forward`.
    """
    if not named_modules:
        return {}
    dev = device or next(model.parameters()).device
    covs: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {name: 0 for name in named_modules}
    handles: list[Any] = []

    def _accum(name: str, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        flat = x.detach().reshape(-1, x.size(-1)).to(dtype=torch.float64, device="cpu")
        c = flat.T @ flat
        if name not in covs:
            covs[name] = c
        else:
            covs[name].add_(c)
        counts[name] += flat.size(0)

    moe_expert_map: dict[int, tuple[MoEMLP, list[tuple[str, Expert]]]] = {}
    moe_bound_names: set[str] = set()
    id_to_name = {id(m): n for n, m in named_modules.items()}
    for mod in model.modules():
        if isinstance(mod, MoEMLP):
            matched: list[tuple[str, Expert]] = []
            for exp in mod.experts:
                expert = cast(Expert, exp)
                nm = id_to_name.get(id(expert.down_proj))
                if nm is not None:
                    matched.append((nm, expert))
                    moe_bound_names.add(nm)
            if matched:
                moe_expert_map[id(mod)] = (mod, matched)

    def _make_direct_hook(name: str):
        def _pre_hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            if inputs and isinstance(inputs[0], torch.Tensor):
                _accum(name, inputs[0])

        return _pre_hook

    for name, mod in named_modules.items():
        if name not in moe_bound_names:
            handles.append(mod.register_forward_pre_hook(_make_direct_hook(name)))

    saved_moe_forwards: list[tuple[MoEMLP, Any]] = []
    for moe_mod, experts_list in moe_expert_map.values():
        orig_fwd = moe_mod.forward

        def _make_wrapped(orig, elist):
            def _wrapped(hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                for nm, exp in elist:
                    _accum(nm, _expert_down_input(exp, hidden_states))
                return orig(hidden_states, *args, **kwargs)

            return _wrapped

        saved_moe_forwards.append((moe_mod, orig_fwd))
        moe_mod.forward = _make_wrapped(orig_fwd, experts_list)  # type: ignore[method-assign]

    was_training = model.training
    model.eval()
    try:
        for batch in token_batches:
            ids = batch.to(dev)
            if ids.dim() == 1:
                ids = ids.unsqueeze(0)
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
        for moe_mod, orig_fwd in saved_moe_forwards:
            moe_mod.forward = orig_fwd  # type: ignore[method-assign]
        if was_training:
            model.train()

    out: dict[str, torch.Tensor] = {}
    for name, mod in named_modules.items():
        in_f = (
            mod.base.in_features
            if isinstance(mod, FastLoRALinear)
            else getattr(mod, "in_features", 0)
        )
        if name in covs and counts[name] > 0:
            out[name] = covs[name] / float(counts[name])
        else:
            out[name] = torch.zeros((in_f, in_f), dtype=torch.float64)
    return out


def alphaedit_closed_form_delta(
    residual: torch.Tensor,
    keys: torch.Tensor,
    null_proj: torch.Tensor,
    *,
    ridge_lambda: float = 1.0,
) -> torch.Tensor:
    """Solve the exact ICLR 2025 AlphaEdit closed-form weight update in FP64.

    Args:
        residual: `[d_out, M]` desired output delta `R` for `M` facts.
        keys: `[d_in, M]` activation keys `K_1` for the `M` facts.
        null_proj: `[d_in, d_in]` null-space projector `P` satisfying `P K_0 ≈ 0`.
        ridge_lambda: L2 damping `lambda > 0` for numerical stability.

    Returns:
        `delta_w` of shape `[d_out, d_in]` satisfying:
            `Delta_W = R K_1^T P (K_1 K_1^T P + lambda I)^{-1}`
        and `Delta_W K_0 ≈ 0`.
    """
    r64 = residual.to(dtype=torch.float64, device="cpu")
    k64 = keys.to(dtype=torch.float64, device="cpu")
    p64 = null_proj.to(dtype=torch.float64, device="cpu")
    d_in = k64.size(0)

    kp = p64 @ k64
    m = kp.size(1)
    mean_energy = float((kp * kp).sum().item()) / float(max(m, 1))
    eff_lambda = max(ridge_lambda * mean_energy, 1e-12)
    if m <= d_in:
        gram = kp.T @ kp + eff_lambda * torch.eye(m, dtype=torch.float64)
        coeff = torch.linalg.solve(gram, r64.T).T
        delta_w = coeff @ kp.T
    else:
        lhs = kp @ kp.T + eff_lambda * torch.eye(d_in, dtype=torch.float64)
        rhs = kp @ r64.T
        delta_w = torch.linalg.solve(lhs, rhs).T @ p64
    return delta_w
