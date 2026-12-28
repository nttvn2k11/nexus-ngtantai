"""AlphaEditMapper: edit weights via null space."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from model.moe.moe import Expert, MoEMLP
from training.knowledge_to_param.common import (
    AlphaEditConfig,
    AlphaEditReport,
    KnowledgeFact,
    _expert_down_input,
    get_decoder_layers,
    get_layer_down_projs,
)
from training.knowledge_to_param.projector import (
    alphaedit_closed_form_delta,
    collect_module_covariances,
    compute_nullspace_projector,
)


class AlphaEditMapper:
    """Null-space constrained closed-form Knowledge-to-Parameter mapper for NEXUS."""

    def __init__(self, model: nn.Module, config: AlphaEditConfig | None = None) -> None:
        self.model = model
        self.config = config or AlphaEditConfig()
        self.layers = get_decoder_layers(model)
        self.device = next(model.parameters()).device

    def _fact_prob_and_loss(
        self,
        fact: KnowledgeFact,
        *,
        hook_layer_idx: int | None = None,
        delta_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        full_ids = fact.prompt_ids + fact.target_ids
        if len(fact.prompt_ids) < 1 or len(fact.target_ids) < 1:
            raise ValueError("KnowledgeFact must have non-empty prompt_ids and target_ids")
        subj_pos = len(fact.prompt_ids) - 1
        inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=self.device)
        tgt_ids = torch.tensor(fact.target_ids, dtype=torch.long, device=self.device)

        handle = None
        if hook_layer_idx is not None and delta_vec is not None:
            layer = self.layers[hook_layer_idx]

            def _add_delta(_mod: nn.Module, _inp: Any, output: Any) -> Any:
                h = output[0] if isinstance(output, tuple) else output
                h_mod = h.clone()
                h_mod[:, subj_pos, :] = h_mod[:, subj_pos, :] + delta_vec.to(dtype=h.dtype)
                if isinstance(output, tuple):
                    return (h_mod, *output[1:])
                return h_mod

            handle = layer.register_forward_hook(_add_delta)

        try:
            n_tgt = len(fact.target_ids)
            out = self.model(
                input_ids=inp, use_cache=False, return_logits=True, logits_to_keep=n_tgt
            )
            logits = out.logits[0, -n_tgt:, :].float()
            loss = F.cross_entropy(logits, tgt_ids)
            with torch.no_grad():
                probs = F.softmax(logits, dim=-1)
                tok_probs = probs[torch.arange(n_tgt, device=self.device), tgt_ids]
                geom_prob = float(tok_probs.clamp(min=1e-12).log().mean().exp().item())
            return loss, geom_prob
        finally:
            if handle is not None:
                handle.remove()

    def _optimize_target_delta(
        self,
        fact: KnowledgeFact,
        target_layer_idx: int,
    ) -> tuple[torch.Tensor, float]:
        """Optimize minimal residual shift `delta` at `target_layer_idx` for one fact."""
        subj_pos = len(fact.prompt_ids) - 1
        inp_prompt = torch.tensor([fact.prompt_ids], dtype=torch.long, device=self.device)

        base_h: list[torch.Tensor] = []

        def _cap(_m: nn.Module, _i: Any, output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output
            base_h.append(h[0, subj_pos, :].detach().float())

        h_cap = self.layers[target_layer_idx].register_forward_hook(_cap)
        with torch.no_grad():
            self.model(input_ids=inp_prompt, use_cache=False, logits_to_keep=1)
            _, prob_before = self._fact_prob_and_loss(fact)
        h_cap.remove()

        h_norm = float(base_h[0].norm().item()) if base_h else 1.0
        max_norm = max(self.config.clamp_norm_factor * h_norm, 1e-3)
        hidden_size = base_h[0].numel()

        delta = torch.zeros(
            hidden_size, dtype=torch.float32, device=self.device, requires_grad=True
        )
        opt = torch.optim.Adam([delta], lr=self.config.v_lr)

        prev_req = [p.requires_grad for p in self.model.parameters()]
        for p in self.model.parameters():
            p.requires_grad_(False)
        try:
            for _ in range(self.config.v_steps):
                opt.zero_grad()
                ce, prob = self._fact_prob_and_loss(
                    fact, hook_layer_idx=target_layer_idx, delta_vec=delta
                )
                reg = self.config.v_weight_decay * (delta.pow(2).sum() / max(h_norm * h_norm, 1e-6))
                total = ce + reg
                total.backward()
                opt.step()
                with torch.no_grad():
                    dn = delta.norm()
                    if dn > max_norm:
                        delta.mul_(max_norm / dn)
                if prob >= 0.98:
                    break
        finally:
            for p, req in zip(self.model.parameters(), prev_req, strict=False):
                p.requires_grad_(req)

        return delta.detach().to(dtype=torch.float64, device="cpu"), prob_before

    @torch.no_grad()
    def _capture_layer_keys_and_outputs(
        self,
        layer_idx: int,
        facts: Sequence[KnowledgeFact],
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Collect per-down_proj input keys `[d_in, M]` and layer hidden `[d_out, M]`."""
        layer = self.layers[layer_idx]
        down_projs = get_layer_down_projs(layer)
        keys_per_mod: dict[str, list[torch.Tensor]] = {name: [] for name, _ in down_projs}
        h_outs: list[torch.Tensor] = []

        for fact in facts:
            subj_pos = len(fact.prompt_ids) - 1
            inp = torch.tensor([fact.prompt_ids], dtype=torch.long, device=self.device)
            captured_k: dict[str, torch.Tensor] = {}
            captured_h: list[torch.Tensor] = []
            handles: list[Any] = []

            def _make_k_hook(
                mname: str,
                expected_in: int,
                position: int,
                captured: dict[str, torch.Tensor],
            ):
                def _pre(_m: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                    x = inputs[0]
                    if x.dim() == 3:
                        vec = x[0, position, :].detach().to(dtype=torch.float64, device="cpu")
                    elif x.dim() == 2:
                        idx = min(position, x.size(0) - 1)
                        vec = x[idx, :].detach().to(dtype=torch.float64, device="cpu")
                    else:
                        vec = torch.zeros(expected_in, dtype=torch.float64)
                    captured[mname] = vec

                return _pre

            def _make_h_hook(captured: list[torch.Tensor], position: int):
                def _h_hook(_m: nn.Module, _i: Any, output: Any) -> None:
                    h = output[0] if isinstance(output, tuple) else output
                    captured.append(
                        h[0, position, :].detach().to(dtype=torch.float64, device="cpu")
                    )

                return _h_hook

            def _make_moe_wrapper(
                moe: MoEMLP,
                original: Any,
                captured: dict[str, torch.Tensor],
                position: int,
            ):
                def _wrapped_moe(hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                    x_tok = hidden_states[0, position : position + 1, :]
                    for e_idx, exp in enumerate(moe.experts):
                        expert = cast(Expert, exp)
                        k_vec = (
                            _expert_down_input(expert, x_tok)[0]
                            .detach()
                            .to(dtype=torch.float64, device="cpu")
                        )
                        captured[f"mlp.experts.{e_idx}.down_proj"] = k_vec
                    return original(hidden_states, *args, **kwargs)

                return _wrapped_moe

            mlp = getattr(layer, "mlp", None)
            saved_moe: tuple[MoEMLP, Any] | None = None
            if isinstance(mlp, MoEMLP):
                orig_fwd = mlp.forward
                mlp.forward = _make_moe_wrapper(  # type: ignore[method-assign]
                    mlp, orig_fwd, captured_k, subj_pos
                )
                saved_moe = (mlp, orig_fwd)
            else:
                for name, lin in down_projs:
                    handles.append(
                        lin.register_forward_pre_hook(
                            _make_k_hook(name, lin.in_features, subj_pos, captured_k)
                        )
                    )
            handles.append(layer.register_forward_hook(_make_h_hook(captured_h, subj_pos)))
            try:
                self.model(input_ids=inp, use_cache=False, logits_to_keep=1)
            finally:
                for h in handles:
                    h.remove()
                if saved_moe is not None:
                    saved_moe[0].forward = saved_moe[1]  # type: ignore[method-assign]

            for name, lin in down_projs:
                keys_per_mod[name].append(
                    captured_k.get(name, torch.zeros(lin.in_features, dtype=torch.float64))
                )
            h_outs.append(captured_h[0])

        stacked_keys = {name: torch.stack(vecs, dim=1) for name, vecs in keys_per_mod.items()}
        stacked_h = torch.stack(h_outs, dim=1)
        return stacked_keys, stacked_h

    def apply(
        self,
        facts: Sequence[KnowledgeFact],
        preserved_batches: Sequence[torch.Tensor],
    ) -> AlphaEditReport:
        """Execute full AlphaEdit Knowledge-to-Parameter Mapping in-place."""
        t0 = time.perf_counter()
        if not facts:
            raise ValueError("facts must be non-empty")

        n_layers = len(self.layers)
        edit_layers = tuple(
            sorted({layer for layer in self.config.edit_layers if 0 <= layer < n_layers})
        )
        if not edit_layers:
            raise ValueError(
                f"No valid edit_layers in {self.config.edit_layers} for {n_layers}-layer model"
            )

        was_training = self.model.training
        self.model.eval()

        named_targets: dict[str, nn.Module] = {}
        for li in edit_layers:
            for sub, lin in get_layer_down_projs(self.layers[li]):
                named_targets[f"layers.{li}.{sub}"] = lin

        covs = collect_module_covariances(
            self.model, named_targets, preserved_batches, device=self.device
        )
        projectors: dict[str, torch.Tensor] = {}
        null_ratios: dict[str, float] = {}
        for full_name, cov in covs.items():
            proj, st = compute_nullspace_projector(
                cov,
                null_threshold=self.config.null_threshold,
                min_null_ratio=self.config.min_null_ratio,
                max_null_ratio=self.config.max_null_ratio,
            )
            projectors[full_name] = proj
            null_ratios[full_name] = st.null_dim / float(max(st.total_dim, 1))

        top_layer = edit_layers[-1]
        target_deltas: list[torch.Tensor] = []
        probs_before: list[float] = []
        n_facts = len(facts)
        for idx, fact in enumerate(facts, start=1):
            d_vec, p0 = self._optimize_target_delta(fact, top_layer)
            target_deltas.append(d_vec)
            probs_before.append(p0)
            if self.config.progress_every > 0 and (
                idx == 1 or idx % self.config.progress_every == 0 or idx == n_facts
            ):
                print(
                    f"[AlphaEdit] target residuals {idx}/{n_facts} "
                    f"(last_p0={p0:.4f}, elapsed={time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

        _, top_h_orig = self._capture_layer_keys_and_outputs(top_layer, facts)
        target_h_top = top_h_orig + torch.stack(target_deltas, dim=1)

        max_drift = 0.0
        n_edit = len(edit_layers)
        for step_idx, li in enumerate(edit_layers):
            _, cur_top_h = self._capture_layer_keys_and_outputs(top_layer, facts)
            remaining = target_h_top - cur_top_h
            layer_residual = remaining / float(n_edit - step_idx)

            down_projs = get_layer_down_projs(self.layers[li])
            keys_map, _ = self._capture_layer_keys_and_outputs(li, facts)
            n_exp = max(len(down_projs), 1)
            mlp = getattr(self.layers[li], "mlp", None)
            if isinstance(mlp, MoEMLP) and mlp.normalize_expert_weights:
                per_mod_residual = layer_residual
            else:
                per_mod_residual = layer_residual / float(n_exp)

            for sub, lin in down_projs:
                full_name = f"layers.{li}.{sub}"
                k1 = keys_map[sub]
                if k1.abs().max().item() < 1e-12:
                    continue
                proj = projectors[full_name]
                dw = alphaedit_closed_form_delta(
                    per_mod_residual,
                    k1,
                    proj,
                    ridge_lambda=self.config.ridge_lambda,
                )
                if not torch.isfinite(dw).all():
                    raise RuntimeError(f"Non-finite AlphaEdit weight update at {full_name}")
                c0 = covs[full_name]
                w0 = lin.weight.detach().to(dtype=torch.float64, device="cpu")
                num = float((dw @ c0 * dw).sum().clamp(min=0.0).sqrt().item())
                den = float((w0 @ c0 * w0).sum().clamp(min=1e-12).sqrt().item())
                max_drift = max(max_drift, num / den)

                with torch.no_grad():
                    lin.weight.add_(dw.to(dtype=lin.weight.dtype, device=lin.weight.device))

        probs_after: list[float] = []
        with torch.no_grad():
            for fact in facts:
                _, p1 = self._fact_prob_and_loss(fact)
                probs_after.append(p1)

        if was_training:
            self.model.train()

        mean_p0 = sum(probs_before) / len(probs_before)
        mean_p1 = sum(probs_after) / len(probs_after)
        import math

        mean_gain = sum(
            math.log(max(p1, 1e-12)) - math.log(max(p0, 1e-12))
            for p0, p1 in zip(probs_before, probs_after, strict=False)
        ) / len(probs_before)

        return AlphaEditReport(
            num_facts=len(facts),
            edit_layers=edit_layers,
            mean_prob_before=mean_p0,
            mean_prob_after=mean_p1,
            mean_logprob_gain=mean_gain,
            max_preserved_drift=max_drift,
            null_ratios=null_ratios,
            elapsed_s=time.perf_counter() - t0,
        )
