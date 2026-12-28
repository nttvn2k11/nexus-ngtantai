"""Fold learned query lens into LensAttention attention weights."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from model.attention.state import _AttentionMixinState


class _LensFoldMixin(_AttentionMixinState):
    _lens_cache: Any

    def fold_q_lens(self) -> bool:
        """Fold learned query lens and gate permanently into qkv_proj Q weights."""
        if self.scoring != "lens_dot" or not isinstance(self.qkv_proj, nn.Linear):
            return False
        lens = self.effective_key_lens()
        if lens is None:
            return False

        with torch.no_grad():
            effective = lens.float()
            if self.lens_gate is not None:
                gate = torch.sigmoid(self.lens_gate.float()).view(-1, 1, 1)
                eye = torch.eye(
                    self.head_dimension, dtype=effective.dtype, device=effective.device
                ).unsqueeze(0)
                effective = (1.0 - gate) * eye + gate * effective

            q_width = self.num_heads * self.head_dimension
            w_q = self.qkv_proj.weight[:q_width].view(
                self.num_heads, self.head_dimension, self.hidden_size
            )
            w_q_new = torch.einsum("hde,hdk->hek", effective, w_q.float()).to(dtype=w_q.dtype)
            self.qkv_proj.weight[:q_width].copy_(w_q_new.reshape(q_width, self.hidden_size))
            if self.qkv_proj.bias is not None:
                b_q = self.qkv_proj.bias[:q_width].view(self.num_heads, self.head_dimension)
                b_q_new = torch.einsum("hd,hde->he", b_q.float(), effective).to(dtype=b_q.dtype)
                self.qkv_proj.bias[:q_width].copy_(b_q_new.reshape(q_width))

            if self.key_lens is not None:
                eye_param = torch.eye(
                    self.head_dimension,
                    dtype=self.key_lens.dtype,
                    device=self.key_lens.device,
                )
                self.key_lens.copy_(eye_param.unsqueeze(0).expand_as(self.key_lens))
            if self.lens_up is not None:
                self.lens_up.zero_()
            self._lens_cache = None
        return True

    def fold_ced_value_lens(self) -> bool:
        """Fold learned CED value lens permanently into o_proj weights."""
        if (
            self.ced_value_lens is None
            or not isinstance(self.o_proj, nn.Linear)
            or self.output_gate is not None
        ):
            return False

        with torch.no_grad():
            groups = self.num_heads // self.shared_kv_heads
            v_lens = self.ced_value_lens.float().repeat_interleave(groups, dim=0)
            w_o = self.o_proj.weight.view(self.hidden_size, self.num_heads, self.head_dimension)
            w_o_new = torch.einsum("ohe,hde->ohd", w_o.float(), v_lens).to(dtype=w_o.dtype)
            self.o_proj.weight.copy_(
                w_o_new.reshape(self.hidden_size, self.num_heads * self.head_dimension)
            )
            eye_param = torch.eye(
                self.head_dimension,
                dtype=self.ced_value_lens.dtype,
                device=self.ced_value_lens.device,
            )
            self.ced_value_lens.copy_(eye_param.unsqueeze(0).expand_as(self.ced_value_lens))
        return True

    def effective_key_lens(self) -> torch.Tensor | None:
        """Full lens matrix ``(num_heads, d, d)`` or ``None``.

        The full form returns ``key_lens`` directly. The low-rank form reconstructs
        ``A_h = I + B_h @ C_h`` from ``lens_down`` (d, r) and ``lens_up`` (r, d),
        adding the identity broadcast across heads. No lens returns ``None``. This
        is only used for inspection/diagnostics (tests, orthogonality
        regularization, tools), NOT called in forward because it materializes a
        ``d x d`` matrix that forward avoids.
        """

        if self.key_lens is not None:
            return self.key_lens
        if self.lens_down is not None and self.lens_up is not None:
            correction = self.lens_down @ self.lens_up
            identity = torch.eye(
                self.head_dimension, dtype=correction.dtype, device=correction.device
            )
            return identity + correction
        return None

    def _folded_lens(
        self,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Fused lens with mix gate and temperature, built once per weight set.

        The three discrete transforms of forward — lens multiply ``q A_h``, mix with
        ``q`` by gate ``g_h``, then scale by temperature ``T_h`` — are all linear
        in ``q``, so they fold into a single multiply:

        * full lens: ``T_h ((1 - g_h) q + g_h q A_h) = q (T_h ((1 - g_h) I + g_h A_h))``;
        * low-rank form ``A_h = I + B_h C_h``: ``T_h q + (q (T_h B_h)) (g_h C_h)``,
          still two low-rank multiplies as before but no mix.

        Thus each layer pays a single matrix call, with no ``sigmoid``, ``exp``,
        ``clamp`` or four broadcast multiply/add passes. The result is cached by
        param ``id`` and version, so build cost is paid once per weight set rather
        than every step.

        Only use with autograd disabled: the fused tensor is constant, so using it
        in training loses gradients through lens parameters. The training path
        keeps the discrete ops.
        """

        p0, p1, p2, p3, p4 = (
            self.key_lens,
            self.lens_down,
            self.lens_up,
            self.lens_gate,
            self.log_temperature,
        )
        signature = (
            dtype,
            device,
            self.scoring,
            self.temperature_max,
            None if p0 is None else (id(p0), p0._version),
            None if p1 is None else (id(p1), p1._version),
            None if p2 is None else (id(p2), p2._version),
            None if p3 is None else (id(p3), p3._version),
            None if p4 is None else (id(p4), p4._version),
        )
        cached = self._lens_cache
        if cached is not None and cached[0] == signature:
            c0, c1, c2, c3, c4 = cached[1]
            if c0 is p0 and c1 is p1 and c2 is p2 and c3 is p3 and c4 is p4:
                return cached[2]
        with torch.no_grad():
            folded = self._build_folded_lens(dtype, device)
        self._lens_cache = (signature, (p0, p1, p2, p3, p4), folded)
        return folded

    def _build_folded_lens(
        self,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Build fused tensors; no in-place writes touch parameters.

        Every returned tensor is new (or the parameter itself when nothing needs
        folding), so the cache never corrupts trainable weights.
        """

        temperature = (
            torch.exp(self.log_temperature.to(device=device, dtype=torch.float32)).clamp(
                max=self.temperature_max
            )
            if self.scoring == "angular" and self.log_temperature is not None
            else None
        )
        gate = (
            None
            if self.lens_gate is None
            else torch.sigmoid(self.lens_gate.to(device=device, dtype=torch.float32))
        )
        if self.key_lens is not None:
            lens = self.key_lens.to(device=device, dtype=dtype)
            if gate is None and temperature is None:
                return lens, None, None
            lens_f = self.key_lens.to(device=device, dtype=torch.float32)
            combined = (
                lens_f.clone()
                if gate is None
                else torch.eye(self.head_dimension, dtype=torch.float32, device=device)
                .expand_as(lens_f)
                .lerp(lens_f, gate.view(-1, 1, 1))
            )
            if temperature is not None:
                combined.mul_(temperature.view(-1, 1, 1))
            return combined.to(dtype=dtype), None, None
        if self.lens_down is not None and self.lens_up is not None:
            down = self.lens_down.to(dtype=dtype, device=device)
            up = self.lens_up.to(dtype=dtype, device=device)
            if torch.count_nonzero(up) == 0:
                return (
                    None,
                    None,
                    None if temperature is None else temperature.to(dtype=dtype).view(1, -1, 1, 1),
                )
            if temperature is not None and gate is not None:
                outer = (gate * temperature).view(-1, 1, 1)
            elif temperature is not None:
                outer = temperature.view(-1, 1, 1)
            elif gate is not None:
                outer = gate.view(-1, 1, 1)
            else:
                outer = None
            if outer is None:
                return down, up, None
            up_eff = (self.lens_up.to(device=device, dtype=torch.float32) * outer).to(dtype=dtype)
            return (
                down,
                up_eff,
                None if temperature is None else temperature.to(dtype=dtype).view(1, -1, 1, 1),
            )
        return (
            None,
            None,
            None if temperature is None else temperature.to(dtype=dtype).view(1, -1, 1, 1),
        )
