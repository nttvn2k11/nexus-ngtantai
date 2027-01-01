"""Standalone, drop-in ``LensAttention`` module for PyTorch.

Extracted from ``src/model/attention/lens.py`` and ``src/model/recency.py`` so
anyone can benchmark or drop ``LensAttention`` into an arbitrary PyTorch
transformer block without importing the full NEXUS stack.

Mathematical formulation
------------------------
Given input hidden states ``X`` of shape ``(B, S, D_model)``:

1. **QKV Projection with Grouped-Query Sharing:**
   ``Q`` has ``H`` query heads of dimension ``d``, while ``K`` and ``V`` share
   ``H_kv`` KV heads (``H`` divisible by ``H_kv``).

2. **Unit-Sphere Angular Scoring (when ``scoring="angular"``):**
   ``q_hat = Q / max(||Q||_2, eps)``, ``k_hat = K / max(||K||_2, eps)``.

3. **Per-Head Read Lens (``A_h``):**
   Each query head ``h`` reads the shared key space through a learned lens:
   - Full lens: ``q'_h = q_hat_h @ A_h``, initialized to ``A_h = I_d``.
   - Low-rank lens (``0 < lens_rank < d``): ``q'_h = q_hat_h + (q_hat_h @ B_h) @ C_h``,
     with ``C_h`` zero-initialized so the layer starts as the identity.
   - Optional scalar gate ``g_h = sigmoid(lens_gate_h)`` interpolating between
     ``q_hat_h`` and ``q'_h``: ``q''_h = (1 - g_h) * q_hat_h + g_h * q'_h``.

4. **Per-Head Learned Temperature:**
   ``tau_h = min(exp(log_temperature_h), temperature_max)``, initialized at
   ``sqrt(d)``. Scaling is applied to queries: ``q_scaled_h = tau_h * q''_h``.

5. **Log-Distance Recency Prior (when ``use_recency=True``):**
   For query position ``t`` and key position ``s <= t``:
   ``bias_h(t, s) = -rate_h * log1p(max(t - s, 0))``, where
   ``rate_h = min(softplus(raw_rate_h), rate_max) > 0``.

6. **Scaled Attention & Output Projection:**
   ``logits_h = q_scaled_h @ k_hat_{g(h)}^T + bias_h``
   (plus causal mask), followed by softmax and ``O_proj(concat_h(attn_h @ V_{g(h)}))``.

Shapes
------
- Input ``hidden_states``: ``(B, S, hidden_size)``
- Output ``output``: ``(B, S, hidden_size)``
- Optional ``past_kv`` / ``present_kv``: tuple ``(K, V)`` each of shape
  ``(B, num_kv_heads, S_total, head_dim)``
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

ScoringMode = Literal["angular", "dot_product"]


def _normalize_l2(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """L2-normalize along the last dimension with numerical floor."""
    return F.normalize(x, p=2, dim=-1, eps=eps)


def _inverse_softplus(value: float) -> float:
    """Return ``y`` such that ``softplus(y) == value`` for ``value > 0``."""
    return math.log(math.expm1(value))


class LogDistancePrior(nn.Module):
    """Per-head additive log-distance recency bias ``-rate[h] * log1p(t - s)``."""

    def __init__(
        self,
        num_heads: int,
        rate_init: float = 0.05,
        rate_max: float = 8.0,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.rate_max = rate_max
        self.trainable = trainable
        init_val = _inverse_softplus(max(rate_init, 1e-6))
        self.raw_rate = nn.Parameter(torch.full((num_heads,), init_val, dtype=torch.float32))

    def rates(self) -> torch.Tensor:
        """Positive per-head decay rates of shape ``(num_heads,)``."""
        r = F.softplus(self.raw_rate).clamp_max(self.rate_max)
        return r if self.trainable else r.detach()

    def bias(
        self,
        query_positions: torch.Tensor,
        key_positions: torch.Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Compute bias of shape ``(1, num_heads, S_q, S_k)``."""
        q_pos = query_positions.to(dtype=torch.float32).unsqueeze(-1)
        k_pos = key_positions.to(device=query_positions.device, dtype=torch.float32).unsqueeze(-2)
        dist = (q_pos - k_pos).clamp_min_(0.0).log1p_()
        rates = self.rates().to(device=dist.device, dtype=torch.float32).view(1, -1, 1, 1)
        return (-rates * dist.unsqueeze(0)).to(dtype=dtype)


class StandaloneLensAttention(nn.Module):
    """Drop-in NEXUS ``LensAttention`` supporting GQA baseline and ablations.

    Set:
    - ``scoring="dot_product", use_key_lens=False, use_recency=False`` for
      a standard GQA baseline.
    - ``scoring="angular", use_key_lens=True, use_recency=False`` for
      ``nexus_no_prior``.
    - ``scoring="angular", use_key_lens=True, use_recency=True`` for
      ``nexus_full``.
    """

    def __init__(
        self,
        hidden_size: int = 1280,
        num_heads: int = 20,
        num_kv_heads: int = 4,
        head_dim: int = 64,
        *,
        scoring: ScoringMode = "angular",
        use_key_lens: bool = True,
        lens_rank: int | None = None,
        use_lens_gate: bool = False,
        use_recency: bool = True,
        recency_rate_init: float = 0.05,
        recency_rate_max: float = 8.0,
        temperature_max: float = 64.0,
        bias: bool = False,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
            )
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_groups = num_heads // num_kv_heads
        self.scoring = scoring
        self.temperature_max = temperature_max
        self.dropout = dropout
        self.norm_eps = norm_eps

        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        self.qkv_proj = nn.Linear(hidden_size, q_dim + 2 * kv_dim, bias=bias)
        self.o_proj = nn.Linear(q_dim, hidden_size, bias=bias)

        self.key_lens: nn.Parameter | None = None
        self.lens_down: nn.Parameter | None = None
        self.lens_up: nn.Parameter | None = None
        self.lens_gate: nn.Parameter | None = None
        self.log_temperature: nn.Parameter | None = None
        self.recency: LogDistancePrior | None = None

        if scoring == "angular":
            if use_key_lens:
                if lens_rank is not None and 0 < lens_rank < head_dim:
                    down = torch.empty(num_heads, head_dim, lens_rank)
                    nn.init.normal_(down, mean=0.0, std=1.0 / math.sqrt(head_dim))
                    self.lens_down = nn.Parameter(down)
                    self.lens_up = nn.Parameter(torch.zeros(num_heads, lens_rank, head_dim))
                else:
                    self.key_lens = nn.Parameter(
                        torch.eye(head_dim).unsqueeze(0).repeat(num_heads, 1, 1)
                    )
                if use_lens_gate:
                    self.lens_gate = nn.Parameter(torch.zeros(num_heads))
            self.log_temperature = nn.Parameter(torch.full((num_heads,), 0.5 * math.log(head_dim)))
            if use_recency:
                self.recency = LogDistancePrior(
                    num_heads=num_heads,
                    rate_init=recency_rate_init,
                    rate_max=recency_rate_max,
                )

    def _apply_lens_and_temperature(self, query: torch.Tensor) -> torch.Tensor:
        if self.key_lens is not None:
            lensed = query @ self.key_lens.to(dtype=query.dtype, device=query.device)
            if self.lens_gate is not None:
                gate = torch.sigmoid(
                    self.lens_gate.to(dtype=query.dtype, device=query.device)
                ).view(1, -1, 1, 1)
                query = torch.lerp(query, lensed, gate)
            else:
                query = lensed
        elif self.lens_down is not None and self.lens_up is not None:
            down = query @ self.lens_down.to(dtype=query.dtype, device=query.device)
            correction = down @ self.lens_up.to(dtype=query.dtype, device=query.device)
            if self.lens_gate is not None:
                gate = torch.sigmoid(
                    self.lens_gate.to(dtype=query.dtype, device=query.device)
                ).view(1, -1, 1, 1)
                query = query + gate * correction
            else:
                query = query + correction

        if self.log_temperature is not None:
            temp = torch.exp(self.log_temperature.to(dtype=query.dtype, device=query.device)).clamp(
                max=self.temperature_max
            )
            query = query * temp.view(1, -1, 1, 1)
        return query

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        is_causal: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Run forward pass.

        Parameters
        ----------
        hidden_states:
            Tensor of shape ``(B, S, hidden_size)``.
        past_kv:
            Optional cached ``(key, value)`` tensors of shape
            ``(B, num_kv_heads, S_past, head_dim)``.
        use_cache:
            If ``True``, return updated ``(key, value)`` cache.
        is_causal:
            Apply causal mask over ``(S_q, S_k)``.
        """
        batch, seq_len, _ = hidden_states.shape
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)

        q = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.scoring == "angular":
            q = _normalize_l2(q, self.norm_eps)
            k = _normalize_l2(k, self.norm_eps)
            q = self._apply_lens_and_temperature(q)
            scale = 1.0
        else:
            scale = 1.0 / math.sqrt(self.head_dim)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        present_kv = (k, v) if use_cache else None

        k_exp = k.repeat_interleave(self.num_groups, dim=1) if self.num_groups > 1 else k
        v_exp = v.repeat_interleave(self.num_groups, dim=1) if self.num_groups > 1 else v

        total_len = k_exp.size(2)
        if self.recency is not None:
            q_start = total_len - seq_len
            if seq_len == 1 and total_len > 4096:
                attn_out = self._tiled_recency_decode(q, k_exp, v_exp, q_start, scale)
            elif seq_len > 1 and total_len > 4096:
                # Chunk queries so the recency bias stays small enough for 15 GiB GPUs
                # even at 131K context (e.g., 20 * 128 * 131072 * 2B ~= 671 MB in fp16).
                q_chunk = 128
                k_pos = torch.arange(0, total_len, device=q.device)
                outs = []
                for start in range(0, seq_len, q_chunk):
                    end = min(start + q_chunk, seq_len)
                    q_pos = torch.arange(q_start + start, q_start + end, device=q.device)
                    bias = self.recency.bias(q_pos, k_pos, dtype=q.dtype)
                    if is_causal:
                        causal = torch.triu(
                            torch.full(
                                (end - start, total_len),
                                float("-inf"),
                                device=q.device,
                                dtype=q.dtype,
                            ),
                            diagonal=q_start + start + 1,
                        )
                        bias = bias + causal.view(1, 1, end - start, total_len)
                    outs.append(
                        F.scaled_dot_product_attention(
                            q[:, :, start:end],
                            k_exp,
                            v_exp,
                            attn_mask=bias,
                            dropout_p=self.dropout if self.training else 0.0,
                            scale=scale,
                        )
                    )
                attn_out = torch.cat(outs, dim=2)
            else:
                q_pos = torch.arange(q_start, total_len, device=q.device)
                k_pos = torch.arange(0, total_len, device=q.device)
                bias = self.recency.bias(q_pos, k_pos, dtype=q.dtype)
                if is_causal and seq_len > 1:
                    causal = torch.triu(
                        torch.full(
                            (seq_len, total_len), float("-inf"), device=q.device, dtype=q.dtype
                        ),
                        diagonal=q_start + 1,
                    )
                    bias = bias + causal.view(1, 1, seq_len, total_len)
                attn_out = F.scaled_dot_product_attention(
                    q,
                    k_exp,
                    v_exp,
                    attn_mask=bias,
                    dropout_p=self.dropout if self.training else 0.0,
                    scale=scale,
                )
        else:
            use_native_causal = is_causal and past_kv is None
            attn_out = F.scaled_dot_product_attention(
                q,
                k_exp,
                v_exp,
                is_causal=use_native_causal,
                dropout_p=self.dropout if self.training else 0.0,
                scale=scale,
            )

        out = attn_out.transpose(1, 2).contiguous().view(batch, seq_len, q_dim)
        return self.o_proj(out), present_kv

    def _tiled_recency_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_pos: int,
        scale: float,
        chunk_size: int = 4096,
    ) -> torch.Tensor:
        """Online-softmax tiled decode avoiding full ``(1, H, 1, S_k)`` bias allocation."""
        assert self.recency is not None
        batch, heads, _, head_dim = q.shape
        total_len = k.size(2)
        rates = self.recency.rates().to(device=q.device, dtype=torch.float32).view(1, heads, 1, 1)

        m_i = torch.full((batch, heads, 1, 1), float("-inf"), device=q.device, dtype=torch.float32)
        l_i = torch.zeros((batch, heads, 1, 1), device=q.device, dtype=torch.float32)
        acc = torch.zeros((batch, heads, 1, head_dim), device=q.device, dtype=torch.float32)

        q_f = q.float() * scale
        for start in range(0, total_len, chunk_size):
            end = min(start + chunk_size, total_len)
            k_c = k[:, :, start:end, :].float()
            v_c = v[:, :, start:end, :].float()
            scores = q_f @ k_c.transpose(-2, -1)
            k_pos = torch.arange(start, end, device=q.device, dtype=torch.float32)
            dist = (float(q_pos) - k_pos).clamp_min_(0.0).log1p_().view(1, 1, 1, -1)
            scores = scores - rates * dist

            m_c = scores.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m_i, m_c)
            alpha = torch.exp(m_i - m_new)
            p_c = torch.exp(scores - m_new)
            l_i = l_i * alpha + p_c.sum(dim=-1, keepdim=True)
            acc = acc * alpha + p_c @ v_c
            m_i = m_new

        return (acc / l_i.clamp_min(1e-12)).to(dtype=q.dtype)


def count_extra_lens_params(module: StandaloneLensAttention) -> int:
    """Count parameters introduced by LensAttention beyond standard GQA."""
    total = 0
    for name, param in module.named_parameters():
        if name.startswith(("lens_", "key_lens", "log_temperature", "recency.")):
            total += param.numel()
    return total


if __name__ == "__main__":
    torch.manual_seed(0)
    layer = StandaloneLensAttention(hidden_size=1280, num_heads=20, num_kv_heads=4, head_dim=64)
    x = torch.randn(2, 16, 1280)
    y, kv = layer(x, use_cache=True)
    assert y.shape == x.shape
    assert kv is not None and kv[0].shape == (2, 4, 16, 64)
    print(
        f"StandaloneLensAttention OK | out={tuple(y.shape)} | kv={tuple(kv[0].shape)} | "
        f"extra_params={count_extra_lens_params(layer):,}"
    )
