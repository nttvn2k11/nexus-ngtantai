r"""
Compares PagedKVCache (bf16) with KVQuantizedCache (int8/fp8/fp4/fp2).

This script is a manual benchmark/accuracy harness, not part of the training or
inference pipeline. Run::

    python -m tools.kv_cache_eval            # memory + error + speed
    python -m tools.kv_cache_eval --only speed

All measurements are exploratory on the machine running them; no result here is
recorded as ``BENCHMARKED`` in the documentation.
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Sequence
from typing import Any

import torch

from inference.kv_cache import KVQuantizedCache, PagedKVCache

GEOM: dict[str, Any] = {
    "num_layers": 8,
    "num_kv_heads": 4,
    "head_dimension": 64,
    "block_size": 16,
    "dtype": torch.bfloat16,
}


def memory_table(
    context: int = 4096,
    geom: dict[str, Any] = GEOM,
) -> list[dict[str, Any]]:
    torch.manual_seed(0)
    torch.set_num_threads(4)
    rows = []
    for name in ("bf16", "int8", "fp8", "fp4", "fp2"):
        cache = (
            PagedKVCache(**geom) if name == "bf16" else KVQuantizedCache(**geom, quantization=name)
        )
        bytes_per_token_all = cache.bytes_per_block / geom["block_size"]
        bytes_per_token_layer = bytes_per_token_all / geom["num_layers"]
        rows.append(
            {
                "mode": name,
                "bytes_per_block": cache.bytes_per_block,
                "bytes_per_token_per_layer": bytes_per_token_layer,
                "bytes_per_token_all_layers": bytes_per_token_all,
                "gib_at_4096": bytes_per_token_all * context / 1024**3,
                "default_dtype": str(cache.dtype),
                "storage": str(getattr(cache, "storage_dtype", geom["dtype"])),
            }
        )
    return rows


def cosine(a: torch.Tensor, b: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=dim, eps=1e-8)


def quant_error(dist: str = "gauss") -> dict[str, dict[str, float]]:
    torch.manual_seed(0)
    head_dim, n, heads = 128, 4096, 8
    if dist == "gauss":
        k = torch.randn(heads, n, head_dim)
        v = torch.randn(heads, n, head_dim)
    else:
        chan = torch.exp(1.6 * torch.randn(head_dim))
        chan[:2] *= 12.0
        k = torch.randn(heads, n, head_dim) * chan
        v = torch.randn(heads, n, head_dim) * chan
    q = torch.nn.functional.normalize(torch.randn(heads, head_dim), dim=-1)
    geom: dict[str, Any] = {
        "num_layers": 1,
        "num_kv_heads": heads,
        "head_dimension": head_dim,
        "block_size": 16,
        "dtype": torch.bfloat16,
    }
    res: dict[str, dict[str, float]] = {}
    for name in ("bf16", "int8", "fp8", "fp4", "fp2"):
        cache = (
            PagedKVCache(**geom) if name == "bf16" else KVQuantizedCache(**geom, quantization=name)
        )
        cache.allocate(1)
        cache.append(0, 0, k, v)
        kd, vd = cache.get(0, 0)
        if kd.dim() == 4:
            kd = kd[0]
            vd = vd[0]
        kd = kd.float()
        vd = vd.float()
        kf = k.float()
        vf = v.float()
        logits = torch.einsum("hd,hnd->hn", q, kf) / math.sqrt(head_dim)
        logits_q = torch.einsum("hd,hnd->hn", q, kd) / math.sqrt(head_dim)
        p = logits.softmax(-1)
        pq = logits_q.softmax(-1)
        kl = (p * (p.clamp_min(1e-12).log() - pq.clamp_min(1e-12).log())).sum(-1).mean().item()
        o = torch.einsum("hn,hnd->hd", p, vf)
        oq = torch.einsum("hn,hnd->hd", pq, vd)
        res[name] = {
            "cos_k": cosine(kf, kd).mean().item(),
            "cos_v": cosine(vf, vd).mean().item(),
            "rel_k": ((kf - kd).norm() / kf.norm()).item(),
            "rel_v": ((vf - vd).norm() / vf.norm()).item(),
            "kl": kl,
            "top1": (p.argmax(-1) == pq.argmax(-1)).float().mean().item(),
            "out_cos": cosine(o, oq).mean().item(),
        }
    return res


def speed(
    context: int = 2048,
    prefill: int = 512,
    geom: dict[str, Any] = GEOM,
) -> dict[str, dict[str, float]]:
    torch.manual_seed(0)
    torch.set_num_threads(4)
    kv_heads = int(geom["num_kv_heads"])
    heads_q = 12 if 12 % kv_heads == 0 else kv_heads * 2
    out: dict[str, dict[str, float]] = {}
    for name in ("bf16", "int8", "fp8", "fp4"):
        cache = (
            PagedKVCache(**geom) if name == "bf16" else KVQuantizedCache(**geom, quantization=name)
        )
        cache.allocate(1)
        k = torch.randn(geom["num_kv_heads"], prefill, geom["head_dimension"])
        t0 = time.perf_counter()
        for layer in range(geom["num_layers"]):
            cache.append(0, layer, k, k)
        prefill_ms = (time.perf_counter() - t0) * 1e3
        extra = context - prefill
        if extra > 0:
            ke = torch.randn(geom["num_kv_heads"], extra, geom["head_dimension"])
            for layer in range(geom["num_layers"]):
                cache.append(0, layer, ke, ke)
        q = torch.randn(1, heads_q, 1, geom["head_dimension"]) * 0.1
        for layer in range(geom["num_layers"]):
            cache.paged_attention_batch(q, [0], layer)
        t0 = time.perf_counter()
        for layer in range(geom["num_layers"]):
            cache.paged_attention_batch(q, [0], layer)
        decode_ms = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        for layer in range(geom["num_layers"]):
            cache.get(0, layer)
        get_ms = (time.perf_counter() - t0) * 1e3
        out[name] = {
            "prefill_ms": prefill_ms,
            "decode_step_ms": decode_ms,
            "gather_all_layers_ms": get_ms,
        }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        choices=("speed",),
        help="measure speed only, skipping memory tables and quantization error",
    )
    args = parser.parse_args(argv)
    if args.only == "speed":
        print("== speed (ctx=2048, prefill=512) ==")
        for name, row in speed().items():
            print(name, {key: round(value, 3) for key, value in row.items()})
        return 0
    print("== memory ==")
    for row in memory_table():
        print(row)
    for dist in ("gauss", "outlier"):
        print(f"== accuracy: {dist} ==")
        for name, row in quant_error(dist).items():
            print(name, {key: round(value, 5) for key, value in row.items()})
    print("== speed (ctx=2048, prefill=512) ==")
    for name, row in speed().items():
        print(name, {key: round(value, 3) for key, value in row.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
