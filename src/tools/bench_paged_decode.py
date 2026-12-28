r"""
Measures decode latency of the paged cache by KV page size and stream tile.

It tiles its historical cache in *tiles*: ``tile_tokens`` tokens grouped into a
chunk, equivalent to ``tile_tokens / block_size`` pages per read. The two
parameters trade off in opposite directions -- ``block_size`` decides the tokens
wasted at the last page, ``tile_tokens`` decides the number of torch calls per
step -- so the benchmark sweeps both, and ``--tile-tokens 0`` (or 1) reproduces
the one-page-per-chunk path for a direct comparison.

This benchmark keeps the model outside the measurement loop: one layer, one
token query, and a synthetic history of the required length. Results therefore
isolate the cache path and can be compared across machines.

Example::

    python3 -m tools.bench_paged_decode --block-sizes 16,32,64,128 --context-lengths
    4096,16384,65536 --tile-tokens 0,2048

The reported latency is for one layer; multiply by the number of model layers
for a rough estimate of full-model decode. Run on GPU for real numbers, and
pass ``--device cpu`` to compare overhead costs when there is no GPU.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from inference.kv_cache import PagedKVCache

_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _parse_tiles(value: str) -> list[int]:
    values = [int(part) for part in value.split(",") if part.strip()]
    if not values or any(item < 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated non-negative integers")
    return values


def _parse_ints(value: str) -> list[int]:
    values = [int(part) for part in value.split(",") if part.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _fill_history(
    cache: PagedKVCache,
    *,
    context_length: int,
    num_kv_heads: int,
    head_dimension: int,
    dtype: torch.dtype,
    device: torch.device,
    chunk_size: int,
) -> None:
    cache.allocate(1)
    cache.reserve_for_length(0, context_length)
    for start in range(0, context_length, chunk_size):
        tokens = min(chunk_size, context_length - start)
        key = torch.randn(
            num_kv_heads,
            tokens,
            head_dimension,
            device=device,
            dtype=torch.float32,
        ).to(dtype)
        value = torch.randn(
            num_kv_heads,
            tokens,
            head_dimension,
            device=device,
            dtype=torch.float32,
        ).to(dtype)
        cache.append(0, 0, key, value)


def _measure(
    cache: PagedKVCache,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    context_length: int,
    scale: float,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> float:
    def call() -> None:
        cache.paged_attention_batch(
            query,
            [0],
            0,
            history_ends=[context_length],
            scale=scale,
            suffix_key=key,
            suffix_value=value,
        )

    for _ in range(warmup):
        call()
    _synchronize(device)
    timings: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        call()
        _synchronize(device)
        timings.append((time.perf_counter() - started) * 1000.0)
    return statistics.median(timings)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-sizes", type=_parse_ints, default=[16, 32, 64, 128])
    parser.add_argument("--context-lengths", type=_parse_ints, default=[4096, 16384, 65536])
    parser.add_argument("--layers", type=int, default=24, help="layer-count estimate")
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--repeat-kv", type=int, default=1, help="query heads per kv head")
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="bfloat16")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument(
        "--tile-tokens",
        type=_parse_tiles,
        default=[2048],
        help="KV tokens gathered into one streamed tile (0 or 1 = one page per chunk)",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--json", type=Path, default=None, help="write results here")
    args = parser.parse_args()

    if args.layers <= 0 or args.kv_heads <= 0 or args.head_dim <= 0 or args.repeat_kv <= 0:
        parser.error("layers, kv-heads, head-dim and repeat-kv must be positive")
    if args.warmup < 0 or args.repeats <= 0:
        parser.error("warmup must be non-negative and repeats must be positive")

    device = torch.device(args.device)
    dtype = _DTYPES[args.dtype]
    query_heads = args.kv_heads * args.repeat_kv
    scale = 1.0 / (args.head_dim**0.5)
    results: list[dict[str, float | int]] = []

    for tile_tokens in args.tile_tokens:
        for block_size in args.block_sizes:
            for context_length in args.context_lengths:
                cache = PagedKVCache(
                    num_layers=1,
                    num_kv_heads=args.kv_heads,
                    head_dimension=args.head_dim,
                    block_size=block_size,
                    dtype=dtype,
                    device=device,
                    tile_tokens=tile_tokens,
                )
                _fill_history(
                    cache,
                    context_length=context_length,
                    num_kv_heads=args.kv_heads,
                    head_dimension=args.head_dim,
                    dtype=dtype,
                    device=device,
                    chunk_size=min(args.chunk_size, context_length),
                )
                query = torch.randn(
                    1,
                    query_heads,
                    1,
                    args.head_dim,
                    device=device,
                    dtype=torch.float32,
                ).to(dtype)
                key = torch.randn(
                    1,
                    args.kv_heads,
                    1,
                    args.head_dim,
                    device=device,
                    dtype=torch.float32,
                ).to(dtype)
                value = torch.randn(
                    1,
                    args.kv_heads,
                    1,
                    args.head_dim,
                    device=device,
                    dtype=torch.float32,
                ).to(dtype)
                per_layer_ms = _measure(
                    cache,
                    query,
                    key,
                    value,
                    context_length=context_length,
                    scale=scale,
                    device=device,
                    warmup=args.warmup,
                    repeats=args.repeats,
                )
                results.append(
                    {
                        "tile_tokens": tile_tokens,
                        "block_size": block_size,
                        "context_length": context_length,
                        "pages_per_layer": (context_length + block_size - 1) // block_size,
                        "per_layer_ms": round(per_layer_ms, 4),
                        "estimated_model_ms": round(per_layer_ms * args.layers, 4),
                    }
                )
                print(
                    f"tile={tile_tokens:>5} block={block_size:>3} "
                    f"context={context_length:>7} "
                    f"pages={(context_length + block_size - 1) // block_size:>6} "
                    f"layer={per_layer_ms:8.3f} ms  "
                    f"model~{per_layer_ms * args.layers:8.3f} ms",
                    flush=True,
                )
                del cache

    artifact = {
        "device": str(device),
        "dtype": args.dtype,
        "layers": args.layers,
        "kv_heads": args.kv_heads,
        "head_dimension": args.head_dim,
        "query_heads": query_heads,
        "repeats": args.repeats,
        "results": results,
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
