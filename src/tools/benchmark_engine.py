r"""End-to-end inference benchmark: TTFT, decode throughput, and peak memory.

Builds a small random model and drives the real inference engine, so the numbers
include prefill, scheduling, sampling, and the chosen KV path (dense or paged).
It is a throughput/architecture probe, not a quality measurement: the weights are
random unless the caller supplies a checkpoint.

Example::

    python3 -m tools.benchmark_engine --device cuda --prompt-tokens 1024 \
        --new-tokens 128 --batch 4 --paged

The JSON output includes the environment (torch, device, CUDA name) and the exact
configuration so a result can be recorded as BENCHMARKED with a reproduction
command, per docs/architecture_specification.md.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections.abc import Sequence
from typing import Any

import torch

try:  # pragma: no cover - Windows has no resource module
    import resource
except ImportError:  # pragma: no cover
    resource = None  # type: ignore[assignment]

from inference.batching import GenerationRequest
from inference.engine.engine import InferenceEngine
from model.config import (
    AttentionConfig,
    InferenceConfig,
    ModelConfig,
    MoEConfig,
    RecencyConfig,
)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--dtype",
        default=None,
        help="float32, bfloat16, or float16 (default: bfloat16 on CUDA, float32 on CPU)",
    )
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--intermediate", type=int, default=512)
    parser.add_argument("--vocab", type=int, default=1024)
    parser.add_argument("--experts", type=int, default=1, help="1 disables MoE")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--paged", action="store_true", help="use the paged KV path")
    parser.add_argument(
        "--recency",
        choices=("log_distance", "none"),
        default="log_distance",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    args = parser.parse_args(argv)
    if args.prompt_tokens <= 0 or args.new_tokens <= 0 or args.batch <= 0:
        parser.error("prompt-tokens, new-tokens, and batch must be positive")
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    if args.experts > 1 and not 1 <= args.top_k <= args.experts:
        parser.error("--top-k must be in [1, --experts]")
    if args.prompt_tokens + args.new_tokens > args.context:
        parser.error("prompt-tokens + new-tokens must not exceed --context")
    return args


def _build_config(args: argparse.Namespace) -> ModelConfig:
    moe = (
        MoEConfig(num_experts=args.experts, num_experts_per_tok=args.top_k)
        if args.experts > 1
        else MoEConfig()
    )
    return ModelConfig(
        vocab_size=args.vocab,
        hidden_size=args.hidden,
        num_layers=args.layers,
        num_attention_heads=args.heads,
        shared_kv_heads=args.kv_heads,
        head_dimension=args.head_dim,
        intermediate_size=args.intermediate,
        max_context_length=args.context,
        embedding_dropout=0.0,
        residual_dropout=0.0,
        recency=RecencyConfig(mode=args.recency),
        moe=moe,
        attention=AttentionConfig(),
    )


def _environment(device: torch.device, args: argparse.Namespace, dtype: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": str(device),
        "dtype": dtype,
        "paged": args.paged,
        "recency": args.recency,
        "batch": args.batch,
        "prompt_tokens": args.prompt_tokens,
        "new_tokens": args.new_tokens,
        "config": {
            "hidden": args.hidden,
            "layers": args.layers,
            "heads": args.heads,
            "kv_heads": args.kv_heads,
            "head_dim": args.head_dim,
            "intermediate": args.intermediate,
            "vocab": args.vocab,
            "experts": args.experts,
            "top_k": args.top_k,
        },
    }
    if device.type == "cuda":
        result["cuda_device"] = torch.cuda.get_device_name(device)
        result["cuda_version"] = torch.version.cuda
    return result


def _peak_memory_mb(device: torch.device) -> float | None:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024**2)
    if resource is None:  # pragma: no cover - Windows
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS reports bytes.
    return usage / (1024 * 1024) if platform.system() == "Darwin" else usage / 1024


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    dtype_name = args.dtype or ("bfloat16" if device.type == "cuda" else "float32")
    if dtype_name not in {"float32", "bfloat16", "float16"}:
        raise ValueError(f"unsupported dtype: {dtype_name}")
    torch.manual_seed(args.seed)

    config = _build_config(args)
    inference_config = InferenceConfig(
        block_size=args.block_size,
        max_batch_size=args.batch,
        chunked_prefill_tokens=max(1, args.prompt_tokens),
        prefix_cache_enable=False,
        default_dtype=dtype_name,
    )
    engine = InferenceEngine(
        config,
        inference_config,
        device=args.device,
        paged_attention=args.paged,
    )

    prompt_ids = [((index * 7919 + 13) % args.vocab) for index in range(args.prompt_tokens)]
    warmup = GenerationRequest(
        request_id="warmup",
        prompt_ids=prompt_ids,
        max_new_tokens=args.new_tokens,
        temperature=0.0,
    )
    engine.generate_batch([warmup])  # allocation / kernel warmup

    samples: list[dict[str, float]] = []
    first_token: dict[str, float] = {}
    last_token: dict[str, float] = {}

    def callback(request_id: str, _token: int, _count: int) -> None:
        now = time.perf_counter()
        first_token.setdefault(request_id, now)
        last_token[request_id] = now

    for repeat in range(args.repeats):
        first_token.clear()
        last_token.clear()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        requests = [
            GenerationRequest(
                request_id=f"r{repeat}-{index}",
                prompt_ids=prompt_ids,
                max_new_tokens=args.new_tokens,
                temperature=0.0,
                stream=True,
                stream_callback=callback,
            )
            for index in range(args.batch)
        ]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        results = engine.generate_batch(requests)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started

        generated = sum(len(result.generated_ids) for result in results)
        if generated == 0:
            raise RuntimeError("benchmark produced no tokens; check --new-tokens")
        ttft_values = [
            first_token[result.request_id] - started
            for result in results
            if result.request_id in first_token
        ]
        if not ttft_values:
            raise RuntimeError("benchmark produced no streamed tokens; check --new-tokens")
        first_overall = min(first_token.values())
        decode_seconds = max(elapsed - (first_overall - started), 1e-9)
        decode_tokens = max(0, generated - len(ttft_values))
        samples.append(
            {
                "ttft_ms": statistics.median(ttft_values) * 1000.0,
                "throughput_tok_s": generated / max(elapsed, 1e-9),
                "decode_tok_s": decode_tokens / decode_seconds if decode_tokens > 0 else 0.0,
                "elapsed_s": elapsed,
            }
        )

    metrics = {
        "ttft_ms": statistics.median(sample["ttft_ms"] for sample in samples),
        "throughput_tok_s": statistics.median(sample["throughput_tok_s"] for sample in samples),
        "decode_tok_s": statistics.median(sample["decode_tok_s"] for sample in samples),
        "elapsed_s": statistics.median(sample["elapsed_s"] for sample in samples),
        "peak_memory_mb": _peak_memory_mb(device),
    }
    cmd_parts: list[str] = ["python3 -m tools.benchmark_engine"]
    for key, value in vars(args).items():
        if key == "json" or value is None:
            continue
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                cmd_parts.append(flag)
        else:
            cmd_parts.append(f"{flag}={value}")
    return {
        "status": "BENCHMARKED",
        "name": "inference_engine_e2e",
        "metrics": metrics,
        "command": " ".join(cmd_parts),
        "environment": _environment(device, args, dtype_name),
    }


def main() -> None:
    args = _parse_args()
    record = run_benchmark(args)
    if args.json:
        print(json.dumps(record, indent=2, default=str))
        return
    metrics = record["metrics"]
    environment = record["environment"]
    print(
        f"device={environment['device']} dtype={environment['dtype']} "
        f"paged={environment['paged']} recency={environment['recency']} "
        f"batch={args.batch} prompt={args.prompt_tokens} new={args.new_tokens}"
    )
    print(f"TTFT:             {metrics['ttft_ms']:.1f} ms")
    print(f"End-to-end tok/s: {metrics['throughput_tok_s']:.1f}")
    print(f"Decode tok/s:     {metrics['decode_tok_s']:.1f}")
    if metrics["peak_memory_mb"] is not None:
        print(f"Peak memory:      {metrics['peak_memory_mb']:.1f} MB")
    print(f"Repeats:          {args.repeats} (median)")


if __name__ == "__main__":
    main()
