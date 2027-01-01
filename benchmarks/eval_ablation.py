"""Fair ablation benchmark comparing GQA baseline vs LensAttention variants.

Variants
--------
1. ``baseline``       : Standard GQA (dot-product, no read lens, no log-distance prior).
2. ``nexus_no_prior`` : LensAttention (angular scoring, learned temperature, read lens)
                        with log-distance recency prior disabled.
3. ``nexus_full``     : Full LensAttention (angular + temperature + read lens + recency prior).

Usage
-----
Quick CPU smoke check:
    python benchmarks/eval_ablation.py --device cpu --dry-run

Full CUDA run (e.g. Kaggle 2x T4):
    python benchmarks/eval_ablation.py --device cuda --dtype fp16 --train-steps 200
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.lens_attention_standalone import (  # noqa: E402
    StandaloneLensAttention,
    count_extra_lens_params,
)

Variant = Literal["baseline", "nexus_no_prior", "nexus_full"]


@dataclass
class AblationResult:
    variant: str
    device: str
    dtype: str
    seed: int
    total_params: int
    extra_lens_params: int
    eval_loss: float
    perplexity: float
    kv_bytes_per_token: float
    peak_mem_mb: float
    prefill_tok_per_s: float
    decode_tok_per_s: float
    dry_run: bool


class TinyTransformerLM(nn.Module):
    """Minimal causal LM wrapper for controlled attention ablation."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        variant: Variant,
        lens_rank: int | None = None,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList()
        self.norms1 = nn.ModuleList()
        self.norms2 = nn.ModuleList()
        self.ffns = nn.ModuleList()

        scoring = "dot_product" if variant == "baseline" else "angular"
        use_key_lens = variant != "baseline"
        use_recency = variant == "nexus_full"

        for _ in range(num_layers):
            self.norms1.append(nn.RMSNorm(hidden_size))
            self.layers.append(
                StandaloneLensAttention(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    scoring=scoring,
                    use_key_lens=use_key_lens,
                    lens_rank=lens_rank,
                    use_recency=use_recency,
                )
            )
            self.norms2.append(nn.RMSNorm(hidden_size))
            self.ffns.append(
                nn.Sequential(
                    nn.Linear(hidden_size, hidden_size * 2, bias=False),
                    nn.SiLU(),
                    nn.Linear(hidden_size * 2, hidden_size, bias=False),
                )
            )

        self.final_norm = nn.RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        x = self.embed(input_ids)
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None
        for i, (n1, attn, n2, ffn) in enumerate(
            zip(self.norms1, self.layers, self.norms2, self.ffns, strict=True)
        ):
            past = None if past_kvs is None else past_kvs[i]
            attn_out, kv = attn(n1(x), past_kv=past, use_cache=use_cache, is_causal=True)
            x = x + attn_out
            x = x + ffn(n2(x))
            if new_kvs is not None and kv is not None:
                new_kvs.append(kv)
        logits = self.lm_head(self.final_norm(x))
        return logits, new_kvs


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024**2))
    try:
        import resource

        # ru_maxrss is KiB on Linux
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    except Exception:
        return 0.0


def _make_synthetic_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    seed: int,
    device: torch.device,
    *,
    structured: bool = True,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if not structured or seq_len < 4:
        tokens = torch.randint(
            0, vocab_size, (batch_size, seq_len), generator=gen, dtype=torch.long
        )
        return tokens.to(device)
    # Induction / repeat-pattern task: first half is random tokens, second half repeats it.
    half = seq_len // 2
    prefix = torch.randint(0, vocab_size, (batch_size, half), generator=gen, dtype=torch.long)
    rem = seq_len - half
    tokens = torch.cat([prefix, prefix[:, :rem]], dim=1)
    return tokens.to(device)


def _quantized_kv_bytes(kvs: list[tuple[torch.Tensor, torch.Tensor]], mode: str) -> float:
    """Estimate/measure KV cache storage bytes for none/int8/int4 symmetric quantization."""
    total_elems = sum(k.numel() + v.numel() for k, v in kvs)
    if mode == "int8":
        # 1 byte per element + per-head-token float32 scale overhead
        scales = sum(k.size(0) * k.size(1) * k.size(2) * 2 for k, _ in kvs) * 4
        return float(total_elems + scales)
    if mode == "int4":
        # 0.5 bytes per element (packed 2x int4 per uint8) + per-head-token float32 scale overhead
        scales = sum(k.size(0) * k.size(1) * k.size(2) * 2 for k, _ in kvs) * 4
        return float(total_elems * 0.5 + scales)
    if mode == "nf2":
        # 0.25 bytes/elem (packed 4x 2-bit NF2 per uint8) + fp32 scale overhead
        scales = sum(k.size(0) * k.size(1) * k.size(2) * 2 for k, _ in kvs) * 4
        return float(total_elems * 0.25 + scales)
    return float(sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kvs))


def _load_corpus_tokens(path: Path) -> torch.Tensor:
    """Load a plain-text file as UTF-8 byte token IDs (vocab size 256)."""
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError(f"Corpus file {path} is too small ({len(raw)} bytes).")
    return torch.tensor(list(raw), dtype=torch.long)


def _sample_corpus_batch(
    tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    max_start = tokens.numel() - seq_len
    if max_start <= 0:
        raise ValueError(f"Corpus length {tokens.numel()} must be > seq_len {seq_len}.")
    starts = torch.randint(0, max_start, (batch_size,), generator=gen)
    batch = torch.stack([tokens[s : s + seq_len] for s in starts], dim=0)
    return batch.to(device)


def run_variant(
    variant: Variant,
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    train_tokens: torch.Tensor | None = None,
    eval_tokens: torch.Tensor | None = None,
) -> AblationResult:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    use_amp = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    model_dtype = torch.float32 if use_amp else dtype
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and dtype == torch.float16)
    )

    model = TinyTransformerLM(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        variant=variant,
        lens_rank=args.lens_rank,
    ).to(device=device, dtype=model_dtype)

    total_params = sum(p.numel() for p in model.parameters())
    extra_params = sum(
        count_extra_lens_params(layer)
        for layer in model.layers
        if isinstance(layer, StandaloneLensAttention)
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    structured = not args.random_data
    model.train()
    for step in range(args.train_steps):
        if train_tokens is not None:
            batch = _sample_corpus_batch(
                train_tokens, args.batch_size, args.seq_len, seed + step, device
            )
        else:
            batch = _make_synthetic_batch(
                args.batch_size,
                args.seq_len,
                args.vocab_size,
                seed + step,
                device,
                structured=structured,
            )
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            logits, _ = model(batch[:, :-1])
            loss = F.cross_entropy(
                logits.float().reshape(-1, args.vocab_size), batch[:, 1:].reshape(-1)
            )
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

    model.eval()
    if eval_tokens is not None:
        eval_batch = _sample_corpus_batch(
            eval_tokens, args.batch_size, args.seq_len, seed + 10_000, device
        )
    else:
        eval_batch = _make_synthetic_batch(
            args.batch_size,
            args.seq_len,
            args.vocab_size,
            seed + 10_000,
            device,
            structured=structured,
        )
    with torch.no_grad(), torch.amp.autocast(
        device_type=device.type, dtype=dtype, enabled=use_amp
    ):
        logits, kvs = model(eval_batch[:, :-1], use_cache=True)
        eval_loss = float(
            F.cross_entropy(
                logits.float().reshape(-1, args.vocab_size), eval_batch[:, 1:].reshape(-1)
            ).item()
        )
    ppl = float(math.exp(min(eval_loss, 20.0)))

    assert kvs is not None
    seq_cached = kvs[0][0].size(2)
    kv_bytes = _quantized_kv_bytes(kvs, args.quantize_kv)
    kv_bytes_per_token = kv_bytes / float(args.batch_size * seq_cached)

    # Prefill throughput (with 1 warmup pass to avoid first-call allocation jitter)
    if eval_tokens is not None:
        prefill_inp = _sample_corpus_batch(
            eval_tokens, args.batch_size, args.seq_len, seed + 20_000, device
        )
    else:
        prefill_inp = _make_synthetic_batch(
            args.batch_size,
            args.seq_len,
            args.vocab_size,
            seed + 20_000,
            device,
            structured=structured,
        )
    with torch.no_grad(), torch.amp.autocast(
        device_type=device.type, dtype=dtype, enabled=use_amp
    ):
        model(prefill_inp, use_cache=True)
    _sync(device)
    t0 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast(
        device_type=device.type, dtype=dtype, enabled=use_amp
    ):
        _, past_kvs = model(prefill_inp, use_cache=True)
    _sync(device)
    prefill_dt = max(time.perf_counter() - t0, 1e-6)
    prefill_tok_per_s = float(args.batch_size * args.seq_len) / prefill_dt

    # Decode throughput (with 1 warmup step)
    next_tok = prefill_inp[:, -1:]
    with torch.no_grad(), torch.amp.autocast(
        device_type=device.type, dtype=dtype, enabled=use_amp
    ):
        _, _ = model(next_tok, past_kvs=past_kvs, use_cache=True)
    _sync(device)
    t1 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast(
        device_type=device.type, dtype=dtype, enabled=use_amp
    ):
        for _ in range(args.decode_steps):
            logits, past_kvs = model(next_tok, past_kvs=past_kvs, use_cache=True)
            next_tok = logits[:, -1:, :].argmax(dim=-1)
    _sync(device)
    decode_dt = max(time.perf_counter() - t1, 1e-6)
    decode_tok_per_s = float(args.batch_size * args.decode_steps) / decode_dt

    return AblationResult(
        variant=variant,
        device=str(device),
        dtype=str(dtype).replace("torch.", ""),
        seed=seed,
        total_params=total_params,
        extra_lens_params=extra_params,
        eval_loss=eval_loss,
        perplexity=ppl,
        kv_bytes_per_token=kv_bytes_per_token,
        peak_mem_mb=_peak_mem_mb(device),
        prefill_tok_per_s=prefill_tok_per_s,
        decode_tok_per_s=decode_tok_per_s,
        dry_run=bool(args.dry_run),
    )


def format_markdown(results: list[AblationResult]) -> str:
    by_variant: dict[str, list[AblationResult]] = {}
    for r in results:
        by_variant.setdefault(r.variant, []).append(r)

    multi_seed = any(len(v) > 1 for v in by_variant.values())
    if not multi_seed:
        header = (
            "| Variant | Extra Params | Loss | PPL | KV Bytes/tok | Peak Mem (MB) | "
            "Prefill (tok/s) | Decode (tok/s) |\n"
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        rows = [
            f"| `{r.variant}` | {r.extra_lens_params:,} | {r.eval_loss:.4f} | {r.perplexity:.2f} | "
            f"{r.kv_bytes_per_token:.1f} | {r.peak_mem_mb:.1f} | "
            f"{r.prefill_tok_per_s:,.1f} | {r.decode_tok_per_s:,.1f} |"
            for r in results
        ]
        return "\n".join([header, *rows])

    header = (
        "| Variant | Extra Params | Loss (mean ± std) | PPL (mean) | KV Bytes/tok | "
        "Peak Mem (MB) | Prefill (tok/s) | Decode (tok/s) |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    rows = []
    for variant, group in by_variant.items():
        losses = [r.eval_loss for r in group]
        mean_loss = statistics.mean(losses)
        std_loss = statistics.stdev(losses) if len(losses) > 1 else 0.0
        mean_ppl = statistics.mean(r.perplexity for r in group)
        mean_kv = statistics.mean(r.kv_bytes_per_token for r in group)
        max_mem = max(r.peak_mem_mb for r in group)
        mean_prefill = statistics.mean(r.prefill_tok_per_s for r in group)
        mean_decode = statistics.mean(r.decode_tok_per_s for r in group)
        extra = group[0].extra_lens_params
        rows.append(
            f"| `{variant}` | {extra:,} | {mean_loss:.4f} ± {std_loss:.4f} | {mean_ppl:.2f} | "
            f"{mean_kv:.1f} | {max_mem:.1f} | {mean_prefill:,.1f} | {mean_decode:,.1f} |"
        )
    return "\n".join([header, *rows])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ablation study for NEXUS LensAttention.")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp32")
    p.add_argument("--dry-run", action="store_true", help="Run tiny config for quick CPU check.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated list of seeds for multi-seed mean±std ablation (e.g. 42,43,44).",
    )
    p.add_argument(
        "--corpus-path",
        type=Path,
        default=None,
        help=(
            "Optional UTF-8 text corpus for real-data byte-level LM ablation (vocab_size=256)."
        ),
    )
    p.add_argument("--vocab-size", type=int, default=2048)
    p.add_argument("--hidden-size", type=int, default=320)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=20)
    p.add_argument("--num-kv-heads", type=int, default=4)
    p.add_argument("--head-dim", type=int, default=16)
    p.add_argument("--lens-rank", type=int, default=None)
    p.add_argument("--quantize-kv", choices=("none", "int8", "int4", "nf2"), default="none")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--train-steps", type=int, default=5)
    p.add_argument("--decode-steps", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument(
        "--random-data",
        action="store_true",
        help="Use pure uniform random tokens instead of the default repeat-pattern induction task.",
    )
    p.add_argument("--out-dir", type=Path, default=Path("benchmarks/results"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run:
        args.vocab_size = 256
        args.hidden_size = 80
        args.num_layers = 2
        args.num_heads = 20
        args.num_kv_heads = 4
        args.head_dim = 4
        args.batch_size = 1
        args.seq_len = 32
        args.train_steps = 1
        args.decode_steps = 4

    device = torch.device(
        args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    )
    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    dtype = dtype_map[args.dtype]
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    train_tokens: torch.Tensor | None = None
    eval_tokens: torch.Tensor | None = None
    if args.corpus_path is not None:
        all_tokens = _load_corpus_tokens(args.corpus_path)
        split = max(args.seq_len + 1, int(all_tokens.numel() * 0.9))
        train_tokens = all_tokens[:split]
        eval_tokens = all_tokens[split:]
        if eval_tokens.numel() <= args.seq_len:
            eval_tokens = all_tokens
        args.vocab_size = 256

    seeds = (
        [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if args.seeds
        else [args.seed]
    )

    variants: tuple[Variant, ...] = ("baseline", "nexus_no_prior", "nexus_full")
    results = [
        run_variant(
            v, args, device, dtype, seed, train_tokens=train_tokens, eval_tokens=eval_tokens
        )
        for seed in seeds
        for v in variants
    ]

    print(format_markdown(results))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "ablation_results.json"
    csv_path = args.out_dir / "ablation_results.csv"

    json_path.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))

    print(f"\nSaved: {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
