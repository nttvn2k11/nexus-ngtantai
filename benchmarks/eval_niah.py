"""Needle-in-a-Haystack (NIAH) retrieval benchmark for ``LensAttention``.

Evaluates synthetic key-value retrieval across context lengths
``[4096, 16384, 32768, 65536, 131072]`` (capped via ``--max-ctx``) and
insertion depths ``[0%, 25%, 50%, 75%, 100%]``.

To run on a weak CPU or verify pipeline integrity quickly, use ``--dry-run``:
    python benchmarks/eval_niah.py --device cpu --dry-run

Full Kaggle / GPU run:
    python benchmarks/eval_niah.py --device cuda --max-ctx 131072
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.lens_attention_standalone import StandaloneLensAttention  # noqa: E402

DEFAULT_CONTEXT_LENGTHS = (4096, 16384, 32768, 65536, 131072)
DEFAULT_DEPTHS = (0.0, 0.25, 0.50, 0.75, 1.0)


def build_haystack_embeddings(
    ctx_len: int,
    depth: float,
    hidden_size: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Build synthetic haystack sequence with a planted needle vector.

    Returns ``(inputs, needle_pos, needle_value)`` where:
    - ``inputs`` has shape ``(1, ctx_len, hidden_size)``
    - ``needle_pos`` is the integer index where the needle sits
    - ``needle_value`` has shape ``(hidden_size,)``
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Low-amplitude background noise representing filler tokens.
    x = torch.randn(1, ctx_len, hidden_size, generator=gen, dtype=torch.float32) * 0.1

    # Distinct key/value needle pattern.
    needle_key = torch.randn(hidden_size, generator=gen, dtype=torch.float32)
    needle_key = needle_key / needle_key.norm().clamp_min(1e-6)
    needle_pos = min(max(int(round(depth * (ctx_len - 2))), 0), ctx_len - 2)

    # Plant needle at needle_pos and query cue at the final position.
    x[0, needle_pos] = needle_key * 2.0
    x[0, -1] = needle_key * 2.0
    return x.to(device=device, dtype=dtype), needle_pos, needle_key.to(device=device, dtype=dtype)


def score_retrieval(
    layer: StandaloneLensAttention,
    ctx_len: int,
    depth: float,
    hidden_size: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> float:
    """Measure cosine retrieval accuracy of the planted needle from the last token."""
    x, _, needle_vec = build_haystack_embeddings(ctx_len, depth, hidden_size, seed, device, dtype)
    with torch.no_grad():
        out, _ = layer(x, is_causal=True)
    last_out = out[0, -1].float()
    ref = needle_vec.float()
    cos_sim = float(torch.nn.functional.cosine_similarity(last_out, ref, dim=0).item())
    # Map cosine similarity in [0, 1] as retrieval score.
    return max(0.0, min(1.0, (cos_sim + 1.0) * 0.5))


def save_heatmap(
    matrix: list[list[float]],
    depths: list[float],
    ctx_lengths: list[int],
    out_path: Path,
) -> None:
    """Render a red-to-green NIAH heatmap if matplotlib is available."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not installed; skipping heatmap PNG generation.")
        return

    fig, ax = plt.subplots(figsize=(max(6, len(ctx_lengths) * 1.4), max(4, len(depths) * 0.8)))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(ctx_lengths)))
    ax.set_xticklabels([f"{c // 1024}K" if c >= 1024 else str(c) for c in ctx_lengths])
    ax.set_yticks(range(len(depths)))
    ax.set_yticklabels([f"{int(d * 100)}%" for d in depths])
    ax.set_xlabel("Context Length (tokens)")
    ax.set_ylabel("Needle Depth")
    ax.set_title("NEXUS LensAttention — Needle-in-a-Haystack Retrieval")

    for i in range(len(depths)):
        for j in range(len(ctx_lengths)):
            ax.text(
                j, i, f"{matrix[i][j]:.2f}", ha="center", va="center", color="black", fontsize=8
            )

    fig.colorbar(im, ax=ax, label="Retrieval Score")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved heatmap: {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NIAH benchmark for NEXUS LensAttention.")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp32")
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--hidden-size", type=int, default=320)
    p.add_argument("--num-heads", type=int, default=20)
    p.add_argument("--num-kv-heads", type=int, default=4)
    p.add_argument("--head-dim", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--dry-run", action="store_true", help="Run tiny contexts on CPU to verify flow."
    )
    p.add_argument("--out-dir", type=Path, default=Path("benchmarks/results"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    )
    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    dtype = dtype_map[args.dtype]
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    if args.dry_run:
        ctx_lengths = [64, 128, 256]
        depths = [0.0, 0.5, 1.0]
        args.hidden_size = 80
        args.head_dim = 4
    else:
        ctx_lengths = [c for c in DEFAULT_CONTEXT_LENGTHS if c <= args.max_ctx]
        if not ctx_lengths:
            ctx_lengths = [args.max_ctx]
        depths = list(DEFAULT_DEPTHS)

    torch.manual_seed(args.seed)
    layer = StandaloneLensAttention(
        hidden_size=args.hidden_size,
        num_heads=args.num_heads,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        scoring="angular",
        use_key_lens=True,
        use_recency=True,
    ).to(device=device, dtype=dtype)
    layer.eval()

    matrix: list[list[float]] = []
    for d_idx, depth in enumerate(depths):
        row: list[float] = []
        for c_idx, ctx_len in enumerate(ctx_lengths):
            score = score_retrieval(
                layer=layer,
                ctx_len=ctx_len,
                depth=depth,
                hidden_size=args.hidden_size,
                seed=args.seed + d_idx * 100 + c_idx,
                device=device,
                dtype=dtype,
            )
            row.append(round(score, 4))
            print(f"ctx={ctx_len:>6} | depth={int(depth * 100):>3}% | score={score:.4f}")
        matrix.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "niah_results.json"
    log_path.write_text(
        json.dumps(
            {
                "device": str(device),
                "dtype": str(dtype).replace("torch.", ""),
                "dry_run": bool(args.dry_run),
                "ctx_lengths": ctx_lengths,
                "depths": depths,
                "scores": matrix,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved log: {log_path}")
    save_heatmap(matrix, depths, ctx_lengths, args.out_dir / "niah_heatmap.png")


if __name__ == "__main__":
    main()
