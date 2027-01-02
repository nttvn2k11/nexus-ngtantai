# NEXUS

**1M-context KV cache in ~714 MiB (`NF2`, 32 layers) using `LensAttention` — drop-in unit-sphere attention with learned per-head read lenses, log-distance recency priors, and paged quantized KV caches.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-nexus--3b--gguf-yellow.svg)](https://huggingface.co/ngrkfree/nexus-3b-gguf)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Rust Engine](https://img.shields.io/badge/Engine-Rust%20Native-dea584.svg)](model-nexus/nexus-engine)

> **Real 3B weights (`nexus-3b-q4_k_m.gguf`, 2.07 GB):** [Hugging Face (`ngrkfree/nexus-3b-gguf`)](https://huggingface.co/ngrkfree/nexus-3b-gguf) · **Full report:** [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md)

![NEXUS 3B Architecture](docs/nexus_architecture.png)

## Why NEXUS? (Honest Numbers)

Most long-context tricks only benchmark synthetic memory savings or hide their trade-offs. Here is what is actually **`BENCHMARKED`** today:

| What | Measured Result | Label |
| --- | --- | --- |
| **1M-context KV cache (`NF2`, 32 layers)** | **`713.6 MiB` runtime** (`565.8 MiB` estimated, ~`593 B/tok`) on `nexus-3b-q4_k_m.gguf` | `BENCHMARKED` |
| **Tiled paged decode (`tile=2048` vs `0`)** | **`6.4×` faster** at `ctx=1024` (`18.04 → 2.83 ms/layer`, `block=16`), **`2.4×`** at `ctx=4096` | `BENCHMARKED` |
| **Per-token scale + Hadamard (`INT8` outliers)** | **`11.6×` lower KL** (`0.00093 → 0.00008`), `out_cos` **`0.9942 → 1.0000`**, `top1 = 1.000` | `BENCHMARKED` |
| **Per-token scale (`FP2` outliers, `640 B/tok`)** | **`2×` higher `out_cos`** (`0.3725 → 0.7383`), `cos_k` **`0.7380 → 0.9547`**, **`-63%` KL** | `BENCHMARKED` |
| **NIAH routing (`--init-mode identity`, 4K CPU)** | **`0.6982 – 0.7447`** across depths `0%–100%` (vs `~0.50` random init) | `BENCHMARKED` |
| **Current trade-off (`nexus_full` vs GQA)** | Slower decode (`440.5` vs `766.8 tok/s` on T4 AMP FP16) — no fused recency kernel yet | `BENCHMARKED` |

![NEXUS KV Cache Outlier Ablation](docs/kv_outlier_ablation.png)

## Try It in 30 Seconds

```bash
git clone https://github.com/nttvn2k11/nexus-ngtantai.git
cd nexus-ngtantai
pip install -e ".[dev]"

# 1. Drop-in LensAttention sanity check (zero extra deps beyond PyTorch)
python3 benchmarks/lens_attention_standalone.py

# 2. Reproduce KV quantization + randomized Hadamard eval on CPU
PYTHONPATH=src python3 -m tools.kv_cache_eval

# 3. Reproduce tiled paged decode speedup on CPU
PYTHONPATH=src python3 -m tools.bench_paged_decode \
  --device cpu --block-sizes 16,32,64 --context-lengths 1024,4096 --tile-tokens 0,2048
```

---

## Core Idea: `LensAttention`

Standard GQA shares identical keys across query heads and relies on fixed rotary frequency tables (RoPE). `LensAttention` keeps the compact grouped KV layout (`20Q : 4KV`) and adds:

1. **Unit-sphere angular scoring** (`q_hat · k_hat`) with learned per-head temperature $\tau_h$
2. **Per-head learned read lens** $A_h$ (full or low-rank $I + B_h C_h$, optional gate $g_h$) — **folded into one cached matrix at inference** (`_LensFoldMixin`)
3. **Log-distance recency prior** $-r_h \cdot \ln(1 + \max(t - s, 0))$ — no RoPE table or context cap
4. **Paged + quantized KV cache** (`NF2` / `INT8` / `INT4` / `FP8`) with optional **randomized Walsh-Hadamard rotation** (`use_hadamard=True`) for outlier resilience

---

## Installation (Full Stack)

### Python (PyTorch & Benchmarks)

```bash
git clone https://github.com/nttvn2k11/nexus-ngtantai.git
cd nexus-ngtantai
pip install -e ".[dev]"
pip install tokenizers gguf matplotlib
```

### Native Rust Inference Engine (`nexus-engine`)

Requires [Rust / Cargo](https://rustup.rs/):

```bash
cd model-nexus/nexus-engine/rust
cargo build --release
# Binary is built at: ./target/release/nexus
```

### Download Model Weights (Optional)

```bash
pip install huggingface_hub
hf download ngrkfree/nexus-3b-gguf nexus-3b-q4_k_m.gguf --local-dir model-nexus/
```

---

## Quick Start

### 1. Standalone `LensAttention` Check (CPU)

```bash
python3 benchmarks/lens_attention_standalone.py
```

### 2. Reproducible Benchmarks (Offline / CPU Dry-Run)

```bash
python3 benchmarks/eval_ablation.py --device cpu --dry-run
python3 benchmarks/eval_niah.py --device cpu --dry-run
```

### 3. Full Compression & GPU Benchmarks (Kaggle 2x T4)

```bash
# Ablation with low-rank lens + quantized KV
python3 benchmarks/eval_ablation.py --device cuda --dtype fp16 --lens-rank 4 --quantize-kv int8 --train-steps 200
python3 benchmarks/eval_ablation.py --device cuda --dtype fp16 --lens-rank 4 --quantize-kv nf2 --train-steps 200

# Long-context Needle-in-a-Haystack up to 131K
python3 benchmarks/eval_niah.py --device cuda --dtype fp16 --max-ctx 131072
```

### 4. Native Rust Engine (`nexus-3b-q4_k_m.gguf`)

```bash
BIN=model-nexus/nexus-engine/rust/target/release/nexus
MODEL=model-nexus/nexus-3b-q4_k_m.gguf
$BIN info --model "$MODEL"
$BIN bench --model "$MODEL" --tokens 16 --ctx 4096
```

---

## Verified Benchmark Scorecard

![NEXUS Benchmark Scorecard](docs/nexus_benchmark_scorecard.png)

### Real CPU Measurements — `nexus-3b-q4_k_m.gguf` (`ctx=4096`, `threads=4`)

Measured directly with `model-nexus/nexus-engine/rust/target/release/nexus bench` (`prompt_tokens=5`, `generated=16`):

| KV Mode | Prefill (s) | Prefill (tok/s) | Decode (s) | Decode (tok/s) | Total (s) | KV Pool (MiB) | Peak Temp (°C) | Label |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **NF2** (default) | `0.5703` | `8.77` | `1.8545` | **`8.09`** | `2.4836` | `166.4` | `49.0` | `BENCHMARKED` |
| **INT8** (`--kv-i8`) | `0.7840` | `6.38` | `1.7774` | **`8.44`** | `2.6190` | `166.4` | `51.0` | `BENCHMARKED` |
| **F32** (`--kv-f32`) | `0.5373` | `9.30` | `1.8518` | **`8.10`** | `2.3923` | `166.4` | `52.0` | `BENCHMARKED` |

> At `ctx=1,000,000` with `kv_dtype=nf2`, `nexus mem` estimates **`565.8 MiB`** (~`593 bytes/token` across all 32 layers) and `nexus run` allocates **`713.6 MiB`** at runtime.

### GPU Ablation & NIAH

Tesla T4 (`FP32`, AMP `FP16` multi-seed on `README.md`, and `4K → 131K` synthetic NIAH) measurements are recorded in [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) (Sections 4.2–4.3). Note that the recorded NIAH table used a **randomly initialized** standalone layer (so scores cluster near `0.50`, verifying long-context execution rather than trained recall).

![NEXUS NIAH Heatmap](benchmarks/results/niah_heatmap.png)

---

## Repository Structure

| Path | Description |
| --- | --- |
| `src/model/attention/` | Core `LensAttention`, `_LensFoldMixin`, MLA, and block-sparse implementations |
| `src/inference/kv_cache/` | Paged, quantized (`INT8`/`INT4`/`FP8`), and streaming KV cache subsystems |
| `benchmarks/lens_attention_standalone.py` | Zero-dependency PyTorch drop-in `LensAttention` module |
| `benchmarks/eval_ablation.py` | Controlled ablation runner (`baseline`, `nexus_no_prior`, `nexus_full`) |
| `benchmarks/eval_niah.py` | Synthetic Needle-in-a-Haystack generator, scorer, and heatmap plotter |
| `rust-trainer/` | Native Rust training utilities including numerically stable `AttentionLens` |
| `model-nexus/nexus-engine/` | Native Rust GGUF v3 inference engine & OpenAI-compatible HTTP server |
| `docs/TECHNICAL_REPORT.md` | Full mathematical formulation, experimental setup, and honest limitations |

---

## Measurement Conventions

Every table in this repository uses one of three labels:

- **`BENCHMARKED`** — measured on named hardware with a reproducible command.
- **`ESTIMATED`** — derived analytically from architecture parameters (e.g., `nexus mem`).
- **`NOT MEASURED`** — awaiting hardware execution.

## Known Limitations

- **No custom FlashAttention tiling kernel for the log-distance bias:** The standalone PyTorch benchmark materializes the `(1, H, S_q, S_k)` bias tensor when `use_recency=True`.
- **Synthetic PyTorch benchmarks:** `eval_ablation.py` and `eval_niah.py` use deterministic synthetic inputs; real-corpus perplexity (Vietnamese/English) should be evaluated before making language-modeling quality claims.
- **Large weights:** Do not commit `model-nexus/*.gguf` (~2.07 GB) directly to standard Git; host via Hugging Face Hub or Git LFS.

## Documentation

- [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) — Mathematical formulation, ablations, and reproducibility guide
- [`docs/architecture.md`](docs/architecture.md) — System architecture overview
- [`docs/architecture_specification.md`](docs/architecture_specification.md) — Architecture specification and invariants
- [`docs/codebase_structure.md`](docs/codebase_structure.md) — Module map and dependency rules

## Security & License

See [`SECURITY.md`](SECURITY.md) for vulnerability reporting. Licensed under the [MIT License](LICENSE).

## Citation

If you use **NEXUS** or **`LensAttention`** in your research or projects, please cite this repository via [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{nexus_lens_attention,
  author = {nttvn2k11},
  title  = {NEXUS: Long-Context MoE Architecture with LensAttention and Ultra-Compact Paged KV Cache},
  url    = {https://github.com/nttvn2k11/nexus-ngtantai},
  license = {MIT}
}
```
