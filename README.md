<!--
  SEO Meta Tags (for raw README indexing & GitHub Pages export)
  title: NEXUS — Long-Context MoE LLM with LensAttention & NF2 Paged KV Cache
  description: Long-context MoE LLM architecture featuring LensAttention, low-rank per-head read lenses, log-distance recency priors, and ultra-compact NF2 paged KV cache (~593 B/tok @ 1M ctx) with a native Rust GGUF engine.
  keywords: LLM, Transformer, LensAttention, Long-Context, KV Cache, Paged Attention, Quantization, NF2, FP8, FP4, GQA, MoE, PyTorch, Rust, GGUF, Edge AI, Vietnamese LLM
  og:image: https://raw.githubusercontent.com/nttvn2k11/nexus-ngtantai/main/docs/nexus_architecture.png
-->

# NEXUS

**Long-context Mixture-of-Experts (MoE) LLM architecture featuring `LensAttention`, low-rank per-head read lenses, additive log-distance recency priors, and ultra-compact paged KV caches (`NF2` / `INT8` / `INT4`).**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-nexus--3b--gguf-yellow.svg)](https://huggingface.co/ngrkfree/nexus-3b-gguf)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Rust Engine](https://img.shields.io/badge/Engine-Rust%20Native-dea584.svg)](model-nexus/nexus-engine)

> **Model weights (`nexus-3b-q4_k_m.gguf`, 2.07 GB):** Download on [Hugging Face (`ngrkfree/nexus-3b-gguf`)](https://huggingface.co/ngrkfree/nexus-3b-gguf)

![NEXUS 3B Architecture](docs/nexus_architecture.png)

---

## Highlights

- **`LensAttention` (Drop-in Module):** Replaces fixed rotary frequency tables and plain shared-KV repetition with:
  1. Unit-sphere L2-normalized angular scoring (`q_hat · k_hat`)
  2. Per-head learned read lens $A_h$ (full or low-rank $I + B_h C_h$) with optional gate $g_h$
  3. Per-head learned temperature $\tau_h$ initialized at $\sqrt{d}$
  4. Additive log-distance recency prior $-r_h \cdot \ln(1 + \max(t - s, 0))$
  5. Inference folding (`_LensFoldMixin`) into a single cached matrix per layer
- **Extreme KV Cache Compression:** Combines **5:1 GQA** (`20Q : 4KV`) with paged `NF2` / `INT8` / `INT4` KV quantization — **~593 bytes/token across all 32 layers** at 1M context (`565.8 MiB` estimated / `713.6 MiB` runtime).
- **Native Rust Engine (`nexus-engine`):** Direct GGUF v3 loading, paged KV cache, thermal throttling, and OpenAI-compatible HTTP serving for Linux and Android devices.
- **Reproducible Benchmark Harness:** Standalone PyTorch module, controlled ablation suite (`baseline` vs. `nexus_no_prior` vs. `nexus_full`), and Needle-in-a-Haystack (NIAH) heatmap evaluator.

---

## Installation

### Python (PyTorch & Benchmarks)

```bash
git clone https://github.com/nttvn2k11/nexus-ngtantai.git
cd nexus-ngtantai

# Install PyTorch (CPU or CUDA matching your environment) + NEXUS dev tools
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

Full GPU ablation (`eval_ablation.py`) and long-context NIAH (`4K → 131K`) result tables are maintained as `[TODO: Run on Kaggle]` in [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md).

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
- **`NOT MEASURED`** — awaiting hardware execution (`[TODO: Run on Kaggle]`).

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

## Topics & Keywords

`llm` · `transformer` · `attention` · `lens-attention` · `long-context` · `kv-cache` · `paged-attention` · `quantization` · `nf2` · `fp8` · `fp4` · `gqa` · `mixture-of-experts` · `moe` · `pytorch` · `rust` · `gguf` · `edge-ai` · `mobile-llm` · `vietnamese-llm`
