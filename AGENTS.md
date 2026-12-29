# AGENTS.md

Instructions for AI coding agents working in **NEXUS** (`nexus-ngtantai`).

## Project Overview

NEXUS is a long-context Mixture-of-Experts (MoE) LLM framework featuring `LensAttention` (unit-sphere L2-normalized scoring, learned per-head read lens $A_h$, learned temperature $\tau_h$, and additive log-distance recency prior) and ultra-compact paged KV caches (`NF2` / `INT8` / `INT4` / `FP8`).

It contains:
- **Python package (`src/`)** — PyTorch model, training, inference, evaluation, CLI (`nexus`), and tools.
- **Native Rust inference engine (`model-nexus/nexus-engine/`)** — Direct GGUF v3 loading, paged KV cache, and OpenAI-compatible HTTP server.
- **Rust trainer (`rust-trainer/`)** — Native Rust training utilities (including `AttentionLens`).
- **Python bindings (`nexus-py/`)** — PyO3/Cargo package.
- **Benchmarks (`benchmarks/`)** — Standalone `LensAttention`, controlled ablation (`eval_ablation.py`), and Needle-in-a-Haystack (`eval_niah.py`).

## Repository Map

| Path | Purpose |
| --- | --- |
| `src/model/` | Core architecture, `src/model/attention/` (`LensAttention`, `_LensFoldMixin`, MLA, block-sparse) |
| `src/inference/` | Inference engine and `src/inference/kv_cache/` (paged, quantized, streaming) |
| `src/training/` | Training loop, distributed helpers, checkpointing |
| `src/evaluation/` | Evaluation harnesses and metrics |
| `src/llm/` | CLI entrypoint (`nexus = "llm.cli:main"`) and server |
| `src/tools/` | Utilities and tooling |
| `tests/` | Pytest suite (`testpaths = ["tests"]`, `pythonpath = ["src"]`) |
| `benchmarks/` | Reproducible CPU/GPU benchmarks and standalone modules |
| `configs/` | YAML configuration files |
| `docs/` | Architecture docs, `TECHNICAL_REPORT.md`, and module map (`codebase_structure.md`) |
| `model-nexus/nexus-engine/` | Native Rust GGUF v3 inference engine |
| `rust-trainer/` | Native Rust training crate |
| `nexus-py/` | Rust/Python extension crate |
| `scripts/` | One-off data/tooling scripts (not part of the distributed package) |

## Setup & Commands

### Python (dev)
```bash
pip install -e ".[dev]"
```

### Tests, Lint, and Type Check
```bash
# Run full test suite (pytest adds -q by default)
pytest

# Run a single test file
pytest tests/test_attention_lens_fold.py

# Run with coverage
pytest --cov

# Lint & format check (ruff)
ruff check .
ruff format --check .

# Type check (mypy targets src/model, src/training, src/inference, src/evaluation, src/llm, src/tools)
mypy
```

### Rust Components
```bash
# Native inference engine
cd model-nexus/nexus-engine/rust && cargo build --release
# Binary: model-nexus/nexus-engine/rust/target/release/nexus

# Rust trainer
cd rust-trainer && cargo test
```

### Benchmarks (CPU dry-run)
```bash
python3 benchmarks/lens_attention_standalone.py
python3 benchmarks/eval_ablation.py --device cpu --dry-run
python3 benchmarks/eval_niah.py --device cpu --dry-run
```

## Code Style & Conventions

- **Python version:** `requires-python = ">=3.10"`. Note that `mypy` and `pyright` are configured with `python_version = "3.12"` so NumPy stubs parse cleanly.
- **Ruff:** `line-length = 100`, `target-version = "py310"`, rules `["E", "F", "I", "UP", "B"]`.
  - Excluded paths (do not lint-gate): `.colab-run`, `*.ipynb`, `.stage`, `scripts/kaggle_*`, `model-nexus`, `.nexus-out`, `logs`, `data`.
  - `scripts/*` ignores `E501` (long Vietnamese strings / SQL).
- **Package layout:** Keep new Python package code inside `src/{llm,model,training,inference,evaluation,tools}` so setuptools discovers it.
- **Documentation & benchmarks:** Always label reported metrics honestly as one of:
  - `BENCHMARKED` — measured on named hardware with a reproducible command.
  - `ESTIMATED` — derived analytically from architecture parameters.
  - `NOT MEASURED` — awaiting hardware execution (e.g., `[TODO: Run on Kaggle]`).
- **Keep changes minimal:** Do not modify generated artifacts, vendored Rust crates (`model-nexus`), or run outputs unless the task explicitly asks for it.

## Guardrails

- **Never commit large model weights** (`model-nexus/*.gguf`, ~2.07 GB) to standard Git.
- **No fabricated numbers:** Never invent benchmark, perplexity, or speedup results. Only cite measurements actually run in the current session or already recorded in the repo.
- **Check existing invariants** before modifying attention or KV-cache math (see `tests/test_core_invariants.py`, `tests/test_attention_lens_fold.py`, and `docs/architecture_specification.md`).
- **Avoid breaking CLI entrypoints** (`nexus = "llm.cli:main"`).
