# CLAUDE.md

This file provides guidance to Claude Code when working in this repository.
See [`AGENTS.md`](AGENTS.md) for the full project overview, repository map, conventions, and guardrails.

## Quick Reference

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Tests
pytest
pytest tests/test_core_invariants.py

# Lint & Type Check
ruff check .
mypy

# CPU Benchmark Dry-Runs
python3 benchmarks/lens_attention_standalone.py
python3 benchmarks/eval_ablation.py --device cpu --dry-run
python3 benchmarks/eval_niah.py --device cpu --dry-run

# Native Rust Inference Engine
cd model-nexus/nexus-engine/rust && cargo build --release
```

## Key Reminders

- **Source of truth:** Core Python code lives under `src/` (`model`, `inference`, `training`, `evaluation`, `llm`, `tools`).
- **Lint exclusions:** `ruff` excludes `model-nexus`, `scripts/kaggle_*`, `*.ipynb`, `.colab-run`, `.stage`, `.nexus-out`, `logs`, and `data`.
- **Metrics honesty:** Label numbers as `BENCHMARKED`, `ESTIMATED`, or `NOT MEASURED`. Do not invent benchmark results.
- **Weights:** Never commit `*.gguf` model weights to Git.
- **Attention & KV cache changes:** Run `pytest tests/test_core_invariants.py tests/test_attention_lens_fold.py tests/test_kv_cache.py` after editing `src/model/attention/` or `src/inference/kv_cache/`.
