#!/usr/bin/env bash
# Reproducible runner for all [TODO: Run on Kaggle] benchmarks in docs/TECHNICAL_REPORT.md.
# Intended for a CUDA GPU host (e.g., Kaggle 2x T4).
set -euo pipefail

echo "=== 1/5 Standalone LensAttention check ==="
python3 benchmarks/lens_attention_standalone.py

echo "=== 2/5 Ablation (FP16, low-rank lens=4, KV INT8) ==="
python3 benchmarks/eval_ablation.py \
  --device cuda --dtype fp16 --lens-rank 4 --quantize-kv int8 --train-steps 200

echo "=== 3/5 Ablation (FP16, low-rank lens=4, KV NF2) ==="
python3 benchmarks/eval_ablation.py \
  --device cuda --dtype fp16 --lens-rank 4 --quantize-kv nf2 --train-steps 200

echo "=== 4/5 Multi-seed AMP ablation (set CORPUS_PATH to a multi-MB corpus) ==="
CORPUS_PATH="${CORPUS_PATH:-README.md}"
python3 benchmarks/eval_ablation.py \
  --device cuda --dtype fp16 --corpus-path "${CORPUS_PATH}" \
  --seeds 42,43,44 --lens-rank 4 --quantize-kv nf2 --train-steps 1000 --seq-len 256

echo "=== 5/5 Needle-in-a-Haystack (identity init, up to 131K) ==="
python3 benchmarks/eval_niah.py \
  --device cuda --dtype fp16 --init-mode identity --max-ctx 131072

echo "Done. Results saved under benchmarks/results/."
