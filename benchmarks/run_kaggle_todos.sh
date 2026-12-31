#!/usr/bin/env bash
# Reproducible runner for all [TODO: Run on Kaggle] benchmarks in docs/TECHNICAL_REPORT.md.
# Intended for a CUDA GPU host (e.g., Kaggle 2x T4).
set -euo pipefail

echo "=== 1/4 Standalone LensAttention check ==="
python3 benchmarks/lens_attention_standalone.py

echo "=== 2/4 Ablation (FP16, low-rank lens=4, KV INT8) ==="
python3 benchmarks/eval_ablation.py \
  --device cuda --dtype fp16 --lens-rank 4 --quantize-kv int8 --train-steps 200

echo "=== 3/4 Ablation (FP16, low-rank lens=4, KV NF2) ==="
python3 benchmarks/eval_ablation.py \
  --device cuda --dtype fp16 --lens-rank 4 --quantize-kv nf2 --train-steps 200

echo "=== 4/4 Needle-in-a-Haystack (up to 131K) ==="
python3 benchmarks/eval_niah.py \
  --device cuda --dtype fp16 --max-ctx 131072

echo "Done. Results saved under benchmarks/results/."
