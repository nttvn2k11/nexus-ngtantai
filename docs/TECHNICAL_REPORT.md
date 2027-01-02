# NEXUS `LensAttention`: Technical Report

> Status: **GPU-benchmarked on Kaggle 2x Tesla T4 (15 GiB, CUDA 13.0)**. All ablation and NIAH cells (`4K–131K`) are measured.

## Abstract

`LensAttention` is NEXUS's attention mechanism designed for long-context decoding with a compact grouped KV cache. It combines unit-sphere angular (cosine) scoring, learned per-head temperature scaling, a per-head query read lens over shared KV heads, and an additive log-distance recency prior. This document defines the mathematical formulation, reproducible ablation protocol, and Needle-in-a-Haystack (NIAH) evaluation harness.

## 1. Problem

Standard Transformer attention faces two bottlenecks at long context (up to 131K tokens):

1. **KV cache memory growth:** Full MHA scales linearly with both context length and number of query heads. Grouped-Query Attention (GQA) reduces cache width by sharing KV heads across query heads, but plain sharing forces every head in a group to score against the exact same unadapted key space.
2. **Position extrapolation limits:** Fixed rotary frequency tables (RoPE) tie a model to its pretrained context band and require explicit scaling policies (e.g., NTK/YaRN) to extrapolate.

## 2. Method: `LensAttention`

Given hidden states $X \in \mathbb{R}^{B \times S \times D}$, `LensAttention` projects $H$ query heads of dimension $d$ and $H_{\text{kv}}$ shared key/value heads (e.g., $H=20, H_{\text{kv}}=4$ in a 5:1 sharing layout):

1. **Unit-sphere angular scoring** (when `scoring="angular"`):
   $$\hat{q}_h = \frac{q_h}{\max(\|q_h\|_2, \epsilon)}, \qquad \hat{k}_g = \frac{k_g}{\max(\|k_g\|_2, \epsilon)}$$

2. **Per-head read lens:** Each query head $h$ reads shared keys through a learned linear lens $A_h \in \mathbb{R}^{d \times d}$ initialized to the identity $I_d$ (or low-rank $A_h = I_d + B_h C_h$ with $B_h \in \mathbb{R}^{d \times r}, C_h \in \mathbb{R}^{r \times d}$ and $C_h = 0$ at initialization):
   $$q'_h = \hat{q}_h A_h$$
   An optional learned gate $g_h = \sigma(\alpha_h)$ interpolates between the raw and lensed query:
   $$q''_h = (1 - g_h)\hat{q}_h + g_h q'_h$$

3. **Learned per-head temperature:** Replacing the fixed $1/\sqrt{d}$ factor with a clamped learned temperature $\tau_h = \min(\exp(\log \tau_h), \tau_{\max})$, initialized at $\sqrt{d}$:
   $$\tilde{q}_h = \tau_h q''_h$$

4. **Log-distance recency prior:** Position enters as an additive score bias requiring no frequency table or context-length cap:
   $$\text{bias}_h(t, s) = -r_h \cdot \ln(1 + \max(t - s, 0)), \qquad r_h = \min(\operatorname{softplus}(\rho_h), r_{\max}) > 0$$

5. **Attention logits:**
   $$\ell_h(t, s) = \tilde{q}_{h,t}^\top \hat{k}_{g(h),s} + \text{bias}_h(t, s)$$

At inference time (autograd disabled), the lens $A_h$, gate $g_h$, and temperature $\tau_h$ are algebraically folded into a single cached matrix per layer (`_LensFoldMixin` in `src/model/attention/lens_fold.py`).

## 3. Experimental Setup

- **Standalone module:** `benchmarks/lens_attention_standalone.py`
- **Ablation harness:** `benchmarks/eval_ablation.py` (fixed seed `42`, identical synthetic dataset, optimizer, learning rate, and batch/sequence dimensions across all 3 variants).
- **Long-context harness:** `benchmarks/eval_niah.py` (contexts `4K, 16K, 32K, 64K, 131K` at depths `0%, 25%, 50%, 75%, 100%`).

### Reproducible Commands

```bash
# Quick CPU sanity checks
python benchmarks/eval_ablation.py --device cpu --dry-run
python benchmarks/eval_niah.py --device cpu --dry-run

# Kaggle 2x T4 GPU runs
python benchmarks/eval_ablation.py --device cuda --dtype fp16 --train-steps 200
python benchmarks/eval_niah.py --device cuda --dtype fp16 --max-ctx 131072
```

## 4. Results & Ablations

### 4.1 Real Engine Measurement (`nexus-3b-q4_k_m.gguf`, CPU 4 threads)

Measured directly with `model-nexus/nexus-engine/rust/target/release/nexus`:

| Metric | Measured Value | Label |
| --- | --- | --- |
| Architecture | `BENCHMARKED` `layers=32, hidden=2560, heads=20, kv_heads=4, head_dim=128, experts=4 (top_k=4)` | `BENCHMARKED` |
| Scoring / Lens | `BENCHMARKED` `scoring=lens_dot, key_lens=1, lens_gate=1, context=131072` | `BENCHMARKED` |
| Weight Payload | `BENCHMARKED` `1.92 GiB` (`Q4_K, F32, Q4_0`) | `BENCHMARKED` |
| KV Cache Estimate (`ctx=1,000,000`, `kv_dtype=nf2`) | `ESTIMATED` `565.8 MiB` (~`593 bytes/token` across all 32 layers) | `ESTIMATED` |
| KV Cache Runtime (`ctx=1,000,000`, `kv_dtype=nf2`) | `BENCHMARKED` `713.6 MiB` | `BENCHMARKED` |
| CPU Prefill (9 tokens, 4 threads) | `BENCHMARKED` `3.687 s` | `BENCHMARKED` |
| CPU Decode (32 tokens, 4 threads) | `BENCHMARKED` `4.124 s` (`7.52 tok/s`) | `BENCHMARKED` |

### 4.2 Attention Variant Ablation (`benchmarks/eval_ablation.py`, Tesla T4, `FP32`, `lens-rank=4`, KV `NF2`, 200 steps — `BENCHMARKED`)

| Variant | Extra Params | Eval Loss | PPL | KV Bytes/tok | Peak VRAM (MB) | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` (GQA) | 0 | 18.3349 | 91,781,810.92 | 256.0 | 87.1 | 139,540.6 | 861.1 |
| `nexus_no_prior` | 10,320 | 18.3396 | 92,213,821.97 | 256.0 | 91.5 | 75,566.1 | 641.6 |
| `nexus_full` | 10,400 | 18.3283 | 91,176,706.64 | 256.0 | 98.7 | 63,002.2 | 495.7 |

> Note: Running `eval_ablation.py` with `--dtype fp16` (no AMP/`GradScaler`) produced `Loss = nan` for all 3 variants on Tesla T4; FP16 throughput (`BENCHMARKED`, `lens-rank=4`):
> - KV `INT8` (`640.0` bytes/tok): `baseline` prefill `128,775.4` / decode `641.1 tok/s`; `nexus_no_prior` `82,102.9` / `594.6`; `nexus_full` `58,734.8` / `447.5`.
> - KV `NF2` (`256.0` bytes/tok): `baseline` prefill `138,349.4` / decode `794.8 tok/s`; `nexus_no_prior` `71,469.4` / `585.5`; `nexus_full` `59,201.9` / `451.3`.

#### 4.2.1 Multi-Seed Byte-Level Corpus Ablation with AMP FP16 (`BENCHMARKED`)

Command (Tesla T4, `FP16` with AMP/`GradScaler`, `--corpus-path README.md`, `--seeds 42,43,44`, `--train-steps 1000`, `--lens-rank 4`, `--quantize-kv nf2`):

| Variant | Extra Params | Loss (mean ± std) | PPL (mean) | KV Bytes/tok | Peak Mem (MB) | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 0 | 3.3380 ± 0.1447 | 28.36 | 256.0 | 68.0 | 107,781.7 | 766.8 |
| `nexus_no_prior` | 10,320 | 3.4079 ± 0.1911 | 30.58 | 256.0 | 68.2 | 63,874.2 | 559.1 |
| `nexus_full` | 10,400 | 3.3919 ± 0.2080 | 30.16 | 256.0 | 70.8 | 50,821.9 | 440.5 |

> Takeaway: AMP completely resolves the earlier `fp16` `NaN` issue. Across 3 seeds on the small `README.md` byte-level corpus, all three variants have overlapping `mean ± std` loss intervals (no statistically significant winner yet), while adding the log-distance recency prior slightly improves `nexus_full` over `nexus_no_prior` (`3.3919` vs `3.4079`). Larger multi-MB corpora and longer `--seq-len` are still needed to test long-context gains.

### 4.3 Needle-in-a-Haystack (`benchmarks/eval_niah.py`, Tesla T4, `FP16`, chunked bias — `BENCHMARKED`)

> Note: This table was measured with an **untrained, randomly initialized** `StandaloneLensAttention` layer (`--init-mode random`). Because random Q/K/V/O projections produce outputs nearly orthogonal to the planted needle vector, cosine retrieval scores cluster around `0.50` (`cos_sim ≈ 0`). Treat this table as a **131K execution/memory stress check**, not trained retrieval accuracy. Re-run with `--init-mode identity` to verify deterministic needle-routing mechanics, or evaluate a trained checkpoint for real recall.

| Context Length | 0% | 25% | 50% | 75% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K | 0.4734 | 0.4963 | 0.4363 | 0.4930 | 0.4899 |
| 16K | 0.5119 | 0.4965 | 0.5373 | 0.4741 | 0.4782 |
| 32K | 0.5210 | 0.4699 | 0.5039 | 0.4994 | 0.5327 |
| 64K | 0.4986 | 0.4368 | 0.5329 | 0.4843 | 0.5090 |
| 131K | 0.5067 | 0.5459 | 0.5101 | 0.4253 | 0.4994 |

Heatmap output path: `benchmarks/results/niah_heatmap.png`.

### 4.4 Local CPU Dry-Run Reference (`BENCHMARKED`, synthetic inputs)

Executed on CPU (no CUDA GPU available in this environment) to verify reproducibility before running `benchmarks/run_kaggle_todos.sh` on Kaggle:

| Variant | Extra Params | Loss | PPL | KV Bytes/tok | Peak Mem (MB) | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 0 | 74.3478 | 485165195.41 | 256.0 | 403.7 | 13,551.8 | 352.0 |
| `nexus_no_prior` | 680 | 74.0205 | 485165195.41 | 256.0 | 405.6 | 8,840.1 | 328.5 |
| `nexus_full` | 720 | 74.0188 | 485165195.41 | 256.0 | 406.5 | 9,601.3 | 405.9 |

### 4.5 Local CPU Verification & Component Benchmarks (`BENCHMARKED`)

Environment: CPU (`torch 2.13.0+cpu`, `python 3.14.4`, Linux x86_64, 4 threads, ~2.4 GiB free RAM).

#### 4.5.1 NIAH Deterministic Routing Check (`--init-mode identity`, `ctx=4096`)

Command: `python3 benchmarks/eval_niah.py --device cpu --dtype fp32 --init-mode identity --max-ctx 4096`

| Context Length | 0% | 25% | 50% | 75% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K | 0.7447 | 0.7288 | 0.7179 | 0.6982 | 0.7106 |

> Note: Compare with Section 4.3 (`--init-mode random`, ~0.50). Identity projections confirm deterministic needle routing across all depths.

#### 4.5.2 Multi-Seed CPU Ablation on Docs Corpus (`51,128` bytes, `docs/*.md + README.md + AGENTS.md`)

Command: `python3 benchmarks/eval_ablation.py --device cpu --dtype fp32 --corpus-path <docs_corpus.txt> --seeds 42,43,44 --hidden-size 128 --num-layers 2 --num-heads 4 --num-kv-heads 2 --head-dim 32 --lens-rank 4 --quantize-kv nf2 --batch-size 4 --seq-len 64 --train-steps 100 --decode-steps 16`

| Variant | Extra Params | Loss (mean ± std) | PPL (mean) | KV Bytes/tok | Peak Mem (MB) | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 0 | 8.8078 ± 0.3887 | 7050.45 | 96.0 | 421.1 | 102,726.9 | 3,404.3 |
| `nexus_no_prior` | 2,056 | 7.9956 ± 0.4403 | 3176.38 | 96.0 | 421.1 | 77,868.8 | 2,393.9 |
| `nexus_full` | 2,064 | 7.9855 ± 0.4412 | 3145.53 | 96.0 | 421.1 | 63,924.9 | 2,155.9 |

#### 4.5.3 KV Cache Quantization Eval (`PYTHONPATH=src python3 -m tools.kv_cache_eval`)

| Mode | B/tok (8 layers) | Gauss `out_cos` / `top1` | Outlier `out_cos` / `top1` / `kl` | Prefill / Decode (ms, `ctx=2048`) |
| --- | ---: | ---: | ---: | ---: |
| `bf16` | 8192 | 1.000 / 1.000 | 1.000 / 1.000 / 0.00003 | 5.92 / 13.32 |
| `int8` | 4112 | 1.000 / 1.000 | 0.994 / 1.000 / 0.00093 | 13.32 / 17.81 |
| `fp8` | 4112 | 1.000 / 1.000 | 1.000 / 0.875 / 0.00139 | 15.49 / 32.38 |
| `fp4` | 2064 | 0.994 / 0.625 | 0.955 / 0.750 / 0.04139 | 35.21 / 36.24 |
| `fp2` | 1040 | 0.836 / 0.125 | 0.372 / 0.000 / 0.57853 | — |

**Outlier 2×2 Ablation (`per_token_scale` × `use_hadamard`, 1 layer, 8 KV heads, `head_dim=128`, `ctx=4096` — `BENCHMARKED`):**

| Mode | `per_token_scale` | `use_hadamard` | B/tok | `out_cos` | `top1` | `kl` | `cos_k` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `int8` | `False` | `False` | 2056 | 0.9942 | 1.000 | 0.00093 | 0.9994 |
| `int8` | `False` | `True` | 2056 | 0.9998 | 0.875 | 0.00011 | 0.9999 |
| `int8` | `True` | `False` | 2176 | 0.9988 | 1.000 | 0.00046 | 0.9999 |
| `int8` | `True` | `True` | 2176 | **1.0000** | **1.000** | **0.00008** | **1.0000** |
| `fp4` | `False` | `False` | 1032 | 0.9554 | 0.750 | 0.04139 | 0.9822 |
| `fp4` | `True` | `False` | 1152 | **0.9878** | 0.625 | **0.01085** | **0.9972** |
| `fp2` | `False` | `False` | 520 | 0.3725 | 0.000 | 0.57853 | 0.7380 |
| `fp2` | `True` | `False` | 640 | **0.7383** | **0.250** | **0.21314** | **0.9547** |
| `fp2` | `True` | `True` | 640 | **0.7480** | 0.000 | 0.30282 | 0.9396 |

#### 4.5.4 Tiled Paged Decode Sweep (`PYTHONPATH=src python3 -m tools.bench_paged_decode --device cpu --block-sizes 16,32,64 --context-lengths 1024,4096 --tile-tokens 0,2048`)

| `tile_tokens` | `block_size` | `ctx=1024` (layer ms) | `ctx=4096` (layer ms) |
| --- | ---: | ---: | ---: |
| 0 (no tiling) | 16 | 18.039 | 58.415 |
| 0 (no tiling) | 32 | 8.491 | 32.267 |
| 0 (no tiling) | 64 | 4.762 | 18.123 |
| 2048 | 16 | 2.831 | 23.964 |
| 2048 | 32 | 3.222 | 28.356 |
| 2048 | 64 | 2.853 | 26.635 |

Core suite verification (`pytest tests/test_speculative.py tests/test_sparse_equivalence.py tests/test_ced.py tests/test_attention_lens_fold.py tests/test_core_invariants.py tests/test_kv_cache.py`): **118 passed in 10.27s**.

## 5. Limitations

- **No custom FlashAttention tiling kernel for the log-distance bias:** The standalone benchmark materializes the `(1, H, S_q, S_k)` bias tensor when `use_recency=True`, which increases memory traffic at very long sequences compared to a fused kernel.
- **Synthetic / small-corpus benchmark data:** `eval_ablation.py` (when run without a large `--corpus-path`) and `eval_niah.py` use synthetic inputs for reproducibility and zero-download execution. The multi-seed AMP FP16 run on `README.md` shows overlapping loss intervals and lower throughput for `nexus_full` vs. `baseline` (`440.5` vs. `766.8` decode tok/s); larger multi-MB corpora (Vietnamese/English) and longer `--seq-len` are still required before claiming language-modeling quality gains.
- **Untrained NIAH baseline:** The recorded Tesla T4 NIAH table (Section 4.3) used a randomly initialized layer and therefore measures long-context stability rather than learned retrieval accuracy.
