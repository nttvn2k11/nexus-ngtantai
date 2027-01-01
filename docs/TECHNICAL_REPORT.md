# NEXUS `LensAttention`: Technical Report

> Status: **Partially GPU-benchmarked on Kaggle 2x Tesla T4 (15 GiB, CUDA 13.0)**. Context lengths `16K–131K` in NIAH are pending a fused/chunked bias kernel (OOM at `16K` with dense bias).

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

### 4.3 Needle-in-a-Haystack (`benchmarks/eval_niah.py`, Tesla T4, `FP16`)

| Context Length | 0% | 25% | 50% | 75% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K (`BENCHMARKED`) | 0.4734 | 0.4963 | 0.4363 | 0.4930 | 0.4899 |
| 16K | `NOT MEASURED` (OOM: 20 GiB dense bias) | `NOT MEASURED` | `NOT MEASURED` | `NOT MEASURED` | `NOT MEASURED` |
| 32K | `NOT MEASURED` | `NOT MEASURED` | `NOT MEASURED` | `NOT MEASURED` | `NOT MEASURED` |
| 64K | `NOT MEASURED` | `NOT MEASURED` | `NOT MEASURED` | `NOT MEASURED` | `NOT MEASURED` |
| 131K | `NOT MEASURED` | `NOT MEASURED` | `NOT MEASURED` | `NOT MEASURED` | `NOT MEASURED` |

Heatmap output path: `benchmarks/results/niah_heatmap.png`.

### 4.4 Local CPU Dry-Run Reference (`BENCHMARKED`, synthetic inputs)

Executed on CPU (no CUDA GPU available in this environment) to verify reproducibility before running `benchmarks/run_kaggle_todos.sh` on Kaggle:

| Variant | Extra Params | Loss | PPL | KV Bytes/tok | Peak Mem (MB) | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 0 | 74.3478 | 485165195.41 | 256.0 | 403.7 | 13,551.8 | 352.0 |
| `nexus_no_prior` | 680 | 74.0205 | 485165195.41 | 256.0 | 405.6 | 8,840.1 | 328.5 |
| `nexus_full` | 720 | 74.0188 | 485165195.41 | 256.0 | 406.5 | 9,601.3 | 405.9 |

## 5. Limitations

- **No custom FlashAttention tiling kernel for the log-distance bias:** The standalone benchmark materializes the `(1, H, S_q, S_k)` bias tensor when `use_recency=True`, which increases memory traffic at very long sequences compared to a fused kernel.
- **Synthetic benchmark data:** `eval_ablation.py` and `eval_niah.py` use deterministic synthetic inputs for reproducibility and zero-download execution; real-corpus perplexity (e.g., Vietnamese/English web text) should be measured separately before claiming language-modeling quality gains.
- **No GPU results recorded in this repo yet:** All tables above remain placeholders until executed on target hardware (e.g., Kaggle 2x T4).
