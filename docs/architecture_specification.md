# Nexus Architecture Specification

This document records what the Nexus architecture promises, what has been verified by
tests, and what has **not** been measured. Status conventions:

- `BENCHMARKED` — a measurement on named hardware, including a reproduction script in
  `src/tools/` or `scripts/`.
- `ESTIMATED` — derived from a formula in `src/model/config/model_config.py`, not a measurement.
- `NOT MEASURED` — no measurement; do not draw conclusions about speed or quality.

## 1. Architecture Blocks

| Block | Location | Verification |
| --- | --- | --- |
| Multi-head attention + shared KV | `src/model/attention/` (`common.py`, `core*.py`, `block.py`) | `tests/test_model.py`, `tests/test_chat_mask.py` |
| Lens attention (read keys through a lens) | `src/model/attention/lens.py`, `src/model/attention/lens_fold.py` | `tests/test_attention_lens_fold.py` |
| Latent KV (MLA) | `src/model/attention/mla.py` | `tests/test_kv_cache.py` |
| Block-sparse attention | `src/model/sparse.py` | `tests/test_sparse_equivalence.py` |
| Top-k / expert-choice MoE routing | `src/model/moe.py`, `src/model/moe_routing.py`, `src/model/moe_dispatch.py` | `tests/test_moe.py` |
| Attention-mixed state-space (SSM) | `src/model/ssm.py` | `tests/test_advanced_features.py` |
| Multi-token prediction (MTP) | `src/model/mtp.py` | `tests/test_surgery_mtp.py` |
| Cross-layer encoder-decoder (CED) | `src/model/layers.py`, `src/model/attention/lens.py`, `src/model/config/component_configs.py` | `tests/test_ced.py` |
| Multimodal (image, audio) and video | `src/model/multimodal/`, `src/model/video.py` | `tests/test_multimodal.py`, `tests/test_video.py` |
| Log-distance recency prior | `src/model/recency.py` | `tests/test_core_invariants.py` |

## 2. Memory and Long Context

The KV cache is the dominant memory cost at long context. Nexus keeps three ways to
reduce it:

1. Share KV across query heads (`shared_kv_heads`) and across layers
   (`attention.kv_share_group_size`).
2. Compress KV: reduce dimension (`attention.kv_compress_dim`), quantize
   (`attention.kv_compress_quant`: `int8`, `int4`, `fp4`, `nf4`, `nf3`, `int2`, `nf2`,
   `ternary`, `int1`) and pool over time (`kv_compress_sink_tokens`,
   `kv_compress_recent_tokens`, `kv_compress_pool_stride`).
3. Latent KV (MLA): `attention.latent_kv_enable` together with `kv_lora_rank` and
   `decoupled_head_dim`.

Cache size is estimated with `ModelConfig.kv_cache_total_bytes_for_context` and is
`ESTIMATED` by definition — it is not a real RSS measurement on hardware.

## 3. Architecture experiment matrix

The matrix below lists the items the project intends to measure. The "Measured result"
column is intentionally left as `NOT MEASURED` until there is a real measurement.

| # | Experiment | Reference config | Measured result | Notes |
| --- | --- | --- | --- | --- |
| 1 | Dense pilot (baseline) | `configs/colab-pilot.yaml` | NOT MEASURED | All 8 layers dense |
| 2 | MoE instead of dense | `src/model/moe.py` | NOT MEASURED | `moe.dense_layers` empty |
| 3 | Speculative decoding | `src/inference/speculative.py` | NOT MEASURED | Requires a draft model |
| 4 | Prefix cache + paged KV | `src/inference/prefix_cache.py` | NOT MEASURED | Compare by prompt length |
| 5 | KV compression `nf2` + Hadamard | `attention.kv_compress_quant` | NOT MEASURED | Quality not measured |
| 6 | Block-sparse attention | `src/model/sparse.py` | NOT MEASURED | Requires `recency.mode="none"` |
| 7 | SSM/attention mixing | `src/model/ssm.py` | NOT MEASURED | `hybrid_layer_pattern` |
| 8 | MTP loss weight | `src/model/mtp.py` | NOT MEASURED | `mtp_num_layers` |
| 9 | CED share global KV | `src/model/layers.py` | NOT MEASURED | Do not combine with `latent_kv_enable` |
| 10 | 128K context | `nexus/config.json` | NOT MEASURED | `max_context_length` 131072 |

### 3.1 Speculative Decoding

Speculative decoding uses a small draft model to generate `speculative_num_steps`
tokens ahead, and the original model verifies them in one forward pass. Status:
**NOT MEASURED** — there are no acceptance-rate or throughput measurements on any
hardware, so no numbers are included in the documentation. Existing behavioral
evidence is `tests/test_speculative.py`.

### 3.2 How to Record a Measured Result

A row may be changed to `BENCHMARKED` only when all of the following are present:
hardware name, torch version, reproduction command, and variant (parameter changes
versus the baseline).

| Variant | Hardware | Command | Measured result |
| --- | --- | --- | --- |
| Dense + dense KV (`recency=log_distance`) | CPU (`torch 2.13.0+cpu`, 4 threads, `python 3.14.4`) | `PYTHONPATH=src python3 -m tools.benchmark_engine --device cpu --dtype float32 --hidden 128 --layers 4 --heads 4 --kv-heads 2 --head-dim 32 --intermediate 256 --vocab 1024 --experts 1 --context 512 --prompt-tokens 128 --new-tokens 32 --batch 1 --repeats 3 --recency log_distance --json` | **BENCHMARKED**: TTFT `9.22 ms`, throughput `198.05 tok/s`, decode `203.48 tok/s`, peak `267.11 MB` |
| Dense + dense KV (`recency=none`) | CPU (`torch 2.13.0+cpu`, 4 threads, `python 3.14.4`) | `PYTHONPATH=src python3 -m tools.benchmark_engine --device cpu --dtype float32 --hidden 128 --layers 4 --heads 4 --kv-heads 2 --head-dim 32 --intermediate 256 --vocab 1024 --experts 1 --context 512 --prompt-tokens 128 --new-tokens 32 --batch 1 --repeats 3 --recency none --json` | **BENCHMARKED**: TTFT `9.10 ms`, throughput `221.14 tok/s`, decode `229.71 tok/s`, peak `267.32 MB` |
| Dense + paged KV (`recency=log_distance`) | CPU (`torch 2.13.0+cpu`, 4 threads, `python 3.14.4`) | `PYTHONPATH=src python3 -m tools.benchmark_engine --device cpu --dtype float32 --hidden 128 --layers 4 --heads 4 --kv-heads 2 --head-dim 32 --intermediate 256 --vocab 1024 --experts 1 --context 512 --prompt-tokens 128 --new-tokens 32 --batch 1 --repeats 3 --paged --recency log_distance --json` | **BENCHMARKED**: TTFT `10.74 ms`, throughput `154.57 tok/s`, decode `157.94 tok/s`, peak `268.43 MB` |
| MoE (`experts=4, top_k=2`) + paged KV | CPU (`torch 2.13.0+cpu`, 4 threads, `python 3.14.4`) | `PYTHONPATH=src python3 -m tools.benchmark_engine --device cpu --dtype float32 --hidden 128 --layers 4 --heads 4 --kv-heads 2 --head-dim 32 --intermediate 256 --vocab 1024 --experts 4 --top-k 2 --context 512 --prompt-tokens 128 --new-tokens 32 --batch 1 --repeats 3 --paged --recency log_distance --json` | **BENCHMARKED**: TTFT `14.10 ms`, throughput `132.94 tok/s`, decode `137.46 tok/s`, peak `313.99 MB` |

### 3.3 End-to-end inference benchmark

`python3 -m tools.benchmark_engine` drives the real inference engine with a small
random model and reports TTFT, end-to-end and decode throughput, and peak memory for
the selected KV path (`--paged`), recency mode, dtype, and device. JSON output
includes the environment (torch, device, CUDA name) and the exact command, which is
the reproduction record for a BENCHMARKED row. Example::

    python3 -m tools.benchmark_engine --device cuda --prompt-tokens 1024 \
        --new-tokens 128 --batch 4 --paged --repeats 5

The model is random and the weights are not a quality claim. Record hardware, torch
version, the command, and the variant alongside the numbers. CPU peak memory is
process RSS; CUDA peak is allocated device memory.

## 4. Quality Measurement

Evaluation suites live in `src/evaluation/`: reasoning, coding, long-context, agent,
and perplexity. They run through `nexus evaluate` and record every probe response in
full. No quality results are `BENCHMARKED` in this repository; tests only assert that
a suite reports `measured` when and only when there is real data.

## 5. Configuration Conditions to Remember

- `attention.scoring="dot_product"` requires `key_lens=false`, `recency.mode="none"`,
  and must not be combined with `latent_kv_enable` or `sparse_enable`.
- `attention.type="linear"` and `sparse_enable` both require `recency.mode="none"`.
- `attention.lens_rank` requires `key_lens=true` and a value smaller than `head_dimension`.
- `moe.dense_layers` must not use the same layers as SSM.
- `ced.encoder_layers` must be smaller than `num_layers`.
- `mtp_num_layers` requires the final layers to be attention, not SSM.

These constraints live in `__post_init__` of the dataclasses in
`src/model/config/model_config.py` and `src/model/config/component_configs.py`, so
invalid configuration fails at load time rather than during training.

## 6. Open Questions

- No GPU throughput measurement (`BENCHMARKED`) exists for the full-scale engine variants in Section 3.2 (CPU random-model baselines are recorded above).
- Decode FLOPs budget is only `ESTIMATED` from `decode_flops_per_token`.
- Vietnamese tokenizer tokens/second has not been compared against a baseline.