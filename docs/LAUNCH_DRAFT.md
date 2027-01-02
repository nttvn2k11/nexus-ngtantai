# Draft Launch Posts for NEXUS

All numbers below are taken directly from `docs/TECHNICAL_REPORT.md` (`BENCHMARKED`). Keep the tone candid and technical — open-source ML communities respond far better to honest trade-offs than hype.

---

## 1. Show HN / r/LocalLLaMA (English)

**Title:** `Show HN: NEXUS – 1M-context KV cache in ~714 MiB with LensAttention and paged NF2/INT8 KV`

**Body:**

I've been building **NEXUS**, an open-source long-context LLM architecture and native Rust GGUF inference engine focused on one problem: shrinking KV cache footprint without losing per-head specialization.

The core piece is **`LensAttention`** (available as a standalone drop-in PyTorch module in `benchmarks/lens_attention_standalone.py`):
- Unit-sphere angular scoring (`q_hat · k_hat`) with learned per-head temperature
- Per-head learned read lens $A_h$ (full or low-rank $I + B_h C_h$) over shared KV heads — **folded into a single matrix at inference**
- Additive log-distance recency bias $-r_h \ln(1 + \Delta t)$ (no RoPE frequency table or fixed context cap)
- Paged quantized KV cache (`NF2` / `INT8` / `INT4` / `FP8`) with optional randomized Walsh-Hadamard rotation (`use_hadamard=True`)

**What's actually benchmarked (and what isn't yet):**
- **1M-context runtime KV cache (`nexus-3b-q4_k_m.gguf`, 32 layers, `NF2`):** `713.6 MiB` allocated (`565.8 MiB` estimated, ~`593 B/tok`). Real 3B weights are on Hugging Face (`ngrkfree/nexus-3b-gguf`).
- **Tiled paged decode (`tile=2048` vs `0`, CPU):** `6.4x` faster at `ctx=1024` (`18.04 -> 2.83 ms/layer`, `block=16`) and `2.4x` at `ctx=4096`.
- **Randomized Hadamard + `INT8` KV on outlier distribution:** `8.5x` lower KL (`0.00093 -> 0.00011`), `out_cos` `0.9942 -> 0.9998`.
- **Honest limitations:**
  1. No custom fused Triton/CUDA kernel for the log-distance recency bias yet, so `nexus_full` decodes slower than plain GQA (`440.5` vs `766.8 tok/s` on Tesla T4 AMP FP16).
  2. Multi-seed ablation so far is on small corpora — large multi-MB real-corpus runs and trained-checkpoint NIAH are next.
  3. Extreme `fp2` quantization still suffers on outliers under per-block scaling; per-token scaling is next on the list.

Repo: https://github.com/nttvn2k11/nexus-ngtantai
Weights: https://huggingface.co/ngrkfree/nexus-3b-gguf

Feedback, brutal critiques, and GPU benchmarks on larger corpora are very welcome.

---

## 2. Cộng đồng AI Việt Nam (Facebook / Discord / LinkedIn)

**Tiêu đề:** Mình chia sẻ NEXUS — thử nghiệm chạy context 1M token chỉ với ~714 MiB KV cache (`LensAttention` + Rust GGUF engine)

Mình đang phát triển **NEXUS** (MIT, open-source): kiến trúc long-context dùng **`LensAttention`** (chấm điểm trên mặt cầu đơn vị, read lens học được cho từng query head khi dùng chung KV, recency prior theo $\ln(1 + \Delta t)$ thay RoPE) kết hợp paged KV cache nén (`NF2`/`INT8`/`INT4`) và inference engine viết bằng Rust.

**Số liệu đã đo thực tế (trung thực cả ưu lẫn nhược):**
- **KV cache ở context 1,000,000 (`nexus-3b-q4_k_m.gguf`, 32 layers, `NF2`):** `713.6 MiB` runtime (~`593 bytes/token`).
- **Tiled paged decode (`tile=2048`):** nhanh hơn **6.4×** ở `ctx=1024` và **2.4×** ở `ctx=4096` so với không gộp tile (`block=16`).
- **Randomized Hadamard + `INT8` KV (phân bố có outlier):** giảm **8.5× KL** (`0.00093 → 0.00011`), `out_cos` từ `0.9942 → 0.9998`.
- **Điểm còn yếu (chưa giấu):**
  - Chưa có fused Triton/CUDA kernel cho recency bias nên tốc độ decode của `nexus_full` trên T4 vẫn chậm hơn GQA chuẩn (`440.5` vs `766.8 tok/s`).
  - Cần thêm ablation trên corpus Việt/Anh lớn (multi-MB) để chứng minh rõ lợi thế chất lượng so với baseline.

GitHub: https://github.com/nttvn2k11/nexus-ngtantai
Weights (HF): https://huggingface.co/ngrkfree/nexus-3b-gguf

Rất mong nhận góp ý thẳng thắn hoặc bạn nào có GPU rảnh chạy giúp script `benchmarks/run_kaggle_todos.sh`!
