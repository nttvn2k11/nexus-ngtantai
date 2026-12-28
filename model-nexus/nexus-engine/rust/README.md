# NEXUS engine (Rust)

Native CPU inference engine for GGUF models: it mmaps a GGUF v3 file, runs a
quantized decoder stack (dense + MoE, paged KV cache, prompt prefix cache,
lossless n-gram lookahead), prints a CLI, and serves an OpenAI-compatible HTTP
API.

```
cargo build --release
./target/release/nexus info     --model model.gguf
./target/release/nexus run      --model model.gguf --chat --user "Hello"
./target/release/nexus bench    --model model.gguf --tokens 16
./target/release/nexus serve    --model model.gguf --port 8080
```

The Rust crate is the runtime — GGUF parsing, tokenizer, sampler, paged KV cache,
lookahead, scheduling, HTTP. Every numeric kernel it runs lives in a C99 library
under `../c` and is reached through `extern "C"` (see §12): one `cc`-driven build
step compiles portable reference kernels plus AVX2 translation units, and a CPUID
dispatch layer inside C picks between them **at run time**. So the default binary
still runs on a pre-AVX2 CPU, and it takes the wide kernels on this one without
any flag:

```
cargo build --release        # builds Rust + the C99 core
```

`-C target-cpu=x86-64-v3` (`scripts/build-release.sh`) is now only about the Rust
side of the binary — pointer arithmetic, the sampler, the tokenizer. The compute
core does its own dispatch and is compiled the same way either way.

`nexus --help` or `nexus <command> --help` lists every flag with its type and
default.

---

## 1. Crates

The engine is a hot loop over memory, so the standard is "adopt the crate that
already solved this, keep the hot path tight". Every dependency below earns its
place either in the measured hot path or by removing a class of bugs.

| Crate | What it replaces | Why |
| --- | --- | --- |
| `memmap2` | hand-declared `extern "C" { mmap, munmap }` | Owns the mapping, and exposes the `madvise` set the engine needs: `MADV_HUGEPAGE` on the 2 GiB weight file (2 MiB pages cut TLB misses on a strictly-streaming access pattern), `MADV_POPULATE_READ` for a single-syscall prefault, and optional `mlock` (`NEXUS_MLOCK=1`). |
| `rayon` | hand-rolled persistent pool (mutex + 2 condvars) | The engine only needs fork-join, which is `scope`. Dispatch latency dropped **52.9 us -> 15.6 us** at 8 threads, and `install()` gives the kernels real work stealing. |
| `crossbeam-utils` | — | `CachePadded` on the dispatch counter that every worker touches. |
| `hashbrown` / `ahash` | `std::HashMap` + SipHash | The BPE ranking table is the hottest hash structure in the crate (one lookup per candidate pair per merge). `ahash` is markedly faster on short byte keys. |
| `smallvec` | `Vec<u8>` per pre-token | Two allocations per emitted token removed. |
| `memchr` | per-byte scan for special tokens | Encoding scans for `<|im_start|>`-style tokens; `memchr` turns an O(n x 23) byte walk into a vectorised search for `<`. |
| `serde` / `serde_json` | hand-written JSON parser | The request body is untrusted: `serde_json` is strict about the grammar, correct on every escape form including surrogate pairs, bounded in recursion, and reports `byte N: reason` errors. |
| `clap` (derive) | hand-rolled `--flag value` scanning | Flags are declared once with type, default and allowed values, so `--temperature abc` fails before the model is touched, with the conventional status 2. Adds `--help`. |
| `libc` / `num_cpus` | hand-declared `sysconf`, `/proc` scraping | `getrusage(2)` for the minor-fault counter, `sched_setaffinity` for optional pinning, `num_cpus` for physical vs logical core counts. |

No BLAS, no bindgen, and no numeric kernels: the compute core is the C99 library
in `../c`, compiled by `build.rs` through `cc` (a build dependency, §12). `wide`
and `half` were dependencies of the previous all-Rust kernel set and are gone with
it — f32x8 math, the f16/bf16 conversions and the integer dot products are C now,
so there is exactly one implementation of each and no crate between the kernel and
the instruction.

Build knobs:

* `NEXUS_PROFILE_TUNE` – **default on for large-expert models.** The engine
  auto-selects a runtime profile from the model's expert size
  (`src/model/profile.rs`): a model whose experts are ~500M parameters each
  (`moe_ffn * hidden` above ~1.2e8) gets the large-expert profile (widest row
  tiles, 256-token prefill tile, `NEXUS_ATTN_TQ=4`, `NEXUS_PAIR_ROW_TILE=8`),
  because each expert is then a DRAM stream far larger than L3 and the binding
  constraint is the number of independent streams per worker, not the per-call
  setup of short kernels. A small model (the 2 GiB / 4-expert reference,
  `moe_ffn * hidden` ~ 6e6) keeps the shipped defaults unchanged. Every knob is
  still overridable with its `NEXUS_*` variable (`NEXUS_PROFILE_THREADS`,
  `NEXUS_PROFILE_MAX_BATCH`, `NEXUS_ATTN_TQ`, `NEXUS_ROW_TILE`,
  `NEXUS_PAIR_ROW_TILE`, `NEXUS_PAIRS_TILE_TOKENS`), which always wins.
* `NEXUS_MLOCK=1` – pin the weight mapping in RAM (needs `ulimit -l`).
* `NEXUS_PIN=1` – pin each worker to a core (stable L2/L3 slice).
* `NEXUS_NO_HUGEPAGE=1` – skip `MADV_HUGEPAGE`.
* `NEXUS_I16_GEMV=1` – **default on**. Quantize the activation to int16 once per
  matmul and integer-dot the weights with `vpmaddwd`, cutting the dequant issue
  rate ~3x. Covers Q4_0 / Q8_0 / Q4_K / Q5_K and the single-token GEMV (decode).
  Lossy (~1e-4 relative); the greedy-token gate (`tests/model.rs`,
  `greedy_next=128685`) and the lookahead losslessness gate both pass with it on.
  `NEXUS_I16_GEMV=0` restores the f32 row kernel.
* `NEXUS_PAIRS_TILE=0` – **default on**. The paired two-token int16 tile kernel
  used for prefill/verification (see §6); the switch forces the f32 tile path so
  the two can be A/B'd on the same host.
* `NEXUS_PAIRS_TILE_TOKENS=n` – tokens per pass of that kernel (even, default
  16). Wider tiles re-read the weights less often but spill accumulators and
  re-read the packed activations more; measured on a 27-token prompt, 4 / 8 / 16
  tokens per pass give 2.70 / 2.35 / 2.14 s, and 24 / 32 tokens fall back to
  50 / 35 GMAC/s (`bench_tile`). 16 is the peak.
* `NEXUS_PAIRS_COL_CHUNK=n` – column blocks per pass (default: one pass). A
  measured *negative* result kept as a switch: see §7.
* `NEXUS_ATTN_TQ=n` – queries scored against one pass over the key/value cache
  (default 4, clamped to 8 and to whatever keeps the score buffer near 1 MiB per
  worker). `1` restores one query per pass. Worth ~6 % of the attention phase;
  see §8 for why it is not the 37 % the microbench predicted.
* `NEXUS_ATTN_FUSE=1` – **default on**. Score each key for the whole query group
  in one fused kernel call instead of one call per head (see §8) and accumulate
  the values the same way. `0` restores the per-head calls so the two can be A/B'd
  on the same host.
* `NEXUS_ROW_TILE=4|8` – decode GEMV rows advanced together per worker
  (default 8, which beats 4 by ~4 % of decode time on the reference laptop;
  `1` selects the one-row kernel).
* `NEXUS_PAIR_ROW_TILE=1|4|8` – rows advanced together per worker in the
  two-token (batching / speculation) pair kernel (default 4). The plain pair
  kernel walks one row per call; the row-tiled kernel keeps `N` weight streams
  in flight, the two-token analogue of `NEXUS_ROW_TILE`. Four rows beat eight by
  ~0.03x pair speedup on the reference laptop (the pair accumulator plus the
  four packed-activation registers spill above four), and `1` restores the
  one-row kernel. The effect is small and sits inside the run-to-run spread on a
  loaded host; see §11.
* `NEXUS_ROW_TILE` / `NEXUS_PAIR_ROW_TILE` / `NEXUS_PAIRS_TILE` are read by the
  **C** config (`c/src/nx_core.c`), once per process unless
  `simd::reload_config()` is called after changing them. The Rust side only
  forwards `NEXUS_I16_GEMV` and the profile knobs, so a knob added in C needs no
  Rust change.
* `RUSTFLAGS="-C target-cpu=x86-64-v3"` – affects the Rust half of the binary
  only (tokenizer, sampler, pointer arithmetic). The compute core dispatches at
  run time regardless, so this no longer changes which kernels execute; on the
  reference laptop it measures inside the run-to-run spread.

### Optional Candle prefill backend

`candle-core` is an **optional** dependency behind the `candle` feature. Build
with it and set `NEXUS_CANDLE=1` to route the prefill GEMM (QKV/O projections,
dense MLP, MoE experts, lm_head – ~90% of prefill) through candle's quantised
`QMatMul` kernels instead of the per-row dequant+dot loop:

```
cargo build --release --features candle
NEXUS_CANDLE=1 ./target/release/nexus run --model model.gguf --chat --user "Hello"
```

The default binary (no feature, or `NEXUS_CANDLE` unset) is byte-for-byte the
reference path, so the bit-exact gates are untouched. The Candle path is **not**
bit-exact: candle's x86 Q4/Q8 kernels quantise the activation to int8 (the same
trade the engine's `NEXUS_I16_GEMV` makes), so agreement is ~0.5% per op. It
also keeps a second, candle-owned copy of the quantised weights (built lazily
per weight and cached), so peak RSS is higher. Attention stays on the hand
written paged-KV kernel: its angular/lens/recency/window scoring has no candle
equivalent and the pass is only ~10% of a forward.

---

## 2. Layout

```
../c/        C99 compute core: portable reference kernels + AVX2 kernels + one
             CPUID dispatch layer (see §12)
src/
  core/       dtype, tensor, quant (block layout + FFI to the core),
              simd (`extern "C"` bindings to the core's entry points), ops
              (matmul, RoPE, rmsnorm scheduling), kernels (thin dispatch layer)
  gguf/       GGUF v3 reader: metadata KV block, tensor directory
  model/      model (hyper-params, tensor map), tokenizer (byte-level BPE),
              sampler, lookahead (n-gram proposer), engine (forward pass)
  platform/   sys (mmap, CPU, clocks, faults), pool (rayon fork-join), arena
  api/        json (serde_json), http (OpenAI-compatible server)
```

The forward pass carves every scratch buffer out of one flat arena
(`prepare_ws`) and walks it with raw pointers, exactly like the C original. All
parallel kernels are plain `unsafe fn(*const u8, tid, nthreads)` jobs so a
dispatch costs one function pointer and one argument pointer.

`score` and `kn` in the workspace are **per worker thread** (one `ctx`-sized row
each), which is what lets one attention pass be split over `(token, head)` pairs
without any locking.

---

## 3. Where the time goes

Measured on an i5-8350U (4C/8T, AVX2+FMA+F16C, no AVX-512, DDR4), 8 threads,
2.0 GiB Q4_0 model (32 layers, hidden 2560, 4 experts, top-k 4), `--ctx 4096`:

| Phase | Decode: share / effective rate |
| --- | --- |
| MoE experts | 64 % / 7.7 GB/s |
| attention + O projection (QK, softmax, AV, lens, `wo`) | 11 % / 9.6 GB/s (KV-bound at ctx 4096) |
| QKV projections | 10 % / 6.3 GB/s |
| lm_head | 10 % / 8.6 GB/s |
| dense MLP (2 layers) | 4 % |

Decode moves ~1.79 GB of weights per token, so the binding constraint is memory,
not arithmetic: at 243 ms/token the engine streams at **7.4 GB/s**, and the
fastest single phase (lm_head, one 219 MB stream) shows 8.6 GB/s is what this
laptop's DRAM actually delivers with compute interleaved (raw read, no compute:
16.5 GB/s at 8 threads — `bench_bw`).

Prefill is the mirror image: the same weights serve the whole token tile, so it
is arithmetic-bound and the token tile matters more than the stream:

| | before | after |
| --- | --- | --- |
| 27-token prompt | 4.24 s (6.4 tok/s) | 2.30 s (11.7–12.1 tok/s) |
| 16-token decode (plain) | 4.02 tok/s | 4.11 tok/s |
| repetitive decode, lookahead 2 | 4.0 tok/s | 6.4 tok/s |
| repetitive decode, lookahead 4 | 4.0 tok/s | 6.5 tok/s |

Three changes produced that, and the second one was found by profiling rather
than by reading the kernel list:

1. **Paired int16 tile kernel** (§6): f32 tile 27.7 GMAC/s → paired int16 at the
   engine's shapes 45–62 GMAC/s, and a 16-token tile that halves the passes over
   a weight matrix. MoE prefill alone went 2.93 s → 1.57 s.
2. **The accumulate matmul was the real attention cost.** The profile said
   "attention = 24 % of prefill", but splitting the phase showed 27-token
   attention itself is 17 ms and the *fused residual add* after it
   (`matmul_accumulate_bias`, the O projection) was 606 ms: its multi-token path
   called the one-token `row_dot` once per token, so every weight row was
   dequantised 27 times and the phase ran at 0.7 GB/s. Routing it through the
   same tiled kernels took it to 181 ms (3.3x) and the dense MLP with it.
3. **Lookahead pays now**, as a direct consequence: speculative verification is
   a *prefill* forward, so the tile kernel is what makes speculation profitable
   at all (it measured exactly break-even before) — +58 % on repetitive text.

Attention's query transform is batched over the token tile now (`q_prepare`: one
pass per head for the whole tile instead of per token), which took it to 43 ms
for a 27-token prompt and is why NEXUS_PROFILE now splits the attention phase
into `[prof-attn] q_prepare / attn_dispatch / o_proj` — reading one number for
all three is what hid item 2 for so long.

---

## 4. Verification

The engine's contract is bit-exactness with the reference, so every change has to
clear the same gates:

```
cargo test --release                             # 24 unit tests
NEXUS_MODEL=model.gguf cargo test --release --test model -- --nocapture
NEXUS_MODEL=model.gguf NEXUS_TEST_LOOKAHEAD=1 \
  cargo test --release --test model -- --nocapture
```

`tests/model.rs` asserts, against a real GGUF file:

1. tokenizer ids are **exact** for a Vietnamese sentence and a chat template,
2. `greedy_next=128685` (the reference token) is unchanged,
3. logits are finite,
4. the lookahead proposer is **lossless**: same tokens, every step.

`tests/core.rs` additionally pins every kernel's fast path (AVX2, and the paired
int16 tiles) to the scalar definition, so a mis-ported polynomial or a bad lane
shuffle cannot land silently. `c/tests/test_nx_core.c` does the same job inside
the C library — 393 264 checks against an independent model, including all 65 536
f16 bit patterns — so `make -C c check` is a gate that needs no Rust build.

## 5. Benchmarking

```
cargo run --release --example bench_q4      # kernel issue rate (L3-resident)
cargo run --release --example bench_gemv -- 8 256   # DRAM-resident GEMV
cargo run --release --example bench_tile    # prefill tile kernels: f32 vs int16 vs paired
cargo run --release --example bench_moe -- 8 8 2338 2560 16   # the MoE batch shape, per phase
cargo run --release --example bench_rows    # decode tile width (rows in flight)
cargo run --release --example bench_mmap_rows -- model.gguf 8 100 5 spread
cargo run --release --example bench_bw -- 8 # raw read roofline, no compute
cargo run --release --example bench_attn -- 5 128 4096 5 8 1 fused   # attention inner loop
cargo run --release --example bench_math    # softmax / SwiGLU
cargo run --release --example bench_pool -- 8       # fork-join dispatch latency
cargo run --release --example bench_gguf -- model.gguf
cargo run --release --example bench_rows_ref -- model.gguf 60000 5  # C kernel vs a Rust reference
cargo run --release --example check_dispatch   # what the C core selected on this CPU
MODEL=model.gguf scripts/bench.sh                          # end-to-end medians + roofline
scripts/ab.sh A=old/nexus B=new/nexus MODEL=model.gguf RUNS=8   # end-to-end A/B
```

`scripts/bench.sh` runs `nexus bench` `RUNS` times (default 3, `TOKENS=20`
`CTX=512` overridable via env), prints the median `decode_tok_s`/`prefill_tok_s`,
then the raw-read roofline (`bench_bw`) and DRAM-resident GEMV (`bench_gemv`) so
the engine's share of the memory ceiling is visible in one place. Pair it with
`scripts/build-release.sh` to compare a portable Rust build against a
`x86-64-v3` one — since the compute core dispatches at run time, that switch now
only changes the Rust half of the binary and measures inside the noise:

```
MODEL=model.gguf scripts/bench.sh                    # default build
scripts/build-release.sh && MODEL=model.gguf scripts/bench.sh   # v3 Rust + same C core
```

Reference baseline (i5-8350U, 4C/8T, model `nexus-3b-chat-q4_0.gguf`, 8 threads):

| Metric | Value |
| --- | --- |
| Raw read roofline (`bench_bw 8 512`) | 13.3 GB/s |
| Q4_0 GEMV, DRAM-resident (`bench_gemv 8 512`) | 6.23 GB/s (~47 % roofline) |
| Decode (`nexus bench`) | ~4.2 tok/s |
| v3 (AVX2) vs portable Rust | inside the ±3 % run-to-run spread (the C core dispatches itself) |

Two correctness harnesses sit next to them, because a tile kernel that silently
computes half the rows is fast and wrong:

```
cargo run --release --example check_pairs -- 2560 2338 8 4   # tile path vs float reference
cargo run --release --example check_prefill -- model.gguf 8  # greedy token per prompt length
cargo run --release --example check_cfg -- model.gguf 64 4 16 8   # greedy token for an explicit ctx/threads/batch
cargo run --release --example check_paths -- model.gguf 16        # every option path, as a token digest
cargo run --release --example bench_pair -- model.gguf 24         # two conversations, one forward per step
```

`tests/core.rs::test_pairs_tile_prefill` pins the same property in CI: every
output row of a multi-token `ops::matmul` must match the float tile reference,
for even and odd token counts (`matmul` once skipped the row loop entirely, which
is exactly the failure mode these checks exist for). `check_cfg` complements it
on the attention side: it evaluates a fixed prompt under an explicit
`ctx`/`threads`/`max_batch` and prints the greedy token, which is how the two
tiling bugs in §8 were caught - the gate test alone did not see them, because a
tile of one query hides both.

`scripts/ab.sh` alternates the two binaries so machine drift hits both sides
equally, and reports min/median — on a shared laptop the worst runs are the noisy
ones and neither binary deserves the blame for them.

## 6. What moved the needle

**Decode is bandwidth-limited and close to the wall.** Two independent changes
were needed to get there:

1. *int16 activations for the decode GEMV.* Quantize the activation row once per
   matmul, then integer-dot with `vpmaddwd`: 2 madd + 1 convert + 1 FMA per 32
   weights instead of unpack/widen/fold/FMA chains. Covers Q4_0 / Q8_0 / Q4_K /
   Q5_K. Worth **+28 %** decode throughput (2.63 → 3.65 tok/s at the time) and
   default-on since the greedy-token gate passes.
2. *Rows in flight.* One row per call leaves a worker with a single DRAM stream
   and measures 8.4 GB/s against a 16.5 GB/s roofline — latency-bound, not
   issue-bound. Advancing 8 rows of the same matrix together (one activation, 8
   independent streams per worker) is worth another **~4 %**.

**Prefill and speculation: two tokens per madd.** Prefill is arithmetic-bound, so
the win is fewer uops per multiply-accumulate, and specifically fewer
*convert/FMA pairs*. A `vpmaddwd` lane always consumes one 128-bit half of the
weight vector, so serving two tokens from one madd requires the same eight
weights in both halves (one permute per half-block, shared by every pair in the
tile) and the activation packed as
`[A0..8 | B0..8 | A8..16 | B8..16 | A16..24 | B16..24 | A24..32 | B24..32]`.
That carries 64 MACs with 4 madds + 3 adds + 1 convert/FMA pair where the float
kernel needs 8 FMAs, and it needs only `P` accumulators for `2P` tokens — which
is what allows a **16-token tile** (the float kernel runs out of ymm above
eight). Net effect: MoE prefill 20 → 38 GMAC/s, prompt prefill **1.6x**, and
speculative decoding finally profitable (**+45 %** on repetitive text).

**Attention: the same lesson in the other direction.** The long-context phase
(§8) was 7x off the matmul kernel rate, and the cause was not traffic - it was
that each key was scored with five *separate* 128-element kernel calls, so the
key got widened five times and the per-call setup dwarfed the four SIMD
iterations it wrapped. Fusing the group into one kernel (one widening of the key,
one accumulator per head held in registers) is worth **1.59x** on the phase and
**+20 %** long-prompt prefill. Short kernels are cheap to write and expensive to
call in a loop.

## 7. What the ceiling actually is

Both phases are now within a few percent of what this host can do with this
kernel family, and the measurements below are what says so. They also record two
experiments that *looked* right and measured wrong, because that is the useful
part.

`bench_moe` (added for this) times `ops::matmul_batch` on the exact shape the
MoE feeds it — eight independent expert tensors, one activation tile, one thread
per tensor:

| shape | cold rate (best / median) | engine in situ |
| --- | --- | --- |
| 3.7 MB tensor, 8 workers (O projection) | 9.4 / 8.3 GB/s | 5.5 GB/s |
| 5.2 MB (QKV) | 9.4 / 7.7 GB/s | 6.9 GB/s |
| 13.5 MB (dense MLP) | 10.1 / 8.2 GB/s | 6.2 GB/s |
| 13.6 MB (4 × down projection) | 11.0 / 9.0 GB/s | 7.4 GB/s |
| 8 × 3.4 MB expert tensors, 1 token (MoE) | 11.4 / 8.0 GB/s | 8.1 GB/s |
| 8 × 3.4 MB, 16 tokens (prefill) | 47–49 GMAC/s | 42–49 GMAC/s |
| from a file mapping instead of anon | −4 to −6 % | why the engine keeps the mmap |

Caveat that cost this table its first version: `bench_moe` used to repeat one buffer,
which for anything under ~6 MB measures L3, not DRAM, and made the engine look 40 %
off the pace. `bench_moe ... cold` now rotates one buffer per rep so every rep misses,
and reports the median as well as the best: the spread between them (up to 30 % at
these sizes) *is* the answer to "how much is left" - a one-shot 3.7 MB read on this
host is not a stable quantity, which is why the engine's in-situ numbers sit inside the
measured band rather than at its top.
Two things follow. First, the rate is set by how long each worker's stream is, not
by the kernel: the same code runs at 11.4 GB/s when eight workers each own a
3.4 MB tensor and at ~8 GB/s when they split one 3.7 MB tensor into 460 KB each,
and no reordering of the workers changes that. Second, the engine's small phases
(O projection, QKV, dense MLP — 55 ms of a 244 ms token) sit *inside* that band,
not above it, and each of them already dispatches as few times as it can: QKV is
one batch of three jobs, the dense MLP's gate and up are one batch of two, and the
MoE's eight experts are one batch of eight. The only lever left would be to fold
several *layers* into one dispatch, which the layer-to-layer dependency forbids.

Prefill is limited by the kernel's ~7 MAC/uop instead: 62 GMAC/s on a shared
tensor, 45–49 with per-expert tensors, which is what a 27-token prompt pays for
its two passes over every weight matrix.

**Negative result, kept in the tree.** The packed activation tile (78 KiB at 2560
columns) does not fit L1 and is re-read once per output row; the same kernel at
1024 columns measures 57–58 GMAC/s instead of 42. Splitting the columns into
passes to shrink the tile therefore looks like a free 35 % — `NEXUS_PAIRS_COL_CHUNK`
implements exactly that, and it is *slower*: 7 % at 40 blocks per pass, 15 % at
24. Each extra pass re-reads the weight rows one column block apart, and that
strided pattern costs more than the activation locality buys. The default is off.

**Negative result, measured then reverted.** A 32-token tile (16 pairs, 16
accumulators) halves the passes over a weight matrix — the direction that helped
16 % going 8 → 16 tokens — but 24 and 32 tokens measure 50 and 35 GMAC/s: past
eight accumulators the temporaries spill and the win reverses.

**Negative result: software prefetch.** The decode GEMV keeps eight row streams in
flight but issues no prefetch. Adding one line per row every eight blocks
(`NEXUS_PREFETCH=<bytes>`, default off) is *neutral* at 256 bytes (4.08 against
4.07 tok/s, six alternating runs) and clearly worse at 512 (3.95): the hardware
streamer already tracks the eight streams, and the fill buffers cannot hold more.

**Negative result: thread pinning.** `NEXUS_PIN=1` pins worker `i` to CPU
`i + 1`, the classic "keep each stream in one L3 slice" move. On this host it is
5 % *slower* (decode 3.95 against 4.16 tok/s, best of six alternating runs): with
eight threads on four physical cores the caller thread stays unpinned, and a
pinned pool cannot rebalance when the OS schedules a sibling on the same core.
Left as an opt-in, off by default.

## 8. Long context: attention becomes the bottleneck

Everything above is measured on a 27-token prompt, where the weight matmuls are
all of the time. That changes with context length, and the change is large enough
to be worth its own section. On a 3770-token prompt (`bench --ctx 4096`, 24
generated tokens, `NEXUS_PROFILE=1`):

| phase | share | rate |
| --- | --- | --- |
| MoE | 57 % | 34 GMAC/s (the pair-kernel ceiling) |
| attention | 30 % | 6.1 GMAC/s → 8.7 GMAC/s after the fusion below |
| QKV | 8 % | 31 GMAC/s |
| dense MLP | 4 % | — |

Prefill throughput drops from 12.2 tok/s to 8.7 tok/s, and half of that loss is
attention: 1.17 TMAC of QK and AV work that cost 224 s before the fusion below. The matmul kernels do
the same MACs at 42 GMAC/s, so the attention pass was running ~7x below the
machine's arithmetic rate - the largest single inefficiency left in the engine.

Three plausible causes, and only the third was real:

* *Not the f16→f32 materialisation.* The pass converted every key and value into
  a stack buffer before scoring it, which looked like a store-forwarding trap.
  Scoring straight out of the f16 cache with the existing `dot_f16`/`axpy_f16`
  kernels changed nothing measurable (194.0 s against 193.4 s).
* *Not the work distribution.* A task's cost grows with its token position while
  the task list is token-major, so contiguous blocks hand the last thread ~16x the
  work of the first - a 1.87x ceiling by any issue-bound model. Striding the task
  list measured 497 s against 490 s, i.e. nothing.
* *Not the K/V byte traffic.* `--kv-i8` halves it and `--kv-f32` doubles it: on a
  1200-token prompt the pass takes 6.91 s, 7.26 s and 7.29 s respectively. A phase
  whose time is independent of whether it moves half or twice the bytes is not
  waiting on bandwidth.

What it is: **the per-call cost of short kernels.** Scoring one key for a group of
five query heads was five separate `dot_f16` calls of 128 elements each - five
times the key load, five sets of accumulator setup, five horizontal sums, five
dispatch checks, for four SIMD iterations of real work apiece. `bench_attn` (added
for this, §5) reproduces the engine rate exactly at 5.6 GMAC/s, which is what said
the loop shape and not the surrounding engine was responsible.

Fusing the group into one kernel that widens the key once and keeps the G
accumulators in registers (`dot_f16_group`/`axpy_f16_group`, G dispatched 1-8)
takes the microbench to 7.8 GMAC/s and the engine's attention phase **1.59x**
(7.26 s → 4.56 s on the 1200-token prompt). End to end, on the 3770-token prompt:
prefill 489.9 s → **434.4 s** (7.70 → 8.68 tok/s) and decode 2.73 → 2.90 tok/s,
with attention's share of the run falling from 43 % to 32 %. Token-for-token output
is unchanged (same greedy gates, same logits), because the fused kernels keep each
head's own accumulation order.

On a 27-token prompt none of this is measurable: attention is ~0.5 % of that run,
and eight alternating `NEXUS_ATTN_FUSE=1`/`=0` rounds put the medians at 12.19 and
11.89 tok/s prefill - inside the ±10 % run-to-run spread this laptop shows on the
same binary, so the fusion is called neutral there rather than better.

Two smaller effects in the same direction are already in the tree: prefetching the
page-table entry and the key/value line four keys ahead (`ATTENTION_PREFETCH_KEYS`,
+6 % on prefill), and the `kv_f16` fast path itself.

### Query tiling, and the two bugs it hid

The microbench prices scoring T queries against one pass over the keys at
7.8 → 10.7 GMAC/s for T = 8, so the pass now carries a query tile
(`NEXUS_ATTN_TQ`, default 4, capped so the score buffer stays near 1 MiB per
worker and so the task count never drops below one per thread - at one token the
tile would otherwise halve the machine). In the engine it is worth much less than
the microbench promised: the attention phase goes 3.51 s → 3.30 s on the
1200-token prompt (+6 %, ~1.53 s saved on the 3770-token one, prefill 413.3 →
400.4 s). The reason is that this pass already shares the key and value loads
across the five query heads of a GQA group, so the second axis of reuse mostly
lands on data that is L2-resident already.

The bugs it surfaced were worth more than the speedup.

* *A causal skip is a suffix, not a prefix.* The tile's queries are consecutive,
  so a key is visible to the queries at positions `>= s` - the **tail** of the
  tile. Written as `if s >= nkeys { break }`, every query after the first in a
  tile silently dropped its most recent keys: a score that should read 94.5 came
  out 0.0, `greedy_next` moved from 128685 to 63380, and generation collapsed to
  one token. With a tile of one query, `break` and `continue` are the same
  program, which is exactly why every single-token test stayed green.
* *Per-worker scratch has a stride as well as a total.* `prepare_ws` sized each
  region from `threads × group × ctx` while the worker indexed
  `tid × tq × group × ctx`. Only the arena total was updated when the tile
  arrived, so worker 1's scores landed inside worker 0's buffer: correct with one
  thread, wrong with two, and non-deterministic run to run (`generated=1` then
  `generated=2`).

`check_cfg` (§5) exists because of this: it pins a config, a prompt length and the
greedy token, and the four tile sizes now agree on all of them. The lesson is
that a tiled loop needs a witness with `n_tokens > 1` *and* `threads > 1`, and
that both bugs were invisible to a benchmark of one.

## 9. The parameter space, swept

Every knob above is at its measured optimum on this host — the point of the two
matrices is that there is nothing left to find by turning dials. Each cell is the
best of three runs, alternating.

Prefill, 27-token prompt (tok/s):

| tokens per pass | row tile | threads | rate |
| --- | --- | --- | --- |
| 16 | 8 | 8 | **12.45** |
| 16 | 4 | 8 | 12.34 |
| 16 | 8 | 6 | 11.83 |
| 16 | 4 | 6 | 11.87 |
| 8 | 8 | 8 | 11.38 |
| 8 | 4 | 8 | 11.29 |
| 8 | 8 | 6 | 10.60 |
| 8 | 4 | 6 | 10.61 |

Decode, 16 tokens, greedy (tok/s):

| row tile | threads | rate |
| --- | --- | --- |
| 8 | 8 | **4.15** |
| 8 | 6 | 3.98 |
| 4 | 8 | 3.96 |
| 4 | 6 | 3.80 |

Both axes are monotone in the same direction and the shipped defaults sit on the
corner, which is also why the numbers in §3 do not move when they are re-run.

## 10. Two clients at once

A decode step reads 1.79 GB of weights to produce one token, so serving two
conversations one after another pays that cost twice. `Engine::generate_pair`
puts one token from each conversation into a single forward: the weights are read
once, the tokens bring their own positions and their own page tables.

* *Lanes.* `EngineConfig::lanes` splits the KV cache into disjoint page tables
  that share one physical page pool, so lane 1 can never read lane 0's keys
  (`kv_store_lane`, and the lane offset in every page lookup of the attention
  pass). Two lanes double KV memory (268 MB → 537 MB at the default context), and
  `create` silently drops back to one lane when the cache would exceed 1 GiB.
* *Scheduler.* `serve` no longer holds a `Mutex<Engine>`: a scheduler thread owns
  the engine and drains a job queue, running one request alone or two together.
  A solo request waits 3 ms for a second client to join the batch - microseconds
  against a 250 ms step - and streams its tokens back over a channel, so SSE
  works unchanged. `--lanes 1` restores the old serial behaviour.
* *Per-lane everything else.* Sampling parameters, stopping rules, EOS handling,
  repetition history and the callback are per conversation; only the forward is
  shared. When one lane finishes, the other continues alone at full speed.

Measured: two 48-token chats sent together finish in **24.6 s against 31.2 s
serialized** (1.27x; `bench_pair` measures the same shape at 1.26-1.31x from
back to back runs, which is the number to trust on a throttling laptop). Neither
client waits for the other, so the second user sees ~1.5 steps of latency instead
of two, and a lone request is untouched - it never enters the paired path.

### Why batching two is worth 1.3x and not 1.9x

The second token in a forward is not free. Phase by phase, a paired step costs
1.5x a single step (moe 1.54x, attn 1.47x, qkv 1.54x, lm_head 1.52x, dense_mlp
1.60x), and the isolated kernel bench agrees: reading the same MoE tensor for two tokens
instead of one costs 1.31x more time (`bench_moe 8 4 2338 2560 2 …` vs `… 1 …`:
8.26 GB/s → 6.35 GB/s). One token streams at 8.4 GB/s and leaves the ALU idle;
two tokens double the multiply count, which drags the same loads down to 22 GMAC/s
of a ~34 GMAC/s ceiling. Batching pays exactly to the extent that compute hides
under the memory traffic, and at two tokens it only partly does.

That number is the ceiling for this feature until the 2-token kernel improves:
2 / 1.5 = 1.33x, which is what the server delivers. It also explains why
speculative decoding with one drafted token only wins on text whose acceptance is
near 1.0 (§6) - the same 1.5x tariff applies to a verification forward.

### The bug the agreement gate caught

`bench_pair` compares each lane's stream against what that conversation produces
on its own, and on the first run lane 1 answered lane 0's question: the page
lookup in the **value** pass had no lane offset while the one in the **key** pass
did, so lane 1 scored its own keys but accumulated lane 0's values. Lane 0 was
correct throughout - the bug only existed for the lane whose offset was zero in
one of the two symmetric loops. It is the same trap as the tiled loop in §8:
when a kernel keeps two mirrored loops, a per-lane or per-tile index has to be
added to *both*, and only a test that exercises a non-zero lane (or a non-zero
tile) can see the difference.

## 11. Next step

Nothing left in the *matmul* kernel family: the pair kernel is at the uop and
short-stream limits shown above, and every decode phase is within ~15 % of the
rate measured for its own tensor size. What is left, in order of size:

1. *A 2-token matmul that reaches the 34 GMAC/s ceiling.* Batching (§10) is at
   1.33x instead of 1.9x because a two-token pass runs at 22 GMAC/s and drags the
   stream rate from 8.4 to 6.4 GB/s. The same tariff holds back speculative
   decoding. This is the last place where a kernel change would move a
   user-visible number by more than 10 %: batching → 1.6x, speculation on
   ordinary text → worth turning on at all.

   *Attempted: row-tiling the pair kernel (`NEXUS_PAIR_ROW_TILE`, §1).* The
   one-token GEMV was latency-bound with one row in flight and row-tiling took it
   8.4 → 11.4 GB/s, so the two-token kernel was row-tiled the same way (four rows
   in flight, the packed two-token activation loaded once and shared across the
   rows). It is correct and gate-clean, but the two-token pass is **not**
   latency-bound the way the one-token pass was: its per-row compute already hides
   the load, so the win is at most ~0.03x pair speedup and sits inside the
   run-to-run spread on a loaded host. Kept as a switch (default 4 rows) rather
   than reverted, because the direction is sound and a less loaded host may show
   more; the 22 GMAC/s is set by the pair kernel's ~2.9 MAC/uop (four permutes +
   dequant per row per 32 weights), not by the number of streams. The remaining
   lever is a lower-uop two-token kernel (the non-paired `many` layout drops the
   four permutes but needs two accumulators per row), which is the next thing to
   try.
2. *More than two lanes.* The scheduler is written for a pair; four lanes would
   need a four-token kernel that is again 2x the compute per load - worth it only
   once (1) lands, since the marginal token gets cheaper as the batch grows.
3. *A wider prefill tile for attention.* Each tile step so far has bought less
   than the microbench predicted (fusion 1.59x in the engine against 1.39x in the
   bench, tiling +6 % against +37 %); the pass is now within ~2x of what its own
   inner loop can do, and the remaining gap is the horizontal sum and the
   load-modify-store in the value pass, not traffic.

Then the two structural ideas that change the traffic itself:

* *Fewer bytes per token.* 1.79 GB of Q4_0 weights per token is the whole budget;
  anything that shrinks it (denser re-encoding, expert pruning) is lossy and was
  rejected on those grounds, but a hybrid — lossless for the hot experts, denser
  for the rest — is the only lever that could beat 5 tok/s on this laptop.
* *More tokens per byte.* Speculative decoding already uses the fact that a
  verification forward costs the same DRAM as a decode forward; a real draft
  model (rather than n-gram lookahead) would raise acceptance from "repetitive
  text only" to most text, which is worth ~1.5x on everything else.

---

## 12. The compute core is C99

Everything numeric moved out of Rust and into `../c`, which is the reason the
elementwise and dot kernels no longer have a `wide`/intrinsic/scalar trio in the
crate. The split is the one ggml settled on, because it is the only one that
holds up when the kernel set grows:

* **The runtime is Rust**: GGUF parsing, tokenizer, sampler, paged KV cache,
  lookahead, the rayon fork-join pool, HTTP. That is where ownership, error
  handling and the borrow checker earn their keep, and none of it is in the
  measured hot path.
* **The compute is C99**: kernels take caller-owned buffers, allocate nothing,
  and never see a `Result`. Each is a flat `nx_*` function over plain pointers —
  `nx_quant_rows_i16(type, weights, row_bytes, xq, scale, cols, y, ...)` — which
  is what makes the same code callable from the engine, from the tile kernels
  that want to call each other, and from a standalone C test harness.
* **The structure is ggml's**: portable reference translation units (compiled
  with no ISA flags, runnable anywhere), AVX2 translation units marked
  `__attribute__((target("avx2,fma,f16c")))`, and exactly one dispatch layer
  (`nx_dispatch.c`) that asks CPUID at run time. Nothing above the dispatch layer
  knows which kernel ran.

The build is a single `cc::Build` in `build.rs` (`std("c99")`, `-O3`,
`-mtune=native`, `-fvisibility=hidden`). It deliberately does **not** pass
`-mavx2`: the requirement lives on the functions that need it, so a portable
translation unit cannot be quietly widened by a global flag, and the same file
compiles under `gcc` and `clang` without a per-file flag table. `c/Makefile` and
`c/CMakeLists.txt` do pass the flags (they build the core on its own), and both
produce byte-identical assembly.

Two things made this a port rather than a rewrite:

1. **Bit-exactness is the contract.** f16<->f32 is a literal transcription of the
   `half` crate's rounding, including NaN payloads and the subnormal `e = lz - 1`
   path, so `tests/model.rs`'s `greedy_next=128685` gate did not move. `c/tests/
   test_nx_core.c` checks every one of the 65 536 f16 patterns against an
   independent double-RNE model, then 200 000 random f32 values, then every
   vector kernel against its scalar reference: 393 264 checks, 0 failures.
2. **The knobs moved with the code.** `NEXUS_ROW_TILE`, `NEXUS_PAIR_ROW_TILE`,
   `NEXUS_PAIRS_TILE`, `NEXUS_PREFETCH` are read once in `nx_core.c`; Rust reads
   `NEXUS_I16_GEMV` and forwards the profile.

Three deliberate deviations, all documented in `c/README.md`:

* Const generics became macro instantiations (`NX_Q4_K_ROWS_I16(8)`), because a
  run-time tile count puts the accumulators on the stack: the multi-token `_many`
  kernels measured **+27 % instructions** that way, which is exactly the bug this
  port had to not introduce.
* `quant_pairs_i16` used to silently drop pairs past the 16th; the C version
  chunks them. No gate moved (the engine never asks for more).
* The AVX2 bf16 widening was broken in Rust (`cvtepi32_ps` instead of a bit cast,
  so bf16 `1.0` became ~1.065e9); C does the bit cast, matching its own scalar
  tail. The reference model has no bf16 tensors, so no gate could have caught it.

Measured on the reference laptop (i5-8350U, 8 threads, Q4_K_M 3B model, ctx 512,
16 alternating runs with the two binaries pinned to the same cores):

| | Rust kernels (baseline) | C99 core | new/old |
| --- | --- | --- | --- |
| Decode, 24 tokens (median) | 8.78 s | 9.03 s | 1.028x |
| Decode, 24 tokens (p10) | 7.94 s | 8.31 s | 1.047x |
| Prefill, ctx 512 (median) | 0.921 s | 0.845 s | 0.918x |
| Prefill, ctx 512 (p10) | 0.779 s | 0.703 s | 0.902x |
| Instructions, decode forward at ctx 512 (callgrind) | 6.45 G | 6.46 G | 1.001x |
| Instructions, 5-token prefill (callgrind) | 8.58 G | 8.29 G | 0.966x |

Prefill is ~8-10 % faster. Decode is ~3 % slower in wall clock while executing
*the same* instruction count on the same kernel — the rows-tiled int16 GEMV is
86 % of a decode forward and both versions retire 6.45 G versus 6.46 G
instructions at `ctx 512` (the attention phase, measured separately, is
identical to 0.1 %). So this is memory scheduling, not work: a `-march=native`
build of the same C code, `restrict`, `-mtune=native` and three loop-alignment
variants all land within the same ±3 %, and no variant changes the retired
instruction count. Recorded here rather than argued away, because a
regression a user can measure is a regression; the honest summary is that the
port costs ~3 % of one kernel on one laptop and buys ~10 % of prefill, plus a
kernel library that can be published, recompiled and tested without Rust.

Getting there took three fixes that have nothing to do with the kernels being
slower in C:

* `restrict` on the kernel pointers (`NX_RESTRICT`): without it the compiler must
  assume a store to `y` invalidates `src` and reloads through the pointers. Worth
  ~3 % — LLVM had the same fact for free from Rust's types, which is why the
  first C build came out behind.
* `-mtune=native`: scheduling only, worth 3-6 % on these row-tiled kernels.
* **The tail-tile bug the callgrind count exposed.** The first version chunked a
  token tile as 8+4+2+1, so a *five-token prompt* became 4+1 and streamed every
  weight matrix **twice**: one extra full pass over 1.9 GB. Instantiate the tile
  kernel for every width 1..8 and take exactly one tail tile
  (`while (nt - done > 8) ...; switch (nt - done)`) and the same measurement drops
  from 10.7 G to 8.29 G instructions. This is the kind of thing a wall-clock A/B
  shows as "prefill is 10 % slower" and a kernel microbench never sees, because
  the microbench always passes a full-width tile.
