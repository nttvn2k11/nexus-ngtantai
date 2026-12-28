# nexus-engine

Native CPU inference engine for GGUF models — two languages, **one binary**.

The compute is C99 (`c/`), laid out the way ggml is: portable reference kernels,
AVX2 kernels (x86) and NEON kernels (ARM64 phones), and a single dispatch layer
that selects them at run time (CPUID on x86; NEON is baseline on aarch64). The
runtime is Rust (`rust/`): GGUF parsing, byte-level BPE tokenizer, sampler, paged
KV cache, lossless n-gram lookahead, rayon fork-join scheduling, CLI, and an
OpenAI-compatible HTTP server. `rust/build.rs` compiles the C core with `cc` and
links it in, so there is nothing to ship twice: no shared library, no bindgen, no
version to match.

## Build and run

```bash
make build                                  # one artifact: dist/nexus
make run   PROMPT="Thủ đô của Việt Nam là"  # chat
make bench                                  # prefill / decode throughput
make serve PORT=8080                        # OpenAI-compatible API
make check                                  # C parity harness + Rust tests + model gates
make dist                                   # stripped, self-contained binary
make phone-android                          # ARM64 Android/Termux binary (needs NDK)
make phone-linux                            # ARM64 Linux binary (needs cross gcc)
```

On a phone, use the ARM64 build and the automatic mobile profile (context
tiered by RAM, big-core threads only, cool thermal default, no weight
prefault). See **[PHONE.md](PHONE.md)**.

`MODEL` defaults to `../nexus-3b-q4_k_m.gguf`; override it with
`make bench MODEL=/abs/path/model.gguf`. Only a C99 compiler and a Rust
toolchain are required (`cargo build --release` alone also works, from `rust/`).

## What "one binary" means here

```
$ file dist/nexus
ELF 64-bit LSB pie executable, x86-64 ... dynamically linked
$ nm dist/nexus | grep -c ' nx_'          # kernels and dispatch, inside the file
126
$ ldd dist/nexus | grep -i nx             # nothing: no libnx_core
$ ./dist/nexus bench --model model.gguf
prefill_s=0.888 prefill_tok_s=5.63 decode_s=12.19 decode_tok_s=2.54
```

The kernels dispatch themselves: the same `dist/nexus` runs the AVX2 kernels on
this host and the portable scalar kernels on a pre-AVX2 CPU.

## Layout

```
c/       C99 compute core: kernels, block layouts, CPUID dispatch, tests
rust/    runtime: GGUF, tokenizer, sampler, KV cache, scheduler, CLI, HTTP
Makefile one entry point for both
```

## Verification

| Gate | Result |
| --- | --- |
| `make -C c check` | 395 766 checks, 0 failures (incl. all 65 536 f16 patterns) |
| `ctest` (CMake build) | 1/1 passed |
| `cargo test --release` | 24/24 passed |
| model gate | `greedy_next=128685`, tokenizer ids exact (both reference models) |
| lookahead gate | lossless: 64 = 64 tokens, 56/56 proposals accepted |

Performance on the reference laptop (i5-8350U, 8 threads, 3B Q4_K_M, ctx 512,
16 alternating runs), C99 core versus the Rust kernels it replaced: prefill
**0.918x** (faster), decode 1.028x, and the same retired-instruction count on the
decode kernel (6.45 G vs 6.46 G by callgrind). Details and the three fixes behind
those numbers are in [`rust/README.md`](rust/README.md) §12; the kernel library,
its ABI and its parity policy are in [`c/README.md`](c/README.md).
