# nx_core — NEXUS compute core (C99)

Every multiply-accumulate in the engine happens here. The Rust crate owns
orchestration — GGUF parsing, the tokenizer, the sampler, KV/page scheduling,
the HTTP server — and reaches the arithmetic through one flat C ABI.

This is the same split ggml makes, for the same reason: a quantised matmul is a
memory-streaming loop whose performance is decided by instruction selection,
register pressure and the loads in flight, all of which are properties of a
translation unit, not of a scheduler. Keeping that in C99 means the kernels can
be compiled with the ISA flags they need, dropped into any other host program,
and checked by a plain `make check` that has no Rust in the loop.

```
c/
  include/nx_core.h        the public ABI + the GGUF block layouts
  src/nx_internal.h        the contract between dispatch and ISA kernels
  src/nx_core.c            lifetime, CPUID, NEXUS_* knobs, type properties
  src/nx_fp16.c            IEEE-754 fp16/bf16 conversion (bit-exactness critical)
  src/nx_scalar.c          portable reference: every kernel, plainly written
  src/nx_quant_generic.c   block dequant + dequant-then-dot fallback path
  src/nx_dispatch.c        the public entry points: one branch, then a kernel
  src/nx_avx2_vec.c        AVX2/FMA/F16C vectors, softmax/SwiGLU/SiLU/RoPE
  src/nx_avx2_quant.c      AVX2 quantised dots, int16 tiles, paired prefill tile
  tests/test_nx_core.c     standalone parity + throughput harness
  Makefile, CMakeLists.txt
```

## Layering

Three layers, and nothing skips one:

1. **Kernels** (`nx_avx2_*.c`, `nx_scalar.c`) are plain functions. They never
   branch on the CPU, never allocate, and keep no mutable state, so they can be
   called from any thread of a rayon pool reentrantly.
2. **Dispatch** (`nx_dispatch.c`) is the only place that chooses between an ISA
   kernel and the scalar reference. One predictable branch on a value in a hot
   cache line, and the capability predicates (`nx_has_quant_kernel`,
   `nx_has_quant_multi_kernel`, `nx_pairs_kernel_ok`) live next to it so the
   driver cannot ask for a path the dispatch will not take.
3. **Configuration** (`nx_core.c`) resolves CPUID once (`pthread_once`) and
   reads the `NEXUS_*` knobs — row tiles, prefetch distance, the paired prefill
   tile. Those are kernel-scheduling decisions, so they belong to the kernel
   library rather than to the Rust driver.

Block layouts are declared in the public header next to the kernels that read
them, and `nx_quant_generic.c` `_Static_assert`s their sizes, so a packing
mistake is a build error instead of a slow, silent misread.

## Build

```
make -C c -j            # build/libnx_core.a
make -C c check         # standalone parity harness (no Rust, no GGUF needed)
make -C c bench         # same harness with --bench (GB/s and GMAC/s)
make -C c portable      # scalar-only archive, same ABI
cmake -S c -B c/build -DCMAKE_BUILD_TYPE=Release && cmake --build c/build
```

The Rust build (`rust/build.rs`) compiles all seven translation units through one
`cc::Build` — portable units with no ISA flags, because the two AVX2 units mark
the functions that need the ISA themselves with
`__attribute__((target("avx2,fma,f16c")))`. That attribute (rather than
`#pragma GCC target`, which clang ignores) is what lets one build script produce
both halves without a per-file flag table and without splitting the archive: a
plain `cc -O3` build still emits the wide kernels (verified byte-identical to a
`-mavx2` build), and `nx_dispatch.c` refuses to call them unless CPUID reports
AVX2+FMA+F16C. On a non-x86 target the ISA units are excluded and the scalar path
serves every call.

Two flags are worth their own line because both are worth 3-6 % of the engine on
the reference laptop, and neither is a correctness change:

* `-mtune=native` — scheduling only, never new ISA. The row-tiled int16 kernels
  keep ~24 accumulators live, and the tuned scheduling/GOT decisions measurably
  beat the generic model on them.
* `restrict` (`NX_RESTRICT` in `nx_internal.h`) — the weight stream, the
  activation row and the output row come from different buffers, so a kernel is
  allowed to say so. Without it the compiler must assume a store to `y` may
  invalidate `src`, and it reloads through the pointers; LLVM gets the same
  information from Rust's type information for free, which is why the C port is
  only at parity without it.

## Parity policy

The reference behaviour is the Rust engine that this replaces, and the contract
is its test suite: the greedy-token gate, the tokenizer digests and the
lookahead-losslessness gate. So the port is literal — same intrinsic sequence,
same accumulator banks, same combine order, same tails — and every deliberate
difference is written down:

* **`const G`/`const R`/`const P`/`const NT` → macro instantiations behind a
  `switch`.** The Rust generics became `NX_*(8)`-style macros instantiated at
  every width they are called with (`G` 1..8, `R` 4 and 8, `P` 1..16, `NT` 1..8),
  so the accumulators stay in registers exactly where the generics put them.
  Instantiate the *whole* range, not a 8/4/2/1 cascade: a five-token prompt
  chunked as 4+1 streams every weight matrix twice, which callgrind shows as
  10.7 G instructions instead of 8.3 G for the same forward. Take whole tiles and
  exactly one tail tile, never more.
* **`n_pairs > 16` is now correct.** The Rust wrapper clamped larger pair counts
  onto the 16-pair kernel, silently dropping pairs; the C version chunks. For
  `n_pairs <= 16` the behaviour is identical.
* **bf16 widening is fixed.** The Rust AVX2 path widened bf16 with
  `_mm256_cvtepi32_ps(_mm256_slli_epi32(...))` — an integer→float *numeric*
  conversion of the shifted bit pattern, so bf16 `1.0` became `1.065e9` and the
  AVX2 kernels disagreed with their own scalar tails. `nx_bf16_ps8` reinterprets
  the bits (`_mm256_castsi256_ps`), which is what bf16 means and what the scalar
  tails and the dequant path already did. The reference model has no bf16
  tensors, so no measured gate moved.

`tests/test_nx_core.c` pins the rest: the fp16 converter against an independent
double-precision RNE model over every half value and 200 000 random f32
patterns, the AVX2 vector kernels against the scalar definitions, the fused
quantised kernels against dequantise-then-dot, the int16 path against the float
path, and the row-tiled / paired kernels against their one-row forms — 393 264
checks on the reference host, including multi-token tiles and tails, because a
tile kernel that silently computes half the rows is fast and wrong.
