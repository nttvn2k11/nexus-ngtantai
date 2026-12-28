# nx_core - NEXUS compute core (C99).  ggml-style: portable TUs plus ISA TUs.
#
#   make            build libnx_core.a
#   make check      build + run the standalone parity harness
#   make bench      run the harness with --bench (throughput report)
#   make portable   build without the AVX2 translation units (scalar only)
#   make clean
#
# The AVX2 translation units are compiled with -mavx2 -mfma -mf16c; nothing else
# is, and the dispatch in src/nx_dispatch.c only ever calls them after CPUID
# detection, so the library stays correct on a pre-AVX2 host.

CC      ?= cc
AR      ?= ar
CFLAGS  ?= -O3
CFLAGS  += -std=c99 -fPIC -Wall -Wextra -Wno-unused-parameter
CPPFLAGS += -Iinclude -Isrc
LDLIBS  += -lm

BUILD   ?= build
# Host arch unless overridden: cross-build with e.g.
#   make ARCH=aarch64 CC="clang --target=aarch64-linux-gnu --sysroot=..."
ARCH    ?= $(shell uname -m)
PORTABLE_SRC = src/nx_core.c src/nx_fp16.c src/nx_scalar.c src/nx_quant_generic.c src/nx_dispatch.c
AVX2_SRC     = src/nx_avx2_vec.c src/nx_avx2_quant.c
AVX2_FLAGS   = -mavx2 -mfma -mf16c
NEON_SRC     = src/nx_neon_vec.c src/nx_neon_quant.c
NEON_FLAGS   = -march=armv8-a

PORTABLE_OBJ = $(PORTABLE_SRC:src/%.c=$(BUILD)/%.o)
AVX2_OBJ     = $(AVX2_SRC:src/%.c=$(BUILD)/%.o)
NEON_OBJ     = $(NEON_SRC:src/%.c=$(BUILD)/%.o)

ifeq ($(ARCH),aarch64)
ISA_OBJ = $(NEON_OBJ)
else
ISA_OBJ = $(AVX2_OBJ)
endif
LIB          = $(BUILD)/libnx_core.a
LIB_PORTABLE = $(BUILD)/libnx_core_portable.a

.PHONY: all check bench portable clean

all: $(LIB)

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.c include/nx_core.h src/nx_internal.h | $(BUILD)
	$(CC) $(CFLAGS) $(CPPFLAGS) -c $< -o $@

# ISA-specific objects: the only place the vector flags appear.
$(BUILD)/nx_avx2_%.o: src/nx_avx2_%.c include/nx_core.h src/nx_internal.h | $(BUILD)
	$(CC) $(CFLAGS) $(AVX2_FLAGS) $(CPPFLAGS) -c $< -o $@

$(BUILD)/nx_neon_%.o: src/nx_neon_%.c include/nx_core.h src/nx_internal.h | $(BUILD)
	$(CC) $(CFLAGS) $(NEON_FLAGS) $(CPPFLAGS) -c $< -o $@

$(LIB): $(PORTABLE_OBJ) $(ISA_OBJ)
	$(AR) rcs $@ $^

# Scalar-only archive: same ABI, no AVX2 objects. Useful to prove the portable
# path links and passes on a host where the ISA TUs would never be called.
$(LIB_PORTABLE): $(PORTABLE_OBJ)
	$(AR) rcs $@ $^

portable: $(LIB_PORTABLE)

$(BUILD)/test_nx_core: tests/test_nx_core.c $(LIB) | $(BUILD)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< -o $@ -L$(BUILD) -lnx_core $(LDLIBS)

check: $(BUILD)/test_nx_core
	./$(BUILD)/test_nx_core

bench: $(BUILD)/test_nx_core
	./$(BUILD)/test_nx_core --bench

clean:
	rm -rf $(BUILD)
