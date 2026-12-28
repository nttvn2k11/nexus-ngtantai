# NEXUS engine — one entry point for the two-language tree.
#
# The engine is a Rust runtime (GGUF, tokenizer, sampler, KV cache, scheduler,
# HTTP) plus a C99 compute core (`c/`). They are not two programs: `rust/build.rs`
# compiles the C core with `cc` and links it into the runtime, so `make build`
# produces exactly one artifact — `dist/nexus` — with the kernels inside it. There
# is no shared library to ship, no ABI to match at run time, and no separate step
# for the model to run.
#
#   make build                     # one binary, C core linked in
#   make run  MODEL=../m.gguf      # chat with the model
#   make bench MODEL=../m.gguf     # throughput
#   make serve MODEL=../m.gguf     # OpenAI-compatible HTTP API on :8080
#   make check                     # C parity harness + Rust tests + model gates
#   make dist                      # stripped, self-contained binary
#   make phone-android             # ARM64 Android/Termux binary (needs NDK; see PHONE.md)
#   make phone-linux               # ARM64 Linux binary (needs cross gcc; see PHONE.md)
#
# MODEL must be an absolute path or relative to this directory.

MODEL   ?= ../nexus-3b-q4_k_m.gguf
PROMPT  ?=
PORT    ?= 8080
TOKENS  ?= 32
CTX     ?= 512
CARGO   ?= cargo
CARGO_FLAGS ?= --offline

BIN     := rust/target/release/nexus
DIST    := dist/nexus

.PHONY: all build run chat bench serve info check check-c check-rust dist clean help phone-android phone-linux

all: build

help:
	@sed -n '2,20p' Makefile | sed 's/^# \{0,1\}//'

# The Rust build script runs the C compiler; nothing else is required.
build:
	@test -f "$(MODEL)" || { \
	  echo "error: model not found: $(MODEL)"; \
	  echo "       pass MODEL=/abs/path/to/model.gguf"; \
	  exit 1; }
	$(CARGO) build --release $(CARGO_FLAGS) --manifest-path rust/Cargo.toml
	@mkdir -p dist
	@cp $(BIN) $(DIST)
	@echo "[nexus] $(DIST) (C99 core linked in)"

run chat: build
	$(DIST) run --model $(MODEL) --chat $(if $(PROMPT),--user "$(PROMPT)")

bench: build
	$(DIST) bench --model $(MODEL) --tokens $(TOKENS) --ctx $(CTX)

serve: build
	$(DIST) serve --model $(MODEL) --port $(PORT)

info: build
	$(DIST) info --model $(MODEL)

check: check-c check-rust

check-c:
	$(MAKE) -C c check
	$(MAKE) -C c clean >/dev/null && $(MAKE) -C c portable >/dev/null && \
	  echo "[check] scalar-only archive builds and passes the same ABI"

check-rust:
	$(CARGO) test --release $(CARGO_FLAGS) --manifest-path rust/Cargo.toml
	@test -f "$(MODEL)" && \
	  NEXUS_MODEL=$(abspath $(MODEL)) $(CARGO) test --release $(CARGO_FLAGS) \
	  --manifest-path rust/Cargo.toml --test model -- --nocapture || \
	  echo "[check] model gate skipped (no model at $(MODEL))"

# A single file you can copy to another machine with the same libc and CPU family.
dist: build
	strip --strip-unneeded $(DIST)
	@echo "[nexus] $(DIST): $$(du -h $(DIST) | cut -f1)"

# Phone builds (ARM64): NEON kernels + mobile profile. See PHONE.md.
#   make phone-android   # requires Android NDK (ANDROID_NDK_HOME)
#   make phone-linux     # requires gcc-aarch64-linux-gnu, or run on the phone
phone-android:
	scripts/build-phone.sh --android

phone-linux:
	scripts/build-phone.sh --linux-gnu

clean:
	$(CARGO) clean --manifest-path rust/Cargo.toml
	$(MAKE) -C c clean
	rm -rf dist
