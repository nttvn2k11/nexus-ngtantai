#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=x86-64-v3"
cargo build --release --offline "$@"
echo "[build-release] AVX2 (x86-64-v3) binary: target/release/nexus"