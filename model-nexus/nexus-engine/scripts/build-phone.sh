#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=""
for arg in "$@"; do
  case "$arg" in
    --android) MODE=android ;;
    --linux-gnu) MODE=linux-gnu ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

HOST_ARCH="$(uname -m)"
NATIVE=0
if [ "$HOST_ARCH" = "aarch64" ]; then
  NATIVE=1
fi

find_ndk() {
  if [ -n "${ANDROID_NDK_HOME:-}" ] && [ -d "$ANDROID_NDK_HOME" ]; then
    echo "$ANDROID_NDK_HOME"; return 0
  fi
  local root="${ANDROID_HOME:-$HOME/Android/Sdk}"
  local latest=""
  local d
  for d in "$root"/ndk/*; do
    [ -d "$d" ] && latest="$d"
  done
  [ -n "$latest" ] && echo "$latest"
}

# Builds need the crates on a fresh phone; opt into --offline only when the
# dependencies are already cached (or vendored) and there is no network.
CARGO=(cargo build --release --locked)
if [ "${NEXUS_OFFLINE:-0}" = "1" ]; then
  CARGO+=(--offline)
fi

if [ -z "$MODE" ]; then
  if [ "$NATIVE" = "1" ]; then
    MODE=linux-gnu
  elif [ -n "$(find_ndk)" ]; then
    MODE=android
  elif command -v aarch64-linux-gnu-gcc >/dev/null 2>&1; then
    MODE=linux-gnu
  else
    echo "error: no phone build path found." >&2
    echo "  on a PC: install the Android NDK (for --android) or gcc-aarch64-linux-gnu (for --linux-gnu)" >&2
    echo "  on the phone: install Termux + rust and run this script there" >&2
    exit 1
  fi
fi

if [ "$NATIVE" = "1" ]; then
  echo "[phone] native aarch64 build (Termux/phone-local)"
  if [ "$MODE" != "linux-gnu" ]; then
    echo "[phone] note: native aarch64 build; ignoring --$MODE" >&2
  fi
  "${CARGO[@]}" --manifest-path rust/Cargo.toml
  BIN=rust/target/release/nexus
  OUT=dist/nexus-phone-android
  STRIP_BIN=strip
else
  case "$MODE" in
    android)
      NDK="$(find_ndk)"
      if [ -z "$NDK" ]; then
        echo "error: Android NDK not found (set ANDROID_NDK_HOME or install under \$ANDROID_HOME/ndk)" >&2
        exit 1
      fi
      API="${ANDROID_API:-26}"
      TC="$NDK/toolchains/llvm/prebuilt"
      case "$(uname -s)" in
        Linux)  TC="$TC/linux-x86_64" ;;
        Darwin) TC="$TC/darwin-x86_64" ;;
        *) echo "error: unsupported build host $(uname -s)" >&2; exit 1 ;;
      esac
      CCBIN="$TC/bin/aarch64-linux-android${API}-clang"
      if [ ! -x "$CCBIN" ]; then
        echo "error: $CCBIN not found (API $API; try ANDROID_API=21)" >&2
        exit 1
      fi
      export CC_aarch64_linux_android="$CCBIN"
      export AR_aarch64_linux_android="$TC/bin/llvm-ar"
      export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CCBIN"
      rustup target add aarch64-linux-android >/dev/null 2>&1 || true
      echo "[phone] android build (NDK: $NDK, API: $API)"
      "${CARGO[@]}" --target aarch64-linux-android --manifest-path rust/Cargo.toml
      BIN=rust/target/aarch64-linux-android/release/nexus
      STRIP_BIN="$TC/bin/llvm-strip"
      OUT=dist/nexus-phone-android
      ;;
    linux-gnu)
      if ! command -v aarch64-linux-gnu-gcc >/dev/null 2>&1; then
        echo "error: aarch64-linux-gnu-gcc not found (apt install gcc-aarch64-linux-gnu)" >&2
        exit 1
      fi
      export CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc
      export AR_aarch64_unknown_linux_gnu=aarch64-linux-gnu-ar
      export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
      rustup target add aarch64-unknown-linux-gnu >/dev/null 2>&1 || true
      echo "[phone] aarch64-linux-gnu build (glibc; for Termux use the native build above)"
      "${CARGO[@]}" --target aarch64-unknown-linux-gnu --manifest-path rust/Cargo.toml
      BIN=rust/target/aarch64-unknown-linux-gnu/release/nexus
      STRIP_BIN=aarch64-linux-gnu-strip
      OUT=dist/nexus-phone-linux-gnu
      ;;
  esac
fi

mkdir -p dist
cp "$BIN" "$OUT"
if [ "${STRIP:-1}" != "0" ]; then
  if [ -n "${STRIP_BIN:-}" ] && command -v "$STRIP_BIN" >/dev/null 2>&1; then
    "$STRIP_BIN" --strip-unneeded "$OUT" || true
  fi
fi
echo "[phone] $OUT ($(du -h "$OUT" | cut -f1)):"
file "$OUT" || true
if ! file "$OUT" | grep -q aarch64; then
  echo "[phone] warning: $OUT is not an aarch64 binary" >&2
fi
echo "[phone] copy it and the .gguf to the phone, then see PHONE.md"
