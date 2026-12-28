#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-}"
TOKENS="${TOKENS:-20}"
CTX="${CTX:-512}"
RUNS="${RUNS:-3}"
THREADS="${THREADS:-8}"
BUF_MIB="${BUF_MIB:-512}"
NEXUS="${NEXUS:-target/release/nexus}"

if [[ -z "$MODEL" ]]; then
  echo "usage: MODEL=<gguf> [TOKENS=n] [CTX=n] [RUNS=n] [THREADS=n] [BUF_MIB=n] $0" >&2
  exit 2
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

echo "== nexus bench (n=$RUNS, tokens=$TOKENS ctx=$CTX) =="
: >"$tmp/dec"
: >"$tmp/pre"
for i in $(seq "$RUNS"); do
  out=$("$NEXUS" bench --model "$MODEL" --tokens "$TOKENS" --ctx "$CTX" 2>/dev/null)
  sed -n 's/.* decode_tok_s=\([0-9.]*\).*/\1/p' <<<"$out" >>"$tmp/dec"
  sed -n 's/.* prefill_tok_s=\([0-9.]*\).*/\1/p' <<<"$out" >>"$tmp/pre"
done

median() { sort -n "$1" | awk '{a[NR]=$1} END { if (NR==0) {print 0; exit} if (NR%2) print a[(NR+1)/2]; else printf "%.4f\n", (a[NR/2]+a[NR/2+1])/2 }'; }

dec_med=$(median "$tmp/dec")
pre_med=$(median "$tmp/pre")
echo "decode_tok_s median = $dec_med"
echo "prefill_tok_s median = $pre_med"

echo
echo "== roofline (threads=$THREADS, buf=${BUF_MIB}MiB) =="
cargo run --release --offline --quiet --example bench_bw -- "$THREADS" "$BUF_MIB"
echo
echo "== GEMV (threads=$THREADS, ${BUF_MIB}MiB) =="
cargo run --release --offline --quiet --example bench_gemv -- "$THREADS" "$BUF_MIB"