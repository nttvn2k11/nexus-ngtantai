#!/usr/bin/env bash
set -uo pipefail

A=""; B=""; MODEL=""; TOKENS=8; CTX=512; RUNS=5; EXTRA="--lookahead 0"
for kv in "$@"; do
  case "$kv" in
    A=*) A="${kv#A=}" ;;
    B=*) B="${kv#B=}" ;;
    MODEL=*) MODEL="${kv#MODEL=}" ;;
    TOKENS=*) TOKENS="${kv#TOKENS=}" ;;
    CTX=*) CTX="${kv#CTX=}" ;;
    RUNS=*) RUNS="${kv#RUNS=}" ;;
    EXTRA=*) EXTRA="${kv#EXTRA=}" ;;
    *) echo "unknown arg: $kv" >&2; exit 2 ;;
  esac
done

if [[ -z "$A" || -z "$B" || -z "$MODEL" ]]; then
  echo "usage: $0 A=<bin> B=<bin> MODEL=<gguf> [TOKENS=n] [CTX=n] [RUNS=n] [EXTRA='...']" >&2
  exit 2
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

run_one() {
  local out
  out=$("$2" bench --model "$MODEL" --tokens "$TOKENS" --ctx "$CTX" $EXTRA 2>/dev/null)
  local dec pre fwd
  dec=$(sed -n 's/.*decode_s=\([0-9.]*\).*/\1/p' <<<"$out")
  pre=$(sed -n 's/.*prefill_s=\([0-9.]*\).*/\1/p' <<<"$out")
  fwd=$(sed -n 's/.*dispatches_per_token=\([0-9.]*\).*/\1/p' <<<"$out")
  echo "$dec $pre $fwd" >>"$tmp/$1"
}

for _ in $(seq "$RUNS"); do
  run_one A "$A"
  run_one B "$B"
done

report() {
  local label=$1
  awk -v label="$label" '
    { n++; d[n]=$1; p[n]=$2; f[n]=$3 }
    END {
      asort(d); asort(p);
      med = (n % 2) ? d[(n+1)/2] : (d[n/2] + d[n/2+1]) / 2;
      pmed = (n % 2) ? p[(n+1)/2] : (p[n/2] + p[n/2+1]) / 2;
      printf "%-6s n=%d  decode_s min=%.3f med=%.3f   prefill_s min=%.3f med=%.3f   dispatch/tok=%s\n",
        label, n, d[1], med, p[1], pmed, f[n];
    }' "$tmp/$label"
}

if ! awk 'BEGIN { asort(a) }' </dev/null >/dev/null 2>&1; then
  for label in A B; do
    dec=$(cut -d' ' -f1 "$tmp/$label" | sort -n | head -1)
    pre=$(cut -d' ' -f2 "$tmp/$label" | sort -n | head -1)
    fwd=$(tail -1 "$tmp/$label" | cut -d' ' -f3)
    printf '%-6s decode_s min=%.3f   prefill_s min=%.3f   dispatch/tok=%s\n' "$label" "$dec" "$pre" "$fwd"
  done
  exit 0
fi

report A
report B
