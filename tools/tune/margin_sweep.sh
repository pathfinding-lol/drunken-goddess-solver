#!/usr/bin/env bash
# Margin sweep on 32 seeds (seed 20000) for the gated reflux pick hybrid.
set -u
export PATH="$HOME/.cargo/bin:$PATH"
BIN=./target/release/reflux-solver.exe
OUT=benchmarks/diag/tune
mkdir -p "$OUT"
SEEDS=${SEEDS:-20000:32}
JOBS=${JOBS:-12}
for m in "$@"; do
  tag=${m/./p}
  log="$OUT/margin-$tag.log"
  echo "=== margin=$m $(date +%H:%M:%S) ==="
  REFLUX_MARGIN="$m" "$BIN" campaign --seeds "$SEEDS" --agent reflux --jobs "$JOBS" --verbose --json "$OUT/margin-$tag.json" > "$log" 2>&1
  grep -E "^SUMMARY" "$log"
done
echo "=== sweep done $(date +%H:%M:%S) ==="
