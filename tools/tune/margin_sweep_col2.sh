#!/usr/bin/env bash
# Margin sweep on the second 32-seed column (seed 9200000) for the gated reflux pick hybrid.
set -u
export PATH="$HOME/.cargo/bin:$PATH"
BIN=./target/release/reflux-solver.exe
OUT=benchmarks/diag/tune
mkdir -p "$OUT"
SEEDS=${SEEDS:-9200000:32}
JOBS=${JOBS:-12}
for m in "$@"; do
  tag=${m/./p}
  log="$OUT/c2-margin-$tag.log"
  echo "=== col2 margin=$m $(date +%H:%M:%S) ==="
  REFLUX_MARGIN="$m" "$BIN" campaign --seeds "$SEEDS" --agent reflux --jobs "$JOBS" --verbose --json "$OUT/c2-margin-$tag.json" > "$log" 2>&1
  grep -E "^SUMMARY" "$log"
done
echo "=== col2 sweep done $(date +%H:%M:%S) ==="
