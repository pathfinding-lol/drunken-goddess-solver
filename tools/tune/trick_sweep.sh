#!/usr/bin/env bash
# Margin sweep for the exact trick-scope search agent (`reflux-trick`) on 32 seeds.
# Usage: trick_sweep.sh <seeds> <margin> [margin ...]
set -u
export PATH="$HOME/.cargo/bin:$PATH"
BIN=./target/release/reflux-solver.exe
OUT=benchmarks/diag/tune
mkdir -p "$OUT"
SEEDS=${1:-20000:32}
shift || true
JOBS=${JOBS:-12}
PREFIX=${PREFIX:-trick}
for m in "$@"; do
  tag=${m/./p}
  log="$OUT/$PREFIX-margin-$tag.log"
  echo "=== $PREFIX margin=$m seeds=$SEEDS $(date +%H:%M:%S) ==="
  REFLUX_MARGIN="$m" "$BIN" campaign --seeds "$SEEDS" --agent reflux-trick --jobs "$JOBS" --verbose --json "$OUT/$PREFIX-margin-$tag.json" > "$log" 2>&1
  grep -E "^SUMMARY" "$log"
done
echo "=== $PREFIX sweep done $(date +%H:%M:%S) ==="
