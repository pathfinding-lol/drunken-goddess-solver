#!/usr/bin/env bash
# Budget sweep for the `reflux-search` agent (exact trick+pick search, per-episode budget in ms).
# Usage: search_sweep.sh <budget_ms> [budget_ms ...]
# Env: SEEDS (default 20000:32), JOBS (default 10), PREFIX (default search), REFLUX_MARGIN,
#      REFLUX_CARD_BONUS.
set -u
export PATH="$HOME/.cargo/bin:$PATH"
BIN=./target/release/reflux-solver.exe
OUT=benchmarks/diag/tune
mkdir -p "$OUT"
SEEDS=${SEEDS:-20000:32}
JOBS=${JOBS:-10}
PREFIX=${PREFIX:-search}
for b in "$@"; do
  log="$OUT/$PREFIX-b$b.log"
  echo "=== $PREFIX budget=${b}ms seeds=$SEEDS $(date +%H:%M:%S) ==="
  REFLUX_BUDGET_MS="$b" "$BIN" campaign --seeds "$SEEDS" --agent reflux-search --jobs "$JOBS" --verbose --json "$OUT/$PREFIX-b$b.json" > "$log" 2>&1
  grep -E "^SUMMARY" "$log"
done
echo "=== $PREFIX sweep done $(date +%H:%M:%S) ==="
