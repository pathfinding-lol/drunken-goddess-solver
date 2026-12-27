#!/usr/bin/env bash
# Final 64-seed benchmarks: pukey-policy (actor) and reflux (gated pick hybrid) on both columns.
set -u
export PATH="$HOME/.cargo/bin:$PATH"
BIN=./target/release/reflux-solver.exe
RAW=benchmarks/raw
JOBS=${JOBS:-8}
run() {
  local tag=$1 agent=$2 seeds=$3 out=$4
  echo "=== $tag agent=$agent seeds=$seeds $(date +%H:%M:%S) ==="
  "$BIN" campaign --seeds "$seeds" --agent "$agent" --jobs "$JOBS" --verbose --json "$RAW/$out.json" > "$RAW/$out.log" 2>&1
  grep -E "^SUMMARY" "$RAW/$out.log"
}
run actor-20000   pukey-policy 20000:64   pukey-policy-20000-64
run reflux-20000  reflux       20000:64   reflux-20000-64
run actor-9200000 pukey-policy 9200000:64 pukey-policy-9200000-64
run reflux-9200000 reflux      9200000:64 reflux-9200000-64
echo "=== final bench done $(date +%H:%M:%S) ==="
