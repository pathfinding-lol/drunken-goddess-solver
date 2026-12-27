# policy_gen (gen3): batched soft-target labeler

`gen3` is a copy of `tools/policy/gen` (shard v2 writer, same flags and output files) with a
batched rollout labeler. The old `tools/policy/gen` stays untouched.

What is new:

- `--label-batch N` (default 32, clamp 1..256): label jobs of an episode are grouped in chunks of
  N rows and their rollout lanes (rows x cand_k x rollout_k) run in lockstep with one
  `CpuNet::infer_batch_actor_seq` call per lockstep round (dynamic lane pool: a finished lane is
  refilled at once, so one long rollout does not stall the chunk).
- `--label-mode batch|old` (default `batch`): `old` runs the original one-lane-at-a-time labeler
  (`infer_actor_one_tls`), kept in the same binary as the bit-exact reference.
- `GEN3_STATS=1` prints `jobs/lanes/lane_steps/infer_calls/loop_ms/infer_ms` to stderr.
- `meta.txt` has one new line `label_batch=N` and `label_mode=0|1` (data files are unchanged v2).

Build (the important part): the pure-Rust BLAS fallback in `vendor/pukey-blas` is ~20-25x faster
when the crate is compiled with `-C target-cpu=native` (AVX2/FMA). Without it one full-coverage
episode at cand-k 2 / rollout-k 1 costs hours; with it 45 CPU-s.

```bash
cd tools/policy/gen3 && RUSTFLAGS="-C target-cpu=native" cargo build --release
```

Binary: `tools/policy/gen3/target/release/policy_gen.exe`.

Full-coverage shard (100% of the decisions labeled, 90 episodes, 14 jobs, about 5 min wall):

```bash
REFLUX_OVERRIDDEN=actor tools/policy/gen3/target/release/policy_gen.exe \
  --seeds 40000:90 --out tools/policy/data/soft_c2 --jobs 14 \
  --label-every 1 --cand-k 2 --rollout-k 1 --clean-bonus 0.24
```

## Identity check (old labeler vs batched labeler, same binary, seed 40000:1)

| Check | Flags | Labeled rows | Files identical | Rows with a different soft block |
|---|---|---:|---|---:|
| 1 | `--label-every 7 --cand-k 2 --rollout-k 1` | 1,141 | obs, mask, act, w, round, lp, busts, phase, soft_n | 1 (0.09%) |
| 2 | `--label-every 11 --cand-k 3 --rollout-k 2` | 745 | same | 2 (0.27%) |
| 1b | as check 1 plus `--label-batch 1` | 1,141 | all 11 files, byte for byte | 0 |

The few differing rows are float rounding: the batched path runs the actor through the tiled
`infer_batch_actor_seq` GEMM, the old path through the scalar matvec; in a near-tie rollout step
the greedy action flips and `U` changes. With `--label-batch 1` (2 lanes per call) the two modes
are byte-identical, so the labeler logic itself is identical. Use `--label-mode old` when byte
identity with the v2 generator is required; it is only about 16% slower than `--label-mode batch`
once the crate is built with `-C target-cpu=native`.

## Speed (RTX-free, one core per episode, seed 40000:1)

| Run | Old binary `tools/policy/gen` (no native) | gen3 `--label-mode old` (native) | gen3 `--label-mode batch` (native) |
|---|---:|---:|---:|
| `--label-every 50 --cand-k 2 --rollout-k 1` (1 ep) | 55.7 s wall, 151 ms/label | - | 1.3 s wall, 5.3 ms/label |
| `--label-every 1 --cand-k 2 --rollout-k 1` (1 ep, 8,062 labels) | not run (about 3.4 CPU-h) | about 25 s label (est.) | 45.4 s wall, 5.5 ms/label, 0.057 ms per lane inference |
| `--label-every 1 --cand-k 3 --rollout-k 2` (1 ep) | - | about 1.7 min (est.) | about 1.75 min (est.) |

Note: the old binary `tools/policy/gen/target/release/policy_gen.exe` was built before
`REFLUX_OVERRIDDEN` existed and ignores that variable; gen3 honours it (default of the current
tree is `actor`). The `-C target-cpu=native` build also changes float rounding slightly: the same
seed gives 8,062 decisions with the native build vs 7,838 with the non-native one (clears 1,
zero_death 1 vs 0), i.e. the teacher/actor play can differ on near-ties. Rebuild gen3 before use
so it matches the current `src/` tree.
