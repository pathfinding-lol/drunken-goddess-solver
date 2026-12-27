# Policy training: fine-tuning the pukey v9 actor on our fast simulator

> **Development notes (status dated 2026-12-24).** The current benchmark result is in
> [`BENCHMARKS.md`](BENCHMARKS.md) (final paired proof, 2026-12-26). Paths named here under
> `reference/pukey-ai/`, `tools/policy/data/` and `tools/policy/runs/` are local working files;
> they are **not included in this repository**.

The search side is at parity: the `reflux` hybrid (gated exact turn solver + `cards` leaf)
clears 469/512 paired episodes against 468/512 for the `pukey-policy` actor, a tie
([`BENCHMARKS.md`](BENCHMARKS.md)). The macro-phase critic lookahead (experiment #3) did not
win either. The remaining lever is the actor policy itself: the weights of the pukey v9
student net, which `reflux` also uses for every decision the solver does not override.

This document describes the path: fine-tune the v9 actor on our fast CPU simulator, with the
RTX 4070 for the optimizer, imitate the hybrid's exact-plus-critic decisions where they
differ from the actor, plain self-play otherwise, and judge every checkpoint with the same
paired 256-seed protocol used for every other claim.

Status (2026-12-24): the pipeline runs end to end on a tiny smoke shard. No real training run
has been made yet, so **there is no policy result to claim**. Parity stands until a paired run
says otherwise.

## 1. Model facts

`reference/pukey-ai/release-v9/model.pukey` (6,163,888 bytes, format `PUKEYWT1`, documented in
[`tools/policy/PUKEY_FORMAT.md`](../tools/policy/PUKEY_FORMAT.md)):

| Item | Value |
|---|---|
| Tensors | 103 (1,540,861 parameters) |
| Actor path | 56 tensors, 758,128 parameters (`actor.trunk` + 9 actor heads) |
| Critic path | 47 tensors, 782,733 parameters (`critic.trunk` + 4 heads + `bin_centers`) |
| Observation | 398 floats = global 182 + 3 slot tokens × 24 + 3 offer tokens × 48 |
| Action space | 48 actions |
| Architecture | token encoders (64) → one 4-head self-attention block over the active tokens → pooled 502 → `in_proj` 256 → two 4-expert MoE blocks → `final_ln` → 9 heads mapped to 48 action log-probs |

Only the actor tensors are trained. `critic.trunk` and the critic heads are copied unchanged
into every checkpoint (`pukey_io.replace_actor`), so a checkpoint is a complete, valid
`.pukey` file that loads with `--model` for every agent.

## 2. Data pipeline

`tools/policy/gen` (crate `policy_gen`, standalone workspace; depends on the root crate
`reflux-solver` and the vendored simulator) plays seeds on `vendor/pukey-sim` and records
every decision where the legal mask has at least 2 actions.

- **Teacher:** the default `reflux` agent = pukey v9 actor + gated exact solver hybrid
  (`cards` leaf, margin 0.01, macro lookahead off, solver fixes of experiment #4 included).
  The solver covers `SelectGlass` picks, trick phases and the rest-of-run value; the actor
  plays everything else.
- **Target:** the teacher's chosen action. Where the teacher agrees with the plain
  `pukey-policy` greedy action this is plain self-play; where the solver+citic overrides the
  actor (the decision is "clearly better" by the leaf's gate) the row gets weight
  `--override-weight` (default 2.0).
- **Format (shard v1, little-endian):** `obs.f16` N×398 half floats (the obs vector the actor
  consumes), `mask.u64` N legal-action bitmasks, `act.u8` N target actions, `w.f32` N weights,
  `meta.txt` key=value counters. Details in
  [`tools/policy/gen/README.md`](../tools/policy/gen/README.md).
- **Measured rates** (4 cores busy with a campaign run, so upper bounds on cost):

| Shard | Seeds | Decisions | Overrides | MB | s | Decisions/s |
|---|---|---:|---:|---:|---:|---:|
| `tools/policy/data/smoke` | 20000:2 | 15,570 | 93 (0.6%) | 12.0 | 34.5 | 451 |
| `tools/policy/data/smoke4` | 20000:4 | 30,851 | 204 (0.7%) | 23.8 | 37.5 | 823 |

About 7,700 decisions and 46 overrides per episode; one episode costs ~30 CPU-s (dominated by
the teacher's solver). A row costs ~780 bytes on disk.

**Override rows are rare**: 0.6–0.7% of rows. At weight 2.0 they get about 1.3% of the
gradient. The trainer supports weight scaling and oversampling; the first real run should use
`--override-weight 4` or direct oversampling of override rows (2–5×) so the solver signal is
not drowned by self-play rows that mostly repeat what the actor already does.

## 3. Trainer design

- `tools/policy/pukey_io.py`: numpy reader/writer for `.pukey` (load → save is byte-identical
  to the original file; checksum FNV-1a 64), `replace_actor`, and `forward_actor`, a numpy
  port of the Rust CPU actor path (max abs difference 2.4e-6 on legal log-probs over 6
  golden states, greedy action 6/6).
- `tools/policy/policy_model.py`: PyTorch `ActorNet` that reimplements the same forward pass
  (encoders, masked self-attention, pooling, MoE trunk, 9 heads, action log-prob assembly).
  Its logits are checked against `pukey_io.forward_actor` on real shard rows before training.
- `tools/policy/train_policy.py`: loads the base checkpoint and the shards, trains on
  `cuda` (RTX 4070, float32) with AdamW, and saves a new `.pukey` with `replace_actor`
  (only `actor.*` tensors change).
  Loss = weighted masked cross-entropy to the shard target action (`w` per row, `−1e9`
  masked illegal actions) + `--anchor-kl` × KL(base actor ‖ model) over the legal actions of
  the same rows. The anchor term keeps the new policy close to the base where the data has
  no signal (most rows) and limits drift on a small shard set.
  CLI: `--data <shard dirs...> --init model.pukey --out models/policy_<tag>.pukey --steps N
  --batch 512 --lr 1e-4 --anchor-kl 0.05 --seed 0 --holdout-frac 0.05 --report runs/<tag>.json`.
  Checkpoints go to `models/policy_<tag>.pukey` and stay in the project folder.

## 4. Evaluation protocol

`tools/policy/eval_harness.py --ckpt <path.pukey> --tag <name> [--n 256] [--jobs 15]` runs the
checkpoint through `reflux-solver campaign --agent pukey-policy --model <ckpt>` with
`--seeds 20000:<n>` and `--seeds 9200000:<n>` and pairs the episodes by seed against the
committed baseline `benchmarks/raw/pukey-policy-<col>-256.json` with the exact two-sided
McNemar test (`tools/tune/paired_detail.py`). It prints and saves (in `tools/policy/runs/`)
clears, zero-death, only-base / only-candidate counts and `p` per column and pooled.

Rules (same as every earlier phase):

- A candidate is accepted only if it **beats base on both columns**. A row that wins one
  column and loses the other is rejected.
- Iteration screening: 64 seeds per column (`--n 64`). Promotion: 256 seeds per column
  (`--n 256`). Only a 256-seed paired win changes a default.
- Base for acceptance is `pukey-policy` itself (same binary, `--model` default). If a
  checkpoint passes, it is compared against the `reflux` hybrid (469/512) next.
- The harness reuses an output JSON that already has the right episode count (no rerun).

## 5. GPU environment

| Item | Value |
|---|---|
| Venv | `tools/policy/.venv` (Python 3.12.10, Windows x86_64, ~3.1 GB) |
| PyTorch | `2.14.1+cu130` (wheel index `https://download.pytorch.org/whl/cu130`), NumPy 2.5.5 |
| GPU | NVIDIA GeForce RTX 4070, 12282 MiB total (~11 GB free) |

Benchmark of a plain policy MLP (398 → 256 → 128 → 48, SiLU, float32, AdamW + masked
cross-entropy, 100 steps; `tools/policy/bench_gpu.py`):

| Batch | ms/step | Samples/s |
|---:|---:|---:|
| 256 | 1.12 | 229,040 |
| 1024 | 1.09 | 942,734 |
| 4096 | 1.13 | 3,617,387 |

Forward only: 0.092 ms at batch 1, 0.195 ms at batch 4096 (20.96M samples/s). The GPU is not
the limit: the CPU simulator that makes the data is. Full details in
[`tools/policy/gpu_env.md`](../tools/policy/gpu_env.md).

## 6. Smoke run (end-to-end check)

All runs on 2026-12-24 with the venv above (torch 2.14.1+cu130, RTX 4070) while a 12-job campaign
was running on the CPU.

**Trainer** (`tools/policy/runs/smoke_report.json`): shard `smoke4` (30,851 rows; 29,308 train,
1,543 holdout; 204 override rows, 14 in the holdout), init = base `model.pukey`, 80 steps ×
batch 512 (40,960 samples, ~1.4 epochs), lr 1e-4, anchor KL 0.05, AdamW, float32 on `cuda`.

| Measure | Base (before) | After 80 steps |
|---|---:|---:|
| Holdout CE to target | 0.4208 | 0.3538 |
| Holdout weighted CE (weight 2 on overrides) | 0.4504 | 0.3773 |
| Holdout top-1 = target | 0.979 | 0.940 |
| Holdout top-1 = base greedy action | 1.000 | 0.957 |
| Holdout override rows correct (of 14) | 0/14 | 2/14 |

Training loop: 2.27 s for 80 steps (28 ms/step, **18,041 samples/s**), 5.2 s total including
startup and data loading, peak GPU memory 75 MB, 758,128 actor parameters. The checkpoint
`models/policy_smoke.pukey` is a valid 6,163,888-byte `.pukey` file: 56 actor tensors
replaced, critic tensors and header equal to the base; reload check log-prob max diff 3.8e-6,
greedy action agrees on 16/16 rows. The smoke checkpoint is deliberately under-trained: top-1
agreement falls because the model moves probability mass toward the override targets. It is a
pipeline check, not a policy result.

**Eval harness** (`tools/policy/runs/copycheck.out`, `smoke.out`; 16 seeds per column, jobs 6):

| Checkpoint | Column | n | Clears base | Clears ckpt | Only base / only ckpt | McNemar p | Zero-death base / ckpt | p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| copy of base `model.pukey` | 20000 | 16 | 13 | 13 | 0 / 0 | 1.000 | 12 / 12 | 1.000 |
| copy of base `model.pukey` | 9200000 | 16 | 15 | 15 | 0 / 0 | 1.000 | 11 / 11 | 1.000 |
| `policy_smoke.pukey` | 20000 | 16 | 13 | 15 | 1 / 3 | 0.625 | 12 / 10 | 0.727 |
| `policy_smoke.pukey` | 9200000 | 16 | 15 | 15 | 1 / 1 | 1.000 | 11 / 11 | 1.000 |
| `policy_smoke.pukey` | pooled | 32 | 28 | 30 | 2 / 4 | 0.688 | 23 / 21 | 0.804 |

The byte-identical copy of the base weights reproduces the baseline on every seed (0
discordant episodes): the `--model` path and the pairing are exact. The smoke checkpoint plays
different actions and clears 30 vs 28 of 32: 16 seeds have no power, so this is not a result.
Nothing here is promoted; parity with `pukey-policy` stands. (2026-12-24 morning: a real
soft-target fine-tune `models/policy_s11.pukey` with `REFLUX_ROLLOUT=nearbust` was promoted at
07:52 on the tuning ranges and reverted at 09:22 after the fresh-seed check; see the sixth-phase
section of [`BENCHMARKS.md`](BENCHMARKS.md). The default actor is the v9-student weights again.)

## 7. Timing estimate for a real run

| Step | Estimate | Basis |
|---|---|---|
| Data: 1M decisions (~130 episodes) | ~5–7 min at 12–16 jobs | 30 CPU-s/episode, 7,700 decisions/episode; 823 decisions/s at 4 jobs |
| Data: 5M decisions (~650 episodes) | ~25–35 min at 12–16 jobs | linear |
| Disk for 1M rows | ~0.8 GB (5M rows ~3.9 GB) | 780 bytes/row; 170 GB free |
| Training, 1 epoch over 1M rows (batch 512) | ~55 s | 18,041 samples/s measured on the real actor net (28 ms/step); the benchmark MLP is much faster (3.6M samples/s at batch 4096), so the Python-level actor forward is the cost |
| Training, 1 epoch over 1M rows (batch 4096, if it scales) | ~10–55 s | not measured yet; larger batches should raise samples/s |
| Eval, 256 seeds one column, actor | ~6 min at 15 jobs | 21–22 CPU-s/episode; baseline runs: 693 s and 680 s at 8 jobs |
| Eval, 256 seeds both columns | ~12–15 min at 15 jobs | same |
| Eval, 64-seed screen both columns | ~3–4 min at 15 jobs | same, 64 episodes per column |
| One full loop (gen 1M → train → 64 screen → 256 eval if promoted) | ~25–35 min | sum, dominated by data generation and the 256-seed eval |

Data generation and evaluation both use CPU cores only (pure-Rust `.pukey` inference on CPU
stays faster per decision than moving the 0.1 ms-per-batch GPU forward into the rollout
loop), so they can overlap with each other but not with a 15-job eval on the same 16 cores.

## 8. Real-run plan

1. **Phase 1 (first real run).** Generate 1–2M decisions from a training seed range that does
   not overlap the eval columns (for example seeds `30000:130` or `40000:260`; the eval seeds
   `20000..20255` and `9200000..9200255` stay held out). Teacher = default `reflux`,
   `--override-weight 4`. Train 1–3 epochs, lr 1e-4 (try 3e-4 as a second line), anchor KL
   0.05, batch 512, holdout 5% of rows for the loss report. Save `models/policy_r1.pukey`.
2. **Screen.** 64 seeds per column against `pukey-policy`. Reject if it loses either column.
3. **Promote.** 256 seeds per column with `eval_harness.py --n 256`. Accept a default change
   only on a paired win on both columns; then compare against the `reflux` hybrid and re-run
   the 256-seed hybrid table with the new actor weights.
4. **Phase 2 (iterated self-play).** If phase 1 wins, regenerate data with the new checkpoint
   as the actor reference (teacher still the hybrid, so the solver signal stays), and repeat:
   2–3 rounds, each judged by the same screen → promote rule. Keep every accepted checkpoint
   as `models/policy_rN.pukey` with its eval JSON in `tools/policy/runs/`.

## 9. Risks and limits

- **Weak solver signal.** Overrides are 0.6–0.7% of rows; with weight 2.0 they are ~1.3% of
  the loss. Oversampling or higher weight is required to make the exact-plus-critic targets
  matter. If the override rows are too few or noisy, the run degenerates to behavior cloning
  of the base actor, which cannot move the metric.
- **Imitation ceiling.** The teacher is the hybrid (469/512 clears), itself only at parity
  with the base actor. Distilling it can fix individual actor mistakes but cannot exceed the
  teacher's own level by much.
- **Distribution shift.** Shards come from teacher-played episodes; the fine-tuned actor
  visits different states. Anchor KL and small learning rates limit drift; the 64-seed
  screen catches regressions before a 256-seed run.
- **Small-data overfit.** 1M rows is ~130 episodes; many decisions per episode are near
  duplicates. Watch the holdout loss and the gap between the 64-seed screen and the 256-seed
  result.
- **Critic stays frozen.** Only actor tensors change; the critic-driven parts (`REFLUX_LEAF`
  options, `ValueNet`) still use the base net. A later phase could fine-tune the critic too
  (its heads produce `v_round`, `p_clear`, `p_nd`; the `.pukey` file and `pukey_io` already
  read and save those tensors).
- **The quoted `pukey-search` numbers (96.88% / 98.44% on 64 episodes) are far above** this
  path's realistic range; closing that gap needs the GPU search path, not actor fine-tuning.

## 10. Roadmap after the first real run

1. If phase 1 is rejected: raise data volume (5M rows), raise override weight or oversample
   overrides, try a lower anchor KL, and make one change per screen.
2. If phase 1 wins: run phase 2 iterations and feed the improved actor back into the hybrid
   (the actor is used in every non-overridden decision), then re-judge the hybrid on 256
   paired seeds per column.
3. Critic fine-tuning (value/survival heads) for the `critic` leaf and the macro lookahead.
4. Revisit gated CRN rollouts (experiment #5) and the `pukey-search` GPU path with a stronger
   actor as the leaf policy.
