# Benchmarks — `reflux` vs pukey-ai on 99-round Challenge seeds

> **Development log.** This page records the measurement history in date order. The current
> headline result is the final paired proof (2026-12-26), in the last section of this page.
> Files named here under `benchmarks/raw/`, `benchmarks/diag/`, `tools/policy/runs/`,
> `tools/policy/data/` and `tools/tune/data/`, and the upstream reference clones and released
> weights, are local working files; they are **not included in this repository**. Nothing here
> is needed to build or use the solver.

All measurements on one Windows machine: 16 logical CPU cores, RTX 4070 (unused by these runs).
Every campaign run here is **pure CPU**: the vendored fixed-rule simulator (`vendor/pukey-sim`,
from pukey-ai `main`, commit `3c5293d`) plus pure-Rust `.pukey` inference. Metrics are pukey-ai's
own definitions (`eval.rs`): an episode is cleared when round 99 is won; *zero-death* means a
clear with 0 busts; *turns/round* counts turns (cheer steps) per round reached; *decisions*
counts every step. Raw JSON/logs and baseline notes were kept in the local `benchmarks/raw/`
folder (not included in this repository).

Seed ranges: the main table uses the first 256 seeds of each published range (`20000..20255` and
`9200000..9200255`). Tuning and diagnosis runs use the first 32, 64 or 128 seeds of the same
ranges and are labelled with their seed count.

## Main table (256 paired episodes per column, same seeds)

Shipped defaults (eighth phase, 2026-12-24 afternoon: exact cardless `W` leaf + near-bust
`t+1` pick lookahead `T1Gate` on, see the eighth-phase section; the seventh phase promoted the
`W` leaf, the fifth-phase config was restored 09:22 after the sixth-phase fresh-seed check):
`reflux` = gated pick hybrid with the exact cardless `W` leaf
(`REFLUX_LEAF` default `w`; `REFLUX_LEAF=cards` selects the hand-aware leaf of the fifth
phase), margin 0.01, macro lookahead off (`REFLUX_MACRO` unset), the experiment #4 solver fix
(Resetting Shot pool), states with a Heaven-or-Hell override played by the actor
(`REFLUX_OVERRIDDEN` default `actor`), the **v9-student actor**
(`reference/pukey-ai/release-v9/model.pukey`, `DEFAULT_MODEL_PATH`) and gated paired CRN
rollouts off (`REFLUX_ROLLOUT` default `none`). The sixth-phase candidate (s11 actor
`models/policy_s11.pukey` + `REFLUX_ROLLOUT=nearbust`, promoted 07:52 and reverted 09:22 on
2026-12-24) is `reflux4-*-256.json`; it is selected again with `--model
models/policy_s11.pukey` and `REFLUX_ROLLOUT=nearbust`. The fifth-phase runs are
`reflux3-*-256.json` (`--jobs 9`, shared machine; identical episode for episode to
`reflux-*-256.json`); the `reflux` (#4 fixes) rows are `reflux2-*-256.json` (`--jobs 12` and 15).
`reflux-search` = the same agent with its default trick-search budget of 0 ms (off). The
`pukey-policy` (v9-student actor) rows are `--model reference/pukey-ai/release-v9/model.pukey`
on the same seeds (`--jobs 8`); with no `--model` the `pukey-policy` default is the same v9
actor. The fresh ranges `50000:256` and `12300000:256` are reported in the sixth-phase section.
The main-table `reflux` rows for 20000 and 9200000 are the fifth-phase `reflux3-*` runs
(`cards` leaf); the `W` leaf was rerun on those ranges and on 50000 and 12300000 after the
promotion: `reflux5-{20000,9200000,50000,12300000}-256.json` (confirmation table in the
seventh-phase section; clears 938, zero-death 722 vs pukey-policy 940 / 720 on the 1024
seeds). The `W` leaf on fresh ranges 70000 and 14000000 is
`reflux5-{70000,14000000}-256.json`.

| Agent / engine | Seed | Eps | Clears | Clear rate | Zero-death | Mean round | Mean LP | Turns/round | Decisions/ep | Wall s | Raw file |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `reflux` (sixth-phase candidate: s11 actor + `nearbust` rollouts, reverted after the fresh-seed check) | 20000 | 256 | 236 | 92.19% | 184/256 (71.88%) | 91.63 | 2.55 | 12.19 | 7598.8 | 881.6 | `reflux4-20000-256.json` |
| `reflux` (sixth-phase candidate) | 9200000 | 256 | 241 | 94.14% | 186/256 (72.66%) | 93.53 | 2.59 | 12.18 | 7763.2 | 518.2 | `reflux4-9200000-256.json` |
| **`reflux`** (current: fifth phase, #6 = #4 with overridden states played by the actor, v9 actor, rollouts off) | 20000 | 256 | **235** | **91.80%** | 167/256 (65.23%) | 91.57 | 2.46 | 12.12 | 7591.4 | 771.7 | `reflux3-20000-256.json` |
| `reflux` (#4 fixes, overridden states solved) | 20000 | 256 | 232 | 90.62% | 147/256 (57.42%) | 90.50 | 2.34 | 12.17 | 7538.5 | 793.8 | `reflux2-20000-256.json` |
| `pukey-policy` (v9-student actor) | 20000 | 256 | 228 | 89.06% | 193/256 (75.39%) | 88.68 | 2.52 | 11.86 | 7175.0 | 693.3 | `pukey-policy-20000-256.json` |
| `pukey-policy` (v9-student actor) | 9200000 | 256 | 240 | 93.75% | 176/256 (68.75%) | 93.18 | 2.53 | 11.90 | 7594.7 | 680.3 | `pukey-policy-9200000-256.json` |
| **`reflux`** (current: fifth phase, #6) | 9200000 | 256 | **234** | **91.41%** | 177/256 (69.14%) | 91.29 | 2.47 | 12.15 | 7576.2 | 689.7 | `reflux3-9200000-256.json` |
| `reflux` (#4 fixes, overridden states solved) | 9200000 | 256 | 234 | 91.41% | 149/256 (58.20%) | 91.03 | 2.35 | 12.19 | 7587.4 | 620.4 | `reflux2-9200000-256.json` |
| `reflux` (previous binary, before #4 fixes) | 20000 | 256 | 235 | 91.80% | 167/256 (65.23%) | 91.57 | 2.46 | 12.12 | 7591.4 | 456.5 | `reflux-20000-256.json` |
| `reflux` (previous binary, before #4 fixes) | 9200000 | 256 | 234 | 91.41% | 177/256 (69.14%) | 91.29 | 2.47 | 12.15 | 7576.2 | 451.8 | `reflux-9200000-256.json` |
| `reflux-search` (previous binary, budget 0 ms = `reflux`) | both | 512 | 469 | 91.60% | 344/512 (67.19%) | — | — | — | — | — | same files |
| `pukey-policy` (v9-student actor) | both | 512 | 468 | 91.41% | 369/512 (72.07%) | — | — | — | — | — | — |
| `reflux` (sixth-phase candidate) | both | 512 | 477 | 93.16% | 370/512 (72.27%) | — | — | — | — | — | `reflux4-*-256.json` |
| **`reflux` (current: fifth phase, #6)** | both | 512 | **469** | **91.60%** | 344/512 (67.19%) | — | — | — | — | — | `reflux3-*-256.json` |
| `reflux` (#4 fixes, overridden states solved) | both | 512 | 466 | 91.02% | 296/512 (57.81%) | — | — | — | — | — | `reflux2-*-256.json` |
| `reflux` (previous binary, before #4 fixes) | both | 512 | 469 | 91.60% | 344/512 (67.19%) | — | — | — | — | — | `reflux-*-256.json` |
| `pukey-search` (v9-student, search) | 20000 | 64 | — | 96.88% *(quoted)* | — | — | — | — | — | — | not reproducible on CPU here |
| `pukey-search` (v8-champion, search) | 9200000 | 64 | — | 96.88% *(quoted)* | — | — | — | — | — | — | not reproducible on CPU here |
| `pukey-search` (v8-champion, search) | 20000 | 64 | — | 98.44% *(quoted)* | — | — | — | — | — | — | not reproducible on CPU here |

The previous-binary `reflux-*-256.json` and `reflux-search-*-256.json` are the same agent at its
default settings (budget 0). The two pairs of runs match episode for episode on all 512 seeds
(0 differences in cleared, zero-death, round reached, LP, busts, turns and decisions), which
checks the identity. The current binary was not rerun under `reflux-search` at 256 seeds: the
rollout gate is off by default and `reflux-search` only adds the trick-search budget (default
0), so it plays the same actions as `reflux`.
Quoted `pukey-search` rows are
from the upstream pukey-ai READMEs (v8 `v8-champion` tag, v9-student `main`); they were **not**
produced on this machine. Published policy numbers for reference: v8 seed 9200000 95.02% (2048
eps), seed 20000 94.10% (2000 eps); v9-student seed 20000 89.95% (2000 eps). The earlier 64-seed
columns (`reflux-*-64.json`, `pukey-policy-*-64.json`) are kept in `benchmarks/raw/` and in the
history sections below; `main-v9-policy-*-64.json` (the `tools/pukey-ref` harness on the same
seeds) is identical to the `pukey-policy-*-64` rows.

## Paired comparison and significance (256 seeds per column)

`tools/tune/paired_eval.py` pairs episodes by seed; `p` is the two-sided exact McNemar test on
the discordant pairs (episodes only one agent clears). `tools/tune/paired_detail.py`
was used for the per-column rows (same test, also for zero-death).

| Column | Pair | Seeds | `pukey-policy` clears | `reflux` clears | Only policy / only reflux | McNemar p | `pukey-policy` zero-death | `reflux` zero-death | Only policy / only reflux | McNemar p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20000 | policy vs reflux (current: #6) | 256 | 228 (89.06%) | 235 (91.80%) | 4 / 11 | 0.118 | 193 (75.39%) | 167 (65.23%) | 48 / 22 | 0.0025 |
| 9200000 | policy vs reflux (current: #6) | 256 | 240 (93.75%) | 234 (91.41%) | 13 / 7 | 0.263 | 176 (68.75%) | 177 (69.14%) | 38 / 39 | 1.000 |
| pooled | policy vs reflux (current: #6) | 512 | 468 (91.41%) | 469 (91.60%) | 17 / 18 | 1.000 | 369 (72.07%) | 344 (67.19%) | 86 / 61 | 0.047 |
| 20000 | policy vs reflux (#4 fixes) | 256 | 228 (89.06%) | 232 (90.62%) | 7 / 11 | 0.481 | 193 (75.39%) | 147 (57.42%) | 65 / 19 | <0.0001 |
| 9200000 | policy vs reflux (#4 fixes) | 256 | 240 (93.75%) | 234 (91.41%) | 13 / 7 | 0.263 | 176 (68.75%) | 149 (58.20%) | 61 / 34 | 0.0073 |
| pooled | policy vs reflux (#4 fixes) | 512 | 468 (91.41%) | 466 (91.02%) | 20 / 18 | 0.871 | 369 (72.07%) | 296 (57.81%) | 126 / 53 | <0.0001 |
| 20000 | reflux #4 vs current (#6) | 256 | 232 (90.62%) | 235 (91.80%) | 1 / 4 | 0.375 | 147 (57.42%) | 167 (65.23%) | 25 / 45 | 0.0225 |
| 9200000 | reflux #4 vs current (#6) | 256 | 234 (91.41%) | 234 (91.41%) | 2 / 2 | 1.000 | 149 (58.20%) | 177 (69.14%) | 16 / 44 | 0.0004 |
| pooled | reflux #4 vs current (#6) | 512 | 466 (91.02%) | 469 (91.60%) | 3 / 6 | 0.508 | 296 (57.81%) | 344 (67.19%) | 41 / 89 | <0.0001 |
| 20000 | policy vs reflux (previous binary) | 256 | 228 (89.06%) | 235 (91.80%) | 4 / 11 | 0.118 | 193 (75.39%) | 167 (65.23%) | 48 / 22 | 0.0025 |
| 9200000 | policy vs reflux (previous binary) | 256 | 240 (93.75%) | 234 (91.41%) | 13 / 7 | 0.263 | 176 (68.75%) | 177 (69.14%) | 38 / 39 | 1.000 |
| pooled | policy vs reflux (previous binary) | 512 | 468 (91.41%) | 469 (91.60%) | 17 / 18 | 1.000 | 369 (72.07%) | 344 (67.19%) | 86 / 61 | 0.047 |
| pooled | reflux previous binary vs current | 512 | 469 (91.60%) | 466 (91.02%) | 6 / 3 | 0.508 | 344 (67.19%) | 296 (57.81%) | 89 / 41 | <0.0001 |

Paired clears per episode: the #4 hybrid and the actor disagree on 38 of 512 episodes
(20 in one direction, 18 in the other); the current default (#6) and the actor disagree on 35
(17 / 18) - the same counts as the previous binary, which #6 matches episode for episode. `reflux-search` at its default (budget 0) is the same agent as `reflux`, so its
paired counts against `pukey-policy` are identical to the `reflux` rows (for the previous binary
the run files are identical, 0/0 against `reflux`, p = 1).

## What beats pukey-ai, and what does not

**Clear rate: parity with the pukey-ai policy. No significant win.** Over the 512 paired
episodes the default hybrid (current binary, #4 fixes) clears 466 (91.02%) against 468
(91.41%) for the v9-student actor: −2 episodes, McNemar p = 0.87. The columns disagree in sign:
+4 episodes on seed 20000 (90.62% vs 89.06%, only-policy 7 / only-reflux 11, p = 0.48) and −6
on seed 9200000 (91.41% vs 93.75%, 13 / 7, p = 0.26). Neither column is significant, so the
correct reading is a tie. The previous binary (before the #4 fixes) cleared 469
(`reflux-*-256.json`); against it the current binary is −3 pooled (only-old 6 / only-new 3,
p = 0.51): the solver fixes did not change the clear rate.

**Lives are worse, and the #4 fixes made them worse again.** Zero-death 296/512 (57.81%) vs
369/512 (72.07%) for the actor, −73 episodes (126 / 53, McNemar p < 0.0001); the previous
binary had 344/512 (67.19%, p = 0.047 vs the actor) and loses to the current binary by 48
episodes (89 / 41, p < 0.0001). The `cards` leaf at margin 0.01 trades zero-death clears for
clears that carry a bust on the seed-20000 column, and the #4 fixes (Heaven-or-Hell states
solved through general belief worlds, Resetting Shot pool) continue that trade: the solver now
overrides the actor in overridden states too (299 trick + 178 pick decisions on seed 20000),
where the EV-optimal pick risks a bust more often. On the 64-seed columns the fixes were a wash
(116 vs 117, p = 1.0); at 256 seeds the current binary costs 48 zero-death episodes over 512
against the previous binary (9.4 points, p < 0.0001) with no clear-rate gain. A switch to keep
the old actor fallback for overridden states is the obvious follow-up if zero-death matters
more than the exact model.

**The exact search agent (`reflux-search`) is off by default again.** With the `W` leaf the
clear rate fell monotonically with the time budget (32 seeds: 26/32 at 0 ms, 17/32 at 2 s, 5/32
at 5 s, 0/32 at 10 s, 0/32 at 30 s) because `W` prices no cards in hand and the solver spends
cards too cheaply. With the hand-aware `cards` leaf the 32-seed curve is 25/32 at 0 ms, 27/32 at
2 s, 19/32 at 5 s, 6/32 at 10 s and 3/32 at 30 s: the 2 s point was up 2 episodes (paired +7/−5,
p = 0.77), but the 128-seed check of that point fails badly (46/64 + 46/64 = 92/128 against
114/128 at budget 0). Exact trick search does not beat budget 0 with any leaf tried, so
`DEFAULT_SEARCH_BUDGET_MS = 0`: `reflux-search` with default settings plays like `reflux`
(pick-only gated solver). The search code stays as a working, tested tool; set
`REFLUX_BUDGET_MS` to a positive value to turn it on.

**Against pukey-ai's quoted search: we do not beat it.** The quoted `pukey-search` numbers are
96.88% (62/64) and 98.44% (63/64) on 64 episodes from upstream (GPU path). Our best local agent
clears 91.60% over 512 paired episodes. At ~97% on 64 episodes the binomial standard error is
about ±2.1 points, so the roughly 5–7 point gap is real even though the quoted figure is noisy.
`pukey-search` is not reproduced locally: a probe (`--engine v8 --agent search --episodes 8
--seed 9200000 --jobs 6`) was stopped after ~24 minutes wall time (7,017 CPU-seconds) with 0
episodes finished, and pure-Rust CPU search needs more than ~15 CPU-minutes per episode here.

**What beats pukey-ai in other respects.** Our contribution is the exact turn solver, not a
stronger policy: the solver and the hybrid give exact per-turn win probabilities and outcome
splits, exact Change shelf odds with repeated-Change DP, and full-model handling of Doping,
Resetting Shot, Trick Tax, next-turn draws, hand limit and gauge — on CPU, deterministically,
without CUDA/LibTorch. Cost per episode: the current hybrid uses about 36–37 CPU-seconds per episode
(wall 793.8 s at 12 jobs = 37.2 CPU-s/ep for 256 episodes, measured while build jobs shared the
machine, and 620.4 s at 15 jobs = 36.4 CPU-s/ep), the previous binary 26.5–26.7 CPU-s (wall
456.5 s and 451.8 s at 15 jobs), the actor about 21–22 CPU-s (693.3 s and 680.3 s at 8 jobs =
21.7 and 21.3 CPU-s/ep). The hybrid costs about 70% more than the actor; the #4 solver fixes
add about 10 CPU-s/episode (general-worlds solves in overridden states, larger Resetting Shot
branches). That is still far cheaper than `pukey-search` (>15
CPU-minutes per episode in the CPU probe). Speed is the only claim here.

## Hand-aware leaf (2026-12-24, second phase)

The exact search failed with `W` because `W` prices no cards in hand. Two hand-aware leaves were
added behind `REFLUX_LEAF`:

- `cards` (`src/campaign/hand_leaf.rs`, weights `models/hand_values.json`):
  `sigmoid(logit(clamp(W, 1e-3, 1-1e-3)) + Σ w_j φ_j)` with 39 features: 10 active-card counts,
  4 Demon's Liver levels, Bad Buzz, and 12 count groups × remaining-headroom fractions `ph` and
  `fh`. Fitted by `tools/tune/fit_hand_values.py` on `tools/tune/data/handrows_noise.*` (192
  episodes of the greedy actor with 25% random legal picks, 34,491 turn-start rows, round-win
  label; see `benchmarks/diag/hand_values_report.md`). Weights: Check +1.22, Double-Fist +0.82,
  Demon's Blessing +0.77, Cool Off +0.59, Bell +0.47, Heaven or Hell +0.43, Breakthrough +0.42,
  Doping +0.31, Pukey Kiss +0.30, Resetting Shot +0.22 logit, plus positive headroom
  interactions. An empty hand returns `W` exactly. The saturated actor dataset
  (`tools/tune/data/handrows.*`, 46 MB) was removed; regenerate it with `cargo run --release --bin
  hand_data`.
- `critic` (`src/campaign/critic_leaf.rs`): pukey's 4-head critic from `model.pukey` on a
  synthetic next-turn state, in pukey utility units
  `5·v_round + 0.5·v_rounds + 25·p_clear + 6·p_nd − w_bust·bust` (`w_bust` 100 on the last life,
  else 2); mid-round leaves only, `WinNow`/`Bust` as in `W`. It costs 1.7–2.2 ms per forward and
  12 forwards of setup per decision (`benchmarks/diag/critic_leaf_report.md`); the synthetic
  next-turn state matches the simulator on the probe states (mean |ΔU| 0.235).

**32-seed comparison, column 20000 (seeds 20000..20031), gated pick scope, jobs 8–14**
(`benchmarks/diag/tune/margin-0p001.json`, `leaf-*.json`; mean episode wall is the per-episode
wall time recorded under that run's job count):

| Leaf | Margin | Clears | Zero-death | Mean round | Mean LP | Decisions/ep | Mean episode wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `W` (cardless) | 0.001 | **26/32 (81.25%)** | 20/32 | 81.12 | 2.25 | 6822.4 | 20.0 |
| `cards` | 0.001 | 25/32 (78.12%) | 15/32 | 78.25 | 2.00 | 6435.9 | 15.0 |
| `critic` | 0.001 | 23/32 (71.88%) | 17/32 | 72.50 | 1.94 | 6305.5 | 133.1 |
| `critic` | 0.01 | 24/32 (75.00%) | 16/32 | 75.34 | 1.97 | 6043.4 | 173.3 |

The critic costs 6–11× more per episode than `W` or `cards` and clears no more. Its pick-override
deltas are small (90% < 0.0024, 99% < 0.012, max 0.037 of span), so at margin 0.01 only about 12
overrides happen per episode. `cards` is the better hand-aware leaf (25 vs 23–24 of 32) at nearly
the same cost as `W`, and it is the default leaf. Neither hand-aware leaf beats `W` on these 32
seeds: one episode is 3.1 points, so the differences are noise.

**Why trick search still lost with `cards`: the leaf hoards cards.** In `reflux-trick` (cards
leaf, margin 0.001, seed 20005) the solver made 443 trick overrides in one episode; 219 of them
were `Proceed` (keep the card) against an actor card play. The fitted weights push leaf P(win)
to about 0.99 whenever a card is in hand (for example round 2 with a Check in hand: `W` 0.61,
cards leaf 0.997), so the solver values keeping a card more than any card play it can find. At
margin 0.01 there are fewer overrides, but `reflux-trick` still cleared 0/32 at margin 0.001
(mean round 47.66) and 0/32 at 0.01 (mean round 56.62). A turn-model probe (solver outcome
buckets vs simulator rollouts on real trick states; temporary test, removed) matched the
simulator for Proceed, Check, Demon's Blessing, Cool Off, Resetting Shot and Breakthrough, so the
loss is the leaf pricing, not the turn model.

## Macro-phase critic lookahead (experiment #3, 2026-12-24 third phase)

`src/campaign/macro_leaf.rs` adds an optional one-step lookahead for the four phases the actor
still plays: `BoardReroll` (Accept vs Change), `DiscardExcess`, `FamRuleSuggest` (Accept vs
Change) and `SoulShop` (buy k, then leave vs leave). Each legal action is scored with pukey's
4-head critic utility on the resulting simulator states:
`U = 5·v_round·0.99^dt + 0.5·v_rounds + 25·p_clear + 6·p_nd` (cleared run 36/30, lost run
−w_bust; `w_bust` 100 on the last life, else 2). Branch states come from the simulator's own CRN
helpers (`belief_board_reroll_branches`, `belief_fam_accept_branches`,
`belief_fam_change_branches`, top 3 proposals); both sides of BoardReroll and FamRuleSuggest are
compared at TrickPhase, discards are enumerated per distinct card kind (remaining excess
discards by best-first recursion, cap 4), and shop buys are compared as "buy k then leave".
The critic's best action replaces the actor's only when it differs and
`U(best) − U(actor) > REFLUX_MACRO_MARGIN` (default 0.3 utility units). `REFLUX_MACRO` is a
comma list of `board`, `discard`, `fam`, `shop` (or `all`); default empty = off.
`src/bin/macro_probe.rs` measures the lookahead on actor trajectories.

Critic cost is ~1.8 ms per forward (batching does not help). Actor-trajectory probe, seed
20000, one episode:

| Phase | Decisions | Actor ≠ critic best | Overrides @0.1 | @0.2 | @0.3 | @0.5 | @1.0 | µs/decision | forwards/decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| board | 2637 | 1214 | 71 | 12 | 5 | 2 | 0 | 9,903 | 5.0 |
| discard | 432 | 238 | 36 | 2 | 1 | 0 | 0 | 11,591 | 6.2 |
| fam | 523 | 232 | 61 | 12 | 5 | 1 | 0 | 43,229 | 21.7 |
| shop | 256 | 160 | 66 | 52 | 33 | 16 | 2 | 6,418 | 3.1 |

The critic and the actor disagree often, but the utility gaps are small (mean ΔU 0.04–0.20, p90
0.08–0.50). The extra cost is large for board (+26 s/episode) and fam (+23 s/episode), small
for discard (+5 s/episode) and shop (+1.6 s/episode).

Screening, 32 seeds of column 20000 (old binary, jobs 11, one phase at a time, `reflux`
defaults otherwise):

| Config | Clears | Zero-death | Mean round | Mean LP | Wall s |
|---|---:|---:|---:|---:|---:|
| off (base) | 26/32 | 14 | 81.12 | 2.03 | 119.2 |
| shop 0.2 | 25/32 | 17 | 78.47 | 2.09 | 124.7 |
| shop 0.3 | 28/32 | 17 | 86.81 | 2.25 | 127.0 |
| discard 0.2 | 26/32 | 20 | 81.22 | 2.25 | 115.2 |
| discard 0.3 | 27/32 | 19 | 83.97 | 2.25 | 141.2 |
| board 0.2 | 30/32 | 21 | 93.16 | 2.50 | 305.8 |
| board 0.3 | 27/32 | 18 | 84.03 | 2.25 | 583.6 |
| fam 0.2 | 28/32 | 18 | 89.66 | 2.28 | 477.9 |
| fam 0.3 | 28/32 | 17 | 86.91 | 2.28 | 411.6 |

The three phases with a positive 32-seed screen (board 0.2, fam 0.2, shop 0.3) were promoted to
64 seeds per column with the new binary (includes the experiment #4 solver fixes). `discard`
was not promoted (0.2 tied the base, 0.3 was +1; no clear gain and it costs +5 s/episode).
The 30/32 board screen did not hold. 64 seeds per column, paired exact McNemar against the new
binary's default (`base2`, no `REFLUX_MACRO`):

| Config | Column | Clears | Zero-death | Mean round | Mean LP | Wall s | Raw file |
|---|---|---:|---:|---:|---:|---:|---|
| `reflux` (macro off, new binary) | 20000:64 | 57 (89.06%) | 36 (56.25%) | 88.59 | 2.31 | 529.3 | `macro-base2-20000-64.json` |
| `REFLUX_MACRO=board`, margin 0.2 | 20000:64 | 58 (90.62%) | 35 (54.69%) | 91.39 | 2.27 | 407.0 | `macro-board-0.2-20000-64.json` |
| `REFLUX_MACRO=fam`, margin 0.2 | 20000:64 | 58 (90.62%) | 33 (51.56%) | 91.42 | 2.23 | 443.9 | `macro-fam-0.2-20000-64.json` |
| `REFLUX_MACRO=shop`, margin 0.3 | 20000:64 | 57 (89.06%) | 34 (53.12%) | 88.62 | 2.25 | 162.4 | `macro-shop-0.3-20000-64.json` |
| `reflux` (macro off, new binary) | 9200000:64 | 59 (92.19%) | 39 (60.94%) | 91.77 | 2.42 | 548.4 | `macro-base2-9200000-64.json` |
| `REFLUX_MACRO=board`, margin 0.2 | 9200000:64 | 57 (89.06%) | 37 (57.81%) | 88.56 | 2.33 | 448.3 | `macro-board-0.2-9200000-64.json` |
| `REFLUX_MACRO=fam`, margin 0.2 | 9200000:64 | 59 (92.19%) | 39 (60.94%) | 91.73 | 2.42 | 438.8 | `macro-fam-0.2-9200000-64.json` |
| `REFLUX_MACRO=shop`, margin 0.3 | 9200000:64 | 54 (84.38%) | 39 (60.94%) | 85.92 | 2.22 | 152.7 | `macro-shop-0.3-9200000-64.json` |

| Pair | Column | Only base / only candidate | McNemar p | Pooled clears | Pooled p |
|---|---|---:|---:|---:|---:|
| board 0.2 vs base | 20000:64 | 5 / 6 | 1.000 | 115 vs 116 of 128 | 1.000 |
| board 0.2 vs base | 9200000:64 | 5 / 3 | 0.727 | | |
| fam 0.2 vs base | 20000:64 | 3 / 4 | 1.000 | 117 vs 116 of 128 | 1.000 |
| fam 0.2 vs base | 9200000:64 | 2 / 2 | 1.000 | | |
| shop 0.3 vs base | 20000:64 | 4 / 4 | 1.000 | 111 vs 116 of 128 | 0.359 |
| shop 0.3 vs base | 9200000:64 | 8 / 3 | 0.227 | | |

Zero-death pooled: base 75/128, board 72, fam 72, shop 73.

**Verdict: no macro phase gains.** board 0.2 wins column 20000 by 1 and loses column 9200000 by
2 (rejected); shop 0.3 ties column 20000 and loses column 9200000 by 5 (rejected); fam 0.2 wins
column 20000 by 1 and ties column 9200000 (pooled +1 of 128, p = 1.0; zero-death 72 vs 75). None
beats the actor by a margin on both columns, so `REFLUX_MACRO` stays off by default and no
candidate went to 256 seeds. Why: the actor is a distilled student of this critic, so on most
macro states it already picks the critic's best action; the remaining disagreements are small
(mean ΔU 0.04–0.08 for board, discard and fam) and the critic's own noise is of the same size.

## Solver model validation and fixes (experiment #4, 2026-12-24 third phase)

Two documented gaps of the turn model were checked against the simulator and fixed.

**Resetting Shot self-roll.** The simulator's `UseResettingShot` replaces every remaining Active
card in hand with a uniform draw from the pool [Check, Double Fist, Cool Off] plus the distinct
`additional_special_skill` of unlocked house-special drinks (so Resetting Shot itself is in the
pool when that special is unlocked), then rolls `proc_percent[rank]` for one extra Check. The
solver's `action_branches` removed `T_RESETTING_SHOT` from the pool ("never rolls itself") and
did not require the second Active card the simulator requires. Measured on a real TrickPhase
state (seed 20000, round 11 turn 6, rank 0, one Active card left after the shot, 9-trick pool)
against 20,000 simulator rolls: total-variation distance **0.1061 → 0.0088**; P(new hand holds
Resetting Shot) sim 0.1061, old law 0.0, new law 0.1111 (`tests/turn_validate.rs`; at 40,000
rolls 0.2946 → 0.0269, chi-square 3577 → 192 on 165 df). Fix: the pool includes Resetting Shot
like the simulator and a per-turn chain counter `MAX_RESET_CHAIN = 2` lets a re-rolled
Resetting Shot be played again, at most twice per turn (the simulator allows any number of
chains; chains of three or more are cut, a rare event). Residual approximation: the re-rolled
cards' sealed state under the `FamLimit` rule is not modelled. Cost: a ResetShot state solves in
0.040 s (6 candidates).

**Heaven-or-Hell overrides (`belief.overridden`).** After `UseHeavenOrHell` a slot is replaced by
Hellspirytus or Water and the remaining shelf is the rest of the original multiset, so the
belief is a general posterior, not the permutations of a 3-glass shelf. `build_turn_input` used
to reject every such state (actor plays the rest of the turn): on seed 20000 that was 299
trick-phase and 178 SelectGlass decisions with two or more legal actions (143 Heaven-or-Hell
plays). Fix: `TurnInput::worlds` is built from the simulator's exact posterior
(`ChallengeState::belief.consistent_worlds()` with the override applied) and the solver has
general-worlds entry points (`solve_turn_worlds`, `pick_candidates_worlds`,
`root_candidates_limited_worlds`, `validate_worlds`). Check on a real overridden SelectGlass
state (round 1, Femme 8/9, worlds `[2,1,1] [2,0,1] [2,1,0]`): solver P(win the round now) for
slots 0/1/2 = 1.0000 / 0.5000 / 0.5000; simulator rollouts over the same posterior (2000 per
world) = 1.0000 / 0.5127 / 0.5127 (difference 0.0127, about 2 standard errors); ordering agrees.
Smashed glasses and `round_req_alcohol_offset` states still fall back to the actor.

Tests: `tests/turn_validate.rs` (3 tests, 3.2 s) pins the ResetShot law, the worlds ranking and
input validation. Full suite after the fixes: 164 passed, 1 ignored (pukey-ai reference). The
new binary on the plain default agent (`REFLUX_MACRO` unset) clears 57/64 on 20000:64 (same as
before the fixes) and 59/64 on 9200000:64 (old binary 60/64): 116/128 pooled against 117/128
before the fixes (paired only-old 1 / only-new 0, p = 1.0; zero-death 75 vs 83, p = 0.26).

On the final 256-seed default-agent runs with the new binary (`reflux2-*-256.json`, see the main
table): clears 232/256 + 234/256 = 466/512 against 468/512 for `pukey-policy` (p = 0.87) and 469
for the previous binary (only-old 6 / only-new 3, p = 0.51); zero-death 296/512 against 344 for
the previous binary (89 / 41, p < 0.0001) and 369 for the actor (126 / 53, p < 0.0001). The fixes
are model-correct but cost zero-death with no clear-rate gain at 256 seeds; they stay the
default, and an actor-fallback switch for overridden states is the follow-up.

## Gated CRN rollouts (experiment #5, 2026-12-24 fourth phase)

`src/campaign/rollout_gate.rs` and the pick hook in `src/campaign/reflux.rs` (`REFLUX_ROLLOUT`,
default empty = off). At a triggered single-slot SelectGlass pick where the solver's best slot
differs from the actor's slot, `REFLUX_ROLLOUT_K` paired rollouts (default 2) clone the state
twice, set the same RNG seed on both clones, step the solver's slot on A and the actor's slot on
B, then play the greedy actor on both to the end of the round (won = round cleared, lost = round
lost or terminal, cap 600 decisions). The solver's slot replaces the actor's only when
`mean_diff = (a_wins - b_wins) / K >= REFLUX_ROLLOUT_MIN` (default 0.25). Triggers: `lowlp`
(`lp == 0`) and `neartie` (`|dp| <= REFLUX_ROLLOUT_TIE`, default 0.02 of the win-value span), or
`all` / `none`.

Probe (`rollout_probe --seeds 20000:2 --sample 6`): a greedy-actor episode with 1,164
single-slot picks has 23 at `lp == 0` (29.5 per episode over two seeds); `compare_slots` costs
about 0.13–0.15 s per decision at K = 2 on early picks. Debug count on seed 20000 (win, 1,009
pick decisions): 31 picks at `lp == 0`, 56 with `dp > 0`, 18 with `0 < dp <= 0.02`, 33 with
`0 < dp <= 0.05`, 43 leaf overrides (`dp > 0.01`).

Screen, 32 seeds of column 20000, jobs 13, new binary (base = first 32 seeds of
`macro-base2-20000-64.json`: 26/32, zero-death 17/32, wall ~100 s):

| Config | Clears | Zero-death | Mean LP | Wall s | Paired vs base (clears) | Only base / only cand |
|---|---:|---:|---:|---:|---|---:|
| base (`REFLUX_ROLLOUT` unset) | 26/32 | 17/32 | 2.00 | ~100 | — | — |
| `lowlp`, K=2, min 0.25 | 26/32 | 16/32 | 2.00 | 103.7 | p = 1.0 | 1 / 1 |
| `neartie` tie 0.02, K=2, min 0.25 | 27/32 | 17/32 | 2.22 | 372.0 | p = 1.0 | 1 / 2 |
| `neartie` tie 0.05, K=2, min 0.25 | 27/32 | 23/32 | 2.41 | 415.9 | p = 1.0 (zd p = 0.07) | 1 / 2 |
| `all` tie 0.05, K=4 | — | — | — | — | stopped | — |

`lowlp` is cheap (about +6 CPU-s/episode) and a tie. `neartie` with K = 2 costs about
+115–130 CPU-s/episode (the rollouts run longer than the probe sample) and is +1 clear on 32
seeds (not significant), with a zero-death rise at tie 0.05 (17 → 23, only-base 1 / only-cand 7,
p = 0.0703). The `all` K=4 run was stopped at 00:27 to free CPU for the 64-seed promotion.

Promotion of the best row (`neartie`, tie 0.05, K = 2, min 0.25) to 64 seeds per column, base = new
binary default on the same seeds (`macro-base2-*-64.json`):

| Column | Base clears | `neartie` 0.05 clears | Only base / only cand | McNemar p | Base zero-death | `neartie` zero-death | Only base / only cand | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20000:64 | 57 | 57 | 3 / 3 | 1.000 | 36 | 46 | 4 / 14 | 0.031 |
| 9200000:64 | 59 | 55 | 5 / 1 | 0.219 | 39 | 38 | 11 / 10 | 1.000 |
| pooled 128 | 116 | 112 | 8 / 4 | 0.388 | 75 | 84 | 15 / 24 | 0.200 |

Cost: wall 959.2 s (column 20000) and 1177.0 s (column 9200000, shared the machine with the
stopped screen for 12 minutes) at 12 jobs = about 160–180 CPU-s/episode against 36 for the base,
roughly 5× the default.

**Verdict: rejected; `REFLUX_ROLLOUT` stays off by default.** The row ties column 20000 on
clears (57 vs 57) with a zero-death gain (46 vs 36, p = 0.031) and loses column 9200000 on
clears (55 vs 59, p = 0.22): it does not beat the base on both columns, so it was not sent to
256 seeds. No row of the screen beat the base on both columns by a clear margin. The zero-death
rise at tie 0.05 on column 20000 suggests rollouts mostly veto risky near-tie overrides; the
clear-rate effect is noise in both directions.

## Overridden-state fallback and zero-death (experiment #6, 2026-12-24 fifth phase)

Plan: `docs/IDEAS_PUKEY_STRATEGY_V3.md` step 1 and 2 (cheap zero-death fixes, teacher checks).
Screen: 64 seeds per column against `benchmarks/diag/tune/macro-base2-{col}-64.json` (the #4
default: clears 57 + 59 = 116, zero-death 36 + 39 = 75; 57/64 and 59/64, zd 36/64 and 39/64).

| Arm | Env | 20000 clears / zero-death | 9200000 clears / zero-death | Pooled clears (only base / arm, p) | Pooled zero-death (only base / arm, p) |
|---|---|---:|---:|---|---|
| overridden played by the actor | `REFLUX_OVERRIDDEN=actor` | 57 / 38 | 60 / 45 | 117 (0 / 1, p = 1.000) | 83 (15 / 23, p = 0.256) |
| overridden solved only on the last life | `REFLUX_OVERRIDDEN=lastlp` | 57 / 38 | 59 / 44 | 116 (0 / 0, p = 1.000) | 82 (15 / 22, p = 0.324) |
| life penalty in the leaf | `REFLUX_LIFE_PENALTY=0.05` | 57 / 39 | 59 / 38 | 116 (0 / 0, p = 1.000) | 77 (16 / 18, p = 0.864) |

On top of `actor` (default binary, base = `arm-ovactor-64`: 117 clears, 83 zero-death on the
same 64 seeds per column), the life penalty added nothing:

| Arm | Env | 20000 clears / zero-death | 9200000 clears / zero-death | Pooled clears (only base / arm, p) | Pooled zero-death (only base / arm, p) |
|---|---|---:|---:|---|---|
| actor + life penalty 0.05 | `REFLUX_LIFE_PENALTY=0.05` | 57 / 40 | 60 / 45 | 117 (0 / 0, p = 1.000) | 85 (8 / 10, p = 0.815) |
| actor + life penalty 0.10 | `REFLUX_LIFE_PENALTY=0.10` | 57 / 40 | 60 / 46 | 117 (0 / 0, p = 1.000) | 86 (7 / 10, p = 0.629) |

Cost per arm: 109-117 s per column at 14 jobs (about 24 CPU-s/episode, lower than the #4
default's 37 because the actor plays the overridden states). `actor` kept clears on both columns
(equal on 20000, +1 on 9200000) and raised zero-death on both (+2, +6), so it went to 256 seeds:

| Pair (256 seeds/column) | 20000 clears | 9200000 clears | Pooled clears | 20000 zero-death | 9200000 zero-death | Pooled zero-death |
|---|---:|---:|---:|---:|---:|---:|
| #4 default (`reflux2-*`) | 232 | 234 | 466 | 147 | 149 | 296 |
| `REFLUX_OVERRIDDEN=actor` = new default (`reflux3-*`) | 235 | 234 | 469 | 167 | 177 | 344 |
| only #4 / only new, exact McNemar p | 1 / 4, p = 0.375 | 2 / 2, p = 1.000 | 3 / 6, p = 0.508 | 25 / 45, p = 0.0225 | 16 / 44, p = 0.0004 | 41 / 89, p < 0.0001 |

Held-out check: `reflux3-*-256.json` matches the pre-#4 binary `reflux-*-256.json` episode for
episode on all 512 seeds (0 differences in cleared, zero-death, round reached, LP, max LP, busts,
turns, decisions). So the whole zero-death loss of experiment #4 on these seeds comes from
solving overridden states through general belief worlds, not from the Resetting Shot pool fix.
Wall time of the new default: 771.7 s + 689.7 s at 9 jobs on a shared machine (about 25 CPU-s per
episode). Default changed: `DEFAULT_OVERRIDDEN = OVERRIDDEN_ACTOR` in `src/campaign/reflux.rs`.
`REFLUX_OVERRIDDEN=solve` restores the #4 behaviour; `lastlp` solves overridden states only at
`lp == 0` (zero-death 82 at the screen, not promoted).

Not hooked (evidence kept in the tree):

- `W_clean` ("win the round with zero busts") in `src/value_clean.rs` equals `W` identically
  (`tests/clean_validate.rs`): a solo player bust already scores 0 in `W` and a draw is not a
  bust, so the blend is a no-op.
- An immediate-bust gate on override picks (Z4): `bust_probe` on seed 20000 shows all 11 pick
  overrides have bust delta 0.0, so the gate can change nothing.
- `REFLUX_LIFE_PENALTY` (lambda in span units, default 0.0): prices a non-fatal bust on
  `lp > 0` at `bust_value - lambda * (win_value - bust_value)`; the 0.05 screen arm on the #4
default was a tie (clears 116, zero-death 77 vs 75) and 0.05 / 0.10 on top of `actor` were
ties too (clears 117, zero-death 85 / 86 vs 83), so it stays a knob. Logs:
`tools/policy/runs/arm-lam05-64.*`, `arm-lam05a-64.*`, `arm-lam10a-64.*`.
- Critic observation cache (`src/campaign/critic_leaf.rs`, 131,072 entries, bit-identical
  results, 39% hits on a cold 400-decision probe with `critic_probe cache`).

Plan item 2 items not done (no time left in this run): critic batching (only the cache is in),
refit of the value model with `p_nd` (zero-death chance), and `t+1` lookahead gated to
`lp == 0`, Doping and near-bust states. PVI was not started because no checkpoint won.

### Soft KL targets (plan step 3, first test; not promoted)

Data `tools/policy/data/soft_a` (v2 shard, teacher = the new default `REFLUX_OVERRIDDEN=actor`):
seeds 40000:90, 630,692 rows, 5,077 overrides (0.8%), 6,316 labeled rows (1 per 100 decisions;
soft target over the teacher action and the actor top-2; U = P(win round) + 0.24 P(clean round)
over 2 CRN actor rollouts); teacher 79/90 clears, 56/90 zero-death; 1,402.8 s at 7 jobs; 495 MB.
Later shard `tools/policy/data/soft_b`: same 90 episodes and teacher, `--label-every 50`,
12,712 labeled rows (2x), 995.4 s at 14 jobs, 495 MB.

Training `tools/policy/train_soft.py` (tau 2 combat / 3 macro, round-uniform buckets, crisis
boost 2.0, init `reference/pukey-ai/release-v9/model.pukey`, 5% labeled holdout = 316 rows).
Screens: 64 seeds per column, paired against `pukey-policy` (`benchmarks/raw/pukey-policy-{col}-256.json`,
first 64 seeds: clears 56 / 60, zero-death 48 / 47).

| Ckpt | Config | Holdout soft CE (base 0.5228) | top-1 of pi* | KL(base vs ckpt) | 64-seed clears 20000 / 9200000 | 64-seed zero-death 20000 / 9200000 | Pooled clears p | Pooled zero-death p | Verdict |
|---|---|---:|---:|---:|---|---|---:|---:|---|
| s1 | all rows, 2340 steps, lr 5e-5, anchor 0.05 | 0.5362 | 0.951 | 0.0145 | 59 (4/7, p = 0.55) / 60 (4/4, p = 1.0) | 42 (16/10, p = 0.33) / 45 (15/13, p = 0.85) | 119 vs 116, p = 0.65 | 87 vs 95, p = 0.34 | no |
| s2 | all rows, 3510 steps, lr 1e-4, anchor 0.02, tau 1.0 / 1.5 | 0.5519 | 0.925 | 0.0366 | 58 (4/6, p = 0.75) / 60 (4/4, p = 1.0) | 41 (18/11, p = 0.26) / 43 (14/10, p = 0.54) | 118 vs 116, p = 0.81 | 84 vs 95, p = 0.17 | no |
| s3 | labeled rows only, 585 steps, lr 5e-5, anchor 0.05 | 0.5220 | 0.975 | 0.0125 | 56 (7/7, p = 1.0) / 60 (4/4, p = 1.0) | 42 (17/11, p = 0.34) / 42 (15/10, p = 0.42) | 116 vs 116, p = 1.0 | 84 vs 95, p = 0.17 | no |
| s4 | soft_a labeled rows only, 585 steps, lr 1e-4, anchor 0.02 | 0.5258 | 0.959 | 0.0193 | not screened | not screened | - | - | - |
| s5 | soft_b labeled rows only, 1200 steps, lr 5e-5, anchor 0.05 | 0.5398 (base 0.5452) | 0.981 | 0.0139 | 56 (7/7, p = 1.0) / 57 (6/3, p = 0.51) | 43 (16/11, p = 0.44) / 48 (11/12, p = 1.0) | 113 vs 116, p = 0.68 | 91 vs 95, p = 0.67 | no |

`s1` / `s2` train on all rows: a batch has about 5 labeled rows out of 512, so the anchor KL
term is 5x larger in total than the soft CE and the labeled rows are seen about twice.
`--labeled-only 1` (new flag) trains on the labeled rows only (6,316 for soft_a, 12,712 for
soft_b; s5 goes 25 epochs on soft_b and lowers the holdout soft CE from 0.5452 to 0.5398).
No screened checkpoint beat `pukey-policy` on clears on both columns (pooled p = 0.65 / 0.81 /
1.0 / 0.68 for s1 / s2 / s3 / s5) and none has more zero-death than the actor on both columns
(pooled 87 / 84 / 84 / 91 vs 95, p = 0.34 / 0.17 / 0.17 / 0.67; s5 loses column 20000, 43 vs 48,
and s1-s3 lose both). None went to 256 seeds. Checkpoints: `models/policy_s1..s3.pukey` (screened,
not promoted), `models/policy_s4.pukey` (not screened), `models/policy_s5.pukey` (screened, not
promoted); reports `tools/policy/runs/s{1,2,3,4,5}_report.json`; screen logs
`tools/policy/runs/soft_s{1,2,3,5}-64.out`. Limits: 90 episodes, a diffuse target (top-1 of pi*
differs from base on only 3.4% of labeled rows in the smoke shard) and a small holdout change
even with 2x labels (0.5452 -> 0.5398): the actor net does not fit pi* well. Soft targets are
unproven.

## Budget curve with the cards leaf (32 seeds, then 128)

**32 seeds of column 20000 (seeds 20000..20031), jobs 14, cards leaf, margin 0.001**
(`benchmarks/diag/tune/cards-search-b*.json`):

| Budget | Clears | Zero-death | Mean round | Mean LP | Turns/round | Decisions/ep | Wall s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 ms | 25/32 (78.12%) | 15 | 78.25 | 2.00 | 11.99 | 6435.9 | 49.6 |
| 2 s | 27/32 (84.38%) | 12 | 87.47 | 1.75 | 13.13 | 7774.2 | 60.2 |
| 5 s | 19/32 (59.38%) | 4 | 83.91 | 0.88 | 14.57 | 8276.8 | 65.4 |
| 10 s | 6/32 (18.75%) | 1 | 75.41 | 0.25 | 15.58 | 7997.1 | 69.9 |
| 30 s | 3/32 (9.38%) | 0 | 64.12 | 0.12 | 14.84 | 6541.9 | 99.2 |

The 2 s point was the only positive-budget row above budget 0 (+2 episodes; paired +7/−5,
McNemar p = 0.77). The 128-seed check (64 per column, margin 0.001, jobs 14;
`benchmarks/diag/tune/cards-search2s-*.json`) does not confirm it: `reflux-search` at 2 s clears
46/64 + 46/64 = 92/128 (71.88%, zero-death 22/64 + 22/64), mean round 84.95 / 80.62, mean LP
1.59 / 1.52, against 55/64 + 59/64 = 114/128 (89.06%) for budget 0 with the same leaf. Exact
trick search does not beat budget 0 and is off by default again (`DEFAULT_SEARCH_BUDGET_MS = 0`).
The earlier `W`-leaf curve is kept in the history section below.

## Margin sweep with the cards leaf (128 seeds, 64 per column, jobs 14)

(`benchmarks/diag/tune/cards-margin-*.json`; actor baseline `pukey-policy-*-64.json`)

| Margin | 20000 clears | Zero-death | Mean LP | 9200000 clears | Zero-death | Mean LP | Pooled clears |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 55/64 (85.94%) | 40/64 | 2.33 | 59/64 (92.19%) | 42/64 | 2.44 | 114/128 |
| 0.005 | 54/64 (84.38%) | 39/64 | 2.28 | 61/64 (95.31%) | 44/64 | 2.52 | 115/128 |
| **0.01 (default)** | **57/64 (89.06%)** | 38/64 | 2.36 | 60/64 (93.75%) | 45/64 | 2.53 | **117/128** |
| 0.02 | 55/64 (85.94%) | 37/64 | 2.30 | 59/64 (92.19%) | 44/64 | 2.50 | 114/128 |
| actor (no solver) | 56/64 (87.50%) | 48/64 | 2.47 | 60/64 (93.75%) | 47/64 | 2.59 | 116/128 |

Paired against the actor (McNemar, clears) on the 64-seed columns: margin 0.01 wins column 20000
by one episode (57 vs 56, +2/−1, p = 1.0) and ties column 9200000 (60 vs 60, +1/−1, p = 1.0);
pooled 117 vs 116 (+3/−2, p = 1.0). It is the best row of the sweep but **does not win on both
columns**, so it is chosen as the best available row, not as an accepted win. Zero-death is lower
at every margin (81–83 of 128 vs 95 for the actor; margin 0.01: 38 vs 48 on column 20000,
+2/−12, p = 0.013). Margin 0.01 is the default in `src/campaign/reflux.rs`.

## Diagnosis: why the pre-fix hybrid lost (2026-12-23)

The earlier hybrid (leaf value = `WinNow`/`Bust` from `ValueNet`, `Continue`/`Draw` from the exact
no-card table `W` plus a synthetic-state `ValueNet` tie-break, no gate) cleared 47/64 and 53/64.
A paired diagnostic (`src/bin/reflux_diag.rs`, reports in
[`benchmarks/diag/`](../benchmarks/diag/)) played the agent and asked the v9 actor at every
decision on the same states (64 episodes: seeds 20000..20063).

**Top causes, by count** (32,585 divergences in 64 episodes, average 509 per episode; all were
`SelectGlass` picks — the `Change` early-stop bug that was suspected earlier did not occur in
this scope):

| Cause | Count | Share |
|---|---:|---:|
| `(ev_solver − ev_actor) / span < 1e-4` (tie bucket) | 26,897 / 32,585 | 82.5% |
| — exact EV ties (`dp == 0`, decided by the `ValueNet` tie-break or slot order) | 18,154 | 55.7% of all |
| — `ValueNet` tie-break only (`0 < dp < 1e-4`) | 8,743 | 26.8% of all |
| Real EV advantage `dp ≥ 0.05` (solver genuinely better) | 2,257 | 6.9% |

- **First losing divergence of an episode** (61 of 64 episodes had one): missed win 31, worse
  continue 24, agent bust / actor safe 6. By `dp` bucket: **57 of 61 in the tie bucket**, 2 in
  `1e-4..0.01`, 2 in `0.01..0.05`.
- **Last divergence before an LP drop**: 53 of 53 in the tie bucket.
- **One-step forks** (same RNG, one action each): in the tie bucket the two picks lead to the same
  outcome in 24,942 of 26,897 cases; in the `dp ≥ 0.05` bucket the solver's pick is better in
  1,776 cases and worse in 17. So the solver's exact EV ordering was right where the difference
  was real; the losses came from overriding the actor on ties and near-ties.
- **Why the tie-break was wrong.** A probe over 8,222 turn-start states
  (`benchmarks/diag/value_probe.md`) found `ValueNet`'s in-round gradients flat or inverted: ±5
  alcohol moves P(clear) by 0.001–0.002, a higher **player** alcohol *raises* predicted P(clear)
  in 96% of states, a Check card lowers it, and losing a life from LP 2 to LP 1 raises it slightly
  (mean +0.008). `span = win − bust` has median 0.0052 at LP ≥ 2, so the tie-break was pure
  noise. In the tie bucket the solver's slot had more chance of a house-special glass in 1,237
  events and less in 5,809; more chance of a strong glass (ABV 4+) in 4,653 and less in 7,697.

## The fixes (2026-12-24, first phase: `W` leaf)

1. **Leaf value.** `Continue` is now `bust_value + (win_value − bust_value) × W(p_max, f_max, p, f)`,
   clamped to `[bust + 1e-6, win − 1e-6]`; `Draw` uses `W(…, 0, 0)`; `WinNow` is `ValueNet` at the
   next round start with the victory coins (cached per coin count, at least `win_value`); `Bust`
   is `bust_value − 1e-6` (0 on the last life). With this form an action's EV is
   `bust + span × P(win the round)`, so the best action maximizes round-win probability and the
   noisy `ValueNet` scale cancels. The `ValueNet` tie-break and all `ValueNet` calls on synthetic
   `Continue` states were removed. (The second phase adds the hand-card correction and the critic
   on top; see the hand-aware leaf section.)
2. **Trust-region gate.** The solver overrides the actor only when
   `ev_solver − ev_actor > margin × span + 1e-12` (`solver_overrides`), default `margin = 0.001`
   for the `W` leaf (`REFLUX_MARGIN`; 0.01 for the cards leaf, see above). Ties and near-ties
   follow the actor. For picks, the actor's EV is the solver EV of its slot (or of its best
   Double-Fist pair containing that slot); for tricks, the solver EV of the actor's first action
   with the solver's best follow-up picks.

**Margin sweep, `W` leaf, 32 seeds per column** (jobs 10–12; `benchmarks/diag/tune/margin-*.json`,
`c2-margin-*.json`). Actor baseline on the same 32 seeds: seed 20000 25/32 clears, zero-death
23/32; seed 9200000 30/32 clears, zero-death 24/32.

| Margin | Seed 20000 clears | Zero-death | Mean LP | Seed 9200000 clears | Zero-death | Mean LP |
|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 26/32 (81.25%) | 20/32 | 2.25 | 29/32 (90.62%) | 26/32 | 2.62 |
| 0.005 | 26/32 | 20/32 | 2.25 | 29/32 | 25/32 | 2.59 |
| 0.01 | 26/32 | 18/32 | 2.16 | 29/32 | 24/32 | 2.53 |
| 0.02 | 25/32 | 17/32 | 2.09 | — | — | — |
| 0.05 | 26/32 | 19/32 | 2.19 | 29/32 | 22/32 | 2.50 |
| 0.1 | 26/32 | 19/32 | 2.22 | 29/32 | 23/32 | 2.53 |

On seed 20000 every margin keeps all actor clears; all gain seed 20001 (0.02 also loses seed
20007). On seed 9200000 every margin keeps 29/32 (gain 9200000, lose 9200008 and 9200028).
With the `W` leaf 0.001 was chosen for its best zero-death count and the smallest deviation from
the actor. With the cards leaf the 128-seed sweep (above) chose 0.01.

3. **Trick-phase search and the time budget (`reflux-search`).** `reflux-trick` (exact trick
   search at every trick decision, no budget) cleared 0/32 at margin 0.001 (mean round 32.19) and
   0/32 at margin 0.01 (mean round 38.00) with the `W` leaf. Adding a value of 0.05 per active
   card left in hand (`REFLUX_CARD_BONUS`, margin 0.01) raised the mean round to 56.5 on 16 seeds
   but still cleared 0/16. Without a cap, one late-game solve (round ~80+, several cards and many
   worlds) expanded millions of states and used several GB of memory per worker, so
   `root_candidates_limited` now stops a solve after `REFLUX_NODES` expanded trick-phase states
   (default 150,000) and the decision follows the actor. `reflux-search` is `reflux-trick` with a
   per-episode wall-clock budget `REFLUX_BUDGET_MS` (default 0 = off; positive values turn trick
   search on while the budget lasts, then the actor plays trick phases and `SelectGlass` picks
   stay gated). `tests/reflux_tests.rs` and the `campaign::reflux` tests check that the search
   scope is deterministic and legal and that budget 0 plays exactly like the pick scope.

**Budget curve with the `W` leaf, 32 seeds of column 20000 (seeds 20000..20031), jobs 12**
(`benchmarks/diag/tune/search32-b*.json`):

| Budget | Clears | Zero-death | Mean round | Mean LP | Turns/round | Decisions/ep | Wall s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 ms (= `reflux`) | **26/32 (81.25%)** | 20/32 | 81.12 | 2.25 | 12.30 | 6822.4 | 71 |
| 2 s | 17/32 (53.12%) | 7/32 | 72.41 | 0.97 | 15.15 | 7329.8 | 68 |
| 5 s | 5/32 (15.62%) | 0/32 | 55.31 | 0.16 | 15.98 | 5941.4 | 63 |
| 10 s | 0/32 (0.00%) | 0/32 | 35.88 | 0.00 | 14.32 | 3446.4 | 44 |
| 30 s | 0/32 (0.00%) | 0/32 | 28.09 | 0.00 | 12.42 | 2282.1 | 38 |

The 64-seed runs of that phase (`reflux-search-*-64.json`, default budget 10 s then) cleared
0/64 on both columns (mean round 32.78 and 36.80). Budget 0 is best with the `W` leaf too.

## Development iterations (recorded honestly)

The hybrid went through several leaf-value designs since the first benchmark table; older rows
are kept for history (raw files of the first variants were overwritten by later runs; the
numbers were recorded from their `SUMMARY` lines at the time). The pre-fix 64-seed runs are kept
as `reflux-v2-*-64.*`.

| Leaf value | Agent | Seed | Eps | Clears | Mean round | Mean LP | Turns/round | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| `W` blend, no tie-break | `reflux-pick` | 20000 | 64 | 0 (0%) | 63.02 | 0.81 | 12.08 | late-game `W == 0` ties picked self-busts |
| `W` blend, no tie-break | `reflux-pick` | 9200000 | 64 | 0 (0%) | 70.00 | 0.75 | 12.39 | same |
| `ValueNet` only, clamped | `reflux-pick` | 20000 | 64 | 11 (17.19%) | 52.14 | 0.19 | 14.79 | model too flat; still picked unsafe lines |
| `ValueNet` only, clamped | `reflux-pick` | 9200000 | 64 | 7 (10.94%) | 41.25 | 0.28 | 14.00 | same |
| `W` primary + `ValueNet` tie-break (pre-fix) | `reflux` | 20000 | 64 | 47 (73.44%) | 82.30 | 1.53 | 15.58 | shipped 2026-12-23; tie-break noise |
| `W` primary + `ValueNet` tie-break (pre-fix) | `reflux` | 9200000 | 64 | 53 (82.81%) | 89.50 | 1.53 | 15.39 | same |
| `bust + span × W`, actor gate, margin 0.001 (first phase) | `reflux` | 20000 | 64 | 57 (89.06%) | 88.66 | 2.48 | 12.31 | shipped 2026-12-24 |
| `bust + span × W`, actor gate, margin 0.001 (first phase) | `reflux` | 9200000 | 64 | 58 (90.62%) | 90.27 | 2.58 | 12.46 | same |
| `bust + span × cards`, margin 0.01 (final) | `reflux` | 20000 | 256 | 235 (91.80%) | 91.57 | 2.46 | 12.12 | shipped 2026-12-24, second phase |
| `bust + span × cards`, margin 0.01 (final) | `reflux` | 9200000 | 256 | 234 (91.41%) | 91.29 | 2.47 | 12.15 | same |

## Interpretation and limits

- **Sampling error.** At 256 episodes per column the 95% confidence interval is about ±4 points
  at 90–94%. The pooled clear difference (469 vs 468 of 512) is one episode; the table shows
  parity, not a win. The zero-death difference (344 vs 369, p = 0.047) is at the border of
  significance and is the one clear negative in the final numbers.
- **The leaf value is still the limit.** `cards` is a first-order 39-feature logit correction
  fitted on noisy-actor data; it over-values cards in hand at the top of the range (leaf P(win)
  about 0.99 with any card) and cannot see the shop, won coins, level-ups or tempo. The critic
  leaf is better founded but was slower and did not clear more in pick scope. Neither gave a
  gain over `W` in pick scope; in trick scope both misprice the hand (one spends cards too
  cheaply, the other hoards them).
- **`ValueNet` is a turn-start predictor.** `value_v2` reached val Brier 0.1652, accuracy 0.760,
  AUC 0.754 on 22 held-out episodes. It is used only at the win and bust ends of the round and to
  price the victory coins of an immediate win; its in-round gradients are inverted.
- **`reflux-search` is a negative result, kept as a working tool.** The agent, its budget and its
  node cap are implemented and tested; every measured budget curve says that exact trick search
  with these leaves loses clear rate. The default budget is 0 (off), so `reflux-search` equals
  `reflux` unless `REFLUX_BUDGET_MS` is set.
- **Approximations.** As before: `WinNow` leaves do not simulate level-ups or purchases; `Bust`
  leaves retry the round with one life fewer at the root coin count; Resetting Shot never rolls
  itself. `reflux-full` was not rerun at 64 seeds; its board and discard paths are unchanged.
- **Hardware.** No CUDA search, no TPU code. The `reflux` agents are CPU-only by design.
- **Live in-match check is still owed.** All numbers here come from the vendored fixed-rule
  simulator. The live reader and the live `live --solve` path were not exercised against the
  running game in this phase.

## Sixth phase (2026-12-24 morning): s11 actor, near-bust rollouts, PVI (experiment #8) — candidate reverted

Candidate default (promoted 07:52, reverted 09:22 after the fresh-seed check below): `reflux`
with actor `models/policy_s11.pukey` (`DEFAULT_MODEL_PATH` in `src/campaign/pukey.rs`) and
`REFLUX_ROLLOUT=nearbust` (`DEFAULT_ROLLOUT_TRIGGERS` in `src/campaign/reflux.rs`).
Standard-build paired 256 seeds per column on the tuning ranges, base = fifth-phase default
`reflux3-*`:

| Column | Clears base -> candidate | Only base / only candidate, p | Zero-death base -> candidate | Only base / only candidate, p |
|---|---|---:|---|---:|
| 20000 | 235 -> **236** | 17 / 18, p = 1.000 | 167 -> **184** | 45 / 62, p = 0.122 |
| 9200000 | 234 -> **241** | 14 / 21, p = 0.311 | 177 -> **186** | 49 / 58, p = 0.439 |
| pooled 512 | 469 -> **477** | 31 / 39, p = 0.403 | 344 -> **370** | 94 / 120, p = 0.087 |

Against `pukey-policy` (v9 actor) on the same tuning seeds: clears 477 vs 468, zero-death 370
vs 369. Raw: `benchmarks/raw/reflux4-{20000,9200000}-256.json` + `.log`. The no-flag default
run is identical episode for episode to the candidate run `std-hybs11nb-256` (`--agent reflux
--ckpt models/policy_s11.pukey --env REFLUX_ROLLOUT=nearbust`,
`tools/policy/runs/std-hybs11nb-256.out`).

### Fresh-seed confirmation (08:21-09:12): the win does NOT hold, candidate reverted

Two seed ranges never used for training or for earlier benchmarks: **50000:256**
(50000..50255) and **12300000:256** (12300000..12300255). Training data had covered
30000..30279 (`soft_b/c`) and 40000..40331 (`soft_a/c/d/e`); earlier benchmarks 20000..20255
and 9200000..9200255. The suggested range `40000:256` was NOT used: it contains `soft_c` seeds
40000..40089 and `soft_d` seeds 40200..40289 that trained s7/s11. Standard build, paired 256
seeds per range, same seeds for every agent. "Old default" = the fifth-phase default
(`REFLUX_ROLLOUT=none`, `--model reference/pukey-ai/release-v9/model.pukey`), run on the fresh
ranges too (`benchmarks/raw/reflux3-{50000,12300000}-256.json`).

| Range | Clears: pukey v9 / old default / candidate | Candidate vs pukey v9: only pukey / only cand, p | Candidate vs old default: only old / only cand, p | Zero-death: pukey v9 / old default / candidate | Candidate vs pukey v9: only pukey / only cand, p | Candidate vs old default: only old / only cand, p |
|---|---:|---|---|---:|---|---|
| 50000:256 | 240 / 245 / 235 | 19 / 14, p = 0.487 | 19 / 9, p = 0.087 | 176 / 177 / 167 | 60 / 51, p = 0.448 | 58 / 48, p = 0.382 |
| 12300000:256 | 232 / 236 / 233 | 20 / 21, p = 1.000 | 21 / 18, p = 0.749 | 175 / 160 / 180 | 49 / 54, p = 0.694 | 41 / 61, p = 0.059 |
| fresh pooled, 512 | 472 / 481 / 468 | 39 / 35, p = 0.727 | 40 / 27, p = 0.142 | 351 / 337 / 347 | 109 / 105, p = 0.838 | 99 / 109, p = 0.533 |

Pooled over all four ranges (1024 paired seeds):

| Comparison | Clears | Only a / only b, p | Zero-death | Only a / only b, p |
|---|---|---|---|---|
| pukey v9 -> old default | 940 -> 950 | 24 / 34, p = 0.237 | 720 -> 681 | 175 / 136, p = 0.031 |
| pukey v9 -> candidate | 940 -> 945 | 68 / 73, p = 0.736 | 720 -> 717 | 213 / 210, p = 0.922 |
| old default -> candidate | 950 -> 945 | 71 / 66, p = 0.733 | 681 -> 717 | 193 / 229, p = 0.088 |

Raw: `benchmarks/raw/reflux4-{50000,12300000}-256.json`,
`benchmarks/raw/reflux3-{50000,12300000}-256.json`,
`benchmarks/raw/pukey-policy-{50000,12300000}-256.json` (+ `.log`); run copies in
`tools/policy/runs/fresh-*.json`.

Reading: the candidate **does not hold on fresh seeds**. On the two fresh ranges it is -4
clears and -4 zero-death vs `pukey-policy` (both n.s.), and the old default beats it on both
measures (481 vs 468 clears, 337 vs 347 zero-death). Over all four ranges the candidate is -5
clears and +36 zero-death vs the old default (p = 0.73 / 0.088): it does not beat the old
default on clears, and the zero-death gain is not significant. **The promotion was reverted at
09:22**: `DEFAULT_MODEL_PATH` = `reference/pukey-ai/release-v9/model.pukey` and
`DEFAULT_ROLLOUT_TRIGGERS` = 0 (off) again, `tests/pukey_agent_tests.rs` updated,
`cargo build --release` and `cargo test --release` rerun clean. The 477 vs 469 clears gain on
the tuning ranges is best read as selection noise: the fresh ranges show a reversal of the same
size (-13 clears, p = 0.14). `models/policy_s11.pukey` and `REFLUX_ROLLOUT=nearbust` stay
available by flag.

How the pieces were found. All screens are paired 256 seeds per column unless noted. A `native`
build (`-C target-cpu=native`, about 25x faster: 22 s instead of 13 min per column) changed
decisions on about 90/256 episodes and did NOT predict the standard build for small effects
(s7: +13 pooled clears native, -5 on standard; `nearbust`: +9 native, -3 on standard), so only
standard-build runs were used for decisions.

### Policy fine-tune and PVI

- `tools/policy/data/soft_c` (90 eps, seeds 40000:90, teacher fifth-phase default, 630,692 rows,
  126,580 labeled = 20.1% coverage, cand 2 / rollout 1; old labeler, 4,783 s at 9 jobs).
  `tools/policy/train_soft.py` (tau 2/3, round-uniform, crisis boost 2, clean bonus 0.24):
  s6 = labeled-only, 3 epochs, lr 5e-5, anchor 0.05 (holdout soft CE 0.5235 -> 0.5108); s7 = all
  rows, 2340 steps, lr 5e-5, anchor 0.05 (0.5249 -> 0.5130); s8 = labeled-only, 2818 steps,
  anchor 0.02 (0.5110); s9 = labeled-only, 3757 steps, lr 1e-4, anchor 0.02 (0.5141). Earlier
  s1..s5 and r1..r3 (1-2% labels) had not improved the holdout CE (see the night section).
- `tools/policy/gen3` (batched rollout labeler, native build: 5.5 ms/label at 100% coverage vs
  151 ms/label old): `soft_d` (90 eps, seeds 40200:90, teacher hybrid + s7 actor,
  `REFLUX_OVERRIDDEN=actor`, `--label-every 1 --cand-k 2 --rollout-k 1 --clean-bonus 0.24`,
  625,858 rows, 100% labeled, teacher 79/90 clears, 57/90 zd, 1,005 s at 12 jobs, 491 MB).
  PVI round 1: s10 = init s7, soft_d, 2600 steps, batch 512, lr 5e-5, anchor 0.05 (holdout soft
  CE 0.4925 -> 0.4866, KL 0.0096); s11 = init s7, soft_d, 3120 steps, lr 1e-4, anchor 0.02
  (0.4925 -> 0.4886, KL 0.0149).
- PVI round 2: `soft_e` (32 eps, seeds 40300:32, teacher hybrid + s11, `--label-every 1
  --cand-k 3 --rollout-k 2`, 226,014 rows, 100% labeled, teacher 28/32 clears, 20/32 zd, 801 s at
  10 jobs, 177 MB). s12 = init s11, 1260 steps, lr 5e-5, anchor 0.05 (holdout soft CE 0.4811 ->
  0.4821, KL 0.0016); s13 = init s11, 1680 steps, lr 1e-4, anchor 0.02 (0.4811 -> 0.4836, KL
  0.0034). Neither improved the holdout CE (tiny KL, nearly s11); standard 64-seed screens with
  `nearbust` rollouts (base `arm-ovactor-64` 117 clears / 83 zd; the promoted config scored
  121 / 100): s12 61/49 + 61/44 = 122 clears / 93 zd (col 9200000 tie with the promoted 61, zd
  -7), s13 60/51 + 58/37 = 118 / 88 (col 9200000 -2 clears). Both rejected, no 256 run.
- Standard-build screens (64 seeds per column): pure s11 (base pukey-policy first 64: 56/48 +
  60/47 = 116 clears, 95 zd): 58/44 + 60/47 = 118 clears (p = 0.80), 91 zd; hybrid + s11 actor
  (base `arm-ovactor-64` 57/38 + 60/45 = 117 clears, 83 zd): 58/44 + 61/44 = 119 clears (p = 0.80),
  88 zd; hybrid + s11 + `REFLUX_ROLLOUT=nearbust`: **60/50 + 61/50 = 121 clears (p = 0.42), 100 zd
  (p = 0.033)** -> went to 256 (the promotion above).
- Mixed-data PVI attempt (step 4, after the fresh-seed check): `soft_c + soft_d + soft_e`
  (1,482,564 rows, 978,452 labeled = 66.0%), init s11, lr 2e-5, batch 512, anchor 0.05, 3
  epochs. s14 = all rows, 8700 steps (1,530 s), seed 0: holdout soft CE 0.4836 -> 0.4854, KL
  0.0036. s15 = labeled-only, 5700 steps, seed 1: 0.4835 -> 0.4846, KL 0.0030. Standard 64-seed
  screens with `nearbust` (base `arm-ovactor-64` 117 clears / 83 zd; s11 + `nearbust` scored
  121 / 100): s14 60/53 + 60/44 = 120 clears (p = 0.61) / 97 zd (p = 0.081); s15 61/49 + 60/35 =
  121 clears / 84 zd (p = 0.45 / 1.00). Neither gains over s11 + `nearbust`; both dropped, no
  256 run (raw `tools/policy/runs/std64-hybs{14,15}nb-*`).
- Standard-build 256-seed candidates that failed: pure s7 226/173 + 238/184 = 464 / 357 (vs
  pukey 468 / 369); hybrid + s7 234/156 + 238/163 = 472 / 319 (col 20000 -1, zd -25); hybrid +
  s11 234/170 + 240/174 = 474 / 344 (col 20000 -1); `REFLUX_ROLLOUT=nearbust` alone 229/187 +
  237/176 = 466 / 363 (col 20000 -6); hybrid + s11 + `REFLUX_ROLLOUT=danger` 64 seeds: rejected
  (hybrid + s11 + `doping`/`lowlp` not run on standard).

### Teacher and value-model arms (all failed, native 256 unless noted)

Base for the arm table = native default `reflux` (fifth-phase settings, V9 actor): 232/167 +
233/172 = 465 clears / 339 zd.

| Arm (`--env` on default `reflux`) | 20000 clears / zd | 9200000 clears / zd | Pooled clears / zd | Verdict |
|---|---:|---:|---|---|
| `REFLUX_VALUE_MODEL=models/value_v3.rvw` | 228 / 171 | 233 / 171 | 461 / 342 | no |
| + `REFLUX_PND_WEIGHT=0.05` | 230 / 162 | 232 / 164 | 462 / 326 | no |
| + `REFLUX_PND_WEIGHT=0.10` | 231 / 167 | 230 / 164 | 464 / 331 | no |
| + `REFLUX_POST_GATE=0.005` | 227 / 176 | 232 / 178 | 459 / 354 | no |
| + `REFLUX_POST_GATE=0.01` | 228 / 173 | 235 / 175 | 463 / 348 | tie |
| + `REFLUX_POST_GATE=0.02` | 228 / 171 | 235 / 172 | 463 / 343 | tie |
| `REFLUX_ROLLOUT=lowlp` | 236 / 158 | 238 / 173 | 474 / 331 | no (zd -9 on col 20000) |
| `REFLUX_ROLLOUT=doping` | 232 / 162 | 234 / 172 | 466 / 334 | tie |
| `REFLUX_ROLLOUT=danger` | 236 / 175 | 236 / 186 | 472 / 361 | standard 64: 56/41 + 60/47 = 116 vs 117, rejected |
| `REFLUX_ROLLOUT=nearbust` | 236 / 171 | 238 / 182 | 474 / 353 | standard 256: 466 / 363, rejected alone |
| `REFLUX_LEAF=critic` | 234 / 169 | 235 / 175 | 469 / 344 | small gain, 4-5x cost, not promoted |
| hybrid + s6 actor | 231 / 157 | 236 / 171 | 467 / 328 | no |
| `--agent reflux-pick --ckpt s7.pukey` (hybrid + s7) | 243 / 167 | 241 / 166 | 484 / 333 | standard 256: 472 / 319, rejected |

Details: value model v3 (`models/value_v3.rvw`, `.rvw` v2 two heads `p_clear` and `p_nd` =
P(clear the run with zero busts); 800 eps, 721,561 rows; val `p_clear` BCE 0.4867 (v2 0.4857),
`p_nd` BCE 0.4296, AUC 0.865; life gradient fixed: old `p_clear` LP 3->2 / 2->1 gave +0.0016 /
+0.0019, v3 gives -0.0724 / -0.0725; in-episode probe: old +0.0082 / +0.0037, v3 -0.0498 /
-0.0488). Critic leaf setup cache (39% hits; 33 ms cold -> 0.02 ms warm per decision; one real
episode `REFLUX_LEAF=critic` 122.5 s; batching gives no speedup on Windows). t+1 gate triggers
`doping`, `nearbust`, `danger` (`should_expand_second_turn`), `lowlp`, `neartie`, `all`;
`REFLUX_PND_WEIGHT` (leaf win/bust value `p_clear + beta * p_nd`, bust state `total_busts + 1`)
and `REFLUX_POST_GATE` / `REFLUX_POST_W` (drop a pick override when the refit value model puts
the post-pick state too far below the actor's post-pick state) are knobs, default off.

## Seventh phase (2026-12-24 late morning): zero-death gap, exact `W` leaf (experiment #9)

Shipped default changed: `DEFAULT_LEAF = LeafKind::W` in `src/campaign/reflux.rs` (was
`LeafKind::Cards`). Built 12:01, `cargo test --release` all pass, no-flag default equals the
`REFLUX_LEAF=w` run on 4 of 4 spot-check seeds (70000..70003). The actor (v9-student), margin
0.01, rollouts off (`REFLUX_ROLLOUT` default `none`), `REFLUX_OVERRIDDEN = actor`, macro
off are unchanged.

New fresh ranges used in this phase: 64-seed screens on **60000:64** and **13000000:64**;
paired 256 on **70000:256** and **14000000:256**. All are disjoint from the used ranges
20000..20255, 9200000..9200255, 50000..50255, 12300000..12300255 and from training data
30000..30279 and 40000..40331.

### 64-seed screens (standard build, fresh ranges, base = shipped `cards`-leaf default)

Base (`reflux3` on these seeds, no flags): 60000 **60 / 47** + 13000000 **58 / 37** = **118
clears / 84 zero-death**. Slash = clears / zero-death.

| Arm | Env | 60000 | 13000000 | Pooled clears (only base / arm, p) | Pooled zero-death (only base / arm, p) | Verdict |
|---|---|---:|---:|---|---|---|
| `REFLUX_LIFE_PENALTY` 0.02 | `REFLUX_LIFE_PENALTY=0.02` | 60 / 43 | 57 / 38 | 117 (1 / 0, p = 1.0) | 81 (6 / 3, p = 0.51) | no |
| `REFLUX_LIFE_PENALTY` 0.05 | `REFLUX_LIFE_PENALTY=0.05` | 60 / 47 | 58 / 39 | 118 (0 / 0, p = 1.0) | 86 (5 / 7, p = 0.77) | tie, no |
| `REFLUX_LIFE_PENALTY` 0.1 | `REFLUX_LIFE_PENALTY=0.1` | 60 / 44 | 58 / 42 | 118 (0 / 0, p = 1.0) | 86 (7 / 9, p = 0.80) | tie, no |
| `REFLUX_LIFE_PENALTY` 0.2 | `REFLUX_LIFE_PENALTY=0.2` | 59 / 46 | 57 / 40 | 116 (2 / 0, p = 0.50) | 86 (5 / 7, p = 0.77) | no |
| clean blend `alpha` 0.1 | `REFLUX_CLEAN_ALPHA=0.1` | 60 / 42 | 56 / 33 | 116 (3 / 1, p = 0.63) | 75 (23 / 14, p = 0.19) | no |
| clean blend `alpha` 0.2 | `REFLUX_CLEAN_ALPHA=0.2` | 60 / 42 | 57 / 44 | 117 (2 / 1, p = 1.0) | 86 (17 / 19, p = 0.87) | no |
| clean blend `alpha` 0.3 | `REFLUX_CLEAN_ALPHA=0.3` | 58 / 47 | 60 / 41 | 118 (3 / 3, p = 1.0) | 88 (17 / 21, p = 0.63) | tie, no |
| clean blend `alpha` 0.5 | `REFLUX_CLEAN_ALPHA=0.5` | 58 / 43 | 59 / 46 | 117 (4 / 3, p = 1.0) | 89 (19 / 24, p = 0.54) | no |
| clean blend `alpha` 0.7 | `REFLUX_CLEAN_ALPHA=0.7` | 57 / 46 | 60 / 45 | 117 (5 / 4, p = 1.0) | 91 (16 / 23, p = 0.34) | no |
| last-life margin 0.05 | `REFLUX_LASTLP_MARGIN=0.05` | 60 / 47 | 58 / 38 | 118 (3 / 3, p = 1.0) | 85 (5 / 6, p = 1.0) | tie, no |
| bust gate 0.01 | `REFLUX_BUST_EPS=0.01` | 60 / 47 | 58 / 37 | 118 (0 / 0) | 84 (0 / 0) | bit-identical |
| bust gate 0.02 | `REFLUX_BUST_EPS=0.02` | 60 / 47 | 58 / 37 | 118 (0 / 0) | 84 (0 / 0) | bit-identical |
| `W` leaf, margin 0.005 | `REFLUX_LEAF=w REFLUX_MARGIN=0.005` | 56 / 46 | 61 / 49 | 117 (5 / 4, p = 1.0) | 95 (15 / 26, p = 0.12) | no (col 60000 clears -4) |
| `W` leaf, margin 0.001 | `REFLUX_LEAF=w REFLUX_MARGIN=0.001` | 56 / 43 | 61 / 51 | 117 (5 / 4, p = 1.0) | 94 (15 / 25, p = 0.15) | no (col 60000 clears -4) |
| **`W` leaf, margin 0.01** | `REFLUX_LEAF=w` | 56 / 48 | 60 / 49 | 116 (5 / 3, p = 0.73) | **97** (13 / 26, p = 0.053) | **to 256** |

Screens: `tools/policy/runs/zg64-*.out`, base `zg64-base-{60000,13000000}-64.json`. Reading:
the life penalty, the clean blend, the last-life margin and both gates do not win. `W_clean`
(`src/value_clean.rs`) equals `W` exactly (a solo bust already scores 0 in `W`, a double-bust
draw is not a bust), so `REFLUX_CLEAN_ALPHA` only damps the learned hand-card correction toward
the exact cardless continuation; the generic bust gate changes nothing because the solver's
pick candidates have zero solo-bust delta on picks. The plain `W` leaf gives the only real
zero-death gain (+13 pooled, +12 on column 13000000 with clears +2); its clears loss on column
60000 (-4, p = 0.22) is not significant, so it went to the paired 256 check. New knobs
(`REFLUX_CLEAN_ALPHA`, `REFLUX_LASTLP_MARGIN`, `REFLUX_BUST_EPS`) stay default off.

### Paired 256 on fresh ranges 70000 and 14000000

Same seeds for all agents. Base = shipped `cards`-leaf default (`reflux3-{70000,14000000}-256.json`),
candidate = `W` leaf, margin 0.01 (`reflux5-{70000,14000000}-256.json`), reference = `pukey-policy`
v9 actor (`pukey-policy-{70000,14000000}-256.json`, `--jobs 8`).

| Range | Clears: default / `W` leaf / pukey | `W` leaf vs default: only def / only `W`, p | `W` leaf vs pukey: only pukey / only `W`, p | Zero-death: default / `W` leaf / pukey | `W` leaf vs default: only def / only `W`, p | `W` leaf vs pukey: only pukey / only `W`, p |
|---|---:|---|---|---:|---|---|
| 70000:256 | 236 / **238** / 237 | 5 / 7, p = 0.774 | 9 / 10, p = 1.000 | 171 / **184** / 187 | 32 / 45, p = 0.171 | 45 / 42, p = 0.830 |
| 14000000:256 | 233 / **234** / 232 | 6 / 7, p = 1.000 | 10 / 12, p = 0.832 | 173 / **187** / 179 | 25 / 39, p = 0.103 | 36 / 44, p = 0.434 |
| fresh pooled, 512 | 469 / **472** / 469 | 11 / 14, p = 0.690 | 19 / 22, p = 0.755 | 344 / **371** / 366 | 57 / 84, p = 0.028 | 81 / 86, p = 0.757 |

Reading: the `W` leaf wins clears on both fresh columns (+2, +1; pooled +3, p = 0.69) and
zero-death on both (+13, +14; pooled +27, p = 0.028) against the shipped `cards`-leaf default.
Against `pukey-policy` on the same fresh 512 seeds it leads clears 472 vs 469 (+3, p = 0.76)
and zero-death 371 vs 366 (+5, p = 0.76); column 70000 zero-death is 184 vs pukey 187 (-3, n.s.)
and column 14000000 is 187 vs 179 (+8). Raw: `benchmarks/raw/reflux5-*`, `reflux3-{70000,14000000}-256.json`,
`pukey-policy-{70000,14000000}-256.json` (+ `.log`); run copies `tools/policy/runs/zg256-*`,
logs `zg64-*.out` and `zg256-*.out`.

### Confirmation of the new default on the old 1024 ranges (256 each)

After the promotion the `W`-leaf default (no flags) was rerun on all four previously used
ranges, `--jobs 4` x 4 campaigns in parallel: `reflux5-{20000,9200000,50000,12300000}-256.json`
(run copies `tools/policy/runs/conf5-*`). Same seeds as `reflux3-*` (old `cards`-leaf default),
`pukey-policy-*` and `reflux4-*`.

| Range | Clears: old default / new default / pukey | new vs old: only old / only new, p | new vs pukey: only pukey / only new, p | Zero-death: old / new / pukey | new vs old: only old / only new, p | new vs pukey: only pukey / only new, p |
|---|---:|---|---|---:|---|---|
| 20000:256 | 235 / 232 / 228 | 5 / 2, p = 0.453 | 7 / 11, p = 0.481 | 167 / **185** / 193 | 25 / 43, p = 0.038 | 35 / 27, p = 0.374 |
| 9200000:256 | 234 / 228 / 240 | 15 / 9, p = 0.307 | 21 / 9, p = 0.043 | 177 / 170 / 176 | 36 / 29, p = 0.457 | 46 / 40, p = 0.590 |
| 50000:256 | 245 / 243 / 240 | 5 / 3, p = 0.727 | 5 / 8, p = 0.581 | 177 / **188** / 176 | 30 / 41, p = 0.235 | 35 / 47, p = 0.224 |
| 12300000:256 | 236 / 235 / 232 | 8 / 7, p = 1.000 | 7 / 10, p = 0.629 | 160 / **179** / 175 | 27 / 46, p = 0.034 | 40 / 44, p = 0.744 |
| old pooled, 1024 | 950 / 938 / 940 | 33 / 21, p = 0.134 | 40 / 38, p = 0.910 | 681 / **722** / 720 | 118 / 159, p = 0.016 | 156 / 158, p = 0.955 |
| all paired, 1536 | 1419 / 1410 / 1409 | 44 / 35, p = 0.368 | 59 / 60, p = 1.000 | 1025 / **1093** / 1086 | 175 / 243, p = 0.001 | 237 / 244, p = 0.784 |

Reading: on the old 1024 ranges the `W` leaf holds the zero-death gain (722 vs old-default 681,
p = 0.016; vs pukey 720, p = 0.96) but gives up the old default's clears margin: clears are
lower on every one of the four columns (-3, -6, -2, -1; pooled -12, p = 0.13, not significant)
and level with pukey (938 vs 940; all 1536 paired seeds 1410 vs 1409, p = 1.0). Zero-death
against pukey is level on the old ranges (722 vs 720) and +7 over all 1536 seeds (1093 vs 1086,
p = 0.78). Combined over the 6 ranges: old `cards` default 1419 / 1025, `W`-leaf default
1410 / 1093, pukey-policy 1409 / 1086.

### Research N screens (single-bust causes in `docs/IDEAS_PUKEY_STRATEGY_V3.md`, evening section)

New knobs in `src/campaign/reflux.rs` / `rollout_gate.rs` / `pukey.rs`, all default off: N1
`REFLUX_T1_GATE` (`T1Gate` in `rollout_gate.rs`, with `REFLUX_T1_K` default 4, `REFLUX_T1_MIN`
default 0.0; near-bust t+1 pick lookahead in `danger_state`), N4 `REFLUX_PRIOR_K` (threshold
`max(margin, k * log(pi0(actor)/pi0(best)))`, `greedy_action_logprobs`), N2 `REFLUX_BELL_MARGIN`
(extra margin for Bell-of-Confusion picks), N3 `REFLUX_TIE_BUST` (EV-tie lower-bust tie-break).
Screens: standard build, fresh ranges **80000:64** and **15000000:64**, base = shipped `W`-leaf
default (`zg64b-base-{80000,15000000}-64.json`): 80000 **56 / 47**, 15000000 **56 / 45** =
**112 clears / 92 zero-death**.

| Arm | Env | 80000 | 15000000 | Pooled clears (only base / arm, p) | Pooled zero-death (only base / arm, p) | Verdict |
|---|---|---:|---:|---|---|---|
| **N1 t+1 lookahead** | `REFLUX_T1_GATE=1` | **61 / 54** | **59 / 49** | **120** (6 / 14, p = 0.115) | **103** (13 / 24, p = 0.099) | **to 256** |
| N4 prior ratio k = 0.08 | `REFLUX_PRIOR_K=0.08` | 55 / 42 | 58 / 46 | 113 (4 / 5, p = 1.000) | 88 (16 / 12, p = 0.572) | no |
| N2 Bell margin 0.05 | `REFLUX_BELL_MARGIN=0.05` | 56 / 48 | 56 / 43 | 112 (0 / 0, p = 1.0) | 91 (4 / 3, p = 1.000) | no |
| N3 tie-bust eps 0.005 | `REFLUX_TIE_BUST=0.005` | 57 / 47 | 56 / 45 | 113 (0 / 1, p = 1.0) | 92 (0 / 0, p = 1.0) | no |

Reading: only N1 wins clears and zero-death on both columns; it adds about 17% wall time on
picks inside the danger gate (466 s vs 400 s for 64 seeds at `--jobs 4`, 4 arms in parallel).
N4 with k = 0.08 changes almost every episode (58 of 64 seeds on 80000) and loses on 80000.
N2 only moves picks when a Bell-mode override has delta between 0.01 and 0.05; it never changes
a clear on these seeds and zero-death is flat. N3 changes 1 seed out of 128 (+1 clear, 0
zero-death), consistent with the observed pick candidates having zero solo-bust spread.
Screens: `tools/policy/runs/zg64b-*.out`; knobs: `zg64b-{t1,prior08,bell05,tieb05}-{80000,15000000}-64.json`.

### N1 paired 256 on fresh ranges 90000 and 16000000

Same seeds. Base = shipped `W`-leaf default (`benchmarks/raw/reflux5-{90000,16000000}-256.json`),
candidate = `REFLUX_T1_GATE=1` (`benchmarks/raw/reflux6-t1-{90000,16000000}-256.json`; run copies
`tools/policy/runs/zg256b-*`), four campaigns in parallel at `--jobs 4`, 12:57-13:31.

| Range | Clears: default / T1 | only default / only T1, p | Zero-death: default / T1 | only default / only T1, p |
|---|---:|---|---:|---|
| 90000:256 | 231 / **240** | 10 / 19, p = 0.136 | 181 / **197** | 35 / 51, p = 0.105 |
| 16000000:256 | **232** / 231 | 13 / 12, p = 1.000 | 178 / **184** | 41 / 47, p = 0.594 |
| fresh pooled, 512 | 463 / **471** | 23 / 31, p = 0.341 | 359 / **381** | 76 / 98, p = 0.111 |

Reading: T1 raises pooled clears (+8, n.s.) and zero-death (+22, n.s.) on the fresh 512 seeds
and zero-death on both columns (+16, +6), but it loses 1 clear on column 16000000 (231 vs 232,
p = 1.0). It therefore does not meet the promotion rule (win clears on both columns without
losing zero-death) and is **not promoted**: `REFLUX_T1_GATE` stays default off. The new `W`-leaf
default on these fresh ranges: 90000 231 / 181, 16000000 232 / 178. `pukey-policy` (v9 actor,
`--jobs 8` each, finished 13:46) on the same fresh 512 seeds: 90000 234 / 180, 16000000 235 / 198
= 469 / 378; T1 vs pukey 512 pooled: clears 471 vs 469 (25 / 27, p = 0.890), zero-death 381 vs
378 (88 / 91, p = 0.881).

### New default at 13:50: all paired 256 ranges (standard build)

| Range | `W` leaf clears / zero-death | pukey-policy clears / zero-death | old `cards` default clears / zero-death |
|---|---:|---:|---:|
| 20000:256 | 232 / 185 | 228 / 193 | 235 / 167 |
| 9200000:256 | 228 / 170 | 240 / 176 | 234 / 177 |
| 50000:256 | 243 / 188 | 240 / 176 | 245 / 177 |
| 12300000:256 | 235 / 179 | 232 / 175 | 236 / 160 |
| 70000:256 | 238 / 184 | 237 / 187 | 236 / 171 |
| 14000000:256 | 234 / 187 | 232 / 179 | 233 / 173 |
| 90000:256 | 231 / 181 | 234 / 180 | — |
| 16000000:256 | 232 / 178 | 235 / 198 | — |
| old 1024 pooled | 938 / 722 | 940 / 720 | 950 / 681 |
| fresh 1024 pooled (4 ranges) | 935 / 730 | 938 / 744 | not run |
| 1536 pooled (old + 70000/14000000) | 1410 / 1093 | 1409 / 1086 | 1419 / 1025 |
| all 2048 pooled | 1873 / 1452 | 1878 / 1464 | — |

Paired all 2048: `W` leaf vs pukey clears 1873 vs 1878 (only pukey 83 / only `W` 78, p = 0.753),
zero-death 1452 vs 1464 (323 / 311, p = 0.662); vs old `cards` default over 1536: clears 1410 vs
1419 (44 / 35, p = 0.368), zero-death 1093 vs 1025 (175 / 243, p = 0.001).

### Turn 2: `REFLUX_T1_MIN` and N4 screens on fresh 250000 and 260000

Standard build, 64 seeds on fresh ranges **250000:64** and **260000:64** (never used before),
base = shipped `W`-leaf default (`n64c-base-{250000,260000}-64.json`): 250000 **61 / 48**,
260000 **59 / 48** = **120 clears / 96 zero-death**. Six arms in parallel at `--jobs 3` (18
threads), run copies `tools/policy/runs/n1c-*`, logs `n1c-*.out`.

| Arm | Env | 250000 | 260000 | Pooled clears (only base / arm, p) | Pooled zero-death (only base / arm, p) | Verdict |
|---|---|---:|---:|---|---|---|
| N1, `T1_MIN` 0.0 | `REFLUX_T1_GATE=1` | 62 / 54 | 58 / 51 | 120 (5 / 5, p = 1.000) | **105** (15 / 24, p = 0.200) | no screen winner (clears +1 / -1); stays the N1 config |
| N1, `T1_MIN` 0.5 | `REFLUX_T1_GATE=1 REFLUX_T1_MIN=0.5` | 59 / 40 | 62 / 50 | 121 (4 / 5, p = 1.000) | 90 (25 / 19, p = 0.451) | no (clears -2, zd -8 on 250000) |
| N1, `T1_MIN` 0.75 | `REFLUX_T1_GATE=1 REFLUX_T1_MIN=0.75` | 61 / 42 | 62 / 49 | 123 (2 / 5, p = 0.453) | 91 (23 / 18, p = 0.533) | no (zd -6 on 250000) |
| N1, `T1_MIN` 1.0 | `REFLUX_T1_GATE=1 REFLUX_T1_MIN=1.0` | 62 / 42 | 62 / 49 | 124 (1 / 5, p = 0.219) | 91 (23 / 18, p = 0.533) | no (clears +1 / +3 both columns, but zd -6 on 250000) |
| N4, k = 0.02 | `REFLUX_PRIOR_K=0.02` | 61 / 45 | 58 / 42 | 119 (1 / 0, p = 1.000) | 87 (12 / 3, p = 0.035) | no, drop (zero-death worse) |
| N4, k = 0.04 | `REFLUX_PRIOR_K=0.04` | 62 / 42 | 60 / 48 | 122 (0 / 2, p = 0.500) | 90 (16 / 10, p = 0.327) | no, drop (zd -6 on 250000) |

Reading: no `REFLUX_T1_MIN` value wins clears on both columns without losing zero-death: 0.5
loses clears and zero-death on 250000, 0.75 and 1.0 lose zero-death on 250000, and 1.0's clears
gain (+3 pooled) comes with zero-death -5 pooled. N1 with `REFLUX_T1_MIN=0.0` therefore goes
into the 1024-seed paired test. N4 fails again at both values: k = 0.02 has zero-death 87 vs
96 (p = 0.035) and k = 0.04 loses 6 zero-death on 250000, so N4 is dropped. Across all fresh
64-seed screens (80000, 15000000, 250000, 260000; 256 seeds) N1 `T1_MIN=0.0` is 240 clears /
208 zero-death vs base 232 / 188 (+8 clears, +20 zero-death).

## Eighth phase (2026-12-24 afternoon): near-bust `t+1` pick lookahead (N1, experiment #10)

Shipped default changed: `REFLUX_T1_GATE` default 0 -> 1 in `RefluxAgent::make()`
(`src/campaign/reflux.rs`; `REFLUX_T1_K` = 4, `REFLUX_T1_MIN` = 0.0; `REFLUX_T1_GATE=0`
restores the previous default). Leaf exact cardless `W`, actor v9, margin 0.01, rollouts off.
Standard release built 15:48; `cargo test --release` rc = 0 (25 test suites ok, 0 failed,
`tools/policy/runs/cargo_test_zg.log`); no-flag default equals the `n1c-t1` standard run on
spot seeds 210000-210003 (4 / 4 identical: cleared, zero-death, round, lp, max_lp, busts,
turns, decisions).

What it does (`T1Gate`, `src/campaign/rollout_gate.rs`): at a single-slot `SelectGlass` pick in
`danger_state` (`lp == 0`, pending Doping / Doping in hand at >= half max, player + 6 >= max,
Femme + 15 >= max) where the solver's slot differs from the actor's, each leg applies the pick
with the same CRN RNG seed, walks to the next-turn state with the greedy actor (non-combat
phases stepped through, at most 24 steps), and scores it with pukey's 4-head critic utility
`5 v_round + 0.5 v_rounds + 25 p_clear + 6 p_nd`; a non-fatal bust scores the critic utility
with `p_nd = 0` minus 2, a fatal bust or lost run -100, a round win 5 + 25 + 6 [no busts]. The
mean difference (solver slot minus actor slot) over `REFLUX_T1_K` = 4 pairs >= `REFLUX_T1_MIN`
(0.0) plays the solver slot. Cost: about +17% wall time on pick-heavy runs (64-seed screen
466 s vs 400 s at `--jobs 4`).

Screens (standard, fresh ranges, base = `W`-leaf default): 80000:64 and 15000000:64 (base
112 / 92) gave N1 120 / 103 (clears p = 0.115, zd p = 0.099; clears +5 / +3 and zd +7 / +4 on
the two columns). A 256 check on fresh 90000 and 16000000 gave 240/197 + 231/184 = 471 / 381
vs base 231/181 + 232/178 = 463 / 359 (clears +9 / -1, zd +16 / +6; pooled p = 0.34 / 0.11):
not promoted then because it lost 1 clear on 16000000. `REFLUX_T1_MIN` sweep on fresh
250000:64 and 260000:64 (base 120 / 96): 0.0 = 120 / 105; 0.5 = 121 / 90; 0.75 = 123 / 91;
1.0 = 124 / 91 (clears +1 and +3 but zero-death -6 on 250000). No value won clears on both
columns without losing zero-death, so 0.0 stayed the N1 config. N4 `REFLUX_PRIOR_K` 0.02 =
119 / 87 (zd worse, p = 0.035) and 0.04 = 122 / 90 (zd -6 on 250000) both failed after 0.08
failed earlier: N4 is dropped. N2 (`REFLUX_BELL_MARGIN` 0.05) and N3 (`REFLUX_TIE_BUST` 0.005)
stay default off.

### Paired 1024 on fresh ranges 210000, 220000, 230000, 240000

Same seeds for all agents; base = `W`-leaf default (`benchmarks/raw/reflux5-{210000..240000}-256.json`),
candidate = N1 (`REFLUX_T1_GATE=1`, `REFLUX_T1_MIN=0.0`;
`benchmarks/raw/reflux6-{210000..240000}-256.json`), pukey-policy v9 actor
(`benchmarks/raw/pukey-policy-{210000..240000}-256.json`). Base and candidate: 4 campaigns x
`--jobs 4`, 14:23-15:22; pukey: 4 campaigns x `--jobs 4`, 15:22-15:46. Run copies `n1c-*`.

| Range | Clears: default / N1 / pukey | N1 vs default: only def / only N1, p | N1 vs pukey: only pukey / only N1, p | Zero-death: default / N1 / pukey | N1 vs default: only def / only N1, p | N1 vs pukey: only pukey / only N1, p |
|---|---:|---|---|---:|---|---|
| 210000:256 | 237 / **243** / 231 | 11 / 17, p = 0.345 | 9 / 21, p = 0.043 | 183 / **186** / 179 | 43 / 46, p = 0.832 | 40 / 47, p = 0.520 |
| 220000:256 | 236 / **237** / 234 | 12 / 13, p = 1.000 | 12 / 15, p = 0.701 | 188 / **195** / 188 | 36 / 43, p = 0.500 | 39 / 46, p = 0.515 |
| 230000:256 | 225 / **240** / 232 | 12 / 27, p = 0.024 | 10 / 18, p = 0.185 | 172 / 184 / **189** | 41 / 53, p = 0.256 | 47 / 42, p = 0.672 |
| 240000:256 | 232 / **242** / 235 | 8 / 18, p = 0.076 | 6 / 13, p = 0.167 | 192 / **196** / 189 | 44 / 48, p = 0.755 | 37 / 44, p = 0.505 |
| pooled 1024 | 930 / **962** / 932 | 43 / 75, p = 0.0041 | 37 / 67, p = 0.0042 | 735 / **761** / 745 | 164 / 190, p = 0.184 | 163 / 179, p = 0.417 |

Reading: N1 wins clears on all four columns against the default (+6, +1, +15, +10; pooled +32,
p = 0.004) and zero-death on all four (+3, +7, +12, +4; pooled +26, p = 0.18) - the promotion
rule is met. Against `pukey-policy` on the same 1024 seeds N1 leads clears 962 vs 932 (+30,
p = 0.004; clears up on all four columns: +12, +3, +8, +7) and zero-death 761 vs 745 (+16,
p = 0.42; 3 of 4 columns up, 230000 is -5). The old `W`-leaf default without T1 is level with
pukey on these seeds: clears 930 vs 932 (p = 0.92), zero-death 735 vs 745 (p = 0.61). Across
all fresh paired seeds for N1 (64-seed screens 80000, 15000000, 250000, 260000 = 256 seeds;
the 512 seeds on 90000/16000000; the 1024 seeds here): clears 1673 vs default 1625 (+48),
zero-death 1350 vs 1282 (+68).

## Speed edits S1-S3 (2026-12-24 late afternoon, same default, picks bit-identical)

Speed-only work on the shipped N1 default (leaf exact cardless `W`, T1 gate on, v9 actor). No
behavior change; proved on fresh timing range **270000:16** (16 seeds, `--jobs 8`, 16-core
machine, alternating rounds):

- **S1 - one actor forward per decision** (`src/campaign/pukey.rs::greedy_action_masked`,
  `src/campaign/reflux.rs`): `choose_pick` and `choose_trick` cache the actor's greedy action in
  `RefluxAgent::last_actor_action`; `act`'s fallback reuses it, and the remaining fallback
  calls use the mask already computed by `act`. The old `actor_action` helper is removed.
  Proof: 16 / 16 episodes identical to the pre-S1 run on every field (cleared, zero-death,
  round, lp, max_lp, busts, turns, decisions); `REFLUX_DEBUG` pick/T1 lines on seeds
  270000-270003 identical as a multiset (2756 lines).
- **S2 - skip the pick solver when there is no choice** (`src/campaign/reflux.rs::act`):
  `slot_signature` (glass intact/opened/mult, first-pick flag, quantized slot drink
  distribution) detects a shelf where all legal slots are alike; a single legal slot returns
  directly. Skips only when the T1 gate cannot fire and the state is not an overridden belief,
  so the actor's pick is unchanged. Proof: 16 / 16 episodes identical; 4 debug seeds: 832 skips
  of 2756 pick decisions (30.2%), 2088 `DBG PICK` lines vs 2756, all remaining lines identical.
- **S3 - dedup exchangeable pick candidates in the solver** (`src/solver.rs` `mask_swap_perm`,
  `masks_exchangeable`, `push_pick_masks`; `pick_candidates_dedup`,
  `pick_candidates_worlds_dedup`): slot sets whose joint world multiset is invariant under the
  slot permutation (and same intact/opened/mult bits per mapped slot) share one solve; the
  candidate rows are copied to each legal slot set. Dedup is off at picks where T1 can fire
  (T1 reads the first candidate's slot at exact-EV ties) and at overridden states; when the
  deduplicated solve would override, the solve is repeated without dedup with the same value
  object so the original floating-point slot choice at equal-EV ties is reproduced.
  Proof: 16 / 16 episodes identical; 4 debug seeds (jobs 1) vs S2: 2214 pick/T1 lines, 0 field
  mismatches, all 116 override picks identical, 10 non-override picks where the printed
  first-candidate slot label changed among equal-EV exchangeable slots (same actor slot, no
  override); 775 of 2088 solved picks reused one of three candidates, 105 override picks
  re-solved without dedup.

Timing (fresh range **270000:16**, `--jobs 8`, alternating rounds; per-episode `wall_ms` mean):

| Agent / build | Rounds | Mean ms/ep | SD | Median ms/ep | vs pre-S1 |
|---|---:|---:|---:|---:|---:|
| pre-S1 default (`tools/policy/runs/speed/pre-s1.exe`) | 5 | 13,278 | 315 | 16,879 | - |
| S1+S2 (`speed/s2.exe`) | 8 | 11,892 | 170 | 15,117 | -10.4% (-1,386 ms) |
| S1+S2+S3 final (paired rounds r6-r8) | 3 | 11,881 | 216 | 14,784 | -10.5% (-1,397 ms) |
| `pukey-policy` (v9 actor) | 5 | 11,061 | 71 | 14,129 | - |

S1 alone was measured by one run before S2: 12,457 -> 12,085 ms/ep (noisy). S1+S2 over 8
rounds: 13,278 -> 11,892 ms/ep (-10.4%). S3 on paired rounds r6-r8: S2 11,829 ms vs S3 11,881
ms (-52 ms / -0.4%), neutral within the run-to-run SD (170-216 ms): the dedup saved one
candidate solve on 775 of 2088 solved picks (4 seeds) but the exact re-solve on 105 override
picks offsets most of it. All reflux builds clear 12 / 16 with 12 zero-death on these seeds
(identical episodes, 6120.8 decisions/ep); pukey clears 12 / 16 with 10 zero-death (6001.5
decisions/ep). Final default is 820 ms/ep (+7.4%) slower than pukey-policy on these 16 seeds
(was +2,217 ms / +20.0% before S1-S3). Raw copies: `benchmarks/raw/speed-*`; run files
`tools/policy/runs/speed/time-*`, debug `speed/s2-dbg1.err` and `speed/s3b-dbg1.err`.

## K=2 lookahead cost test (2026-12-25, not promoted)

Tested the cheaper near-bust lookahead from `docs/IDEAS_PUKEY_STRATEGY_V3.md` section 2
(variant A): `REFLUX_T1_K=2` instead of the default 4, on the shipped N1 default (leaf exact
cardless `W`, T1 gate on, v9 actor). Instrumentation added first: `T1Gate::stats()` now returns
`(critic forwards, compares, greedy actor steps in the legs)` and with `REFLUX_DEBUG=1` each
episode prints `DBG T1STATS compares=... evals=... steps=...` when the agent is dropped. The
release was rebuilt 16:50 with the counters only; the default stays `REFLUX_T1_K=4` and the
default path is unchanged (spot seeds 540000-540001 identical to the pre-counter default
2 / 2; `cargo test --release` rc = 0, 25 suites ok, 0 failed,
`tools/policy/runs/cargo_test_zg.log`).

Probe: fresh range **540000:64**, `--jobs 16` (same 16-worker protocol as the 1024-seed N1
measurement), both arms on the same seeds, 3 clean paired rounds plus one debug round for the
stats:

| Arm | Mean ms/ep (3 rounds) | ms/decision | Clears / zero-death | Decisions/ep | `T1Gate::stats()` per episode |
|---|---:|---:|---:|---:|---|
| default K=4 | 25,029 (25,046 / 24,992 / 25,049) | 3.218 | 59 / 43 | 7,777.7 | compares 38.39, evals 237.73, steps 287.66 |
| `REFLUX_T1_K=2` | 24,858 (24,776 / 24,707 / 25,092) | 3.142 | 60 / 50 | 7,911.6 | compares 40.02, evals 122.86, steps 139.02 |

Stats detail (debug round, per episode): K=4 307.1 legs/ep, 0.94 actor steps/leg, 6.19 critic
evals/compare; K=2 160.1 legs/ep, 0.87 steps/leg, 3.07 evals/compare. Both arms play the same
trajectories in the debug and clean rounds (clears, zero-death and decisions match exactly).

Verdict: **bar broken - mean episode wall did not drop by 0.4 s/ep; K=4 stays the default.**

- Speed wall bar (>= 0.4 s/ep): clean paired drops 0.271 / 0.284 / -0.043 s/ep, mean **0.171
  s/ep** (the single debug round showed 0.410 s/ep, but debug printing added more to K=4 than
  to K=2: 25,455 vs 25,029 ms/ep for K=4). Fail.
- ms/decision bar (<= 3.59): **3.142** <= 3.59 (from 3.218, -2.4%). Pass.
- Why the wall drop is small: K=2 halves the per-compare work (critic evals -48%, actor steps
  -52%) and drops ms/decision by 2.4%, but on these 64 seeds it changed 3 clears and 15
  zero-death results (59 -> 60 clears, 43 -> 50 zero-death), adding 133.9 decisions/ep (+1.7%,
  about +0.42 s/ep). The direct saving is ~0.58 s/ep at equal decisions; the longer episodes
  absorb about two thirds of it.
- The 500000:256 screen and the 1024 confirm set were not run because the speed bar failed
  (fail rule: keep K=4 and stop); the planned script is
  `tools/policy/runs/speed2/run_k2_1024.sh`.

Raw: `benchmarks/raw/speed2-*`; runs, logs and the debug stats in
`tools/policy/runs/speed2/`.

## Reproduce

From the project root (`cargo build --release` first):

```bash
# CURRENT default (seventh phase: exact W leaf, v9 actor, rollouts off), 256 seeds on fresh ranges
# (the low jobs count is because 4 campaigns ran in parallel; alone use --jobs 14)
target/release/reflux-solver.exe campaign --seeds 70000:256    --agent reflux --jobs 4 --verbose --json benchmarks/raw/reflux5-70000-256.json
target/release/reflux-solver.exe campaign --seeds 14000000:256 --agent reflux --jobs 4 --verbose --json benchmarks/raw/reflux5-14000000-256.json
# N1 paired 256 (fresh 90000 and 16000000, base zg256b-base-*, candidate REFLUX_T1_GATE=1; 4 processes at --jobs 4)
#   base:  target/release/reflux-solver.exe campaign --seeds 90000:256 --agent reflux --jobs 4 --verbose --json tools/policy/runs/zg256b-base-90000-256.json
#   cand:  py -3 tools/policy/eval_harness.py --agent reflux --tag zg256b-t1 --n 256 --seeds 90000 --jobs 4 --base tools/policy/runs/zg256b-base-90000-256.json --env REFLUX_T1_GATE=1
#   pukey reference on the same fresh ranges: for c in 90000 16000000; do target/release/reflux-solver.exe campaign --seeds $c:256 --agent pukey-policy --model reference/pukey-ai/release-v9/model.pukey --jobs 8 --verbose --json benchmarks/raw/pukey-policy-$c-256.json; done
# research N screens (fresh 80000 and 15000000, base zg64b-base-*, 4 arms in parallel at --jobs 4)
#   arms: REFLUX_T1_GATE=1, REFLUX_PRIOR_K=0.08, REFLUX_BELL_MARGIN=0.05, REFLUX_TIE_BUST=0.005
#   via: py -3 tools/policy/eval_harness.py --agent reflux --tag t --n 64 --seeds 80000,15000000 --jobs 4 --base 'tools/policy/runs/zg64b-base-{col}-64.json' --env KEY=VALUE
# eighth-phase N1 promotion: fresh 1024 test on 210000, 220000, 230000, 240000 (base, N1, pukey; 4 campaigns x jobs 4)
for c in 210000 220000 230000 240000; do target/release/reflux-solver.exe campaign --seeds $c:256 --agent reflux --jobs 4 --verbose --json benchmarks/raw/reflux5-$c-256.json; done
for c in 210000 220000 230000 240000; do REFLUX_T1_GATE=1 target/release/reflux-solver.exe campaign --seeds $c:256 --agent reflux --jobs 4 --verbose --json benchmarks/raw/reflux6-$c-256.json; done
for c in 210000 220000 230000 240000; do target/release/reflux-solver.exe campaign --seeds $c:256 --agent pukey-policy --model reference/pukey-ai/release-v9/model.pukey --jobs 4 --verbose --json benchmarks/raw/pukey-policy-$c-256.json; done
#   (now the no-flag default is the N1 default: REFLUX_T1_GATE=0 restores the plain W-leaf run)
# confirmation of the W-leaf default on the old 1024 ranges (4 campaigns in parallel at --jobs 4)
for c in 20000 9200000 50000 12300000; do target/release/reflux-solver.exe campaign --seeds $c:256 --agent reflux --jobs 4 --verbose --json benchmarks/raw/reflux5-$c-256.json; done
# fifth-phase default (cards leaf) on the same fresh ranges: add REFLUX_LEAF=cards
target/release/reflux-solver.exe campaign --seeds 70000:256    --agent reflux --jobs 4 --verbose --json benchmarks/raw/reflux3-70000-256.json
target/release/reflux-solver.exe campaign --seeds 14000000:256 --agent reflux --jobs 4 --verbose --json benchmarks/raw/reflux3-14000000-256.json
# pukey-policy reference on the same fresh ranges (jobs 8)
target/release/reflux-solver.exe campaign --seeds 70000:256    --agent pukey-policy --model reference/pukey-ai/release-v9/model.pukey --jobs 8 --verbose --json benchmarks/raw/pukey-policy-70000-256.json
target/release/reflux-solver.exe campaign --seeds 14000000:256 --agent pukey-policy --model reference/pukey-ai/release-v9/model.pukey --jobs 8 --verbose --json benchmarks/raw/pukey-policy-14000000-256.json
# seventh-phase 64-seed screens (fresh ranges 60000 and 13000000, base zg64-base-*)
#   arms: REFLUX_LIFE_PENALTY=0.02|0.05|0.1|0.2, REFLUX_CLEAN_ALPHA=0.1|0.2|0.3|0.5|0.7,
#   REFLUX_LASTLP_MARGIN=0.05, REFLUX_BUST_EPS=0.01|0.02, REFLUX_LEAF=w (REFLUX_MARGIN=0.001|0.005|0.01)
#   via: py -3 tools/policy/eval_harness.py --agent reflux --tag t --n 64 --seeds 60000,13000000 --jobs 5 --base 'tools/policy/runs/zg64-base-{col}-64.json' --env KEY=VALUE
# fourth-phase default (cards leaf, v9 actor, rollouts off), 256 seeds on 20000 and 9200000
target/release/reflux-solver.exe campaign --seeds 20000:256   --agent reflux --jobs 14 --verbose --json benchmarks/raw/reflux3-20000-256.json
target/release/reflux-solver.exe campaign --seeds 9200000:256 --agent reflux --jobs 14 --verbose --json benchmarks/raw/reflux3-9200000-256.json
# sixth-phase candidate (reverted 2026-12-24): add --model models/policy_s11.pukey and REFLUX_ROLLOUT=nearbust
REFLUX_ROLLOUT=nearbust target/release/reflux-solver.exe campaign --seeds 20000:256   --agent reflux --model models/policy_s11.pukey --jobs 14 --verbose --json benchmarks/raw/reflux4-20000-256.json
REFLUX_ROLLOUT=nearbust target/release/reflux-solver.exe campaign --seeds 9200000:256 --agent reflux --model models/policy_s11.pukey --jobs 14 --verbose --json benchmarks/raw/reflux4-9200000-256.json
# fresh-seed confirmation (2026-12-24, standard build): candidate / old default / pukey v9
REFLUX_ROLLOUT=nearbust target/release/reflux-solver.exe campaign --seeds 50000:256    --agent reflux --model models/policy_s11.pukey --jobs 14 --verbose --json benchmarks/raw/reflux4-50000-256.json
REFLUX_ROLLOUT=nearbust target/release/reflux-solver.exe campaign --seeds 12300000:256 --agent reflux --model models/policy_s11.pukey --jobs 14 --verbose --json benchmarks/raw/reflux4-12300000-256.json
REFLUX_ROLLOUT=none     target/release/reflux-solver.exe campaign --seeds 50000:256    --agent reflux --jobs 14 --verbose --json benchmarks/raw/reflux3-50000-256.json
REFLUX_ROLLOUT=none     target/release/reflux-solver.exe campaign --seeds 12300000:256 --agent reflux --jobs 14 --verbose --json benchmarks/raw/reflux3-12300000-256.json
target/release/reflux-solver.exe campaign --seeds 50000:256    --agent pukey-policy --model reference/pukey-ai/release-v9/model.pukey --jobs 8 --verbose --json benchmarks/raw/pukey-policy-50000-256.json
target/release/reflux-solver.exe campaign --seeds 12300000:256 --agent pukey-policy --model reference/pukey-ai/release-v9/model.pukey --jobs 8 --verbose --json benchmarks/raw/pukey-policy-12300000-256.json
# sixth-phase training / PVI tools (GPU venv): tools/policy/train_soft.py, tools/policy/gen3 (native), tools/policy/eval_harness.py

# speed timing on the fresh timing range 270000:16 (--jobs 8, alternating builds; S2/S3 binaries in tools/policy/runs/speed/)
target/release/reflux-solver.exe campaign --seeds 270000:16 --agent reflux --jobs 8 --json tools/policy/runs/speed/time-s3b-r6.json
target/release/reflux-solver.exe campaign --seeds 270000:16 --agent pukey-policy --jobs 8 --json tools/policy/runs/speed/time-pukey-r1.json
# identity check (debug): REFLUX_DEBUG=1 ... --seeds 270000:4 --agent reflux --jobs 1 2> dbg.err; compare DBG PICK / DBG T1 lines

# pure actor (v9-student) on 256 seeds, 8 jobs
target/release/reflux-solver.exe campaign --seeds 20000:256   --agent pukey-policy --model reference/pukey-ai/release-v9/model.pukey --jobs 8  --verbose --json benchmarks/raw/pukey-policy-20000-256.json
target/release/reflux-solver.exe campaign --seeds 9200000:256 --agent pukey-policy --model reference/pukey-ai/release-v9/model.pukey --jobs 8  --verbose --json benchmarks/raw/pukey-policy-9200000-256.json

# hybrid agent (defaults: cards leaf, margin 0.01, budget 0), 256 seeds, 15 jobs
target/release/reflux-solver.exe campaign --seeds 20000:256   --agent reflux --jobs 15 --verbose --json benchmarks/raw/reflux-20000-256.json
target/release/reflux-solver.exe campaign --seeds 9200000:256 --agent reflux --jobs 15 --verbose --json benchmarks/raw/reflux-9200000-256.json

# current binary (third phase, #4 fixes), 256 seeds; first column ran at 12 jobs, second at 15
target/release/reflux-solver.exe campaign --seeds 20000:256   --agent reflux --jobs 12 --verbose --json benchmarks/diag/tune/macro-final-20000-256.json
target/release/reflux-solver.exe campaign --seeds 9200000:256 --agent reflux --jobs 15 --verbose --json benchmarks/diag/tune/macro-final-9200000-256.json
# copies: benchmarks/raw/reflux2-20000-256.json and benchmarks/raw/reflux2-9200000-256.json
py -3 tools/tune/paired_detail.py benchmarks/raw/pukey-policy-20000-256.json benchmarks/raw/reflux2-20000-256.json benchmarks/raw/pukey-policy-9200000-256.json benchmarks/raw/reflux2-9200000-256.json

# same with the search scope (default budget 0: plays like reflux)
target/release/reflux-solver.exe campaign --seeds 20000:256   --agent reflux-search --jobs 15 --verbose --json benchmarks/raw/reflux-search-20000-256.json
target/release/reflux-solver.exe campaign --seeds 9200000:256 --agent reflux-search --jobs 15 --verbose --json benchmarks/raw/reflux-search-9200000-256.json

# paired win/loss counts and exact McNemar p (same seeds in both files)
py -3 tools/tune/paired_eval.py benchmarks/raw/pukey-policy-20000-256.json benchmarks/raw/reflux-20000-256.json

# hand-aware leaf comparison, 32 seeds (REFLUX_LEAF=w|cards|critic, margin via REFLUX_MARGIN)
REFLUX_LEAF=cards  REFLUX_MARGIN=0.01 target/release/reflux-solver.exe campaign --seeds 20000:32 --agent reflux --jobs 8 --verbose --json benchmarks/diag/tune/leaf-cards-32.json
REFLUX_LEAF=critic REFLUX_MARGIN=0.001 target/release/reflux-solver.exe campaign --seeds 20000:32 --agent reflux --jobs 8 --verbose --json benchmarks/diag/tune/leaf-critic-32.json

# budget curve with the cards leaf, 32 seeds (tools/tune/search_sweep.sh with PREFIX/REFLUX_LEAF)
REFLUX_LEAF=cards SEEDS=20000:32 JOBS=14 PREFIX=cards-search bash tools/tune/search_sweep.sh 0 2000 5000 10000 30000
# 2 s check on 128 seeds (cards leaf, margin 0.001)
REFLUX_LEAF=cards REFLUX_MARGIN=0.001 REFLUX_BUDGET_MS=2000 target/release/reflux-solver.exe campaign --seeds 20000:64 --agent reflux-search --jobs 14 --verbose --json benchmarks/diag/tune/cards-search2s-20000.json

# margin sweep with the cards leaf, 128 seeds
REFLUX_LEAF=cards REFLUX_MARGIN=0.01 target/release/reflux-solver.exe campaign --seeds 20000:64 --agent reflux --jobs 14 --verbose --json benchmarks/diag/tune/cards-margin-0p01-c20000.json

# gated CRN rollouts (experiment #5): trigger list via REFLUX_ROLLOUT, K via REFLUX_ROLLOUT_K,
# threshold via REFLUX_ROLLOUT_MIN, near-tie width via REFLUX_ROLLOUT_TIE
REFLUX_ROLLOUT=neartie REFLUX_ROLLOUT_K=2 REFLUX_ROLLOUT_MIN=0.25 REFLUX_ROLLOUT_TIE=0.05 target/release/reflux-solver.exe campaign --seeds 20000:32 --agent reflux --jobs 13 --verbose --json benchmarks/diag/tune/rollout-nt05-32.json
target/release/rollout_probe --seeds 20000:2 --jobs 2 --sample 6

# other env knobs: REFLUX_CARD_BONUS (default 0.0), REFLUX_NODES (default 150000),
# REFLUX_DEBUG=1 for DBG PICK / DBG TRICK / DBG ROLLOUT lines on stderr; REFLUX_ROLLOUT_K,
# REFLUX_ROLLOUT_MIN, REFLUX_ROLLOUT_TIE (see above)
```

The v8 baseline and the `pukey-search` probe commands are in
[`benchmarks/raw/README.md`](../benchmarks/raw/README.md).

## p_nd head repair and retrain (2026-12-25, not wired; AUC bars failed)

Design: `docs/IDEAS_PUKEY_STRATEGY_V3.md` lines 1713-1874 (Section "Fixing the p_nd head").
Data was regenerated with greedy v9-student only (`--epsilon 0.0`), per-row
`p_nd_row = 1[cleared && final_total_busts == row_total_busts]`, pick-phase rows only
(`SelectGlass` / `TrickPhase` entries; no `BoardReroll` rows), seeds 600000:2000 train,
630000:200 val, 640000:300 test (`tools/tune/data/value_v4_{greedy,val,test}`):

| Split | Episodes | Rows | Clears | Zero-death | Wall |
|---|---:|---:|---:|---:|---:|
| Train `value_v4_greedy` | 2,000 | 4,778,757 | 1,853 (92.7%) | 1,440 (72.0%) | 4,020 s |
| Val `value_v4_val` | 200 | 476,575 | 185 (92.5%) | 152 (76.0%) | 2,566.8 s |
| Test `value_v4_test` | 300 | 699,436 | 273 (91.0%) | 209 (69.7%) | 3,637.8 s |

Trained `models/value_v4.rvw` (`.rvw` v2, hidden 64/64, batch 1024, lr 1e-3, round-uniform,
internal episode%7==6 split for early stopping, patience 8; seed 1234, best epoch 8, early
stop at 16, 127.6 s on cuda). Duplicate train rows were grouped by exact 128-bit row-content
hash to one fractional target (3,735,761 unique from 4,104,453 internal-train rows); `max_lp == 0`
rows x3, `p_nd` class-balanced inside that bucket, round buckets renormalized. Val/test dropped
3,114 / 4,482 rows whose hash is in train. Unweighted Platt calibration fit on val (p_clear
`a=1.6369, b=-1.8384`; p_nd `a=0.8747, b=+0.8276`) and folded into the final layer.

Held-out scores (10-bin ECE; early = R1-18, `lp == 0`, `max_lp == 0`):

| Split | Early rows | Early p_nd AUC (95% CI low) | Early p_nd ECE | Early Brier / base | Early p_nd gap | Early p_clear AUC | Overall p_nd AUC | Overall p_nd ECE | Overall Brier / base | Overall p_clear AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Val | 8,849 | **0.6571** (0.6423) | 0.0519 | 0.1669 / 0.1737 | 0.0586 | 0.7563 | **0.6989** | 0.0029 | 0.0392 / 0.0476 | 0.9974 |
| Test | 13,081 | **0.6254** (0.6149) | 0.0178 | 0.1932 / 0.2011 | 0.0468 | 0.6935 | **0.7566** | 0.0258 | 0.0600 / 0.0635 | 0.9758 |

Bars: early one-life p_nd AUC >= 0.60 passes on val and test; clearly working >= 0.65 passes on
val (0.6571) but fails on test (0.6254); overall p_nd AUC >= 0.85 **fails on both** (0.6989 /
0.7566); early p_nd ECE < 0.05 fails on val (0.0519, test 0.0178); predicted p_nd gap >= 0.20
**fails on both** (0.0586 / 0.0468). CI low > 0.55, Brier below base rate and early p_clear AUC
>= 0.60 pass on both. Per the rule (wire up only if the AUC bars pass), the p_nd head stays off:
no `REFLUX_PND_WEIGHT`, no narrow early post-gate, no 500000/510000 screen or confirm runs
(partial baselines were canceled). `src/campaign/reflux.rs` is back to its pre-wire-up state;
release rebuilt 18:32:58. Defaults unchanged: `REFLUX_T1_GATE=1`, `REFLUX_T1_K=4`,
`REFLUX_PND_WEIGHT=0.0`, `REFLUX_POST_GATE=0.0`, `REFLUX_VALUE_MODEL` unset (embedded
`models/value_v2.rvw`). Model copy, history, metrics and logs: `tools/policy/runs/pnd/`.

## Clean-run win check vs pukey-policy on fresh 1024 seeds (2026-12-25, measured tie; not proven)

Paired comparison of the current default (`reflux`, N1: `REFLUX_T1_GATE=1`, `REFLUX_T1_K=4`,
`REFLUX_T1_MIN=0.0`, `W` leaf, v9-student actor; defaults unchanged) against `pukey-policy`
(`reference/pukey-ai/release-v9/model.pukey`) on four fresh unused ranges: 550000:256,
560000:256, 570000:256, 580000:256. Same jobs setting as the 15:49 comparison: 4 campaigns x
`--jobs 4`, run concurrently; default 18:36-19:03, pukey-policy 19:04-19:29. Raw JSONs:
`benchmarks/raw/zdprove-{reflux,pukey}-{550000,560000,570000,580000}-256.json`; logs and summary:
`tools/policy/runs/zdprove/` (`summary.txt`). Only these 8 campaigns ran (no other load).

| Range | Clears: default / pukey | Clears discordant only-def / only-pukey, p | Zero-death: default / pukey | Zero-death discordant only-def / only-pukey, p | Mean ms/ep: default / pukey |
|---|---:|---|---:|---|---:|
| 550000:256 | **237** / 229 | 20 / 12, p = 0.215 | **183** / 179 | 39 / 35, p = 0.728 | 25,621 / 22,886 |
| 560000:256 | 235 / 235 | 14 / 14, p = 1.000 | **195** / 188 | 45 / 38, p = 0.510 | 25,373 / 23,390 |
| 570000:256 | **241** / 236 | 19 / 14, p = 0.487 | **196** / 174 | 57 / 35, p = 0.028 | 26,044 / 23,409 |
| 580000:256 | **245** / 238 | 13 / 6, p = 0.167 | 181 / **189** | 42 / 50, p = 0.466 | 26,347 / 23,450 |
| pooled 1024 | **958** / 938 | 66 / 46, p = 0.0721 | **755** / 730 | 183 / 158, p = 0.1936 | **25,846** / **23,284** |

Reading: default leads clears by +20 (p = 0.072, not significant) and zero-death by +25 (755 vs
730; p = 0.194, not significant). Zero-death is ahead on 3 of 4 ranges but loses 8 on 580000.
Bar to call zero-death proven: ahead by >= 15 net and McNemar p < 0.05. Net +25 meets the size
bar, but McNemar p = 0.194 does not, so zero-death is **not proven**; this is a **measured tie**
(the old 1024 pair 210000-240000 had +16 net, p = 0.42; pooled now +41 over 2048 seeds).
Mean wall time: default 25,846 ms/episode (25.85 s) vs pukey-policy 23,284 ms/episode (23.28 s),
+2,563 ms/episode (+11.0%) for the default on these seeds.

## T1 exact caches: CriticLeaf obs cache + actor-step cache (2026-12-25, promoted)

Implemented the rank-1 build from `docs/IDEAS_PUKEY_STRATEGY_V3.md` line 2155. No pick can
change: the critic heads and the greedy actor action are pure functions of the exact
observation bytes and legal mask.

- **Critic cache reuse:** `T1Gate::critic_utility` now calls `critic_heads_cached` in
  `src/campaign/critic_leaf.rs`, which uses the existing process-wide `obs_cache()` map, cap
  and `evict_quarter` (`REFLUX_CRITIC_CACHE`, default 131,072). It caches the four `f64` heads
  and runs `infer_critic_one` only on a miss. `hash_obs` is now `pub(crate)`.
- **Actor-step cache:** `T1Gate::leg_actor_action` in `src/campaign/rollout_gate.rs` looks up a
  process-wide `HashMap<u128, usize>` keyed by `hash_obs(obs)` XOR the mask bits multiplied as in
  upstream `search.rs` `actor_cache_key` (cap 32,768, cleared when full) and stores the greedy
  action. On a miss the leg calls `greedy_action_masked(&self.net, data, s, mask)` with the mask
  it already computed, so the duplicate `legal_action_mask` inside `greedy_action` is gone.
- **Counters:** `T1Gate::stats()` is now `(evals, compares, steps, eval_hits, step_hits)` and
  `REFLUX_DEBUG=1` prints `DBG T1STATS compares=... evals=... eval_hits=... steps=...
  step_hits=...` per episode agent. `evals`/`steps` count every lookup (same totals as before:
  237.73 / 287.66 per episode); the `*_hits` values are the subset served from the caches.

Probe: fresh range **540000:64**, `--jobs 16`, same protocol as the K=2 test. One debug round
(`tools/policy/runs/speed3/probe-cache-540000-64.err`) gave 66 `DBG T1STATS` lines (64 episode
agents + 2 zero-stat probe agents): totals compares 2,457, evals 15,215, eval_hits 1,061, steps
18,410, step_hits 4,687. Per episode: compares 38.39, evals 237.73, **eval_hits 16.58 (6.97%)**,
steps 287.66, **step_hits 73.23 (25.46%)**. Saved forwards: 89.81/ep of 525.39 (17.1%): 16.58
critic + 73.23 actor. The hit bar (>= 20% of critic evals or >= 20% of actor steps) passes on
actor steps (73.2/ep vs ~58/ep needed); critic hits are 7.0% (< 20%), and actor hits are >= 10%,
so the stop rule (< 10% of both) does not apply. Debug round kept 59 clears / 43 zero-death.

Three clean paired rounds, alternating the saved pre-cache default binary
(`tools/policy/runs/speed3/reflux-solver-default.exe`) and the cache binary on the same seeds:

| Round | Default ms/ep | Cache ms/ep | Drop ms/ep | Default ms/dec | Cache ms/dec | Drop ms/dec | Clears / zero-death (both) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 25,097.7 | 24,847.4 | 250.3 | 3.227 | 3.195 | 0.032 | 59 / 43 |
| 2 | 25,329.6 | 25,072.2 | 257.4 | 3.257 | 3.224 | 0.033 | 59 / 43 |
| 3 | 25,210.1 | 24,774.7 | 435.4 | 3.241 | 3.185 | 0.056 | 59 / 43 |
| mean | **25,212.5** | **24,898.1** | **314.4** | **3.242** | **3.201** | **0.041** | 59 / 43 each |

Bar:

- **Hits:** pass on actor steps (25.5% >= 20%, 73.2 hits/ep >= ~58/ep).
- **Speed wall (>= 0.25 s/ep drop):** paired drops 250.3 / 257.4 / 435.4 ms/ep, mean **314.4
  ms/ep (-1.25%)** pass against the same-day default. Caveat: the raw cache mean 24,898.1 is
  above the reference-anchored cutoff 24,779 because the saved default itself ran 25,212.5
  ms/ep today, +183.5 ms (+0.73%) above the 16:50 K=4 baseline of 25,029; scaled to that
  baseline the cache mean is 24,717 ms/ep (<= 24,779).
- **ms/decision (<= 3.18):** raw 3.201 is above 3.18, while the same-day default ran 3.242
  (vs 3.218 reference); the paired drop is 0.041 ms/decision (-1.26%), and scaled to the 25,029
  / 3.218 baseline the cache result is 3.177 ms/decision (<= 3.18).
- **Verdict:** promoted on the paired speed result (314 ms/ep drop, above the 0.25 s/ep bar) and
  actor-step hits; noted above that the raw absolute means missed the 24,779 / 3.18 reference
  cutoffs because both arms ran slower today than the 16:50 baseline.
- **Identity:** probe clears 59 / zero-death 43 in every round; all 64 episodes matched the
  default on every non-wall field (seed, cleared, zero_death, round_reached, lp, max_lp,
  total_busts, turns, decisions; mean 7,777.7 decisions/ep) in all three rounds. Screen
  **500000:256** (saved default vs cache, each `--jobs 8` concurrently; equality only): both
  **242 clears / 191 zero-death**, 256/256 episodes identical on all non-wall fields (0 diffs;
  mean 7,801.4 decisions/ep, total 1,997,159 decisions).

Promotion: caches are always on, no new environment knob; all existing defaults are unchanged
(`REFLUX_T1_GATE=1`, `REFLUX_T1_K=4`, `REFLUX_T1_MIN=0.0`, `REFLUX_PND_WEIGHT=0.0`,
`REFLUX_POST_GATE=0.0`, `REFLUX_POST_W=0.24`, `REFLUX_VALUE_MODEL` unset -> embedded
`models/value_v2.rvw`, `REFLUX_LEAF=w`, `REFLUX_MARGIN=0.01`, `REFLUX_ROLLOUT` off/none, actor
`reference/pukey-ai/release-v9/model.pukey`, `REFLUX_CRITIC_CACHE=131072`; actor cache cap
32,768). Release rebuilt 19:38:50; `cargo test --release` rc = 0, 25 suites ok, 0 failed
(`tools/policy/runs/speed3/cargo_test.log`).

Against pukey-policy: the clean-run 1024-seed set above measured the old default at 25,846.2
ms/ep vs pukey 23,283.6 (+2,562.6 ms/ep, +11.0%). Applying the probe's paired cache saving
(314.4 ms/ep, -1.25%) estimates the new default at ~25,532 ms/ep (+2,248 ms/ep, +9.7% vs
pukey) on those seeds; this 1024-seed set was not re-run (picks are bit-identical, so clears
958 / zero-death 755 and clears +20 p = 0.0721 are unchanged). No "beats pukey" claim.

Raw: `benchmarks/raw/speed3-*` (probe debug, 6 clean JSONs, 2 equality JSONs); logs, default
binary, debug stats and test log in `tools/policy/runs/speed3/`.

## Trick-root T1 gate (2026-12-25, not promoted; `REFLUX_T1_TRICK` default off)

Built the trick-root version of the T1 gate with the existing critic estimate (`T1Gate`
`leg_score`; no exact trick ply; same 4 CRN pairs and `REFLUX_T1_K=4`; `REFLUX_T1_MIN=0.0`).
The default `reflux` scope plays the actor at `TrickPhase`, so the actor gate is wired into `act`
at the first trick decision of a turn (the trick root); `choose_trick` also applies the same
check in the exact-solver scopes. Trigger: `danger_state(st)` (same five clauses as `choose_pick`)
and the actor action is a trick action whose choice can matter: glass-pick trick actions
(`UseDoubleFist`, `UseBellOfConfusion`, `UsePukeyKiss`) or `UseCoolOff` (the narrow set); a
fuller matter set also had `UseDoping`. The gate compares `EndTrickPhase` (action A) with the
actor action (action B) over `K=4` CRN pairs and overrides only when `diff > REFLUX_T1_MIN`;
ties keep the actor. `T1Gate::compare_trick_actions` adds `trick_compares`/`trick_overrides`/
`trick_nanos`; `REFLUX_DEBUG=1` prints `DBG T1T ...` per compare and `DBG T1TSTATS
compares=... overrides=... ms=...` per episode (`trick_stats()`), while `compares` / `evals` /
`steps` in `DBG T1STATS` include the trick work.

Probe **540000:64**, `--jobs 16`:

- Full matter set (with `UseDoping`), debug round: **11.95 trick compares/ep**, 6.39 overrides/ep,
  trick cost **684.9 ms/ep** (57.3 ms/compare), clears **63** / zero-death **48** (default 59 /
  43), decisions 8,195.1/ep (+417.4), mean wall 26,529.7 ms/ep vs the debug default 24,902.3.
  The direct trick cost 0.685 s/ep already exceeds the **+0.35 s/ep** cost bar.
- Narrow matter set (without `UseDoping`), debug round: **4.91 trick compares/ep**, 2.28
  overrides/ep, trick cost **247.2 ms/ep**, clears **62** / zero-death **45**, decisions
  8,065.8/ep (+288.1), mean wall 25,486.1 ms/ep. Direct cost is under the +0.35 s/ep bar;
  clears and zero-death did not drop on the probe.
- Narrow matter set, clean paired probe: default **24,134.8 ms/ep, 3.103 ms/decision, 59 clears /
  43 zero-death, 7,777.7 decisions/ep**; candidate **25,286.6 ms/ep, 3.135 ms/decision, 62
  clears / 45 zero-death, 8,065.8 decisions/ep**. Total wall rose **+1,151.8 ms/ep (+4.8%)**:
  the +288 decisions/ep from three more clears and two more zero-death runs cost about 0.9 s/ep,
  so the total probe wall change is over +0.35 s/ep even though the direct trick cost is 0.247
  s/ep.

Screen **500000:256** (`REFLUX_T1_TRICK=1`, narrow matter set, `--jobs 16`, solo run, wall_s
408.1): candidate **238 clears / 184 zero-death**, 24,981.3 ms/ep, 3.224 ms/decision, 7,749.0
decisions/ep. Current default baseline on the same seeds (`eq-default` saved binary): **242 clears
/ 191 zero-death**, 7,801.4 decisions/ep. Discordant clears: candidate-only 3, default-only 7,
net **-4**, p = 0.3438. Discordant zero-death: candidate-only 18, default-only 25, net **-7**,
p = 0.3604.

Verdict: **not promoted - the 500000:256 screen bar broke.** Clears were -4 net against the
required >= +2 net, and zero-death was -7 against the required "no worse". The fuller matter set
(with Doping) broke the +0.35 s/ep cost bar first on the 540000:64 probe (0.685 s/ep direct), so
it was not screened; the narrow set met the direct cost bar (0.247 s/ep) and did not drop clears
or zero-death on the 64-seed probe, but lost on both screen columns. Because the screen failed,
the 510000:256 confirm runs were not done. `REFLUX_T1_TRICK` stays default **0**; all existing
defaults are unchanged. `cargo test --release` rc = 0, 25 suites ok, 0 failed
(`tools/policy/runs/t1trick/cargo_test.log`). Raw: `benchmarks/raw/t1trick-*`; runs, logs and
summary: `tools/policy/runs/t1trick/` (`summary.txt`).

## T1 pick gate K sweep: K=4, K=6, K=8 (2026-12-25, not promoted; K stays 4)

Settings-only sweep of the existing pick gate (`REFLUX_T1_K`, no source change) on
**500000:256**, `--jobs 16`, three solo arms run one after another with no other load. Each arm
is compared with K=4 on the same seeds.

| K | Clears | Clears net vs K=4 (gain/loss, p) | Zero-death | Zero-death net vs K=4 (gain/loss, p) | Mean ms/ep | ms/decision | Decisions/ep | Speed cost vs K=4 |
|---|---:|---|---:|---|---:|---:|---:|---:|
| 4 | 242 | - | 191 | - | 25,558.3 | 3.276 | 7,801.4 | - |
| 6 | 245 | **+3** (5 / 2, p = 0.4531) | 189 | **-2** (21 / 23, p = 0.8804) | 26,902.6 | 3.398 | 7,917.5 | **+1,344.3 ms/ep** |
| 8 | 247 | **+5** (8 / 3, p = 0.2266) | 188 | **-3** (24 / 27, p = 0.7798) | 27,424.5 | 3.441 | 7,970.6 | **+1,866.2 ms/ep** |

Screen bar: clears **>= +3 net** vs K=4, zero-death **no worse**, speed cost **<= +1.0 s/ep**.

- **K=6:** clears pass (+3), but zero-death **fails** (-2) and speed cost **fails** (+1.344 s/ep).
- **K=8:** clears pass (+5), but zero-death **fails** (-3) and speed cost **fails** (+1.866 s/ep).

Verdict: **neither K=6 nor K=8 passes the screen**, so the 500000:256 + 510000:256 confirm
(512 seeds) was not run and `REFLUX_T1_K` stays **4**. The K=6/K=8 wall increases include
+116.1 / +169.2 decisions per episode from their clear gains plus the extra CRN-pair work.
Raw: `benchmarks/raw/t1k-{4,6,8}-500000-256.json`; runs and summary:
`tools/policy/runs/t1k/` (`summary.txt`). No source change.

## Compact gate critic (2026-12-25, not promoted; `REFLUX_GATE_CRITIC` default off)

Built a compact critic used only by `T1Gate` compare legs, behind `REFLUX_GATE_CRITIC=1`
(default **0**, nothing else changes). Data collection used a new debug path
`REFLUX_GATE_DUMP=<prefix>`: on 500000:256 with the normal pick gate (`REFLUX_T1_GATE=1`,
`REFLUX_T1_K=4`, `--jobs 16`) it wrote one row per full-critic gate evaluation (obs f32[398],
full heads f32[4] = v_rounds/v_round/p_clear/p_nd, `p_nd` flag, episode) and one JSON line per
pick compare (two actions, seed, per-leg row index and constant). The run kept default behavior
(242 clears / 191 zero-death) and produced **60,458 rows / 9,917 compares / 255 episodes with
gate rows** (97.5 MB `.bin` + 2.0 MB `.cmps.jsonl`) in
`tools/policy/data/gatecritic-500000-256.*` with `.meta.json`.

Model: MLP `398 -> 152 SiLU -> 108 SiLU -> 2` (**77,390 parameters = 9.887%** of the 782,733
full critic), embedded in `models/gate_critic.gcm`; outputs are the full-critic utility without
`p_nd` and with the `6 * p_nd` term, so the same utility formula is used at each leg.
`tools/tune/train_gate_critic.py` (PyTorch CUDA on the RTX 4070, `tools/policy/.venv`) trains
with input standardization folded into the first layer, MSE on the two utilities (0.5 weight),
compare-diff MSE and a ranking loss (1.0 weight, temp 0.02), split by episode (`ep % 6 == 5`
held out), and early stopping on held-out top-1 pick agreement (best epoch 1496 of 1500). The
compact critic bypasses the full critic's observation cache (`eval_hits` = 0); `DBG T1STATS`
now also prints `pick_ms` and `compact_evals`.

**Top-1 pick agreement with the full critic** (same action chosen by the K=4 mean compare
diff against threshold 0.0):

| Compares | Agree | Total | Agreement |
|---|---:|---:|---:|
| Training split | 7,994 | 8,196 | 97.54% |
| Held-out validation split (42 episodes) | 1,351 | 1,721 | **78.50%** |
| All dumped compares | 9,345 | 9,917 | 94.23% |

Held-out agreement is far below the **>= 98%** bar. Most exact ties are structural (2,090 of
2,092 exact-zero compares have identical observations/constants per pair, preserved by any
deterministic critic), but the full-diff distribution is concentrated near zero: 51% of
compares have `|diff| < 0.05` and 65% `< 0.1`; even a 252k-parameter diagnostic MLP stayed
near 76-78% held-out agreement, so the compact model's small utility error flips many signs.

**Gate compare cost**, debug probe 540000:64 (`REFLUX_DEBUG=1`, `pick_ms` from `DBG T1STATS`):

| Gate critic | Compares/ep | Evals/ep | Gate compare ms/ep | ms/compare |
|---|---:|---:|---:|---:|
| Full critic (default) | 37.23 | 230.53 | 1,273.0 | 34.20 |
| Compact (`REFLUX_GATE_CRITIC=1`) | 38.48 | 236.20 | **581.8** | **15.12** |

The compact path cuts gate compare wall time by **54.3%** (per compare -55.8%), passing the
>= 40% bar (its debug run has slightly different compares/ep because the compact gate changes
some decisions).

**Probe 540000:64, clean paired runs (`--jobs 16`)**:

| Run | Clears | Zero-death | Mean ms/ep | ms/decision | Decisions/ep |
|---|---:|---:|---:|---:|---:|
| Default | 59 | 43 | 25,070.9 | 3.223 | 7,777.7 |
| Compact | 62 | 47 | 25,460.8 | 3.175 | 8,018.8 |

Probe clears +3 (3 gain / 0 loss, p = 0.2500), zero-death +4 (11 / 7, p = 0.4807); total wall
rose **+390.0 ms/ep** because the +3 clears / +4 zero-death lengthened episodes by 241.1
decisions/ep, more than the gate saving.

**Screen 500000:256, clean paired runs (`--jobs 16`, default then compact, same seeds)**:

| Run | Clears | Zero-death | Mean ms/ep | ms/decision | Decisions/ep | Wall s |
|---|---:|---:|---:|---:|---:|---:|
| Default | 242 | 191 | 25,999.7 | 3.333 | 7,801.4 | 424.8 |
| Compact | 239 | 195 | **24,529.0** | 3.166 | 7,748.5 | 401.1 |

- Clears: 3 gain / 6 loss, **net -3**, p = 0.5078 -> **FAIL** (any negative fails).
- Zero-death: 18 gain / 14 loss, **net +4**, p = 0.5966 -> **PASS** (no worse).
- Speed: **-1,470.7 ms/ep (-1.47 s/ep)** -> **PASS** (>= 0.5 s/ep faster).

Verdict: **not promoted - the held-out pick-agreement bar (78.50% < 98%) and the screen
clears bar (-3) broke.** Gate compare cost (-54.3%) and screen speed (-1.47 s/ep) passed, and
zero-death was +4 on the screen, but the bar requires every condition. The 510000:256 confirm
was not run because the screen failed. `REFLUX_GATE_CRITIC` stays default **0**; all other
defaults are unchanged. `cargo test --release` rc = 0, 25 suites ok, 0 failed
(`tools/policy/runs/gatecritic/cargo_test.log`). Raw runs: `benchmarks/raw/gatecritic-*.json`;
data, trainer output, logs and summary: `tools/policy/data/gatecritic-500000-256.*`,
`tools/policy/runs/gatecritic/` (`summary.txt`); trainer:
`tools/tune/train_gate_critic.py`.

## Compact gate critic dead-band sweep (`REFLUX_T1_MIN`, 2026-12-25, not promoted)

Settings-only follow-up (`REFLUX_GATE_CRITIC=1`, `REFLUX_T1_K=4`, no source change): raise
`REFLUX_T1_MIN` so the gate needs a larger compact-critic score gap to keep the solver slot,
hoping to remove the wrong tiny-gap overrides. Runs on **500000:256**, `--jobs 16`, one arm
after another; default (full critic, min 0.0) and compact min 0.0 are the same-session clean
runs from the compact-critic screen above.

| Arm | `REFLUX_T1_MIN` | Clears | Zero-death | Mean ms/ep | ms/decision | Decisions/ep | Speed vs default | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Default (full critic) | 0.00 | **242** | **191** | 25,999.7 | 3.333 | 7,801.4 | - | 424.8 |
| Compact | 0.00 | 239 (-3) | 195 (+4) | 24,529.0 | 3.166 | 7,748.5 | -1,470.7 ms/ep | 401.1 |
| Compact | 0.03 | 237 (-5) | 184 (-7) | 23,852.7 | 3.104 | 7,684.7 | -2,147.0 ms/ep | 389.0 |
| Compact | 0.06 | 236 (-6) | 186 (-5) | 23,748.3 | 3.101 | 7,658.9 | -2,251.3 ms/ep | 386.0 |
| Compact | 0.10 | 239 (-3) | 194 (+3) | 24,709.2 | 3.176 | 7,779.1 | -1,290.5 ms/ep | 401.0 |

Discordant vs default: min 0.00 clears 3 gain / 6 loss (p = 0.5078), zero-death 18 / 14
(p = 0.5966); min 0.03 clears 3 / 8 (p = 0.2266), zero-death 24 / 31 (p = 0.4188); min 0.06
clears 3 / 9 (p = 0.1460), zero-death 26 / 31 (p = 0.5966); min 0.10 clears 4 / 7 (p =
0.5488), zero-death 30 / 27 (p = 0.7914).

Bar: clears **>= 242** (net 0 or better), zero-death **>= 191**, speed **>= 0.5 s/ep faster**
than default. **No value passes:** every compact arm has 236-239 clears; min 0.03 and 0.06 also
fall below 191 zero-death. **Closest:** min 0.00 (239 clears, 195 zero-death, -1.47 s/ep), which
is the unmodified compact-critic result; larger dead bands did not recover the clears and cost
zero-death at 0.03/0.06. The 512-seed confirm (`500000:256` + `510000:256`) was not run because
no screen arm passed. Defaults stay `REFLUX_GATE_CRITIC=0`, `REFLUX_T1_MIN=0.0`,
`REFLUX_T1_K=4`, `REFLUX_T1_TRICK=0`. No source change; `cargo test --release` rc = 0, 25 suites
ok, 0 failed (`tools/policy/runs/gatecritic/cargo_test_deadband.log`). Raw:
`benchmarks/raw/gatecritic-sweep-min{000,003,006,010}-500000-256.json`; runs and summary:
`tools/policy/runs/gatecritic/` (`deadband-summary.txt`).

## Compact gate critic 512-seed confirm (`REFLUX_GATE_CRITIC=1`, `REFLUX_T1_MIN=0.0`, 2026-12-25, not promoted)

Settings-only confirm, no retraining: `REFLUX_GATE_CRITIC=1`, `REFLUX_T1_MIN=0.0`, `K=4` on
`500000:256` plus `510000:256` (512 seeds), `--jobs 16`, each with a default
(`REFLUX_GATE_CRITIC=0`) paired run. The 500000:256 pair is the same-session clean pair from
the compact-critic screen above; the 510000:256 pair was run default then compact in one
session.

| Set / arm | Clears | Zero-death | Mean ms/ep | ms/decision | Decisions/ep | Wall s |
|---|---:|---:|---:|---:|---:|---:|
| 500000:256 default | 242 | 191 | 25,999.7 | 3.333 | 7,801.4 | 424.8 |
| 500000:256 compact | 239 | 195 | 24,529.0 | 3.166 | 7,748.5 | 401.1 |
| 510000:256 default | 245 | 194 | 27,002.7 | 3.399 | 7,945.2 | 439.1 |
| 510000:256 compact | 241 | 184 | 25,486.8 | 3.224 | 7,905.5 | 414.6 |
| **Pooled 512 default** | **487** | **385** | **26,501.2** | **3.366** | **7,873.3** | 13,568.6 |
| **Pooled 512 compact** | **480** | **379** | **25,007.9** | **3.195** | **7,827.0** | 12,804.0 |

Paired pooled differences (compact minus default): clears **-7** (8 gain / 15 loss;
McNemar p = **0.2100** two-sided, **0.1050** one-sided for a loss); zero-death **-6** (48 gain /
54 loss; p = **0.6208** two-sided); speed **-1,493.3 ms/ep** (-1.49 s/ep), -0.171 ms/decision,
-46.3 decisions/ep. By set: 500000:256 clears 3/6 (p = 0.5078), zero-death 18/14 (p = 0.5966);
510000:256 clears 5/9 (p = 0.4240), zero-death 30/40 (p = 0.2820).

Decision rule: promote if clears show no proven loss (p > 0.05 for a loss, or a loss of 5
clears or fewer), zero-death net 0 or better, and speed at least 0.5 s/ep faster. **Not
promoted:** the zero-death bar broke (**net -6**, needs >= 0). Clears have no proven loss
(net -7, one-sided p = 0.1050; also above 5 clears), and speed passes (-1.49 s/ep vs
>= 0.5 s/ep faster), but zero-death fails. Defaults stay `REFLUX_GATE_CRITIC=0`,
`REFLUX_T1_MIN=0.0`, `REFLUX_T1_K=4`, `REFLUX_T1_GATE=1`, `REFLUX_T1_TRICK=0`. No source change;
`cargo test --release` rc = 0, 25 suites ok, 0 failed
(`tools/policy/runs/gatecritic/cargo_test_confirm.log`). Raw:
`benchmarks/raw/gatecritic-confirm-510000-{default,compact}-clean.json` and the 500000 clean
runs; summary: `tools/policy/runs/gatecritic/confirm-summary.txt`.

## Fresh 512-seed proof: `reflux-pick` default vs `pukey-policy` (`590000` + `620000`, 2026-12-25)

No tuning and no default changes. Clean sequential arms, `--jobs 16`, `reflux-pick` then
`pukey-policy` on each set; both ranges were unused before this run. Second independent proof
set on fresh seeds. Raw: `benchmarks/raw/reflux-pick-{590000,620000}-256.json` and
`benchmarks/raw/pukey-policy-{590000,620000}-256.json`; summary and script in
`tools/policy/runs/proof2/`.

| Set / arm | Clears | Zero-death | Mean ms/ep | ms/decision | Decisions/ep |
|---|---:|---:|---:|---:|---:|
| 590000:256 reflux-pick | 250/256 (97.66%) | 206/256 (80.47%) | 25,982.5 | 3.207 | 8,103.1 |
| 590000:256 pukey-policy | 240/256 (93.75%) | 189/256 (73.83%) | 22,930.2 | 3.028 | 7,573.0 |
| 620000:256 reflux-pick | 237/256 (92.58%) | 196/256 (76.56%) | 24,603.9 | 3.212 | 7,659.7 |
| 620000:256 pukey-policy | 230/256 (89.84%) | 191/256 (74.61%) | 21,895.1 | 3.024 | 7,240.2 |
| **Pooled 512 reflux-pick** | **487/512 (95.12%)** | **402/512 (78.52%)** | **25,293.2** | **3.209** | **7,881.4** |
| **Pooled 512 pukey-policy** | **470/512 (91.80%)** | **380/512 (74.22%)** | **22,412.6** | **3.026** | **7,406.6** |

Paired pooled differences (`reflux-pick` minus `pukey-policy`): clears **+17** (30 only reflux /
13 only pukey), exact two-sided McNemar p = **0.0137**; zero-death **+22** (86 only reflux /
64 only pukey), p = **0.0861**. Per set: 590000 clears 14/4 net +10 (p = 0.0309), zero-death
45/28 net +17 (p = 0.0604); 620000 clears 16/9 net +7 (p = 0.2295), zero-death 41/36 net +5
(p = 0.6488). Both columns gain clears and zero-death.

Paired speed: **+2,880.6 ms/ep** for `reflux-pick` (**+12.85% time**, i.e. **-12.85% speed**
vs `pukey-policy`); ms/decision **+0.183**; decisions/ep **+474.8**. By set: 590000
+3,052.3 ms/ep (+13.31% time), 620000 +2,708.8 ms/ep (+12.37% time). Defaults unchanged.

## Fresh 1024-seed proof: `reflux-pick` default vs `pukey-policy` (`650000` + `660000` + `670000` + `680000`, 2026-12-25)

No tuning and no default changes. Clean sequential arms, `--jobs 16`, `reflux-pick` then
`pukey-policy` on each set; all four ranges were unused before this run (overlap check against
`benchmarks/` and `tools/policy/`: 0 hits). Raw:
`benchmarks/raw/reflux-pick-{650000,660000,670000,680000}-256.json` and
`benchmarks/raw/pukey-policy-{650000,660000,670000,680000}-256.json`; summary and script in
`tools/policy/runs/proof3/` (`summary.txt`).

One timing re-measure: the first `reflux-pick 660000` run (23:43-23:54) ran during the stopped
session and was slow under CPU load (630.7 s job wall, 36,961.7 ms/ep, median 34,510.7 ms/ep).
Its outcomes and decisions match the clean re-measure at seed level (0 differences). The clean
re-measure (434.0 s job wall, 26,342.3 ms/ep) is in the raw file and the table; the original is
kept at `tools/policy/runs/proof3/reflux-pick-660000-256.orig.json`. With the slow run included,
pooled speed is +5,143.3 ms/ep (+21.15% time), a CPU-load artifact, not a solver result.

| Set / arm | Clears | Zero-death | Mean ms/ep | ms/decision | Decisions/ep |
|---|---:|---:|---:|---:|---:|
| 650000:256 reflux-pick | 242/256 (94.53%) | 198/256 (77.34%) | 28,058.6 | 3.586 | 7,823.7 |
| 650000:256 pukey-policy | 231/256 (90.23%) | 177/256 (69.14%) | 25,293.3 | 3.454 | 7,323.1 |
| 660000:256 reflux-pick | 241/256 (94.14%) | 200/256 (78.12%) | 26,342.3 | 3.341 | 7,885.3 |
| 660000:256 pukey-policy | 247/256 (96.48%) | 199/256 (77.73%) | 24,999.1 | 3.196 | 7,822.8 |
| 670000:256 reflux-pick | 242/256 (94.53%) | 194/256 (75.78%) | 26,662.8 | 3.409 | 7,821.5 |
| 670000:256 pukey-policy | 234/256 (91.41%) | 185/256 (72.27%) | 23,654.9 | 3.211 | 7,367.2 |
| 680000:256 reflux-pick | 238/256 (92.97%) | 188/256 (73.44%) | 26,182.7 | 3.408 | 7,681.7 |
| 680000:256 pukey-policy | 237/256 (92.58%) | 180/256 (70.31%) | 23,345.1 | 3.126 | 7,467.8 |
| **Pooled 1024 reflux-pick** | **963/1024 (94.04%)** | **780/1024 (76.17%)** | **26,811.6** | **3.436** | **7,803.0** |
| **Pooled 1024 pukey-policy** | **949/1024 (92.68%)** | **741/1024 (72.36%)** | **24,323.1** | **3.245** | **7,495.2** |

Paired pooled differences (`reflux-pick` minus `pukey-policy`): clears **+14** (54 only reflux /
40 only pukey), exact two-sided McNemar p = **0.1797**; zero-death **+39** (186 only reflux /
147 only pukey), p = **0.0371**. Per set: 650000 clears 17/6 net +11 (p = 0.0347), zero-death
47/26 net +21 (p = 0.0186); 660000 clears 6/12 net -6 (p = 0.2379), zero-death 43/42 net +1
(p = 1.0000); 670000 clears 14/6 net +8 (p = 0.1153), zero-death 47/38 net +9 (p = 0.3857);
680000 clears 17/16 net +1 (p = 1.0000), zero-death 49/41 net +8 (p = 0.4608). Zero-death net is
positive on all four sets. Clears net is +1 or better on three sets and -6 on 660000.

Paired speed: **+2,488.5 ms/ep** for `reflux-pick` (**+10.23% time**, i.e. **-10.23% speed**
vs `pukey-policy`); ms/decision **+0.191**; decisions/ep **+307.8**. By set: 650000
+2,765.3 ms/ep (+10.93% time), 660000 +1,343.2 ms/ep (+5.37% time), 670000 +3,007.9 ms/ep
(+12.72% time), 680000 +2,837.6 ms/ep (+12.15% time). Three of four sets sit at 10.9-12.7%
time; 660000 is 5.4% and pulls the pooled gap to +10.23%. Defaults unchanged.

## Late-game teacher first pass (2026-12-25, screens only, NOT promoted)

First pass of `docs/IDEAS_PUKEY_STRATEGY_V3.md` section "Late-game teacher path: single-bust and
one-life labels", on the user's direct instruction. Spec Step 0 (a candidate teacher beats the
current default by +2 clears / +5 zero-death on 256 fresh paired seeds) was **not** passed by a
new candidate (none exists; D1-A/trick T1 failed earlier); the label source here is the default
hybrid's own components (exact pick solver + t+1 gate), which themselves beat `pukey-policy` on
the fresh 1024-seed proof (zero-death +39, p = 0.0371; clears +14, p = 0.1797). Recorded as a
first-pass experiment only; nothing was promoted.

- **Harvest**: fresh seeds `700000:230` (train) + `700230:26` (holdout = 10% by seed; 0 overlap
  hits), both policies (`--play default` = `reflux-pick`, `--play actor` = v9 greedy), 512
  episodes, `--jobs 16`, **202.6 s wall** total (no row cut; well under 4 h). Rows 1,705,054:
  class 1,021,508 (tag 1 `single_bust_early` 34,467; tag 2 `single_bust_late` 956,287; tag 3
  `one_life_early` 30,754) + normal 683,546; labeled class rows 993,292 (2.7% unlabeled).
  Shards `tools/policy/data/late_teacher_v1/{700000-230,700230-26}-{default,actor}/` (v2 +
  `class.u8` + `max_lp.u8`).
- **Label cost (cheapest local method)**: `SelectGlass` rows = exact pick solver (`W` leaf,
  `U = (ev - bust)/span`); `TrickPhase` rows = t+1 gate (`T1Gate::compare_trick_actions`, K=4
  CRN pairs vs the actor action, `U = diff/25`). Pilot (300 states, 150 per policy, 50 per
  class tag): pick **0.17 / 0.24 ms/state** (default / actor), trick **1.44 / 1.46 ms/state**,
  all **0.91 / 0.95 ms/state**. Full batch: pick 333,623 states at **0.598 ms/state**, trick
  687,885 states at **3.028 ms/state**, all 993,292 labeled at **2.234 ms/state** (2,282 CPU-s
  = 0.63 CPU-h).
- **Train**: `train_soft.py`, init v9 actor, 1,545,226 train rows (900,419 labeled) + 159,828
  holdout rows (92,873 labeled; last two shards = holdout seeds), batch 512, 7,000 steps, lr
  5e-5, anchor KL 0.05, tau 2/3, class weights 1/2/2/3, crisis boost 1.0, round-uniform
  buckets, CUDA RTX 4070: 215.1 s, peak 145 MB. Holdout soft CE 0.6800 -> 0.6621 (base
  0.6800), top1_pi 0.9981 -> 0.9752, base greedy agreement 1.0000 -> 0.9713, KL 0.0214.
  Candidate checkpoint `models/policy_late_v1.pukey` (not the default).
- **Probe `540000:64`** (default vs candidate `reflux-pick --model models/policy_late_v1.pukey`,
  clean sequential arms, `--jobs 16`): default 59 clears / 43 zero-death, 24,096.4 ms/ep, 3.098
  ms/dec, 7,777.7 dec/ep; candidate 61 / 50, 24,512.1 ms/ep, 3.121 ms/dec, 7,853.8 dec/ep.
  Clears +2 (1 / 3, p = 0.6250), zero-death +7 (7 / 14, p = 0.1892), time +415.6 ms/ep
  (+0.416 s/ep).
- **Screen `500000:256`** (bar: clears >= +3 net, zero-death no worse, speed no worse than
  +0.3 s/ep): default 242 / 191, 25,020.3 ms/ep, 3.207 ms/dec, 7,801.4 dec/ep; candidate
  240 / 193, 24,875.2 ms/ep, 3.196 ms/dec, 7,782.1 dec/ep. Clears net **-2** (only default 14 /
  only candidate 12, p = 0.8450) -> **FAIL** (needs >= +3); zero-death net +2 (42 / 44,
  p = 0.9142) -> pass; paired speed **-145.1 ms/ep** (-0.145 s/ep, -0.58% time) -> pass.
- **Verdict**: screen failed the clears bar; 512-seed confirm not run; **no promotion, no
  default change**. Defaults: `reflux-pick` with v9 actor
  `reference/pukey-ai/release-v9/model.pukey`, `REFLUX_GATE_CRITIC=0`, `REFLUX_T1_MIN=0.0`,
  `REFLUX_T1_K=4`, `REFLUX_T1_GATE=1`, `REFLUX_T1_TRICK=0`. No `src/` change, no `ui/` edit.
  Raw `benchmarks/raw/late-teacher-{probe,screen}-{default,cand}-*.json`; scripts, logs and
  `summary.txt` in `tools/policy/runs/late_teacher/`.

## Late-game teacher second pass (2026-12-25, screens only, NOT promoted)

One retry of the late-game teacher first pass: sharper trick labels (K=16, U margin >= 0.02),
unchanged exact pick labels, training closer to the actor (anchor KL 0.10, 3,500 steps), and a
40% per-tag batch cap. Same fresh train seeds `700000:230` + holdout `700230:26`; screen on
fresh `710000:256` (first pass used 500000). Spec Step 0 still not passed (the label source is
the default hybrid's own components).

- **Harvest**: 512 episodes, `--jobs 16`, **482.7 s wall**. Rows **1,121,187**: normal 683,546 +
  class kept **437,641** of 1,021,508 class decisions: tag1 `single_bust_early` **20,507**,
  tag2 `single_bust_late` **395,306**, tag3 `one_life_early` **21,828**. Trick rows dropped by
  the margin filter: **583,867** of 687,885 (tag1 13,960, tag2 560,981, tag3 8,926); kept trick
  rows 104,018 (15.1%); labeled class rows 409,425 (36.5% of rows); pick unlabeled 28,216.
  Shards `tools/policy/data/late_teacher_v2/{700000-230,700230-26}-{default,actor}/`
  (`trick_k=16`, `trick_margin=0.02`).
- **Label cost**: pilot (2 seeds/policy, 1,405/1,517 pick states, 2,805/3,176 trick states):
  pick 0.28/0.29 ms/state, trick 4.48/4.69 ms/state, all 3.08/3.26 ms/state. Full batch: pick
  333,623 states at **0.568 ms/state**, trick 687,885 states at **8.876 ms/state** (includes
  dropped rows), all 1,021,508 at **6.163 ms/state** (6,296 CPU-s = 1.75 CPU-h; ~394 s of the
  482.7 s wall at 16 threads).
- **Train**: 1,015,927 train rows (371,120 labeled) + 105,260 holdout rows (38,305 labeled),
  3,500 steps, batch 512, lr 5e-5, anchor KL 0.10, class weights 1/2/2/3, class cap 0.4,
  crisis boost 1.0, round-uniform buckets, CUDA RTX 4070: **95.7 s**, 18,732 samples/s, peak
  145 MB. Holdout soft CE 0.5702 -> **0.5533** (base 0.5702), top1_pi 0.9972 -> 0.9861, base
  greedy agreement 1.0000 -> 0.9760, anchor KL 0.01137. Candidate `models/policy_late_v2.pukey`.
  Sampled class shares over 40 batches: normal 45.1%, tag1 9.5%, tag2 27.7%, tag3 17.7% (max
  tag2 30.9% < 40%; the cap was also tested at 0.2, where it held).
- **Probe `540000:64`**: default 59 / 43, 24,006.4 ms/ep; candidate 61 / 48, 24,610.1 ms/ep.
  Clears +2 (3 / 5, p=0.7266), zero-death +5 (12 / 17, p=0.4583), time +603.7 ms/ep
  (+0.604 s/ep).
- **Screen `710000:256`** (promote needs clears net >= +3 and zero-death net >= 0): default
  **247 / 204**, 25,584.6 ms/ep, 3.206 ms/dec, 7,980.5 dec/ep; candidate **245 / 200**, 25,554.0
  ms/ep, 3.215 ms/dec, 7,949.3 dec/ep. Clears net **-2** (only default 10 / only candidate 8,
  p=0.8145) -> **FAIL**; zero-death net **-4** (42 / 38, p=0.7376) -> **FAIL**; paired speed
  -30.6 ms/ep (-0.031 s/ep, -0.12% time).
- **Verdict**: screen failed both bars; 512 confirm (`710256:512`) not run; **no promotion, no
  default change**; no third pass. Defaults unchanged: agent `reflux-pick`, v9 actor
  `reference/pukey-ai/release-v9/model.pukey`, `REFLUX_T1_GATE=1`, `REFLUX_T1_K=4`,
  `REFLUX_T1_MIN=0.0`, `REFLUX_T1_TRICK=0`, `REFLUX_GATE_CRITIC=0`, `REFLUX_PND_WEIGHT=0.0`,
  `REFLUX_POST_GATE=0.0`, `REFLUX_POST_W=0.24`, leaf `w`, margin 0.01, rollout off, caches on.
  No `src/` change, no `ui/` edit. Raw
  `benchmarks/raw/late-teacher2-{probe,screen}-{default,cand}-*.json`; scripts, logs and
  `summary.txt` in `tools/policy/runs/late_teacher2/`.

## Speed4: profile of the default agent and inline mingw fmaf (2026-12-25, promoted)

Job: measure first, then attack the largest share with action-stream-identical changes only.
Baseline = saved pre-change default binary `tools/policy/runs/speed4/bin/baseline.exe`
(md5 `83e2c46b8be2e6f40125e3a38fe4e640`); candidate = `bin/cand.exe` (md5
`fd5074230f048ba455ce348bdef8d501`, same as rebuilt `target/release/reflux-solver.exe`).
All policy/model/knob defaults are unchanged. No `ui/` edit. Toolchain `x86_64-pc-windows-gnu`
default release build (no target FMA).

### Step 1: profile (default `reflux-pick`, 540000:64, `--jobs 16`, compile-time `speed-profile`)

64 episodes, 59/64 clears, 43/64 zero-death, 7,777.7 decisions/ep, 7,502.9 agent calls/ep,
7,500.84 decision actor forwards/ep, profiled wall 23,941.2 ms/ep (clean baseline 23,921.0).
Timing counters exist only under the `speed-profile` Cargo feature; the default build compiles
no counter. Full table in `tools/policy/runs/speed4/profile-540000-64.txt`:

| Bucket | ms/ep | share | us/dec | count/ep and average |
|---|---:|---:|---:|---|
| obs/features for a decision (total) | 9.40 | 0.04% | 1.2 | |
| - write_obs (decision actor observation) | 7.85 | 0.03% | 1.0 | 7,500.84 calls, 1.05 us/call |
| - build_turn_input (solver input) | 1.19 | 0.00% | 0.2 | 1,077.20 calls, 1.10 us/call |
| - slot_signature (S2 skip check) | 0.36 | 0.00% | 0.0 | 1,334.59 calls, 0.27 us/call |
| actor forward + heads (decision policy) | 22,572.42 | 94.28% | 2,902.2 | 7,500.84 calls, 3.009 ms/call |
| T1 gate compares (total) | 1,297.90 | 5.42% | 166.9 | 38.39 compares/ep, 33.808 ms/compare |
| - critic eval (obs + lookup + forward) | 718.61 | 3.00% | 92.4 | 237.73 evals/ep, 3.023 ms/eval |
| - raw critic forward (misses only) | 718.09 | 3.00% | 92.3 | 221.09 misses/ep, 3.248 ms/call |
| - CRN rollouts (clone, walk, leg cache) | 579.29 | 2.42% | 74.5 | 307.12 legs/ep, 287.66 steps/ep |
| other search/EV (pick solver, trick EV, endgame) | 52.00 | 0.22% | 6.7 | 665.09 pick calls/ep, 78.18 us/call |
| - pick solver exact EV (incl. dedup re-solve) | 52.00 | 0.22% | 6.7 | 41.44 re-solves/ep, 8.26 us/call |
| - trick EV (off in reflux-pick) | 0.00 | 0.00% | 0.0 | |
| - endgame search (none) | 0.00 | 0.00% | 0.0 | |
| everything else | 9.50 | 0.04% | 1.2 | |
| - memo: simulator step | 3.88 | 0.02% | 0.5 | |
| - memo: runner legal_action_mask | 0.95 | 0.00% | 0.1 | |
| - memo: other bookkeeping / alloc / clone | 4.67 | 0.02% | 0.6 | |

Counts/ep: T1 critic cache hits 16.64 (7.00%), T1 leg actor cache hits 73.23 (25.46%), T1 leg
actor forwards 214.42, T1 leg write_obs 214.42, pick solver dedup re-solves 41.44.

The time is in the per-forward cost (3.009 ms x 7,500.84 = 94.3%), not in decision count.
Root cause: on the default x86_64-pc-windows-gnu build without the `fma` target feature,
`f32::mul_add` lowers to a libcall to mingw-w64's software `fmaf` (Dekker split of the
mantissa, four products, fixed accumulation order). It is not hardware FMA and not correctly
rounded: 23.9% of 20M random triples differ by 1 ulp from correctly rounded FMA
(`tools/policy/runs/speed4/fmacompare.rs`). The actor matvecs make ~0.87M such calls per
forward. `RUSTFLAGS="-C target-cpu=native"` (`bin/native-dump.exe`) cut wall to 4.4 s on
540000:64 but changed actions (57/42 clears/zero-death vs 59/43, 7,356.0 vs 7,777.7 dec/ep,
dump mismatches), so it was rejected: hardware FMA rounds correctly and changes 1-ulp values.

### Step 2: change (`vendor/pukey-engine/src/cpu_infer.rs` only)

Added an inline `fma_f32` (cfg `windows-gnu` without `fma` target feature) that reproduces
mingw-w64 `fmaf` bit-for-bit without the call: split each operand into `hi = bits & !0x1fff`
and `lo = x - hi` (copy the sign of zero from `hi`), then `ret = z; ret += xhi*yhi;
ret += xhi*ylo + xlo*yhi; ret += xlo*ylo`. Replaced all `mul_add` calls in `matvec_bias`
(4-row tiled loop, 1-row loop, tails) and `fast_exp_f32` with it; other targets and fma
target builds keep `mul_add`. The libcall's early return for non-finite `x*y+z` is omitted
(cannot happen with finite weights and bounded activations). `fmaemu.rs` vs the default
build's `mul_add`: 20,000,000 random triples + special values, 0 bit differences. No policy,
search, or default change; the compile-time features `speed-profile` and `action-dump` are
off in the default build.

### Step 3: proof

Clean paired timing (`--jobs 16`, no dump feature):

| Range | Arm | ms/ep | ms/dec | dec/ep | Clears | Zero-death | Job wall |
|---|---|---:|---:|---:|---:|---:|---:|
| 540000:64, 3 rounds | baseline | 23,921.0 | 3.0756 | 7,777.7 | 59/64 | 43/64 | 307.9 s |
| 540000:64, 3 rounds | candidate | 3,852.7 | 0.4953 | 7,777.7 | 59/64 | 43/64 | 49.7 s |
| 710512:256, fresh | baseline | 25,011.9 | 3.2131 | 7,784.5 | 241/256 | 190/256 | 407.7 s |
| 710512:256, fresh | candidate | 4,026.3 | 0.5172 | 7,784.5 | 241/256 | 190/256 | 65.8 s |

- **540000:64:** paired **-20,068.4 ms/ep (-83.89%)**, ms/decision -2.5802 (-83.89%), median
  paired diff -21,936.0 ms; per-round ms/ep base 23,949.8 / 24,096.9 / 23,921.0 vs cand
  3,867.8 / 3,897.2 / 3,852.7; 64/64 episodes identical on all non-wall fields in every round.
- **710512:256 (fresh):** paired **-20,985.6 ms/ep (-83.90%)**, ms/decision -2.6958 (-83.90%),
  median paired diff -22,172.1 ms; 256/256 episodes identical on all non-wall fields.
- **Action streams:** per-decision action bytes (`REFLUX_ACTION_DUMP`, `bin/dump.exe` vs
  `bin/cand-dump.exe`): 540000:64 **64/64 seeds** identical (497,773 decisions); 710512:256
  **256/256 seeds** identical (1,992,823 decisions). Total **320 seeds, 2,490,596 decisions**,
  byte-identical, `compare_dumps.py` exit 0 on both. Dump campaign results also match
  (59/43 and 241/190, same dec/ep, all non-wall fields identical).
- **Verdict:** promoted. Picks identical on all 320 seeds and paired ms/ep improves 83.89%
  and 83.90%, far above the 1% bar. Defaults stay exactly as before: agent `reflux-pick`,
  actor `reference/pukey-ai/release-v9/model.pukey`, `T1_GATE=1`, `T1_K=4`, `T1_MIN=0.0`,
  `T1_TRICK=0`, `GATE_CRITIC=0`, `PND_WEIGHT=0.0`, `POST_GATE=0.0`, `POST_W=0.24`, `LEAF=w`,
  `MARGIN=0.01`, rollout off (triggers 0), caches on. No new knob.

After the change (same profile method, `profile-cand-540000-64.txt`, profiled wall
3,864.2 ms/ep): actor forward 3,590.66 ms/ep (92.92%, 478.70 us/call, 6.29x faster per call),
T1 compares 207.24 ms/ep (5.36%, 5.398 ms/compare; critic 115.32 / 2.98%, CRN 91.92 /
2.38%), other search/EV 51.18 (1.32%), obs/features 8.34 (0.22%), everything else 6.78
(0.18%). What is left: the actor forward is still 92.9% of time (emulated split-FMA MACs,
~478.7 us/call). Next levers: pre-split weights (`w_hi`/`w_lo` stored at load to drop 2 bit
ops/MAC), a decision-level actor cache (7,500.84 forwards/ep; T1 leg cache already hits
25.46%), then T1 compares (38.39/ep, 5.398 ms each).

`cargo test --release`: rc 0, 25 suites ok, 0 failed (`tools/policy/runs/speed4/cargo_test.log`).
Raw: `benchmarks/raw/speed4-*.json` (profile, clean, dump, plus `.prof.json`); logs, binaries,
dumps, scripts (`run_all.sh`, `profile_report.py`, `compare_dumps.py`, `summarize.py`) and
`summary.txt` in `tools/policy/runs/speed4/`.

## Speed5: pre-split weights, AVX (no FMA), final 1024-seed standings (2026-12-25, two changes promoted)

Job: finish the micro-optimizations under the identical-action rule, then one clean fresh paired
comparison against `pukey-policy` on 720000:1024. Each change was proved against the previous
promoted default binary on 540000:64 (3 alternating clean rounds) and fresh 710512:256 (1 clean
pair), with per-decision action-dump byte comparison on both ranges. All runs `--jobs 16`.

| Change | Range | Baseline ms/ep | Candidate ms/ep | Paired ms/ep | % | ms/dec base -> cand | Dumps | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| pre-split weights | 540000:64 | 3,910.7 | 2,250.6 | -1,660.2 | -42.45% | 0.5028 -> 0.2894 | 64/64 (497,773) | **promoted** |
| pre-split weights | 710512:256 | 4,050.6 | 2,338.7 | -1,711.9 | -42.26% | 0.5203 -> 0.3004 | 256/256 (1,992,823) | **promoted** |
| AVX build (`+avx`, no FMA) | 540000:64 | 2,220.9 | 1,495.6 | -725.2 | -32.66% | 0.2855 -> 0.1923 | 64/64 (497,773) | **promoted** |
| AVX build (`+avx`, no FMA) | 710512:256 | 2,340.8 | 1,525.6 | -815.3 | -34.83% | 0.3007 -> 0.1960 | 256/256 (1,992,823) | **promoted** |
| T1 forced single-action leg fast path | 540000:64 | 1,466.1 | 1,466.4 | +0.3 | +0.02% | 0.1885 -> 0.1885 | 64/64 | not promoted (reverted) |
| T1 forced single-action leg fast path | 710512:256 | 1,528.4 | 1,536.0 | +7.6 | +0.50% | 0.1963 -> 0.1973 | 256/256 | not promoted (reverted) |

All rows kept clears and zero-death identical: 59/64 and 43/64 on 540000:64, 241/256 and
190/256 on 710512:256; every episode matches on all non-wall fields. Job walls: pre-split
49.6 -> 28.7 s (64) and 66.4 -> 38.1 s (256); AVX 28.6 -> 19.0 s (64) and 38.2 -> 24.9 s (256).

- **Pre-split weights** (`vendor/pukey-engine/src/cpu_infer.rs`): `LinearW::new` pre-computes
  `w_hi`/`w_lo` (mingw `fmaf` Dekker split: `hi = bits & !0x1fff`, `lo = w - hi` with the zero
  sign copied). The default x86_64-pc-windows-gnu `matvec_bias` splits the input once per call
  into thread-local `XSPLIT` buffers and runs `fma_parts` (`z + whi*xhi + (whi*xlo + wlo*xhi)
  + wlo*xlo`) in the original row-tiling / lane-tree / tail order. Splits leave the inner loop;
  bits are unchanged. Other targets keep the original `mul_add` matvec; `fill_linear` in the
  tests refreshes splits after mutating `w`.
- **AVX build** (`.cargo/config.toml`): `[target.x86_64-pc-windows-gnu] rustflags =
  ["-C", "target-feature=+avx"]`. 256-bit float mul/add with the `fma` target feature still
  off: same IEEE round-to-nearest bits as SSE2, no contraction, action dumps identical on both
  ranges. Portability: default build on this target now needs an AVX CPU (Intel Sandy Bridge
  2011+ / AMD Bulldozer 2011+); the flag is scoped to that target triple. `pukey-policy`
  actions old build vs new (540000:16) are identical too: 16/16 seeds, 128,550 decisions; wall
  4.1 -> 1.5 s.
- **Decision-level actor cache trial (not promoted, reverted)**: one exact `(obs bytes, mask)`
  actor-step cache shared by decisions and T1 legs (same u128 key as the T1 actor cache).
  Profile 540000:64: cap 32,768 gave 13.73 decision hits/ep out of 7,500.84 forwards (0.18%;
  all-call hits 86.66/ep = 1.11% incl. T1 leg hits 72.92/ep); cap 1,000,000 gave 16.0
  decision hits/ep (0.21%; all-call 89.25/ep = 1.15%); profiled wall 2,241.8 / 2,309.2 ms/ep.
  Below the 1% bar; reverted `src/campaign/{pukey,rollout_gate,profile}.rs`.
- **T1 compare cost trial (not promoted, reverted)**: in `T1Gate::leg_score`, a state with one
  legal action returns it directly (as `run_episode` does), skipping cache lookup and actor
  forward; picks stayed identical (dumps 64/64 and 256/256) but paired ms/ep was +0.02% (64)
  and +0.50% (256), so it was reverted. Remaining T1 cost is intrinsic forwards: final profile
  T1 compares 78.15 ms/ep = 5.35% (2.036 ms/compare; critic eval 44.17 ms/ep = 3.02%,
  197.57 us per raw critic forward; CRN rollouts 33.98 ms/ep = 2.33%). Critic cache hits are
  6.97% and leg actor hits 25.46% (cache caps are not reached on 64 or 256 seeds; they are
  intrinsic repeats).
- **Allocator check**: the actor forward uses the thread-local `CpuScratch` (resized once per
  thread) and stack arrays; no per-call `Vec` allocation or clone inside the actor share. Final
  profile: everything else 7.12 ms/ep (0.49%), of which other bookkeeping / alloc / clone is
  3.28 ms/ep (0.22%). No arena was needed.
- **Final profile** (540000:64, profiled wall 1,461.0 ms/ep, `final-profile-540000-64.txt`):
  actor forward + heads 1,314.22 ms/ep (89.95%, 175.21 us/call, 17.2x faster per call than the
  3,009 us baseline), T1 compares 78.15 (5.35%), pick solver 53.14 (3.64%, 79.90 us/call),
  obs/features 8.40 (0.58%), everything else 7.12 (0.49%). The actor matvec is now at SSE/AVX
  float throughput for the exact 8-op mingw-fma emulation; pick solver is the next stand-alone
  share.

### Final standings: default vs `pukey-policy`, fresh 720000:1024

One sequential clean job (`tools/policy/runs/speed5/final_run.sh`, `--jobs 16`, same binary md5
`7c0b189dcf549acf3dec72ff06a5f9c0`), fresh seeds 720000..721023. `reflux-pick` ran
06:59:14-07:00:54, then `pukey-policy` 07:00:54-07:02:21; no other load.

| Arm | Clears | Zero-death | ms/ep | ms/dec | dec/ep | Job wall |
|---|---:|---:|---:|---:|---:|---:|
| `reflux-pick` (default) | **955/1024** (93.26%) | **763/1024** (74.51%) | 1,553.3 | 0.2007 | 7,739.7 | 99.9 s |
| `pukey-policy` | 938/1024 (91.60%) | 726/1024 (70.90%) | 1,349.2 | 0.1822 | 7,404.2 | 86.8 s |

- **Clears:** reflux-only 56, pukey-only 39, net **+17 for reflux**; McNemar **p = 0.10017** -
  **not < 0.05** (not proven).
- **Zero-death:** reflux-only 199, pukey-only 162, net **+37 for reflux**; McNemar
  **p = 0.05798** - **not < 0.05** (not proven).
- **Speed:** reflux-pick costs **+204.1 ms/ep (+13.14%)** more than pukey-policy (paired median
  +185.8 ms/ep); ms/decision 0.2007 vs 0.1822 (+0.0185 ms/dec, +10.15% vs pukey's 0.1822);
  dec/ep +335.5. Both arms use the new AVX build, so both walls are far below the old
  23-26 s/ep records; pukey-policy picks are unchanged (16/16 seeds, 128,550 decisions checked
  old vs new build).

Defaults unchanged: agent `reflux-pick`, actor `reference/pukey-ai/release-v9/model.pukey`,
`T1_GATE=1`, `T1_K=4`, `T1_MIN=0.0`, `T1_TRICK=0`, `GATE_CRITIC=0`, `PND_WEIGHT=0.0`,
`POST_GATE=0.0`, `POST_W=0.24`, `LEAF=w`, `MARGIN=0.01`, rollout off, caches on. No new knob; no
`ui/` edit. `cargo test --release`: rc 0, 25 suites ok, 0 failed
(`tools/policy/runs/speed5/cargo_test.log`). Raw:
`benchmarks/raw/speed5-*.json` and `benchmarks/raw/final-720000-1024-{reflux,pukey}.json`; logs,
binaries, dumps, scripts, proof files and `summary.txt` / `final-summary.txt` in
`tools/policy/runs/speed5/`.

## Speed6: 4096-seed proof, T1 compare trials, decision-phase histogram (2026-12-25, nothing promoted)

### 4096-seed proof: default vs `pukey-policy` on fresh 730000:4096

One clean sequential job (`tools/policy/runs/speed6/proof_run.sh`, `--jobs 16`, same binary md5
`7c0b189dcf549acf3dec72ff06a5f9c0` = speed5 final default). `reflux-pick` ran 07:07:50-07:14:25
(395.8 s job wall), then `pukey-policy` 07:14:26-07:20:14 (348.4 s); no other load.

| Arm | Clears | Zero-death | ms/ep | ms/dec | dec/ep | Job wall |
|---|---:|---:|---:|---:|---:|---:|
| `reflux-pick` (default) | **3857/4096** (94.17%) | **3072/4096** (75.00%) | 1,544.0 | 0.1973 | 7,826.4 | 395.8 s |
| `pukey-policy` | 3758/4096 (91.75%) | 2855/4096 (69.70%) | 1,358.8 | 0.1830 | 7,427.1 | 348.4 s |

- **Clears:** reflux-only 261, pukey-only 162, net **+99 for reflux**; exact McNemar
  **p = 1.704e-06** (< 0.05). **Zero-death:** reflux-only 853, pukey-only 636, net **+217 for
  reflux**; exact McNemar **p = 2.056e-08** (< 0.05). Both columns are significant.
- **Speed:** reflux-pick costs **+185.2 ms/ep (+13.63% vs pukey)** more (paired median +156.0 ms);
  ms/decision 0.1973 vs 0.1830 (+0.0143, +7.83%); dec/ep +399.3.
- **256-seed subset (not required, full sample already < 0.05):** first 256 seeds
  730000:256: clears reflux 240 vs pukey 228, net +12, p = 0.05761 (not < 0.05); zero-death
  198 vs 176, net +22, p = 0.02138. Across 16 disjoint 256-seed blocks, net was positive in
  14/16 blocks for clears (range -5..+12) and 14/16 for zero-death (range -7..+37).

### T1 compare trials (all reverted: picks identical, none reaches the 1% bar)

Each trial was timed against the speed5 default base on 540000:64 (3 alternating clean pairs)
and fresh 710512:256 (1 clean pair), `--jobs 16`, and action-dumped on both ranges. All dumps
were identical: 64/64 seeds (497,773 decisions) and 256/256 seeds (1,992,823 decisions).

| Trial | 540000:64 ms/ep (base -> cand, paired) | 710512:256 ms/ep (base -> cand, paired) | Verdict |
|---|---:|---:|---|
| `t1exit`: bounded early exit of CRN pairs | 1,472.1 -> 1,477.4 (+0.36%) | 1,526.0 -> 1,545.2 (+1.26%) | rejected |
| `t1inv`: clone removal + obs reuse + seed-clone hoist | 1,485.7 -> 1,479.8 (-0.39%) | 1,533.6 -> 1,533.9 (+0.02%) | rejected |
| `t1scratch`: dedicated reusable actor scratch vs TLS scratch | 1,505.7 -> 1,470.5 (-2.34%) | 1,529.6 -> 1,554.6 (+1.64%) | rejected (opposite signs = noise) |

- **Early exit bound:** a leg score is in [-100, 85.5] (`-W_BUST_FATAL = -100`; max critic
  utility `5*1 + 0.5*99 + 25*1 + 6*1 = 85.5`, value bins 0..99), so one pair can swing by
  185.5. With K=4 and `t1_min=0.0`, a sound early exit can only fire after 2 pairs if
  `|sum| >= 371` (impossible: max 371 only at exact extremes) or after 3 pairs if
  `|sum| > 185.5`. A 4-seed gate dump (540000:4, 140 compares, 560 legs) had pair diffs min
  -43.16, p50 0.00, p95 0.92, p99 38.29, max 43.12 and **0 sound early exits**. Even an
  unsound `|sum| > 20` after 2 pairs hit only 10/140 compares (7%), worth at most ~3.5% of T1
  (~0.19% of total). The bound check alone made the run slightly slower.
- **Why non-forward work cannot pass:** final T1 profile is 78.15 ms/ep (5.35% of total):
  critic 44.17 (forward 43.69 + obs/cache 0.48), leg actor 33.09 (214.4 forwards/ep), other
  (clones, steps, masks, loop) 0.89 (0.06% of total). Network forwards are 77.26 ms/ep (98.9%
  of T1); 1% of total needs 14.6 ms/ep = ~19% of T1. `t1inv` removed 8 clones/compare and one
  duplicate `write_obs`/leg miss; `t1scratch` swapped TLS scratch for a per-gate scratch. Both
  are inside that 0.89 ms/ep envelope (plus noise).
- **Scratch check:** both critic and actor leg paths already reuse persistent `CpuScratch`
  buffers (`ensure_arch` returns immediately; no per-leg allocation or zero refill).

### Per-phase decision histogram (540000:64, measurement only)

Added compile-time `speed-profile` phase counters in `src/campaign/mod.rs` and
`src/campaign/profile.rs` (default build compiles none of it; behavior unchanged). Both arms on
540000:64, mean steps per episode (64 seeds; `/` = split within the row):

| Phase / step kind | reflux-pick | pukey-policy | diff | % of diff |
|---|---:|---:|---:|---:|
| BoardReroll steps (action phase) | 2,647.05 | 2,566.19 | +80.86 | 54.3% |
| &nbsp;&nbsp;agent-called | 2,601.97 | 2,523.88 | +78.09 | 52.4% |
| &nbsp;&nbsp;AcceptBoard / RerollBoard | 1,136.09 / 1,510.95 | 1,114.44 / 1,451.75 | +21.65 / +59.20 | |
| SelectGlass steps (picks) | 1,336.66 | 1,313.47 | +23.19 | 15.6% |
| &nbsp;&nbsp;agent-called | 1,336.66 | 1,313.47 | +23.19 | 15.6% |
| &nbsp;&nbsp;single-slot / first of Double-Fist | 1,126.27 / 210.39 | 1,105.97 / 207.50 | +20.30 / +2.89 | |
| TrickPhase steps (trick selects) | 2,648.67 | 2,619.80 | +28.88 | 19.4% |
| &nbsp;&nbsp;agent-called | 2,472.38 | 2,443.41 | +28.97 | 19.5% |
| &nbsp;&nbsp;EndTrickPhase / item or trick use | 827.00 / 1,821.67 | 812.55 / 1,807.25 | +14.45 / +14.42 | |
| DiscardExcess steps | 382.03 | 370.50 | +11.53 | 7.7% |
| FamRuleSuggest steps | 506.45 | 496.66 | +9.80 | 6.6% |
| SoulShop steps | 256.84 | 262.19 | -5.34 | -3.6% |
| Terminal phase steps | 0.00 | 0.00 | 0.00 | 0.0% |
| Forced single-action steps (all phases) | 274.80 | 269.97 | +4.83 | 3.2% |
| Steps in rounds >= 90 (late game) | 1,265.69 | 1,274.53 | -8.84 | -5.9% |
| Steps in round 99 | 143.00 | 144.12 | -1.12 | -0.8% |
| **Total decisions** | **7,777.70** | **7,628.80** | **+148.91** | 100% |

Cross-checks: JSON decisions/ep, profile `decisions_n` and the sum of phase steps all agree
(7,777.70 / 7,628.80); clears 59/64 vs 61/64; zero-death 43/64 vs 47/64; turns/ep 1,136.1 vs
1,114.4; mean round reached 92.97 vs 94.69.

- On 540000:64 the excess is +148.9 dec/ep (same direction as +335.5 on 720000:1024 and +399.3
  on 730000:4096). **BoardReroll holds the largest share: +80.9 dec/ep (54%),** mostly extra
  RerollBoard steps (+59.2) on +21.7 extra turns (AcceptBoard +21.6). **TrickPhase is +28.9
  (19%)** (EndTrickPhase +14.5, item/trick use +14.4), **SelectGlass +23.2 (16%)**, and the
  macro phases net +16.0 (7.7% + 6.6% - 3.6%). Terminal adds 0 (the loop stops before any
  decision in Terminal); forced single-action steps add only +4.8. Late-game depth is not the
  cause on this seed set: pukey reached a higher mean round and had more rounds >= 90 steps.

### Outcome

Nothing promoted in speed6. Defaults unchanged: agent `reflux-pick`, actor
`reference/pukey-ai/release-v9/model.pukey`, `T1_GATE=1`, `T1_K=4`, `T1_MIN=0.0`, `T1_TRICK=0`,
`GATE_CRITIC=0`, `PND_WEIGHT=0.0`, `POST_GATE=0.0`, `POST_W=0.24`, `LEAF=w`, `MARGIN=0.01`,
rollout off, caches on. Source changes kept: compile-time `speed-profile` histogram counters
(`mod.rs`, `profile.rs`) and an exact-binomial overflow fix for >1023 discordant pairs in
`tools/tune/paired_detail.py` (old 1024 p-values reproduced: 0.10017 / 0.05798). Final default
binary md5 `20d361161e7ffe75ba3367381c2edfac` (line-number-only change; 64/64 action dumps
identical to base, 497,773 decisions). `cargo test --release`: rc 0, 25 suites ok, 0 failed
(`tools/policy/runs/speed6/cargo_test.log`). Raw:
`benchmarks/raw/proof730000-{reflux,pukey}.json`, `benchmarks/raw/speed6-*.json`; logs,
binaries, dumps, scripts, proof files and `summary.txt` in `tools/policy/runs/speed6/`. No
`ui/` edit.

## Speed7: fair paired speed metrics, actor-forward breakdown, pick-cost trials (2026-12-25, nothing promoted)

### Step 1 — fair paired speed metrics (proof 730000:4096)

Same raw proof files as speed6 (`benchmarks/raw/proof730000-{reflex,pukey}.json`; clears 3857 vs
3758, p=1.704e-06; zero-death 3072 vs 2855, p=2.056e-08). Script
`tools/policy/runs/speed7/fair_metrics.py`; raw `benchmarks/raw/speed7-fair-metrics.json` and text
`tools/policy/runs/speed7/fair-metrics.txt`. `ms/dec` and `ms/turn` use ratio of sums (mean wall /
mean decisions or turns), matching the proof summary; `ms/ep` is mean wall per episode.

| Set | n | arm | ms/ep | us/decision | ms/turn | dec/ep | turns/ep | dec/turn |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| all 4096 | 4096 | reflux | 1543.99 | 197.28 | 1.346 | 7826.4 | 1146.9 | 6.824 |
| | | pukey | 1358.80 | 182.95 | 1.253 | 7427.1 | 1084.6 | 6.848 |
| | | delta | +185.19 (+13.63%) | +14.33 (+7.83%) | +0.093 (+7.46%) | | | |
| both cleared | 3596 | reflux | 1633.88 | 197.17 | 1.346 | 8286.7 | 1214.0 | 6.826 |
| | | pukey | 1474.83 | 183.00 | 1.254 | 8059.1 | 1176.4 | 6.851 |
| | | delta | +159.05 (+10.78%) | +14.17 (+7.74%) | +0.092 (+7.35%) | | | |
| both died | 77 | reflux | 23.53 | 237.45 | 1.284 | 99.1 | 18.3 | 5.408 |
| | | pukey | 41.26 | 175.36 | 1.089 | 235.3 | 37.9 | 6.209 |
| | | delta | -17.73 (-42.97%) | +62.09 (+35.41%) | +0.195 (+17.94%) | | | |

Paired ms/ep diff mean/median: all +185.19/+156.02 ms; both-cleared +159.05/+155.21 ms;
both-died -17.73/+1.18 ms. Subset sizes: only reflux cleared 261, only pukey cleared 162.

**Honest speed number: ms/decision** (197.28 vs 182.95 us, +7.83%). Both arms pay the same
mandatory model forward per decision (~96.5% of decisions make one actor forward); ms/ep charges
reflux for extra turns and decisions in games it wins or keeps playing. Even on both-cleared seeds
reflux still has +2.8% decisions/ep and +3.2% turns/ep, and ms/ep narrows only from +13.63% to
+10.78%. ms/decision is stable across all seeds (197.28 us) and both-cleared (197.17 us). The
both-died subset is 77 episodes and reflux dies sooner there (99 vs 235 dec/ep), so its ms/ep
advantage is shorter episodes, not cheaper decisions (ms/dec +35.41%).

### Step 2 — one forward by layer group, forward counts, arithmetic

Single-thread warm probe (`tools/policy/runs/speed7/speed7_probe.rs`, seed 540000 first interactive
state per phase, actor TLS forward repeated 400x; raw `benchmarks/raw/speed7-forward-breakdown.json`,
text `tools/policy/runs/speed7/forward-breakdown.txt`):

| Group (us) | SelectGlass | BoardReroll | TrickPhase | SoulShop | DiscardExcess | FamRuleSuggest |
|---|---:|---:|---:|---:|---:|---:|
| wall | 100.07 | 89.77 | 97.26 | 113.14 | 87.50 | 75.87 |
| embed_global+slots | 1.55+0.79 | 1.48+0.75 | | | | |
| in_proj_pool | 13.15 | 12.70 | | | | |
| attn qkv+core+out | 5.34+2.10+1.96 | 5.06+1.98+1.88 | | | | |
| moe1+moe2 | 29.20+29.27 | 28.08+28.07 | | | | |
| token_ffn | 8.50 | 8.00 | | | | ~2.3 |
| final_ln | 0.36 | 0.34 | | | | |
| heads | head_slot 6.70 + softmax 0.13 | head_board 0.46 | | head_shop 7.81, offer embed 1.45 | | |
| unaccounted | 0.84 | 0.77 | | | | |

SelectGlass shares: MoE1+MoE2 58.5 us (58%), in_proj 13.2 us (13%), token_ffn 8.5 us (8.5%),
attention 9.4 us (9.4%), heads 6.8 us (6.8%), embed 2.3 us (2.3%), final_ln 0.4 us. On
FamRuleSuggest (macro phase, one active token) token_ffn is only ~2.3 us and attention ~1.2 us;
MoE + in_proj still dominate. Critic on SelectGlass obs: 120.82 us single-thread (trunk groups
107.56, critic heads 13.26). Heads are already mask-conditional: only legal groups/slots/offers
run (no large unused head).

Forward counts (16-job `speed-profile`, seeds 540000:64; raw
`benchmarks/raw/speed7-profile-{reflux,pukey}.json`):

| Per episode | reflux | pukey |
|---|---:|---:|
| decisions | 7777.7 | 7628.8 |
| act calls | 7502.9 | 7358.8 |
| decision actor forwards | 7500.8 (0.9644/dec, 0.9997/act) | 7358.8 (0.9646/dec, 1.0000/act) |
| T1 critic forwards | 221.2 | 0 |
| T1 leg actor forwards | 214.4 | 0 |
| total actor+critic forwards | 7936.4 (1.0204/dec) | 7358.8 (0.9646/dec) |
| actor forward us/call | 178.99 | 178.33 |
| actor forward ms/ep | 1342.6 | 1312.3 |
| T1 compare ms/ep | 79.4 (critic 44.4 + leg actor 33.7) | 0 |
| pick solver ms/ep | 52.0 | 0 |
| obs decision us | 0.96 | 0.95 |
| sim step us | 0.36 | |

Reflux's extra actor forwards come from T1 (221.2 critic forwards at 120.82 us + 214.4 leg actor
forwards), 435.6/ep = +5.6% over decision forwards; T1 runs 38.4 compares/ep, 237.7 evals/ep,
16.6 critic cache hits/ep (7.0%). Decision actor forward is one per non-forced action; ~3.5% of
decisions are forced actions without a model call. A 1-job profile (4 seeds, raw
`speed7-profile-reflex-jobs1.json`) gives reflux actor forward 92.48 us/call vs 178.99 with 16 jobs
(all-core/SMT slowdown ~1.9x); both arms use the same forward. Per-call forward cost differs only
+0.37% (178.99 vs 178.33 us). Per-decision gap +14.33 us = actor-call +0.6 us + T1 compare +10.2 us
+ pick solver +6.7 us + phase-mix/other ~-3.2 us. Pukey's whole decision is essentially its 0.9646
actor forwards/dec x 178.33 us = 172.0 us/dec; its extra per-decision cost is runner/obs overhead.

Arithmetic check:
- Weights are f32 row-major and pre-split at load into `w_hi`/`w_lo`; `matvec_bias_split` /
  `fma_parts` reproduces mingw `fmaf` Dekker order bit-exactly. Hardware FMA differs on 23.9% of
  triples and would change dumps. Throughput ~8-10 Gweights/s single-thread is near the AVX1
  8-op/weight ceiling: no dtype/layout headroom without a behaviour change.
- The input split (`XSPLIT` TLS) is computed once per matvec call; the only other copy is the
  256-float `h_a -> ent_in` per needed slot/offer.
- Heads are mask-conditional; on SelectGlass `fc2` emits 6 outputs where only index 5 is used
  (~0.1 us, not worth changing). No unused head of size.
- Critic is not run twice on the same state: the decision path has no critic; T1 caches critic
  evals (7.0% hits, 221.2 forwards/ep) and the pick solver uses the W continuation table.
- MoE1+MoE2 (~58% of the forward) and in_proj (~13%) dominate; the model is shared with pukey.

### Trials, outcome

- **Trial A — hand-independent W-leaf shortcut** (skip next-turn hand/discard enumeration, since
  W Continue ignores hand/coins): pick solver 52.04 -> 47.45 ms/ep (~4.6 ms) but **behaviour
  changed**: 540000:64 action dumps only 8/64 identical, clears 60 vs 59, zero-death 50 vs 43
  (exact-EV tie ordering changed by `sum p_i*v` vs `v` rounding). Reverted.
- **Trial B — exact bit-preserving W-leaf fast path** (`continue_single_value`: skips discard
  search and repeated leaf evals but keeps the same probability sequence and `p*v` accumulation
  bits): summary identical on 540000:64 (7777.7 dec/ep, 59 clears, 43 zero-death). Saved only
  0.25 ms/ep at 16 jobs (52.04 -> 51.79; -0.02% of ep) and 1.08 ms/ep single-thread (30.10 ->
  29.02; -0.13% of ep, 4 seeds). Far below the 1% bar; rejected before full dumps/proof.
- **Trial C — TLS cache for ContinuationCache tables**: pick 52.04 -> 52.01 ms/ep, no gain.

No trial met identical action dumps + >=1% paired ms/ep. **Nothing promoted; no speed7 paired proof
run.** The shared actor forward is at its arithmetic ceiling, T1 is required behaviour, and the
pick solver is only 6.7 us/dec (3.4%) — the largest remaining avoidable costs are all below the
1% bar or change behaviour.

### Outcome

Nothing promoted in speed7. Defaults unchanged: agent `reflux-pick`, actor
`reference/pukey-ai/release-v9/model.pukey`, `T1_GATE=1`, `T1_K=4`, `T1_MIN=0.0`, `T1_TRICK=0`,
`GATE_CRITIC=0`, `PND_WEIGHT=0.0`, `POST_GATE=0.0`, `POST_W=0.24`, `LEAF=w`, `MARGIN=0.01`,
rollout off, caches on. All speed7 experimental/diagnostic edits reverted (campaign files match
speed6 backups); `cargo test --release`: rc 0, 25 suites ok, 0 failed
(`tools/policy/runs/speed7/cargo_test.log`). Restored default build action dumps identical to
base on 540000:64: 64/64 seeds, 497,773 decisions (`tools/policy/runs/speed7/final-dumps.txt`;
note Rust release binaries here are not bit-reproducible across rebuilds, md5 varies per build,
so equality is via dumps/tests). Raw: `benchmarks/raw/speed7-*.json`; scripts, logs, binaries,
dumps, `fair-metrics.txt`, `forward-breakdown.txt`, `summary.txt` in `tools/policy/runs/speed7/`.
No `ui/` edit.

## T1 cost arms: T1_K=2, T1_K=3, full-size gate critic with confidence gate (2026-12-25; Arm A promoted)

Fresh proof set **740000:4096**, `--jobs 16`, sequential clean job for each proof. Proof A/B job:
pukey-policy, default K=4, Arm A `REFLUX_T1_K=2`, Arm B `REFLUX_T1_K=3`; proof C job: Arm C then
pukey-policy. Raw: `benchmarks/raw/t1cost-*.json`; logs, binaries, tuning runs and `summary.txt`
in `tools/policy/runs/t1cost/` (`proof_ab.log`, `proof_c.log`).

| Arm | Clears | Zero-death | ms/ep | us/dec | ms/turn | dec/ep | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| pukey-policy (job A/B) | 3773 (92.11%) | 2913 (71.12%) | 1366.23 | 183.35 | 1.2553 | 7451.6 | 350.3 |
| default K=4 (job A/B) | 3868 (94.43%) | 3121 (76.20%) | 1621.57 | 206.44 | 1.4089 | 7855.0 | 415.7 |
| **Arm A K=2** (job A/B) | 3863 (94.31%) | 3076 (75.10%) | **1517.71** | **193.71** | **1.3227** | 7834.7 | 389.1 |
| Arm B K=3 (job A/B) | 3874 (94.58%) | 3073 (75.02%) | 1554.53 | 198.16 | 1.3532 | 7844.7 | 398.6 |
| Arm C full gate critic | 3864 (94.34%) | 3122 (76.22%) | 1573.20 | 200.47 | 1.3682 | 7847.5 | 406.8 |
| pukey-policy (job C) | 3773 (92.11%) | 2913 (71.12%) | 1356.44 | 182.03 | 1.2463 | 7451.6 | 351.5 |

Paired exact two-sided McNemar vs pukey (own job): default K=4 clears 247/152 net +95
(p=2.28e-06), zero-death 817/609 net +208 (p=4.00e-08); Arm A clears 250/160 net +90
(p=1.02e-05), zero-death 820/657 net +163 (p=2.45e-05); Arm B clears 250/149 net +101
(p=4.85e-07), zero-death 811/651 net +160 (p=3.15e-05); Arm C (vs job-C pukey) clears 247/156
net +91 (p=6.76e-06), zero-death 818/609 net +209 (p=3.47e-08).

Paired vs current default K=4: Arm A clears 81/86 net -5 (p=0.757), zero-death 407/452 net -45
(p=0.133), ms/ep -103.87 (-6.41%), us/dec -12.72 (-6.16%), ms/turn -0.086 (-6.11%); Arm B
clears 38/32 net +6 (p=0.550), zero-death 247/295 net -48 (p=0.0434), ms/ep -67.04 (-4.13%),
us/dec -8.27 (-4.01%), ms/turn -0.056 (-3.95%); Arm C (different job) clears 1/5 net -4
(p=0.188), zero-death 18/17 net +1 (p=1.000), raw ms/ep -48.37 (-2.98%), us/dec -5.97
(-2.89%). Arm B vs Arm A: clears 70/59 net +11 (p=0.379), zero-death 396/399 net -3
(p=0.943), ms/dec +4.45 us. Clears per unit of time (clears / (ms/ep / 1000)): K=2 2545.3,
K=3 2492.1, C 2456.1, K=4 2385.3. **K=3 does not hold clears better than K=2 per unit of time:**
+11 clears (+0.28%, p=0.379) for +36.8 ms/ep (+2.4%), so K=2 is 2.1% better on clears/time and
2.5% better on zero-death/time.

**Arm A (T1_K=2) PASSES:** beats pukey on clears (p=1.0e-05) and zero-death (p=2.5e-05); ms/dec
193.71 vs default 206.44 us (-12.72 us, -6.16%) and ms/ep -103.87 (-6.41%). vs pukey: +10.37
us/dec (+5.65%), +151.47 ms/ep (+11.09%). The earlier K=2 rejection was a wall-time bar when
runs cost 24 s/ep; under the new rule (beat pukey clears+zero-death at p<0.05 and do not lose
ms/dec vs default) it passes.

**Arm B (T1_K=3) PASSES the written bars** (pukey p=4.9e-07 / 3.2e-05; ms/dec -8.27 us vs
default) but is slower than Arm A and holds clears worse per unit of time; not chosen.

**Arm C (full-size gate critic).** New action-conditioned MLP `401 -> 256 -> 256 -> 256 -> 256
-> 1`: **300,545 params = 38.4%** of the full critic 782,733, hidden width 256, four hidden
layers. Input is the root 398-float observation rearranged for the candidate slot (global 182,
selected slot 24, other two slots 48, offers 144) plus a 3-float slot one-hot; two scores per
compare give the predicted U margin. Data: root dump (`REFLUX_GATE_ROOT_DUMP`) on old seeds
500000:256 and 510000:256 (default K=4), 20,313 exact compares (9,917 + 10,396): root obs,
slot A/B, K, exact U margin f64, exact compare result. Trainer `tools/tune/train_full_gate_critic.py`:
MSE on the exact U margin + ranking loss on non-tie compare results; 85 held-out episodes /
3,443 compares. Best epoch 100: val MSE 61.62 vs target variance 80.7 (R^2 0.24), top-1
agreement 53.1%; confidence table: thresh 5 coverage 7.9% agreement 72.8%, thresh 15 coverage
2.76% agreement 88.4%, thresh 20 coverage 1.51% agreement 92.3%. Embedded model file (loaded at
runtime): `models/full_gate_critic.fgc`. Gate: `REFLUX_GATE_CRITIC=2` + `REFLUX_FULL_GATE_THRESH`;
if the critic margin between the two candidate slots is >= threshold, use the critic margin and
skip the exact K-leg compare; otherwise run the exact compare. `REFLUX_T1_STATS=1` emits per-episode
`full_hits` / `full_misses` (`tools/policy/runs/t1cost/parse_t1stats.py`).

Threshold tuning on old seeds (used seeds only): th=5 and th=15 gave on 540000:64 default
59/43 -> 60/46 and 60/45; on 500000:256 default 242/191 -> 243/189 (th5) and **242/191 (th15,
equal default, chosen)**. Arm C proof at thresh 15: **hit rate 2.48%** (4,051 confident hits /
163,378 compares; 0.99 compare/ep skipped). Gross skipped exact-compare work: 4,051 compares
(~2.5% of compare work; about 2 ms/ep at the 16-job base T1 compare cost), while the critic scored
both actions on every compare (about 24M MAC/ep), so the true net saving is small and close to
zero. Raw ms/dec 200.47 vs default 206.44 us (-5.97 us, -2.89%) is across different jobs and not
mechanically explained by a 2.5% hit rate; vs same-job pukey it is +18.44 us (+10.13%), and it is
3.4% slower than Arm A (200.47 vs 193.71 us/dec) with +1 clear and +46 zero-death (p=0.126 vs A).
C still beats pukey strongly (p=6.8e-06 clears, p=3.5e-08 zero-death) and has the best zero-death
count (3122), but it needs GATE_CRITIC=2 (default 0 kept) and loses the efficiency tie-break to A.

**Winner: Arm A (T1_K=2), single winner.** Both A and C meet the written pukey + ms/dec bars (A's
speed comparison is same-job; C's raw edge over default is cross-job noise-prone); A has the best
ms/dec (193.71 us, -6.16% vs default), clears +90 vs pukey (C +91), best clears per unit time, and
needs only the T1_K default change. **Default changed: only `REFLUX_T1_K` 4 -> 2** in
`src/campaign/reflux.rs`. Defaults now: agent `reflux-pick`, actor
`reference/pukey-ai/release-v9/model.pukey`, `T1_GATE=1`, `T1_K=2`, `T1_MIN=0.0`, `T1_TRICK=0`,
`GATE_CRITIC=0`, `PND_WEIGHT=0.0`, `POST_GATE=0.0`, `POST_W=0.24`, `LEAF=w`, `MARGIN=0.01`,
rollout off, caches on. New C code is default-off (`REFLUX_GATE_ROOT_DUMP`, `REFLUX_T1_STATS`,
`REFLUX_GATE_CRITIC=2`, `REFLUX_FULL_GATE_THRESH`). Verification: default build on 540000:64 is
identical to explicit `REFLUX_T1_K=2` (60/50, 506,343 decisions, 0 per-episode diffs);
`cargo test --release`: rc 0, 25 suites ok, 0 failed (`tools/policy/runs/t1cost/cargo_test.log`).
No `ui/` edit.

## Pick solver cost: hoisted W table + stack buffers (2026-12-25; byte-identical picks, defaults unchanged)

Fresh proof seeds `750000:4096`, `--jobs 16`, sequential clean job, same binary `p3.exe` for both arms;
raw `benchmarks/raw/pickspeed-*.json`, runs `tools/policy/runs/pickspeed/`.

**Profile (540000:64, current default p0, `REFLUX_PICK_PROF=1`, default off; 45,568 pick solves,
506,343 decisions):** pick solver total 2.8785 s CPU = 5.685 us/decision. Exclusive shares:
continue_leaf_value body (draw distribution + leaf values, excl. discard) 2.3082 s = **80.2%**;
best_discard_value 0.2870 s = **10.0%**; eval_terminal body 0.1101 s = **3.8%**;
pick_options wrapper/other 0.0962 s = **3.3%**; cheer_accum body 0.0507 s = **1.8%**;
make_root 0.0263 s = 0.9%. Every Continue leaf locked `ContinuationCache` (Mutex + HashMap + Arc clone)
per W read, and continue/cheer allocated per-call Vecs.

**Changes kept:** (A) `src/campaign/reflux.rs`: `CampaignTurnValue` hoists `Arc<ContinuationTable>` for the
root `(p_max,f_max)`; `round_leaf_value` uses `table.get()` directly; the Femme's Blessing reduced-max
table is lazy (`OnceLock`). (B) `src/solver.rs`: stack arrays replace per-call Vecs in
`continue_leaf_value`, `eval_terminal` and `cheer_accum` (same accumulation order). (C) coarse timers
behind `REFLUX_PICK_PROF=1` (default off). After A+B+C the same profile gives 0.4304 s pick CPU =
0.850 us/decision (6.7x cheaper in its own timer). First p2 attempt preloaded the low table every pick
and was slower (195.21 us/dec; 391 s proof); made lazy before the final proof.

**Validation:** action dump on 540000:64: 64 seeds, 506,343 action bytes, 0 diffs (0 per-episode diffs);
episode outcomes/decisions identical on 540000:64 (60/50), 750000:256 (244/203), 750000:4096 (3850/3054).
Screen table (`--jobs 16`; 64/256 wall timings vary 1-3%):

| Screen | Arm | Clears | ZD | ms/ep | us/dec | ms/turn |
|---|---|---:|---:|---:|---:|---:|
| 540000:64 | p0 | 60 | 50 | 1496.33 | 189.13 | 1.2953 |
| 540000:64 | p3 | 60 | 50 | 1456.15 | 184.05 | 1.2605 |
| 750000:256 | p0 | 244 | 203 | 1510.86 | 191.55 | 1.3073 |
| 750000:256 | p3 | 244 | 203 | 1517.65 | 192.41 | 1.3132 |

Single-thread 8-seed repeat (4x each): p0 mean 6.4797 s vs p3 6.4251 s (-0.84%). Same-set 750000:4096
baseline check (p0, after proof): 1504.549 ms/ep, 192.6492 us/dec, 1.3157 ms/turn, 385.8 s wall vs p3
proof 1504.343, 192.6228, 1.3155, 386.1 s (net -0.026 us/dec, -0.014%; total wall near noise).

**Proof (750000:4096, `--jobs 16`, p3.exe for both arms):**

| Arm | Clears | ZD | ms/ep | us/dec | ms/turn | dec/ep | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| pukey-policy | 3741 | 2910 | 1349.755 | 182.6572 | 1.2501 | 7389.6 | 346.7 |
| default (p3) | 3850 | 3054 | 1504.343 | 192.6228 | 1.3155 | 7809.8 | 386.1 |
| delta vs pukey | +109 | +144 | +154.589 (+11.45%) | +9.9657 (+5.46%) | +0.0654 (+5.23%) | | +39.4 |

McNemar exact two-sided: clears only_opt=268 vs only_pukey=159, net +109, p=1.49e-07; zero-death
801 vs 657, net +144, p=1.78e-04. Both p<0.05. Previous default proof on 740000:4096 was 193.71 us/dec
vs pukey 183.35 (+5.65%); final 192.62 us/dec is 1.09 us/dec (0.56%) lower and passes clears/zero-death
bars vs pukey. `cargo test --release`: rc 0, 25 suites ok, 0 failed (`tools/policy/runs/pickspeed/cargo_test.log`).
Defaults unchanged; only new knob `REFLUX_PICK_PROF` is default off. No `ui/` edit.

## Night-shift deltaclose: exact scaled-f16 high weights + exact FMA (2026-12-26; byte-identical picks, defaults unchanged)

Reference side-by-side profile on 540000:64 (jobs16, previous default vs pukey, us/dec): env step
0.642 vs 0.625, obs 0.970 vs 0.984, actor forward 173.318 vs 173.369, pick setup build_turn 0.112,
slot signatures 0.025, pick leaf setup ValueNet 5.812, pick search 0.858, T1 gate 5.324 (critic
2.981, leg actor 2.284), other act 0.371 vs 0.218 (positive deltas 12.30, gap 12.24). `opt1` bounds
cache was absent from the tree; the temporary c7 direct-FMA behavior path was reverted to the exact
split-FMA path before measuring.

**Changes kept:** (1) process-wide `ContinuationCache` + hoisted table (already in tree; pick leaf
setup 5.812 -> 2.830 us/dec in the final profile, `pick_net` 1.422 for 83,616 table computes);
(2) exact split-FMA fast path (`vendor/pukey-engine/src/cpu_infer.rs`, FastFmaGuard only for reflux
net calls) reproducing mingw `fma_parts` bits; (3) new exact scaled-f16 high-part packing: `w_hi16`
stores the f16 bit pattern of `w_hi * 2^13` (all 1,540,888 model values roundtrip exactly; decoded
with F16C `_mm256_cvtph_ps` then exact `x 2^-13`), `w_lo` stays f32; 6 bytes/weight instead of 8
(25% less weight traffic per forward), runtime `has_f16c()` fallback to the f32 split path. Under
jobs16 memory contention this cut reflux actor forward to 146.717 vs pukey 170.225 us/dec in the
final 540000:64 profile (agent_act 156.374 vs 171.399; pick_value 2.830; T1 compare 4.503, critic
2.541, leg actor 1.904). Reverted below the 1% bar: `LeafPredCache` (~0.18 us/dec profile), T1
forced-single-action actor skip (~0.2 us/dec), and an on-the-fly AVX2 exact split (11% slower at
jobs4, 5% slower at jobs16). No new knobs.

**Validation:** final action dump on 540000:64 vs p3 baseline: 64/64 seeds, 506,343 decisions, 0
diffs; outcomes 60 clears / 50 zero-death identical. `cargo test --release`: rc 0, 0 failed
(`tools/policy/runs/deltaclose/cargo-test-e7.log`).

Screens (`--jobs 16`, same `e7.exe` build both arms, median of 2 runs; runs in
`tools/policy/runs/deltaclose/final-screens/`):

| Screen | Arm | Clears | ZD | ms/ep | us/dec | ms/turn |
|---|---|---:|---:|---:|---:|---:|
| 540000:64 | reflux-pick | 60 | 50 | 1379.7 | 174.38 | 1.19 |
| 540000:64 | pukey-policy | 61 | 47 | 1477.9 | 193.73 | 1.33 |
| 760000:256 | reflux-pick | 243 | 196 | 1311.2 | 166.48 | 1.13 |
| 760000:256 | pukey-policy | 231 | 177 | 1362.7 | 188.01 | 1.29 |

**Proof (fresh `760000:4096`, `--jobs 16`, sequential clean job, same `e7.exe` both arms; raw
`benchmarks/raw/deltaclose-{reflux,pukey}-760000-4096.json`):**

| Arm | Clears | ZD | ms/ep | us/dec | ms/turn | dec/ep | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| pukey-policy | 3760 | 2947 | 1366.492 | 183.9843 | 1.2589 | 7427.2 | 349.8 |
| reflux-pick | 3863 | 3064 | 1302.670 | 166.3946 | 1.1361 | 7828.8 | 333.5 |
| delta vs pukey | +103 | +117 | -63.822 (-4.67%) | -17.5897 (-9.56%) | -0.1228 (-9.75%) | +401.6 | -16.3 |

Exact two-sided McNemar: clears only_reflux=252 vs only_pukey=149 (net +103), p=3.04e-07;
zero-death 762 vs 645 (net +117), p=1.97e-03. Both pass p<0.05. us/dec 166.39 is 9.56% below
pukey (183.98, matching the 183 target level) and 13.59% below the previous default 192.62 us/dec.
Defaults now unchanged: `reflux-pick`, v9 actor, `T1_GATE=1`, `T1_K=2`, `T1_MIN=0.0`, `T1_TRICK=0`,
`GATE_CRITIC=0`, `PND_WEIGHT=0.0`, `POST_GATE=0.0`, `POST_W=0.24`, `LEAF=w`, `MARGIN=0.01`, rollout
off, caches on. No `ui/` edit.

## Deltaclose piece 1: hand-independent W-leaf fast path (e8, 2026-12-26; byte-identical picks)

**Changes kept:** `TurnValue::hand_independent` (default false) and
`CampaignTurnValue::hand_independent` (`hand_values.is_none() && card_bonus == 0.0`);
`TurnValue::continue_value` default empty-hand leaf and W override calling `round_leaf_value`
directly; `best_discard_value`/`continue_leaf_value` fast paths; precomputed
`leaf_lo`/`leaf_hi`/`leaf_span`/`bust_leaf`/`clean_alpha`; skip `leaf_cards` when `card_bonus == 0`;
compact exact draw distribution with `POW07` table, direct `n_drank == 0/1/2` cases and general
`n >= 3` path, keeping the exact probability order and float bits (`src/types.rs`, `src/solver.rs`,
`src/campaign/reflux.rs`). Validation: 540000:64 action dump vs p3: 64/64 seeds, 506,343 decisions,
0 diffs, 60 clears / 50 zero-death; pick timer median ~0.85 -> ~0.45-0.48 us/dec (drop ~0.40-0.42,
bar >= 0.4); `cargo test --release` rc 0.

Screens (`--jobs 16`, same `bin/e8.exe` both arms, 2-run means, `e8-screens/`):

| Screen | Arm | Clears | ZD | ms/ep | us/dec | ms/turn |
|---|---|---:|---:|---:|---:|---:|
| 540000:64 | reflux-pick | 60 | 50 | 1241.9 | 156.98 | 1.075 |
| 540000:64 | pukey-policy | 61 | 47 | 1331.1 | 174.48 | 1.194 |
| 760000:256 | reflux-pick | 243 | 196 | 1258.0 | 159.74 | 1.089 |
| 760000:256 | pukey-policy | 231 | 177 | 1277.7 | 176.28 | 1.209 |

**Proof (fresh `780000:4096`, `--jobs 16`, sequential clean job, same `bin/e8.exe` both arms;
raw `benchmarks/raw/deltaclose-e8-{reflux,pukey}-780000-4096.json`):**

| Arm | Clears | ZD | ms/ep | us/dec | ms/turn | dec/ep | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| pukey-policy | 3791 | 2938 | 1350.584 | 180.4309 | 1.2351 | 7485.3 | 346.2 |
| reflux-pick (e8) | **3882** | **3033** | **1262.223** | **160.4486** | **1.0961** | **7866.8** | **323.6** |
| delta vs pukey | +91 | +95 | -88.361 (-6.54%) | -19.9823 (-11.07%) | -0.1390 (-11.25%) | +381.5 | -22.6 |

McNemar exact two-sided: clears only_reflux=239 / only_pukey=148 (net +91) p=4.33e-06; zero-death
804 / 709 (net +95) p=0.01564. Both pass p<0.05. Defaults unchanged; no new knob.

## Deltaclose piece 2: batched exact critic forward (p2, 2026-12-26; byte-identical picks)

**Changes kept:** `infer_critic_batch_same_order` in `vendor/pukey-engine/src/cpu_infer.rs` computes
up to 4 observations per custom critic forward with the same per-sample FMA/reduction order as
`infer_critic_one` (`infer_batch_critic_seq` is not used). `critic_heads_batch_cached` in
`src/campaign/critic_leaf.rs` checks obs-cache hits/dedups the batch, and `T1Gate` in
`src/campaign/rollout_gate.rs` defers leg critic evals via `LegEnd::Critic` and resolves all pending
legs of one compare in one batch (chunks of 4 when larger). Final AVX2/FMA batch matvec uses R=2
row-pair tiles sharing pre-split f32 weight loads (`matvec_bias_split_fma_batch`), inputs split once
by AVX2 `split_rows_avx2`; exact bit-identical vector SiLU (`silu_inplace_fma_avx2`, batch only);
attention dot loop reordered across keys with the same per-dot j order (ILP only). AVX-512 batch path
was tried and removed: it slowed whole episodes ~8-9% on Ryzen 7 7700 (frequency drop).

Validation: action dumps 540000:64 64/64 seeds, 506,343 decisions, 0 diffs vs p3; 500000:256
256/256 seeds, 2,000,641 decisions, 0 diffs vs e8 base. Exact tests
`critic_batch_same_order_is_bit_identical_to_single` and
`silu_batch_avx2_is_bit_identical_to_scalar` pass; full `cargo test --release` rc 0 all suites.
Profile 540000:64 (`p2-profile-final-540.json`, 2,127 forwards / 506,343 decisions):
`t1_critic_fwd_ns` = 932,421,400 ns = **1.8415 us/dec** (bar <= 2.0; e7 baseline 2.5097, initial
batch 2.2727, AVX2 R=2 pre-extra 2.1724), mean 438.37 us/forward, episode 156.49 us/dec. Clean
paired reflux e8 vs p2 (3 runs each): 540000:64 1237.9 -> 1240.2 ms/ep (+0.19%, noise); 760000:256
1259.3 -> 1250.8 (-0.67%). Final screens (`p2-screens/`, 2-run means, same `bin/p2.exe` both arms):
540000:64 reflux 60/50, 1231.1 ms/ep, 155.61 us/dec, 1.066 ms/turn vs pukey 61/47, 1315.7, 172.46,
1.181; 760000:256 reflux 243/196, 1260.1, 159.99, 1.090 vs pukey 231/177, 1287.8, 177.68, 1.218.

Defaults now (unchanged): `reflux-pick`, v9 model, `T1_GATE=1`, `T1_K=2`, `T1_MIN=0.0`, `T1_TRICK=0`,
`GATE_CRITIC=0`, `PND_WEIGHT=0.0`, `POST_GATE=0.0`, `POST_W=0.24`, `LEAF=w`, `MARGIN=0.01`, rollout
off, caches on. No new knobs; no `ui/` edit. Raw JSON, dumps, screens and profiles are in
`benchmarks/raw/` and `tools/policy/runs/deltaclose/`.

## Final paired proof: current default (e8 + p2) vs pukey-policy (2026-12-26)

Fresh `800000:4096`, `--jobs 16`, one clean sequential job with the same final binary
`tools/policy/runs/deltaclose/bin/final.exe` (md5 `c1890a5bacb6c325e48dabd359cacaf4`) for both arms;
no other load. reflux-pick ran 12:24:28-12:30:01 UTC, then pukey-policy 12:30:01-12:35:46 UTC. Raw:
`benchmarks/raw/deltaclose-final-{reflux,pukey}-800000-4096.json`; status
`tools/policy/runs/deltaclose/proof-final-status.txt`. For comparison the prior fresh proof
`780000:4096` used the e8 default alone (`bin/e8.exe`, same default picks and outcomes as e8 + p2
on the 64- and 256-seed dumps); raw `benchmarks/raw/deltaclose-e8-{reflux,pukey}-780000-4096.json`.

| Set | Arm | Clears | Zero-death | ms/ep | us/dec | ms/turn | dec/ep | wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 780000:4096 | pukey-policy | 3791 (92.55%) | 2938 (71.73%) | 1350.584 | 180.4309 | 1.2351 | 7485.3 | 346.2 |
| 780000:4096 | reflux-pick | **3882 (94.78%)** | **3033 (74.05%)** | **1262.223** | **160.4486** | **1.0961** | 7866.8 | 323.6 |
| 780000:4096 | delta vs pukey | +91 | +95 | -88.361 (-6.54%) | -19.9823 (-11.07%) | -0.1390 (-11.25%) | +381.5 | -22.6 |
| 800000:4096 | pukey-policy | 3762 (91.85%) | 2980 (72.75%) | 1343.221 | 180.8096 | 1.2372 | 7428.9 | 344.4 |
| 800000:4096 | reflux-pick | **3873 (94.55%)** | **3070 (74.95%)** | **1267.332** | **161.1589** | **1.1004** | 7863.9 | 333.0 |
| 800000:4096 | delta vs pukey | +111 | +90 | -75.890 (-5.65%) | -19.6507 (-10.87%) | -0.1368 (-11.06%) | +435.0 | -11.4 |

Exact two-sided McNemar:

| Set | Column | only_reflux | only_pukey | net | p |
|---|---|---:|---:|---:|---:|
| 780000:4096 | clears | 239 | 148 | +91 | 4.33e-06 |
| 780000:4096 | zero-death | 804 | 709 | +95 | 0.0156 |
| 800000:4096 | clears | 274 | 163 | +111 | 1.227e-07 |
| 800000:4096 | zero-death | 762 | 672 | +90 | 0.01873 |

Both fresh sets pass p < 0.05 on clears and zero-death. Speed is lower per decision and per turn
(-10.87% to -11.07% us/dec; -11.06% to -11.25% ms/turn). ms/ep falls less (-5.65% to -6.54%)
because winning reflux runs are longer (+435.0 and +381.5 decisions/ep). Defaults stay as they are:
`reflux-pick`, v9 model, `T1_GATE=1`, `T1_K=2`, `T1_MIN=0.0`, `T1_TRICK=0`, `GATE_CRITIC=0`,
`PND_WEIGHT=0.0`, `POST_GATE=0.0`, `POST_W=0.24`, `LEAF=w`, `MARGIN=0.01`, rollout off, caches on.
No source change after the proof; docs only; no `ui/` edit.
