# policy_gen - teacher shards + soft targets for actor fine-tuning (shard format v2)

Standalone crate (`tools/policy/gen`, its own workspace) that plays seeds on the vendored fast
simulator (`vendor/pukey-sim`) and records every decision where the legal mask has at least 2
actions. Format v2 keeps the v1 files and adds per-row state metadata plus rollout-based soft
targets (ideas T2/T3 of `docs/IDEAS_PUKEY_STRATEGY_V3.md`).

- Teacher: the default `reflux` agent (`make_agent("reflux", None)`): pukey v9 actor + exact
  solver hybrid (cards leaf, margin 0.01, macro lookahead off). Env knobs (`REFLUX_OVERRIDDEN`,
  `REFLUX_LIFE_PENALTY`, ...) pass through to the teacher because the generator calls
  `make_agent("reflux", None)`.
- Target action `act.u8` = the teacher's chosen action. Where the teacher agrees with the plain
  `pukey-policy` greedy action, that is plain self-play; where it does not (the solver override),
  the weight is `--override-weight` (default 2.0) and the decision is counted as an override.
- Single-legal-action steps are stepped directly, as in `campaign::run_episode`, and not recorded.

## Build and run

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release --manifest-path tools/policy/gen/Cargo.toml
./tools/policy/gen/target/release/policy_gen.exe --seeds 30000:4 --out tools/policy/data/soft_smoke --jobs 4 --label-every 30 --rollout-k 2
```

Options: `--seeds START:COUNT` (default `20000:2`), `--out DIR` (default `tools/policy/data/smoke`),
`--jobs N` (seeds run round-robin over N threads; results do not depend on N),
`--override-weight W` (default 2.0), `--label-every E` (default 30; 0 = no labeled rows),
`--rollout-k K` (rollouts per candidate, default 2), `--clean-bonus B` (default 0.24 = 6/25),
`--cand-k K` (candidates per labeled row, 1..=3, default 3), `--model PATH` (actor weights for
pi_0, default `reference/pukey-ai/release-v9/model.pukey`, relative to the project root).
Prints one `SUMMARY` line.

## Shard format (version 2, little-endian)

`meta.txt` has `key=value` lines: `version=2`, `n`, `episodes`, `seeds`, `obs_dim`,
`num_actions`, `overrides`, `override_weight`, `teacher`, `clears`, `zero_death`, `seconds`,
`cand_k`, `soft_k=3`, `label_every`, `rollout_k`, `clean_bonus`, `labeled`, `label_ms`,
`tau_combat=2`, `tau_macro=3`. Rows are in seed order, then in play order.

| file | type | shape | meaning |
|---|---|---|---|
| `obs.f16` | IEEE half, little-endian | N x 398 | `ChallengeState::write_obs` vector the actor consumes |
| `mask.u64` | uint64, little-endian | N | legal-action bitmask, bit i = action i legal (NUM_ACTIONS = 48) |
| `act.u8` | uint8 | N | teacher's action (always legal) |
| `w.f32` | float32, little-endian | N | 1.0 = teacher agrees with `pukey-policy`; `override_weight` = override |
| `round.u8` | uint8 | N | `st.round` clamped to 0..255 |
| `lp.u8` | uint8 | N | lives left `st.lp` clamped to 0..255 |
| `busts.u8` | uint8 | N | `st.total_busts` clamped to 0..255 |
| `phase.u8` | uint8 | N | 0 = SelectGlass pick (single-slot pick or first pick of a Double-Fist pair), 1 = TrickPhase, 2 = DiscardExcess, 3 = FamRuleSuggest, 4 = SoulShop / BoardReroll, 5 = other |
| `soft_n.u8` | uint8 | N | number of candidate actions stored (0 = unlabeled row) |
| `soft_idx.u8` | uint8 | N x 3 | candidate action ids, sorted by utility U descending, 255-padded |
| `soft_u.f16` | IEEE half, little-endian | N x 3 | candidate utilities U(a), 0-padded |

Python loaders:

```python
obs = np.fromfile(f, "<f2").reshape(n, 398)
mask = np.fromfile(f, "<u8"); act = np.fromfile(f, dtype=np.uint8); w = np.fromfile(f, "<f4")
round = np.fromfile(f, "u1"); lp = np.fromfile(f, "u1"); busts = np.fromfile(f, "u1"); phase = np.fromfile(f, "u1")
soft_n = np.fromfile(f, "u1"); soft_idx = np.fromfile(f, "u1").reshape(n, 3); soft_u = np.fromfile(f, "<f2").reshape(n, 3)
```

## Labeling rule and soft targets

At a recorded decision with per-episode index `i`:
`h = splitmix64(seed ^ (i * 0x9e3779b97f4a7c15))`; the row is labeled when
`--label-every E` is > 0 and `h % E == 0`. Deterministic and independent of `--jobs`.

For a labeled row:
- Candidates (at most `cand_k`, default 3): the teacher's action plus the base actor's top
  `cand_k - 1` legal actions by masked log-prob pi_0 (ties: lower action id first), deduplicated.
- For each candidate `a` and each `k in 0..rollout_k`: clone the decision state, set the clone's
  rng to `Rng::new(h ^ ((k + 1) * 0x9e3779b97f4a7c15))` (same seed for all candidates at the same
  `k`: CRN pairing), apply `a`, then play the greedy actor until the round ends:
  won = cleared terminal or `rounds_cleared()` grew; lost = non-cleared terminal, `total_busts`
  grew (a solo bust ends the round as lost; a both-bust draw does not count), or 600 decisions.
- `clean_k = won_k && total_busts == root_busts`. Under this stop rule a bust ends the rollout as
  lost, so every won rollout is clean and `U(a) = (1 + clean_bonus) * P(win the round)` with the
  default `clean_bonus = 0.24`; the clean term only differentiates if rollouts ever continue past
  a bust.
- `U(a) = (sum_k [won_k] + clean_bonus * sum_k [clean_k]) / rollout_k`. Candidates are stored
  sorted by `U` descending (ties keep the teacher-first order).
- Target policy for the trainer: `pi*(a_j) = softmax_j(log pi_0(a_j) + U(a_j) / tau)` over the
  stored candidates, with `tau = 2` for phases 0/1 (combat) and `tau = 3` for the macro phases
  (see `tools/policy/train_soft.py`).

## Smoke shards

| shard | seeds | decisions | overrides | labeled | seconds | notes |
|---|---|---:|---:|---:|---:|---|
| `tools/policy/data/smoke` | 20000:2 | 15,570 | 93 (0.6%) | - | 34.5 | v1 (old generator) |
| `tools/policy/data/smoke4` | 20000:4 | 30,851 | 204 (0.7%) | - | 37.5 | v1 (old generator) |
| `tools/policy/data/soft_smoke` | 30000:4 | see `meta.txt` | | | | v2, `--label-every 30 --rollout-k 2` |

## Caveats

- Sampling is uniform over decisions (not over turns or situations); a long round adds more rows.
- With the default hybrid teacher, overrides are rare (~0.6-0.8% of rows); use the soft-target
  block (`soft_n > 0`) rather than the override flag for training signal.
- Obs are stored as float16 (the actor's CPU path accepts f32; float16 costs ~0.0005 relative
  error, far below the effect of fine-tuning).
- Labeled rows cost `cand_k * rollout_k` greedy-actor rollouts (round end, ~20-100 steps each):
  see `label_ms` in `meta.txt`. Raise `--label-every` (60-100) for large shards if time is short.
- `phase == 0` covers every `SelectGlass` decision, including the first pick of a Double-Fist
  pair (2+ slots legal); both are combat decisions (tau = 2).
