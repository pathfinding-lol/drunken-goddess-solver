# pukey-ref — local baseline harness for pukey-ai

Not part of the `reflux-solver` crate. This small Rust tool re-runs **pukey-ai**
([AcrylicShrimp/pukey-ai](https://github.com/AcrylicShrimp/pukey-ai), MIT OR Apache-2.0) on seeded
99-round Challenge runs so this project's benchmarks compare against real local numbers, not only
quoted ones. It uses pukey-ai's own simulator, pure-Rust CPU inference and search code.

## Engines and agents

| Flag | Meaning |
|---|---|
| `--engine v8` | Copies of the `v8-champion` tag crates in `engines/pukey-{sim,engine,blas}-v8/` with the v8 data in `data/`. This is the code behind the published numbers. |
| `--engine main` | The vendored main-branch crates in `vendor/pukey-{sim,engine,blas}/` (commit `3c5293d`, fixed Ver.1.0.2 rules). |
| `--agent policy` | Greedy actor: `write_obs` → `legal_action_mask` → `infer_actor_one_tls` → `select_greedy_action`. |
| `--agent search` | Oracle belief search: `select_action_for_distill_cached` with a per-episode `LeafCache` (the same call `pukey-helper-sim` uses). |

Forced states (exactly one legal action) are stepped without an inference call in both agents;
this does not change decisions but saves CPU time.

Other flags: `--model <path>` (default `reference/pukey-ai/release-v8/model.pukey`),
`--episodes N`, `--seed S` (seeds are `S + ep` for `ep = 0..N`, as in pukey-ai's evaluator),
`--jobs J` (rayon threads, one episode per task), `--json out.json`, `--verbose`.

```powershell
# from the dgr project root
cargo build --release --manifest-path tools/pukey-ref/Cargo.toml
.\tools\pukey-ref\target\release\pukey-ref.exe --engine v8 --agent policy `
  --episodes 64 --seed 9200000 --jobs 8 --json benchmarks\raw\v8-policy-9200000-64.json
```

## Metric definitions

Taken from pukey-ai's `crates/pukey-ai/src/eval.rs` so numbers are comparable:

- **decisions** — one per `ChallengeState::step` call (includes forced single-action steps).
- **turns** — steps where `will_cheer` is true: `UseBreakthrough` in `TrickPhase`, or
  `SelectGlass` in `SelectGlass` phase when `double_fist_remaining != 2` (so Double-Fist's first
  pick does not count; the second pick does).
- **turns/round** — total turns / sum of `round` reached at episode end (cleared runs end at
  round 99; that is why 99-round clears give mean round 99).
- **clear rate** — episodes ending in `Phase::Terminal { cleared: true }`.
- **zero-death** — cleared runs with `total_busts == 0`.
- **mean round** — mean `st.round` at episode end.
- **mean LP** — mean remaining `st.lp` at episode end.

## Raw results

`benchmarks/raw/` holds the JSON summaries, logs and a README with commands and dates.
`benchmarks/raw/README.md` records what was actually run locally and what is quoted from the
upstream README.

## CPU notes

Pure-Rust CPU inference costs about 2 ms per actor call here. A policy episode takes ~15–25 s on
one core, so runs are parallelised over episodes with `--jobs`. Belief search is far heavier
(minutes per episode on one core); search rows are limited to whatever fits the time budget and
are labelled with the exact episode count.

## Layout

```
tools/pukey-ref/
├── Cargo.toml            harness crate (own workspace; aliases both engine versions)
├── src/main.rs           CLI, JSON summary, metric aggregation
├── src/engine_v8.rs      v8-tag engine loop
├── src/engine_main.rs    vendored main engine loop
├── engines/              v8-champion copies of pukey-sim / pukey-engine / pukey-blas
└── data/                 v8-champion data tables (embedded in the v8 sim copy)
```
