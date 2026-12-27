# Data provenance and validation

> **Development notes.** Paths named here under `reference/pukey-ai/`, `benchmarks/raw/`,
> `benchmarks/diag/`, `tools/policy/data/`, `tools/policy/runs/` and `tools/tune/data/` are local
> working files; they are **not included in this repository**. The reference clones and released
> weights are not included either. Nothing here is needed to build or use the solver.

Everything the solver knows about Drunken Goddess Reflux comes from a small set of sources. This
page records what each source is, how it was checked against the installed game, and what is still
unverified.

## Sources

| What | Where it lives here | Origin | License / credit |
|---|---|---|---|
| Decoded rules specification (C++ arithmetic, state machine, function addresses) | `reference/pukey-ai_game-rules.md` | [AcrylicShrimp/pukey-ai](https://github.com/AcrylicShrimp/pukey-ai) `docs/game-rules.md` (commit `3c5293d`, 2026-12-23) | MIT OR Apache-2.0 |
| Numeric tables (drinks, tricks, rules, levels, souls) | `data/drinks.json`, `data/tricks.json`, `data/fam_ai.json`, `data/main_game_rule.json`, `data/decks.json`, `data/souls.json` | Same repository, `data/*.json` (clean numeric-only balance tables extracted from the game) | MIT OR Apache-2.0 |
| In-game helper reference (how the game's UE objects and properties are named and read) | `reference/pukey-ai_PukeyHelper_main.lua` | Same repository, `mods/ue4ss/PukeyHelper/Scripts/main.lua` | MIT OR Apache-2.0 |
| Build-27430232 memory offsets and UE5 reflection technique | `reference/offsets_27430232.json`, `reference/memory_backend.h`, `reference/refluxmenu_README.md` | [Synalix/RefluxMenu](https://github.com/Synalix/RefluxMenu) | MIT |
| Game itself | Installed through Steam in a local library folder (Steam app 4150720) | Alliance Arts / WHO YOU | — |

`reference/` keeps the public source files listed above so the reasoning can be checked offline.
The turn solver and web UI use the tables in `src/data.rs` and `src/shelf.rs` and do not need
anything outside this repository. The optional 99-round campaign layer (`campaign` CLI, `reflux`
agent) is built on the vendored pukey-ai simulator/CPU-inference crates in `vendor/` (see below);
its `pukey-policy` and `reflux` agents need the upstream v9-student `model.pukey`, which is not
included (pass `--model <path>`).

## Installed build check

- Steam manifest `appmanifest_4150720.acf`: `installdir PUKEY_GODDESS_SHOT_TRICK`, **buildid
  27430232**, game files dated 2026-12-18.
- RefluxMenu's offset file for build **27430232** declares `schemaVersion 1.0.2` — the version the
  decoded rules describe.
- The game executable is
  `PUKEY_GODDESS_SHOT_TRICK/Binaries/Win64/PUKEY_GODDESS_SHOT_TRICK-Win64-Shipping.exe` (UE 5.8).

## Version notes that matter to the solver

The decoded repository was updated on 2026-12-23 (`Fix 6 Ver.1.0.2 simulator discrepancies from
Issue #1`). The solver follows the fixed version:

1. **Cool Off** self-destructs only when the player's alcohol max reaches 0 (`END06`). The old
   "third Cool Off in a round busts you" rule (`SelfDestructUseCount`) is unused in Ver.1.0.2.
   (Some web guides still quote the old rule.)
2. Both-bust **draw** awards base victory coins without the overkill bonus (coin payout is outside
   the win-probability solver).
3. No hard cap of four Femme rule Changes.
4. Turns with active Femme rules grant **one extra free board Change** (+1 on top of the base 1).
5. Start-from-lose retry and TripDeath behaviour are documented in the reference specification;
   neither changes the turn solver.
6. `TripDeathChance = 0.5` after a player overkill bust is noted in the spec; it affects a later
   round transition, not the current turn.

## How the implementation was validated

- **Public worked example.** pukeygoddesscalc.com publishes the one-turn odds for Femme 41/45 vs
  you 19/23 on shelf `5-1-1`: blind pick win 33.3% / bust 33.3%; with Check, win 50% / bust 0%.
  `tests/turn_tests.rs`, `tests/reference_cases.rs` and `reflux-solver selftest` reproduce these
  numbers (to 1e-6) and the corresponding round EV with the continuation table (46.8% vs 70.3%).
- **Independent unit suites.**
  - `tests/value_shelf_tests.rs` — 18 tests: base and rule shelf distributions sum to 1, exact
    class restrictions (Armageddon only Water/Hellspirytus, Sudden Death only ABV 5/9, Astaquila
    transform, Water Chaser, Hellspirytus), continuation bounds and monotonicity, caching.
  - `tests/turn_tests.rs` — 22 tests with mock continuation values: blind pick, Check reveal,
    double-bust draw, Triple overkill, Femme's Blessing, Pukey Kiss, Demon's Decree, Last Call,
    Bell Lv.1 and Lv.MAX, Double-Fist, Heaven or Hell Lv.3 determinism, Cool Off self-destruct and
    rescue, revealed-slot belief narrowing, Astaquila ordering, Water ignoring Double, Breakthrough
    skipping the player's drink, Check Lv.2 extra reveal, invalid reveals, heavy-hand bounds.
  - `tests/change_cli_tests.rs` — 11 tests: repeated-Change DP (free Changes, paid escalation
    1×/2×/3×, coin multiplier, affordability, verdicts), formatting, CLI argument handling, example
    schemas.
  - `tests/reference_cases.rs` — 14 tests through the public `api::solve`: the worked example,
    draw, overkill, Femme's Blessing, Pukey Kiss, Demon's Decree, Last Call, Change with and
    without coins, input validation, revealed-position effect.
- **Rule-level review.** The simulator source read during the build matched the formulas listed in
  `docs/RULES.md` (order of resolution, threshold rules, Last Call/Decree/Blessing edge cases,
  Double-Fist halving, Pukey Kiss transfer, effective rank).

## Campaign layer, vendored crates, weights and value model

- **Vendored crates.** `vendor/pukey-sim`, `vendor/pukey-engine`, `vendor/pukey-blas` are copies
  from [AcrylicShrimp/pukey-ai](https://github.com/AcrylicShrimp/pukey-ai) `main` (commit
  `3c5293d`, MIT OR Apache-2.0, see `NOTICE` and `vendor/README.md`). They provide the fixed-rule
  Ver.1.0.2 simulator, the observation/action definitions (obs 398 floats, 48 actions), the
  pukey-ai metric definitions (`eval.rs`) and pure-Rust CPU inference for `.pukey` v1 weights.
  They are only compiled into the campaign binary path; the standalone solver does not call them.
- **Reference clones and weights.** `reference/pukey-ai/main` is the upstream clone at `3c5293d`;
  `reference/pukey-ai/v8-champion` is the `v8-champion` tag used only by the baseline harness
  `tools/pukey-ref/`. Released weights: `reference/pukey-ai/release-v9/model.pukey` (6,163,888
  bytes, `v9-student`) and `reference/pukey-ai/release-v8/model.pukey` (6,163,888 bytes,
  `v8-champion`). None of these clones or weights are included in this repository; download the
  released `model.pukey` files from the pukey-ai GitHub releases.
- **Observation-layout finding.** The `main` simulator's observation encoder changed after v8
  (same 398-float size, different layout and normalisation: shop-phase features, r99 Fam-max
  normalisation, TripDeath / free-change fields; compare `crates/pukey-sim/src/obs.rs` in
  upstream `main` with the `v8-champion` tag). Running v8
  weights on the main simulator gives **0/64 clears on both benchmark seeds**
  (numbers were recorded in the local `benchmarks/raw/README.md`, not included here), while v8 weights on the v8-tag
  engine reproduce the published profile (93.75% / 90.62% on the first 64 seeds vs 95.02% /
  94.10% published over 2048 / 2000 episodes). The invalid-pairing runs were removed in cleanup
  after their numbers were recorded; therefore the campaign layer always uses the
  **v9-student** weights with the main simulator.
- **Value model v2 (shipped default).** `models/value_v2.rvw` (checksum `582a47dae9f8fbca`, 72 ->
  64 -> 64 -> 1 SiLU MLP, 8,897 parameters) is embedded in the binary via
  `include_str!("../models/value_v2.rvw")`. It was trained with `tools/tune/train_value.py` on
  the RTX 4070 (CUDA, bf16 autocast, 24 epochs, ~1 s; best epoch 23) on `data/value_v2`:
  160 fixed-rule episodes, seeds `9700000..9700159`, pukey-ai v9-student actor greedy with
  ε = 0.01, 88/160 cleared (55.0%), **141,441 rows** (one per turn, 974,112 decisions, clear-label
  mean 0.744). Episode-grouped split: 138 train episodes (123,881 rows) / 22 val episodes (17,560
  rows, val clear rate 0.730). Validation: **BCE 0.4981, Brier 0.1652** (base-rate Brier 0.1973),
  accuracy 0.760, AUC 0.754. Raw `.f32` rows and `.labels` were deleted after training;
  metadata and logs were kept in the local `tools/tune/data/` folder (not included in this
  repository).
  Rust/Python forward-pass parity was checked on dataset rows 12345 (logit 1.840866, predict
  0.863051) and 0 (logit 0.401103, predict 0.598953) with `tools/tune/parity_check.py`; both
  matched `check_value_model` exactly. `models/value_v1.rvw` and its history files are kept for
  comparison (v8 simulator, 128 episodes, 48 clears, val BCE 0.5601 / Brier 0.1806 / acc 0.722 /
  AUC 0.819 on a 0.344 base rate; it does not match the fixed-rule simulator).
- **Kaggle dual T4 preset.** `tools/tune/train_value.py --preset t4x2` and
  `tools/tune/kaggle_dual_t4.ipynb` implement DDP with fp16 autocast / GradScaler
  (`torchrun --nproc_per_node=2`); `ddp_selftest.py` covers the gloo/file-store DDP path on one
  machine. No TPU/XLA code exists. A real two-T4 Kaggle run was not executed on this machine
  (one GPU); the single-GPU RTX 4070 preset produced the shipped weights.
- **Hybrid `reflux` agent.** `src/campaign/reflux.rs` keeps the v9 actor for Soul Shop and Femme
  rule choices (and as fallback for states the 3-glass solver cannot represent), solves combat
  turns exactly (`solver::solve_turn_from` / `best_pick_slots`), and prices leaves with
  `ValueNet` P(clear) at the win/bust boundaries plus the exact no-card round-win table `W` for
  mid-turn leaves; `ValueNet` on synthetic next-turn states breaks ties in `W` (weight 1e-4),
  and values are clamped so win > continue > bust. Using `ValueNet` alone as the leaf ranker
  was measured at 10.9–17.2% clear and rejected. Measured results of the final hybrid,
  including the gap to the pure actor, are in `docs/BENCHMARKS.md`.

## Known unknowns

- **Live memory paths** are built from the MIT RefluxMenu offsets and the property names used by
  the UE4SS helper. They cannot be verified without running the game; see
  [`LIVE_READING.md`](LIVE_READING.md) for what is tested and what should be checked in a real
  match.
- **Base `DrinkTransformRules`** (Hellmouth → Water 30%, Hellmouth → Hellspirytus 100% when the
  target is unlocked) are treated as dormant because Water and Hellspirytus are never added to
  `UnlockedDrinks` in the release build's soul data; the decoded simulator does the same.
- **Astaquila unlock** is not in any soul's `UnlockDrinkIDs` in the extracted tables; the solver
  supports Astaquila on the shelf and under the Astaquila rule, and lets you enter it directly.
- **Challenge mode** late-round reroll base 60 (from round 11) and Femme's boss-round table
  switches are rules of the round flow; enter the matching reroll base in the Change panel. `W`
  and the turn solver do not depend on the round index.
- **Web guides versus Ver.1.0.2.** Older community pages differ on Cool Off and sometimes on
  Astaquila; where they conflict with the decoded specification, the solver follows the decoded
  build.

## Reproducing the checks

```powershell
cargo test                 # all unit and integration tests
cargo run -- selftest      # 5 built-in end-to-end cases + Check policy check
cargo run -- solve examples/turn.json --text
```
