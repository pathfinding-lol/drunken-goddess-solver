# How the solver works

> **Development notes.** Paths named here under `reference/pukey-ai/`, `benchmarks/raw/`,
> `benchmarks/diag/` and `tools/policy/` are local working files; they are **not included in this
> repository**. The same holds for model files other than the tracked `models/value_v2.rvw`,
> `models/hand_values.json` and `models/gate_critic.gcm` (for example `models/full_gate_critic.fgc`
> and the `.pukey` weights). Nothing here is needed to build or use the solver.

`reflux-solver` answers two questions:

1. **Turn level:** given everything you can see at the start of a turn, what is the best play and
   what is your chance to win the round?
2. **Campaign level:** how well does a full agent (exact turn solver + rest-of-run value model +
   pukey-ai actor) clear the 99-round Challenge compared with pukey-ai itself?

The turn search is **exact**: every card order, every reveal and every random roll in the turn
model is enumerated with exact probabilities. The future beyond the turn is priced by a **learned
rest-of-run value model** (`ValueNet`, P(clear the 99-round run)) in the campaign agent and by
the exact no-card continuation table `W` in the standalone calculator.

```
StateInput ──► api::solve / api::solve_with_value
                 │
                 ├─► solver::solve_turn / solve_turn_from / solve_turn_with
                 │        exact belief-expectimax over the turn
                 │        └─ leaves ──► TurnValue::value(outcome, LeafState)
                 │                       ├─ RoundWinValue: exact no-card DP W(p, f)   (API / CLI / UI)
                 │                       └─ CampaignTurnValue: ValueNet P(clear run) (reflux agent)
                 ├─► change::analyze / analyze_with ── exact shelf odds + repeated-Change DP
                 └─► SolveOutput { ev, outcomes, actions[], plan, root, change, warnings }
```

---

## 1. Information state and belief

At the start of a turn the player knows the **multiset** of the three drinks, not which slot
(Left / Center / Right) holds which. The solver represents the player's knowledge as a **belief**:
the list of distinct permutations of the shelf that agree with every revealed slot, each weighted
by its probability. For a shelf of three different glasses that is six worlds of 1/6; for `5-1-1`
it is three worlds before any reveal.

Cards create **observation branches**; the solver takes the expected value over those branches and
keeps the conditional belief inside each one. It never peeks at the hidden arrangement when
choosing an action — the decision after a reveal depends only on what was revealed.

Observation sources:

- **Check** (target must be an intact, unopened glass): the observed value at that slot; at Lv.2+
  with probability 30/60/90% a second, uniformly random other unopened glass is revealed too.
- **Demon's Blessing**: reveals the target glass and multiplies its per-slot multiplier.
- **Heaven or Hell**: replaces the target with Water or Hellspirytus, opens it and resets its
  multiplier to 1. The hit/miss branch is taken with probability 50/70/100/100%.

---

## 2. Exact turn search (expectimax)

A search node in the trick phase is the full information state:

`(hand counts, belief worlds, opened mask, intact mask, glass multipliers, you, your max, Femme)`

plus the turn-local counters `coins`, `doping` (pending casts per level) and `pending_checks`.
The value of a node is the maximum over all legal actions of the action's expected value:

- **Proceed** → choose the best glass to pick (max over slots), then resolve the cheer.
- **Check(slot)** → Σ over revealed values `P(reveal) × V(next state)` (with the extra-reveal
  chance if Lv.2+).
- **Cool Off** → deterministic state change (`alcohol −8/−10`, `max −3/−2/−1/−1`); immediate
  value of a bust leaf if the max reaches 0 (self-destruct) or alcohol ≥ new max (bust).
- **Demon's Blessing(slot)** → Σ over reveal branches if unopened; multiply the slot multiplier by
  2/3/4/5; recurse.
- **Heaven or Hell(slot, want)** → two branches (hit → desired drink, miss → the other drink).
- **Double-Fist** → pick 2 of 3 glasses; at resolution a 10/25/50% roll halves a positive gain.
- **Bell of Confusion** → pick 1 glass; at resolution Femme drinks both remaining glasses with
  probability 50/70/90/100%, else one at random.
- **Breakthrough(slot)** → smash the glass, no player pick or drink; Femme picks 1 of the remaining
  2 uniformly; resolve. At Lv.2+ it queues 50/100% one Check for the next turn.
- **Pukey Kiss** → pick 1 glass; your gain is set to 0 and `max(0, delta)` is applied to Femme with
  Demon's Decree and Last Call. The next-turn hand is replaced by the kept Checks (Lv.1 0, Lv.2
  50% one Check, Lv.3 two Checks); the random draw is skipped.
- **Doping** → queues `casts × glasses drunk this turn` Demon's Liver cards (Lv.1..Lv.MAX = −1..−4
  each) for the next turn; it does not change the current turn's alcohol.
- **Resetting Shot** → replaces the remaining Active cards with draws from the pool
  `{Check, Double-Fist, Cool Off} + unlocked house-special cards`, then rolls the rank's
  probability (25/50/100%) for `secondary` extra Checks. Legal only with at least one other
  Active card in hand.

Non-forcing cards may be played in any order and repeated while copies remain. Forcing cards
(Double-Fist, Bell, Breakthrough, Pukey Kiss) end the trick phase, so at most one is played and it
is always last.

Every node is memoised on its full information state, so different card orders that reach the same
situation are solved once. Belief weights are quantised to 1e-12 for the key so identical
conditioned beliefs always collide.

### Cheer resolution

After the player's pick, no decisions remain; the solver averages over belief worlds, Femme's
uniform picks, the Bell roll and the Double-Fist roll, and evaluates the deterministic formulas of
[`RULES.md`](RULES.md) §5:

- Femme drinks first (her `fam_raw` uses Astaquila = her alcohol before drinking).
- Player drinks second (Astaquila = Femme's alcohol after her drink), plus the hand offset.
- Pukey Kiss transfers `max(0, delta)`; Demon's Decree and Last Call apply to Femme's deltas.
- Femme's Blessing compares the **actual turn deltas** (post-halving, 0 for Pukey Kiss, skipped by
  Breakthrough) and drops your max by 10.

The four leaf outcomes are `WinNow { overkill }` (Femme busted, you did not; overkill = Femme at
least 10 over her max), `Bust` (you busted alone, including Cool Off self-destruct), `Draw` (both
busted: rematch, both reset to 0, max penalties kept, unplayed cards kept) and `Continue` (nobody
busted). Every leaf carries a `LeafState` (`types.rs`): post-turn you / Femme alcohol and maxes,
coins, rule gauge, and the next-turn hand (`LeafHand`: active trick counts, Doping livers, Bad
Buzz count). `TurnValue::value(outcome, leaf)` prices it.

### Next-turn draws and hand limit (full model)

When nobody busts, `Continue` leaves enumerate the exact distribution of the next-turn hand:

1. **Random draw per glass the player drank** (70% Check / 20% Double-Fist / 10% Cool Off, weights
   decayed by `0.7` per copy of that card already in hand — Check decay is 1.0). A house-special
   glass adds its guaranteed special card **on top of** the random card in the same hand.
2. **Queued Checks** (Breakthrough, Resetting Shot) are added.
3. **Doping livers**: `casts × glasses drunk` Demon's Liver cards of the cast level.
4. **Pukey Kiss** replaces the hand with the kept Checks and skips the random draw.
5. **Hand limit**: if the number of active + liver cards exceeds the hand limit, each excess card
   is discarded for `20 × rule multiplier` coins (coin cap 999); the solver maximizes over the
   discard choices by calling `TurnValue` for every resulting leaf.
6. Pre-existing passive cards (livers / Buzz already in hand) are represented by
   `TurnConfig::hand_offset` (they modify this turn's alcohol) and are not counted in the
   next-turn `LeafHand`.

### Legacy model vs full model

| | Legacy (`solve_turn`, `api::solve` without `run`) | Full (`solve_turn_from` / `solve_turn_with`, `api::solve_with_value`, `api::solve` with `run`) |
|---|---|---|
| Doping / Resetting Shot | not searched (API warns when in hand) | legal and priced |
| Trick Tax | ignored | `100 × rule multiplier` coins per card; unaffordable cards are illegal |
| Next-turn draws, livers, queued Checks, hand limit | not valued | exact distribution and discard choice |
| Femme rule gauge | ignored | carried in every leaf |
| Leaf pricing | `RoundWinValue` (`W` table) | caller-supplied `TurnValue` |

The default API / CLI / UI state solve without a `run` context stays on the legacy model, so the
published worked example and old JSON outputs are unchanged. With a `run` context (coins, gauge,
hand limit, discard refund) it runs the full model against the exact round-win table.

### Root decision API

`TurnResult` includes `root: RootDecision { action, picks }`, where `RootAction` is one of
`Proceed`, `Check{slot}`, `CoolOff`, `DemonsBlessing{slot}`, `HeavenOrHell{slot, want_hell}`,
`DoubleFist`, `Bell`, `Breakthrough{slot}`, `PukeyKiss`, `Doping`, `ResettingShot`. `picks` holds
the glass picks that follow the action in pick order (empty for non-pick actions); the campaign
agent consumes them in the following `SelectGlass` steps. `best_pick_slots(..., PickMode)` returns
the same choice for a standalone pick phase (`Normal`, `DoubleFist{remaining, first}`, `Bell`,
`PukeyKiss`).

### Outcomes and plan

Along the optimal policy the solver replays the chosen actions to produce:

- `outcomes`: `win_now`, `overkill` (a subset of `win_now`), `bust`, `draw`, `cont` — exact
  probabilities of the buckets, summing to 1.
- `actions`: every root candidate (Proceed plus each playable card instantiation) with its exact
  continuation value, sorted best first.
- `plan`: a bounded tree of the recommended line: card actions, reveal branches with their
  probabilities, pick nodes with that pick's outcome buckets. The top-level `ev` and `outcomes`
  are always exact even when the printed tree is truncated.

Ties within `1e-12` are broken in favour of Proceed (keep cards for later); within a pick, lower
slot index wins ties. That is why symmetric shelves show slot 0.

### Documented solver approximations

- **Resetting Shot rolls itself, like the simulator.** `action_branches` rolls every remaining
  Active card uniformly from the simulator's pool: the three base tricks plus the distinct
  unlocked house-special tricks, which includes `T_RESETTING_SHOT` itself when it is unlocked
  (`TurnOptions::reset_pool`). A re-rolled Resetting Shot can be played again; a per-turn chain
  counter (`MAX_RESET_CHAIN = 2`) allows at most two Resetting Shots in one turn, after which the
  re-rolled hand is played without another one (the simulator allows any number of chains; chains
  of three or more are cut, a rare event). The re-rolled cards' sealed state under the
  `FamLimit` rule is not modelled (pool draws are treated as unsealed). Measured on a real
  TrickPhase state (seed 20000, round 11): total-variation distance to 20,000 simulator rolls
  0.0088 with the fix against 0.1061 with the old filtered pool (`tests/turn_validate.rs`,
  `src/bin/turn_probe.rs reset-tv`).
- **At most 512 Reset hand multisets** are kept; above that the most likely multisets are kept and
  renormalised.
- **Pre-existing passive cards** only contribute through `hand_offset`.

---

## 3. Continuation value `W`

When a turn ends without a bust, the standalone calculator needs the round win chance from the
next turn. It ignores cards for this value, which makes the table tiny and exact:

`W(p, f)` = win chance at the start of a new turn with your alcohol `p`, Femme's `f`, given maxes
`(p_max, f_max)`, a fresh shelf from the base distribution, **one free Change**, and no active
rules or cards.

- Base shelf distribution: `1-1-1` 5%, `5-1-1` 45%, `5-5-1` 45%, `5-5-5` 5%.
- Without revealed information every glass position is symmetric: the player gets a uniformly
  random glass and Femme a uniformly random one of the remaining two, so each ordered pair of
  distinct glass indices has probability 1/6.
- `Q_s(p, f)` = value of keeping shelf `s`:
  `Σ_pairs p × outcome`, where `outcome` is `1` if only Femme busts, `0` if only you bust,
  `d = W(0, 0)` if both bust (draw rematch, both back to 0, same maxes, free Change again), else
  `W(p + pa, f + fa)`.
- `R(p, f) = Σ_s prob_s × Q_s(p, f)` — value with no Change allowed.
- `W(p, f) = Σ_s prob_s × max(Q_s(p, f), R(p, f))` — after seeing the shelf you keep it or take the
  free Change, which deals a fresh shelf that must then be kept.

Because base shelves only add alcohol (`pa, fa ≥ 1`), every kept transition strictly increases
`p + f`; the table is acyclic apart from the draw loop, which is one scalar `d = W(0, 0)`. The
solver sweeps `p` and `f` from high to low for a fixed `d`, sets `d ← W(0, 0)` and repeats until
`|Δd| < 1e-14`. Tables are cached per `(p_max, f_max)` and capped at `p_max ≤ 256`,
`f_max ≤ 1024` (the game's real maxima are ≤ 99 and ≤ 258).

Example values: `W(0, 0)` is 53.9% for 15 vs 15, 2.2% for 23 vs 45, and near 0 for 34 vs 258.

`RoundWinValue` is the `TurnValue` wrapper around `W`: win-now = 1, bust = 0, continue/draw =
`W(post-turn alcohol, maxes)`. The recomputed EV with `RoundWinValue` over all leaves equals the
legacy round-win EV when the legacy cards are not searched (see `tests/gap_tests.rs`).

---

## 4. Shelf odds and the Change decision

`change::analyze` compares **Lock in** with **Change**:

1. Build the exact shelf distribution after a Change from the decoded `SetupDrinkDeck` rules
   ([`RULES.md`](RULES.md) §2) for the unlocked house specials and active rule transforms
   (`shelf::distribution`). The seed is irrelevant: the result is an exact enumeration of the
   pattern, slot and transform branches.
2. Score each distinct shelf with `solve_turn` / `solve_turn_with` (no reveals, no cards played)
   and cache the value.
3. Run the repeated-Change DP over `(free Changes left, paid Changes done, coins spent)`:
   - Value before seeing a shelf: `Σ_s p_s × max(lock_s, value(Change now))`.
   - Changing is free while `free > 0`; otherwise paid Change number `k` costs
     `(paid + 1) × base × rule_mult` coins and is available only if you can pay.
   - `change_ev` is the value of choosing Change right now; `None` when you have neither a free
     Change nor enough coins. `verdict` is `change` when `change_ev > lock_ev + 1e-9`, otherwise
     `lock` (or `none`).
4. Return the top 15 shelves by probability with their lock values and the model notes.

`analyze_with` takes the same `TurnValue` and `TurnOptions` as the turn solver, so in the
`reflux-full` agent the coin pool is shared between Trick Tax spend and paid Changes and every
shelf is valued with the rest-of-run value model. The verdict is advice for the player (the tool
never plays the game).

---

## 5. Rest-of-run value model (`ValueNet`)

The campaign agent needs to compare "win now", "lose a life" and "continue" in one currency:
**P(clear the 99-round Challenge run)**. `src/value_model.rs` implements a small MLP and the
72-feature extractor (`reflux-v1`, `VALUE_FEATURE_NAMES`):

`72 -> 64 (SiLU) -> 64 (SiLU) -> 1 (sigmoid)`, **8,897 parameters** (weights + biases).

Features come only from public `pukey_sim::ChallengeState` fields: run context (round, LP, level,
XP, coins, max alcohol, hand limit, owned souls, skill ranks, persistent bonuses, alcohol consumed,
busts), turn/board state (alcohol ratios and margins, gauge, free Changes, turn, hand size,
liver/buzz, shelf specials, glass states, passive free Change), active rules/buffs/phase
(one-hot phase, round buffs, next-round bonuses) and the ten active card counts. See
`tools/tune/README.md` for the full 72-feature table.

- **Shipped model:** `models/value_v2.rvw` (checksum `582a47dae9f8fbca`), embedded in the binary
  via `include_str!`. `REFLUX_VALUE_MODEL=<path>` overrides it at run time.
- **Training data v2:** 160 fixed-rule simulator episodes (seeds 9700000–9700159) played by the
  pukey-ai **v9-student** greedy actor with ε = 0.01; 88/160 cleared (55.0%); 141,441 rows (one per
  turn, sampled at `BoardReroll`); label = 1 if that episode cleared, else 0; grouped 138/22
  train/val split by episode. Raw rows were deleted after training; regenerate with
  `tools/tune/gen_value_data` (see `tools/tune/README.md`).
- **Training:** `tools/tune/train_value.py --preset rtx4070` (CUDA, bf16, 24 epochs, ~1 s on the
  RTX 4070; also a `t4x2` DDP preset for Kaggle dual T4, no TPU code). Best epoch 23: val BCE
  0.4981, Brier 0.1652 (base-rate 0.1973), accuracy 0.760, AUC 0.754 on 22 held-out episodes.
- **Inference:** pure Rust, ~1–2 µs per state; identical to the Python forward pass
  (`tools/tune/parity_check.py`; row 12345 logit `1.840866`, predict `0.863051` on both sides).
- **History:** `models/value_v1.rvw` was trained on the v8-champion simulator (v8 actor, 128
  episodes, 48 clears). It was replaced because the fixed-rule simulator has a different
  observation layout and the campaign layer runs on the fixed-rule simulator. Its metrics are not
  directly comparable (different base rate).

---

## 6. Campaign layer (99-round Challenge)

`src/campaign/` runs full 99-round Challenge episodes on the **vendored fixed-rule simulator**
(`vendor/pukey-sim`, main commit `3c5293d`; `vendor/pukey-engine` for pure-Rust CPU inference).
No GPU, LibTorch or game install is needed.

### Agents (`--agent`)

| Name | What it does |
|---|---|
| `heuristic` | simple greedy alcohol-threshold policy (weak baseline, default) |
| `random` | uniform random legal action |
| `pukey-policy` | pukey-ai greedy actor: `write_obs` → `legal_action_mask` → `infer_actor_one_tls` → `select_greedy_action`. Uses the upstream **v9-student** actor weights `model.pukey` (not included in this repository; download from pukey-ai's `v9-student` release and pass `--model <path>`). Same as `reflux-actor`. |
| `pukey-search` | pukey-ai Belief Expectimax Search (`select_action_for_distill_cached` with a per-episode `LeafCache`). Pure CPU; very slow (see [`BENCHMARKS.md`](BENCHMARKS.md)). |
| `reflux` | hybrid agent: gated exact turn solver for `SelectGlass` picks + rest-of-run value + actor fallback (default scope `reflux-pick`; leaf `w` = exact cardless `W`, default since 2026-12-24, `REFLUX_LEAF=cards` = `W` + learned hand-card correction, margin 0.01; near-bust `t+1` pick lookahead `T1Gate` on by default since 2026-12-24 afternoon, `REFLUX_T1_GATE=0` disables) |
| `reflux-actor` | actor everywhere (sanity baseline; identical action sequence to `pukey-policy`) |
| `reflux-pick` | gated exact solver for `SelectGlass` picks only; actor elsewhere |
| `reflux-trick` | gated exact solver for `TrickPhase` and `SelectGlass` picks; actor for `BoardReroll`, `DiscardExcess`, `FamRuleSuggest`, `SoulShop` |
| `reflux-full` | `reflux-trick` + exact board accept/Change (`change::analyze_with`) + value-model discard; actor only for `SoulShop` / `FamRuleSuggest` (slow) |
| `reflux-search` | exact search agent: `reflux-trick` gated trick + pick solver with a per-episode wall-clock budget `REFLUX_BUDGET_MS` (default 0 = off, so it plays like `reflux`) and a per-solve state cap `REFLUX_NODES` (default 150,000); with a positive budget, trick phases use the actor after the budget is spent and picks keep the gated pick solver |

`--model <path>` overrides the `.pukey` actor weights. The default path is
`reference/pukey-ai/release-v9/model.pukey` (the upstream v9-student weights, the ones compatible
with the fixed-rule simulator; the v8 weights do not transfer to it). That file is not included in
this repository: download `model.pukey` from pukey-ai's `v9-student` release and pass
`--model <path>`.

### Runner and metrics

`run_episode` steps `ChallengeState` until terminal; when only one action is legal the runner
applies it directly (as pukey-ai's evaluator does). Episodes are independent, so any `--jobs`
count gives the same per-episode results. Metrics match `crates/pukey-ai/src/eval.rs`:

- **clear rate** — episodes ending in `Phase::Terminal { cleared: true }` (won round 99);
- **zero-death** — cleared episodes with zero busts;
- **mean round** — mean `round` at episode end (99 for a clear);
- **mean LP** — mean remaining lives at episode end;
- **turns/round** — turns (actions that trigger a cheer) per round reached;
- **decisions/episode** — steps (includes forced steps).

```bash
reflux-solver campaign --seeds 9200000:64 --agent reflux --jobs 8 --verbose \
  --model <path/to/model.pukey> --json reflux-9200000-64.json
```

---

## 7. The hybrid `reflux` agent

`src/campaign/reflux.rs` combines three parts:

1. **pukey-ai v9-student actor** (`CpuNet`) for decisions the exact solver does not cover and as
   the gate/fallback for every decision it does cover: Soul Shop buys, Femme rule suggestions,
   and — outside `reflux-full` — BoardReroll and DiscardExcess (and outside
   `reflux-trick` / `reflux-full` / `reflux-search`, the trick phase).
2. **Exact turn solver** (`solve_turn_from`, `pick_candidates`, `root_candidates`,
   `root_candidates_limited`). State
   conversion (`build_turn_input`) maps the live `ChallengeState` into `TurnConfig`, `Glass`
   shelf/revealed glasses, `TurnOptions`, `SolverInit { mult, doping, pending_checks, opened }`:
   drink definitions map to the five solver glass classes exactly (ABV 1 → `M`, 5 → `Q`, −3
   `Water`, 9 → `H`, Astaquila → `A`); hand-special identity is kept on each glass so guaranteed
   cards are priced; sealed / Limit-locked cards are excluded; unlocked house-special cards feed
   the Reset pool (Resetting Shot itself included when that special is unlocked, like the
   simulator); hand offset = `hand_alcohol_offset()`. A Heaven-or-Hell override
   (`belief.overridden`) is passed as general belief worlds (`TurnInput::worlds`, from
   `belief.consistent_worlds()`) and solved by the `*_worlds` entry points
   (`solve_turn_worlds`, `pick_candidates_worlds`, `root_candidates_limited_worlds`).
3. **Rest-of-run value** (`CampaignTurnValue`): `ValueNet` prices the two ends of the round and
   the exact no-card round-win table `W` prices mid-turn leaves. Per decision:
   - `win_value` = P(clear) at round `r + 1` with the root lives and coins (1.0 on round 99);
     `bust_value` = P(clear) at round `r` with `lp − 1` (0 on the last life, kept ≤ `0.95 × win`);
     `span = win_value − bust_value`.
   - `WinNow` → P(clear) at the next round start with the **victory coins** (`win_coins`:
     `(you + Femme) × victory_coin_multiplier` plus overkill extra when Femme went ≥ 10 over her
     max, scaled by the coin multipliers, capped), at least `win_value`; 1.0 on round 99. Cached
     per coin count.
   - `Bust` → `bust_value − 1e-6` (0 on the last life): every safe line beats a bust.
   - `Continue` → `bust_value + span × P_leaf` for the next turn, clamped to
     `[bust_value + 1e-6, win_value − 1e-6]`. `P_leaf` is selected by `REFLUX_LEAF`:
     - `w` (default since 2026-12-24): `W` alone, the exact no-card round-win probability with a
       fresh shelf and one free Change per turn. Promoted after a paired 256-seed check on
       fresh ranges 70000 and 14000000: clears 469 -> 472 and zero-death 344 -> 371 against the
       `cards` leaf (`docs/BENCHMARKS.md`, seventh phase).
     - `cards`: `sigmoid(logit(W) + Σ w_j φ_j)` — `W` plus a learned per-card logit correction
       (`src/campaign/hand_leaf.rs`, `models/hand_values.json`; 39 features = 10 active-card
       counts, 4 Demon's Liver levels, Bad Buzz, and count×headroom terms). An empty hand gives
       `W` exactly.
     - `critic`: pukey's 4-head critic (`model.pukey`) on a synthetic next-turn state
       (`src/campaign/critic_leaf.rs`), in pukey utility units
       `5·v_round + 0.5·v_rounds + 25·p_clear + 6·p_nd − w_bust·bust` (`w_bust` 100 on the last
       life, else 2); `span` is that utility's win-minus-bust gap.
   - `Draw` → the same with `W(p_max, f_max, 0, 0)` (rematch: both back to 0, penalties kept),
     plus the hand-card correction in `cards` mode.

   **Why this form.** Inside a round let `V_win` be the value of winning the round and `V_retry`
   the value of losing it (retry with one life fewer, or 0 on the last life). With
   `V(continue at (p, f)) = V_retry + (V_win − V_retry) × W(p, f)`, an action's expected value is
   `V_retry + (V_win − V_retry) × P(win the round)`, so the best action is the one with the
   highest round-win probability: the scale `span` cancels out. That makes the search independent
   of `ValueNet`'s in-round and life-count gradients. A probe over 8,222 turn-start states
   (`benchmarks/diag/value_probe.md`) found those gradients flat and inverted: ±5 alcohol moves
   P(clear) by only 0.001–0.002, a higher **player** alcohol *raises* predicted P(clear) in 96% of
   states, a Check card lowers it, and losing a life from 2 LP to 1 LP slightly *raises* it
   (mean +0.008). The earlier synthetic-state ValueNet tie-break on `Continue` leaves (weight
   1e-4) therefore broke `W` ties in the wrong direction and was removed.

**Actor gating (trust region).** The exact solver replaces the actor only when it is clearly
better:

- `choose_pick` computes every legal pick candidate with its solver EV and the EV of the actor's
  slot under the same value function (`pick_candidates`). It overrides the actor's pick only if
  the picks differ and `ev_solver − ev_actor > margin × span`, with default `margin = 0.01`
  (env `REFLUX_MARGIN`; best row of the 128-seed sweep with the `cards` leaf, see
  [`BENCHMARKS.md`](BENCHMARKS.md)). For the first pick of a Double-Fist pair, the actor's EV is its best pair
  containing the actor's slot; on override the solver's pair is played in order (second slot
  queued).
- **Near-bust `t+1` pick lookahead (default on since 2026-12-24 afternoon; `REFLUX_T1_GATE=0`
  disables, `REFLUX_T1_K` default 2 since 2026-12-25, `REFLUX_T1_MIN` default 0.0).** At a single-slot
  `SelectGlass` pick in `danger_state` (`lp == 0`, pending Doping or Doping in hand at ≥ half
  max, player + 6 ≥ max, Femme + 15 ≥ max) where the solver's slot differs from the actor's
  slot, `T1Gate` (`src/campaign/rollout_gate.rs`) applies each pick with the same CRN RNG
  seed, walks to the next-turn state with the greedy actor (non-combat phases stepped through,
  at most 24 steps), and scores it with pukey's 4-head critic utility
  `5·v_round + 0.5·v_rounds + 25·p_clear + 6·p_nd`; a non-fatal bust scores the critic utility
  with `p_nd = 0` minus 2, a fatal bust or lost run −100, a round win 5 + 25 + 6·[no busts].
  The solver's slot replaces the DP gate when the mean difference over `REFLUX_T1_K` pairs is
  ≥ `REFLUX_T1_MIN` (0.0). Promoted after a paired 1024-seed test on fresh ranges 210000,
  220000, 230000 and 240000: clears 930 -> 962 (only base 43 / only gate 75, p = 0.004) and
  zero-death 735 -> 761 (164 / 190, p = 0.18), with clears up on all four columns (see
  [`BENCHMARKS.md`](BENCHMARKS.md), eighth phase).
- `choose_trick` does the same with `root_candidates`: the solver's best first action must beat
  the solver EV of the actor's first action by more than `margin × span`. The actor's action EV
  uses the solver's best follow-up picks, so the gate favours the actor.
- Ties and near-ties follow the actor. This is the fix for the measured cause of the earlier
  regression: in 32,585 pick divergences from 64 diagnostic episodes, 82.5% had
  `(ev_solver − ev_actor) / span < 1e-4` (18,154 exact ties + 8,743 ValueNet-tie-break-only);
  57 of 61 first losing divergences and all 53 last divergences before an LP drop were in that
  tie bucket, while the real-EV bucket (≥ 0.05) favoured the solver in 1,776 one-step forks to 17
  (`benchmarks/diag/diag_report.md`).

**Speed edits (2026-12-24, picks bit-identical).** `pukey::greedy_action_masked` lets
`choose_pick` / `choose_trick` cache the actor's action (`RefluxAgent::last_actor_action`) for
`act`'s fallback (S1); `act` skips the pick solver when all legal slots have one
`slot_signature` and the T1 gate cannot fire (S2; 832 of 2756 pick decisions on 4 debug seeds);
`solver::pick_candidates_dedup` / `pick_candidates_worlds_dedup` share one solve across
exchangeable slot sets (`masks_exchangeable`, joint world multiset invariant under the slot
permutation with matching intact/opened/mult bits), off where T1 can fire, and repeat the solve
without dedup when the deduped solve would override so the original equal-EV slot choice is
reproduced (S3). Proof and timings: `docs/BENCHMARKS.md`, speed section (fresh 270000:16:
13,278 -> 11,881 ms/ep vs `pukey-policy` 11,061 ms/ep; 16 / 16 identical episodes).

**`reflux-search` (time budget, node cap).** `reflux-search` is `reflux-trick` with a per-episode
wall-clock budget, `REFLUX_BUDGET_MS` (default **0** = off: trick phases are never solved, picks
still gated, so the agent plays exactly like `reflux`; the same holds for any budget at elapsed
0 ms). The clock starts at the first decision. With a positive budget, while it lasts, every
`TrickPhase` decision is solved exactly (`root_candidates_limited`) and gated against the actor
as above; `SelectGlass` always uses the gated pick solver. Once the budget is spent, trick
phases play the actor's action for the rest of the episode. The budget therefore buys exact
`Check` / `Cool Off` / `Double-Fist` / `Heaven or Hell` / `Doping` / `Resetting Shot` / `Bell` /
`Breakthrough` / `Demon's Blessing` / `Pukey Kiss` / Proceed decisions, one solve at a time.
It is off by default because exact trick search did not beat budget 0 with any leaf we tried:
with the `cards` leaf the 32-seed column-20000 curve is 25/32 at 0 ms, 27/32 at 2 s, 19/32 at
5 s, 6/32 at 10 s and 3/32 at 30 s; the 128-seed check of the 2 s point gives 46/64 + 46/64 =
92/128 against 55/64 + 59/64 = 114/128 at budget 0. The learned hand-card leaf is still the
default leaf for picks, but it hoards cards in trick phases: with `cards` and margin 0.001 the
solver overrode the actor's card play with `Proceed` (keep the card) 219 times in one episode
(seed 20005), because the fitted logit weights push leaf P(win) close to 0.99 for any hand with
a card. `reflux-trick` with the `cards` leaf cleared 0/32 at margin 0.001 and 0/32 at 0.01.

One solve is also capped at `REFLUX_NODES` expanded trick-phase states (default 150,000). When a
solve reaches the cap it is abandoned (no truncated value is used) and the decision follows the
actor. Without the cap a late-game hand can expand millions of states and consume several
gigabytes of memo; with it a solve stays within a few hundred MB, and the budget overshoot is at
most one solve. The cap is what makes `reflux-trick` / `reflux-search` usable on one core: with
it, the longest episode of the 64-seed `reflux-search` runs took 30–41 s on one core (mean 11–13 s,
because its episodes end at round ~33–37) instead of unbounded time and memory.

`REFLUX_CARD_BONUS` (default 0.0) adds a fixed option value, in round-win probability units, per
active card left in hand at a `Continue` / `Draw` leaf. It is an experiment knob: with bonus 0.05
and margin 0.01, `reflux-trick` on 16 seeds survived longer (mean round 38 → 56.5) but still
cleared 0/16, so the default stays 0.

**Macro-phase critic lookahead (`REFLUX_MACRO`, default off).** `src/campaign/macro_leaf.rs`
scores each legal action of an enabled macro phase with pukey's critic utility `U` on the
resulting simulator states and replaces the actor's action only when the critic's best legal
action differs from the actor's and `U(best) − U(actor) > REFLUX_MACRO_MARGIN` (default 0.3
utility units; `U = 5·v_round·0.99^dt + 0.5·v_rounds + 25·p_clear + 6·p_nd`, cleared run 36/30,
lost run −w_bust, `w_bust` 100 on the last life else 2). Phases: `board` (AcceptBoard vs
RerollBoard over the simulator's 4 pattern-stratified CRN boards, both compared at TrickPhase),
`discard` (each distinct card kind; remaining excess discards by best-first recursion, cap 4),
`fam` (AcceptFamRule vs the top-3 ChangeFamRule proposals, each valued by its own accept
branches; both at TrickPhase), `shop` (leave vs buy k then leave). `REFLUX_MACRO` is a comma
list of `board`, `discard`, `fam`, `shop` or `all`; empty (default) is off. Measured on 64 seeds
per column: no phase beats the actor on both columns (board 0.2 58/57, fam 0.2 58/59, shop 0.3
57/54 against 57/59 for macro off; see [`BENCHMARKS.md`](BENCHMARKS.md)), so the default stays
off. The lookahead costs ~1.8 ms per critic forward: about +26 s/episode for board, +23 s for
fam, +5 s for discard, +1.6 s for shop.

**Gated paired CRN rollouts (`REFLUX_ROLLOUT`, default off; `nearbust` was the reverted sixth-phase candidate default).**
`src/campaign/rollout_gate.rs` and the pick hook in `src/campaign/reflux.rs`. `REFLUX_ROLLOUT`
is a comma list of triggers: `lowlp` (the player is on the last life, `lp == 0`), `neartie`
(`|dp| <= REFLUX_ROLLOUT_TIE`, default 0.02 of the win-value span), `doping` (pending Doping
casts, or Doping in hand with at least half of the player's max alcohol), `nearbust` (player
alcohol within 6 of the max, or Femme alcohol within 15 of her max), `danger` (= `lowlp` +
`doping` + `nearbust`, pukey's `should_expand_second_turn` gate), `all`, or `none` / empty
(= off). The default mask is 0, off (`DEFAULT_ROLLOUT_TRIGGERS`; `REFLUX_ROLLOUT=nearbust`
turns on the near-bust gate). At a triggered single-slot
SelectGlass pick where the solver's best slot differs from the actor's slot, `REFLUX_ROLLOUT_K`
paired rollouts (default 2) clone the state twice, set the same root RNG seed on both clones,
step `SelectGlass(solver_slot)` on A and `SelectGlass(actor_slot)` on B, then play the greedy
actor on both until the round ends (won = round cleared, lost = round lost or terminal, cap 600
decisions). The solver's slot replaces the actor's only when `mean_diff = (a_wins - b_wins) / K`
is at least `REFLUX_ROLLOUT_MIN` (default 0.25). Rollouts play the actor only, not the solver
(about 1.8 ms per actor step). Measured on 32 seeds of column 20000 (base 26/32): `lowlp` 26/32
(103.7 s wall at 13 jobs, about +6 CPU-s/episode), `neartie` tie 0.02 27/32 (372 s), `neartie`
tie 0.05 27/32 with zero-death 23/32 vs 17/32 (416 s, about +130 CPU-s/episode). On 64 seeds
per column the tie 0.05 row ties column 20000 on clears (57 vs 57) with higher zero-death
(46 vs 36, p = 0.031) and loses column 9200000 on clears (55 vs 59, only-base 5 / only-cand 1,
p = 0.22), at about 160–180 CPU-s/episode; that near-tie row is rejected. The `nearbust` gate
alone was rejected at 256 seeds (466 clears / 363 zero-death vs 469 / 344). With the s11 actor
(`--model models/policy_s11.pukey`) it was the sixth-phase candidate default (promoted 07:52 on
2026-12-24): paired 256 seeds per tuning column gave clears 236 / 241 vs 235 / 234 and
zero-death 184 / 186 vs 167 / 177 (pooled 477 / 370 vs 469 / 344). It was **reverted at 09:22**
after the fresh-seed check: on seeds 50000:256 and 12300000:256 it scored 468 clears / 347
zero-death vs 472 / 351 for `pukey-policy` and 481 / 337 for the old default, and over all four
ranges 945 / 717 vs the old default 950 / 681 (p = 0.73 / 0.088; see the sixth-phase section of
[`BENCHMARKS.md`](BENCHMARKS.md)).

**Zero-death knobs (`REFLUX_OVERRIDDEN`, `REFLUX_LIFE_PENALTY`).** `REFLUX_OVERRIDDEN` selects
how states with a Heaven-or-Hell override (`belief.overridden`) are handled: `actor` (default
since experiment #6) = the actor plays these states (the behaviour before experiment #4),
`solve` = exact general-worlds solve (the #4 fix), `lastlp` = solve them only on the last life
(`lp == 0`). On 64 seeds per column against the #4 default (clears 57 + 59 = 116, zero-death
36 + 39 = 75): `actor` 57 + 60 = 117 clears, zero-death 38 + 45 = 83; `lastlp` 116 clears,
zero-death 82; `REFLUX_LIFE_PENALTY=0.05` (overridden solved) 116 clears, zero-death 77. On 256
seeds per column `actor` gives clears 235 + 234 = 469 vs 232 + 234 = 466 (only #4 / only actor
3 / 6, p = 0.51) and zero-death 167 + 177 = 344 vs 147 + 149 = 296 (41 / 89, p < 0.0001), and
it matches the pre-#4 binary episode for episode on all 512 seeds. `REFLUX_LIFE_PENALTY`
(lambda in span units, default 0.0 = off) prices a non-fatal bust on `lp > 0` at `bust_value -
lambda * (win_value - bust_value)` in `CampaignTurnValue`, so the solver needs a larger round-win
gain to accept a higher bust chance; the 0.05 screen arm was a tie, so it stays a knob. The
`W_clean` table (`src/value_clean.rs`) is identically equal to `W` because a solo bust already
scores 0 in `W` and a draw is not a
bust, so the clean-table blend is a no-op. See
[`BENCHMARKS.md`](BENCHMARKS.md). Knobs added for the zero-death work of 2026-12-24 late morning
(all default off; none beat the `w` leaf on the fresh 64-seed screens): `REFLUX_CLEAN_ALPHA`
blends the leaf probability `P_eff = (1 - alpha) * P_leaf + alpha * W_clean` (with `cards` this
damps the hand-card correction toward the exact cardless `W`); `REFLUX_LASTLP_MARGIN` raises the
pick-override margin to `max(REFLUX_MARGIN, REFLUX_LASTLP_MARGIN)` when `lp == 0`;
`REFLUX_BUST_EPS` rejects a pick override when the solver candidate's solo-bust probability
`PickCandidate::bust` exceeds the actor candidate's by more than eps (it changes nothing: the
solver's pick candidates have zero bust delta on picks, as `bust_probe` found). Research N knobs
of 2026-12-24 afternoon (see the research N tables in `BENCHMARKS.md`): `REFLUX_T1_GATE`
(default **on**, promoted in the eighth phase; `REFLUX_T1_GATE=0` disables; `REFLUX_T1_K`=2
since 2026-12-25 (was 4),
`REFLUX_T1_MIN`=0.0) is the near-bust `t+1` pick lookahead `T1Gate` described under actor
gating; the `REFLUX_T1_MIN` sweep 0.5 / 0.75 / 1.0 lost zero-death on fresh screens and was not
used. Default off: `REFLUX_PRIOR_K` replaces the flat pick margin with
`max(margin, k * log(pi0(actor)/pi0(best)))` (actor log-probs from `greedy_action_logprobs`;
0.02, 0.04 and 0.08 all failed fresh screens, N4 dropped); `REFLUX_BELL_MARGIN` adds an extra
pick margin on Bell-of-Confusion picks (flat at 0.05); `REFLUX_TIE_BUST` breaks EV ties toward
the lower `PickCandidate::bust` (1 seed of 128 changed at 0.005).

**T1 gate counters, exact caches and the K=2 cost test (2026-12-25).** `T1Gate::stats()`
returns `(critic evals, compares, greedy actor steps in the legs, critic cache hits, actor
cache hits)`; `evals` and `steps` count every lookup and the `*_hits` values are the subset
served from the process-wide caches. With `REFLUX_DEBUG=1` every episode prints
`DBG T1STATS compares=... evals=... eval_hits=... steps=... step_hits=...` when the agent is
dropped. The T1 legs reuse the process-wide `CriticLeaf` observation cache
(`critic_heads_cached` in `critic_leaf.rs`, same `obs_cache` / `REFLUX_CRITIC_CACHE=131072`
cap and eviction; the four heads are stored as `f64`, so hits are bit-identical), and use a
process-wide actor-step cache in `rollout_gate.rs` keyed by a 128-bit hash of the exact `(obs
bytes, legal mask)` (upstream `search.rs` `actor_cache_key`, cap 32,768, cleared when full; on
a miss the leg calls `greedy_action_masked` with the mask it already computed, removing the
duplicate `legal_action_mask` in `greedy_action`). Both caches are exact: no pick changes. On
the 540000:64 probe (`--jobs 16`) the debug round had 237.73 critic evals/ep with 16.58 hits
(7.0%) and 287.66 actor steps/ep with 73.23 hits (25.5%); the actor-hit bar (>= 20% of steps)
passes. Three clean paired rounds cut mean wall 314.4 ms/ep (25,212.5 -> 24,898.1 ms/ep; 3.242
-> 3.201 ms/decision) with clears 59 / zero-death 43 unchanged and bit-identical episodes;
full numbers, the reference-baseline drift caveat and the 500000:256 equality check are in
[`BENCHMARKS.md`](BENCHMARKS.md). Separately, the `REFLUX_T1_K=2` cost test (same probe, before
the caches) halved the compare work (critic evals 237.7 -> 122.9 per episode, actor steps
287.7 -> 139.0, mean steps/leg 0.94 -> 0.87) and cut ms/decision 3.218 -> 3.142, but mean
episode wall fell only 0.17 s/ep over 3 clean paired rounds (24.858 vs 25.029 s/ep) because the
picks changed (clears 59 -> 60, zero-death 43 -> 50, +134 decisions/ep). This missed the
0.4 s/ep bar, so `REFLUX_T1_K` stays 4; details in [`BENCHMARKS.md`](BENCHMARKS.md).

**T1 pick gate K sweep (2026-12-25, settings only, not promoted).** On 500000:256 (`--jobs 16`,
three solo arms), `REFLUX_T1_K=6` gave 245 clears / 189 zero-death vs K=4 242 / 191 (+3 clears,
-2 zero-death, +1.344 s/ep); `REFLUX_T1_K=8` gave 247 / 188 (+5 clears, -3 zero-death, +1.866
s/ep). Both failed the zero-death and +1.0 s/ep screen bars, so the 512-seed confirm was not
run and `REFLUX_T1_K` stays 4; details in [`BENCHMARKS.md`](BENCHMARKS.md).

**Compact gate critic (2026-12-25, not promoted; `REFLUX_GATE_CRITIC` default 0).** A small
MLP (`398 -> 152 SiLU -> 108 SiLU -> 2`, **77,390 parameters = 9.887%** of the full critic's
782,733) is embedded from `models/gate_critic.gcm` and, when the knob is on, replaces the full
critic only inside `T1Gate` comparisons (`T1Gate::critic_utility`): output 0 is the full-critic
utility without `p_nd` and output 1 is the utility with `p_nd`; actor steps, leg walk, caches
and every other decision path are unchanged. `REFLUX_GATE_DUMP=<prefix>` (knob off) dumps the
gate compare data: `<prefix>.bin` rows are `obs f32[398] + full heads f32[4] + p_nd u8 +
episode u32`, and `<prefix>.cmps.jsonl` has the two actions, seed and per-leg `row`/`constant`;
the 500000:256 dump (`tools/policy/data/gatecritic-500000-256.*`, 60,458 rows / 9,917 compares /
255 episodes with gate rows) is the training set for `tools/tune/train_gate_critic.py` (PyTorch
CUDA, episode split `ep % 6 == 5` held out, utility MSE + compare-diff MSE + ranking loss).
Held-out top-1 pick agreement with the full critic is only **78.50%** (1,351/1,721; train
97.54%, all 94.23%): many gate diffs are small, so the compact model's compare sign differs on
about a fifth of held-out compares. Gate compare wall time fell **54.3%** (1,273.0 -> 581.8
ms/ep on the 540000:64 debug probe, `pick_ms` in `DBG T1STATS`) and the 500000:256 screen was
**1.47 s/ep faster**, but clears fell 242 -> 239 (-3 net). A settings-only dead-band sweep on
500000:256 (`REFLUX_T1_MIN` 0.0/0.03/0.06/0.10 with the compact critic) gave 239/195, 237/184,
236/186 and 239/194 clears/zero-death: no value reached the 242-clear bar, so the closest is
still min 0.0. A 512-seed confirm at min 0.0 (`500000:256` + `510000:256`, paired default vs
compact) gave 480 clears / 379 zero-death vs default 487 / 385: clears net -7 (McNemar p =
0.2100 two-sided, 0.1050 one-sided for a loss, so no proven loss), zero-death net -6 (p =
0.6208), speed -1.49 s/ep; the zero-death bar failed, so the knob stays **0**; details in
[`BENCHMARKS.md`](BENCHMARKS.md).

**Trick-root T1 gate (2026-12-25, not promoted; `REFLUX_T1_TRICK` default off).** Added
`T1Gate::compare_trick_actions` (same `leg_score`, 4 CRN pairs / K=4, critic utility at the next
turn; no exact trick ply) and `trick_t1_override` in `reflux.rs`. The default scope plays the
actor at `TrickPhase`, so the actor gate runs at the first trick decision of a turn when
`danger_state(st)` holds and the actor action is a glass-pick trick action (`UseDoubleFist`,
`UseBellOfConfusion`, `UsePukeyKiss`) or `UseCoolOff`; it compares `EndTrickPhase` (action A)
against the actor action (action B) and overrides only when `diff > REFLUX_T1_MIN` (ties keep the
actor). `choose_trick` also applies the same compare for exact-solver scopes when the solver or
actor action is in that set. `T1Gate::trick_stats()` and `DBG T1TSTATS compares=... overrides=...
ms=...` (plus per-compare `DBG T1T ...`) report trick compares, overrides and their cost; trick
work is included in `compares` / `evals` / `steps`. Doping in the matter set made probe cost
0.685 s/ep (11.95 compares/ep), over the +0.35 s/ep limit; the narrow set cost 0.247 s/ep (4.91
compares/ep) but lost clears and zero-death on 500000:256 (238/184 vs default 242/191, net -4
clears / -7 zero-death), so the knob stays off; details in [`BENCHMARKS.md`](BENCHMARKS.md).

Safety and determinism:

- The agent checks the legal action mask for every decision. States with a Heaven-or-Hell
  override (`belief.overridden`) are solved through general belief worlds: `build_turn_input`
  builds `TurnInput::worlds` from the simulator's exact posterior
  (`ChallengeState::belief.consistent_worlds()`, override applied), and the `*_worlds` entry
  points run the same solver from that world list instead of the permutations of a 3-glass
  shelf; `REFLUX_OVERRIDDEN=actor` or `lastlp` makes the actor play them instead (or solves
them only at `lp == 0`). Any state the solver still cannot represent (smashed glasses,
  requirement offsets), any solver error, and any translation that is not legal falls back to
the actor's greedy action.
- Ties and near-ties follow the actor (gate above). Solver-chosen options come from
  `pick_candidates` / `root_candidates`, sorted by EV (stable for exact ties). The agent never
  panics and produces the same actions on repeated runs (`tests/reflux_tests.rs`).

Documented approximations of the hybrid:

- `WinNow` leaves do not simulate level-ups / XP or Soul Shop purchases (the model sees the
  pre-win level and current souls).
- `Bust` leaves with lives left are a retry of the same round with `lp − 1` at the root coin
  count; max penalties from the current turn are not carried into the retry state.
- `Continue` / `Draw` leaves are valued by `W` alone: the hand cards already rolled and the max
  changes they caused are in the leaf's `(p_max, f_max)`, but cards held for later turns, the
  drawn hand and active rule effects on the future shelf are not in `W`. That is why the actor
  keeps the tie and near-tie decisions, which its policy prices with the full hand and shelf
  state. For the same reason the exact trick-phase search (`reflux-trick`, and `reflux-search`
  while its budget lasts) overrides the actor too often: at margin 0.001 and 0.01 it cleared
  0/32 seeds on 20000 with mean round 32–38, against 25/32 for the actor. Trick-phase overrides
  are the one place where the W-only leaf is not good enough; the pick-only `reflux` scope is the
  benchmarked configuration.
- `ValueNet` is a turn-start P(clear) predictor, not an action-value function; used alone to
  rank synthetic next-turn states it was far too flat (measured at 10.9–17.2% clear over 64
  seeds), and its in-round gradients are inverted (see above). It is used only at the win/bust
  ends and for the victory-coin bonus of an immediate win.
- `reflux-full` board analysis values every shelf with the same rest-of-run value and shares the
  coin pool between paid Changes and Trick Tax; its hand-limit discard tries each distinct card
  kind and keeps the highest `ValueNet` prediction.
- `REFLUX_DEBUG=1` prints `DBG TRICK` / `DBG PICK` lines (solver vs actor decision, EV, span,
  dp and gate verdict) to stderr. It is off by default.
- The diagnostic harnesses `src/bin/reflux_diag.rs` and `src/bin/value_probe.rs` (outputs in
  `benchmarks/diag/`) are developer tools, not part of the solver or the agent.

---

## 8. Worked example

State: you 19 / 23, Femme 41 / 45, shelf `5-1-1`, hand `Check Lv.1`, coins 100, free Change 1
(this is `examples/turn.json`).

- **Proceed (blind pick).** Pick +5 (1/3): 19 + 5 = 24 ≥ 23, you bust. Pick +1 (2/3): you reach
  20; Femme uniformly picks +5 (1/2 → 46 ≥ 45, win now) or +1 (1/2 → 42, continue). So win now
  33.3%, bust 33.3%, continue 33.3%. With `W(20, 42) = 40.5%`, the exact round value is
  `33.3% + 33.3% × 40.5% = 46.8%`.
- **Check then pick.** After the reveal, picking a +1 always leaves Femme with one +5 and one +1
  (win now 50%, continue 50%, bust 0%). With Check Lv.1 there is no extra reveal, so the value is
  `50% + 50% × W(20, 42) = 70.3%`.
- **Change.** The new shelf odds (no rules, no unlocked specials) are 45% `5-1-1`, 45% `5-5-1`,
  5% `1-1-1`, 5% `5-5-5`; with the free Change available the expected value of choosing Change is
  69.9%, just below the 70.3% of locking in. Verdict: **LOCK IN**.

These numbers match the public worked example on pukeygoddesscalc.com for the one-turn part (blind:
win 33.3% / bust 33.3%; Check: win 50% / bust 0%).

---

## 9. Performance

- The continuation table for 99 × 258 maxima computes in ~0.6 ms in release mode (measured in
  unit tests).
- A heavy hand (7 cards, several upgraded, with reveals and coin flips) solves in roughly 100–200
  ms in a debug build; typical turns are far smaller. Memoisation on the full information state is
  what keeps the card-order tree small.
- The Change analysis solves up to ~35 distinct shelves for the worst rule combinations; it caches
  values per shelf and shares the continuation table.
- In the campaign layer one actor inference costs ~2 ms on this CPU; a `pukey-policy` episode takes
  ~15–25 s on one core. The hybrid agent's solver calls add on top (a few ms to tens of ms per
  trick decision; see [`BENCHMARKS.md`](BENCHMARKS.md) for measured wall times).
- `pukey-search` is much heavier (Belief Expectimax over the neural value): more than ~15
  CPU-minutes per episode here, so 64-episode search runs need the GPU path or a long dedicated
  CPU run.

---

## 10. Assumptions and limits

1. **Standalone continuation `W` ignores cards** (so card draws from drinking are not valued) and
   future Femme rules; it does include a free Change every turn.
2. **Legacy API ignores Doping and Resetting Shot** and Trick Tax spend; use the full model
   (`run` context / `solve_with_value`) or the campaign agent for those.
3. **Change** assumes the next shelf follows the decoded dealing rules and that future turns use
   the same value; in the standalone calculator Trick Tax spending is not charged against the
   Change budget (the full model shares the coin pool).
4. **Cards that lock or seal other cards** (Limit, Prohibition) and hand randomisation (Chaos
   Trick, Hangover) are reflected by the cards the agent actually sees; the solver does not model
   the randomisation roll itself.
5. **The value model** is trained on rollouts of one strong policy (v9-student, ε = 0.01) and
   predicts P(clear) from turn-start states; it is a probability, not a guarantee, and its
   calibration is shown in `tools/tune/README.md`. `REFLUX_VALUE_MODEL` selects another `.rvw`.
6. **Live reading** depends on the Ver.1.0.2 memory layout (game build 27430232) and name-based
   UE5 reflection; see [`LIVE_READING.md`](LIVE_READING.md).
7. **Benchmarks** are honest about what was reproduced locally: see
   [`BENCHMARKS.md`](BENCHMARKS.md) for the measured tables, quoted upstream numbers and the
   CPU limit on `pukey-search`.
