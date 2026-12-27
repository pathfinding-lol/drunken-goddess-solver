# How `reflux-solver` can pass pukey-ai — strategy notes v3

Status: research notes, 2026-12-24. No source files were changed. No builds, benchmarks, tests,
data generation or other heavy work was run for this file. It starts from the current numbers
in `docs/BENCHMARKS.md`, `docs/SOLVER.md` and `docs/POLICY_TRAINING.md`, and from the policy
trainer in `tools/policy`.

Sources read for this file:

- `docs/BENCHMARKS.md`, `docs/SOLVER.md`, `docs/POLICY_TRAINING.md`
- `docs/IDEAS_PUKEY_STRATEGY_V2.md` (prior notes)
- `src/campaign/reflux.rs`, `src/campaign/critic_leaf.rs`, `src/campaign/hand_leaf.rs`,
  `src/campaign/mod.rs`
- `src/solver.rs` (candidate structures), `src/value_model.rs` (features)
- `tools/policy/README.md`, `tools/policy/PUKEY_FORMAT.md`, `tools/policy/gpu_env.md`
- `tools/policy/train_policy.py`, `tools/policy/gen/src/main.rs`
- `vendor/pukey-engine/src/search.rs` (utility, pruning, cache)
- `reference/pukey-ai/main/README.md`, `reference/pukey-ai/main/docs/training-recipe.md`

## Where we are (facts)

- **Clears are at parity with `pukey-policy` (v9 student).** Current `reflux` clears 466/512
  (91.02%) against 468/512 (91.41%) for the actor: p = 0.87. The columns disagree in sign:
  232 vs 228 on seed 20000, 234 vs 240 on seed 9200000. Neither column is significant.
- **Zero-death fell in two steps.**
  - Actor: 369/512 (72.07%).
  - Previous binary (before the #4 fixes): 344/512 (67.19%). The `cards` leaf and its margin
    cost 25 zero-death episodes against the actor.
  - Current binary (#4 fixes): 296/512 (57.81%). The #4 fixes cost another 48 zero-death
    episodes (only-old 89 / only-new 41, p < 0.0001) and gave no clear-rate gain (469 → 466,
    p = 0.51).
- **The #4 fixes added overrides in states the actor used to play.** On seed 20000 the
  overridden states (`belief.overridden`, after Heaven or Hell) now make 299 trick and 178
  pick overrides with two or more legal actions (143 Heaven-or-Hell plays). The Resetting Shot
  pool also changed (the shot can now roll itself, chains capped at 2; TV 0.1061 → 0.0088).
- **The #4 fixes cost time.** Current hybrid ~36–37 CPU-s/episode against 26.5–26.7 for the
  previous binary and 21–22 for the actor. The fixes add about 10 CPU-s/episode.
- **Policy trainer works end to end.** `tools/policy` fine-tunes only the actor tensors of
  `reference/pukey-ai/release-v9/model.pukey` on the RTX 4070. Smoke run: 30,851 rows, 204
  override rows (0.7%), 18,041 samples/s, 1M rows ≈ 55 s/epoch at batch 512. No real training
  run exists yet; parity stands.
- **Quoted pukey numbers.** v8 policy 95.02% (2048 eps, seed 9200000) and 94.10% (2000 eps,
  seed 20000); v9-student policy 89.95% (2000 eps, seed 20000). Search: v8 96.88% (64 eps,
  seed 9200000) and 98.44% (64 eps, seed 20000); v9-student 96.88% (62/64, seed 20000) with
  79.69% zero-death. These are quoted, not reproduced here: pukey CPU search did not finish an
  episode in ~24 minutes wall (~7,017 CPU-s).

---

## 1. Why zero-death fell, and how to get it back without losing clears

### 1.1 Root cause: the default leaf is blind to a non-fatal bust

The default leaf value is

`value = bust_value + span * P(win the round)` with `span = win_value - bust_value`
(`src/campaign/reflux.rs::round_leaf_value`).

- `P(win the round)` comes from `W` plus the learned `cards` correction (`hand_leaf.rs`). It
  sees cards and headroom, but not the number of lives left.
- `win_value` is `ValueNet` P(clear) at the next round start with the same `lp`.
- `bust_value` is `ValueNet` P(clear) for a retry of the same round at `lp - 1`.
- On the last life (`lp == 0`) a `Bust` leaf returns `0.0`, so the solver protects life there.
  For `lp > 0` the only life cost is `win_value - bust_value`.

The problem is that the value model does not price a life loss. A probe on 8,222 turn-start
states (`docs/BENCHMARKS.md`) found that losing a life from LP 2 to LP 1 **raises** predicted
P(clear) slightly (mean +0.008). So `bust_value` is almost equal to `win_value`. The solver
then sees two lines that both win the round as almost equal, and picks the one with the larger
`P(win the round)` even if it busts more often on the way. Only `margin` (0.01 for the cards
leaf) limits how often it does this, and the margin is normalized by `span`, which is itself
small and noisy.

There are two layers:

1. **The `cards` leaf + margin 0.01 already cost ~25 zero-death episodes** against the actor:
   on 128 seeds zero-death was 83 vs 95 (margin 0.01 column 20000: 38 vs 48, p = 0.013). The
   cards leaf raises P(win the round) for card plays and makes risky plays look better.
2. **The #4 fixes cost another 48.** They made overridden states solvable (299 trick + 178
   pick decisions on seed 20000) and changed the Resetting Shot branch. Now the solver
   overrides the actor in states where the actor's policy (trained with the critic's `p_nd`
   and survival heads) used to choose the safer line. The solver's EV-optimal pick then risks
   a non-fatal bust for a small round-win gain.

The clear rate did **not** gain from this trade: current vs previous binary clears are 466 vs
469 (p = 0.51). So the 48 zero-death episodes were paid for nothing measured. This is the
cheapest place to start.

### 1.2 Ranked ways to get zero-death back

Ordered by expected gain per unit of work.

**Z1. Stop solving overridden states by default (or gate them).** Cost: small code switch,
then evals. Gain: expected ~most of the 48 episodes.
- Add `REFLUX_OVERRIDDEN=actor|solve|lastlp` (new knob). `actor` = old behavior for states
  with `belief.overridden` (the actor plays; the general-world solver is still used for
  offline reports and as a tool). `lastlp` = solve only when `lp == 0`, where the solver has
  strong life protection. Keep the Resetting Shot law fix always on.
- Why this should not lose clears: the previous binary had 469 clears and 344 zero-death.
  The current one has 466 clears and 296 zero-death. If the overridden solves are the cause,
  going back to the actor fallback should move both numbers toward the previous binary. On
  64 seeds the fixes were a wash on clears (116 vs 117, p = 1.0) and zero-death 75 vs 83
  (p = 0.26).
- Decision rule: 64 seeds per column against the current binary first. Promote to 256 only if
  clears are not worse on both columns and zero-death rises.
- Side gain: overridden-state solves are part of the ~10 CPU-s/episode extra cost. Removing
  them makes the agent cheaper too.

**Z2. Give the leaf an explicit life / zero-death cost.** Cost: small code change, cheap
sweep. Gain: fixes the root cause for picks, tricks and overridden states at once.
- Add a non-fatal bust penalty in span units: `bust_adj = bust_value - λ * (win_value -
  bust_value)`, and use `bust_adj` in `round_leaf_value` and the `Bust` leaf for `lp > 0`
  (`lp == 0` stays 0.0). Sweep λ = 0, 0.01, 0.02, 0.05, 0.1.
- A larger λ means the solver needs a larger round-win gain to accept a higher bust chance.
  λ = 0.05 means one bust costs 5% of the win/bust span.
- Better form (if the sweep shows promise): combine `P(win the round)` with a clean-round
  probability `P(win the round with no bust)` (see Z3), matching pukey's `25·p_clear + 6·p_nd`
  balance.
- Cost: one extra multiply-add per leaf. Gate margin stays as is; the leaf itself becomes
  risk-aware.
- Decision rule: on 32 seeds, choose the largest λ that keeps clears within noise of the
  current agent and raises zero-death; confirm on 64 seeds both columns, then 256.

**Z3. Add an exact "clean round" table `W_clean` (cheap and exact).** Cost: small code, same
DP size as `W`. Gain: zero-death signal with no neural model.
- `W` (`src/value.rs`) is the exact no-card probability to win the round from the next turn.
  Add `W_clean(p_max, f_max, p, f)`: the exact probability to win the round from the next
  turn with **zero busts**. It uses the same backward DP, with two changes: a solo-bust
  outcome is 0 instead of the retry/other branch, and the double-bust draw rematch uses
  `W_clean(0, 0)` as the fixed point. The table is the same size as `W` (~31–204 KB per
  `(p_max, f_max)`), cached the same way in `ContinuationCache`.
- At a leaf, use `P_eff = (1 - α) * P_win + α * P_clean`, or a value form
  `bust + span * ((1-α) P_win + α P_clean)`. Both are exact for the no-card continuation.
  Sweep α = 0.1, 0.2, 0.3, 0.5 on 32 then 64 seeds.
- Limit: `W_clean` is cardless and has no active rules. It still directly separates "win the
  round" from "win without any bust", which is what the current leaf lacks.
- Cost: negligible per leaf. Compute the table once per `(p_max, f_max)`, like `W`.

**Z4. Expose bust probability per candidate and add a bust-risk gate.** Cost: small-to-medium
code. Gain: direct control of the clear/zero-death trade.
- `PickCandidate` and the root candidate tuple currently return only `ev`
  (`src/solver.rs`). The solver already computes `Outcomes` internally (`Outcomes { win_now,
  bust, draw, cont }`). Add `bust: f64` (and `win_now`) to both candidate types, aggregated
  over the belief worlds.
- In `choose_pick` / `choose_trick`, override the actor only if the solver's action is
  better by the margin **and** its bust probability is not higher than the actor's by more
  than a small threshold ε (for example 0.01–0.02). Sweep ε. This keeps the clear-rate gains
  that come from safe lines and rejects "win more often but bust more often" lines.
- Combine with Z2: Z2 prices risk inside the solver; Z4 adds a hard guard at the gate.
- Decision rule: on 32 seeds check overrides/episode and the delta distribution first, then
  64-seed paired eval, then 256.

**Z5. Fix the value model's life gradient (or add a `p_nd` head).** Cost: medium (data +
training). Gain: makes every leaf and the gate price lives correctly.
- The current `ValueNet` is a single P(clear) MLP with `lp_frac`, `max_lp_frac` and
  `lp_zero_flag` features (`src/value_model.rs`). It did not learn a sensible life cost: the
  probe shows the LP 2 → 1 gradient is slightly positive.
- Two fixes:
  - Add `total_busts` (or `zero_death_so_far`) and `lp` as an explicit feature pair with
    interactions, and refit on more episodes with round-uniform sampling. Validate with the
    same LP 2 → 1 probe; do not accept a refit that keeps the inverted gradient.
  - Train a second head `p_nd` = P(clear with zero further busts), as pukey does. Then the
    leaf can use `25·p_clear + 6·p_nd` style weights instead of a single P(clear). The pukey
    ablation says `p_nd` stays informative in late rounds where `p_clear` saturates.
- Note: a `p_nd` head from our simulator is easy to label: run episodes to the end, set
  `p_nd = 1` only if the run clears with `total_busts == 0`, else 0. Use round-uniform
  sampling (see Section 3).
- Cost: data from the CPU simulator is the bottleneck (~30 CPU-s/episode). Fitting an MLP on
  the 4070 is fast. Do this only if Z1–Z4 do not recover enough zero-death.

**Z6. Keep a zero-death guardrail on every future acceptance.** Cost: none (process).
- Any change that claims a clear-rate gain must also report paired zero-death on both
  columns. Reject a candidate if clears are tied or worse and zero-death falls; reject a
  candidate if it "wins" only one column. This prevents another silent 9-point survival drop.

### 1.3 What "get it back without losing clears" looks like

- Target: zero-death back to ≥ 344/512 (the previous binary) first, then toward the actor's
  369/512, while clears stay ≥ 466/512 (parity).
- Most likely path: Z1 (recover the 48 from the #4 fixes) + Z2 or Z3 (recover the ~25 from
  the cards leaf) + Z4 as a gate. Z1 and Z2/Z3 are cheap and independent, so test them one
  at a time on paired seeds.
- Be honest: the local actor is better at zero-death than any solver override we have. If
  Z1–Z4 only recover to the previous binary, that is already a win against the current
  default (same clears, +48 zero-death, ~10 CPU-s/episode cheaper).

---

## 2. How pukey's search reaches 96.88% / 98.44%, and cheap near-exact alternatives

### 2.1 What the quoted numbers actually are

- 96.88% = 62/64 and 98.44% = 63/64 on 64 episodes. One episode is 1.56 points, so the
  binomial standard error is about ±2.1 points. Read them as "about 96–98%, noisy".
- Search adds about **4–7 points** over the policy on the same model: v8 policy 95.02% /
  94.10% → search 96.88% / 98.44%; v9-student policy 89.95% → search 96.88%. Search also
  raises zero-death: v9-student search 79.69% vs policy 68.60%; v8 search 78.13% vs policy
  72.71%. Search helps survival, not just clears.
- Our local hybrid is at 91.02% (current) / 91.60% (previous) over 512 paired episodes. The
  gap to ~96–98% is about 5–7 points.

### 2.2 What makes pukey's search strong (from `search.rs` and `training-recipe.md`)

1. **A full-state critic leaf.** Every leaf is a real `ChallengeState` (hand, rules, shop,
   coins, level, next board) scored by the 4-head critic: `v_rounds`, `v_round` (with
   0.99-per-turn discount), `p_clear`, `p_nd`. Utility:
   `5.0·v_round + 0.5·v_rounds + 25.0·p_clear + 6.0·p_nd − w_bust·bust`, with `w_bust = 100`
   on the last life and `2.0` otherwise. The `6.0·p_nd` term is direct zero-death pressure.
2. **Exact belief expansion.** The simulator's analytical belief over hidden drinks is
   branched exactly for SelectGlass, TrickPhase, BoardReroll, FamRuleSuggest; deferred
   Double-Fist/Bell rolls are branched at cheer resolution.
3. **Search over all phases, with a strong prior.** Trick tree is short (4 plies: root + 3),
   frontier capped at 48 per ply, inner actions limited to the actor's top-2 prior plus key
   actions, last ply closes with `EndTrickPhase`. BoardReroll is a 2-step DP over 4
   stratified boards; FamRuleSuggest tests top-6 rule changes; DiscardExcess enumerates ≤ 64
   kept multisets; SoulShop tests ≤ 8 purchase subsets with Pareto credit. Search does not
   replace the actor blindly: pukey's improvement rule is
   `argmax_a (U(a)/τ + log π_0(a))`, with τ = 2 for combat and 3 for macro. The actor prior
   is part of the decision, so small noisy utility gaps stay with the actor.
4. **Adaptive next-turn lookahead.** For dangerous states (`lp == 0`, pending Doping livers,
   player or Femme near bust, Doping in hand with high alcohol) SelectGlass also expands the
   next turn: stratified next boards plus one trick ply at turn t+1. This is a cheap
   hand-aware lookahead beyond the current turn.
5. **Leaf and actor caches.** `LeafCache` keys critic leaves by a 128-bit observation hash
   (cap 131,072) and actor outputs by observation+mask hash; misses are batched with
   `infer_batch_critic_seq`. This is what makes the critic leaf affordable inside search.
6. **Trained with PVI, not only supervised learning.** v9 teacher progress:
   82.81% → 85.16% → 89.65% → 90.23% over three PVI stages (16 iterations each), with
   round-uniform sampling, snapshot banks of crisis/early-round states and 9-tree CRN twins.
   Then stationary distillation into the 256-wide student matched clear rate and improved
   zero-death by +8.70 points and Track-B rescue by +11.13 points.

Why it reaches ~97%: exact beliefs + a strong hand-aware, zero-death-aware critic leaf +
prior-regularized search over combat and macro phases + adaptive turn-2 lookahead. Not
brute force: 4 trick plies with top-2 inner candidates is small.

### 2.3 Cheap exact and near-exact methods we can try

Ranked by expected gain per CPU cost. Keep the cost target: current `reflux` is ~36–37
CPU-s/episode, actor ~21–22. Pukey CPU search is >15 CPU-min/episode (about 25× the current
hybrid).

**S1. Make the critic leaf usable (cache + batch + cap), then compare it properly.**
- We already have `src/campaign/critic_leaf.rs` (pukey's 4-head critic on synthetic next-turn
  states, utility with `p_nd`, `w_bust` 100/2) and `REFLUX_LEAF=critic`.
- Today it costs 1.7–2.2 ms per forward and 12 forwards of setup per decision; episode wall
  133–173 s vs 15–20 s for `W`/`cards` (6–11×). On 32 seeds pick-scope it cleared 23–24/32
  vs 25 for `cards` and 26 for `W`. But the pick-override deltas were tiny (90% < 0.0024 of
  span), and it was never tested with caching/batching or at 64–256 seeds.
- Copy pukey's `LeafCache` pattern: hash the synthetic leaf observation (128-bit), cache
  values across turns of an episode, collect leaf misses during a solve and evaluate them in
  one batch. Add a per-decision node/time cap that falls back to the actor.
- The synthetic-state builder already matches the simulator on probe states (mean |ΔU| 0.235,
  `benchmarks/diag/critic_leaf_report.md`). Verify this again on leaf states before judging.
- Decision rule: if the critic leaf is still 3×+ slower than `cards` after caching, or does
  not raise zero-death at equal clears on 64 seeds per column, keep it off.

**S2. Use the exact turn solver deeper than pukey, with a zero-death-aware leaf.**
- Our solver is exact over the whole turn: every card order, belief world, Doping liver,
  Resetting Shot, Trick Tax, gauge, next-turn draw, hand limit and discard choice
  (`docs/SOLVER.md`). Pukey stops at 4 plies and prunes by the actor's prior. On states where
  the current turn's cards decide the outcome, our solver is strictly more exact.
- The missing piece was never depth; it is the **leaf** (`docs/IDEAS_PUKEY_STRATEGY_V2.md`).
  With Z2/Z3/S1 fixing the leaf's zero-death pricing, re-test pick-scope first (cheap, ~10
  CPU-s/episode extra), then trick-scope with pruning (S3).
- Do not turn on trick search again with a cardless or zero-death-blind leaf: the measured
  budget curve is a monotone loss (32 seeds: 25/32 at 0 ms → 27 at 2 s → 19 at 5 s → 6 at
  10 s → 3 at 30 s; 128 seeds at 2 s: 92/128 vs 114 at 0 ms).

**S3. Copy pukey's pruning only if trick search is close to breaking even.**
- Add symmetry dedup (`slot_signature` equivalent: collapse equal slot tokens before
  branching), root candidates limited to the actor's top-4 prior actions plus key actions
  (`EndTrickPhase`, `DoubleFist`, `Bell`, `Doping`, `PukeyKiss`, best slot per family,
  defensive cards when bust risk exists), inner top-2 plus key actions, frontier cap 48 per
  ply, last ply closes with `EndTrickPhase`. Add a per-decision cap and batch leaf critic.
- Cost: medium code. Gain: makes 4-ply trick search seconds per episode instead of minutes,
  and removes low-value roots. Do this only after the leaf is fixed; otherwise it speeds up a
  losing search.

**S4. Adaptive turn t+1 lookahead for dangerous states only.**
- Pukey's gate: `lp == 0`, pending Doping livers, player near bust, Femme near bust, or
  Doping in hand with high player alcohol. For those states, expand stratified next-turn
  boards and evaluate one trick ply (or our exact next-turn leaf) at t+1.
- Why cheap: only a minority of decisions trigger it. Why useful: our current solver prices
  the next-turn hand through the leaf, but it does not play cards on the next turn. On low
  LP and Doping states, the next turn's card play is where the run dies (training-recipe:
  ~98% of deaths are in R1–18).
- Cost: medium. Build on the existing turn input / leaf hand enumeration; a first version can
  score a fixed set of 4–8 stratified next boards with the current `W`/clean leaf and pick
  the better root action only when the margin is large.

**S5. Skip macro lookahead for now.**
- Our macro critic lookahead (`REFLUX_MACRO`) already tested all four phases on 64 seeds per
  column: board 115/128 vs base 116 (p = 1.0), fam 117/128 (p = 1.0), shop 111/128
  (p = 0.36), zero-death lower for all. Do not re-spend the next experiment budget there
  until the leaf and teacher are stronger. Pukey's macro value may depend on a stronger
  critic and on the actor prior being aligned; our actor is already a student of the same
  critic, so disagreements are small and noisy (mean ΔU 0.04–0.20).

**S6. Do not revive CRN rollouts (rejected) or the 15-CPU-minute CPU search path.**
- `REFLUX_ROLLOUT` at neartie 0.05 tied column 20000 (57 vs 57, zero-death +10, p = 0.031)
  and lost column 9200000 on clears (55 vs 59, p = 0.22) at ~5× cost per episode. It was
  rejected. A rollout gate may be worth revisiting only after a stronger actor makes the
  rollout policy better, not before.

**S7. Exact "no-card clean round" table `W_clean` (same idea as S2/Z3).**
- The only new exact computation that is nearly free. It adds zero-death information to
  leaves without a neural forward. This is the cheapest step toward pukey's `6·p_nd` term.

**S8. Optional later: use pukey's own GPU search offline as a teacher.**
- The RTX 4070 exists, but pukey's CUDA stack is Linux-oriented (`nvcc`, CUDA graphs, CBLAS
  bridge) and the repo has no Windows build of it here. Treat this as a high-cost fallback:
  if we could run pukey's search offline on a few hundred training seeds, it would give
  96–98% labels. Before that, the local teacher is our exact solver + fixed leaf.

### 2.4 Cost table (one CPU core per episode unless noted)

| Method | Cost per episode | Status |
|---|---:|---|
| Actor (`pukey-policy`) | 21–22 CPU-s | baseline |
| Current `reflux` (pick hybrid, #4 fixes) | 36–37 CPU-s | default, parity clears, zero-death 296 |
| Previous `reflux` (pick hybrid, before #4) | 26.5–26.7 CPU-s | zero-death 344 |
| `cards` leaf (default) vs `W` leaf | ~same as actor + solver | cheap |
| Critic leaf (`REFLUX_LEAF=critic`) | 133–173 s (6–11×) | needs cache/batch before judging |
| Exact trick search with `cards` leaf | +seconds per decision; 10 s budget still loses | off by default |
| Pukey CPU search | >15 CPU-min (~900+ CPU-s) | not reproduced here |
| Data generation for policy (1M rows) | ~30 CPU-s/episode, ~130 eps | ~5–7 min wall at 12–16 jobs |
| Training 1M rows, 1 epoch (RTX 4070) | ~55 s at batch 512 | measured in smoke |

---

## 3. Training targets and self-play fixes to make the policy win outright

### 3.1 What the current trainer does (and why it will not win yet)

From `docs/POLICY_TRAINING.md` and `tools/policy/train_policy.py`:

- **Teacher:** default `reflux` hybrid (cards leaf, margin 0.01, #4 fixes), which is at
  parity with the actor (466 vs 468 clears) and **worse on zero-death** (296 vs 369).
- **Target:** the teacher's chosen action (hard label), weighted cross-entropy; weight 1.0
  on rows where teacher == actor, `--override-weight` (default 2.0) on override rows.
- **Override rows:** 0.6–0.7% of rows (46 per episode). At weight 2.0 they get ~1.3% of the
  gradient. The smoke run moved holdout override accuracy from 0/14 to 2/14.
- **Anchor:** KL(base actor ‖ model) on the same rows, default 0.05.
- **Data:** teacher-played episodes; no round field in the shard format; train/holdout split
  by row.

Problems, in order of severity:

1. **The teacher is not above the actor.** Distillation cannot exceed the teacher by much.
   Worse, the teacher's override targets include the zero-death-losing overrides. Training on
   them can lower zero-death. A student that copies this teacher can only tie.
2. **Hard argmax targets throw away the search signal.** Pukey's target is a KL-regularized
   policy: `π*(a) ∝ π_0(a) · exp(U(a)/τ)`, with τ = 2 for combat, 3 for macro. The target
   distribution tells the student "this action is better by this much", not "all other
   actions are wrong". With only 46 override rows per episode, a hard-label loss barely moves
   the policy; a soft target moves probability mass smoothly and keeps symmetry.
3. **No zero-death term in the target or in acceptance.** Current acceptance checks only
   clears (and the base actor already has higher zero-death). If the student is trained on a
   teacher that trades zero-death for clears, the result will inherit that.
4. **No round/total_busts metadata and no round-uniform sampling.** Pukey's ablation says
   R19–R99 generates ~97% of steps, while ~98% of deaths happen in R1–18. Step-uniform
   training starves early rounds. The shard format (`obs.f16`, `mask.u64`, `act.u8`, `w.f32`)
   has no round, LP or busts field, so the trainer cannot stratify or oversample crisis
   states.
5. **Distribution shift.** Data comes from teacher-played episodes, then the student is
   evaluated on other seeds. Pukey uses DAgger/PVI with snapshot banks and crisis resets.
6. **Critic is frozen.** The critic leaf and zero-death metric depend on critic heads. Only
   actor tensors are trained.

### 3.2 Concrete fixes (ranked)

**T1. Fix the teacher first (from Section 1).** Cost: small–medium. Gain: makes all later
distillation meaningful.
- Do Z1–Z4 before generating real training data. A teacher with zero-death back near 344–369
  and clears at parity or slightly above is a safer label source than the current one.
- Do not raise `--override-weight` on the current teacher. That would amplify the
  zero-death-losing overrides.

**T2. Switch the target from hard action to pukey-style soft KL policy.** Cost: medium (gen +
trainer + loader). Gain: high.
- Extend the shard format (v2) to store per row: `round`, `lp`, `total_busts`, `phase` (for
  τ and stratification), and a target distribution over legal actions. Two ways to get the
  target:
  - Store the teacher's top-k actions and their utilities (`U(a)`), or full utilities from
    the solver's root candidates (`root_candidates` already lists every legal action with its
    EV; `pick_candidates` lists every pick). Convert to `π* ∝ π_0 · exp(U/τ)` with the base
    actor's log-probs `π_0` and τ = 2 combat / 3 macro.
  - For rows where teacher == actor, the target equals the actor's distribution (plain
    self-play), so only compute/store the target for override or high-ΔU rows; keep the rest
    as anchor rows with weight 1.
- Loss: weighted cross-entropy/KL to the target action distribution + anchor KL to the base
  actor (keep small, e.g. 0.02–0.05). This matches pukey's `best_act = argmax U/τ + log π_0`
  and `π*` target.
- Important: the utility `U` must be the zero-death-aware one (Section 1 leaf or pukey
  utility with `p_nd`). Otherwise the soft target still teaches zero-death loss.

**T3. Add round-uniform and crisis-weighted sampling.** Cost: low–medium. Gain: medium–high.
- Store `round`, `lp`, `total_busts`, `phase` per row in the shard.
- Sample minibatches round-uniform: equal mass per round bucket (for example 4 buckets:
  R1–9, 10–25, 26–55, 56–99). Up-weight rows with `lp == 0`, `total_busts == 0` boundary
  states, and early rounds. Pukey's recipe: round-uniform in both critic MC and actor
  distillation; 30% shop stratification in student distillation.
- Also oversample override rows (2–5×) or weight by `|ΔU|` instead of a flat 2–4 weight. A
  row where the solver's action is ahead by 0.2 span matters more than one ahead by 0.011.
- Cost: small change in `policy_gen` and `train_policy.py`; data volume grows the same.

**T4. Solve the teacher ceiling: use a stronger teacher for labels.** Cost: medium–high.
- Two options, in order:
  - **Local search teacher:** exact turn solver with the fixed zero-death-aware leaf (Z2/Z3,
    plus S1 critic leaf if usable, plus S4 t+1 lookahead for dangerous states). Target: beat
    the actor by ≥ 2–3 clear points on 256 paired seeds before distilling. At parity, do not
    distill yet.
  - **Pukey search teacher (offline):** only if a GPU/CPU build of pukey's search becomes
    practical on this machine; quoted 96–98% labels would be the strongest teacher.
- Do not try to train a full policy from scratch with PPO on the 4070 to chase v8's policy.
  That is a reproduction project, not a pass. Use pukey's released critic and our solver.

**T5. Refit the critic (multi-head) so the leaf and zero-death target improve.** Cost:
medium–high. Gain: medium.
- Pukey's PVI refits the critic before each actor update on round-balanced Monte Carlo
  targets. We can do the same with scalar labels from our fast simulator, no critic forward
  needed for labels: for each sampled state run K episodes to the end (greedy actor +
  epsilon noise, round-uniform starts) and compute:
  - `v_round`: 1 if the current round is won, with 0.99^turns discount (or 0/1 for a simpler
    start);
  - `v_rounds` / `p_clear`: 1 if the run clears;
  - `p_nd`: 1 if the run clears with `total_busts == 0`.
- Train either a new small multi-head MLP on the 398-dim observation or a feature MLP on the
  72-feature `ValueNet` input plus `W`/cards features. The 4070 fits this easily; the CPU
  simulator is the cost.
- `tools/policy/pukey_io.py` already reads and saves critic tensors, so a refit of the
  existing critic path is possible later, but training a new small value/critic model with
  our own targets is simpler and does not need LibTorch.
- Use the `p_nd` head in both the leaf (Section 1) and the teacher's soft target (T2). This
  is the direct analogue of pukey's `6·p_nd` term that is missing from our current default
  agent.

**T6. PVI / self-play loop after the first real win.** Cost: high (CPU data + eval loops).
Gain: medium–high, this is how pukey's teacher climbed 82.81 → 90.23.
- If the first distilled checkpoint beats the base actor on both columns and does not lose
  zero-death (64-screen then 256-promote), iterate:
  1. Generate new shards with the **new actor** as the rollout policy and the fixed
     zero-death-aware teacher as the labeler (DAgger: labels come from the teacher, states
     come from the student).
  2. Add a snapshot bank of reachable crisis states: low LP, early rounds (R1–9), milestone
     rounds, pre-bust states, shop states (like pukey's `RecentCrisis` +
     `MilestoneRewind`). Our simulator can save full `ChallengeState` clones; the generator
     can replay from them with slight noise.
  3. Keep the 4070 trainer and the paired eval protocol unchanged; one change per screen;
     reject any checkpoint that loses either column on clears or drops zero-death.
- Keep the number of rounds modest (2–3) until the pipeline shows gains; each round costs
  ~1–2 CPU-hours of data generation for ~2M–5M rows at 12–16 jobs (about 1–1.5 h wall).

**T7. Training data scale and seeds.** Cost: mostly wall time. Gain: medium.
- Use training seeds outside the two eval columns (for example `30000:130` for smoke,
  `40000:1000`+ for real runs); keep `20000..20255` and `9200000..9200255` held out.
- First real run: 2–5M rows (≈260–650 episodes at 7,700 rows/episode), 2–3 epochs, lr 1e-4
  (second line 3e-4), batch 512–2048, anchor KL 0.02–0.05. Disk: ~0.8 GB per 1M rows.
- If `--override-weight` / soft-target rows are still too few, target the rare rows: collect
  extra episodes that start near crisis states (snapshot bank) rather than only increasing
  uniform episode count.

### 3.3 What a winning policy would look like

- **Clear:** beats the base actor on both held-out columns on 256 paired seeds (rule already
  in `docs/POLICY_TRAINING.md` §4), then is compared against the best hybrid.
- **Zero-death:** not lower than the actor on either column (paired), ideally higher.
- **Cost:** the trained student is the same 256-wide actor, so eval cost is ~21–22 CPU-s/ep
  (plus whichever leaf the hybrid uses). No new inference cost.
- **Honest ceiling:** a student of a parity teacher will tie. To *win outright* the teacher
  must first be clearly better (Section 1 + S2/S4 + T2/T3/T5), then the student can match it
  and gain from zero-death/consistency like pukey's student did (+8.70 zero-death, +11.13
  Track-B rescue at equal clear rate).

---

## 4. Ranked master list

| Rank | Idea | Type | Expected gain | Cost | Why / decision rule |
|---:|---|---|---|---|---|
| 1 | Z1: actor fallback (or only `lp == 0`) for `belief.overridden` states; keep Reset Shot law fix | zero-death | High (up to +48 zero-death) | Small | Clears gained nothing from these overrides (p = 0.51); previous binary had 344 zero-death. 64-seed screen both columns. |
| 2 | Z2 + Z3: life penalty λ in leaf and exact `W_clean` blend | zero-death | Medium–high (up to +25) | Small | Root cause: leaf ignores non-fatal busts; ValueNet life gradient is inverted. Sweep λ/α on 32 then 64 seeds. |
| 3 | Z4: bust probability per candidate + risk gate | zero-death + clears | Medium | Small–medium | Reject "win more but bust more" overrides. Needs solver to expose `bust` in candidates. |
| 4 | T2 + T3: soft KL targets (`π_0 exp(U/τ)`) + round-uniform/crisis sampling | policy | High | Medium | Current hard-label, step-uniform training on a parity teacher cannot move the metric. |
| 5 | T1 + T4: build a teacher clearly above the actor (fixed leaf + exact solver, t+1 lookahead) before distilling | policy | High | Medium | Student cannot exceed teacher; current teacher is at parity and loses zero-death. |
| 6 | S1: leaf cache + batched critic leaf evaluation, then re-test critic leaf | search/leaf | Medium | Medium | Critic leaf has `p_nd` and real states but is 6–11× slower; never tested with caching/batching. |
| 7 | S3: pukey-style pruning/symmetry/caps if trick search is near break-even | search | Low–medium | Medium | Only after leaf fix; current trick search loses at every budget. |
| 8 | S4: adaptive t+1 lookahead on dangerous states (`lp==0`, Doping, near-bust) | search | Medium | Medium | Deaths concentrate in R1–18; pukey gates it and gains from it. |
| 9 | T5: multi-head critic/value refit (`p_clear`, `p_nd`, `v_round`) | value/leaf | Medium | Medium–high | Fixes life gradient and gives pukey-style `p_nd` weight. |
| 10 | T6: PVI/DAgger loop with snapshot bank of crisis states | policy | Medium–high | High | Only after a checkpoint wins; this is how pukey's teacher climbed. |
| 11 | S5 macro lookahead, S6 CRN rollouts | search | Low (tied/lost) | — | Already tested; do not repeat now. |
| 12 | S8: pukey GPU search as offline teacher | policy | Very high | Very high | No Windows CUDA build here; fallback only. |

---

## 5. Exact next experiments for the solver (after the night run)

All evals: paired by seed, base = the current default binary on the same seeds, report clears,
zero-death, mean LP, mean round, decisions/ep and wall s. Screen on 64 seeds per column
(`20000:64`, `9200000:64`); promote only to 256 per column (`--n 256`). One change per screen.
Every change needs small code; env knob names below are proposals.

**E1 — Overridden-state fallback (Z1). Do this first.**
- Add `REFLUX_OVERRIDDEN` = `solve` (current default), `actor`, `lastlp`.
- Runs (64 seeds per column): default vs `actor`, and if `actor` helps, then `lastlp`.
- Keep the Resetting Shot law fix in all arms.
- Promote to 256 if clears are not worse on both columns and zero-death rises.
- Expected cost: minutes of CPU per 64-seed column at 15 jobs.

**E2 — Life penalty in the leaf (Z2).**
- Add `REFLUX_LIFE_PENALTY` (λ, default 0.0): for `lp > 0`, `bust_adj = bust_value − λ * span`
  in `round_leaf_value` and the `Bust` leaf; `lp == 0` stays 0.0. Make sure `span` is
  computed before the adjustment and the clamp stays valid.
- 32-seed sweep on column 20000: λ = 0, 0.01, 0.02, 0.05, 0.1 (cards leaf, margin 0.01).
- Take the best λ that raises zero-death with clears within ±1 of base; confirm on 64 seeds
  both columns; promote to 256.
- Combine with E1 only after each is measured alone.

**E3 — Exact clean-round table blend (Z3).**
- Implement `W_clean(p_max, f_max, p, f)` in `src/value.rs` next to `W`: same DP, solo-bust
  outcome 0, draw rematch fixed point `W_clean(0,0)`. Cache in `ContinuationCache`.
- Add `REFLUX_CLEAN_BLEND` (α, default 0.0): `P_eff = (1−α)·P_win + α·P_clean` in
  `round_leaf_value` (P_clean from `hand_values` path? no: use `W_clean` as the base and keep
  cards correction on `P_win`; start without cards on P_clean).
- Sweep α = 0, 0.1, 0.2, 0.3, 0.5 on 32 seeds, then 64 seeds both columns.
- Unit check against a no-card simulator rollout on a few states (same style as
  `tests/turn_validate.rs`).

**E4 — Bust-risk gate (Z4).**
- Add `bust: f64` to `PickCandidate` and to root candidates (`Outcomes` is already computed
  internally; aggregate over worlds and over the solver's follow-up picks).
- Add `REFLUX_BUST_EPS` (default off): override only if `bust_solver <= bust_actor + eps`
  (and the existing margin holds). Sweep eps = 0.005, 0.01, 0.02.
- First run `REFLUX_DEBUG=1` on a few seeds and report override counts and bust-delta
  distribution; then 64 seeds both columns.

**E5 — Critic leaf speed and re-test (S1).**
- Add an episode-level `LeafCache` keyed by a 128-bit hash of the synthetic leaf observation;
  batch misses at the root (one `infer_batch_critic_seq` call per solve) when the solver's
  leaf calls can be collected; keep the per-decision node cap.
- Compare `REFLUX_LEAF=critic` with margin 0.001 and 0.01 on 64 seeds per column against the
  best pick-scope agent from E1–E4. Report wall s/episode. Drop the critic leaf if it is
  still > 3× slower or does not raise zero-death at equal clears.

**E6 — Trick search only after the leaf is fixed (S2/S3).**
- With the E1–E4 winner, add pukey-style root/frontier pruning and symmetry dedup, per-decision
  cap, then sweep `REFLUX_BUDGET_MS` = 0, 2000, 5000 on 32 seeds of column 20000.
- Promote only if a positive budget beats budget 0 on both columns (64 seeds), then 256. If
  not, keep the budget at 0 and record the negative result.

**E7 — Adaptive t+1 lookahead (S4).**
- After E1–E4, add the pukey danger gate (`lp == 0`, pending Doping livers, player/Femme near
  bust, Doping in hand at high alcohol) and one-ply next-turn evaluation on 4–8 stratified
  next boards using the current leaf. Measure trigger rate and cost per episode first.
- 64 seeds both columns against the E1–E4 winner.

**E8 — Policy data v2 and soft targets (T2/T3).**
- Extend the shard writer to record `round`, `lp`, `total_busts`, `phase` and (for rows with
  teacher != actor or large ΔU) the teacher's action utilities or the `π*` target over legal
  actions (`π_0` from the base actor, τ = 2 combat / 3 macro).
- Use the E1–E4 teacher (zero-death-aware, no zero-death-losing overrides) as the labeler.
- Generate 2–5M rows on held-out seeds (`30000:...`/`40000:...`), round-uniform sampling,
  override rows oversampled or weighted by ΔU, anchor KL 0.02–0.05, 2–3 epochs.
- Screen 64 seeds per column with `eval_harness.py` against `pukey-policy`; require a paired
  win on clears on both columns **and** zero-death not lower; then 256 per column; then
  compare against the best hybrid.

**E9 — PVI iteration and critic refit (T5/T6).**
- Only if E8 wins. Generate fresh shards with the new actor as the rollout policy and the
  teacher as the labeler; add a snapshot bank of crisis states (low LP, R1–9, pre-bust).
- In parallel, generate Monte Carlo labels for a multi-head value/critic model (`p_clear`,
  `p_nd`, `v_round`) on round-uniform states; refit and feed `p_nd` into the leaf and the
  soft target. Run 2–3 PVI rounds with the same screen → promote rule.

**Do not do next:**
- Do not raise override weight on the current zero-death-blind teacher.
- Do not rerun macro lookahead or CRN rollouts without a new leaf/actor.
- Do not accept any checkpoint or default change on clears alone; check zero-death too.
- Do not claim a win from 64 seeds; one episode is 1.56 points.

---

## Top 3 ideas

1. **Recover zero-death by removing the zero-death-blind overrides and pricing risk in the
   leaf.** The #4 overridden-state overrides cost 48 zero-death episodes over 512 for no
   clear gain (p = 0.51). An actor fallback for `belief.overridden` (or only at `lp == 0`)
   should recover most of that, and an explicit life penalty or exact clean-round table
   (`W_clean`) should recover the remaining cards-leaf loss. The clear rate is at parity, so
   this costs no clears if the paired evals confirm it.
2. **Pukey's 96.88% / 98.44% comes from a real-state 4-head critic leaf with `p_nd`, exact
   beliefs, prior-regularized search over all phases, and adaptive turn-2 lookahead — not
   brute force.** The cheap things to copy are the leaf's zero-death utility (with caching
   and batching so the critic leaf is affordable), `p_nd` in the value model, and t+1
   lookahead only on dangerous states. Our exact full-turn solver is already deeper than
   pukey's 4-ply tree; it only needs a correct leaf.
3. **The policy trainer cannot win with the current targets.** It clones a parity teacher
   with hard labels, 0.7% override rows and step-uniform data, and the teacher itself loses
   zero-death. Fix the teacher first, then use pukey-style soft KL targets
   (`π* ∝ π_0 · exp(U/τ)`), round-uniform/crisis sampling, a `p_nd`-aware critic/value refit,
   and a PVI/DAgger loop only after a checkpoint wins.

## What I wrote

- Created `docs/IDEAS_PUKEY_STRATEGY_V3.md` with:
  - Section 1: the zero-death drop (296 current vs 344 previous vs 369 actor over 512),
    the root cause (leaf `bust + span·P(win)` ignores non-fatal busts because ValueNet's
    life gradient is inverted; #4 fixes added overridden-state overrides: 299 trick + 178
    pick decisions on seed 20000), and six ranked recovery ideas (Z1–Z6) with costs and
    decision rules.
  - Section 2: what pukey's quoted 96.88% / 98.44% mean (62–63 of 64 episodes, +4–7 points
    over policy, higher zero-death), the search mechanics read from `search.rs` and
    `training-recipe.md`, eight cheap exact/near-exact methods (S1–S8), and a cost table.
  - Section 3: why the policy trainer will not win yet (parity teacher, hard labels, 0.7%
    overrides, no zero-death term, step-uniform sampling, frozen critic) and seven fixes
    (T1–T7) with a concrete definition of a winning policy.
  - Section 4: ranked master list of 12 ideas with cost and expected gain.
  - Section 5: nine exact next experiments (E1–E9) for the solver chat after the night run,
    with proposed knobs, sweeps and paired-eval decision rules, plus a do-not list.
  - Top 3 ideas above.
- No source files were edited. No builds, benchmarks, tests, data generation or GPU/CPU
  jobs were run.

## Zero-death gap, 2026-12-24

Measured on the four paired 256-seed ranges (20000, 9200000, 50000, 12300000; 1024 seeds):
the shipped default (`reflux`, v9 actor, rollouts off) has 950 clears / 681 zero-death and
`pukey-policy` (v9 actor) has 940 / 720. Raw files: `benchmarks/raw/reflux3-*-256.json`,
`benchmarks/raw/pukey-policy-*-256.json`.

Seed sets from the raw JSONs:

| Set | Seeds | Busts |
|---|---:|---:|
| pukey zero-death, default not (the gap) | 175 | 196 (173 in cleared runs + 23 in lost runs) |
| default zero-death, pukey not (the reverse) | 136 | (pukey: 163) |
| gap seeds that still cleared, with >= 1 bust | 158 | 1 bust: 145, 2: 11, 3: 2 |
| gap seeds where the default **lost the run** | 17 | 1 bust: 11, 2: 6 |

- The default loses fewer runs than pukey (74 lost runs vs 84) and clears more (950 vs 940).
  More of its cleared runs have a bust: 269 vs 220. Most of the zero-death gap is "one bust
  on the way to a clear" (158 seeds), not a lost run (17 seeds).
- All 175 gap seeds were rerun with `REFLUX_DEBUG=1` (`tools/policy/runs/zdgap/`, parse script
  `parse.py`, results `busts.json`); the reruns match the raw JSON episode for episode. The
  debug log records every `SelectGlass` pick (round, turn, mode, player/fam alcohol, `lp`,
  solver slot and EV, actor slot, `dp`, `override`). It does not record card plays. In the
  pick-only `reflux` agent card plays and shop/macro decisions are the actor's; the solver
  only overrides picks. So "solver" below means the last pick of the fatal round was a solver
  override, and "actor" means the actor's slot was played (solver agreed or did not beat the
  margin). The bust itself follows that pick, in the actor's card play.

### The 17 lost runs (pukey zero-death, default busts out)

Grouped by round, life count (`lp` at the last pick; `lp == 0` is the last life), and cause:

| Group | Seeds | Notes |
|---|---:|---|
| Fatal round 2 / 3 / 4 | 4 / 1 / 2 | all `lp = 0`, `max_lp = 0` or 1 |
| Fatal round 9 | 6 | all `lp = 0` at the bust |
| Fatal round 11 / 12 | 1 / 1 | `lp = 0` at the bust, 2 busts each (round replayed once) |
| Fatal round 81 / 98 | 1 / 1 | `lp = 3`: bust takes `lp` to 2, then the run ends in the Lose shop (trip death); 41 and 42 solver overrides in the run |
| `lp = 0` at the last pick | 13 | a bust ends the run at once |
| `lp = 1` at the last pick | 1 | 9200145: bust to `lp = 0`, then trip death in the Lose shop |
| `lp = 3` at the last pick | 2 | 20074, 9200236 (see above) |
| no pick in the fatal round | 1 | 9200108, round 2: actor card play only |
| last pick = actor's slot | 15 | `dp = 0.0000` on all 15: the solver agreed with the actor |
| last pick = solver override | 1 | 9200032: round 11, Bell pick, `p = 22/26`, `f = 26/37`, `dp = 0.133`, `lp = 0` |
| no pick (actor only) | 1 | 9200108 |
| shop / macro phase | 0 | the solver takes no decision there (`REFLUX_MACRO` off) and a bust cannot happen there; all 17 losses are combat busts |
| pick mode: Normal / Bell | 14 / 2 | no Double-Fist bust |
| solver EV at the fatal pick | 2 seeds < 0.05 (0.00, 0.02); 7 seeds 0.10-0.40; 5 seeds 0.47-0.61; 2 seeds 0.87-0.88 | |
| solver overrides in the whole run | 15 seeds: 1-6 (`[1,1,1,1,1,1,2,2,2,2,3,3,5,6,6]`); 2 seeds: 41 and 42 | |

Reading: the zero-death gap in lost runs is an early-game, last-life problem. 13 of 17 die on
a bust with `lp = 0` in rounds 2-12, before level-ups give the player a second life. At the
fatal pick the solver usually has nothing to add: `dp = 0.0000` (it agrees with the actor) and
its own EV is already low (<= 0.40 on 9 of 16 picks, 0.00-0.02 on two). The solver took only
1-6 overrides in 15 of the 17 runs, so a single early override is enough to move the run off
the actor's zero-bust path, but the fatal decision is the actor's.

### Three examples

- **20060** (lost round 9, `lp = 0/0`, 1 bust, 189 decisions). Round 2: the solver overrode the
  actor three times with small edges (`dp = 0.012, 0.011, 0.087`, slots 1 -> 0, 1 -> 0, 0 -> 1).
  Round 9: every pick was the actor's (`dp = 0.0000`). Last pick: Normal, `p = 5/10`, `f = 9/34`,
  solver EV 0.02026 for both slots (`solver=[0]`, actor slot 1). The round busted: the player
  was at 5 of 10 alcohol with no life left, and the actor's card play after the pick crossed
  the max. Pukey on this seed is zero-death. In plain words: three tiny early overrides put
  the run on a worse line; nine rounds later the solver itself rates the round as a 2% win and
  agrees with the actor, and the actor's line busts.
- **9200032** (lost round 11, `lp = 0/1`, 2 busts, 464 decisions). The one fatal pick that was a
  solver override: round 11, turn 7, Bell pick, `p = 22/26`, `f = 26/37`, `lp = 0`, the solver's
  slot beat the actor's by `dp = 0.133` (EV 0.13452) -> bust. The first bust came in the same
  round's earlier pass (`lp 1 -> 0`), so the run replayed round 11 with no life left. In plain
  words: on the last life the solver took a pick that its own model rated a 13% win chance and
  it busted.
- **20074** (lost round 98, `lp = 2/3`, 1 bust, 41 overrides). A long run that reached round
  98: last pick Bell, `p = 52/55`, `f = 323/357`, actor's slot (`dp = 0.0000`, solver EV
  0.88247). The round busted (`lp 3 -> 2`, the run's only bust), and the run then ended in the
  Lose shop (trip death) -> 98 rounds, not cleared. Plain words: the solver overrode 41 times
  on the way; at round 98, with the fam at 323/357 and the player at 52/55, the actor's Bell
  pick led to the first bust of the run, and the Lose shop finished it. 9200236 is the same
  story in round 81 (42 overrides, `p = 54/66`, `f = 224/304`, EV 0.87).

### Top 3 fixes (ranked by expected gain)

1. **Make the round leaf price a bust properly (Z2 + Z3).** First sweep the existing knob
   `REFLUX_LIFE_PENALTY` (default 0.0, never swept on the standard build); then implement the
   exact clean-round table `W_clean` and blend `P_eff = (1 - alpha) * P_win + alpha * P_clean`
   (alpha = 0.1, 0.2, 0.3). Expected gain: largest. It attacks the 49-run excess of busted
   clears (269 vs 220) and gives the solver a reason to prefer the safer slot at the `lp = 0`
   picks where its EV is now equal to the actor's (0.00-0.40) and it just follows the actor.
   Cheap: one DP, no training; screen 32 then 64 seeds, standard build only.
2. **Last-life override gate (extends Z1 and Z4).** When `lp == 0`, override the actor only
   with a large solver edge (for example `dp >= 0.05` instead of 0.01), and never override to
   a slot with a higher bust chance than the actor's slot. Expected gain: medium-high. 13 of
   17 lost runs die on an `lp = 0` bust in rounds 2-12; 15 of 17 had only 1-6 overrides yet
   one small early override (20060 round 2, `dp = 0.012`) moves the run off the actor's
   zero-bust path; the 1 solver-override loss (9200032) would be blocked by this gate. Low
   risk to clears (the early overrides have tiny EV edges).
3. **Bust-probability gate at every pick (Z4).** Expose `bust` per pick candidate and reject
   an override whose pick has a higher bust probability than the actor's slot by more than
   epsilon (0.01-0.02). Expected gain: medium. It targets the remaining busted clears and the
   two late high-override runs (41 and 42 overrides). Needs small solver code (`Outcomes`
   already has the field).

Do not repeat: value model v3 with the `p_nd` head and `REFLUX_PND_WEIGHT` (tested, no gain),
rollout gate presets (tested), `REFLUX_OVERRIDDEN=actor` (already the default since #6).

Reproduce: `py -3 tools/policy/runs/zdgap/parse.py` after the reruns (`run_one.sh`, `xargs -P
14`); debug logs in `tools/policy/runs/zdgap/e<seed>.{out,err}`.

### Result, 2026-12-24 late morning (seventh phase)

Promoted the exact cardless `W` leaf (`DEFAULT_LEAF = LeafKind::W`). Paired 256 on fresh ranges
70000 and 14000000 vs the shipped `cards`-leaf default: clears 469 -> 472 (11 / 14, p = 0.69),
zero-death 344 -> 371 (57 / 84, p = 0.028); both columns gain clears (+2, +1) and zero-death
(+13, +14). Against `pukey-policy` on the same fresh 512 seeds: clears 472 vs 469, zero-death
371 vs 366. The sweep of `REFLUX_LIFE_PENALTY` (0.02-0.2), the `W_clean` blend alpha (0.1-0.7),
`REFLUX_LASTLP_MARGIN` 0.05 and `REFLUX_BUST_EPS` 0.01/0.02 on fresh 64-seed screens found no
winner; `W_clean == W` exactly, and the bust gate is a no-op (pick candidates have zero bust
delta). Details and tables: `docs/BENCHMARKS.md`, seventh phase.

## Single-bust clears: where the 49-run gap comes from, 2026-12-24 (evening)

Status: read-only analysis. No solver source or `ui/` file was edited. No build, benchmark, test,
generator or GPU/CPU job was run. Only local JSON/debug logs were parsed, plus two small files
written under `tools/policy/runs/zdgap/` (`analyze_kept.py`, `kept_busts.json`). The solver chat
is already running the top fix from the previous section (leaf bust penalty, `W_clean` blend,
`REFLUX_LASTLP_MARGIN`, `REFLUX_BUST_EPS`), so none of that is repeated here.

Number check on the four paired 256-seed raw files (1024 seeds): `reflux3` clears 950, zero-death
681; `pukey-policy` clears 940, zero-death 720. So reflux has 269 cleared runs with >= 1 bust
against 220 for pukey (49-run excess). The "clean" clears (zero busts) are 681 vs 720; the 220
vs 269 numbers are the *busted* clears, not the clean ones. The 175 gap seeds (pukey zero-death,
reflux not) are 158 cleared runs (145 with 1 bust, 11 with 2, 2 with 3) and 17 lost runs.

Method: for the 158 kept gap seeds, read `tools/policy/runs/zdgap/e<seed>.err` (one `DBG PICK`
line per `SelectGlass` pick: round, turn, mode, player/Fam alcohol and max, `lp`, active rules,
hand sum, solver slot and EV, actor slot and EV, `span`, `dp`, `override`). Locate the bust round
by the first player-life drop (`lp` falls between two picks of the same round; `lp` never rises
inside a round). This finds one clean drop in 143 of the 145 one-bust seeds (2 seeds masked by a
level-up). All numbers below are over those 143 seeds unless stated. Reproduce:
`py -3 tools/policy/runs/zdgap/analyze_kept.py` and `kept_busts.json`.

### 1. Where the 143 single busts happen

- **Round buckets:** R1-18: 60 (R9: 26, R11: 9, R8: 8, R10: 7, R6/5/12: 1 each), R19-26: 0,
  R27-55: 13, R56-80: 15, R81-99: 55 (R99: 11, R97: 6, R90: 6, rest 1-5).
- **Life before the bust:** `lp = 1`: 52 (all in R5-11; R9 has 26), `lp = 2`: 8, `lp = 3`: 83
  (all R27-99). **None is at `lp = 0`.** These are non-fatal busts by construction.
- **Who picked at the fatal spot:** actor slot 140/143, solver override 3/143. The 3 solver
  overrides are seed 20182 R91 (`dp = 0.0131`), 12300171 R80 (`dp = 0.1461`), 12300181 R87
  (`dp = 0.3544`); all three are Normal picks with solver EV 0.90-0.92.
- **Solver agreement at the fatal pick:** `dp = 0.0000` on 138/143. On 60/143 the solver's top
  slot differs from the actor's slot but the EV is an exact tie. Only 5/143 have `dp > 0`
  (0.0006, 0.0062, 0.0131, 0.1461, 0.3544).
- **State at the fatal pick:** player within 6 of max (`p + 6 >= pmax`) on 94/143; player at
  >= 50% of max on 127/143; Femme at >= 50% of max on 107/143; Femme within 15 of max on 47/143;
  active Fam rules (rules > 0) on 87/143. Cards left in hand: 0 on 41, 1 on 43, 2+ on 59.
  Turn in round: `t <= 3` on 7, `t = 4-10` on 53, `t > 10` on 83 (R81-99: all 55 at `t > 10`).
- **Pick mode:** Normal 117, Bell 26 (18.2%), Pukey Kiss 0. In the same 143 runs, Bell picks
  are 7,570 of 98,017 picks (7.7%). **Bell picks are over-represented 2.4x at the fatal pick**
  (21 of the 26 Bell busts are at `lp = 3`, 4 at `lp = 1`, 1 at `lp = 2`).
- **Path history:** overrides before the fatal pick: median 23 per run (min 1, max 83), 3,478
  total. `dp` of those: <= 0.02: 700 (20%), 0.02-0.05: 1,051 (30%), 0.05-0.10: 890 (26%),
  > 0.10: 837 (24%). The fatal decision is the actor's; the divergence that put the run on the
  bust line came from earlier solver overrides and the actor's card play.

Reading: the 49-run excess is not a last-life problem (the 17 lost runs are). It is two
patterns: (a) an early cluster at R5-11 when `lp = 1`, with a sharp spike at the R9 milestone
(26 busts), where the solver EV at the fatal pick is already low (median 0.52 at R9); and (b)
a late cluster at R56-99 when `lp = 3`, where the solver rates the round at 0.93 median and
the actor's pick looks safe until the selected glass busts the player. Most fatal picks are late
turn (`t > 10`), high player alcohol (89% at >= 50% max), with 0-1 cards left in hand.

### 2. Pukey reference audit: what avoids a first bust that we did not port

Sources read: `vendor/pukey-engine/src/search.rs` (identical weights in
`reference/pukey-ai/v8-champion/crates/pukey-engine/src/search.rs`), `pukey-sim/src/state.rs`,
`training-recipe.md`, `docs/game-rules.md`.

- **No hidden clean-run scalar term exists in pukey.** The clean-run pressure is the critic head
  `p_nd` weighted `W_ND = 6.0`, plus `p_nd = 0` on every `BustLeaf` (`terminal_or_outcome_node`),
  plus `W_BUST_NONFATAL = 2.0` off the last life (`W_BUST_FATAL = 100` at `lp == 0`). The
  non-fatal `bust` term itself is small; the real price of a non-fatal bust is the drop in
  `6 * p_nd`. Both weights and the 4-head utility are already ported in
  `src/campaign/critic_leaf.rs`. Nothing is missing in the formula.
- **What we did not port is the adaptive turn `t+1` expansion on picks.** In pukey,
  `search_select_glass` calls `should_expand_second_turn(state)`: expand the next turn when
  `lp == 0`, pending Doping casts, `player_alcohol + 6 >= max`, `fam_alcohol + 15 >= max`, or
  Doping in hand at >= half max. Then `resolve_turn2_frontiers` runs one fast trick ply on
  stratified next-turn boards (`MAX_TURN2_TRICK_PLIES = 1`, frontier 24). Our pick leaf is a
  scalar `W + hand cards`; it never plays the next turn's cards. On the fatal picks, 94/143
  (66%) meet pukey's `player + 6 >= max` gate and 47/143 meet the Femme gate. This is the most
  direct missing piece from the reference for pick-scope play.
- **Pukey prices the bust with the critic at real states.** `advise_cached` evaluates the critic
  at the root and each `BustLeaf`/`RoundWinLeaf` is a real `ChallengeState` scored for
  `v_rounds`, `v_round`, `p_clear`, `p_nd`. Our default leaf takes `win_value` and `bust_value`
  from the 72-feature `ValueNet` P(clear), whose LP 2 -> 1 gradient is inverted (+0.008). The
  critic leaf (with `p_nd`) exists but was only tested as a *leaf* (6-11x slower), never to
  calibrate just the two root values of a pick.
- **Pukey regularizes every override by the actor prior:** `best_act = argmax_a (U(a)/tau +
  log pi_0(a))`, `tau = 2` for combat (`SelectGlass`, `TrickPhase`), `3` for macro. Our pick
  gate is a flat `dp > margin * span` with no actor-confidence term. In pukey's units
  (`W_CLEAR = 25`) a `tau = 2` gate means a probability edge of roughly `0.08 * log(pi_0(actor)
  / pi_0(best))`: about 0.032 span when the actor is 60/40 and 0.18 span when the actor is
  90/10. Our flat 0.01 overrides even when the actor is almost certain.
- **Bell and Change rules:** pukey has no separate Bell penalty; its search fully branches the
  Bell pick mode (already in our pick solver). Our simulator already models the `+1` free Change
  on turns with active Fam rules (`vendor/pukey-sim/src/state.rs` test line 5079, identical to
  the reference), so there is no Change-rule bug to fix. The real Bell signal is the 2.4x
  over-representation at fatal picks (Section 1).
- **Lives in the shop:** `data/souls.json` has 54 souls and none restores `LP`; lives come only
  from the level table (`src/data.rs::PLAYER_LEVELS`, max 3 lives at level 10). The only shop
  safety offers are alcohol-max up (Drunkard's Soul +6 next round, Virtue souls +5 passive),
  Intolerant Soul (+1 next free Change), and Golden/Silver Soul (+1 hand limit). So "shop item
  that restores a life" does not exist in the data.

### 3. What DP margin would flip the fatal picks, and what it costs

- **No DP margin flips the actor's fatal picks.** On 138/143 the actor's slot is the solver's
  EV-best (or an exact tie with `dp = 0.0000`); on 60 of those the solver's top slot is a
  different slot with the same EV. A margin only suppresses solver-initiated overrides, not
  actor picks the solver already agrees with. Raising the margin to 0.02 blocks 1 of the 3
  solver-caused fatal busts (20182, `dp = 0.0131`); 0.05 also blocks none of the remaining two
  (`dp = 0.1461`, `0.3544`). It would remove 700/3,478 (20%) of the pre-fatal overrides at 0.02
  and about 50% at 0.05, but that is trajectory effect only, not a fix at the fatal spot.
- **Cost in clears of a larger margin (existing 128-seed sweep, cards leaf):** actor 116
  clears; margin 0.01 (current) 117; margin 0.005 115; margin 0.001 114; margin 0.02 114. So
  0.02 costs about 3 clears per 128 seeds (-2.3 points) for at most 1 single-bust seed, and
  0.05 would cost more. A DP margin is the wrong tool here.
- **What would flip those picks:** a different objective at the same state, not a bigger EV
  margin: (a) the leaf bust/life price already in progress (Z2/Z3) makes a risky slot stop
  tying with a safe slot; (b) a bust-probability tie-break among equal-EV candidates; or
  (c) an actor-prior-regularized gate (new below) to reduce the path divergence.

### 4. New cheap ideas (not tried by the solver chat)

**N1. Near-bust turn `t+1` pick lookahead (pukey's `should_expand_second_turn` gate).**
- Trigger at a `SelectGlass` pick only when `lp == 0`, pending Doping, `p + 6 >= pmax`,
  `f + 15 >= fmax`, or Doping in hand at >= half max. On the 143 fatal picks this catches 66%
  (player) and 33% (Femme) of states; it is off on the rest.
- Value each pick candidate beyond the scalar leaf: after the pick (survive), evaluate one next
  turn with the actual drawn-hand distribution using the existing exact turn solver (one trick
  ply, capped nodes), or a cheaper first version: run the exact solver on the next-turn
  `BoardReroll` state on 4 stratified next boards and take the mean `W`/cards value. Compare
  the candidate values only inside the danger gate; keep the actor when the margin is small.
- Why it should help zero-death without clears: the fatal picks are late-turn, near-bust picks
  where `W + cards` gives a high value (0.93 median late) and does not see that the next
  turn's card play has no escape. Cost: gated minority of picks; add a `REFLUX_T1_GATE` env knob
  and node cap, fallback to actor on cap. Screen 32 then 64 seeds (fresh ranges 60000 and
  13000000).

**N2. Bell-of-Confusion guard.**
- Bell picks are 18.2% of fatal picks vs 7.7% of all picks in the same runs (2.4x), and 21/26
  are late `lp = 3` picks. First get the facts cheaply: add one debug line for trick-phase
  decisions (Bell played or not, hand, alcohol) or count Bell mode picks per run in the existing
  `DBG PICK` lines (already possible: 7,570 Bell picks in 143 runs = ~53 per run, but fatal
  share is 2.4x).
- Cheap exact override: when Bell is in hand and `p + 6 >= pmax` (or `p >= pmax / 2`), run the
  exact trick solver on the current turn only for the Bell-vs-best-card comparison (the solver
  already models `PickMode::Bell`, proc %, and the remaining card order) and override the Bell
  play only if another first action beats it by the margin. This is a narrow trick-search
  subset (danger + Bell), unlike the full trick search that lost on all states and unlike macro
  lookahead. Cost: small, triggers rarely; screen override counts first, then 64 seeds.
- Also test at the pick: when `mode == Bell`, require a larger margin for a solver pick
  override (or forbid solver override on Bell picks); the 3 solver-caused fatal picks were all
  Normal, so this part is only a small guard.

**N3. EV-tie bust tie-break using existing `PickCandidate.bust` (no solver change).**
- At an exact EV tie (`|dp| < eps`, e.g. eps = 0.002 or 0.005 of span) the solver currently
  follows the actor's slot. On 60/143 fatal picks the solver's top slot is a different slot at
  `dp = 0`. Change only `choose_pick`: among candidates whose EV is within `eps` of the best,
  choose the one with the lowest `bust` (the field already exists on `PickCandidate`; also
  `win_now`). This is not Z4 (Z4 rejects overrides where the solver disagrees and its bust is
  higher); this is a proactive safer tie-break.
- Caveat: a prior probe (`src/bin/bust_probe.rs`) found pick-candidate solo-bust deltas across
  overrides were below 0.01, and `REFLUX_BUST_EPS = 0.01/0.02` was bit-identical to base. So
  first print the candidate `bust` spread on the 143 fatal pick states; if the spread is 0,
  drop N3. Cost if it works: tiny; no extra solving.

**N4. Actor-prior ratio gate instead of a flat margin (pukey's KL-regularized decision).**
- Replace `dp > margin * span` with a per-decision threshold from the actor's own log-probs:
  get `/lp` from `net.infer_actor_one_tls` (the actor forward already runs for the greedy
  action; only the full vector is needed) and override only if `dEV/span > k *
  log(pi0(actor_slot) / pi0(best_slot))` (proposed `k = 0.08` to match pukey `tau = 2` at
  `W_CLEAR = 25`, or sweep `k = 0.04, 0.08, 0.12`). No override when the actor is confident and
  the edge is small.
- Why: 20% of pre-fatal overrides have `dp <= 0.02`, 50% `<= 0.05`; the solver currently
  overrides on a 0.012 edge even if the actor is 90% sure. It attacks the path divergence that
  leads to the busts without touching the fatal actor pick. Cost: one actor forward per pick
  (already done) plus policy-vector plumbing; 64-seed screen, report override count and clears
  and zero-death.

**N5. Do not spend budget on:** first-pick-of-round lookahead (only 7/143 fatal picks at
`t <= 3`; 83/143 are at `t > 10`), shop life restoration (no such soul in the data), the Change
rule (the sim is already correct and matches the reference), or a bigger DP margin (Section 3).
Macro lookahead and CRN rollouts remain tested/rejected.

### 5. Ranked top 3 for the next solver slot

1. **N1: pukey's near-bust `t+1` pick lookahead.** Largest coverage of the observed fatal
   states (66% player near-bust, 89% at >= 50% max, 83/143 at `t > 10`), copies a real reference
   mechanism that is not ported to pick scope, and only touches dangerous states so cost is small.
   Screen on 64 seeds (60000 / 13000000) against the current default, then 256.
2. **N4: actor-prior ratio gate (pukey-style `U/tau + log pi_0`).** Cheapest change, no solver
   work, directly reduces the 23 median pre-fatal overrides and their 20% small-edge share; check
   override count and paired clears + zero-death. It is a gate, not a new leaf, so it can run in
   parallel with the leaf work.
3. **N2: Bell-of-Confusion guard.** Strongest single-state signal (2.4x over-represented, 26
   fatal picks, 21 late at `lp = 3`), narrow exact trick comparison only on Bell + near-bust
   states. N3 (EV-tie bust tie-break) is a cheap 4th check if N2 is busy; drop it if candidate
   bust spreads are zero as the prior probe suggests.

Short summary: the 49-run excess of one-bust clears is mostly late-turn, near-bust actor picks
where the solver EV equals the actor's (138/143 at `dp = 0`), so no DP margin can flip them and
raising the margin to 0.02 costs ~3 clears per 128 seeds for at most 1 bust. Pukey's clean-run
term (`p_nd` weight 6, `W_BUST_NONFATAL` 2, `W_BUST_FATAL` 100) is already ported; what is not
ported for picks is its adaptive `t+1` expansion on near-bust states, its critic-valued bust
price at real states, and its actor-prior KL gate. Bell picks are 2.4x over-represented at the
fatal pick; the shop has no life-restoring soul and the Change rule already matches the
reference. Recommend N1, then N4, then N2.

### Result, 2026-12-24 afternoon (N1-N4 built and screened; N1 to paired 256; nothing promoted)

Built N1-N4 as default-off knobs: `REFLUX_T1_GATE` (N1, `T1Gate` in `src/campaign/rollout_gate.rs`:
at a single-slot `SelectGlass` pick in `danger_state`, compare solver slot vs actor slot by the
mean 4-head critic utility at the next-turn state over `REFLUX_T1_K`=4 CRN pairs, threshold
`REFLUX_T1_MIN`=0.0), `REFLUX_PRIOR_K` (N4, threshold `max(margin, k * log(pi0(actor)/pi0(best)))`,
`greedy_action_logprobs` in `src/campaign/pukey.rs`), `REFLUX_BELL_MARGIN` (N2, extra margin on
Bell-mode picks), `REFLUX_TIE_BUST` (N3, EV-tie lower-bust tie-break). Standard 64-seed screens
on fresh ranges 80000 and 15000000 against the shipped `W`-leaf default (112 clears / 92
zero-death):

| Arm | 80000 | 15000000 | Pooled clears (p) | Pooled zero-death (p) | Verdict |
|---|---:|---:|---|---|---|
| N1 `REFLUX_T1_GATE=1` | 61 / 54 | 59 / 49 | **120** (6 / 14, p = 0.115) | **103** (13 / 24, p = 0.099) | to 256 |
| N4 `REFLUX_PRIOR_K=0.08` | 55 / 42 | 58 / 46 | 113 (4 / 5, p = 1.000) | 88 (16 / 12, p = 0.572) | no |
| N2 `REFLUX_BELL_MARGIN=0.05` | 56 / 48 | 56 / 43 | 112 (0 / 0, p = 1.0) | 91 (4 / 3, p = 1.0) | no |
| N3 `REFLUX_TIE_BUST=0.005` | 57 / 47 | 56 / 45 | 113 (0 / 1, p = 1.0) | 92 (0 / 0, p = 1.0) | no |

N1 went to paired 256 on fresh ranges 90000 and 16000000 (base = `W`-leaf default, four
campaigns in parallel at `--jobs 4`, 12:57-13:31):

| Range | Clears: default / T1 | only default / only T1, p | Zero-death: default / T1 | only default / only T1, p |
|---|---:|---|---:|---|
| 90000:256 | 231 / **240** | 10 / 19, p = 0.136 | 181 / **197** | 35 / 51, p = 0.105 |
| 16000000:256 | **232** / 231 | 13 / 12, p = 1.000 | 178 / **184** | 41 / 47, p = 0.594 |
| fresh pooled, 512 | 463 / **471** | 23 / 31, p = 0.341 | 359 / **381** | 76 / 98, p = 0.111 |

N1 is the best research config on the fresh 512 seeds (clears +8, zero-death +22 pooled, both
n.s.; zero-death up on both columns, clears +9 on 90000 and -1 on 16000000) but it does not
win clears on both columns, so it was **not promoted** (`REFLUX_T1_GATE` stays default off).
Against `pukey-policy` on the same fresh 512 seeds (469 clears / 378 zero-death) T1 is 471 /
381 (clears p = 0.890, zero-death p = 0.881); the `W`-leaf default is 463 / 359 there.
N4 with k = 0.08 changed 58 of 64 seeds on 80000 and lost there; a smaller k (0.02-0.04) is
untested. N2 only changes Bell-mode overrides with dp between 0.01 and 0.05 and was flat. N3
fired on 1 seed of 128 (+1 clear), as expected from the zero solo-bust spread at pick
candidates. Next: a second fresh 256 pair for N1 (pooled 512 clears +8, zero-death +22 points
the same way) and/or `REFLUX_T1_MIN` tuning; N4 sweep at k = 0.02 / 0.04. Details:
`docs/BENCHMARKS.md`, seventh-phase section, research N tables.

#### Turn 2, 2026-12-24 afternoon: `REFLUX_T1_MIN` and N4 screens on fresh 250000 and 260000

Fresh 64-seed screens (base `W`-leaf default 250000 61/48 + 260000 59/48 = 120 / 96):
`REFLUX_T1_GATE=1` with `REFLUX_T1_MIN` 0.0 = 62/54 + 58/51 = 120 / 105 (clears p = 1.0, zd
p = 0.20); `T1_MIN` 0.5 = 59/40 + 62/50 = 121 / 90 (no); `T1_MIN` 0.75 = 61/42 + 62/49 = 123 /
91 (zd -6 on 250000; no); `T1_MIN` 1.0 = 62/42 + 62/49 = 124 / 91 (clears +1 and +3, but zd
-6 on 250000; no). No `T1_MIN` value wins clears on both columns without losing zero-death, so
`REFLUX_T1_MIN=0.0` is the N1 config for the 1024-seed test. N4 `REFLUX_PRIOR_K` 0.02 = 61/45
+ 58/42 = 119 / 87 (zd p = 0.035 worse) and 0.04 = 62/42 + 60/48 = 122 / 90 (zd -6 on 250000)
both fail again; N4 is dropped. N1 `T1_MIN=0.0` over all fresh 64-seed screens (256 seeds):
240 clears / 208 zero-death vs base 232 / 188.

#### Turn 2, 2026-12-24 afternoon: N1 1024-seed paired test - PROMOTED

Fresh unused ranges 210000:256, 220000:256, 230000:256, 240000:256, base = `W`-leaf default,
candidate = `REFLUX_T1_GATE=1` (`T1_MIN=0.0`), reference = pukey-policy (v9 actor):

| Range | Clears: default / N1 / pukey | N1 vs default (only def / only N1, p) | N1 vs pukey (only pukey / only N1, p) | Zero-death: default / N1 / pukey |
|---|---:|---|---|---:|
| 210000 | 237 / **243** / 231 | 11 / 17, p = 0.345 | 9 / 21, p = 0.043 | 183 / **186** / 179 |
| 220000 | 236 / **237** / 234 | 12 / 13, p = 1.000 | 12 / 15, p = 0.701 | 188 / **195** / 188 |
| 230000 | 225 / **240** / 232 | 12 / 27, p = 0.024 | 10 / 18, p = 0.185 | 172 / 184 / **189** |
| 240000 | 232 / **242** / 235 | 8 / 18, p = 0.076 | 6 / 13, p = 0.167 | 192 / **196** / 189 |
| pooled 1024 | 930 / **962** / 932 | 43 / 75, p = 0.0041 | 37 / 67, p = 0.0042 | 735 / **761** / 745 |

N1 wins clears on all four columns and zero-death on all four columns (pooled zero-death vs
default 164 / 190, p = 0.184; vs pukey 163 / 179, p = 0.417). `REFLUX_T1_GATE` default changed
0 -> 1 in `RefluxAgent::make()`; `REFLUX_T1_GATE=0` restores the old default. `REFLUX_T1_MIN`
0.5 / 0.75 / 1.0 lost zero-death on the fresh screens and stays unused. N4 is dropped. N1 across
all fresh seeds (screens 256 + 512 + 1024): clears 1673 vs 1625, zero-death 1350 vs 1282.
Details: `docs/BENCHMARKS.md`, eighth phase.

## Speed and the clear gap: two ways to beat pukey-policy, 2026-12-24 (night)

Status: read-only research. No solver source or `ui/` file was edited. No build, benchmark, test,
data generation or GPU/CPU job was run. Only local JSON files and debug logs were parsed, plus
code reading.

Files read: `src/campaign/reflux.rs`, `src/campaign/pukey.rs`, `src/campaign/rollout_gate.rs`,
`src/campaign/macro_leaf.rs`, `src/campaign/mod.rs`, `src/solver.rs`, `src/value.rs`,
`src/value_clean.rs`, `vendor/pukey-engine/src/search.rs`, `vendor/pukey-engine/src/cpu_infer.rs`,
`reference/pukey-ai/main/docs/game-rules.md`, `docs/BENCHMARKS.md`,
`benchmarks/diag/critic_leaf_report.md`.

Number check. Fresh 512 paired seeds (70000 and 14000000, 256 each):
`reflux5-{70000,14000000}-256.json` (shipped default, `W` leaf) clears 472 / zero-death 371;
`pukey-policy-{70000,14000000}-256.json` (v9 actor) clears 469 / zero-death 366. Old 1024
paired seeds (20000, 9200000, 50000, 12300000): `reflux5` clears 938 / zero-death 722; pukey
clears 940 / zero-death 720. Fresh discordant clears: pukey only 19, reflux only 22. Old
discordant clears: pukey only 40, reflux only 38. Over all 1536 paired seeds: reflux-only clears
60, pukey-only clears 59. This is a tie.

---

## 1. SPEED: where our time goes against `pukey-policy`

### 1.1 Measured breakdown

All numbers are from `episodes_detail` (`wall_ms`, `decisions`, `turns`) in the raw JSONs.

| Set | Agent | Wall s / episode | Decisions / episode | ms / decision | Turns / episode |
|---|---|---:|---:|---:|---:|
| Fresh 512 | `reflux5` (default) | 28.53 | 7,716 | 3.70 | 1,131 |
| Fresh 512 | `pukey-policy` | 24.92 | 7,394 | 3.37 | 1,080 |
| Old 1024 | `reflux5` (default) | 27.29 | 7,587 | 3.60 | 1,111 |
| Old 1024 | `pukey-policy` | 23.75 | 7,423 | 3.20 | 1,085 |

- `reflux5` is **1.14-1.15x slower per episode** than `pukey-policy` (+3.6 s fresh, +3.5 s old).
  Per decision it is 10-12% slower (3.70 vs 3.37 ms fresh).
- Split of the +3.61 s fresh gap:
  - **Longer episodes: about 1.1 s (~30%).** `reflux5` makes 322 more decisions per episode
    (7,716 vs 7,394) because it clears more runs and plays more turns. Cleared episodes average
    8,292 decisions vs 8,034 for pukey (+3.2%); lost episodes average 924 vs 413 decisions.
    At pukey's 3.37 ms/decision that is 322 x 3.37 ms = 1.09 s.
  - **Extra work per decision: about 2.5 s (~70%).** (3.70 - 3.37) ms x 7,716 = 2.52 s.
- In the shipped default (`Scope::Pick`, `REFLUX_MACRO` off, `REFLUX_ROLLOUT` off,
  `REFLUX_OVERRIDDEN=actor`) only `SelectGlass` decisions differ from `pukey-policy`. Trick,
  board reroll, discard, fam rule and soul shop call the same greedy actor with the same v9
  weights. So all extra cost is in the pick path.
- From the 175 `REFLUX_DEBUG` logs in `tools/policy/runs/zdgap/e*.err` (cards-leaf reruns, but the
  pick count does not depend on the leaf): **857 picks per episode**, 11.8% of decisions;
  150,045 picks and 8,763 overrides (5.8%, median 52 per run; these seeds are the zero-death gap
  set, so they over-represent override-heavy runs). Per pick the extra work is about
  2.5 s / 857 = **2.9 ms**.
- An actor forward pass costs **1.6 ms** (`benchmarks/diag/critic_leaf_report.md`, line 93-94).
- Two causes of the 2.9 ms/pick:
  1. **Duplicate actor forward at every non-overridden pick.** In `RefluxAgent::act`
     (`src/campaign/reflux.rs`), `choose_pick` calls `actor_action` (one forward via
     `greedy_action`). When `choose_pick` returns `None` (no override, >94% of picks), `act`
     then calls `fallback(&self.net)`, which calls `greedy_action` again: a second full forward,
     plus a second `write_obs` and `legal_action_mask`. About 807 picks x 1.6 ms = **1.3 s/ep**
     (~36% of the total gap, ~50% of the per-decision overhead). `choose_trick` has the same
     pattern, but trick search is off by default.
  2. **Exact pick solver and setup: about 1.2 s/ep.** `choose_pick` builds `TurnInput`
     (`build_turn_input`), builds `CampaignTurnValue` (two `ValueNet` predictions and
     `round_start_state`), and runs `solver::pick_candidates` over all legal pick candidates
     for every pick. Inside the leaf path, `round_leaf_value` calls `self.cont.w(...)`,
     `ContinuationCache::w` locks a `Mutex` and hashes `(p_max, f_max)` on every leaf
     (`src/value.rs`). `tkey`/`pkey` rebuild a `worlds_key` `Vec` on every lookup and use the
     default SipHash `HashMap` (`src/solver.rs`). Each `pick_candidate` calls `cheer_stats`
     (outcome buckets included) even though the default gate uses only EV.
- Shared costs: the actor forward and simulator dominate both agents (3.37 ms/decision for
  pukey-policy). Any engine speedup helps both agents in the same binary; it does not change the
  `reflux`/`pukey-policy` ratio.

### 1.2 Exact speedups, ordered by gain over effort

All items below keep the same picks (bit-identical decisions) unless noted.

**S1. Remove the duplicate actor forward at picks. Effort: tiny (~15 lines). Gain: ~1.3 s/ep.**
- In `act` (`src/campaign/reflux.rs`), make `choose_pick` return the actor action when it does
  not override (for example store `last_actor_action: usize` on `RefluxAgent`, or return an
  enum), and play that action instead of calling `fallback` again. Pass the `mask` already
  computed in `act` into `greedy_action` (or cache it) so it is not recomputed. Same for
  `choose_trick`.
- Exact same picks: the returned action is the same `actor_idx` that was already computed.
- Check: one paired episode on 2-4 seeds must match decisions, turns, busts and clears; wall_ms
  must drop.

**S2. Skip the pick solver when there is nothing to choose. Effort: tiny. Gain: small-medium,
measure first.**
- If the `SelectGlass` mask has only one legal slot, or every legal slot has the same
  `slot_signature` (same glass kind and special), return the actor's slot directly. Today
  `choose_pick` still builds `TurnInput` and solves all candidates, and the solver can only
  return `None` (a tie follows the actor). Exact same picks.
- First count one episode: how many of the 857 picks have one legal slot or duplicate glasses.
  Shelves are 3 random glasses, so duplicates are the only case; do not assume a big gain.

**S3. Deduplicate pick candidates by `slot_signature` in `src/solver.rs::pick_options`. Effort:
small. Gain: on duplicate-glass shelves only.**
- Evaluate one full-turn solve per distinct glass signature and copy `ev`/`bust`/`win_now` to
  equivalent slots (same approach as pukey's `slot_signature` dedup in `search.rs`). The EV
  ordering is identical; equal-EV ties still follow the actor. Exact same picks.

**S4. Remove the Mutex and HashMap from the hot leaf lookup. Effort: small. Gain: small, exact.**
- `CampaignTurnValue` calls `self.cont.w(p_max, f_max, ...)` for every Continue/Draw leaf, and
  `ContinuationCache::w` locks a `Mutex` and hashes a tuple each time. Hold the `Arc` tables for
  the root's `(p_max, f_max)` pairs inside `CampaignTurnValue` (or cache the last table), and
  reuse one `ContinuationCache` per episode or per process. Same values.

**S5. Solver cleanups. Effort: medium. Gain: ~0.2-0.5 s/ep (estimate).**
- Add an EV-only `pick_candidates_ev` path: `pick_candidate` currently calls `cheer_stats`
  (propagates the full `Outcomes` split over the belief tree); the default gate uses only EV
  (`REFLUX_BUST_EPS`, `REFLUX_TIE_BUST`, `REFLUX_PRIOR_K` are off). Keep the same summation order
  so EV is bit-identical.
- Use a fast hasher for `trick_memo`/`cheer_memo` instead of the default SipHash `HashMap`, and
  stop rebuilding `worlds_key` on every `tkey`/`pkey` (store the key once per `TState`, or hash
  the slice directly).
- `CampaignTurnValue::new` runs two `ValueNet` predictions and `round_start_state` per pick;
  cache `win_value`/`bust_value` by `(round, lp, coins)` across picks of the same round.

**S6. Do not recompute the legal mask three times. Effort: small. Gain: small per decision.**
- `run_episode` computes `legal_action_mask` every loop step (`src/campaign/mod.rs`), `act`
  computes it again, and `greedy_action` computes it a third time. Pass the mask from the runner
  into `act` (trait change) or cache it. This is shared with `pukey-policy` if done in the
  runner, so the ratio stays the same; it still makes both faster.

**S7. Build/engine speed, shared by both agents. Effort: tiny (build flag) to medium (SIMD).**
- There is no `.cargo/config.toml`; the release uses plain `opt-level=3`, `lto="thin"`. The
  network forward uses scalar 8-wide FMA loops in `matvec_bias`
  (`vendor/pukey-engine/src/cpu_infer.rs`). Try `RUSTFLAGS="-C target-cpu=native"` (or explicit
  AVX2/FMA SIMD) and measure the 1.6 ms actor forward. This speeds both agents in the same
  binary, so it does not win the relative race, but it lowers wall time of every run and every
  screen. Do not confuse this with an agent advantage.

### 1.3 What the speed win looks like

After S1-S3 (plus S4/S5), the agent-specific overhead (about 2.5 s/ep) is mostly gone; `reflux`
should land at or slightly below `pukey-policy` per episode, with the same picks. To be **much**
faster than `pukey-policy` at equal strength, the only lever left is the shared cost of the
actor forward and simulator (~3.2-3.4 ms/decision for both agents): S7, or fewer decisions (not
same picks). A 2x faster engine (S7) makes both agents 2x faster; it does not change the 1.15x
ratio by itself.

---

## 2. DECISIVE CLEAR GAP: where we lose and which decision class can win

### 2.1 Where we lose

Fresh 512: `reflux5` loses 40 runs; `pukey-policy` clears 19 of them (the loss gap). `reflux5`
wins 22 runs that pukey loses. Detail of the 19 loss-gap seeds:

| Bucket | Seeds | Notes |
|---|---:|---|
| R1-4 | 5 | 70043 R4, 70127 R3, 70178 R4, 14000154 R3, 14000185 R4 (all max_lp 0, 1 bust) |
| R5-18 | 11 | R5-11; 10 of 11 have max_lp 0 or 1 |
| R81-98 | 3 | 70219 R94 (1 bust, lp 2/3), 70239 R98 (4 busts, lp 0/3), 14000078 R98 (4 busts, lp 0/3) |
| final `lp` | 18 of 19 | `lp = 0`; the exception is 70219 at `lp = 2/3` |
| `max_lp` | 12 at 0, 4 at 1 | **16 of 19 die in R2-11 with no spare life** (one-bust deaths; 14 have exactly 1 bust) |

Old 1024 with `reflux5`: loss gap 40, **all 40 in R1-18** (R1-4 21, R5-18 19), all final
`lp = 0`, all `max_lp` 0 (29) or 1 (11). Win gap 38: pukey loses in R1-18 on 37 of 38 (R1-4 17,
R5-18 20, one R81-98).

Combined over all 1536 paired seeds: loss gap 59 = **56 early** (R1-18, all with `max_lp` 0: 41
or 1: 15, final `lp = 0`) + **3 late** (R94/R98/R98); win gap 60 = 58 pukey early losses + 2
late. The clear rate is an **early-game, one-life problem**: fresh reflux loses 37 of 40 runs in
R1-18, pukey loses 42 of 43. In R1-18 the player has no spare life (`max_lp` 0-1), so a single
bust ends the run. In R19-99 `reflux5` loses only 3 of 512 runs (all trip death after late
busts); pukey loses 0 on fresh (1 on old).

Reading the 22 fresh win-gap seeds: 12 clear with zero busts, 7 with 1 bust, 3 with 2 busts; in
20 of 22 pukey dies early (R1-13). So the pick overrides in R1-18 both save runs (58 over 1536)
and lose runs (56 over 1536). That is a coin flip on early survival, plus 2 late wins vs 3 late
losses: net +1 clear over 1536.

### 2.2 Which decision class can give a bigger gap

**Structural fact first.** In the shipped default, `reflux` and `pukey-policy` have the same
actor weights (v9) and `reflux` calls that actor in every phase except `SelectGlass`
(`TrickPhase`, `BoardReroll`, `DiscardExcess`, `FamRuleSuggest`, `SoulShop`). So 100% of the clear
difference (19 vs 22 fresh; 40 vs 38 old) comes from pick overrides. If the pick solver never
overrode, `reflux` would match `pukey-policy` episode for episode. Shop, macro, trick and actor
changes are therefore not "repairing the gap"; they are the only way to beat the same greedy
actor in places where we currently copy it.

**A. Actor proposal (weights and training). Highest ceiling, no local evidence yet.**
- This is the only class that changes every phase and every decision: early card play, shop,
  macro and picks. It is what separates pukey's quoted search numbers (96.9-98.4% on 64 eps)
  from its policy (v9-student 89.95% on 20000; v8 policy 94.1-95.0%). pukey's search also uses
  a 4-head critic leaf, exact beliefs, prior-KL, all-phase search and t+1 lookahead.
- Local evidence is negative so far: every fine-tune (s6-s15, including PVI soft-target runs
  s14/s15) failed to beat v9 or the hybrid on fresh seeds; s11 was promoted and reverted. Cause:
  the teacher is at parity, only ~0.6-0.7% of rows are overrides, targets are hard labels, and
  sampling is step-uniform (Section 3 of this doc). A better teacher (search labels or a
  zero-death-aware solver that actually beats the actor) is the blocker, not the trainer speed.
- Expected gain: large if a stronger teacher exists; effort high; risk high.

**B. Shop buying rules. One real pukey-search mechanism, weak local evidence.**
- What pukey-search does that we do not (`search.rs::search_soul_shop`,
  `valid_shop_subsets`): it enumerates all valid buy subsets of the 3 offers (up to 2^3 = 8
  subsets, filtered by `shop_searches_left` and coins), evaluates the post-shop state (after
  leaving the shop, or after the next stratified board draw) with the 4-head critic
  `5 v_round + 0.5 v_rounds + 25 p_clear + 6 p_nd`, and prices Lose-shop trip death explicitly
  (`trip_death_pending`, 50% / 5% chance).
- What we do: `src/campaign/macro_leaf.rs` has only "leave now" vs "buy one offer k, then
  leave", scored by the critic on one state, off by default (`REFLUX_MACRO` empty). One 64-seed
  paired test of shop margin 0.3: 57 vs 57 clears on column 20000, 54 vs 59 on column 9200000
  (macro off 57 and 59) -> pooled -5 clears, rejected. Also, `data/souls.json` has no
  life-restoring soul (only next-round max +6, +1 free Change, +5 passive max, hand limit), so
  the shop cannot directly restore a lost life.
- Untried: full subset enumeration (multi-buy) + critic with `p_nd` and trip-death pricing + W
  leaf. Expected gain: small-medium at best; cost ~1.8 ms per critic forward x ~4 subsets x
  ~256 shop decisions per run ≈ 1.8 s/ep (probe counts 256 shop decisions per episode). Keep as
  idea D3, not the first try.

**C. Macro plan (board reroll, fam rule, discard). Many decisions, flat result.**
- What pukey-search does: `search_board_reroll` (accept vs 2-step paid reroll DP over 4
  stratified boards, plus a fast exit when the actor is confident and the board has zero bust
  risk), `search_fam_rule_suggest` (accept vs top-6 change proposals), `search_discard_excess`
  (all kept multisets up to 64). Every branch is scored by the 4-head critic.
- What we do: one-step critic lookahead (`macro_leaf.rs`: board accept vs reroll, fam accept vs
  top-3 changes, discard chain cap 4, shop single buy), off by default. `src/bin/macro_probe.rs`
  on seed 20000: about 2,637 board, 432 discard, 523 fam and 256 shop decisions per episode;
  the critic and actor disagree often, but utility gaps are small (mean ΔU 0.04-0.20) and
  scored overrides at margin 0.3 were 5 / 1 / 5 / 33. 64-seed paired screens on the new binary:
  board 115 clears vs 116 off, fam 117 vs 116, shop 111 vs 116; all n.s. or worse, zero-death
  flat/lower, cost +5 to +26 s/ep. Not a win.

**D. Trick phase (card play). No evidence, currently actor-only.**
- The default agent never solves `TrickPhase`. Exact trick search can be turned on with
  `REFLUX_BUDGET_MS`, but it loses badly: cards leaf, 32 seeds, 25/32 at 0 ms -> 27 at 2 s -> 19
  at 5 s -> 6 at 10 s -> 3 at 30 s; the 128-seed 2 s check was 92/128 vs 114/128 at 0 ms.
  Pukey-search searches trick with 4 plies and the critic leaf; our exact solver has no good
  card leaf. Fixing the leaf is the precondition (S1/S2 of Section 2), not a quick clear win.

**E. Value-leaf blend. Bounded by the pick gate.**
- In the default scope the leaf only changes pick overrides. `W_clean == W` exactly (tests in
  `src/value_clean.rs`); the `cards` leaf had +12 clears and -41 zero-death on the old 1024
  (950/681 vs `W` 938/722); blends `REFLUX_CLEAN_ALPHA` 0.1-0.7 screened flat or worse. Ceiling
  is the pick decision class; not decisive.

**F. Pick override at early last-life states: the one tested mechanism with a positive clear
lead.**
- N1 (`REFLUX_T1_GATE`, `T1Gate` in `src/campaign/rollout_gate.rs`) targets exactly pukey's
  `should_expand_second_turn` gate (last life `lp == 0`, pending Doping, player +6 >= max, Femme
  +15 >= max, Doping at half max). That gate covers the 56 early loss-gap seeds (`lp = 0` in
  R1-18). On fresh 512 (90000 + 16000000, paired 256 each) it gave **+8 clears (471 vs 463,
  p = 0.34) and +22 zero-death (381 vs 359, p = 0.11)** but did not win clears on both columns
  (+9 on 90000, -1 on 16000000), so it stayed off.
- Pukey-search uses the same gate in **both** `search_select_glass` and `search_trick_phase`
  (`enable_turn2`). Our N1 only wraps `SelectGlass` picks. Extending the same near-bust t+1
  lookahead to `TrickPhase` decisions (currently actor-only) is the most direct clear-gap
  candidate: it changes early last-life card play where 92% of losses happen, and it copies a
  proven pukey mechanism.

### 2.3 Ranked top 3 for the clear gap

1. **D1: adopt and extend pukey's near-bust t+1 lookahead (N1) to both picks and trick phase.**
   Only tested mechanism with a positive clear signal (+8 clears, +22 zero-death on fresh 512
   pooled; not promoted because -1 clear on one column). It targets the exact loss class: 56 of
   59 loss-gap seeds over 1536 are R1-18, `lp = 0`, `max_lp` 0-1. First run N1 to paired 256 on
   two new fresh ranges with `REFLUX_T1_MIN` tuning; then add the same critic t+1 comparison in
   `choose_trick` at `danger_state`. Effort: small (N1 exists) then medium; evidence: best.
2. **D2: actor proposal with a stronger teacher and soft KL targets (PVI).** Highest ceiling:
   only class that changes shop, macro, trick and picks at once. Keep the local fine-tunes as
   failed evidence; do this only with a genuinely stronger teacher (pukey-search labels or a
   solver that beats the actor on paired seeds) and round-uniform/crisis sampling. Effort: high.
3. **D3: shop multi-buy subset lookahead (copy `search_soul_shop`).** Enumerate all valid buy
   subsets and score with the 4-head critic including `p_nd` and Lose-shop trip death; test with
   the `W` leaf. Single-buy was -5 clears on 64 seeds, so this is a small bet, not the main
   hope. Value-leaf blend ranks below it; trick search and current macro lookahead have no
   evidence and are not recommended.

---

### Ranked top 3 for SPEED

1. **S1: remove the duplicate actor forward at picks.** Tiny edit, bit-identical picks, removes
   the second `greedy_action` call in `act`/`choose_pick` and reuses the mask. Est. ~1.3 s/ep
   (about 50% of the per-decision overhead). Do this first.
2. **S2: skip the pick solver when there is no choice** (one legal slot or all legal slots have
   the same `slot_signature`). Tiny edit, exact same picks; count the trigger rate first (one
   debug run), then keep.
3. **S3: deduplicate pick candidates by `slot_signature` in `solver.rs::pick_options`** (and, if
   that is not enough, S4: drop the per-leaf Mutex/HashMap in the continuation lookup, S5:
   EV-only pick candidates and faster memo keys). Small-medium effort, exact same picks; no new
   behaviour. S7 (`target-cpu=native` build) is a free shared speedup for both agents, not a
   relative win.

### The one to try first

**S1 (remove the duplicate actor forward), then D1 (N1 t+1 lookahead, then extend it to trick
phase at danger states).** S1 costs minutes, keeps every pick identical, and cuts about half of
our extra time per episode, so every later paired screen runs faster. After that, D1 is the only
change with a positive clear signal and it targets the exact place where both agents lose runs:
early, last-life combat. Speed alone is at best parity with `pukey-policy` (the shared actor
forward dominates both agents); the clear win needs a better decision at those early last-life
states, and D1 is the closest proven mechanism we have.
## Trick-phase t+1 spec and S1-S3 edit map, 2026-12-24 (late night)

Status: design and reading only. No solver source or `ui/` file was edited. No build, test, benchmark or episode was run. The numbers below come from light parsing of existing debug logs and JSON files.

Files read: `vendor/pukey-engine/src/search.rs`, `vendor/pukey-sim/src/state.rs`, `vendor/pukey-sim/src/action.rs`, `src/campaign/reflux.rs`, `src/campaign/rollout_gate.rs`, `src/campaign/pukey.rs`, `src/campaign/mod.rs`, `src/campaign/agents.rs`, `src/solver.rs`, `docs/SOLVER.md`, `docs/BENCHMARKS.md`, `tools/policy/runs/zdgap/e*.err` (176 files), `tools/policy/runs/n64c-base-250000-64.json`, `tools/policy/runs/n1c-t1min00-250000-64.json`.

---

## 1. TRICK-PHASE NEAR-BUST LOOKAHEAD (D1)

### 1.1 What pukey does in trick phase

- **Gate.** `should_expand_second_turn(state)` in `vendor/pukey-engine/src/search.rs` lines 813-825 is true when any of these five tests holds:
  1. `lp == 0` (last life);
  2. `pending_doping_casts != [0; 4]` (pending Doping livers);
  3. `player_alcohol + 6 >= player_alcohol_max`;
  4. `fam_alcohol + 15 >= fam_alcohol_max`;
  5. `player_alcohol * 2 >= player_alcohol_max` and a `Doping` card is in hand.
- **Trigger point.** `search_trick_phase` calls it once at the trick root (line 1533: `let enable_turn2 = should_expand_second_turn(state);`). `search_select_glass` does the same at the pick root (line 1492). The flag is passed down to the tree; inner trick states do not re-test it.
- **Expansion when true.** Every turn-ending, surviving branch at that root goes through `post_cheer_node` (lines 1092-1147):
  - If the post-cheer state is `BoardReroll` (turn t+1), it deals the pattern-stratified next-turn boards with `deal_stratified_next_boards(data, ctx.crn ^ 0x7777, 0x7777)` (one board per active deck pattern), steps `AcceptBoard` on each, checks terminal/round outcome with `turn2_ctx` (`turns_elapsed + 1`, `charge_bust = false`), and queues every resulting `TrickPhase` into `bufs.turn2_queue`.
  - If the post-cheer state is `FamRuleSuggest`, the accept branches go through `advance_to_trick_frontier_into(..., to_turn2=true)` into the same queue.
- **How deep.** `resolve_turn2_frontiers` (lines 1451-1476) calls `resolve_trick_frontiers` with `MAX_TURN2_TRICK_PLIES = 1` (line 112) and `MAX_TURN2_FRONTIER = 24` (line 114). So it is **exactly one trick ply of turn t+1**, not a full turn:
  - moves from each t+1 trick state: `trick_inner_candidates(..., is_last_ply=true)` (lines 969-1029): top-2 legal actions by actor prior after symmetry dedup, plus `EndTrickPhase` (2), `UseBellOfConfusion` (5), the best-prior slot in `12..15` (Demon's Blessing), best Check slot in `9..12` and Heaven-or-Hell `18..20` when `max_bust > 0`; when `min_bust > 0`, `UsePukeyKiss` (7), `UseCoolOff` (4) when legal and not self-destruct, and best Breakthrough slot in `15..18`. `UseResettingShot` (8) is excluded on the last ply. (Action indices: `vendor/pukey-sim/src/action.rs` lines 115-172.)
  - branches use `belief_trick_branches(..., RESETTING_SHOT_INNER_K = 3)`; after the ply, a branch that ends the turn goes to a critic leaf; a `SelectGlass` branch calls `expand_glass_decision` with `enable_turn2=false` (no turn-3 recursion).
  - the turn-2 queue is capped at 24 states across all root branches; states past 24 become plain critic leaves (with `charge_bust = false`).
- **Net effect:** at a danger trick root, pukey prices the turn t+1 board draw and one turn t+1 card action, with the 4-head critic at the leaves. It is not a deeper current-turn card tree.

### 1.2 Our trick search and gate

- **Default agent is actor-only in trick phase.** In `RefluxAgent::act` (`src/campaign/reflux.rs` lines 633-646), `solve` is true only for `Scope::Trick`, `Scope::Full`, or `Scope::Search` within budget. The shipped default is `Scope::Pick`, so `Phase::TrickPhase` always plays the greedy actor (fallback line 645). `choose_trick` (lines 1336-1443) is never called by the default agent.
- **Our exact trick solver, when on** (`choose_trick` → `solver::root_candidates_limited(_worlds)`, `src/solver.rs` lines 2422 and 2436): it covers the whole current turn exactly, over all legal card actions, all belief worlds/permutations and card orders, including the pick and cheer, bounded by `REFLUX_NODES` (default 150,000 expanded trick states). At turn end, `eval_terminal` Continue leaves call `CampaignTurnValue::value` → `round_leaf_value` (`src/campaign/reflux.rs` lines 1190-1215 and 1149-1181), which is `cont.w(p_max, f_max, p_alc, f_alc)` (`W` table; cards ignored by default). There is no turn t+1 board draw and no turn t+1 trick action.
- **N1 today.** `T1Gate` (`src/campaign/rollout_gate.rs` lines 177-299) accepts only `Phase::SelectGlass`, and `act` calls it only inside `choose_pick` (`src/campaign/reflux.rs` lines 1628-1656). It never runs in `TrickPhase`.
- **Verdict, plainly: no, our exact trick search does not cover what pukey's trick gate does.** Our solver is exact and deeper inside the current turn (pukey caps at 4 plies), but it stops at the end of the current turn with the cardless `W` table. Pukey's gate adds what our solver does not model: the turn t+1 board draw and the first turn t+1 card action. For the default `reflux` agent the gap is bigger: it does no trick search at all.

### 1.3 Real-log gate trigger rates

The only state logs are 176 `REFLUX_DEBUG` files `tools/policy/runs/zdgap/e*.err` with 150,980 `DBG PICK` lines (857.8 picks per episode). They are the zero-death-gap reruns (cards-leaf reruns; pick count does not depend on the leaf, but the seeds over-represent failing runs). They record `SelectGlass` decisions only. No log records `TrickPhase` state: `DBG TRICK` prints only on an override (`reflux.rs` line 1401) and trick search was off in these runs.

| Trigger | Picks true | Share of picks | Per episode |
|---|---:|---:|---:|
| `lp <= 0` | 6,135 | 4.06% | 34.9 |
| `player_alcohol + 6 >= player_alcohol_max` | 1,208 | 0.80% | 6.9 |
| `fam_alcohol + 15 >= fam_alcohol_max` | 13,445 | 8.91% | 76.4 |
| Any of the three above | 15,622 | 10.35% | 88.8 |
| Exclusive `lp <= 0` only | 1,622 | 1.07% | 9.2 |
| Exclusive player-near only | 541 | 0.36% | 3.1 |
| Exclusive Femme-near only | 8,631 | 5.72% | 49.0 |
| Overlap `lp <= 0` and Femme-near | 4,499 | 2.98% | 25.6 |
| Overlap player-near and Femme-near | 653 | 0.43% | 3.7 |
| Overlap `lp <= 0` and player-near | 352 | 0.23% | 2.0 |

- Two of pukey's five triggers cannot be measured from these logs: `pending_doping_casts` and Doping-in-hand at half max. `DBG PICK` prints `hand_sum` only (no card kinds) and no pending casts. So 10.35% is a **lower bound** for the full `danger_state`.
- Trick-root rates: a turn's trick phase starts just before its pick, with nearly the same alcohol and lives (most changes happen at cheer), so these pick numbers are a proxy for the first trick decision of a turn. They are not an exact count of trick-phase gate-true states. For exact counts, add a trigger counter or an all-decisions `DBG TRICK` line and run one debug episode.

### 1.4 Cost per episode

- **N1 pick gate (measured).** `k = 4` pairs × 2 legs; a pick action resolves the whole turn, so each leg is one critic forward at the next-turn `BoardReroll` (~1.7-2.2 ms, `benchmarks/diag/critic_leaf_report.md` lines 93-94). One triggered compare is about 8 × 2 ms = 14-18 ms. In the logs, `danger_state` and solver slot different from actor slot occur on 4,628 picks = 26.3 per episode → about 0.4-0.5 s/ep direct. Measured on the 64-seed N1 screen: arm wall 466 s vs 400 s (`--jobs 4`, 4 arms in parallel), +17% total wall (includes changed trajectories and more overrides).
- **Trick-phase gate (estimate).** A trick action does not end the turn, so each leg must step the candidate action, play greedy actor actions through the rest of the trick phase and the pick until `turn_in_round` advances, then make one critic forward. Per leg: 1-3 actor forwards (1.6 ms each) + 1 critic (~2 ms) ≈ 4-7 ms. Per compare (2 legs × k pairs): k=1 about 8-14 ms, k=2 about 16-28 ms, k=4 about 32-56 ms.
- If pukey's structure is copied literally (expand turn t+1 boards + one ply inside the search for every turn-ending branch at a danger root), cost multiplies by the number of turn-ending branches per root (root candidates × next boards × leaves). That is too slow for our CPU budget.
- Gate-true trick roots: use ~88 per episode as the proxy from the logs (plus unmeasured Doping states). Comparing the actor with 3 alternatives at k=2 costs about 50-84 ms per danger root → about 4-7 s/ep. At k=1 about 2-4 s/ep. A one-alternative gate (actor vs `EndTrickPhase` at k=2) is about 1.5-2.5 s/ep. These are estimates, not measurements.

### 1.5 Ready-to-apply D1 spec

**D1-A (small, works in the default `Scope::Pick`; do this first).**

1. `src/campaign/rollout_gate.rs`, `T1Gate`: add a single-action scorer beside `leg_score` (lines 207-250) and `compare_slots` (lines 252-299):
   ```rust
   pub fn score_action(
       &mut self, data: &GameData, st: &ChallengeState, action_idx: usize, seed: u64,
   ) -> Option<f64> {
       if action_idx >= NUM_ACTIONS { return None; }
       let mut mask = [false; NUM_ACTIONS];
       st.legal_action_mask(data, &mut mask);
       if !mask[action_idx] { return None; }
       let root_rounds = st.rounds_cleared();
       let root_busts = st.total_busts;
       let root_turn = st.turn_in_round;
       let mut s = st.clone();
       s.rng = Rng::new(seed);
       Some(self.leg_score(data, &s, action_idx, root_rounds, root_busts, root_turn))
   }
   ```
   `leg_score` already works for any action index: it steps the action, returns terminal/round/bust scores, stops at the start of the next turn (`turn_in_round > root_turn` and phase `BoardReroll | TrickPhase | SelectGlass`), otherwise plays `greedy_action` and caps at `T1_MAX_STEPS = 24`, and scores with `critic_utility` (`5 v_round + 0.5 v_rounds + 25 p_clear + 6 p_nd`; fatal bust `-100`; non-fatal bust utility with `p_nd = 0` minus `2`).

2. `src/campaign/reflux.rs`: add `trick_t1_candidates(data, st, actor_idx, lp: &[f32; NUM_ACTIONS], mask) -> Vec<usize>`, a translation of `trick_root_candidates` (`vendor/pukey-engine/src/search.rs` lines 925-965):
   - sort legal actions by `lp` descending, remove symmetry duplicates using `slot_signature` for families `9..12` (Check), `12..15` (Demon's Blessing), `15..18` (Breakthrough), `18..21` (Heaven or Hell, no hell) and `21..24` (Heaven or Hell, hell), take the top 4;
   - add `EndTrickPhase` (2), `UseDoubleFist` (3), `UseBellOfConfusion` (5), `UseDoping` (6), `UsePukeyKiss` (7);
   - add the best-prior slot per family `9..12`, `12..15`, `15..18`, `21..24`;
   - when `nearbust_danger(st)` (`reflux.rs` lines 379-382): add `UseResettingShot` (8), actions `18..=20`, and `UseCoolOff` (4) when legal and `!st.cool_off_would_self_destruct(data)`;
   - remove duplicates, keep only legal actions, return. Define `slot_signature` locally like `vendor/pukey-engine/src/search.rs` lines 862-879 using `st.glass_intact`, `st.glass_opened`, `st.glass_mult`, `st.first_player_pick == Some(slot)` and `st.belief.slot_drink_distribution(slot)`.

3. `src/campaign/reflux.rs`, `act` Phase::TrickPhase (lines 633-646): when `self.t1_gate.is_some()` and `danger_state(st)` (`reflux.rs` lines 389-391):
   - call `pukey::greedy_action_logprobs(&self.net, data, st, &mut lp)` once (one actor forward; gives `actor_idx` and `lp`); do not call `greedy_action` again (S1);
   - build `cands = trick_t1_candidates(...)`;
   - for each candidate, average `score_action` over `self.t1_k` CRN seeds derived from `(st.round, st.turn_in_round, st.lp)` with the same seed set for all candidates, so comparisons are paired;
   - `best` = highest mean score; override only when `best != actor_idx` and `best_mean - actor_mean >= self.t1_min`; otherwise play `actor_idx`;
   - active only behind `REFLUX_T1_GATE`; reuse `REFLUX_T1_K` (suggest 1 or 2 for trick screens; 4 is expensive) and `REFLUX_T1_MIN`. Add `DBG T1T r= t= lp= p= f= actor= best= diff= cands= override=` for the screen.

4. Inside `choose_trick` (for `Scope::Trick`/`Full`/`Search` only): after the solver action and actor action are resolved, when the gate is on and `danger_state(st)`, compare the solver action with the actor action through the same `score_action` legs (refactor `compare_slots` into a general action comparison) and keep the solver action only when `diff >= t1_min`. Log `DBG T1T`. This path does not change the default agent.

**D1-B (exact-solver route).** Do not do this first. It would run only in `reflux-trick` / `reflux-full` / `reflux-search`; exact trick search is not the default and lost in every all-state screen (92/128 clears at a 2 s budget vs 114/128 at budget 0, `docs/SOLVER.md` lines 415-420). D1-A is the version that can change the shipped default.

**Screen protocol for D1-A:** 64 paired seeds on untouched ranges with `REFLUX_T1_GATE=1` (k = 1 and k = 2 arms, `REFLUX_T1_MIN=0.0`), count `DBG T1T` triggers and overrides, report wall time per episode and clears/zero-death; only then 256 seeds on both columns. Run this only after the N1 pick result is known; do not mix it with the N1 pick test.

---

## 2. SPEED EDITS: S1, S2, S3

### S1. Remove the duplicate actor forward at picks (and trick)

**Exact places.**
- `src/campaign/pukey.rs`: `greedy_action` lines 104-118 and `greedy_action_logprobs` lines 121-135 each do `write_obs` (line 108/129), `legal_action_mask` (line 109/130), `infer_actor_one_tls`, `select_greedy_action`. `greedy_action` is called by `reflux.rs::actor_action` (lines 1277-1279) and by the `fallback` closure in `act` (line 608).
- `src/campaign/reflux.rs::act` lines 605-686:
  - legal mask computed lines 606-607;
  - `fallback` closure line 608;
  - `Phase::SelectGlass` lines 617-632: `choose_pick` returns `Some(a)` at line 628-630, else `fallback(&self.net)` at line 631;
  - `Phase::TrickPhase` lines 633-646: `choose_trick` at line 641, else `fallback` at line 645;
  - `BoardReroll` / `DiscardExcess` / `FamRuleSuggest | SoulShop` lines 647-680 call fallback once (no duplicate).
- `src/campaign/reflux.rs::choose_pick` lines 1444-1721: actor computed at lines 1503-1510 (`greedy_action_logprobs` at 1506 when `REFLUX_PRIOR_K > 0`, otherwise `self.actor_action` at 1509); later `None` returns at line 1686 (`!want_best`), line 1698 and line 1712 (gate/double-fist returns); all of these already paid one actor forward.
- `src/campaign/reflux.rs::choose_trick` lines 1336-1443: actor computed at line 1377; `None` returns at lines 1379, 1388, 1392, 1431 after that forward.

**Change.** Add `last_actor_action: Option<usize>` to `RefluxAgent` (struct lines 449-498; set `None` in `make` lines 577-601 and in the test literal near line 1965). Clear it at the start of `act`. Set `self.last_actor_action = Some(actor_idx)` immediately after `actor_idx` is obtained in `choose_pick` (line 1504) and in `choose_trick` (line 1377). In `act`, `Phase::SelectGlass`:
```rust
if let Some(a) = self.choose_pick(data, st, &mask) { return a; }
if let Some(a) = self.last_actor_action.take() {
    if a < NUM_ACTIONS && mask[a] { return a; }
}
fallback(&self.net)
```
Do the same in `Phase::TrickPhase` after `choose_trick`. Early `None` returns before the actor is computed (`build_turn_input` line 1455, `pick_candidates` error line 1491, actor is not a `SelectGlass` at line 1511, `actor_ev` not finite line 1535, solver stopped at line 1373) still go to fallback, which is then the only forward. Add `pukey::greedy_action_masked(net, data, st, mask)` (copy of `greedy_action`, skip `legal_action_mask` at line 109 and use the passed mask) and use it in the remaining fallback calls, so `act`'s mask at line 607 is reused. Result: one actor forward per decision, same index (`actor_idx` was computed on the same state). Picks, clears and episodes stay bit-identical.

**Check.** One paired episode on 2-4 seeds: `decisions`, `turns`, `total_busts`, `clears` must match the current binary; `wall_ms` must drop. Optional: count actor forwards and assert one per non-forced decision.

### S2. Skip the pick solver when there is no choice

**Exact places.** `src/campaign/reflux.rs::act` `Phase::SelectGlass` lines 617-632, before the `choose_pick` call at line 628. Also `src/campaign/mod.rs::run_episode` lines 143-171: states with exactly one legal action are already stepped without calling the agent (lines 152-159), and in `SelectGlass` the only legal actions are `SelectGlass(slot)` for intact slots (`vendor/pukey-sim/src/state.rs` lines 1423-1428). So the "one legal slot" half of S2 is already handled by the runner; the real trigger is a shelf where all legal slots have the same signature.

**Change.** Add `slot_signature(st, slot)` (same tuple as pukey: `glass_intact[slot]`, `glass_opened[slot]`, `glass_mult[slot]`, `first_player_pick == Some(slot)`, `quantized slot_drink_distribution`, using public fields and `st.belief.slot_drink_distribution`; the same public belief call is used in `src/campaign/agents.rs` lines 153 and 188). In the `SelectGlass` branch:
- collect the legal slots from `mask[24..=26]`;
- if there is exactly one legal slot, return `Action::SelectGlass(slot).to_index()` (defensive);
- if all legal slots share one signature, call `pukey::greedy_action_masked` once and return its index; do not call `build_turn_input`, do not build `CampaignTurnValue`, do not call the solver.
The skipped solver would produce equal-EV candidates; `solver_overrides` (lines 1253-1255) needs a strict `>` over `margin * span`, so a tie follows the actor. Exact same pick.

**Trigger rate from debug logs.** Not measurable from the existing logs. `DBG PICK` (format at `reflux.rs` line 1589) records round, turn, mode, player/Femme alcohol and max, `lp`, rules, `hand_sum`, solver slot and actor slot, but not the shelf glasses, `glass_opened`, `glass_mult` or the revealed state. So the share of duplicate-signature shelves cannot be computed. To measure it in one light debug episode, add two counters in `act` (picks handled, picks skipped by S2) and print them at episode end, or print one `DBG SKIP` line per skipped pick. Expect a small win: three random glasses rarely have the same kind and special.

### S3. Deduplicate pick candidates by slot signature in the solver

**Exact places.** `src/solver.rs::Solver::pick_options` lines 2161-2251 (constructor `pick_candidate` lines 2147-2159). Callers: `pick_candidates` lines 2342-2354, `pick_candidates_from_root` lines 2356-2366, `pick_candidates_worlds` lines 2369-2381; used by `reflux.rs::choose_pick` lines 1470-1490. The root state `TState` (lines 377-399) holds `worlds`, `intact`, `opened`, `mult`; `worlds_key` is at line 474.

**Change.** Add an exact exchangeability test in `solver.rs`:
```rust
fn slots_exchangeable(root: &TState, i: usize, j: usize) -> bool
```
True only when `(root.intact >> i) & 1 == (root.intact >> j) & 1`, `(root.opened >> i) & 1 == (root.opened >> j) & 1`, `root.mult[i] == root.mult[j]`, and swapping slots `i` and `j` in every `World.drinks` leaves the sorted quantized world key equal to `worlds_key(&root.worlds)`. This is stronger than pukey's marginal `slot_signature` (it checks the joint belief, so it is exact for Heaven-or-Hell override worlds too) and guarantees identical EV, `bust` and `win_now` under the slot swap.
- `PickMode::Normal`, `Bell`, `PukeyKiss`: iterate legal single-slot masks; skip a slot when it is exchangeable with an earlier legal slot; after evaluating one candidate per class, push copies of that candidate for every skipped slot (same `ev`, `bust`, `win_now`, `slots = vec![slot]`), so `out` still has one row per legal slot. This keeps the actor lookup `cands.iter().find(|c| c.slots.len() == 1 && c.slots[0] == actor_slot)` at `reflux.rs` lines 1520-1533 intact.
- `PickMode::DoubleFist { remaining >= 2, .. }`: dedup unordered pairs only when the full pair mask maps to an earlier pair under an exchangeability of the two worlds; the safe minimal rule is to test the swapped world key for the pair permutation (swap the two slots of one pair with the two slots of the other). Skip pairs identical under such a symmetry and copy the candidate rows to the skipped pair's ascending `slots`.
- `PickMode::DoubleFist { remaining: 1, first: Some(f) }`: dedup the second-slot `x` choices with `slots_exchangeable(root, x, y)` (first slot `f` is fixed); copy rows to each legal `x`.
- Sorting by `ev` stays at line 2250; equal-EV ties still follow the actor. Exact same picks; gain only on shelves with two or more equivalent glasses (S2 handles the all-equal case without the solver; S3 handles the partial-duplicate case where the solver still runs).

---

## 3. What to do first

**S1 first.** It is independent of the N1 benchmark, tiny (one cached field plus a masked greedy helper), keeps every pick bit-identical, and removes about 1.3 s/ep of duplicate actor work, which also speeds up every later screen. S2 and S3 are small exact cleanups after S1 (measure the S2 trigger count in one debug episode first). D1-A is the ready trick-phase design to screen after the N1 1024-seed result lands; do not turn on exact trick search in the default agent.

#### Speed edits result, 2026-12-24 late afternoon

All three edits are implemented in the shipped default and keep picks bit-identical on the
fresh timing range **270000:16** (`--jobs 8`, alternating rounds; raw `benchmarks/raw/speed-*`):

- **S1** (`pukey::greedy_action_masked`, cached `RefluxAgent::last_actor_action`): 16 / 16
  episodes identical, debug pick/T1 lines identical as a multiset (2756 lines); single run
  12,457 -> 12,085 ms/ep.
- **S2** (`slot_signature` skip in `act`, only when T1 cannot fire and not overridden): 16 / 16
  identical; 832 of 2756 pick decisions skipped (30.2%) on 4 debug seeds; with S1 the mean is
  13,278 -> 11,892 ms/ep over 8 rounds (-10.4%).
- **S3** (`masks_exchangeable` dedup in solver `pick_options`): the first version broke identity
  (3 / 16): equal-EV ties among exchangeable slots feed the T1 gate and the override slot, so
  dedup changed `solver=[...]` at a danger pick and the slot an override played. The final
  version disables dedup where T1 can fire, and when the deduped solve would override it
  repeats the solve without dedup with the same value object. Exact: 16 / 16 identical, 0
  field mismatches on 2214 pick/T1 lines (4 seeds), all 116 override picks identical, 10
  non-override picks only changed their equal-EV first-candidate label. Speed: neutral (paired
  rounds r6-r8: S2 11,829 vs S3 11,881 ms/ep, -0.4% inside SD 170-216 ms); 775 of 2088 solved
  picks reused one of three candidates, 105 override picks re-solved without dedup.

Final default vs `pukey-policy` on 270000:16: 11,881 vs 11,061 ms/ep (+7.4%, +820 ms/ep; before
S1-S3 +20.0%). Details: `docs/BENCHMARKS.md`, speed section.
## The teacher: what pukey ships, what a stronger teacher needs, and the cost, 2026-12-24 (late night)

Status: reading and design only. No solver source or `ui/` file was edited. No training run, build or benchmark was started. The numbers below come from the repository docs and existing JSON reports.

Files read: `reference/pukey-ai/main/docs/training-recipe.md`, `reference/pukey-ai/v8-champion/docs/training-recipe.md`, `reference/pukey-ai/main/README.md`, `reference/pukey-ai/main/crates/pukey-engine/src/lib.rs`, `vendor/pukey-engine/src/search.rs`, `docs/POLICY_TRAINING.md`, `docs/BENCHMARKS.md`, `docs/SOLVER.md`, `tools/policy/README.md`, `tools/policy/train_soft.py`, `tools/policy/train_policy.py`, `tools/policy/eval_harness.py`, `tools/policy/gen/README.md`, `tools/policy/gen3/README.md`, `tools/policy/gpu_env.md`, `tools/policy/data/soft_*/meta.txt`, `tools/policy/runs/s{6..15}_report.json`.

---

## 1. What pukey-ai ships as its teacher and how it built it

### 1.1 The shipped artifact is the student, not the teacher

- `reference/pukey-ai/release-v9/model.pukey` is `6,163,888` bytes: `STUDENT_256` with 1,540,861 parameters (actor 758,128 + critic 782,733). This is the v9 actor we use as the default in `reflux`.
- The teacher is not in the release. It is the internal `TEACHER_512` checkpoint `checkpoints/v9/teacher_pvi3/best.ot` (`training-recipe.md`). Its size is 2x the student on the main axes: `hidden_dim 512` (student 256), `entity_dim 128` (64), `attn_heads 8` (4), `token_ffn_dim 256` (128), `entity_head_hidden 128` (64), `critic_head_hidden 256` (128), `moe_experts 4` with `moe_expert_dim 128` (64), `trunk_in_dim 822` (502), `moe_total_dim 1024` (512). Same 398-float observation, same 48 actions, same 4 critic heads.

Quoted upstream results (`training-recipe.md` sections 5-6):

| Model | Policy clear (eps) | Policy zero-death | Belief search clear (64 eps) | Search zero-death |
|---|---:|---:|---:|---:|
| `v9` `TEACHER_512` PPO (`teacher_ppo`) | 82.81% (256) | 46.88% | — | — |
| `v9` `TEACHER_512` PVI-1 | 85.16% (512) | 56.64% | 95.0% (iter 9) | — |
| `v9` `TEACHER_512` PVI-2 | 89.65% (1,024) | 59.38% | 97.9% (iter 15) | — |
| `v9` `TEACHER_512` PVI-3 (`best.ot`) | 90.23% (1,024) | 61.91% | 95.31% (64) | 68.75% |
| `v9` `STUDENT_256` (`pukey_v9.pukey`) | 89.95% (2,000, seed 20000) | 68.60% | 96.88% (62/64) | 79.69% |
| `v8` champion (`v8-champion`, student 256) | 94.10% (2,000) | 73.00% | 98.44% (63/64) | 75.00% |

The v8 champion is a separate, stronger 256 policy trained by the same PPO/PVI pipeline. It is not used as the teacher of v9, but it shows the same recipe can reach higher policy clear rates than v9-student.

### 1.2 How it was built (`training-recipe.md` section 5)

Full pipeline on one RTX 4090: about **2 h 28 min**.

1. **Stage 1: from-scratch inner/outer PPO, 120M steps.** 256 envs, rollout 256, `TEACHER_512`, V9 snapshot mode (RecentCrisis, MilestoneRewind/Survival, ExploreRandom, 9-tree CRN twins, 20% Cliff prefix, 50% Fresh), 65,141 steps/s, 30 m 58 s. Result: 82.81% clear / 46.88% zero-death on 256 episodes.
2. **Stages 2-4: AlphaZero PVI, 3 × 16 = 48 iterations, 1 h 53 m total.** Each iteration: collect 2,000-2,400 policy episodes plus 80-128 anchor episodes, failure-focused cliff episodes and harvested crisis/combat/Win-Shop states; refit the critic first on round-balanced MC targets (2 epochs, batch 4096, BF16); search anchor + cliff + harvested states with 80 workers over `GpuEvalServer`; update the actor on round-uniform minibatches. Result: 90.23% clear / 61.91% zero-death on 1,024 episodes.
3. **Stage 5: stationary `TEACHER_512 -> STUDENT_256` distillation, 8 rounds × 512 episodes, 3 m 34 s.** Actor KL/cross-entropy to the teacher search policy with 30% shop stratification; critic HL-Gauss KL + BCE; `SnapshotBank` + cliff states; exports `pukey_v9.pukey` (`max_diff = 0.000e0`).

### 1.3 Its targets

- **Policy target.** Slow/fast policy improvement from search:
  `U(a) = 5 v_round + 0.5 v_rounds + 25 p_clear + 6 p_nd - w_bust * bust`, with `w_bust = 100` on `lp == 0` and `2` otherwise;
  `pi*(a) ∝ pi_0(a) * exp(U(a) / tau(phase))`; `best = argmax(U/tau + log pi_0(class(a)))`;
  `tau = 2` for combat (`TrickPhase`, `SelectGlass`) and `3` for macro (`BoardReroll`, `DiscardExcess`, `FamRuleSuggest`, `SoulShop`). Symmetry-equivalent glass actions share pooled priors.
- **Critic targets (4 heads).** `v_rounds`: 65-bin HL-Gauss over remaining rounds 0-99; `v_round`: 1-round win × `0.99^(win_turn - eff_turn)`; `p_clear`: full-run clear probability; `p_nd`: full-run clear with zero further busts. Labels come from round-balanced Monte Carlo returns of the strong policy, not from one round only.
- **Student targets.** The actor imitates the teacher search policy `pi*` (KL/CE) over all legal actions; the critic imitates the teacher/search MC targets on the 4 heads; DAgger states come from the teacher and the snapshot bank. So the student receives both a full action distribution and full-run value labels.

### 1.4 Its search depth (`search.rs` section 4 of the recipe)

- `SelectGlass`: exact belief-world enumeration over all legal slots with deferred Double-Fist/Bell proc branching.
- `TrickPhase`: 4 plies total (root + 3 extra), frontier cap 48 per ply, inner candidate set top-2 prior + forced cards.
- Adaptive `t+1`: the danger gate (`lp == 0`, pending Doping, near-bust, Doping at half max) expands turn t+1 stratified boards plus one trick ply.
- `BoardReroll`: accept vs 2-step reroll DP over 4 pattern-stratified boards, each followed by 2 trick plies. `FamRuleSuggest`: accept vs top-6 change proposals with 2 trick plies. `DiscardExcess`: mandatory-discard dominance or exact kept-multiset enumeration (≤64). `SoulShop`: all valid subsets (≤8) with Pareto-undominated credit.
- Leaves are real `ChallengeState`s scored by the 4-head critic; `LeafCache` caches by 128-bit observation hash (cap 131,072), misses are batched.
- Every decision is regularized by the actor prior (`log pi_0`), so the teacher is `argmax(U/tau + log pi_0)`, not raw `argmax U`.

### 1.5 How far that is from what we can run here

| Item | Pukey upstream | Our setup |
|---|---|---|
| Hardware / OS | Linux, RTX 4090 24 GB, custom `nvcc` CUDA Graph kernels (`pukey-cuda`), LibTorch `torch-cargo` | Windows, RTX 4070 12 GB, PyTorch 2.14 `cu130` only; `tools/policy/gpu_env.md` notes no `nvcc` needed; reference training crates are not built here |
| Teacher search | Full 6-phase belief expectimax with 4-head critic leaf, 80 workers over `GpuEvalServer`; PVI loops 48 iterations | `pukey-search` exists but is pure CPU and **more than ~15 CPU-minutes per episode** (probe: 8 episodes stopped after ~24 min wall / 7,017 CPU-s, 0 finished); default `reflux` teacher is `36-45 CPU-s/episode` |
| Teacher policy | 90.23% clear / 61.91% zero-death (512-wide, PVI-3); search 95.31% / 68.75% | `reflux` hybrid is at parity with the v9 actor: fresh 512 paired is 472 vs 469 clears and 371 vs 366 zero-death; over all 1536 paired seeds the discordant clears are 60 vs 59 (`docs/IDEAS_PUKEY_STRATEGY_V3.md`, night section) |
| Teacher action coverage | Search in all 6 phases (trick, BoardReroll, FamRule, Discard, SoulShop, SelectGlass) | Default `reflux` solves only `SelectGlass` picks; trick/board/discard/fam/shop are the actor (macro lookahead off by default; `reflux-trick` loses badly) |
| Teacher value model | 4-head critic, real next-turn states, hand cards, zero-death term | `W` leaf is cardless and values only the current round, win or bust; the `cards` leaf and `ValueNet` are weak proxies; no `v_rounds` or `p_clear` in the solver leaf |
| Student targets | Full search policy `pi*` + 4-head MC targets, all legal actions | Shard v2: ≤3 candidate actions (teacher action + actor top-2); `soft_u` = round-win probability over 2 greedy-actor rollouts with clean bonus 0.24; no 4-head critic labels; no full-run returns |
| Data volume | 2,000-3,000 policy episodes per PVI iteration × 48 iterations; 8 × 512 episodes for student distillation | 90 episodes per shard (`soft_a`..`soft_d`), 32 episodes (`soft_e`); 630k rows, 6k-626k labeled |

So the gap is not one thing. We lack (a) a teacher that beats our actor, (b) a full-6-phase search with a 4-head critic, (c) full-run and zero-death labels, and (d) the GPU search path that makes teacher data affordable. Local fine-tunes s6-s15 failed because their teacher was at parity (`s14`/`s15` holdout soft CE moved 0.4836 -> 0.4854 and 0.4835 -> 0.4846; 64-seed screens 120/97 and 121/84 against 121/100 for the promoted config; `docs/BENCHMARKS.md`, lines 763-781).

---

## 2. What a stronger teacher must produce in our setup

### 2.1 First condition: the teacher must pass a strength gate

Do not generate training data until a teacher candidate beats the v9 actor by a real margin on a paired fresh-seed test. Suggested gate: 256 paired seeds across two fresh ranges (for example 500000:256 and 510000:256), clears +≥2 and zero-death +≥5 over `pukey-policy`, both columns not worse. Today no local candidate passes: the shipped hybrid is at parity (fresh 512: 472 vs 469 clears, 371 vs 366 zero-death; all 1536 paired seeds: 60 vs 59 discordant clears).

### 2.2 Targets a stronger teacher must produce

1. **A wider policy target than 3 candidates.** Store the teacher search distribution over at least the top 8 legal actions, or all 48 masked log-probs. The current `soft_idx`/`soft_u` has `cand_k <= 3` (default 3) and the target is nearly deterministic: on the `soft_d` holdout `soft_top1` is 0.9996, and training moves holdout soft CE by only ~0.005-0.02. In `train_soft.py` `pi*` is `softmax(log pi_0 + U/tau)`; if the teacher often agrees with `pi_0`, the target carries almost no new signal. A teacher that disagrees on 10-30% of decisions needs its alternative actions in the target set, not just its top action.
2. **Full-run 4-head critic labels on the same states.** For each labeled state store `v_rounds`, `v_round` (0.99 turn discount), `p_clear`, `p_nd`, from full-episode MC returns of the strong policy, round-uniform and crisis-weighted. We already have the heads in `.pukey` and `pukey_io` reads them; the trainer currently copies critic tensors unchanged (`docs/POLICY_TRAINING.md` section 1, 9). Without these labels the solver leaf, macro lookahead and any D1 t+1 gate stay cardless `W`-level.
3. **Full-run utility `U(a)`, not round-end win only.** Current `gen` rollouts stop at the end of the round and score a solo bust as a lost round, so `U` cannot see lives, zero-death, soul shop or future rounds; `p_nd` is impossible from these rollouts. A stronger teacher needs `U` from the 4-head value at search leaves (or full-episode rollouts), with the upstream weights `5/0.5/25/6` and bust weights `100/2`, and `p_nd` defined as clear with `total_busts == 0` only.
4. **Coverage of all phases and danger states.** Label trick, board reroll, fam rule, discard and soul shop decisions, not only picks; use round-uniform buckets (0-8, 9-24, 25-54, 55+), boost `lp == 0` and R1-18 crisis states, and keep fresh seeds disjoint from eval/training ranges (eval 20000..20255, 9200000..9200255, 50000.., 12300000.., 70000.., 90000.., 14000000.., 16000000..; used training 30000..30279, 40000..40331). For example 500000:256, 510000:256, 520000:256, 530000:256 are fresh candidates.

### 2.3 How many episodes and seeds

- Current shards: 90 episodes (`soft_a`-`soft_d`), 32 episodes (`soft_e`). That is only 4.5% of the 2,000 episodes in one pukey teacher evaluation.
- Pukey's teacher used 2,000-3,000 policy episodes per PVI iteration, 48 iterations, plus 8 × 512 episodes for student distillation. A supervised soft-target fine-tune is cheaper than PVI because it does not need to iterate, but it still needs enough states to cover early rounds, crisis states and the shop.
- Practical minimum for our offline distillation: **1,000-2,000 full-run episodes** (8-16 seed blocks of 128-256 episodes), about **7.7-15.4M decision rows** (6-12 GB at ~780 bytes/row), with labels on all decisions or at least **2-4M labeled rows** after round-uniform/crisis selection. For comparison, `soft_d` is 90 episodes, 626k rows, 100% labeled, 1,005 s at 12 jobs. 2,000 episodes is about 22x that data.
- For a full 4-head critic refit as upstream does (round-balanced MC), add millions of MC suffix rows from the same episodes (round-uniform, not step-uniform).

### 2.4 Honest cost on one RTX 4070 in hours

Training is not the bottleneck. Data generation and teacher search are CPU-bound; the RTX 4070 only trains the 758k-parameter actor net.

| Job | Measured basis | Cost on this machine |
|---|---|---:|
| Train actor on 1M labeled rows, 1 epoch, batch 512-1024 | 3,000-16,000 samples/s measured in s6-s15 reports (s12 15.8k/s; s14 2.9k/s while CPU jobs ran) | ~1-5 min |
| One fine-tune checkpoint, 3-10 epochs over 1-5M rows | same | ~0.1-1.5 h on GPU |
| Generate 1,000 episodes of current-teacher full labels (gen3 native, cand 2, rollout 1) | `soft_d`: 90 eps in 1,005 s at 12-14 jobs ≈ 134 CPU-s/ep | ~37 CPU-h ≈ **2.7 h wall at 14 jobs**; ~5.5 GB disk |
| Generate 2,000 episodes of current-teacher full labels | same | ~74 CPU-h ≈ **5.3 h wall at 14 jobs**; ~11 GB disk |
| Generate with heavier labels (cand 3, rollout 2) | `soft_e`: 32 eps in 801 s at 10 jobs ≈ 250 CPU-s/ep | 1,000 eps ≈ 5 h wall at 14 jobs |
| Teacher with critic leaf only (~4-5x per decision; one episode 122.5 s, `docs/BENCHMARKS.md` line 811) | 122.5 s/ep | 1,000 eps ≈ 34 CPU-h ≈ **2.4 h wall at 14 jobs** (still no full search tree, no 4-head labels) |
| Teacher with `pukey-search` CPU labels | >15 CPU-min/episode (probe 7,017 CPU-s for 0 finished episodes) | 1,000 eps > 250 CPU-h ≈ **>18 h wall at 14 jobs**; 2,000 eps > 36 h wall |
| Pukey's full teacher pipeline on RTX 4090 | 2 h 28 min total (120M PPO 31 min + 48 PVI iters 1 h 53 min + student 3.6 min) | On a 4070 roughly 5-8 h **if the Linux CUDA/LibTorch code ran here**; it does not run on this Windows setup without a port (days, not hours) |

Bottom line: on the 4070 we can train a student on 1,000-2,000 episodes of current-teacher labels in about **3-6 h wall** (GPU <1 h), but that teacher is only at parity with the actor, so the result is already predicted to be flat by s6-s15. A genuinely stronger search teacher costs **>18 h wall per 1,000 episodes on CPU** at `pukey-search` speed, or a multi-day port of the CUDA training/search path. Neither is a quick turn.

---

## 3. Is a stronger teacher worth it before speed and D1? My call

**Call: wait. Do not build the teacher before S1-S3 and the D1-A screen are in.**

Reasons:

1. **No stronger teacher exists locally yet.** `reflux` is at parity with the v9 actor (fresh 512 472 vs 469 clears; all 1536 paired seeds 60 vs 59 discordant clears), and all of s6-s15 showed that distilling a parity teacher cannot move the actor: s14/s15 stayed flat or worse, and their holdout CE barely moved. Distillation copies a teacher; it does not make a weak teacher strong.
2. **The cheap, exact/known wins are still on the table.** S1 is a tiny edit with the same picks (~1.3 s/ep), S2/S3 are exact solver cleanups, and D1-A is the one local mechanism with a positive clear signal that targets the loss class. These cost hours and can change the default now. If D1-A works, its t+1 critic comparison is also the first real "stronger decision" signal we can feed into any future teacher.
3. **The teacher work is the largest and slowest project left.** It needs a stronger search teacher (or a port of pukey's CUDA PVI), a wider soft-target format, full-run 4-head critic labels, and 1,000-2,000 episodes of search-quality labels (about 18+ CPU-hours wall per 1,000 episodes with CPU `pukey-search`). Doing that before keeping the hours-scale wins would delay the campaign for weeks with no local evidence yet.
4. **Revisit after D1 and speed.** If D1-A wins on paired seeds, its gated t+1 critic values and the full-run 4-head critic targets are the natural first step toward a stronger teacher: train the critic (v_rounds, v_round, p_clear, p_nd) on MC returns, then use the improved 4-head leaf in `REFLUX_LEAF=critic` and the D1 gate to see whether the teacher itself beats the actor by the strength gate. Only then generate soft data.

### First concrete step

Define and run the **teacher strength gate**: on 256 paired seeds in two fresh unused ranges (for example 500000:256 and 510000:256), require a teacher candidate to beat `pukey-policy` by at least +2 clears and +5 zero-death before any teacher data is generated. Screen the current hybrid, the N1 arms and the D1-A arms through that gate (the N1/D1 runs are already the right paired screens; just report their clears and zero-death against the actor side by side). If no candidate passes, do not start teacher data generation; keep the effort on S1-S3 and D1-A. Optional, only after those: run `pukey-search` with `LeafCache` on 100-200 fixed crisis states from `soft_d` to measure seconds per state and how often its action differs from the actor; that gives the real cost and disagreement rate of using it as a search teacher without generating a full shard.
## The early-game one-life loss gap: traces, critic p_nd, and cheap fixes, 2026-12-24 (after the teacher section)

Status: reading and analysis only. No solver source or `ui/` file was edited. No training run, build or benchmark was started. The only computation was a local forward pass of `models/value_v3.rvw` over the existing `value_v3_a`/`value_v3_b` dataset files (numpy, no GPU).

Files read: `benchmarks/raw/reflux5-{20000,9200000,50000,12300000,70000,14000000}-256.json`, `benchmarks/raw/pukey-policy-{20000,9200000,50000,12300000,70000,14000000}-256.json`, `tools/policy/runs/zdgap/e*.err`, `tools/policy/runs/zdgap/e*.out`, `tools/policy/runs/zdgap/parse.py`, `tools/policy/runs/zdgap/run_one.sh`, `models/value_v3.rvw`, `tools/tune/data/value_v3_a.meta.json`, `tools/tune/data/value_v3_b.meta.json`, `tools/tune/data/value_v3_a.f32/.labels/.pnd`, `tools/tune/data/value_v3_b.f32/.labels/.pnd`, `tools/tune/data/value_probe_v3_ab_mono.txt`, `benchmarks/diag/value_probe.md`, `src/campaign/reflux.rs`, `src/campaign/critic_leaf.rs`, `src/campaign/rollout_gate.rs`, `src/value_model.rs`, `vendor/pukey-engine/src/search.rs`, `reference/pukey-ai/main/crates/pukey-engine/src/search.rs`, `reference/pukey-ai/main/docs/training-recipe.md`, `docs/BENCHMARKS.md`, `docs/IDEAS_PUKEY_STRATEGY_V3.md`.

---

## 1. The loss seeds in this class and what the logs can trace

Definition: `reflux5` (current default, `W` leaf) loses the run, `pukey-policy` (v9-student actor) clears it, the fatal round is 1-18, and final `max_lp` is 0 or 1. Across the six 256-seed ranges this is **56 seeds**:

- **16 fresh seeds** (70000/14000000, the 19 fresh loss gaps minus 3 late ones 70219 R94, 70239 R98, 14000078 R98): 70011, 70043, 70069, 70127, 70178, 70205, 70250, 14000002, 14000027, 14000111, 14000154, 14000156, 14000184, 14000185, 14000210, 14000225. Fatal rounds 2-10; 12 seeds final `max_lp = 0`, 4 final `max_lp = 1`.
- **40 old seeds** (20000/9200000/50000/12300000). Fatal rounds 2-14.

Existing debug logs cover only **15 of the 56**, all old-range: 20060, 20125, 20175, 50027, 50238, 9200091, 9200108, 9200118, 9200141, 9200152, 9200215, 9200233, 12300024, 12300062, 12300188. There are **no logs** for the 16 fresh seeds or for 25 old seeds.

Important limit: the `zdgap` logs are **cards-leaf (`reflux3`) reruns**, not `reflux5` W-leaf runs (`run_one.sh` has no `REFLUX_LEAF`; `parse.py` matches them to `reflux3-*-256.json`). Of these 15, 7 die in the cards rerun (all in the table below; 9200108 dies in round 2 after a round-1 pick); the other 8 (`50238, 20125, 9200118, 9200141, 9200215, 9200233, 12300024, 12300188`) clear 99 in the cards rerun and give no loss trace. The log also records only `SelectGlass` picks, not card plays: the fatal bust happens in the actor's trick card play after the pick.

### 1.1 Pick traces of the 7 early deaths in the logs

`dp = (solver_ev - actor_ev) / span` (dimensionless, `margin = 0.010`). `EV diff` is `solver_ev - actor_ev` in ValueNet `P(clear)` units (`span` 0.56-0.60 in these rounds).

| Seed | `reflux5` loss (R, lp/max, busts) | Cards rerun | Picks / overrides | Early overrides: R t, `dp` (EV diff) | Last logged pick | Fatal pick override? |
|---|---|---:|---:|---|---|---|
| 20060 | R9, 0/0, 1 | dies R9 | 32 / 3 | R2 t2 .0124 (.00727); R2 t3 .0112 (.00656); R2 t5 .0868 (.05094) | R9 t6 Normal, lp0, solver [0] ev .02026, actor slot1 ev .02026, dp 0 | No (actor slot, diff 0) |
| 20175 | R4, 0/0, 1 | dies R4 | 16 / 3 | R1 t3 .1060 (.06378); R3 t3 .0107 (.00629); R3 t4 .0442 (.02599) | R4 t4 Normal, lp0, solver [0] ev 0, actor slot1 ev 0, dp 0 | No (actor slot, diff 0) |
| 9200091 | R3, 0/0, 1 | dies R3 | 11 / 1 | R1 t3 .0540 (.03248) | R3 t3 DoubleFist, lp0, solver [0] ev 0, actor slot2 ev 0, dp 0 | No (actor slot, diff 0) |
| 9200108 | R2, 0/0, 1 | dies R2 | 3 / 1 | R1 t3 .1060 (.06380) | R1 t3 Normal, lp0, solver [1] ev .60066, actor slot0 ev .53686, dp .1060, override true | Last pick yes, but death is R2 with no pick (actor card play only) |
| 9200152 | R9, 0/1, 2 | dies R9 | 47 / 2 | R1 t4 .0731 (.04397); R1 t3 DoubleFist .0163 (.00980) | R9 t6 Normal, lp0, solver [0] ev .10461, actor slot1 ev .10461, dp 0 | No (actor slot, diff 0) |
| 12300062 | R2, 0/0, 1 | dies R2 | 7 / 1 | R1 t2 .0100 (.00604) | R2 t4 DoubleFist, lp0, solver [0] ev 0, actor slot0 ev 0, dp 0 | No (actor slot, diff 0) |
| 50027 | R9, 0/1, 2 | dies R9 | 36 / 1 | R2 t3 .1211 (.07037) | R9 t4 Normal, lp0, solver [0] ev .16778, actor slot0 ev .16778, dp 0 | No (actor slot, diff 0) |

Reading:

- **In 6 of 7 traces the last pick is the actor's slot and `dp = 0.0000`.** The solver's EV equals the actor's; there is no EV difference to report because the solver never overrides there. The two `ev = 0.00000` picks (DoubleFist 9200091, 12300062; Normal 20175) and the low-EV picks (0.020, 0.105, 0.168) mean the solver already rates the fatal round as nearly lost, and follows the actor.
- The one last-pick override (9200108, R1) is not where the run dies: the run dies in R2 with no pick logged. Its EV edge was `dp = 0.1060` (0.0638 probability units).
- Every run in the table has only 1-3 overrides, all in rounds 1-3, all with small edges (`dp = 0.010-0.121`, EV diff 0.006-0.070). This repeats the earlier finding: one small early override moves the run off the actor's path, and the final bust is in the actor's card play after an actor-agreed pick.
- For the 16 fresh loss seeds there is no pick-level trace. Do not assume the old cards-leaf log pattern holds for the W-leaf fresh losses; the 8 old seeds that lose on `reflux5` but clear on the cards rerun show the leaf choice matters on this class.

---

## 2. What the value model predicts on one-life early states

Per-pick `p_clear`/`p_nd` are **not logged**: `DBG PICK` has `ev, actor_ev, span, dp` only, and no raw/log file carries a ValueNet forward at the fatal pick. So the check uses `models/value_v3.rvw` on the existing `value_v3_a`/`value_v3_b` rows (the two datasets it was trained on) and the existing probe output. This is a calibration check on the same kind of states, not a per-seed replay.

Filter: rounds 1-18, `lp = 0`, `max_lp = 0`. This is the true one-life early game: no spare life has ever been gained. (`max_lp = 1, lp = 0` is already after a bust and its `p_nd` is 0 by definition; those rows are excluded.)

| Dataset | Rows in filter | Pred `p_clear` | Actual clear | Pred `p_nd` | Actual `p_nd` |
|---|---:|---:|---:|---:|---:|
| `value_v3_a` (500 eps, actor eps 0.015: 36.8% clear, 7.8% zero-death) | 12,123 | 0.590 | 0.376 | **0.337** | **0.079** |
| `value_v3_b` (300 eps, greedy actor: 90.0% clear, 71.3% zero-death) | 7,339 | 0.593 | 0.931 | **0.340** | **0.731** |

Separation inside the class:

- `value_v3_a`, rows with actual `p_nd = 0`: predicted `p_nd` **0.336** (n = 11,168). Rows with actual `p_nd = 1`: predicted **0.347** (n = 955). Difference: **0.011**.
- `value_v3_b`, actual `p_nd = 0`: predicted **0.326** (n = 1,972); actual `p_nd = 1`: predicted **0.346** (n = 5,367).
- AUC on these rows: `p_nd` **0.503** (`a`) / **0.498** (`b`); `p_clear` **0.499** (`a`) / **0.495** (`b`). The heads are essentially constant (about 0.59 and 0.34) and cannot rank zero-death outcomes at all.
- Brier: `p_nd` 0.140 vs base-rate 0.073 (`a`); 0.344 vs 0.197 (`b`). It is worse than predicting the bucket mean.
- All predicted `p_nd` bins on `a` are 0.16-0.42 while actuals are 0.000-0.094; on `b` bins are 0.16-0.43 while actuals are 0.38-0.85.
- Existing probe agrees: `value_probe_v3_ab_mono.txt` bucket 1-9 mean `p_nd` 0.3557; `lp == 0` states mean P(clear) 0.5930.

Answer to the question: **in the one-life early game the value model is not just overconfident; it is miscalibrated in the direction of the policy mix.** It predicts `p_nd` about 0.34 everywhere. On the weak-actor mix (`value_v3_a`) that is 4.3x too high (0.337 vs 0.079), so it is overconfident on zero-death. On the strong-actor mix (`value_v3_b`) it is 2.2x too low (0.340 vs 0.731). It cannot separate a zero-death run from a busted one (AUC ~0.50). For `p_clear` it is +0.21 too high on the weak mix and -0.34 too low on the strong mix.

Also, **the default W leaf does not use the `p_nd` head**: `DEFAULT_PND_WEIGHT = 0.0` (`src/campaign/reflux.rs` line 334), so `REFLUX_PND_WEIGHT` off means the head has no effect in `reflux5`. In the W leaf `p_clear` enters only as the win/bust span: at `lp = 0`, `bust_value = 0` and `win_value = ValueNet p_clear` at the next round start (about 0.59 in these states), and the leaf is `0 + span * W(player wins this round)`. So the early-game pick ranking comes from the within-round `W` table; neither `p_nd` nor `p_clear` ranks picks within a round.

---

## 3. Does pukey price the one-life early game differently?

Quoted upstream (`reference/pukey-ai/main/crates/pukey-engine/src/search.rs` lines 70-90, `training-recipe.md` lines 34-80) vs local code:

| Item | Pukey | Local `reflux` / critic leaf |
|---|---|---|
| Leaf constants | `W_ROUND 5.0`, `W_ROUNDS 0.5`, `W_CLEAR 25.0`, `W_ND 6.0`, `W_BUST_FATAL 100.0`, `W_BUST_NONFATAL 2.0` | **Identical** (`critic_leaf.rs` lines 84-89; utility lines 239-248; `w_bust` line 427) |
| `w_bust(lp)` | `100.0` if `lp <= 0`, `2.0` otherwise | Same (`root.lp <= 0` fatal) |
| `p_nd` meaning | P(clear R99 with zero **further** busts); any `BustLeaf` sets `p_nd = 0`; terminal `p_nd = 1` only if `total_busts == root_busts` | Same semantics in the critic leaf; but the default W leaf never uses `p_nd` |
| `p_nd` source | 4-head neural critic from 120M PPO steps + 48 PVI iterations, round-balanced MC targets | `value_v3.rvw` 72-feature MLP, 800 actor episodes / 721,561 rows; `p_nd` AUC ~0.50 in the one-life early class |
| Every-leaf `6 * p_nd` | Yes: `W_ND * p_nd` for every candidate; nonfatal bust costs `2 + 6*p_nd` | Only with `REFLUX_LEAF=critic` or `REFLUX_PND_WEIGHT > 0`; default `reflux5` has `beta = 0`, so no `p_nd` term |
| `t+1` lookahead gate | `should_expand_second_turn`: `lp == 0 || pending doping || p+6 >= max || f+15 >= max || (p*2 >= max && Doping)`. **Every `lp == 0` state expands next-turn frontiers** in both `TrickPhase` and `SelectGlass` (`search.rs` 815-825, 1492, 1533) | Default `reflux` plays actor tricks and has no `t+1` expansion in TrickPhase; `REFLUX_T1_GATE` (N1) only compares picks and was rejected; D1-A (TrickPhase wiring) is specified, not built |
| Special early-game / `max_lp` term in targets or weights | None found in recipe or search: no `max_lp` term, no special early-game weight; advantage comes from the trained critic + the `lp == 0` gate + failure-focused sampling (`RecentCrisis`, cliff, millisecond rewind bank) | None |

So pukey does **not** use different leaf weights for the one-life early game. It prices it differently in two mechanics:

1. **The `p_nd` head is real and used every leaf.** It is trained on full-run MC zero-bust outcomes (and drops to 0 on any bust leaf, so it adds pressure against nonfatal busts too), with weight 6 on every action. Our default leaf ignores `p_nd`, and the local `value_v3` `p_nd` has no ranking signal in the one-life early class (AUC 0.50).
2. **The `lp == 0` state always gets `t+1` search in pukey.** At the last life, pukey never decides the pick or trick action from the current turn only; it expands the next turn. Our `reflux5` fatal picks are actor picks with `dp = 0` and the fatal bust is in the actor's card play after the pick, which the pick-only solver never sees.

---

## 4. Cheap exact fixes, ranked

### 1. D1-A: exact `t+1` lookahead in `TrickPhase` on pukey's gate (top pick)

What: implement the D1-A spec from the previous section (`T1Gate::score_action`, `trick_t1_candidates`, `act` TrickPhase wiring): at `lp == 0` (and the other pukey danger conditions), expand one exact next-turn frontier from each TrickPhase candidate and score it with the existing critic/W value. No new model, no weight change, no training.

Why it fits this class: the fatal pick in 6/7 traces is the actor's slot (`dp = 0`), and the bust happens in the actor's card play after it. D1-A is the only cheap exact change that lets the solver see that next-turn bust risk at `lp == 0`. It also matches pukey's `should_expand_second_turn`, which triggers on every `lp == 0` state.

Cost: existing exact turn solver; trick-phase branching is the expensive part, so cap by the existing `REFLUX_NODES` and gate only on danger states (`lp == 0` etc.), not all turns. It is the ready spec; no benchmark dependency.

Numbers that would prove it: on new paired fresh 256 seeds (for example 500000:256; then 510000:256 to confirm):
- **≥ +3 clears and ≥ +4 zero-death** over the current `reflux` baseline on the same 256 seeds, with paired discordant clears in our favor (net +3 or better) and **no new loss** in the reverse direction.
- On fresh 512 baseline (where this class has 16 seeds of 512), the R1-18 `max_lp <= 1` loss count drops from **16 to ≤ 11** (≥ 30% fewer) and total clears rise by **≥ +5** (472 -> ≥ 477) with zero-death not lower (371 -> ≥ 377).
- If it gains zero-death but clears stay flat, or if the early-loss class does not shrink, reject.

### 2. Narrow exact TrickPhase solve only in the one-life early bucket

What: allow the existing exact trick solver (`choose_trick`; currently `reflux-trick` scope) only when `lp == 0 && max_lp == 0 && round <= 18`, with the plain `W` leaf and a small node cap; keep the actor's trick action everywhere else. No new model, exact same rules.

Why: the 6/7 actor-pick deaths happen after the pick in the actor's card play. A full trick solve on early hands with `hand_sum = 0-2` is small, and it directly chooses the safe card play at the fatal turn, without the t+1 expansion cost. It is bit-identical outside the bucket.

Numbers to prove it: first check bit-identical picks/actions outside the bucket and wall cost per early episode (must stay near current 30 s/ep); then the same fresh 256 gate: ≥ +3 clears, ≥ +3 zero-death, and the 16/512 early loss class drops to ≤ 12 with no more than -1 clear elsewhere. If it is slow or loses clears, drop.

### 3. Low-`max_lp` calibration of `p_nd`/`p_clear` plus a narrow post-gate (lowest; not a ranker by itself)

What: fit a bucket Platt-scale/offset for `p_nd` and `p_clear` on `max_lp == 0 && round <= 18` rows (existing `value_v3_a/b` data; 19,462 rows), validate on held-out episodes, and apply it only in a narrow `REFLUX_POST_GATE`-style veto for that bucket (`p_clear + 0.24 * p_nd`, drop an override when it lowers the post-pick value). Do not turn on global `REFLUX_PND_WEIGHT` or the global post-gate; both failed before.

Honest limit: this is a **level** fix, not a ranking fix. In the one-life early class the head AUC is 0.503/0.498, so after calibration it still cannot order two early picks. It can only stop early overrides that lower the predicted value, and the default W leaf ignores `p_nd`. Expected gain is small.

Numbers that would prove it: on held-out one-life early rows, `p_nd`/`p_clear` ECE drops to < 0.05 and Brier beats the base rate (currently `p_nd` Brier 0.140 vs base 0.073 on `a`, 0.344 vs 0.197 on `b`), **and** held-out AUC rises above 0.55 (if it stays near 0.50, the calibration cannot help ranking and the fix should not be built). Benchmark gate: early loss class 16/512 -> ≤ 14 with clears ≥ +2 and zero-death ≥ +3; else drop.

---

### Top pick and proof numbers

**Top pick: fix 1, D1-A exact `t+1` lookahead in `TrickPhase` on the pukey gate (`lp == 0` and the other danger conditions).** The logs say the fatal decision is an actor-agreed pick (`dp = 0`) followed by an actor card play; the current default solver never looks past the current turn. Fix 1 is the only cheap exact change that sees that next-turn bust risk and mirrors pukey's `lp == 0` gate.

**Proof numbers on new paired fresh seeds:**
1. Screen on 256 fresh seeds (500000:256): require **≥ +3 clears and ≥ +4 zero-death** over `reflux` baseline on the same seeds, with paired net discordant clears ≥ +3 and no new early loss.
2. Confirm on 512 fresh seeds (500000:256 + 510000:256): the R1-18 `max_lp <= 1` loss class must fall by at least 30% (baseline rate 16/512 on the old fresh pair, so target ≤ 11/512 or ≤ 5 fewer in this class), total clears **≥ +5 over baseline**, zero-death **≥ +6 over baseline**.
3. If the early-loss class does not shrink, or if gains come only from zero-death with flat clears below +3, reject and go to fix 2.
## Fixing the p_nd head: data, pukey critic, dataset, training, wire-up, proof numbers, 2026-12-24 (after the one-life section)

Status: reading, analysis and design only. No solver source or `ui/` file was edited. No training, build or benchmark run was started. Six read-only sub-analyses were merged: data/labels, pukey critic, dataset design, training/cost, wire-up, proof numbers.

Files read: `tools/tune/train_value.py`, `tools/tune/train_value_pnd.py`, `tools/tune/gen_value_pnd/src/main.rs`, `tools/tune/gen_value_data/src/main.rs`, `tools/tune/rvw_format.py`, `tools/tune/paired_detail.py`, `tools/tune/README.md`, `tools/tune/data/value_v3_a.*`, `tools/tune/data/value_v3_b.*`, `tools/tune/data/value_v2.meta.json`, `tools/tune/data/gen_value_v3.log`, `tools/tune/data/train_value_v2.log`, `tools/tune/data/value_probe_v3_ab_mono.txt`, `models/value_v3.rvw`, `src/value_model.rs`, `src/campaign/reflux.rs`, `src/campaign/critic_leaf.rs`, `src/campaign/rollout_gate.rs`, `src/campaign/macro_leaf.rs`, `src/bin/value_probe.rs`, `benchmarks/raw/reflux5-*-256.json`, `benchmarks/raw/pukey-policy-*-256.json`, `reference/pukey-ai/main/crates/pukey-engine/src/search.rs`, `reference/pukey-ai/main/crates/pukey-ai/src/train.rs`, `reference/pukey-ai/main/crates/pukey-ai/src/distill.rs`, `reference/pukey-ai/main/crates/pukey-ai/src/model.rs`, `reference/pukey-ai/main/crates/pukey-engine/src/lib.rs`, `reference/pukey-ai/main/docs/training-recipe.md`, `vendor/pukey-engine/src/search.rs`, `docs/BENCHMARKS.md`, `docs/IDEAS_PUKEY_STRATEGY_V3.md` (sections 1460-1712), `docs/POLICY_TRAINING.md`, `docs/DATA_PROVENANCE.md`, `benchmarks/raw/README.md`.

---

## 1. Data and labels: why the head is a coin flip

### 1.1 Measured facts from the rows

`value_v3_a` (500 eps, v9-student greedy + `--epsilon 0.015`) and `value_v3_b` (300 eps, pure greedy) are 721,561 rows total (`402,684 + 318,877`). All rows are one row per turn at the first `Phase::BoardReroll` (`gen_value_pnd/src/main.rs:147-154`). Features 50-55 are phase one-hots: every row has `phase_board_reroll = 1`, `phase_trick = 0`, `phase_select_glass = 0`, `phase_soul_shop = 0`.

| Dataset | Rows | Clear rows / eps | `p_nd` rows / eps | One-life early rows (R1-18, `lp=0`, `max_lp=0`) | Early clear | Early `p_nd` |
|---|---:|---:|---:|---:|---:|---:|
| `value_v3_a` | 402,684 | 55.0% / 36.8% | 12.0% / 7.8% | 12,123 (3.0%) | 0.376 | **0.079** |
| `value_v3_b` | 318,877 | 99.7% / 90.0% | 79.3% / 71.3% | 7,339 (2.3%) | 0.931 | **0.731** |
| combined | 721,561 | 74.5% train | 41.4% train | 16,613 train / 2,849 val | 0.581 | 0.322 |

Round buckets in `train_value_pnd.py` are `R1-9`, `R10-25`, `R26-55`, `R56-99`. Base `p_nd` rates for `a` / `b`: R1-9 `.079 / .738`, R10-25 `.088 / .780`, R26-55 `.098 / .796`, R56-99 `.148 / .798`. The round-uniform weights on combined train rows are R1-9 **5.405**, R10-25 **2.175**, R26-55 **1.060**, R56-99 **0.551**. There is **no policy weight and no positive-class weight**.

### 1.2 The five causes and their exact fixes

1. **Episode-level `p_nd` label is the wrong horizon.** `gen_value_pnd` writes one `pnd = cleared && total_busts == 0` for the whole episode and copies it to every row (`gen_value_pnd/src/main.rs:283-293`). Pukey's `p_nd` is "clear with zero **further** busts from this state"; any past bust is allowed. After a bust this label is 0 for all future rows, so 43.9% of `a`'s zero-`p_nd` rows and 76.8% of `b`'s are already-busted states (`total_busts > 0`). **Exact fix:** store `total_busts` per row and label each row `p_nd_row = 1[cleared && final_total_busts == row_total_busts]`. For `max_lp = 0` early rows (no past bust possible) the new and old labels agree; for `max_lp > 0` this fixes a real defect.
2. **Two policies with opposite labels share the same states.** `a` is greedy + 1.5% random; `b` is greedy. The identical first-round state appears 500 times in `a` and 300 times in `b`, with both `p_nd = 0` and `p_nd = 1`. `train_value_pnd.py` concatenates both and applies BCE equally, with no policy input (`train_value_pnd.py:251, 278`). **Exact fix:** train the `p_nd` head on **one fixed policy only** (greedy v9-student actor, which is also the default card-play policy). Do not mix epsilon rows into the `p_nd` loss. If noisy rows are wanted later, add a `policy_id` input and report each stratum separately.
3. **Already-busted rows and duplicates.** 1,565 extra exact duplicate rows in `a`, 1,404 in `b`; 1,375 rows of `b` are exactly equal to an `a` row; 167 early duplicate groups in `a` and 106 in `b`, with conflicting `p_nd` in 47 and 62 groups (1,909 rows). Max multiplicity is 500 (`a`) and 300 (`b`), from the round-1 state. **Exact fix:** after loading all rows, group by an exact 72-float row hash: aggregate duplicate groups to one fractional target (group mean) and one weight; drop from val/test any row whose hash occurs in train. Also mask the `p_nd` loss where `total_busts > 0` (`feats[:,19] > 0`) unless using the new per-row label.
4. **Phase mismatch with the pick leaf.** The model only ever saw `BoardReroll` states, but the post-pick gate calls `ValueFeatures::from_state` on a `SelectGlass`/`TrickPhase` post-pick state (`src/campaign/reflux.rs:1663-1670`), which is out of distribution on the phase one-hots. **Exact fix:** in `gen_value_pnd`, record a row at every `SelectGlass` and `TrickPhase` entry (at least for rounds 1-18), in addition to `BoardReroll`, and weight pick-phase rows in training. Until then, do not use value v3 as a pick-state ranker.
5. **Validation is underpowered and reused.** `train_value_pnd.py` splits by `episode % 7 == 6` (`train_value_pnd.py:77-85`), then uses the same val for early stopping and final reporting (`:233, 299-307`). Early-bucket val has only 2,849 rows (971 positives). **Exact fix:** keep the internal split for early stopping only, add a dedicated held-out seed range (below) for model selection, and a second held-out range scored once at the end.

**One-sentence cause:** `p_nd` is an episode-level label copied from two policies with opposite zero-death rates (7.8% vs 71.3%) onto states that include deterministic post-bust zeros and only `BoardReroll` phases, so the model learns a near-constant 0.34 prior and scores AUC ~0.50 in the one-life early bucket.

---

## 2. Pukey's 4-head critic: how it builds the targets

Quoted upstream from the vendored `main` tree; no upstream run was repeated.

| Head | Target and label (PPO / PVI) | Search leaf |
|---|---|---|
| `v_rounds` | Expected remaining rounds cleared `0..99`, undiscounted (`gamma=1`). 65-bin HL-Gauss distribution, `VALUE_MIN 0`, `VALUE_MAX 99`, `BIN_WIDTH 1.546875`, `SIGMA 0.75*BIN_WIDTH`. MC label `final_rounds_cleared - rounds_cleared_at_state` (`train.rs:795-805`; `distill.rs:740, 761`). | Linear expectation at Chance; terminal 0. |
| `v_round` | 1-round win `x 0.99^(win_turn - eff_turn)`; 0 on bust/loss; resets every round (`train.rs:739-788`; `distill.rs:743-756`). | `turn_disc * v_round` with `0.99^dt`; terminal clear uses root-relative `win_turn_disc` (`search.rs:210-234`). |
| `p_clear` | P(clear R99). Binary; MC label `1[res.cleared]` (`train.rs:804-805`; `distill.rs:742, 764`). | Terminal clear 1, loss/bust 0; critic leaf otherwise. |
| `p_nd` | P(clear R99 with **zero further busts** from this state). MC label `1[res.cleared && final_busts == busts_at_state]` (`train.rs:805-818`; `distill.rs:756-759`). PPO advantage component resets to 0 immediately on any bust or done (`train.rs:703-716`). | `BustLeaf` forces `p_nd = 0` even on a nonfatal bust; terminal clear gives `p_nd = 1` iff `total_busts == root_busts` (`search.rs:766-774`). |

**PPO critic training and balancing.** Four GAE streams: `v_rounds` gamma 1 with reward +1 on round clear; `v_round` resets at round/bust with `0.99` per turn and `0.97` within-round; `p_clear` gamma 1; `p_nd` gamma 1 and resets on any bust/done (`train.rs:625-716`). The critic loss combines TD HL-Gauss `v_rounds` plus MC losses for `v_rounds`, `v_round`, `p_clear`, `p_nd`, weights `value_coef=1.0`, `clear_coef=1.0` (`train.rs:2329-2374`). MC episode-ring sampling is round-uniform: pick a round `1..99` uniformly, then a row uniformly in that round (`train.rs:1984-2013`). The reset bank (`snapshot_bank.rs:259-312`) mixes 12% RecentCrisis, 10% Milestone (4 buckets `1-9, 10-25, 26-55, 56-99`, 3-15R pre-bust rewind, survival at R>=10), 3% ExploreRandom (R5-80), 5% 9-tree CRN twin pairs, 20% cliff `Prefix(p75_fail)` and the rest fresh. There is **no `p_nd`-specific or `max_lp`-specific reset pool**.

**PVI critic refit and balancing.** Each iteration refits the critic before search on MC data from current-policy rollouts: fresh greedy episodes plus bank rollouts (`bank_eps = max(policy_episodes/4, 16)`, 35% CRN twins) (`distill.rs:1602-1668`). Fresh episodes are 4/5 clean greedy and 1/5 Uniform Exploring Starts: target round uniform `1..99`, skip 0-11 greedy choices, take one random legal action, resume greedy (`distill.rs:327-372`). **`lp == 0` states are always captured** into the critic refit rows (`should_capture_mc`: first 16 steps of a round, or `ep.st.lp == 0`, or non-losing SoulShop, or every stride) (`distill.rs:510-530`). Refit is 2 epochs, batch 4096, and rows are round-bucket balanced with a bust boost: `base_cap` is the 25th-percentile active bucket, `bust_boost = base_cap * (busts_in_round/total_busts) * active_rounds * 0.25`, `target = min(base_cap + bust_boost, bucket*12)`, random repeat/wrap to target (`distill.rs:38-40, 1699-1755`). Loss is HL-Gauss KL(v_rounds) + BCE(v_round) + BCE(p_clear) + BCE(p_nd), all weight 1. Actor-side DAgger weights `lp == 0` rows 2.5 (4.0 if search disagreed) and near-cliff rows 2.5-4.0 (`distill.rs:1147-1205`).

**Takeaway for us:** pukey uses the same `p_nd` question, but with a per-row "zero further busts" label, one policy per critic, a real critic (65-bin / 4 heads), round-uniform sampling plus `lp == 0` capture and crisis/cliff states. It has no separate `max_lp` weight.

---

## 3. New dataset design (exact spec)

**Player/policy and actor mix.** Use **only the greedy v9-student actor** (`reference/pukey-ai/release-v9/model.pukey`, `--epsilon 0.0`) for the new `p_nd` labels. Greedy is 90.0% clear / 71.3% zero-death overall and still has 26.9% `p_nd = 0` rows in the one-life early bucket, so it gives both classes. Do not mix epsilon policies into the `p_nd` loss; this is the fix from Part 1. Fixed-rule compatibility: v9-student only; v8 uses a different observation layout (`benchmarks/raw/README.md`).

**Seed splits (all new and unused, disjoint; avoid 500000/510000/520000/530000 which are reserved for proof screens, and all previous ranges).**

| Split | Name | Actor / epsilon | Seeds | Episodes | Expected rows |
|---|---|---|---:|---:|---:|
| Train | `value_v4_greedy` | `--epsilon 0.0` | `600000..601999` | 2,000 | ~2,125,800 |
| Val | `value_v4_val` | `--epsilon 0.0` | `630000..630199` | 200 | ~212,580 |
| Test | `value_v4_test` | `--epsilon 0.0` | `640000..640299` | 300 | ~318,870 |

Rows/episode = 1,062.9 (measured on `value_v3_b`: 318,877/300). Bytes/row = `72*4 + 4 + 1 = 293`; train ~623 MB, val ~62 MB, test ~93 MB. Expected early one-life rows (`R1-18, lp=0, max_lp=0`) scale from 7,339 per 300 greedy eps: ~48,900 train (~35,700 positive / 13,200 negative), ~4,890 val, ~7,340 test. Val/test have enough early rows for AUC (SE ~0.02-0.03); test is scored once.

**Required small generator changes (not made here).**
1. Store `total_busts` per row; write `p_nd_row = 1[cleared && final_total_busts == row_total_busts]` per row (replaces the episode scalar at `gen_value_pnd/src/main.rs:283-290`).
2. Sample a row at every `SelectGlass` and `TrickPhase` entry for at least rounds 1-18, in addition to `BoardReroll`, with the same per-row labels. For 2,000 greedy eps this adds roughly 50k-150k early pick-phase rows (estimate; measure after one build).
3. Keep `BoardReroll` rows as before for `p_clear`/comparison; mark phase in the existing one-hot features.

**Oversampling low `max_lp` / one-life states.** In `train_value_pnd.py` after the round-uniform weights: multiply `max_lp == 0` rows by 3, then class-balance `p_nd` inside that bucket (`mass(neg)/mass(pos)` on positives), then renormalize each round bucket back to its prior total mass. Apply an unweighted Platt/bias calibration on the held-out val split after training so the reported probability level is not distorted. No snapshot-fork generator exists today; do not clone rows as extra data.

**Clean validation.** Generate train/val/test as three separate prefixes; do not pass val/test prefixes to the current `train_value_pnd.py` (its internal `episode % 7 == 6` split mixes seeds). Train only on `value_v4_greedy` with its internal split for early stopping; select on `value_v4_val` with a small `rvw_format.read_rvw` forward script (or add `--val-data`); score `value_v4_test` once at the end. Drop val/test rows whose exact 72-float hash occurs in train (initial-state overlap); aggregate duplicate train rows to one fractional target per hash.

---

## 4. Training plan and cost on one RTX 4070

Observed v3 timing (`tools/tune/data/gen_value_v3.log`): 500 noisy eps = 402,684 rows in **1,115 s** at 8 jobs (2.23 s/ep); 300 greedy eps = 318,877 rows in **868 s** at 8 jobs (2.89 s/ep); all under contention. v3 training: 721,561 rows, 614k train, hidden 64/64, best epoch 18 (26 epochs run), batch 1024, about **3 min 16 s** wall end-to-end from generator end to model export (`models/value_v3.rvw.history.json`). GPU MLP throughput is far higher than needed; the CPU simulator sets generation wall time.

For the Part 3 spec (2,500 greedy eps total = 2,657,250 rows):

| Step | Work | Estimate at 8 jobs (contended) | With 14 jobs / free machine |
|---|---:|---:|---:|
| Generate train | 2,000 eps, ~2.13M rows | ~5,790 s = **1 h 36 m** | ~1.0-1.4 h |
| Generate val + test | 500 eps, ~0.53M rows | ~1,450 s = **24 m** | ~15-20 m |
| Train `p_nd`/`p_clear` | ~2.1M rows, 40 epochs, hidden 64/64 | **~20-25 min** | same (GPU) |
| Scorer/probe | val/test AUC, Brier, ECE, early bucket | **~2 min** | ~2 min |
| **Total** | | **~2 h 20 m - 2 h 30 m** | **~1 h 30 m - 2 h** |

Budget **2.5-3 h** under solver-chat contention. `--epsilon 0.05-0.10` must not be used: an earlier probe collapsed to 0/8 clears (`tools/tune/README.md`). Training commands (after the small generator/trainer edits; paths Windows Git Bash):

```bash
cargo build --release --manifest-path tools/tune/gen_value_pnd/Cargo.toml

tools/tune/gen_value_pnd/target/release/gen_value_pnd.exe --out tools/tune/data --name value_v4_greedy \
  --episodes 2000 --seed 600000 --jobs 8 --epsilon 0.0 \
  --model reference/pukey-ai/release-v9/model.pukey
tools/tune/gen_value_pnd/target/release/gen_value_pnd.exe --out tools/tune/data --name value_v4_val \
  --episodes 200 --seed 630000 --jobs 8 --epsilon 0.0 \
  --model reference/pukey-ai/release-v9/model.pukey
tools/tune/gen_value_pnd/target/release/gen_value_pnd.exe --out tools/tune/data --name value_v4_test \
  --episodes 300 --seed 640000 --jobs 8 --epsilon 0.0 \
  --model reference/pukey-ai/release-v9/model.pukey

tools/policy/.venv/Scripts/python.exe tools/tune/train_value_pnd.py \
  --data tools/tune/data/value_v4_greedy --out models/value_v4.rvw \
  --epochs 40 --batch 1024 --lr 1e-3 --hidden 64 64 \
  --round-uniform 1 --val-mod 7 --val-rem 6 --patience 8 \
  --device cuda --compare-v2 models/value_v2.rvw
```

The early-bucket oversampling, dedup/hash grouping, and dedicated val/test scorer are a small patch to `train_value_pnd.py` plus a scorer script (not present today); the command above is the current CLI. `REFLUX_VALUE_MODEL=models/value_v4.rvw target/release/value_probe.exe` shows the old fixed-seed probe (seeds 20000-20004), but it cannot select seeds; use the new val/test prefixes for AUC.

**AUC bar on held-out seeds.** Current: early one-life `p_nd` AUC **0.503 / 0.498**, overall val `p_nd` AUC **0.865**, overall `p_clear` 0.720. Required on held-out seeds only:
- **Minimum to wire in:** early one-life `p_nd` AUC **>= 0.60**, 95% CI lower bound > 0.55, calibration ECE < 0.05, Brier below the bucket base rate, predicted `p_nd` gap between actual `p_nd=0` and `p_nd=1` rows >= 0.20 (currently about 0.011).
- **Clearly working:** early one-life `p_nd` AUC **>= 0.65** (stretch >= 0.70), early one-life `p_clear` AUC >= 0.60, overall held-out `p_nd` AUC **>= 0.85**, on both the val and test prefixes separately. If early AUC stays < 0.60, do not wire it in.

---

## 5. Wire-up: where a working p_nd enters (no edit made)

**Where ValueNet enters now.** Default scope is pick-only and default leaf is `W` (`reflux.rs:145-220, 1311-1318`). `CampaignTurnValue::new` (`:1029-1078`) uses only two ValueNet scalars: `win_value = pc(next round, same lp) + beta*pnd`, `bust_value = pc(retry, lp-1, total_busts+1) + beta*pnd` (and `0.0` at `lp <= 0`). `beta` is `REFLUX_PND_WEIGHT`, default `0.0` (`:334-339`). `round_leaf_value` (`:1149-1178`) does not call ValueNet: it computes `bust_value + span * W(player wins this round)`. `predict` (`:1116-1119`) is used only in `win_leaf_value` for extra victory coins. The embedded default model is `models/value_v2.rvw`, which has no `p_nd` head; `value_v3` loads only with `REFLUX_VALUE_MODEL`.

**Leaf span weight is nearly a no-op for picks.** For single-slot picks, `delta = span * (W_a - W_b)` and `dp = delta/span = W_a - W_b`; any constant `beta*pnd` in `win_value`/`bust_value` cancels from `dp` and from the override gate. `REFLUX_PND_WEIGHT` only moves the pick through the coin-dependent clamp or the `bust_value >= win_value` clamp. That, plus the broken v3 head, explains the failed arms (`docs/BENCHMARKS.md:787-816`: base 465/339, +`PND_WEIGHT=0.05` 462/326, +0.10 464/331; global post-gate 459-463 clears, no gain). **Keep `REFLUX_PND_WEIGHT = 0.0`.**

**Where it should enter (ranked).**
1. **Narrow early one-life post-gate in `choose_pick` (`reflux.rs:1653-1688`).** This is the existing place where `p_nd` actually differences two actions. Formula: for a single-slot override, `s_solver = step(st, SelectGlass(best_slot))`, `s_actor = step(st, SelectGlass(actor_slot))`, `V(s) = p_clear(s) + 0.24 * p_nd(s)` (`0.24 = 6/25`, `DEFAULT_POST_W`, `:347-358`); keep the override only if `V(s_solver) + eps >= V(s_actor)`. Restrict the gate to `st.max_lp == 0 && st.lp == 0 && st.round <= 18` so it targets the loss class. Start `REFLUX_POST_GATE=0.01` and screen 0.005 / 0.01 / 0.02. It is a veto of overrides only; it cannot change Double-Fist pairs or actor-agreed picks.
2. **Action-level `t+1` scoring (D1-A / `T1Gate`)** if the goal is to change actor-agreed fatal picks and trick card play. `T1Gate::score_action` in `rollout_gate.rs:199-248` already implements pukey utility (`5*v_round + 0.5*v_rounds + 25*p_clear + 6*p_nd`, fatal bust -100, nonfatal -2); a `value_v3`-based version would substitute `p_clear + 0.24*p_nd` for the critic utility at `SelectGlass`/`TrickPhase` and compare next-turn states. This is the only path that can affect the 6/7 traced actor-pick deaths; the post-gate alone cannot.
3. **`REFLUX_LEAF=critic`** already uses pukey's `.pukey` critic heads with `W_ND = 6`, not `value_v3`; it is 4-5x slower and is not changed by a new `value_v3`.

**Gotchas.** `predict_pair` returns `p_nd = 0.0` for v1 files; the new model must be `.rvw` v2 with `w3_pnd`/`b3_pnd`. The post-gate calls `ValueFeatures::from_state` on a post-step `SelectGlass`/`TrickPhase` state, which is why Part 3 adds pick-phase rows. `total_busts + 1` in the leaf runs only when `beta > 0`; the post-gate does not increment `total_busts`. The coin cache keys only on `coins`. The post-gate applies only to single-slot non-Double-Fist overrides (`:1657`).

---

## 6. Proof numbers: pass bar on paired fresh seeds

Baseline computed from raw JSONs: fresh 512 = 70000:256 + 14000000:256. `reflux5` **472 clears / 371 zero-death**; `pukey-policy` **469 / 366**. Per 256: 70000 = 238/184 vs pukey 237/187 (discordant clears 10/9); 14000000 = 234/187 vs pukey 232/179 (discordant 12/10). The R1-18 `max_lp <= 1` loss class on fresh 512 is **16 seeds** (7 on 70000, 9 on 14000000); pukey is zero-death on 13 of those 16. Fixing 30% / 40% / 50% of the 16 would give about +5/+4, +6/+5, +8/+6 clears/zero-death.

Two-sided exact McNemar test used in the docs (`tools/tune/paired_eval.py:24-30`): `p = min(1, 2 * sum_{k=0}^{min(b,c)} C(b+c,k) / 2^(b+c))`, where `b`/`c` are the two discordant counts. Minimum net discordant clears for p < 0.05: net >= 6 with 0 opposite discordants (p = 0.031); >= 8 with 1 opposite (p = 0.039); >= 10 with 2 opposite (p = 0.039). A 256-seed set has only 7-9 seeds in this class, so 256 is a **screen**, not a significance test; 512 paired seeds is the first set where a 40-50% class fix can be significant.

**Recommended exact pass bar, new paired fresh ranges 500000:256 and 510000:256 (520000/530000 optional replication). Compare candidate and baseline on identical seeds; do not compare to historical counts.**

| Stage | Seeds | Clears | Zero-death | Early-loss class (R1-18, `max_lp <= 1`, reflux loses / pukey clears) | Extra |
|---|---|---:|---:|---|---|
| Screen | 500000:256 | **>= +3 net** over paired baseline | **>= +3 net** | **>= 30% fewer** (expected 7-9 -> <= 5) | no more than -1 clear outside the class |
| Confirm | 500000:256 + 510000:256 | **>= +6 net** over paired baseline | **>= +5 net** | **>= 30% fewer** (16/512 -> <= 11/512) | two-sided McNemar **p < 0.05** on clears; gain concentrated in the class (>= 4 of the 6 net clears come from it) |

**AUC bar for the same change:** on held-out seeds, early one-life `p_nd` AUC **>= 0.65** (minimum to wire >= 0.60 with 95% CI lower bound > 0.55), early one-life `p_clear` AUC >= 0.60, overall `p_nd` AUC >= 0.85, calibration ECE < 0.05, and predicted `p_nd` gap between actual `p_nd=0` and `p_nd=1` rows >= 0.20. **Clearly working:** the 512-seed confirm row above passes both clears and zero-death bars with McNemar p < 0.05 on clears, and the held-out early-bucket AUC is >= 0.65.

---

## 7. What to do first and what bruhger12 must provide

**Do Part 1/3 first: fix the data before any model or wire-up work.** The `p_nd` head cannot be calibrated into a ranker while its training rows have an episode-level horizon, two policies mixed on identical states, no pick-phase states, duplicate rows, and no dedicated validation. The first concrete job is the small `gen_value_pnd` and `train_value_pnd.py` change plus the new greedy dataset above; then train `value_v4`, check the held-out early-bucket AUC bar, and only then wire it into the narrow early one-life post-gate.

**Needs from bruhger12:**
1. Approval for the small model-tool edits (not solver source): per-row `p_nd`, pick-phase rows, greedy-only `p_nd` labels, duplicate/hash handling, dedicated val/test split, and the oversampling/calibration flags.
2. A 2.5-3 h CPU/GPU window on the machine when the solver-chat benchmarks are not using all threads, to generate 2,500 episodes and train one model (the RTX 4070 is otherwise idle).
3. A decision on whether the new model should become the embedded default (`models/value_v2.rvw` is embedded today) or load via `REFLUX_VALUE_MODEL` for the first paired screens. Keep the default config unchanged until the pass bar is met.
---

## Making the t+1 estimate better: our N1 code, pukey's turn-2, exact trick ply, Bell guard, gate check, proof numbers, 2026-12-24 (after the p_nd fix section)

Read-only research. No solver source, `ui/`, or test edits. No builds, tests, training, or benchmark runs. The N1 promotion is the baseline for every idea here: `REFLUX_T1_GATE=1` (default on since 2026-12-24 afternoon), `REFLUX_T1_K=4`, `REFLUX_T1_MIN=0.0`, paired 1024 fresh seeds 210000-240000: **930 -> 962 clears (+32), 735 -> 761 zero-death (+26), clears McNemar p = 0.004** (`src/campaign/reflux.rs:571-600`, `docs/SOLVER.md:397-408`, `docs/BENCHMARKS.md` eighth phase).

### 1. What our N1 code does at t+1

**Where it fires.** `T1Gate` is on by default (`REFLUX_T1_GATE` default 1, `reflux.rs:571-573`). In `choose_pick` it fires only when all of these hold (`reflux.rs:1644-1667`):
- `danger_state(st)` is true (`reflux.rs:370-391`) = `lp <= 0` OR pending Doping OR Doping in hand with `player_alcohol*2 >= max` OR `player_alcohol + 6 >= max` OR `fam_alcohol + 15 >= max`.
- Not the first pick of a Double-Fist pair (`!double_fist_pair`, `reflux.rs:1531-1534, 1645`).
- The solver candidate is single-slot (`best.slots.len() == 1`) and its slot differs from the actor slot (`s_best != actor_slot`, `reflux.rs:1647`).
- On a result, T1 **replaces** the DP/margin decision and any rollout result: `want_best = diff >= t1_min` (`reflux.rs:1656`). `compare_slots` is called with slot A = solver slot, slot B = actor slot (`reflux.rs:1653`).

**What it expands.** Per compare, `k_pairs = 4` CRN pairs, 2 legs each (`rollout_gate.rs:177-301`). The per-pair seed is `seed ^ CRN_GAMMA*(k+1)` with `seed = round ^ turn_in_round ^ (s_best<<8) ^ actor_slot` (`reflux.rs:1649-1652`, `rollout_gate.rs:283-287`). Both legs clone the pick state, get the same `Rng`, and step their pick (`rollout_gate.rs:288-289`). Then `leg_score` (`rollout_gate.rs:210-248`) runs a loop:
- Terminal `cleared=true` or round increase: `W_ROUND + W_CLEAR + W_ND*[total_busts==0]`; terminal not cleared: `-W_BUST_FATAL` (`:215-224`).
- Player bust (`total_busts > root_busts`): `critic_utility(p_nd=false) - W_BUST_NONFATAL` (`:225-228`).
- Next turn (`turn_in_round > root_turn` and phase in `BoardReroll | TrickPhase | SelectGlass`): `critic_utility(p_nd=true)` (`:229-232`). Cap `T1_MAX_STEPS = 24` (`:166, :240`).
- Otherwise one `greedy_action` actor step (`:244-246`, `src/campaign/pukey.rs:104-110`).

Note: the leg plays the **rest of turn t with the greedy actor** (all phases), not only non-combat phases. The code comment at `rollout_gate.rs:159-160` understates this. The 24-step cap can also stop mid-turn and score a mid-turn state.

**Leaves.** `critic_utility` (`rollout_gate.rs:199-208`) calls `write_obs` on the real post-step simulator state, then one `infer_critic_one` returning `(v_rounds, v_round, p_clear, p_nd)` (`vendor/pukey-engine/src/cpu_infer.rs:1511-1536`), and returns `5*v_round + 0.5*v_rounds + 25*p_clear + (p_nd ? 6*p_nd : 0)` with constants `W_ROUND=5, W_ROUNDS=0.5, W_CLEAR=25, W_ND=6, W_BUST_FATAL=100, W_BUST_NONFATAL=2` (`src/campaign/critic_leaf.rs:86-91`). This is pukey's critic `p_nd`, not our `value_v3` `p_nd`; `DEFAULT_PND_WEIGHT=0.0` and `DEFAULT_POST_W=0.24` (`reflux.rs:334, 347-348`) are not used by T1.

**Forwards per compare.** 4 pairs x 2 legs = 8 legs, each with **exactly 1 critic forward** (some legs end at terminal with 0): **8 critic forwards per compare**. Actor forwards: one per greedy step per leg, max 8 x 24 = 192 per compare. No caching, no batching, no leaf dedup.

**Limitations.** Only two slots compared (top solver vs actor). One deterministic CRN line per pair, not a board expansion. No exact trick ply at t+1. Score mixes pick quality with the actor continuation. Ties (`diff >= 0.0`, 2-2 CRN split) go to the solver slot. T1 only runs on picks, never in `choose_trick` (`reflux.rs:1418`).

### 2. What pukey's turn t+1 computes that we do not

Vendored `reference/pukey-ai/main/crates/pukey-engine/src/search.rs` (v8-champion has the same gate/constants at shifted lines).

- **Gate.** `should_expand_second_turn` (`search.rs:815-825`): `lp == 0 || pending_doping_casts != [0;4] || player_alcohol + 6 >= max || fam_alcohol + 15 >= max || (player_alcohol*2 >= max && hand has TRICK_DOPING)`. Called at glass roots (`:1492`) and **trick-phase roots** (`:1533`).
- **One trick ply.** `MAX_TURN2_TRICK_PLIES = 1` (`:112`). `resolve_turn2_frontiers` (`:1451-1476`) copies the `turn2_queue` to `frontier_queue` and calls `resolve_trick_frontiers(..., 1, 24, enable_turn2=false)`.
- **Next-turn boards.** `post_cheer_node` (`:1100-1126`) deals all 4 deck patterns (`deal_stratified_next_boards`, `pukey-sim/src/state.rs:3328-3361`; weights 45/45/5/5), steps `AcceptBoard`, and enqueues `TrickPhase` states. `FamRuleSuggest` (`:1128-1140`) branches over belief-consistent fam outcomes (`state.rs:3402-3520`, up to 3) x 4 patterns, then advances to the trick frontier (`:1219-1254`).
- **Trick actions.** `trick_inner_candidates(..., is_last_ply=true)` (`:966-1024`): top 2 legal by actor log-prob after symmetry dedup, plus `EndTrickPhase`, `UseBellOfConfusion`, top slot in `12..15`, top slot in `9..12` and `18..21` plus `UsePukeyKiss`, `UseCoolOff`, top slot in `15..18` when board risk exists. `UseResettingShot` is excluded on the last ply. Not all legal actions: a short list.
- **Exact chance.** Each candidate uses `belief_trick_branches` (`state.rs:3055-3180`): most actions give 1 branch; `UseHeavenOrHell` gives 2; `UseDemon'sBlessing`, `UseCheck`, `UseBreakthrough` branch over belief worlds (deduped). `RESETTING_SHOT_INNER_K=3`.
- **After the ply.** `terminal_or_outcome_node` (`:749-809`) handles terminal/bust/round-win; `SelectGlass` goes to `expand_glass_decision` (`:1026-1064`, up to 2 extra picks then `post_cheer_node`); another `TrickPhase` is closed with forced `EndTrickPhase` (`close_trick_by_end`, `:1184-1202`); no t+2 recursion.
- **24-state cap.** `MAX_TURN2_FRONTIER = 24` (`:114`) caps the whole `turn2_queue` across root branches (`:1276-1450`). Over cap, items are picked round-robin by root and the excess becomes a `push_leaf` at its `TrickPhase` state (`:1313-1319`); it is not closed by `EndTrickPhase`.
- **Leaves.** Batched 4-head critic `(v_rounds, v_round, p_clear, p_nd)` with an obs-hash leaf cache (`eval_leaves_batch` `:2449-2537`, `LEAF_CACHE_CAP=131_072`). `eval_tree` (`:2355-2426`): `5*v_round*gamma^dt + 0.5*(rewards + v_rounds) + 25*p_clear + 6*p_nd - w_bust*bust`, `w_bust = 100` if `lp==0` else `2`, `p_nd=1` on a clean round win. Turn-2 context sets `charge_bust=false` (`:1461-1471`), so a bust at t+1 uses the outcome head with `p_nd=0` and `bust=0`.

**What pukey has that we do not:** (1) stratified turn t+1 boards (4 deck patterns) instead of one CRN line per leg; (2) one exact trick ply with max over short-listed trick actions and exact RNG/world branches; (3) glass-pick continuation after `EndTrickPhase`; (4) round-win/bust outcomes inside t+1; (5) fam-rule branching; (6) t+1 expansion at trick-phase roots too. Our T1Gate instead has CRN 4-pair solver-vs-actor dual slots; pukey's tree does not compare two slots this way.

### 3. Design: exact next-turn trick ply for our T1Gate

Everything stays in `src/campaign/rollout_gate.rs` (`T1Gate`), env parsing at `reflux.rs:571-600`. `compare_slots` signature unchanged.

**Placement.** In `leg_score` (`rollout_gate.rs:210-248`), at the next-turn branch (`:229-242`):
1. If `s.phase == Phase::BoardReroll`, step `Action::AcceptBoard` (always legal at BoardReroll, `pukey-sim/src/state.rs:1358-1362`, mirroring `advance_to_trick_frontier_into` `search.rs:1229-1236`). Re-apply terminal/round/bust rules; if not `TrickPhase`, keep the old critic leaf.
2. If the next-turn state is already `TrickPhase`, run one exact ply. If it is `SelectGlass`, keep the old critic leaf (do not expand the t+1 pick; that is D1-A / full turn-2).
3. At `TrickPhase`, get legal actions from `legal_action_mask` (`state.rs:1361-1402`). Candidate set: if legal count <= cap (proposed `REFLUX_T1_TRICK_CAP` default 6, clamp 2-8), use all legal; else use pukey's priority: top 2 by actor log-prob + `EndTrickPhase` (action 2) + `UseBellOfConfusion` (5) + top slots in 9-11, 12-14, 15-17 and 18-23 (action indices `pukey-sim/src/action.rs:93-178`). Drop `UseResettingShot` (8) on the last ply to match pukey (`search.rs:978`).
4. For each candidate, clone the `TrickPhase` state **with the same RNG** (single CRN stream), step it, and score the child with a shared helper `outcome_or_critic` using the existing constants and rules: terminal/round-win win formula, non-fatal bust `critic_utility(p_nd=false) - 2`, else `critic_utility(p_nd=true)`. The trick-phase value is the **max** over candidates (pukey's `Max` node, `:1384-1437`); ties go to first in priority order. Sort candidates deterministically.

**Cost.** Today: 8 legs x 1 critic forward = **8 critic forwards per compare**, plus <= 192 actor forwards. After: each leg adds 1 actor forward (only if candidates need log-prob ranking) + `C` steps + `C` critic forwards, `C` about 4-6 (typical 3-5 card hand, max 25 legal actions). So **24-48 critic forwards per compare** (3-6x today), plus about 8 actor forwards. Measured N1 cost: +2.18 s/episode on 1024 seeds (27,072 s -> 29,305 s, +8.2% wall); the +17% figure in `BENCHMARKS.md` was a pick-heavy 64-seed screen. Trigger count per episode is not logged; `T1Gate::stats()` exists (`rollout_gate.rs:195-197`) but is not printed. First build step: print `(evals, compares)` per episode in the `DBG T1` line (`reflux.rs:1656-1664`) behind debug to measure cost before the 256 screen. Rough estimate if compares are ~10^2 per episode: +15-30 CPU-s/episode on top of ~36 CPU-s/episode, about +40-80% wall; half with `K=2`.

**Risks.** Double-Fist at t+1 gives a `SelectGlass` child; score it directly, do not call `compare_slots`. Both-bust draw does not increment `total_busts` (same as now). Pending Doping/Bell/doping cards are ordinary trick actions in the legal mask; include them. Each candidate is one state clone + one step (same class as the existing clone at `rollout_gate.rs:288-291`). Deterministic if candidates are sorted. Critic inputs are real simulator states, so in-distribution.

**Combining with a working p_nd head later.** Keep layers separate. The exact-trick leaf uses **pukey's critic** `5 v_round + 0.5 v_rounds + 25 p_clear + 6 p_nd` at the post-trick state; `6/25 = 0.24` already matches `DEFAULT_POST_W` (`reflux.rs:347-358`). Do not substitute `value_v3`/`value_v4` into this leaf yet: v3 early one-life `p_nd` AUC is ~0.50 (section above), v4 is not trained. After v4 passes the held-out AUC bar, the narrow early one-life post-gate (`REFLUX_POST_GATE`, `max_lp==0 && lp==0 && round<=18`, `V = p_clear + 0.24*p_nd`, `reflux.rs:1671-1705`) is where v4 enters; order in `choose_pick` is rollouts -> T1 -> post-gate -> bust gate, so the post-gate still vetoes a T1 override. Optional later variant: in the early one-life bucket only, score the post-trick child with `p_clear + 0.24*p_nd` from `REFLUX_VALUE_MODEL=value_v4` (needs v4 trained on `TrickPhase` rows, which Part 3 pick-phase rows provide). Steps: (1) exact trick ply with current critic, screen; (2) finish v4 data/training; (3) v4 post-gate; (4) only then the v4 leaf swap.

**Spec.** `REFLUX_T1_TRICK=0/1` (default 0 in first build so shipped N1 default does not change), `REFLUX_T1_TRICK_CAP=6`. Reuse `REFLUX_T1_K`, `REFLUX_T1_MIN=0.0`. Screen at `K=2` if cost is high, then confirm at `K=4`.

### 4. Design: narrow Bell-of-Confusion guard

**What Bell is.** `Name: "Bell of Confusion"`, `SkillItemID: 5` (`reference/pukey-ai/main/data/tricks.json:144-146`), active trick index 4 (`TRICK_BELL_OF_CONFUSION = 4`, `pukey-sim/src/state.rs:82`), action `UseBellOfConfusion` index 5 (`pukey-sim/src/action.rs:99, 123, 155`). Playing it sets `bell_of_confusion_active = true`, stores `bell_proc_pct`, consumes the card, and moves to `SelectGlass` (`state.rs:2078-2082`, `:1994-2001`). At Cheer resolution it rolls the proc %; on success the Fam makes **2** uniform random picks from remaining intact unopened glasses instead of **1** (`state.rs:2155-2172`). Procs are 50/70/90/100% by rank (`data.rs:64`). Usable only if enabled, not locked by fam rule, enough coins, `player_alcohol >= RankRequiredAlcohol` (rank 0 = 10; `tricks.json:151-156`), and an **unsealed** Bell in hand (`has_usable_active_trick`, `state.rs:1310-1340`). No unopened-glass requirement (`tricks.json:148-149`).

**Trigger state.** In `choose_pick` beside `danger_state` (`reflux.rs:1644-1645`):
```
st.player_alcohol + margin >= st.player_alcohol_max
  && (st.bell_of_confusion_active
      || st.hand.iter().any(|c| matches!(c.kind, CardKind::Active(k)
          if k as usize == TRICK_BELL_OF_CONFUSION && !c.sealed)))
```
`CardKind` is already imported (`reflux.rs:135`); add `TRICK_BELL_OF_CONFUSION` to the `pukey_sim::state` import (`reflux.rs:136-140`). `margin` default 6. Use `player_alcohol_max` (alcohol max), not `max_lp`. Include `bell_of_confusion_active` to see a Bell already played this turn; it resets next turn (`state.rs:1527`).

**Trigger rate.** Only per-pick debug logs with T1 on a fresh range are `tools/policy/runs/speed/pre-s1-4.err` (4 episodes, seeds 270000:4; 24,524 decisions, 3,647 turns) and `s1-4.err` (same 2,756 `DBG PICK` and 126 `DBG T1` lines; no `DBG TRICK`).
- 2,756 pick states; 295 (10.7%) pass the danger union. 126 picks (4.6%) reach a T1 compare (~31.5/episode); 67/126 override.
- Clauses on all picks: `lp <= 0` 95 (3.45%), `player+6 >= max` 23 (0.83%), `fam+15 >= max` 291 (10.6%); Femme-only adds 186 (6.7%). Doping-only lower bound ~37 (1.3%). No `lp==0`-only compares.
- **Bell in hand at pick is not printed** (`DBG PICK` prints only `hand_sum`). `mode=Bell` means Bell active (already used): 123/2,756 = 4.5% of picks (~31/episode). Estimate: Bell rank 0 needs alcohol >= 10, so a usable early Bell is already near max; if in-hand usable rate is the order of the 4.5% used rate, the guard fires on ~0.4-1.2% of picks, about 3-8 pick states/episode. Treat as order-of-magnitude, not measured. One debug counter would fix it.

**Cost.** With the one-ply option, about 8 x (4-5) = 32-40 extra critic forwards/steps per compare vs current ~8, i.e. 3-5x one compare, but only on guarded picks (a few per episode, vs ~31 compares/episode today). Small fraction of episode cost.

**Why narrow, edge cases.** Bell already active: include the flag. Multiple/sealed Bell: `.any(... && !c.sealed)` matches `has_usable_active_trick`. Coins/lock/threshold: let `legal_action_mask` decide. Double-Fist first pick already excluded. Both-bust handled by `leg_score` (`rollout_gate.rs:214-235`). Pukey's own search already includes Bell as a candidate at every trick root (`search.rs:945, 993`), so Part 3's exact trick ply covers the general case; the Bell guard is the narrow version.

**Spec.** `REFLUX_T1_BELL=0/1` (default 0), `REFLUX_T1_BELL_MARGIN=6`. Trigger at `danger_state(st) && bell_guard(st)`. Pass bar: screen `500000:256` net clears >= 0, net zero-death >= 0, and >= +2 net clears on the R1-18 `max_lp<=1` loss class; confirm `500000:256 + 510000:256` >= +4 net clears, >= +3 net zero-death, at least half the gain in the early-loss class, no regression outside. Because the trigger is rare, a McNemar p<0.05 bar on 512 seeds is not realistic for the Bell guard alone; judge it as an add-on to Part 3. Note the prior N2 Bell result: `REFLUX_BELL_MARGIN=0.05` overrides were flat (0 clear changes in 128 seeds, zero-death 91 vs 92).

### 5. Gate check: our t+1 gate vs pukey's gate

**The five trigger clauses match exactly.**

| Clause | Pukey (`should_expand_second_turn`, `search.rs:815-825`) | Ours (`danger_state`, `reflux.rs:370-391`) |
|---|---|---|
| Last life | `lp == 0` (`:816`) | `st.lp <= 0` (`:390`) |
| Pending Doping | `pending_doping_casts != [0;4]` (`:817`) | `pending_doping_casts.iter().any(|c| c != 0)` (`:372`) |
| Player near max | `player_alcohol + 6 >= player_alcohol_max` (`:818`) | same (`:383`) |
| Femme near max | `fam_alcohol + 15 >= fam_alcohol_max` (`:819`) | same (`:383`) |
| Doping at half max | `player_alcohol*2 >= max && hand has TRICK_DOPING` (`:820-825`) | same (`:373-377`) |

`lp` is a signed `i32` clamped to `0..new_max_lp` (`pukey-sim/src/state.rs:369, 1024, 2631`), so `lp <= 0` == `lp == 0` in reachable states. Both callers use the same `pukey_sim::ChallengeState`.

**So we miss no trigger clause.** What differs is **scope**:
- Pukey applies the gate at **two** root phases: `search_select_glass` (`:1492`) and `search_trick_phase` (`:1533`), and passes `enable_turn2` into the tree (`:1097-1128`). Our gate runs only in `choose_pick` (`reflux.rs:1644-1647`). `choose_trick` (`reflux.rs:1418`) never calls `danger_state` or `T1Gate`.
- Our gate also needs single-slot, not Double-Fist, `best.slots.len() == 1`, and `s_best != actor_slot`.
- Pukey's board-reroll fast path uses `enable_turn2=false` (`:1600-1630`), so the fast path does not expand turn 2.

**Cheap additions, in order:**
1. **No new trigger clause.** An extra clause (e.g. "lethal range") is not pukey's gate and has no evidence behind it. Keep `T1_MIN=0.0`, `K=4`.
2. **Danger gate on trick-phase decisions where solver and actor differ** (`choose_trick`, `reflux.rs:1418`). Cheap: state already in hand; pukey gates its trick root. Trigger rate not in logs (`DBG TRICK` = 0 lines in the speed logs); measure with one `REFLUX_DEBUG` run, or estimate from the pick-side 10.7%. Needs the Part 3 exact ply design (evaluating trick actions), and overlaps the Part 4 Bell guard.
3. **Double-Fist pair picks** (`!double_fist_pair`, `reflux.rs:1645`). Needs a new pair-comparison path, not a cheap trigger. Trigger rate not logged. Skip for now.
4. Not worth it: relaxing `s_best != actor_slot` (no decision change), changing `K` or `T1_MIN` (no evidence; `T1_MIN` 0.5-1.0 lost zero-death in the earlier sweep, doc lines 985-994).

### 6. Proof numbers on paired fresh seeds, and first pick

**Baseline verified from JSONs.** `tools/policy/runs/n1c-base-*-256.json` vs `n1c-t1-*-256.json` (210000-240000, 1024 seeds): 930/735 -> 962/761, clears McNemar p = 0.0041 (43/75 discordant), zero-death p = 0.184 (164/190). `benchmarks/raw/pukey-policy-2?-0000-256.json` same seeds: 932 clears / 745 zero-death; N1 leads +30 clears (p=0.0042). N1 measured cost: 27,072 s -> 29,305 s over 1024 episodes = +2.18 s/episode (+8.2% wall; 3.511 -> 3.667 ms/decision).

All candidates below compare **candidate vs current default (N1 on) on identical fresh seeds**. Reserved unused ranges: 500000, 510000, 520000, 530000 (256 each = 1024). Exact McNemar (`tools/tune/paired_eval.py:24-30`) needs net 6 with 0 opposite discordants for p=0.031, net 7 with 1 for p=0.039, net 8 with 2 for p=0.039. A 256 column cannot reach that credibly: 256 is a screen, 1024 is the confirmation set that matched N1's own promotion test.

**A. Exact t+1 trick ply (top pick).**
- Screen `500000:256`: >= +3 net clears, >= +2 net zero-death, no column-level loss, R1-18 `max_lp<=1` loss class not worse; record CPU-s/episode.
- Confirm `500000+510000+520000+530000` (1024): >= +12 net clears, >= +8 net zero-death, McNemar p<0.05 on clears, clears up on >= 3 of 4 columns; safe if net clears >= +8 with <= 2 opposite discordants. Cost: reject if > +30 CPU-s/episode or > 2x N1's cost (N1 is ~+2.2 s/episode; +30 CPU-s/episode is the rough estimate ceiling from Part 3, measure first with `T1Gate::stats()` in the debug line).
- Expected gain: pessimistic 0, central **+8 to +18 clears / 1024** (+2 to +4.5 per 256), zero-death +4 to +12. Reasoning: corrects the same decision set that gave N1 +32, but only on gated compares, and removes critic error rather than adding coverage.
- Cost estimate: +5 to +25% wall on top of current default (measure with the speed test).

**B. Narrow Bell guard.**
- Screen `500000:256`: >= +2 net clears and no zero-death loss; if not, stop. Expected gain +0 to +4 clears / 1024, high variance; trigger likely < 1-2% of picks (estimated, not measured). Cost very low. Prior N2 Bell overrides were flat (0 clear changes in 128 seeds). Do not spend 1024 on it alone.

**C. Cheap extra gate triggers.** Part 5 found no missing trigger clause; the only cheap scope addition is the danger gate on trick-phase decisions (trigger rate not logged). Expected +1 to +6 clears / 1024 if it covers part of the early loss class; near-zero cost.

**Order:** S1-S3 speed fixes first (A adds cost, so free budget first). Then screen **A** (and optionally the trick-phase gate scope if the debug run shows a real rate) while the machine is free. Run the `p_nd` retrain (2.5-3 h generator/GPU job, previous section) in parallel with A's design work, after S1-S3. Do not stack the narrow v4 `p_nd` post-gate and A in one test; measure each alone against the N1 default. Later, combine A and v4 cleanly: inside the t+1 leaf, use `p_clear + 0.24*p_nd` from `value_v4` as the utility instead of the critic's `p_clear`/`p_nd`, keeping the same 4 CRN pairs.

### 7. Top pick and pass bar

**Top pick: Part 3, one exact trick ply at t+1 in `T1Gate` (`REFLUX_T1_TRICK=1`), default off in the first build.** It attacks the place that just gave the only significant gain (N1: +32 clears, p=0.004 on 1024) and replaces the critic's t+1 estimate with the next turn's actual trick actions.

**Pass bar (candidate vs current default N1 on, paired identical seeds):**

| Stage | Seeds | Clears | Zero-death | Significance / extra |
|---|---|---|---|---|
| Screen | 500000:256 | >= +3 net | >= +2 net | no column-level loss; R1-18 `max_lp<=1` loss class not worse; measure `T1Gate::stats()` cost first |
| Confirm | 500000+510000+520000+530000 (1024) | >= +12 net | >= +8 net | McNemar p < 0.05 on clears; >= 3 of 4 columns up on clears |
| Promote default | 1024 | bar met | bar met | wall overhead <= 15% of current default (or <= +30 CPU-s/episode) and total still at or below pukey-policy |

Do not promote or change the default before the confirm bar passes. Keep `REFLUX_T1_GATE` default as is during the screens.
---

## Cutting the N1 t+1 cost: profile, cheap variants, exact-trick cost, speed projection, 2026-12-25 (after the t+1-better section)

Read-only research. No solver source, `ui/`, or test edits. No builds, tests, training, or benchmark runs. Baseline: N1 default (`REFLUX_T1_GATE=1`, `REFLUX_T1_K=4`, `REFLUX_T1_MIN=0.0`), paired 1024 seeds 210000-240000: base **27,072 s (26.44 s/ep v28.62 s/ep)**, N1 **29,305 s (+2.18 s/ep, +8.2% wall)**; clears **930 -> 962 (+32)**, zero-death **735 -> 761 (+26)**, clears McNemar p = 0.004. Fresh 512 baseline (`benchmarks/raw/reflux5-{70000,14000000}-256.json`): reflux5 **28.53 s/ep** (472/371); `pukey-policy` **24.92 s/ep** (469/366). **24.92 is the mean per-episode wall time** from `episodes_detail[*].wall_ms` (70000: 25.00 s, 14000000: 24.85 s), not CPU-seconds; job count is not recorded in those JSONs. `docs/IDEAS_PUKEY_STRATEGY_V3.md:1048` has the same number.

### 1. T1Gate profile (code + existing logs)

**One compare (`src/campaign/rollout_gate.rs:177-301`).** Gate: `danger_state(st)` (`src/campaign/reflux.rs:370-391`) plus `!double_fist_pair`, `best.slots.len() == 1`, `s_best != actor_slot` (`reflux.rs:1644-1667`). `k_pairs = 4`; each pair clones the pick state twice, gives both legs the same `Rng` (`seed ^ CRN_GAMMA*(k+1)`), applies slot A / slot B (`rollout_gate.rs:283-289`). Each leg runs `leg_score` (`:210-248`): terminal/round-win/bust rules first, stop at the next turn (`turn_in_round > root_turn` and phase in `BoardReroll | TrickPhase | SelectGlass`) or at `T1_MAX_STEPS = 24` (`:166, :240`), else one `greedy_action` step (`src/campaign/pukey.rs:104-110`). Leaf: one `critic_utility` = `write_obs` + `infer_critic_one` (`rollout_gate.rs:199-208`, `vendor/pukey-engine/src/cpu_infer.rs:1511`), utility `5*v_round + 0.5*v_rounds + 25*p_clear + 6*p_nd` (p_nd dropped on non-fatal bust, -2), -100 fatal (`src/campaign/critic_leaf.rs:86-91`).
- **Critic forwards per compare:** at most **8** (1 per leg; terminal/round-win legs cost 0, so typically 6-8). No cache, no batching.
- **Actor forwards per compare:** 1 per greedy step per leg, max 8 x 24 = 192, typical 8 x 1-2 (mean ~2.5-4 per leg by arithmetic below).
- **Other work:** 16 state clones per compare (2 in `compare_slots`, 1 per leg), `write_obs` and `legal_action_mask` per step. `leg_score` computes the mask and then `greedy_action` recomputes it (`rollout_gate.rs:243-245`, `pukey.rs:104-110`). `T1Gate::stats()` exists (`:195-197`) but is not printed.

**Fire rate (existing debug logs only).** `tools/policy/runs/speed/pre-s1-4.err` (seeds 270000:4, 24,524 decisions, 3,647 turns; `s1-4.err` has the same lines; `s2-4.err` has 126 `DBG T1` lines but 2,088 `DBG PICK` because S2 skips equal-signature picks): 2,756 `DBG PICK`, **126 `DBG T1` = 4.6% of picks**, 67/126 override (53%). Episode 270003 dies at round 3 (73 decisions); the other three have ~915 picks each. That is **~42 compares per full episode**, **31.5/episode averaged over the 4** (0.51% of decisions). The 1024-seed sets average 7,587 decisions/ep vs 6,131 here, so the fresh-set rate is likely **~35-40 compares/ep** (estimate; not logged on those ranges). Final `diff` values of the 126 compares: 30 exactly 0.0 (23.8%), 37 positive, 59 negative; median |diff| 0.04, only 20/126 >= 1, 14 >= 5, 11 >= 10, 7 >= 20 (1 utility unit = 0.04 of one `W_CLEAR = 25`).

**Time split of +2.18 s/ep.** Measured pooled 1024: wall 26.44 -> 28.62 s/ep, decisions 7,529.6 -> 7,803.6 (+274), ms/decision 3.511 -> 3.667 (+0.156).
- **Direct extra T1 work: +0.156 ms x 7,803.6 = 1.22 s/ep (~56%).** At 35-40 compares/ep that is **~30-35 ms/compare**.
- **Extra decisions (longer episodes from more clears/turns): 274 x 3.511 ms = 0.96 s/ep (~44%).** This is not T1 waste; it stays if the clears gain stays.
- Inside the ~30-35 ms compare: critic forwards 6-8 x 1.8-2.3 ms = **11-18 ms (~40-50%)**; actor walks the rest, **~13-20 ms (~45-55%)**, which fits 8 legs x ~2.5-4 greedy steps x 1.6-1.8 ms. Clones/write_obs/RNG overhead is small (<10%, ~1-3 ms/compare). Timing constants: critic ~1.8 ms (`docs/SOLVER.md:465`), 2.31 ms single in the batch test (`src/campaign/critic_leaf.rs:65-70`), actor ~1.6 ms (`benchmarks/diag/critic_leaf_report.md:93-94`, quoted in the SPEED section of the strategy doc). No per-compare timing is logged anywhere, so the split is arithmetic from the measured delta; mark it as an estimate.
- **Consistency with the old +17% figure:** `docs/BENCHMARKS.md:921-924` is total wall of a 64-seed screen with 4 arms in parallel at `--jobs 4` (466 s vs 400 s), under heavy contention and on a different seed mix; it overstates steady-state T1 overhead. The paired 1024 delta is +2.18 s/ep (+8.2%), and the direct compute part is only 1.22 s/ep (+4.6%).

### 2. Cheap variants to keep most of the clears gain

Baseline per compare: 8 legs, <= 8 critic forwards, max 192 actor forwards, direct cost ~30-35 ms; ~1.22 s/ep direct plus 0.96 s/ep extra decisions. Timings from the same sources as Part 1. Variants:

| # | Variant | Change | Trigger / share | Expected saving | Clear risk | Verdict |
|---|---|---|---|---|---|---|
| A | Fewer CRN pairs: `REFLUX_T1_K=2` | No code change; knob already parsed (`reflux.rs:599`). K=2 is the first 2 of the current 4 pairs (`rollout_gate.rs:284`). | All compares (100%) | **~0.61 s/ep** direct (50% of 1.22); K=3 ~0.30 s/ep | Medium: mean over 2 pairs is noisier; 2-2 splits that are 0.0 at K=4 become 1-1 ties (still `diff >= 0.0` -> solver slot), and other near-ties can flip. No K sweep exists in the doc. | **Test first** |
| B | Fewer greedy steps: cap `T1_MAX_STEPS` via `REFLUX_T1_MAX_STEPS` (default 24) | `const` -> env (`rollout_gate.rs:166, 240`). A capped leg already returns `critic_utility(p_nd=true)` on a mid-turn state (`:240-241`), so behavior is defined; only the scored state changes. | Only legs longer than cap. Mean walk ~2.5-4 steps/leg; distribution not logged. Cap 8: small; cap 6: ~0.1-0.25 s/ep; cap 4: ~0.25-0.4 s/ep. | Medium: capped legs score the critic on a mid-turn state with `p_nd=true` instead of start of t+1; critic was not trained for that target on those states. | Second; log a step histogram first |
| C | Early stop when legs separate: stop after pair 2 if pairs agree in sign and `|mean| >= 2.0` (or after pair 1 if `|d1| >= 25`) | In `compare_slots` loop (`rollout_gate.rs:281-294`). A "cannot be overturned" rule is not possible (one pair diff can reach ~+/-136: win leaf 36 vs fatal -100). | Only compares far from 0: 14/126 have `|diff| >= 5`, 11/126 >= 10; at most ~10% of compares -> saves <= 0.1 pair/compare. | Low at a high threshold, but small payoff: **~0.03-0.07 s/ep (more optimistic estimate ~0.3-0.55 s/ep if 50% stop after 2 pairs; likely nearer the low end)**. Do not stop on sign alone: 1-1 tie = 0 must not resolve early (the `T1_MIN` 0.5-1.0 sweep lost zero-death, doc lines 985-994). | Last; low payoff |
| D | State cache within a compare (and across): obs-hash -> critic values, LRU ~2048-4096 | In `critic_utility` before `infer_critic_one` (`rollout_gate.rs:199-208`); mirrors pukey's `LeafCache` (`reference/pukey-ai/main/crates/pukey-engine/src/search.rs:285, 316-356`) and `CriticLeaf`'s process-wide cache (`critic_leaf.rs:48-56, 253-257`). | Legs diverge after the pick; t+1 boards are mostly distinct. Terminal/bust legs already cost 0. Expect **low single-digit hit rate**; cross-compare hits also low. | **< 0.05-0.1 s/ep** (possibly 0). | Very low (same obs -> same value). Cheap; keep only if a stats counter shows hits. | Behind stats counters |
| E | Reuse the actor forward already computed | The root actor logits/action are already paid in `choose_pick` (`reflux.rs:1599-1609`); legs start from post-pick states, and T1 needs only the critic at the leaf, not actor logits. Nothing at the root is reusable. | n/a | ~0 | None | Close the question; not a win |
| F1 | Remove the duplicate legal mask in the leg | Call `greedy_action_masked` (`pukey.rs:115-129`) with the mask already filled and delete the extra `legal_action_mask` (`rollout_gate.rs:243-245`). | All legs | Small: **~0.03-0.06 s/ep** | None (identical actions/scores) | Safe cleanup; combine |
| F2 | Batch the 8 critic forwards | `infer_batch_critic` exists (`cpu_infer.rs:1939`), but batch <= `MIN_PAR_CHUNK = 16` falls to `infer_batch_critic_seq`, which loops `infer_critic_one` (`:1894-1928`). `pukey-blas` has no CBLAS on Windows: 2.29 ms/sample at batch 2, 2.47 at batch 12 vs 2.31 single (`critic_leaf.rs:65-70`). | n/a | 0 | None | Drop |
| F3 | Narrow the gate: drop the Femme clause from `danger_state` | `reflux.rs:370-391` | Femme+15 >= max is 291/2,756 picks (10.6%); Femme-only 186 (6.7%); among 126 compares Femme hit in 88. Could cut compares ~40-60%. | ~0.9-1.3 s/ep direct (at most) | Real: removes pukey-matching coverage. | Fallback only |
| F4 | Trivial hoists: reuse one obs buffer, skip redundant mask check in `compare_slots` when the caller already knows it (`reflux.rs:1644-1647`) | small | All compares | Tiny | None | Safe cleanup; combine |

**Recommended test order:** (1) **A: `REFLUX_T1_K=2`** (no code change, biggest cut, ~0.61 s/ep direct). Screen `500000:256` vs N1 default; confirm paired 512-1024. If K=2 loses clears, test K=3. (2) **B: step cap**, after logging the step histogram; test cap 8, 6, 4 each vs default, not stacked with A. (3) **F1 + F4** exact cleanups. (4) **D: obs-hash cache** with stats; keep only on measurable hits. (5) **C: early stop**; small payoff. (6) **F3 gate narrowing** only as fallback. Safe (same decisions, zero clear risk): F1, F4, D. Decision-changing: A, B, C, F3.

### 3. Exact trick ply at t+1: cost math and trimming

Design is in the previous section (lines 1897+, Part 3). Current compare: `8*(s*a + c)` with `s` actor steps/leg (mean ~2.5-4), `a ~1.6-1.8 ms`, `c ~1.8-2.3 ms`; 8 critic forwards and ~15 ms critic of ~30-35 ms direct compare. New: per leg at the t+1 `TrickPhase`, 1 actor forward for log-prob ranking (only when legal actions > cap) + `C` candidate clones/steps + `C` critic forwards. Extra per compare `8*(r*a + C*c)`, `r=1` if ranking is needed. Per episode at 31.5-40 compares (use 31.5 from the log; scale up by ~1.25 if 40):

| Case | Extra per compare | Extra s/ep at 31.5 compares | Gate total on top of 26.44 s/ep | % of N1 total 28.62 |
|---|---:|---:|---:|---:|
| K=4, C=3, no ranking | 45.6 ms | **+1.44** | 3.62 | +5.0% |
| K=4, C=3, ranking | 58.4 ms | **+1.84** | 4.02 | +6.4% |
| K=4, C=4, ranking | 73.6 ms | **+2.32** | 4.50 | +8.1% |
| K=4, C=6, ranking | 104.0 ms | **+3.28** | 5.46 | +11.5% |
| K=2, C=3, ranking | 29.2 ms | **+0.92** | 3.10 | +3.2% |
| K=2, C=6, ranking | 52.0 ms | **+1.64** | 3.82 | +5.7% |

So the full design at C=6/K=4 adds **+1.6 to +3.3 s/ep** on top of N1's +2.18 s/ep, taking total overhead to +3.8-5.5 s/ep over the pre-N1 default (26.44 s/ep). That is not affordable as designed: N1's own +2.18 s/ep is already most of the 3.6 s/ep gap between base reflux (28.53) and pukey-policy (24.92) on fresh seeds.

**Trims:**
- **Cap trick actions to 3 (`REFLUX_T1_TRICK_CAP=3`):** keep in order (1) top 1 legal trick action by actor log-prob, dropping `UseResettingShot` (action 8) per pukey's last-ply rule (`reference/pukey-ai/main/crates/pukey-engine/src/search.rs:978`); (2) `EndTrickPhase`; (3) first legal defensive card in priority: `UseBellOfConfusion` (5), `UseDoping` (6), `UseCoolOff` (4), `UsePukeyKiss` (7), then top slots in `9..11` (Check), `12..14` (Blessing), `15..17` (Breakthrough), `18..23` (HeavenOrHell) (`pukey-sim/src/action.rs:93-178`). With legal count <= 3, keep all legal sorted and skip the ranking forward (`r=0`). Cost C=3 = **+1.44-1.84 s/ep at K=4, +0.72-0.92 s/ep at K=2**. Risk: drops multi-card defensive lines; medium.
- **Prune branches below the gate:** no cheap alpha-beta bound exists per candidate. Cheap rule: run the plain 4-pair critic compare first (8 forwards); if `|diff| > 2.0` utility units, keep the current decision and skip the trick ply; only if `|diff| <= 2.0` re-run the legs with the trick ply. Extra cost only on near-threshold compares. Share not derivable from logs (`DBG T1` prints only final diff, and mean diff ranges about -10 to +6), needs a counter; likely a minority. Risk low if the band is generous; it refines close calls where N1's gain concentrates.
- **Share/batch across pairs:** batching critic forwards does not help on Windows (F2 above). Obs-hash cache does: children of RNG-free trick actions (`EndTrickPhase`, `UseDoping`, `UseBellOfConfusion`) are bit-identical across the 4 CRN pairs, and across the 2 legs when both reach the same t+1 state; upper bound 3 of 4 pairs served for deterministic candidates (~50-75% fewer critic forwards for those), conservative saving ~0.4-0.8 s/ep at K=4/C=3. Sharing legs between different compares is not possible (compares sit at different pick states).
- **Early stop of CRN pairs** (same rule as Part 2 C): if 50% stop after 2 pairs, gate cost drops 25% (~-0.55 s/ep at 2.18; less on direct cost); 75% stopped ~-0.8 s/ep. Fraction unknown.
- **Fewer greedy steps:** mean walk ~2.5-4/leg, so cap 8 saves little (~0.1-0.3 s/ep) and changes leaves (Part 2 B).
- **Reuse actor forward:** only skip ranking when legal count <= cap; the leg stops at t+1 before evaluating the actor there, so the ranking forward is new work. Small.

**Verdict:** do not build the trick ply at C=6/K=4 now. **Wait for the S1-S3 speed wins**, then build the trimmed version: `REFLUX_T1_TRICK=1`, `REFLUX_T1_TRICK_CAP=3`, `REFLUX_T1_K=2`, skip ranking when legal <= 3, add the `CriticLeaf` obs cache to `T1Gate`, log `stats()`. Expected extra over N1: **+0.7 to +1.3 s/ep (+2.5-4.5% wall)**. Measure with a 4-episode speed probe before any 256-seed screen. S1-S3 headroom from existing logs: 4-episode debug runs show mean episode wall 10.97 s pre-s1 -> 10.34 s s1 (-5.7%) -> 10.11 s s2 (-7.8% vs pre-s1); 16-episode pairs give -0.37 s/ep for s1 (-3.0%) and +8.5% (slower) for s2, likely machine contention; doc target ~-1.3 to -2.5 s/ep (`docs/IDEAS_PUKEY_STRATEGY_V3.md:1081-1087, 1152`). Treat the speed directory as noisy and unconfirmed; re-measure S1/S2 on a quiet machine.

### 4. Speed number from existing data

**Fresh-range scale** (base reflux5 28.53 s/ep, pukey-policy 24.92 s/ep; N1 raises fresh reflux by the paired 1024 delta +2.18 s/ep, or by the direct part 1.22 s/ep plus 0.96 s/ep extra decisions):

| Case | Fresh-range equivalent s/ep | vs pukey 24.92 |
|---|---:|---:|
| `pukey-policy` fresh 512 | 24.92 | — |
| base reflux5 fresh 512 | 28.53 | +3.61 (+14.5%) |
| N1 default on fresh (base + 2.18) | ~30.7 (28.53 x 1.082 = 30.9) | +5.8 (+23%) |
| base + Part 2 all worked (direct 1.22 -> ~0.3-0.5; 0.96 extra decisions stays) | **~29.8-30.0** | **+4.9 to +5.1 (+20-21%)** |
| base + Part 2 counted as cutting all of 2.18 to 0.5-1.0 (older estimate that ignores the extra-decision split) | ~29.0-29.5 | +4.1 to +4.6 (+16-18%) |
| base + S1-S3 only (doc estimate ~2.5 s/ep saved; 4-ep speed logs show only ~0.6 s/ep for S1) | ~26.0-27.9 | +1.1 to +3.0 |
| base + S1-S3 (2.5) + Part 2 all worked | **~27.3-27.5** | **+2.4 to +2.6 (+10%)** |
| base + S1-S3 + Part 2 + exact trick ply cap 3 at K=2 | ~27.9-28.3 | +3.0 to +3.4 (+12-14%) |

**Bottom line:** if every Part 2 item worked, N1's direct T1 cost falls from ~1.22 s/ep to ~0.3-0.5 s/ep, but the clears gain also adds ~0.96 s/ep of longer episodes (274 more decisions/ep). Fresh-scale reflux goes from ~30.7 to ~29.8-30.0 s/ep, still **~5 s/ep (+20%) slower than pukey-policy's 24.92 s fresh**. Even with S1-S3 landing at the doc estimate, reflux stays about **+2.5 s/ep (+10%) slower than pukey**; beating pukey on speed needs engine work (S7 / AVX2) or fewer decisions, because the shared actor/simulator dominates (~3.4-3.7 ms/decision for both agents). The speed directory's s1/s2 runs are noisy (16-episode s2 is 13.52 s vs base 12.46 s, likely contention), so confirm them on a quiet machine.

**What to measure to replace estimates:** add `T1Gate::stats()` (`evals, compares`) plus a per-leg step counter to a debug print (e.g. in the `DBG T1` line at `reflux.rs:1656-1664` or the episode summary), then run one 64-seed paired speed probe on an unused range at the same job count: record compares/episode, critic evals/episode, actor steps/leg, mean episode wall, ms/decision.

### 5. One change to try first, and the bar it must meet

**First change: `REFLUX_T1_K=2` (no code change; knob already exists at `reflux.rs:599`), plus the `T1Gate::stats()` / step-counter debug print so the next run is measured.** It halves the legs and critic forwards of every compare, the largest single saving (~0.61 s/ep direct, 50% of the direct T1 cost), and does not change any other path.

**Bar (paired identical fresh seeds, candidate K=2 vs current N1 default K=4, same job count):**
- **Speed:** on a 64-seed paired probe, mean episode wall must drop by **>= 0.4 s/ep** vs N1 default (expected ~0.6 s/ep; about >= 1.5% wall), and ms/decision must fall from 3.667 to **<= 3.59** (about half way back to base 3.511). Record compares/episode and critic evals/episode from the stats print.
- **Score screen (`500000:256`):** clears **>= N1 default - 1** and zero-death **>= N1 default - 1** vs the same-seed N1 default; no loss in the R1-18 `max_lp<=1` loss class beyond 1 seed.
- **Confirm (1024 paired seeds, 500000+510000+520000+530000):** vs pre-N1 base, keep **>= +24 of the +32 clears** and **>= +18 of the +26 zero-death**, clears McNemar **p < 0.05**; vs N1 default, clears and zero-death must not be lower by more than 2 (and not lower on both). If K=2 fails clears, test K=3, then keep K=4 and move to the step cap (after the histogram) and the F1/F4 cleanups. Do not stack K=2 with the trick ply or the p_nd post-gate in the same test.

---

## Speed after S1-S3: per-decision cost, cheaper critic, fewer decisions, pukey structure, ranked options, 2026-12-25 (after the N1 t+1 cost section)

Read-only research. No solver source, `ui/`, test or doc edits (except this section). No builds, tests, training, or benchmark runs. Baseline: default `reflux` with N1 (K=4), W leaf, v9 actor, S1-S3 in the default. **State:** clears lead +30 in 1024 seeds, p = 0.004; the K=2 lookahead cut failed its speed wall bar (`docs/BENCHMARKS.md:1115-1150`); both the `p_nd` head and cheap settings are closed. Speed is now a structural problem: on fresh 270000:16 (`--jobs 8`, 5 rounds pukey / 3 paired rounds reflux) `reflux` is **11,881 ms/ep vs `pukey-policy` 11,061 ms/ep (+820 ms/ep, +7.4%)**, decisions **6,120.8 vs 6,001.5**, ms/decision **1.941 vs 1.843** (measured; `tools/policy/runs/speed/time-pukey-r1..r5.json`, `time-s3b-r6..r8.json`, `time-final-r1..r5.json`; `docs/BENCHMARKS.md:1099-1110`).

**Gap split (arithmetic from measured delta):** **+220 ms/ep (27%)** is more decisions: +119.3 decisions/ep x pukey's 1.843 ms. **+600 ms/ep (73%)** is extra work per decision: +0.098 ms/decision x 6,120.8 decisions. S1-S3 removed 1,397 ms/ep (13,278 -> 11,881, -10.5%); S3 alone was neutral.

### 1. Per-decision time after S1-S3

Code facts: one root actor forward per decision for both agents (`src/campaign/reflux.rs:638-642, 715-720, 1601`; `src/campaign/pukey.rs:153-173`). The critic runs in **one place only**: `T1Gate::critic_utility` (`src/campaign/rollout_gate.rs:199-208`); the default pick-solver leaf is the cardless `W` DP table (`reflux.rs:1413-1425`, `src/value.rs`), with no neural forward. Macro leaf and post-gate are off by default. The solver runs on about 690 of ~857 SelectGlass picks/ep; S2 skips ~205 (832 of 2,920 SelectGlass steps on 270000:4, 28.5%, measured in `speed/s3b-dbg1.err`). Setup per solved pick: `build_turn_input`, `CampaignTurnValue::new` (2 ValueNet predictions, `reflux.rs:1143-1166`), `pick_candidates_dedup` (S3). No per-stage timer exists in the code; there is no `Instant::now` in the default path.

**T1Gate counts (measured, `T1Gate::stats()` via `DBG T1STATS`, debug round of 540000:64, K=4; `speed2/probe-k4-540000-64.err`, `docs/BENCHMARKS.md:1128-1131`):** 38.39 compares/ep, **237.73 critic forwards/ep**, **287.66 greedy actor steps/ep** = **525.4 forwards/ep**. Per compare: 6.19 critic evals, 7.49 actor steps, 8 legs, **0.94 actor steps/leg**. The legs are much shorter than the old 2.5-4 steps/leg estimate.

| Stage | Count/ep | ms/decision | s/ep | Status |
|---|---:|---:|---:|---|
| Shared baseline: root actor forward + obs/mask + simulator (what pukey also pays) | 6,121 decisions | 1.843 | ~11.28 | MEASURED (pukey total); root forward alone ~1.0-1.6 ms ESTIMATED (`benchmarks/diag/critic_leaf_report.md:93-94`, `docs/SOLVER.md:465`) |
| **T1Gate K=4 (reflux only): critic forwards + leg actor steps + clones** | 525.4 forwards (~8.6% of root forward count) | ~0.087-0.098 | **~0.53-0.60** | counts MEASURED; cost ESTIMATED, bounded by the 600 ms/ep measured residual (~1.0-1.15 ms/forward under jobs 8) |
| Exact pick solver + setup (reflux only), ~690 solved picks/ep | 690 solves | <= 0.02-0.05 | <= 0.1-0.3 | ESTIMATED (no timer; W leaf has no neural forward; fits inside the residual after T1) |
| Clones/write_obs/masks in T1 legs, misc | - | < 0.01 | < 0.05 | ESTIMATED, small |

**Dominant term: T1Gate.** It is ~75-100% of the 600 ms/ep reflux-only overhead, and at 0.53-0.60 s/ep it is ~65-73% of the whole 820 ms/ep gap. Inside the gate: critic evals 6.19 vs actor steps 7.49 per compare (~45% / ~55% of gate forwards); at documented single-forward times (critic 1.7-2.3 ms, actor 1.6-1.8 ms) those are 0.40-0.55 s/ep and 0.46-0.52 s/ep, which exceeds the jobs-8 residual, so the absolute split under `--jobs 8` is not resolved until a timer prints it. The pick solver is not the problem: with the `W` leaf it uses no neural net beyond two tiny ValueNet heads. **Reflux wall is ~95% work pukey also pays** (actor forward, obs, simulator) at reflux's decision count; only ~5% (600 ms/ep) is reflux-specific, and T1Gate is almost all of it.

**To replace the estimates:** add `Instant` counters, env-gated so the default path is unchanged, printed in `RefluxAgent::drop` next to `DBG T1STATS` (`reflux.rs:787-797`): `root_forward_ns`; `pick_ns` split into `setup_ns` and `solve_ns` (`reflux.rs:1565-1640`); `t1_ns` split into `critic_ns`, `step_ns` (`rollout_gate.rs:243-245`) and `clone_ns`. One `REFLUX_DEBUG=1` 4-episode run gives measured ms/decision per row.

### 2. Cheaper critic

The 4-head v9 critic (782,733 params; critic trunk 90.5%, heads 9.5% ESTIMATED; `docs/POLICY_TRAINING.md:26-27`, `vendor/pukey-engine/src/cpu_infer.rs:1511-1540`) costs **237.73 x 1.7-2.3 ms = 0.40-0.55 s/ep (ESTIMATED)** = 3.4-4.6% of wall and 49-67% of the 820 ms/ep gap. That is the hard ceiling for any critic-only change. All four heads feed `U = 5*v_round + 0.5*v_rounds + 25*p_clear + 6*p_nd` (`rollout_gate.rs:199-208`); `p_nd` is dropped only on non-fatal bust legs and shares a 387-param head with the other survival outputs. No quantized or SIMD kernel exists; actor and critic have separate weights (`cpu_infer.rs:723-740`), so nothing from the actor forward is reusable.

| Option | Change (files) | Saving s/ep (ESTIMATED) | Effort | Accuracy / clear risk | Verdict |
|---|---|---:|---|---|---|
| Fewer heads | skip `v_rounds` / lazy heads (`cpu_infer.rs:1511-1540`) | <= 0.05 | small | medium (drops a term of U) | Do not build |
| int8 critic weights | offline quantization tool + int8 matvec kernel + parity tests (`cpu_infer.rs:2032-2108`) | 0.20-0.27 | high, 1-2 days | medium: 24% of logged diffs are 0.0, median 0.04 (`IDEAS_PUKEY_STRATEGY_V3.md:2060`); value noise flips near-ties | Low priority |
| **Small gate-only critic** | train a small MLP (398-float obs or `ValueNet`-style features -> `U` or 4 heads) for t+1 states; wire into `critic_utility` behind an env flag | **0.38-0.53** | medium, ~1 day: ~300 gate states/ep -> ~5k from 16 seeds, label with critic U or MC returns (the v4 dataset work), train ~2 min GPU, wire, 4-seed debug check | medium-high: the gate decides on near-ties; the K=2 test showed small comparison changes moved 3 clears / 15 zero-death on 64 seeds (`BENCHMARKS.md:1135-1140`); a-net that adds clears can also eat the speed saving | **Only real critic cut; build after the cache probe; 256-seed screen mandatory** |
| Obs-hash cache in T1 | reuse `CriticLeaf` cache (`critic_leaf.rs:48-56, 265-311, 474-500`); `T1Gate` calls `infer_critic_one` direct (`rollout_gate.rs:203-207`) | 0.02-0.09 (likely low end; <= 0.35 at 75% hits) | tiny, ~15 lines + hit counter | none (bit-identical) | **Add now with the next T1 edit; measure hits** |
| Batched critic | `infer_batch_critic` (`cpu_infer.rs:1939-1978`) | 0 | - | none | Dead on Windows: `MIN_PAR_CHUNK=16`, below it a sequential loop; measured 2.29-2.47 vs 2.31 ms/sample (`critic_leaf.rs:65-70`) |
| Terminal/round-win/fatal legs | already skipped in `leg_score` (`rollout_gate.rs:217-233`) | - | - | none | Already in; 6.19 of 8 possible forwards/compare shows live legs only |
| Threads inside one compare | - | 0 | - | - | Workers already saturate with `--jobs` |

### 3. Fewer decisions

**Definition (same code for both agents):** `decisions` is every simulator step including forced single-action steps (`src/campaign/mod.rs:20-21, 62-63, 143-181`, `decisions += 1` at `:180`); forced steps bypass the agent (`mod.rs:163-166`). Both `reflux` and `pukey-policy` run inside the same `run_episode` and the agent returns one action per step (`reflux.rs:636`, `pukey.rs:153-176`). **So the 6,120.8 vs 6,001.5 gap is a trajectory difference, not a counting artifact.**

**270000:16 paired split (MEASURED, `time-final-r1.json` vs `time-pukey-r5.json`):**

| Group | Seeds | Reflux dec/ep | Pukey dec/ep | Diff/ep |
|---|---:|---:|---:|---:|
| Both clear | 11 | 8,106.0 | 7,958.2 | +147.8 |
| Outcome swapped (270006, 270007) | 2 | - | - | net +17.7 |
| Both lose | 3 | same | same | 0 (73/20/21) |
| All 16 | 16 | 6,120.8 | 6,001.5 | **+119.3** |

On the 11 common clears the diff is more turns: 1,198.8 vs 1,160.1 turns/ep (+38.7, +3.3%; 12.11 vs 11.72 turns/round), while decisions/turn is slightly lower: 6.762 vs 6.860. Arithmetic: +38.7 x 6.76 = +262, -117 from lower decisions/turn, net +148. So **~85% of the +119.3 is more turns on the same outcome, ~15% the outcome swap, 0% mechanical.**

**1024 paired seeds (MEASURED, `n1c-base/n1c-t1/pukey-policy-2?-0000-256.json`):**

| Agent | Clears/ZD | Dec/ep | Turns/ep | Turns/round | Dec/turn |
|---|---:|---:|---:|---:|---:|
| pre-N1 base | 930 / 735 | 7,529.6 | 1,103.7 | 12.197 | 6.822 |
| N1 default | 962 / 761 | 7,803.6 | 1,142.2 | 12.221 | 6.832 |
| pukey-policy | 932 / 745 | 7,370.7 | 1,077.9 | 11.876 | 6.838 |

N1 vs pukey: **+432.9 decisions/ep** = ~226/ep (52%) from more cleared rounds (93.46 vs 90.76 mean rounds, the +30 clears), ~214/ep (49%) from higher turns/round (12.221 vs 11.876), ~-7 from decisions/turn. The higher turns/round is almost all **pre-N1 base** (12.197 vs 11.876 = +0.321 turns/round, ~199 decisions/ep); N1 adds only +0.024. N1's own decisions cost is the extra cleared episodes: +274.0/ep = +38.5 turns/ep plus +0.024 turns/round.

**Decision mix (logs only cover SelectGlass):** on 270000:4, 2,920 of 24,524 decisions (>= 11.9%) are SelectGlass (2,088 solved + 832 S2 skips); T1 fires on 126 = 4.3%, 67 overrides = 2.3%. The other ~88% (TrickPhase, BoardReroll, Discard, Fam, Shop, forced steps) have no per-phase count, and reflux plays the same greedy actor as pukey there (`reflux.rs:719-776`).

**Can a rule remove decisions without changing picks? No.** One action is consumed per simulator step; the agent cannot merge or skip a step, and forced steps already bypass the agent. Skipping solver work (S2, S3) changes work, not decisions. The only lever is a different action sequence: play the actor at SelectGlass except the danger gate (removes up to ~214 decisions/ep on 1024, ~0.8 s/ep) — a policy change that changes picks and risks the N1 clears lead. **Decision reduction alone cannot beat pukey:** on 270000:16 the +119.3 decisions are ~232 ms/ep (28% of the 820 ms gap); on the 1024 set +432.9 x 3.667 ms = 1,587 ms/ep of a 6,222 ms/ep gap (26%), of which ~1.00 s/ep is N1's own clears gain. To replace estimates: add a per-phase decision counter in `run_episode` (`mod.rs`), debug-only.

### 4. Pukey structure that is cheap and we do not have

**The baseline we race has no structure to copy:** our `pukey-policy` is the pure greedy v9 actor — one `write_obs` -> `legal_action_mask` -> `infer_actor_one_tls` -> `select_greedy_action` per decision (`src/campaign/pukey.rs:103-110, 153-173`). It runs no search, no cache, no batching. All "pukey structural tricks" are in the upstream pukey-ai search (`reference/pukey-ai/main/crates/pukey-engine/src/search.rs`), which is not our baseline.

| Item | Upstream pukey | Our code | Saving (ESTIMATED) | Risk | Verdict |
|---|---|---|---|---|---|
| Batch critic leaf misses | `search.rs:2449-2537` | `rollout_gate.rs:199-208` single call; `cpu_infer.rs:19, 1894-1928, 1939-1978` | 0 on Windows (batch < 16 is a loop; 2.29-2.47 vs 2.31 ms/sample, `critic_leaf.rs:65-70`) | none | Skip |
| Obs-hash leaf cache (identity hasher, cap 131,072) | `search.rs:285-356, 2476-2530` | `critic_leaf.rs:48-56, 286-300, 468-500` has one (SipHash), but **T1Gate has none** (`rollout_gate.rs:199-208`) | 0.05-0.15 (hit fraction x 237.7 x 2.0 ms; <= 0.35 at 75%; up to 0.46 at 100%) | none (bit-identical) | **Build with hit counter** |
| Actor-output cache by (obs, mask) | `search.rs:518-535` | `pukey.rs:115-129` recomputes; S1 caches only the last root action | 0-0.2 critic-side; up to 0.47 s/ep at 100% hits (287.7 steps x 1.7 ms) | none (bit-identical) | **Same build, same counters** |
| One forward / symmetry for several candidates | `search.rs:1320-1340, 1463-1473, 1004-1030` | S3 `mask_swap_perm`/`masks_exchangeable` dedup (`src/solver.rs:2243-2268`), off where T1 can fire (`reflux.rs:1592`) | 0 | none | Already done; ours is stronger (joint-world test) |
| Smaller candidate list / caps | `search.rs:112-114, 829-887, 966-1024` | pick candidates = all legal slot sets (<= 3 singles or <= 3 pairs, `solver.rs:2275-2350`); no trick solve in default | 0 without changing picks | n/a | Skip: only 3 slots exist |
| Skip solver on actor agreement | only BoardReroll fast-exit (`search.rs:1597-1634`) and `legal<=1` (`:632-653`) | S2 `slot_signature` skip (`reflux.rs:660-701`, 28.5% of SelectGlass steps) | 0 without pick changes | high (solver overrides 5.8% of picks; N1 gain is on confident-but-wrong near-bust picks) | Skip |
| Duplicate mask in T1 leg | - | `rollout_gate.rs:243-245` computes the mask, then `greedy_action` (`pukey.rs:104-110`) recomputes it; S1 added `greedy_action_masked` | ~5-15 ms/ep | none | Safe cleanup, combine |
| S3 re-solve on override | - | `reflux.rs:1641-1650`; MEASURED 2,652 `DBG S3RERUN` of 15,793 `DBG S3 total` solves (16.8%) in `speed2/probe-k4-540000-64.err` | ~0.06-0.10 s/ep | equal-EV label exactness | Skip; S3 measured net neutral |

**Hit-rate question for the caches:** within a compare, the 4 CRN pairs start from the same pick state with different RNG seeds, and `resolve_cheer_and_advance` draws Fam's glass with the RNG (`vendor/pukey-sim/src/state.rs:2145-2177`), so t+1 boards often differ. When the Fam pick is forced, procs are 0, or the RNG draw lands on the same glass, pairs reach the same state. Cross-compare and cross-episode hits should be rare. Hit rate is not derivable from existing logs (only `evals` and `compares` are printed): add `hits` counters to `DBG T1STATS` and run the existing 64-seed probe once.

### 5. Ranked options and the first build

Saving is against the measured **+820 ms/ep** gap on 270000:16 (reflux 11,881 vs pukey 11,061). Effort is person-hours. Rate = expected net s/ep saved per hour, all ESTIMATED. All options keep the clears lead unless marked as a policy change.

| Rank | Option | Saving s/ep | Effort h | Risk to clears | s/ep per h | Notes |
|---|---|---:|---:|---|---:|---|
| 1 | **T1 obs + actor cache (reuse `CriticLeaf` obs hash), hit counters in `DBG T1STATS`, `greedy_action_masked` in `leg_score`** | 0.05-0.28 (0.01 for mask fix; cache depends on hits; ceiling ~0.8 if hits 100%) | ~2 | none, bit-identical | 0.03-0.14 | Exact; also measures the repeat share that decides how big the next step must be |
| 2 | **Distilled gate-only critic** (small MLP for `U` on t+1 states in `critic_utility`) | 0.38-0.53 | 6-8 (gen run ~0.5 machine-h + train + wire + screens) | medium-high; needs 256-seed screen + 1024 confirm | 0.05-0.09 | The only critic change that can take most of the 0.40-0.55 s/ep critic cost; the structural fix |
| 3 | Early stop of CRN pairs (stop after pair 2 when pairs agree in sign and `|mean| >= 2.0`) | 0.03-0.07 | 1-2 | low at high threshold | 0.02-0.035 | Small; only ~10% of compares are far from 0 (`IDEAS_PUKEY_STRATEGY_V3.md:2060-2073`) |
| 4 | Fewer decisions: actor at SelectGlass except the danger gate | ~0.3-0.5 on 16 seeds, ~0.8 on 1024 | 2-3 + screens | medium-high (policy change) | - | Not pick-identical; attacks the +214/ep turns/round from base reflux, not T1 |
| 5 | int8 critic weights | 0.20-0.27 | 8-16 | medium | 0.01-0.03 | Less saving, more work, more risk than rank 2 |
| 6 | S3 re-solve removal | 0.06-0.10 | 3-4 | low-medium | 0.02-0.03 | S3 was net neutral; not where the gap is |
| 7 | Fewer critic heads | <= 0.05 | 1 | medium | 0.05 | Drop a real term of U for noise-level saving |
| - | Step cap `REFLUX_T1_MAX_STEPS` | ~0 (legs average 0.94 steps) | - | medium | - | **Closed by the new stats: legs are short, no saving** |
| - | Batching, symmetry, candidate caps | 0 | - | - | - | Already done or dead on Windows |
| - | S7 `target-cpu=native` / AVX2 | shared with pukey | - | none | - | Lowers absolute wall for both; does not change the ratio |

**Honest ceiling for reflux-specific cuts:** ranks 1-3 can take at most ~0.8-1.1 s/ep in the best case (cache hits high, distilled critic accurate), which would reach or beat pukey on this 16-seed set; with low cache hits (10%) and an accurate distilled critic the gap shrinks from +820 to ~+300-350 ms/ep (+3%), still slower. Ranks 1-3 leave the shared actor/simulator cost untouched; to beat pukey by a wide margin on wall still needs shared engine speed (S7, both agents faster, ratio unchanged) or a decision-reducing policy change (rank 4, changes picks).

**First change to build: rank 1 — the exact T1 caches with hit counters.** It is the best saving per hour with zero clear risk, ~2 h, reuses the existing `CriticLeaf` obs cache (`critic_leaf.rs:48-56, 265-311, 474-500`) and `greedy_action_masked` (`pukey.rs:115-129`), and its hit counters tell us how much of the 525 T1 forwards/ep repeat. That result sets the size of the distilled gate critic that follows.

**Bar for rank 1 (same 540000:64 probe protocol as the K=2 test, `--jobs 16`, 3 clean paired rounds vs current default K=4 at 25,029 ms/ep and 3.218 ms/decision, 59 clears / 43 zero-death):**
- **Speed:** mean ms/ep must drop by **>= 0.25 s/ep** vs the current 25,029 ms/ep (to <= 24,779; about 1.0%) and ms/decision to **<= 3.18** (from 3.218). In the debug round, `DBG T1STATS` must show **cache hits >= 20% of critic evals** (>= ~48/ep at K=4) or **actor step hits >= 20% of steps** (>= ~58/ep). If hits are < 10% of evals and steps, stop: do not promote the caches on speculation, keep them only if they are free, and go to rank 2.
- **Clears:** the change is bit-identical, so there is no gain bar — **the bar is equality**: on the 64-seed probe clears stay 59 and zero-death stays 43, and on the `500000:256` screen clears and zero-death must equal the default exactly. Any difference is a cache bug, not a trade-off.
- **Follow-on (rank 2) bar, for reference:** same 64-seed probe, wall drop **>= 0.3 s/ep** vs default (<= 24,729 ms/ep) with clears >= default - 1 and zero-death >= default - 1 on `500000:256`; then 1024 paired seeds (500000+510000+520000+530000) must keep **>= +24 of N1's +32 clears** and **>= +18 of +26 zero-death** vs pre-N1 base, clears McNemar p < 0.05. Do not stack rank 1 and rank 2 in the same screen.

## Late-game teacher path: single-bust and one-life labels, 2026-12-25

Status: plan only. No source, default or training change. This is the teacher-data plan for the two
classes where the solver loses runs, after the fresh 512-seed proof on `590000:256 + 620000:256`.

### 1. Target classes and capture rules

Collect states from real rollouts, not synthetic boards. Tag each recorded decision with one class:

| Tag | Class | Evidence in the 1024-seed audit | Capture rule |
|---|---|---|---|
| 1 | `single_bust_early` (non-fatal bust, run still clears) | 60/143 single-bust seeds in R5-11 at `lp=1`; R9 alone 26; fatal pick is the actor's slot 140/143, `dp=0` on 138/143 | R5-11, `lp <= 1`, and (`p+6 >= pmax` or `f+15 >= fmax` or Bell in hand or turn >= 4) |
| 2 | `single_bust_late` | 83/143 in R27-99 at `lp=3` (55 in R81-99); 83/143 at turn > 10; 94/143 `p+6 >= pmax`; 84/143 with 0-1 cards; Bell 18.2% vs 7.7% baseline | R27-99, `lp >= 2`, and (`p+6 >= pmax` or `f+15 >= fmax` or Bell in hand or turn >= 10) |
| 3 | `one_life_early` (lost run) | 17/1024 gap seeds; 13/17 die on `lp=0` in R2-12; last pick actor 15/17, `dp=0`; only 1/16 last picks is an override | R1-18, `lp == 0`, `max_lp <= 1` |

Capture both `SelectGlass` picks and `TrickPhase` card plays: the bust follows an actor-agreed pick
in the actor's card play. Keep normal rows from the same episodes (for example 1 normal row per 2
class rows) as control and anchor data. The fatal classes are rare per step, so oversample class
rows instead of only generating more uniform episodes.

### 2. Teacher and generation

**Step 0, gate.** The current default teacher is at parity with the actor and is not a valid label
source. First pass the **teacher strength gate**: a candidate must beat the current default by at
least +2 clears and +5 zero-death on 256 paired training seeds (fresh range, never `590000` or
`620000`). Candidate order: (a) exact solver with a fixed zero-death-aware leaf and the `t+1`
danger gate (D1-A/N1); (b) offline pukey search on CUDA (Section 4). If neither passes, do not
generate teacher data.

**Step 1, harvest.** Use `tools/policy/gen` on training seeds disjoint from every eval range (for
example `650000:1024`; check unused first). Run the default/rollout policy and the base actor,
clone each decision state that matches a capture rule, and tag it `class.u8`. Store a pilot of
about 100 states per class first. For the CUDA teacher, save serialized state snapshots (seed,
RNG state, `ChallengeState`, step index) under the shard directory for batch labeling.

**Step 2, labels.** For every class row (all rows, not `--label-every 30`), store:
- `act.u8`: teacher action;
- `w.f32`: 1.0 if teacher == base actor, `--override-weight` (2.0) if it differs;
- `soft_idx.u8`, `soft_u.f16`: up to 3 candidates with utility `U = P(round win) + 0.24 * P(clean)
  + 6/25 * p_nd` or the matching pukey-normalized utility, converted to `pi* = softmax(log pi_0 +
  U/tau)`, `tau = 2` combat / `3` macro. The CUDA teacher can use pukey's own `U`; divide by its
  clear weight to keep the same scale.
- Normal rows stay actor-only (`soft_n = 0`, weight 1).

Pilot order: harvest 256 seeds, label 100 test states, train 1 shard, paired 64-seed screen; only
then scale to 1,024 seeds and 200k-500k class rows.

### 3. Storage in `tools/policy/data/`

Use the existing v2 shard layout unchanged (`obs.f16` N x 398, `mask.u64`, `act.u8`, `w.f32`,
`round.u8`, `lp.u8`, `busts.u8`, `phase.u8`, `soft_n.u8`, `soft_idx.u8`, `soft_u.f16`, `meta.txt`)
under `tools/policy/data/late_teacher_v1/<range>-<count>/`. Add two sidecars so existing loaders
still work:

| File | Type | Meaning |
|---|---|---|
| `class.u8` | uint8, N | 0 = normal, 1 = single_bust_early, 2 = single_bust_late, 3 = one_life_early |
| `max_lp.u8` | uint8, N | `max_lp` at the decision (needed to define `one_life_early`) |

`meta.txt` adds `class_counts=...`, `teacher=...`, `teacher_gate=<clears>/<zero_death>` and the seed
range. Size: about 0.8 GB per 1M rows; a 1M-row pilot is ~0.8 GB, the full 2M-row set ~1.6 GB.
Suggested layout: one shard per 256 training seeds, plus a merged 1-2M row shard for the trainer.

### 4. CPU/GPU needs and realistic time budget on this machine

Measured here: `reflux-pick` on 256 seeds, `--jobs 16` = 421.6 s wall (~26.4 CPU-s/ep); actor
21-22 CPU-s/ep; v2 generator smoke (`soft_smoke`: 4 eps, 31,391 rows, 1,017 labeled rows) = 138.9 s
wall (~0.38 CPU-s per labeled row at `cand_k=3`, `rollout_k=2`). RTX 4070 is available; CPU
simulator is the bottleneck.

| Stage | Resource | Time at 16 CPU jobs / RTX 4070 |
|---|---|---|
| Harvest 1,024 training seeds, default + actor | CPU, 13-16 CPU-h | ~50-60 min wall at 16 jobs |
| Label 200k class rows, local exact solver / t+1 gate | CPU, pilot 100 states first | ~1-6 CPU-h (4-25 min wall) if 20-100 CPU-ms/state |
| Label 200k class rows, v2 rollout soft targets | CPU, 0.38 CPU-s/row measured | ~21 CPU-h (~1.3 h wall at 16 jobs) |
| Train 1-2M rows, 2-3 epochs | RTX 4070 | ~2-6 min GPU (55 s per 1M rows per epoch measured) |
| Paired screens: 64 seeds / 256 seeds / 512 seeds | CPU, `--jobs 16` | ~3 min / ~13 min / ~26 min wall per candidate |
| **First pass, local exact teacher** | **~3-4 h wall** | harvest + labeling + training + screens |
| **CUDA pathway** | **1-2 days setup + 3-14 GPU-h** | WSL2 + CUDA/libtorch pilot, then label |

**CUDA path (only if CPU labeling is too slow or the local teacher fails the gate).** The CPU
full-search teacher is not viable here (>15 CPU-min/episode; 1,000 episodes >250 CPU-hours). On
the RTX 4070, use WSL2 Linux with the upstream pukey-ai search in offline label mode. Check
`nvidia-smi` in WSL2 first, then time 100-200 fixed class states: at 0.1-0.5 GPU-s/state, 100k
states cost 2.8-14 GPU-hours (~3-14 h wall, one GPU); at >=1 GPU-s/state, cut to 20k stratified
states or drop the path. The CUDA pass only labels saved class states; training stays in the
existing PyTorch trainer on the 4070.

### 5. Trainer consumption

`tools/policy/train_policy.py` / `train_soft.py` load the v2 files plus `class.u8`, initialise from
the v9 actor, and sample minibatches class-balanced: `one_life_early` 3x, `single_bust_early` 2x,
`single_bust_late` 2x, normal 1x (or equal mass per class). Class rows with `soft_n > 0` use the
soft KL target `pi*` plus anchor KL to the base actor (0.02-0.05); normal rows use the existing
actor anchor only. Split train/holdout by seed (90/10), not by row. Accept only if the student
beats the base actor on clears on both columns of a 256-seed paired screen without losing
zero-death; then run a fresh 512-seed paired proof on unused seeds. Keep every current default
and `ui/` untouched; no training run starts until the teacher passes Step 0.
## Cutting the two big rows further: pick leaf setup, T1 critic, T1 leg actor, missing pukey structure, ranked, 2026-12-26 (after the late-game teacher section)

Read-only study. No source, vendor, `ui/` or build changes. Numbers are from saved result files in
`tools/policy/runs/deltaclose/`; nothing was re-run. **MEASURED** = read from a saved JSON/profile
log; **ESTIMATED** = derived or projected, marked as such.

### 0. Data check before ranking (MEASURED)

The "+5.812 us/dec pick leaf setup" row comes from the older pre-split profile runs
`pv-reflux-pick-{1..4}.json` (5.73 / 5.70 / 6.04 / 5.78 us/dec, mean 5.812; same runs give
`t1_critic_fwd_ns` 2.89-2.99 and `t1_leg_actor_ns` 2.25-2.31, which match the stated split).
The newest saved profile of the current tree (`pv-e1-reflux-1.json`, `pv-e1-reflux-2.json`,
540000:64, 506,343 decisions, 43,071 pick solves) already splits and reduces this:

| piece of pick leaf setup (wrapped by `add_pick_value`, `src/campaign/reflux.rs:1931-1933`) | r1 us/dec | r2 us/dec | notes |
|---|---:|---:|---|
| `table_compute_ns` (W `ContinuationTable::compute`, `src/value.rs:85-195`) | 1.435 | 1.463 | 1,580 tables / 64 eps, 460-469 us each, ~24.7 tables/ep |
| `pick_net_ns` (ValueNet lookup + forward, `src/value_model.rs:535-602`) | 1.624 | 1.764 | 83,616 evals = 1.94 per pick, ~9.8-10.5 us each |
| `pick_prep_ns` (`round_start_state` + 72-feature build x2) | 0.078 | 0.081 | 0.47 us per feature build |
| remainder (struct, per-pick `Mutex<HashMap>`, `OnceLock`, cache hash) | 0.07 | 0.08 | |
| **total `pick_value_ns`** | **3.206** | **3.392** | |

`ContinuationCache::table` is process-wide (`src/value.rs:212-245`), so the 1.44 us/dec W-table
build is a **cold-cache cost of a 64-seed profile**. On a 4096-seed run the same ~1,580 keys are
built once and then amortize to about **0.02 us/dec (ESTIMATED)**. The remaining real per-decision
cost of this row on long runs is the ValueNet part (~1.6-1.8 us/dec today), plus prep.

Other measured profile facts used below (`pv-e1-reflux-1/2`, 540000:64):
- T1: 2,561 compares (40.0/ep, 5.9% of pick solves), 7,863 critic lookups (3.07/compare), 7,428
  misses, 8,897 actor-step lookups (3.47/compare), 7,394 misses. Critic obs-cache hit rate 5.5%;
  actor-step cache hit rate 16.9%.
- T1 per-forward cost on this build: critic ~265 us, actor ~154 us. `t1_compare_ns` = 1.235 ms per
  compare.
- Leg walk setup (`t1_compare_ns - t1_critic_ns - t1_leg_actor_ns - t1_leg_obs_ns`) = 0.066-0.070
  us/dec. The actor row is 97.5% forward time; leg plumbing is 2.5%.
- Pick solve after the promoted stack edits: 0.4304 s / 506,343 dec = **0.850 us/dec**, of which
  the pre-edit profile attributed ~80% to `continue_leaf_value`, ~10% to `best_discard_value`
  (`docs/BENCHMARKS.md:2301-2315`).
- Fresh 750000:4096 default: 192.62 us/dec, 1,504.34 ms/ep (stated). Pick setup 3.2 and T1 compare
  6.25 are 1.7% and 3.2% of that wall on a 64-seed profile; the +10 to +12 us/dec gap is the same
  order as these rows (DERIVED).

### 1. Pick leaf setup / ValueNet (+5.81 old, 3.21-3.39 now; MEASURED split)

What runs per pick: `decision_value` (`src/campaign/reflux.rs:1639-1665`) calls
`leaf_bounds_cached` (`:1294`, two `ValueFeatures::from_state` builds and two ValueNet
predictions through the per-episode `LeafPredCache` `:1249-1291`, unless round 99 / last life
skips one) and `CampaignTurnValue::new_with_bounds` (`:1374-1413`), which calls
`cont.table(w_pmax, w_fmax)` and allocates a per-pick `Mutex<HashMap>` and `OnceLock`. Mid-turn
Continue/Draw leaves are then a W-table read (`round_leaf_value`, `:1478-1513`); WinNow leaves use
`win_leaf_value` (`:1432-1464`), whose ValueNet call at `:1443` bypasses `LeafPredCache`.
ValueNet itself is 72->64->64->1 with SiLU: 128 scalar `exp()` calls, row-major weights (~36 KB
read per forward), stack activation arrays. `models/value_v2.rvw` on disk is version 1 (no
`p_nd` head), so the `p_nd` output term is already zero.

Byte-identical options:

| # | option | saving us/dec | exact? | pick risk | effort | where |
|---|---|---:|---|---|---|---|
| 1 | **Process-wide exact ValueNet prediction cache** keyed by all 72 feature bits (same verify-all-bits scheme as `LeafPredCache`), shared across episodes/threads; also route `win_leaf_value` (`:1443`) through it; add hit counters first | 0.5-1.7 EST (bounds 1.6-1.8); hit rate on 4096 seeds is unknown and likely lower | yes, if all 72 bits are compared and `(pc,pnd)` f64 bits stored | none if bit-compare kept; watch memory cap and lock contention | 1-2 h | `reflux.rs:1249-1291,1432-1464`; `critic_leaf.rs:265-311` pattern |
| 2 | **W tables precomputed / embedded per `(p_max,f_max)`** instead of running the DP at first use; exact f64 bits or checksummed decode | up to 1.44 on 64-seed screens; ~0.02 EST on 4096-seed runs (process-wide cache already amortizes) | yes if produced by the same `ContinuationTable::compute` and verified | none, keep compute fallback | 2-4 h | `value.rs:85-195,213-245` |
| 3 | Faster W-table DP (converge check, symmetric reuse, vector inner loop) | 0.5-1.0 EST if 2-3x faster; same cold-build caveat as #2 | only if arithmetic order kept; risky | medium for exactness | 2-4 h | `value.rs:122-190` |
| 4 | SIMD / pre-split weights for ValueNet and batch the 2 predictions per pick | 0.8-1.4 EST (constant-factor) | not automatic; must match scalar f32 order and prove bit-equality | low with a 4096-state bit dump | 3-5 h | `value_model.rs:535-602` |
| 5 | Reuse leaf bounds by a small root key (round/lp/coins/level/xp/souls) | <= 0.08 (feature prep only); the net call is the cost, so same as #1 | yes | none | 1 h | `reflux.rs:1303-1345` |
| 6 | Build `decision_value` after the S2/unsupported checks | < 0.02 | yes | none | 15 min | `reflux.rs:1840-1935` |
| 7 | Fixed bounds (span 1, bust 0) and apply gates in probability units | removes all 3.2 | **NO**: `solver_overrides` threshold is `margin * span` and solver clamps/EPS use absolute EV; override set can change | high near margin | - | reject |

Conclusion: on the real 4096-seed run the ValueNet forward (~1.6 us/dec) is the durable part of
this row. The only structural exact cuts are #1 (biggest, needs a hit counter) and #2 (a 64-seed
screen win only).

### 2. T1 critic forward (+2.981 us/dec stated, ~3.89 in `pv-e1` profile; MEASURED counts)

What runs per compare (`compare_slots`, `src/campaign/rollout_gate.rs:585-680`, `leg_score`
`:532-585`, `critic_utility` `:454-493`): K=2 CRN pairs -> 4 leg walks. Each leg steps the slot,
then walks the greedy actor until terminal/round win, new bust, or next turn; it returns a
constant on terminal/win/bust (bust calls `critic_utility(..., p_nd=false)`), else at next turn
calls `critic_utility` with `p_nd=true`. `critic_utility` writes 398 f32 obs, hashes them, checks
the process-wide `ObsCache` (`src/campaign/critic_leaf.rs:265-332`), and on a miss runs
`infer_critic_one` (`vendor/pukey-engine/src/cpu_infer.rs:1511-1540`): shared critic trunk, then
two head MLPs (`value_fc1/fc2` for `v_rounds`; `survival_fc1/fc2` for `v_round`, `p_clear`,
`p_nd`). Utility = `5*v_round + 0.5*v_rounds + 25*p_clear + 6*p_nd`. Actor and critic trunks are
separate weight sets. The default pick leaf is `W` (`reflux.rs:210`): the pick solver makes zero
critic calls, so there is nothing to reuse there.

| # | option | saving us/dec | exact? | risk | effort |
|---|---|---:|---|---|---|
| 1 | **One custom batched critic forward per compare**: let each leg return its pending t+1 obs (or constant), group up to 4 obs, loop weights once and accumulate each sample in the same `fma_parts` order; sum `sa-sb` in the same K-pair order | **1.0-1.8 EST** (up to 2.0 if weights read once per ~3 evals) | yes if byte-checked on a dump | low with a bit-equality test; keep cache counters, dump paths and K order | 0.5-1 day |
| 2 | Critic trunk weight layout / blocking / prefetch (constant-factor, overlaps current solver work) | 0.3-0.8 EST | only if each f32 dot order kept | low-medium | 0.5 day |
| 3 | Skip a compare when the two leg-1 post-step states are bitwise equal (diff = 0.0 exactly) | < 0.1 EST, frequency unknown — add a counter first | yes if checked bitwise | none if bitwise | 1 h |
| 4 | Existing `FullGateCritic`/compact gate short-circuit (`REFLUX_GATE_CRITIC=2`, default off) | up to ~2.5 on full hit | **NO**, changes picks | policy change | already built; measured losses (`docs/SOLVER.md:574-620`) |
| 5 | Dedup repeated t+1 states inside a pick | ~0 | yes | none | drop: CRN seeds give distinct draws; hit rate is already 5.5% process-wide |
| 6 | Reuse critic evals from the pick solver | 0 | - | - | drop: W leaf has no critic |
| 7 | Drop `p_nd` sigmoid on `p_nd=false`; cache the weighted scalar instead of 4 heads; cheaper lock/hash | < 0.05 total | yes | none | drop (1% of a forward) |

Note: the existing `infer_batch_critic_seq` is NOT bit-identical (up to 3.1e-5) and is not faster
per sample on Windows BLAS (`critic_leaf.rs:65-70`, `MIN_PAR_CHUNK=16`). Option 1 needs a small
custom matvec that reads the weights once and keeps the scalar accumulation order per sample.

### 3. T1 leg actor (+2.284 us/dec stated; MEASURED 2.33)

The row is the actor forward itself: 7,394 misses x ~154 us = 1.135 s / 64 eps. Setup is only
~0.066 us/dec (2.5%): 20,488 state clones, masks, outer obs, cache keys and locks all together.
One real waste: `leg_actor_action` (`rollout_gate.rs:499-522`) writes the 398-float obs to build
the key, then on a miss `greedy_action_masked` (`src/campaign/pukey.rs:115-129`) writes the same
obs again. Fixes, all small and exact:

| option | saving us/dec | basis | effort |
|---|---:|---|---|
| Single-legal-action fast path in `leg_score` (count legal while building mask, skip obs+forward when 1 legal; same shortcut `play_rollout` already uses `rollout_gate.rs:701-720`) | ~0.10 EST (0.05-0.20; add a counter first) | 3.59% of decision steps are forced; leg share not measured | 0.5-1 h |
| Pass the already-built obs into the actor forward (drop duplicate `write_obs`) | 0.004 MEASURED upper bound | 7,394 x 253 ns | 0.5 h |
| Remove one of the two state clones per leg (`compare_slots` clones, then `leg_score` clones again, `:620-625` vs `:532-540`) | <= 0.03 EST | inside 0.066 remainder | 0.5 h |
| Actor cache: `evict_quarter` instead of `clear()` on full (`:332-346`, cap 32,768), shard/thread-local to cut mutex under `--jobs 16` | <= 0.03 single-thread EST; more under 16 jobs | 16.9% hit rate already saves ~0.39 us/dec | 0.5 h |

No setup edit can move this row by more than ~0.1-0.2 us/dec. Fewer or cheaper forwards is a
policy change (Part 2 option 4, or a smaller actor model) and is out of scope for pick-preserving
work.

### 4. Pukey-style structure still missing: hand-independent Continue leaf

Grounded in the default configuration: `LeafKind::W` (`src/campaign/reflux.rs:210`),
`card_bonus = 0.0`, `hand_values = None`, `clean_alpha = 0.0`. Then `round_leaf_value`
(`reflux.rs:1478-1513`) reads only `W(p_max, f_max, p_alc, f_alc)` and adds
`card_bonus * cards = 0`; it never reads `leaf.hand` or `leaf.coins`. Yet
`continue_leaf_value` (`src/solver.rs:1083-1224`) enumerates the next-turn glass draws, merges
equal hands, loops over hands calling `value.value` (`:1191`), and when `n > hand_limit` runs
`best_discard_value` (`solver.rs:1037-1081`) over discard subsets. All of that is a no-op for
the default leaf.

- Saving: **0.55-0.75 us/dec ESTIMATED** (65-88% of the 0.850 us/dec pick-solve cost; 4.3-5.9
  ms/ep at 7,809.8 dec/ep). This is the pick-search row (+0.858), not the two big rows, but it is
  the largest exact structural cut found and is independent of the solver's current ValueNet/T1
  work.
- Build: add `TurnValue::hand_independent(&self) -> bool { false }` in `src/types.rs`, override in
  `CampaignTurnValue` as `hand_values.is_none() && card_bonus == 0.0`, forward in `DecisionValue`
  (`reflux.rs:1579-1604`). In `continue_leaf_value`, when true, build one `LeafState` with the same
  `you`/`femme` and return `value.value(Continue, &leaf)`; keep the old loop for cards/critic
  leaves. About 1-2 h.
- Risk: leaf value is mathematically unchanged. One ulp caveat: the current sum `sum p_i * v`
  over hands with `sum p_i` near 1.0 can differ from `v` by a few ulp, which can only matter at
  exact-EV ties (`dp == 0`, 55.7% of picks in `docs/BENCHMARKS.md:547`). Verify with a 0-byte
  action-dump diff.

Smaller grounded ideas: hoist per-call invariants in `cheer_accum`/`eval_terminal`
(`solver.rs:1120-1187,1227-1300`), 0.02-0.08 us/dec EST, 1-2 h, low risk. Reject: partial-world
bounds (only <=3 candidates, bound too wide), memoizing `round_leaf_value` (one array load already),
batching leaves (default leaf has no net), T1 equal-`slot_signature` skip (obs may not be
permutation-invariant, not provably exact), K=1 early stop (policy change), trick/board tricks
(default scope `reflux-pick` never calls them).

### 5. Ranking by saving per hour and risk, and first change

| rank | change | us/dec EST | effort | exact | risk | us/dec per hour |
|---|---|---:|---|---|---|---:|
| 1 | **Hand-independent Continue leaf fast path** (Part 4) | 0.55-0.75 | 1-2 h | exact except ulp at ties | low-medium, dump-verified | ~0.3-0.5 |
| 2 | **Batched critic forward per compare** (Part 2 #1) | 1.0-1.8 | 0.5-1 day | exact if byte-checked | low with bit test | ~0.15-0.3 |
| 3 | Process-wide ValueNet prediction cache + route `win_leaf_value` (Part 1 #1) | 0.5-1.7 (hit-rate dependent) | 1-2 h | exact | none if bits compared | ~0.3-1.1, but hit rate on 4096 seeds unknown; add counter first |
| 4 | T1 leg single-legal fast path + duplicate-obs removal + clone (Part 3) | ~0.10-0.15 | 1-2 h | exact | none | ~0.08-0.15 |
| 5 | W-table precompute (Part 1 #2) | 1.44 on 64-seed screens, ~0.02 on 4096 | 2-4 h | exact | none | screen-only; do not rank on the 64 profile |
| 6 | ValueNet SIMD / layout (Part 1 #4), critic layout (Part 2 #2) | 0.8-1.4 / 0.3-0.8 | 3-5 h / 0.5 day | only if order kept | low-medium | constant-factor; solver is already doing this |

**First change to build: rank 1, the hand-independent Continue leaf fast path**
(`src/solver.rs::continue_leaf_value` + `TurnValue::hand_independent` in `src/types.rs` and
`src/campaign/reflux.rs`).

Bar it must meet:
- **Pick identity (hard):** action dump on 540000:64 has 64 seeds, 506,343 action bytes, **0
  diffs**, and 0 per-episode outcome/decision diffs. If any diff appears at an exact-EV tie, it is
  not accepted as pick-preserving; restrict or stop. Check 750000:256 if time allows.
- **Speed:** clean paired single-thread repeat or `REFLUX_PICK_PROF=1` pick-solve timer shows pick
  CPU drop **>= 0.4 us/dec** (from 0.850 us/dec to <= ~0.48 us/dec, expected 0.10-0.35 remaining).
  If the measured drop is **< 0.2 us/dec**, stop and keep it only if it is free.
- **Clears:** no clears bar beyond equality; the change is value-preserving. Default must stay at
  its current 540000:64 result (60 clears / 50 zero-death in `pv-tabcount-summary.json`).

Rank 2 (only if rank 1 passes and time remains): the batched critic forward per compare. Bar:
byte-identical picks on 500000:256 and on 540000:64; `t1_critic_fwd_ns / decisions` drops from
2.981 us/dec to **<= 2.0 us/dec (>= 1.0 saved)**; if it drops < 0.5 us/dec, stop.

Open checks (not run): ValueNet prediction hit rate on 4096 seeds; leg single-legal share; bitwise
equality frequency of post-step states after the two compared slots; exact arithmetic order needed
for the custom 4-sample critic matvec.
