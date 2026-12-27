# How `reflux-solver` can pass pukey-ai — strategy notes v2

Status: research notes, 2026-12-24. No source files were changed. This file starts from the
facts in `docs/BENCHMARKS.md` and the fix chat's report, and replaces the open guesses in
`docs/IDEAS_PUKEY_STRATEGY.md` with concrete designs.

Sources read for this file:

- `docs/BENCHMARKS.md`, `docs/SOLVER.md`, `tools/tune/README.md`, `tools/tune/train_value.py`
- `src/campaign/reflux.rs`, `src/campaign/hand_leaf.rs`, `src/campaign/mod.rs`
- `src/solver.rs`, `src/value.rs`, `src/value_model.rs` (features and training notes),
  `src/bin/critic_probe.rs`
- `benchmarks/diag/diag_report.md`, `models/hand_values.json` (zero-weight placeholder at read
  time)
- `vendor/pukey-engine/src/search.rs` (full search), `vendor/pukey-engine/src/cpu_infer.rs`
- `reference/pukey-ai/main/README.md`, `reference/pukey-ai/main/docs/training-recipe.md`
- Fix-chat turn `d46c3139-3b5d-4604-9b0a-86f317d3d6ce` in thread
  `cloud:602f8e6f-928c-4304-8564-31793cc10400` (the diagnosis request; the ranked results are in
  `docs/BENCHMARKS.md`).

Honest note on cost: the first ideas doc quoted **~4 s/episode** for `reflux`. The newer
`docs/BENCHMARKS.md` measures **~21–23 s/episode on one core** for `reflux` and **~19–20 s** for
the pure actor (mean 22.7 s and 20.8 s, vs 19.8 s and 18.9 s; `reflux` is 12–13% slower than the
actor in wall time on the same job count). Treat 21–23 s as the current cost target. Quoted
pukey CPU search is **>15 CPU-min/episode** on this machine, so we still have a large cost
advantage, but it is about 10–40× per episode, not 200×.

## Where we are (facts)

- `reflux` is at parity with `pukey-policy`: **57/64** (seed 20000) and **58/64** (seed 9200000),
  **115 vs 116 clears over 128 paired episodes**. Zero-death 96/128 vs 95/128.
- The earlier 10–14 point gap came from **ties** (82.5% of divergences had `dp < 1e-4`: 18,154
  exact EV ties and 8,743 ValueNet-tie-break-only). It is fixed by (a) leaf value
  `bust + span * W`, (b) no `ValueNet` tie-break, (c) the solver overrides the actor only when
  `ev_solver - ev_actor > margin * span`, default `margin = 0.001`
  (`src/campaign/reflux.rs::solver_overrides`, `src/campaign/reflux.rs::choose_pick`).
- The exact trick search (`reflux-trick`, budgeted `reflux-search`) **lost clear rate at every
  budget**: 26/32 at 0 ms, 17/32 at 2 s, 5/32 at 5 s, 0/32 at 10 s, 0/32 at 30 s
  (`docs/BENCHMARKS.md`, 32 seeds of column 20000). A guessed `REFLUX_CARD_BONUS = 0.05` per
  active card raised survival (mean round 38 → 56.5 on 16 seeds) but still cleared 0/16.
- The current fix chat is adding a hand-aware leaf: `models/hand_values.json` and
  `src/campaign/hand_leaf.rs` (39-feature logit correction on `W`), a `REFLUX_LEAF` switch
  (`w` / `cards` / `critic`), and `src/bin/critic_probe.rs` (critic cost and sanity). At read
  time the hand weights are all zero and `LeafKind::Critic` is declared but not fully wired
  (`src/campaign/mod.rs` declares only `hand_leaf`). Do not treat those pieces as finished.

---

## 1. How to make search beat budget 0 once cards are valued

### 1.1 Is the problem the leaf, the depth, the SelectGlass branching, or the override rule?

**Main problem: the leaf.** This is proven by the data above.

- With plain `W`, a trick action that spends a card (Check, Double-Fist, Cool Off, Doping, etc.)
  and a trick action that keeps it get the same leaf value whenever they produce the same
  `(p, f, p_max, f_max, hand-size-max)`. `W` (`src/value.rs`) assumes no cards, no next-turn
  draw, no active rules, a fresh shelf and one free Change. So spending a card looks free.
  The solver then spends cards too early. A scalar bonus per card is better than 0 (mean round
  38 → 56.5) but it cannot tell a Check from a Double-Fist, nor a card held with full headroom
  from a card that would bust. The 0/16 result shows the scalar is not enough.
- Why `reflux-pick` hid this: only `SelectGlass` decisions were overridden. The leaf bug still
  existed, but picks change only the next few glasses, and the actor's trick play still kept the
  hand. The moment the solver controls `TrickPhase`, the hand-pricing error dominates.
- **Depth is second.** The exact solver already expands all card orders, all beliefs, next-turn
  draws, Doping livers, queued Checks, hand limit, Trick Tax and gauge within the turn
  (`docs/SOLVER.md` §2, `src/solver.rs`). Extra depth inside the turn will not fix a leaf that
  ignores what the turn ends with. What is missing is **value beyond the turn boundary**, i.e.
  the hand and rules in the next turn.
- **SelectGlass branching is not the bottleneck.** The solver branches over at most 3 slots and
  the belief worlds; picks are cheap (the pick-only hybrid costs ~12–13% more wall time than the
  actor). Picks only need the leaf fix to price the after-effect correctly. Pukey also dedups
  symmetric slots (`slot_signature` / `filter_symmetric_trick_actions` in
  `vendor/pukey-engine/src/search.rs`); our solver can copy that for speed, but it is not why
  search loses.
- **The override rule is a real secondary problem.** `solver_overrides` compares in units of
  `span = win_value - bust_value`, and the current leaf scale makes the trick phase very
  sensitive to small EV errors. Also, in `choose_trick` the actor baseline `actor_ev` is the
  solver EV of the actor's **first action with the solver's best follow-up picks**, not the EV
  of the actor's full policy. If the actor's first action is fine but the solver pairs it with a
  bad follow-up, or the reverse, the comparison is biased. Under a correct leaf the bias is
  small, but the margin must be re-tuned **per phase**, not copied from the pick phase.

### 1.2 Concrete design: leaf first, then pruning, then gate

Use three layers, in this order. Do not turn on trick overrides until layer A is measured.

**Layer A — Card-aware leaf (required).** Two candidates, already started by the fix chat:

1. **Pukey's 4-head critic evaluated on the real next-turn state.** This is the most principled
   leaf: the critic (`CpuNet::infer_batch_critic_seq` returning `v_rounds, v_round, p_clear,
   p_nd`, exposed in `vendor/pukey-engine/src/cpu_infer.rs`) was trained on the full game,
   including cards, rules, shop and tempo. Keep the solver's exact branch probabilities and price
   each `Continue` / `Draw` / `WinNow` / `Bust` leaf with the critic utility from `search.rs`:
   `U = 5.0*v_round + 0.5*v_rounds + 25.0*p_clear + 6.0*p_nd - w_bust(lp)*bust`, where
   `w_bust = 100.0` at `lp == 0` else `2.0`. The solver must build a real `ChallengeState` for
   each leaf (it already has `round_start_state`, next-turn hand from `LeafHand`, and the draw
   distribution), then call `write_obs` and the critic. Verify with `critic_probe`-style checks
   that the synthetic leaf observation matches the post-action observation the critic saw in
   training; do not assume it.
2. **Learned per-card logit correction on `W`** (`src/campaign/hand_leaf.rs`): fit the 39 weights
   on simulated data, then use `sigmoid(logit(clamp(W, 1e-3, 1-1e-3)) + sum w_j phi_j)`. This is
   cheap and deterministic and keeps exact `W` when the hand is empty. It can only capture
   first-order card and headroom effects; it cannot see shop, won coins, level-ups or tempo.
   Good as a fallback or blend, unlikely to beat the critic on its own.

Keep both behind `REFLUX_LEAF`; compare on 32 seeds per column, then 128, then 256 paired seeds.
Use the same gate for both so the comparison is fair.

**Layer B — Cut branching and depth so the solve stays cheap.** The exact trick solve currently
expands every legal card instantiation and every belief world until the 150k-state cap
(`DEFAULT_TRICK_NODE_LIMIT`). Late game it hits the cap and falls back to the actor, and before
the cap it costs seconds per decision. Copy pukey's pruning (`vendor/pukey-engine/src/search.rs`):

- `filter_symmetric_trick_actions`: collapse actions whose slot signatures are equal
  (`slot_signature`). Our solver has the same symmetry; dedup at the root and inside the tree.
- Root candidates only: actor top-4 prior actions plus `EndTrickPhase`, `DoubleFist`, `Bell`,
  `Doping`, `PukeyKiss`, the best slot per card family, and `ResettingShot`/`CoolOff` if any bust
  risk. Inside the tree, top-2 actor prior plus `End`, `Bell`, best Blessing, Checks and
  defensive cards when risk exists.
- Cap frontier states per ply (48 in pukey) and close the last ply by `EndTrickPhase`. Our
  solver's exact value is still used for every state it expands; pruning only removes low-value
  roots and repeats.
- Cache leaf critic values by an observation hash (pukey uses a 128-bit `obs_hash128` and a
  `LeafCache`, and batches misses with `infer_batch_critic_seq`). Our solver is single-threaded
  per decision; batch the leaf misses once per root instead of calling the critic per leaf.
- Keep the node cap and a **per-decision** budget. The current `REFLUX_BUDGET_MS` is per episode
  and cuts off late decisions; a per-decision cap plus the global cap keeps early and late
  decisions consistent and makes the search deterministic.

**Layer C — Gate and per-phase margin.** With a card-aware leaf, re-tune `margin` separately for
picks and tricks, on 128 seeds, and accept a margin only if it wins (or ties with better
zero-death) on both columns. Also fix the baseline: for trick actions, compute the actor's EV by
following the actor at the root and letting the solver choose the follow-up picks, and compare
with the solver's best root. Require `delta > margin * span` as now, and require the solver's
action to be different. If two root actions are within noise of the leaf (for example two
symmetric card uses), prefer the actor's action. Report how many trick overrides happen per
episode and their delta distribution before running long benchmarks; if overrides are rare and
small, the gate is doing its job.

**What "search beats budget 0" should look like.** A trick override should happen only when the
critic leaf says the hand change matters (for example, keeping a Check versus spending it) and
the exact solver says the expected round value is better by more than the margin. If a
card-aware leaf still gives 0/32 at 10 s, the answer is no: keep trick search off by default and
publish the negative result. Do not hide it behind a default budget.

---

## 2. Is distilling exact-plus-critic play the best route to beat the pure actor?

Short answer: **not first.** Distillation copies a teacher; it does not make a weak teacher
strong. Pukey's own numbers show this: their `TEACHER_512` policy is quoted at 90.05% (seed
20000, 2000 eps) and their distilled `STUDENT_256` at 89.95%; the student is slightly lower in
clear rate, but gains on zero-death (68.60% vs 59.90%) and Track-B Cliff rescue (85.35% vs
74.22%; `reference/pukey-ai/main/docs/training-recipe.md`). Search adds the rest: 96.88% on 64
eps.

So the order to beat the pure actor is:

1. **Build a teacher that already beats the actor.** The cheapest candidate is our exact turn
   solver + pukey's 4-head critic (Section 1), plus macro-phase critic lookahead (Section 5 of
   `docs/IDEAS_PUKEY_STRATEGY.md`, phases `BoardReroll`, `FamRuleSuggest`, `DiscardExcess`,
   `SoulShop`) and gated CRN rollouts where the critic is unsure. Our exact solver costs seconds
   per episode; pukey's search costs >15 CPU-minutes. That cost gap is the real advantage.
2. **Distill the teacher into a fast policy** only after the teacher is clearly above the actor
   (for example ≥ 2–3 points over the local actor on 256 paired seeds). Then distillation buys
   speed, stability and possibly better zero-death, not new skill.
3. **Iterate (self-play / policy iteration)**: collect episodes with the current best policy,
   label states with the teacher/search, refit critic and actor, repeat. This matches pukey's
   PVI (`training-recipe.md` §5): PPO foundation, then PVI rounds with round-uniform sampling,
   a snapshot bank of reachable states, 9-tree CRN twins, and a cliff benchmark for hard states.
   In a single-player game "self-play" means iteration against the simulator, not against
   another player.

### Setup on our fast simulator with the RTX 4070 and dual T4

- **Data generation (CPU, Rust):** our simulator is fast and pure Rust (`vendor/pukey-sim`).
  Generate training data for actor distillation on many seeds with the **teacher** (exact solver
  + critic, and later macro lookahead/rollouts). Store `(obs[398], legal_mask[48], teacher
  policy[48], critic heads, episode, round)` per decision. Sample **round-uniformly** (not
  step-uniformly): pukey's recipe notes ~97% of steps are R19–R99 but ~98% of deaths are R1–18,
  and uniform-over-steps starves early rounds. Add crisis states (low LP, early rounds, shop
  states) and a snapshot bank of reachable states, like pukey's `SnapshotBank`.
- **Targets:** for the actor, use the KL policy improvement target from the search utilities
  (`pi*(a) ∝ pi_0(a) * exp(U(a) / tau)`, with `tau = 2` for combat and `3` for macro, as in
  `search.rs::build_search_policy_traced`) instead of only the argmax. Pool symmetry-equivalent
  actions in the prior, as pukey does. For the critic, train the same 4 heads (`v_rounds`,
  `v_round`, `p_clear`, `p_nd`) with the same definitions (`training-recipe.md` §2).
- **Training (GPU):** the repo currently has **no actor trainer**. `tools/tune/train_value.py`
  only trains the 72-feature value MLP (`rtx4070` and `t4x2` presets, PyTorch DDP, bf16/fp16
  autocast). Two paths:
  - **Small policy MLP in PyTorch** on the 398-dim observation (for example
    `398 -> 256 -> 128 -> 48` with masked log-softmax): simplest to add next to `train_value.py`,
    trains in minutes on the 4070. This is a new project, not a small patch: a 398-dim
    observation with hierarchical action families needs care (masked log-softmax, symmetry).
  - **Pukey's own tch-rs pipeline** in `reference/pukey-ai/main` (`train`, `distill`,
    `distill-student`): reproduces their PPO + PVI + student pipeline. `TEACHER_512` peaked at
    4,670 MiB VRAM on a 4090; a 12 GB 4070 fits it but runs several times slower (their full run
    is ~2.5 h on a 4090). It needs LibTorch/CUDA setup and is Linux-oriented; this is a larger
    setup cost than the small-MLP path.
- **Dual T4:** `tools/tune/kaggle_dual_t4.ipynb` and the `t4x2` preset are only smoke-tested on
  CPU. Use the dual T4 for longer sweeps or larger MLP runs after a real 2-T4 job is verified.
  The 4070 is enough for the small policy and for the value/critic refits; the T4 pair is for
  scale, not for the first experiment.

### Honest limits

- Distilling exact+critic play will not reach pukey's 96.88% search unless the teacher is at
  least that strong. A policy trained only on `reflux-pick` decisions is just the actor plus a
  few pick changes.
- Our exact solver is exact only for its model (`docs/SOLVER.md`: Resetting Shot never rolls
  itself, reset multisets capped at 512, passive cards only via `hand_offset`, `belief.overridden`
  falls back to the actor). Before using it as a teacher, validate its outcome buckets against
  simulator rollouts and fix the largest mismatches. A wrong "exact" label teaches a wrong policy.
- Do not retrain a full PPO actor from scratch on the 4070 to chase v8's 95% policy. That is a
  reproduction, not a pass. Use pukey's released critic and our solver first.

---

## 3. How pukey's belief search likely reaches 96.88%

From `vendor/pukey-engine/src/search.rs` and `reference/pukey-ai/main/docs/training-recipe.md`:

1. **Exact belief tracker, not sampling.** `pukey-sim` keeps an analytical belief over
   consistent hidden drink worlds. Search branches with `belief_select_glass_branches`,
   `belief_trick_branches`, `belief_board_reroll_branches`, `belief_fam_accept_branches`,
   `belief_fam_change_branches`. Deferred Double-Fist / Bell of Confusion RNG rolls are branched
   at Cheer resolution, and a root CRN seed makes branches reproducible. This is close to our
   solver's exact belief enumeration, but it is in the simulator and covers every phase.
2. **Strong 4-head critic leaves.** Every leaf is a real `ChallengeState` evaluated by pukey's
   full neural critic (`infer_batch_critic_seq`), returning `v_round`, `v_rounds`, `p_clear`,
   `p_nd`. Leaves are cached by a 128-bit observation hash (`LeafCache`, cap 131,072) and missed
   leaves are batched. The utility is
   `5.0*v_round + 0.5*v_rounds + 25.0*p_clear + 6.0*p_nd - w_bust(lp)*bust`, with `w_bust = 100`
   on the last life and `2` otherwise. `p_nd` (clear with zero further busts) stays informative
   when `p_clear` saturates late. This is the main reason their search gains ~5–7 points over
   their policy.
3. **SelectGlass.** Exact world enumeration plus deferred Double-Fist/Bell proc branching over
   all legal slots, deduped by slot signature. For dangerous or low-life states
   (`should_expand_second_turn`: `lp == 0`, pending Doping livers, player near bust, Fam near
   bust, or Doping in hand with high player alcohol) it also expands the **next turn**: stratified
   next boards (`deal_stratified_next_boards`), then one fast trick ply at turn t+1. This is a
   cheap hand-aware lookahead beyond the current turn.
4. **TrickPhase.** Root candidates: actor top-4 prior actions plus `EndTrickPhase`,
   `DoubleFist`, `Bell`, `Doping`, `PukeyKiss`, the best slot per family, and defensive cards
   when bust risk exists. Tree: 4 plies total (root + 3), frontier capped at 48 per ply (ranked
   by root index), inner candidates limited to top-2 prior plus `End`, `Bell`, best Blessing,
   Checks and defensive cards. On the last ply, actions close through `EndTrickPhase`. Not the
   full card space: the tree is approximate, but the leaf critic prices the hand it leaves.
5. **BoardReroll.** Accept vs a 2-step reroll DP over 4 pattern-stratified boards, each followed
   by 2 trick plies. Fast exit: if the actor is confident in Accept and the accepted board has
   zero bust risk over the 2-ply escapes, skip the paid reroll tree.
6. **FamRuleSuggest.** Accept vs analytical top-6 `ChangeFamRule` proposals, each followed by the
   same accept-board analysis and 2 trick plies.
7. **DiscardExcess.** Exact mandatory-discard dominance when a card count exceeds the hand limit,
   else exact kept-multiset enumeration (up to 64 multisets), with next-turn danger lookahead
   when a Fam rule is pending or a draw could bust.
8. **SoulShop.** All valid purchase subsets (≤8), each followed by stratified next-round boards
   and a critic leaf; Pareto-undominated subset credit avoids mixing weak offers into multi-buys.
9. **Policy improvement for distillation.** Decision = `argmax U(a)/tau + log pi_0(class(a))`
   with phase temperature (2 combat, 3 macro). The resulting KL-regularized policy `pi*` is the
   distillation target, not just the argmax. Symmetry-equivalent actions share pooled priors.

**Why it reaches 96.88%.** A trained actor at ~90–95% policy plus a strong critic, exact beliefs,
a hand-priced leaf, 4 trick plies, and macro lookahead. The 96.88% / 98.44% numbers are on 64
episodes (62/64 and 63/64): one or two episodes, so read them as "about 96–98%", not as exact.
The recipe also says failures concentrate in R1–26, so macro and early-round decisions matter.

**What to copy:**

- Their leaf contract: real next-turn `ChallengeState` → 4 critic heads → utility. We have the
  critic inference in `CpuNet`; we need matching observations (verify with `critic_probe`).
- `LeafCache` + batched critic calls, `slot_signature` symmetry dedup, root/frontier candidate
  pruning, adaptive turn-2 lookahead, macro-phase lookahead, CRN branching, 4-head targets,
  round-uniform sampling.
- Their utility weights and KL target for any distillation.

**What we can beat:**

- **Turn arithmetic.** Our solver enumerates the entire turn exactly: every card order, Doping
  livers, Resetting Shot (with caveats), Trick Tax, gauge, next-turn draw distribution, hand
  limit and discard choice. Pukey's tree stops at 4 plies and prunes by actor prior, so it can
  miss a deeper combo or a rare branch. On trick/pick turns where the action value is dominated
  by the current turn, our solver is strictly more accurate for the same leaf.
- **Cost.** Our exact turn solve is seconds per episode; pukey's CPU search is >15 CPU-minutes.
  That lets us run 256–1024 paired seeds, hundreds of thousands of teacher labels, and gated
  rollouts that pukey cannot afford.
- **Exact Change odds.** `change::analyze_with` enumerates shelves with repeated-Change DP; our
  solver can price each shelf exactly.
- What we must first fix to actually beat them: the leaf (critic or learned hand value), the
  documented solver approximations (Resetting Shot self-roll, `belief.overridden` fallback,
  passive cards, state translation), and the gate margin per phase.

---

## 4. Exact and precomputed reductions for the late game

"Late game" means rounds ~50–99: both alcohol maxima are large, Femme's max reaches 258+, hands
have up to ~7 cards (active tricks + livers + Bad Buzz), and many belief worlds survive. The
solver has only 3 glass slots (that is fixed), so the blowup is from **cards, belief worlds and
hand draws**.

### 4.1 Exact reductions that keep the solve fast

1. **`W` table is already exact and tiny.** `ContinuationTable::compute` (`src/value.rs`) is a
   backward DP over `(p_max, f_max)` with a scalar fixed point for the draw rematch. One table is
   `p_max * f_max` doubles: 15×258 is ~31 KB, 99×258 is ~204 KB, and it is cached per
   `(p_max, f_max)` by `ContinuationCache`. Compute on demand; do not embed unless startup time
   matters. The caches are per agent and already shared across turns.
2. **Card-aware leaf as a logit correction (tractable exact-ish).** Adding a full hand to `W`
   would multiply the state by all hand multisets and draws: far too large for an exact table.
   `hand_leaf.rs` instead uses 15 card counts + 24 count×headroom interactions (39 features) and
   a logit offset on `W`. It is cheap (39 multiply-adds) and exactly reduces to `W` for an empty
   hand. Extend it only with features that matter for next-turn value (per-card headroom
   interactions already present; add house-special/rule flags if data supports them). Train on
   simulated next-turn states rather than on full episodes: label each `(p, f, maxes, hand,
   rules)` state with many CRN rollouts.
3. **Critic leaf on real next states (recommended).** The critic folds cards, rules, shop, coins
   and level into one forward pass. It is not exact, but it is far more informative than any
   hand-crafted per-card table, and it is trained on the full campaign.
4. **Symmetry + memoization inside the solver.** Canonicalize states by slot signature
   (belief distribution, intact/opened, multiplier, first-pick flag) before memo lookup; dedup
   symmetric root candidates. `eval_trick` already memoizes on `TrickKey` and `eval_pick` on
   `PickKey`; symmetry canonicalization shrinks both. Bubble-up `hand_limit` discard choices:
   `best_discard_value` maximizes over discard leaves; when cards are identical or dominated
   (for example discarding a strictly worse card), prune before calling the value function.
5. **Fix or bound the two known model gaps.** Resetting Shot self-roll is a small cycle: solve
   as a fixed point over hand multisets (or raise the 512-multiset cap). `belief.overridden`
   states (after Heaven or Hell, smashed glasses, requirement offsets) currently fall back to the
   actor; either extend the solver state to represent them or mark them explicitly and report
   coverage. An exact solver that silently reverses to the actor is hard to audit.
6. **Precomputed tables that are worth embedding?** Very few. `W` is fast to compute. The value
   model (`models/value_v2.rvw`) is embedded via `include_str!`. A larger obs-based critic or
   policy can be embedded the same way if its size stays reasonable (a 400k-param MLP is ~0.8 MB
   f16; the 6 MB `.pukey` file is already shipped separately). Full campaign value is not
   tabulateable: 99 rounds × levels × souls × coins × hands × rules × beliefs is astronomical;
   keep campaign value learned.

### 4.2 Keeping per-episode cost near the current ~20 s

- Current cost: `reflux` is ~21–23 s/episode on one core, actor ~19–20 s; the pick-only solver
  adds 12–13% wall time. Trick search is the expensive part (it hit 150k states and GBs before
  the cap). So any new leaf must be **batched and cached**.
- Copy pukey's `LeafCache` pattern: hash observations, evaluate misses in one
  `infer_batch_critic_seq` call, cache across turns of an episode. In `reflux.rs`, the leaf
  value is called inside the solver's recursive `Value` calls; calling the critic one leaf at a
  time would be slow. Either (a) collect leaf states during a solve and batch-evaluate them, or
  (b) keep a per-episode observation cache and batch misses at the root.
- The solver already computes exact outcome leaves in bulk for picks (`cheer_accum`), so batching
  is natural there. For trick roots, evaluate the top root candidates only (Section 1, Layer B).
- Keep `REFLUX_NODES` and add a per-decision node/time cap; cap per phase; fall back to the actor
  on cap. Parallelize over episodes (already done with `--jobs`); do not add threads inside one
  episode unless needed.
- Budget rule: if the critic leaf makes the pick-only hybrid slower than ~1.5× the actor on the
  same job count, trim candidate roots before accepting it. Report wall s and decisions/episode
  with every benchmark, as `docs/BENCHMARKS.md` does now.

### 4.3 What stays approximate (be honest in docs)

The turn inside the solver is exact for its model; the campaign value is always approximate.
`WinNow` does not simulate level-ups/XP or shop purchases; `Bust` retries the round with one life
fewer; Resetting Shot never rolls itself; passive cards only affect `hand_offset`; synthetic
leaf states reset rules/board/free Changes. Any table or critic leaf inherits these gaps. Fix
the biggest ones (Resetting Shot, overridden beliefs, state translation) before claiming exact
superiority over pukey.

---

## 5. Experiment queue after the current fix chat ends

Ordered by expected gain toward beating pukey's policy and their 96.88% / 98.44% search. Decide
on paired seeds; smoke on 32, decide on 256 per column, report on the published ranges.

| # | Experiment | Expected gain | Cost | Why / decision rule |
|---|---|---|---|---|
| 1 | **Finish the fix chat's hand-aware leaf comparison** (cards logit vs pukey 4-head critic on real leaf states) | High | Low–medium | Already in progress. Keep the better leaf on 32 seeds per column. Verify critic leaf observations match post-action observations (`critic_probe`); if not, fix the state builder first. |
| 2 | **Wiring search to beat budget 0**: card-aware leaf + symmetry dedup + root/frontier pruning + per-decision cap, then sweep trick margin on 128 seeds | High | Medium | Test the Section 1 design. Rule: trick search must beat budget 0 on both seed columns; otherwise keep trick overrides off by default and record the negative result. |
| 3 | **Macro-phase critic lookahead** one phase at a time: `BoardReroll`, `FamRuleSuggest`, `DiscardExcess`, `SoulShop` | High | Medium–high | Actor-only phases currently leave value on the table; pukey searches all of them. Early deaths concentrate in R1–26 (`training-recipe.md` §7). Benchmark each phase alone on 64 then 256 seeds; keep only wins. |
| 4 | **Validate solver model vs simulator** and fix mismatches (Resetting Shot self-roll, `belief.overridden` coverage, translation fields, passive cards) | Medium–high | Medium | Prevents "exact" from meaning "wrong game". Also check critic inputs on synthetic states. Do before long teacher/distillation runs. |
| 5 | **Gated CRN rollout teacher** at high-leverage decisions (low LP, early rounds, top-2 utility gap small, macro states): K=4–8 paired actor rollouts to episode/round end | High | Medium–high | Uses our cost advantage for action values where the critic is unsure. Measure cost/episode; keep under ~10× current if possible. This is the fallback if critic leaf alone does not pass pukey. |
| 6 | **Paired 256/512-seed evaluation** of the best teacher vs actor and pukey policy; report paired win/loss and a simple significance test | Necessary | Low (CPU) | At p≈0.97, 64 seeds have SE ≈2.1 points. Need 256+ to claim a real win. |
| 7 | **Distill the teacher into a fast policy** (obs→MLP or small net; KL targets; round-uniform data; 4070; dual T4 for sweeps) | Medium | High | Only after #2–#5 give a teacher clearly above the actor. Then it gives speed and consistency; check it does not lose zero-death. |
| 8 | **Self-play / PVI loop** (teacher relabel → critic/policy refit → repeat) | Medium | Very high | Only if #7 plateaus below pukey search and we want to push further. Reproducing pukey's pipeline on slower hardware is a long path. |
| 9 | **Value model v3** (obs-based or 72+W/cards features, multi-head targets, 5k–20k episodes round-uniform) | Medium | Medium | Useful only if the critic leaf is unavailable or needs a backup for our own fine-grained leaf states. |
| 10 | **Exactness upgrades and precomputed tables** (higher reset cap/fixed point, symmetry canonicalization, leaf batching) | Low–medium | Low–medium | Speed and advisor value; do alongside #2/#4. |

### Practical rules for the queue

- Never compare on 64 seeds alone for a final claim. 96.88% = 62/64 and 98.44% = 63/64; one
  episode is 1.56 points.
- Keep the pure actor baseline on the same seeds every time; the local baseline is 87.50% /
  93.75% (116/128), not the quoted 2000-episode numbers.
- Report clear rate, zero-death, mean LP, mean round, turns/round, decisions/episode and wall
  seconds together. A clear-rate gain that costs zero-death or tempo is suspect.
- Mark quoted upstream numbers as quoted; do not claim local reproduction of `pukey-search`.

---

## Top 3 findings

1. **The trick search loses because the leaf cannot price cards, not because of depth or
   branching.** Plain `W` treats cards as free; a scalar card bonus is too crude (0/16 clears);
   the fix is a card-aware leaf, preferably pukey's 4-head critic on real next-turn states, then
   pukey-style candidate pruning and a per-phase override margin. If search still cannot beat
   budget 0 with that leaf, say so and leave it off.
2. **Pukey's 96.88% comes from a strong 4-head critic leaf + exact belief expansion + a
   prior-pruned 4-ply trick tree + macro lookahead, not from brute force.** Our exact full-turn
   solver is deeper and more exact on the current turn than their tree, and ~10–40× cheaper per
   episode. The direct path to beat them is exact turn expectations with their critic leaf, plus
   their pruning, leaf caching/batching and macro lookahead. Copy those pieces; beat them on
   exactness and cost.
3. **Distillation is an acceleration step, not the first win.** A student cannot exceed its
   teacher; pukey's student is about equal on clear rate and better on zero-death/rescue. First
   make exact+critic (and macro/rollout) decisions beat the actor on 256 paired seeds; then
   distill into a small obs-based policy using thousands of round-uniform teacher-labeled
   episodes, training on the RTX 4070 and using the verified dual-T4 notebook for larger runs.

## What I wrote

- Created `docs/IDEAS_PUKEY_STRATEGY_V2.md` with:
  - Section 1: diagnosis of why budgeted trick search loses and a concrete
    leaf → pruning → per-phase gate design.
  - Section 2: whether/when to distill exact-plus-critic play into a policy, and the self-play
    setup on our fast simulator with the RTX 4070 and dual T4 (including that the repo has no
    actor trainer yet).
  - Section 3: how pukey's belief search works from `vendor/pukey-engine/src/search.rs` and
    `training-recipe.md`, with what to copy and what we can beat.
  - Section 4: exact and precomputed reductions for the late game, cost controls, and honest
    limits (including the corrected cost figure: current `reflux` is ~21–23 s/episode on one
    core, not ~4 s).
  - Section 5: an ordered 10-item experiment queue for after the fix chat ends, with decision
    rules.
  - Top 3 findings above.
- No source files were edited and no builds or tests were run.
