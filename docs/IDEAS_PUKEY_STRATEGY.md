# How `reflux-solver` can beat pukey-ai — strategy notes

Status: brainstorming document, 2026-12-24. No source files were changed. Numbers below are
copied from `docs/BENCHMARKS.md`, `docs/SOLVER.md` and `tools/tune/README.md`; quoted upstream
numbers are marked as quoted.

> **Update, later on 2026-12-24.** The diagnosis proposed here was carried out (see
> `docs/BENCHMARKS.md`): the `ValueNet` tie-break was removed, the leaf is now
> `bust + span × W`, and the solver overrides the actor only above a margin of 0.001 × span.
> `reflux` now clears **57/64 (89.06%)** and **58/64 (90.62%)** — parity with the actor
> (115/128 vs 116/128 combined; zero-death 96/128 vs 95/128). The exact trick-phase search
> (`reflux-trick`, budgeted `reflux-search`) still loses clear rate (budget curve in
> `docs/BENCHMARKS.md`), so the notes below about actor tie-breaks and trust regions are done,
> and the experiments on value functions that price hand cards remain open.

## 0. The target, stated honestly

- pukey's best **policy** (v8) is quoted at **95.02%** on seed 9200000 (2048 eps) and **94.10%** on
  seed 20000 (2000 eps); v9-student policy is quoted at **89.95%** (2000 eps, seed 20000).
- pukey's **belief search** is quoted at **96.88%** (62/64) / **98.44%** (63/64) for v8 and
  **96.88%** (62/64) for v9-student. These are 64-episode runs (except the policy rows); the
  `pukey-search` CPU path was not reproduced locally (>15 CPU-minutes per episode here).
- Locally, on 64 seeds: v9 actor **87.50% / 93.75%**, v8 actor **90.62% / 93.75%**, hybrid
  `reflux` **73.44% / 82.81%**. Combined 128 eps: actor 116/128 (90.63%), hybrid 100/128 (78.13%).
- Speed: our exact turn solver runs a whole episode in **~4 s** on one core. pukey search needs
  **>15 CPU-minutes** per episode on the same machine. That is roughly a **200x** cost gap.

Implication for evaluation: on 64 episodes, 96.88% means 62 clears and 98.44% means 63 clears —
one episode is 1.56 points. To claim a real win we must beat the search numbers on much larger
seed sets (256–1024 eps), not just edge 63/64 vs 62/64. At p ≈ 0.97, the standard error on 64
seeds is ≈ 2.1 points, so a 64-seed comparison has a 95% interval of about ±4 points. Decide
between architectures on 256+ paired seeds, then report on the published seed ranges.

---

## 1. Why exact turn odds + a learned rest-of-run value can lose to a pure policy

"Exact" here means exact **inside one turn, under the solver's model**. The campaign agent turns
that into an expected-value comparison using a value for everything after the turn. Almost all of
the loss comes from that boundary, not from the turn arithmetic.

### 1.1 The current hybrid's continuation objective is wrong in a specific, measurable way

The shipped `reflux` agent ranks `Continue` leaves by `W(p_max, f_max, p, f)` (primary) and uses
`ValueNet` only with weight `1e-4` as a tie-break (`docs/SOLVER.md` §7). That has three defects:

1. **`W` is exact for the no-card game, not for this game.** It assumes a fresh shelf, one free
   Change, no active rules and **no cards in hand** on every future turn. The real next turn has
   the hand the leaf just produced (Checks, Double-Fists, Doping livers, queued Checks). So `W`
   ranks positions ignoring card value. A safe line that keeps a Check is priced the same as a
   safe line that spends it and draws nothing.
2. **`W` saturates to 0 late in a run.** Femme's max reaches 258 and the no-card model cannot win
   from most positions. Then every `Continue` leaf has `p_win = 0`, `base = bust_value`, and the
   ordering comes only from `span * 1e-4 * net_prob`. That is a tiny noise term. Among safe
   actions the solver is therefore almost a random tie-breaker.
3. **Turns and safety are not priced together.** Winning now gets next-round coins and one fewer
   risky turn; slow play increases the number of opportunities to bust. `W` has no term for that
   cost. The measured hybrid symptoms fit this: **15.4–15.6 turns/round vs 11.8–11.9** for the
   actor, mean LP **1.53 vs 2.47–2.59**, zero-death **21/128 vs 95/128**. It plays longer, riskier
   rounds, exactly what an objective that ignores tempo and cards would do.

The development table in `docs/BENCHMARKS.md` confirms the failure is in the leaf value, not the
turn search: `W` blend without tie-break cleared **0/64** (ties picked self-busts), `ValueNet`
only cleared **17.19% / 10.94%**, and `W` + `ValueNet` tie-break cleared **73.44% / 82.81%**.

### 1.2 `ValueNet` v2 is far too weak and is used off-distribution

- Training set: **160 episodes** (88 clears, 55.0%), 141,441 rows, **22 validation episodes**.
  Rows within one episode share the same 0/1 label, so the effective sample size is ≈22, not
  141k.
- Metrics: val BCE 0.4981, Brier **0.1652** vs base-rate 0.1973, accuracy 0.760, **AUC 0.754**.
- It predicts **P(clear) at a turn start** from 72 summary features, under one policy (v9-student,
  ε = 0.01). The solver calls it on **synthetic next-turn states**: rules cleared, board reset,
  turn counter bumped, level-ups and Soul Shop effects not simulated, Cool Off's max drop only
  partly reflected. Those states are outside the training distribution.
- It is a **state value**, not an **action value**. The gains between two safe picks are much
  smaller than between-episode variance at AUC 0.754, so differences of a few hundredths are not
  signal. `tools/tune/README.md` says this itself.

Using a flat state value to choose between safe actions is the main reason the hybrid loses to
the actor. The actor is trained for the real campaign return (coins, shop, XP, tempo, survival),
so its greedy action already encodes most of the long-horizon trade-off that the leaf value lacks.

### 1.3 Model mismatch can make "exact" turns call the wrong action

The solver is exact only for its documented model (`docs/SOLVER.md` §2, §10):

- **Resetting Shot never rolls itself** (removed from the reset pool to break a cycle); in the
  game it can. Up to 512 reset hand multisets are kept, the rest renormalised.
- **Heaven or Hell / smashed glasses / requirement offsets** can leave states the 3-glass solver
  cannot represent (`belief.overridden`); the agent then falls back to the actor, silently
  mixing two policies.
- Passive cards are only a `hand_offset`; Limit/Prohibition/Chaos Trick/Hangover randomisation
  is not modelled as a roll.
- The conversion from `ChallengeState` to `TurnConfig` may drop fields (sealed/locked cards,
  specials). A wrong translation still returns a confident "exact" EV.

Every such mismatch means the solver is exactly solving a slightly different game than the
simulator the actor was trained on. On high-leverage turns this can be worse than the actor.

### 1.4 How to test each half separately

Do these before changing the architecture:

1. **Split by phase and scope.** We already have `reflux-actor`, `reflux-pick`, `reflux-trick`,
   `reflux-full`. Add one more scope: **actor + exact solver verifier** (Section 2.1). Compare on
   the same 64/128 seeds. This separates "is the exact turn calculator better than the actor's
   turn play?" from "is the cross-round leaf value any good?".
2. **Combat-only metrics.** Rounds are almost never lost because of one bad card order; the
   actor's `round_win` label mean is 0.994 in the training data. Measure **busts per 100 turns**,
   **turns/round**, **zero-death**, and **round-win rate** per round bucket (R1–9, 10–25, 26–55,
   56–98, matching pukey's strata). That tells us whether the solver's combat policy is stronger
   than the actor's before any cross-round value enters.
3. **Shadow rollout test (off-policy, no play change).** Run actor episodes. At every decision
   (or every disagreement), compute the solver's recommended action and the actor's action.
   Evaluate both with K paired actor rollouts to episode end under common random numbers (CRN).
   Report: fraction of decisions where solver Q > actor Q, mean Q difference, and disagreement
   rate by phase. Cost is feasible because one episode costs ~4 s and we can sample decisions
   (e.g. all trick/pick disagreements on 16–32 seeds). This measures the value function as an
   action ranker without risking a whole 99-round run.
4. **Leaf-value calibration against rollouts.** Sample 500–2000 reachable next-turn states. For
   each, run K=32–64 actor rollouts with CRN to estimate true P(clear). Bin by `ValueNet` (and by
   `W`) prediction. Check calibration and, more importantly, **within-episode pairwise ranking
   accuracy**: between two states from the same run, does the model pick the higher-rollout-value
   one correctly? AUC 0.754 across episodes can still be near 0.5 within a run, which is exactly
   the regime the solver uses.
5. **Turn-model correctness test.** For ~200 sampled trick states, compare the solver's exact
   outcome buckets `(win_now, overkill, bust, draw, cont)` against 1000 simulator rollouts of the
   same action with the solver's chosen card order. Any systematic gap points to a rule mismatch
   (Resetting Shot, passive cards, multiplier rounding, gauge).

---

## 2. Strongest realistic architecture to beat 96.88%

Key observation: **pukey's search already beats its policy by ~6–8 points**, using a 4-ply
approximate trick tree, capped frontiers (48), 1-ply turn-2 lookahead, and a **4-head critic
(`v_round`, `v_rounds`, `p_clear`, `p_nd`)** trained on ~120M PPO steps plus 48 PVI iterations
(`reference/pukey-ai/main/docs/training-recipe.md`). The `.pukey` weights vendored here
(`pukey-engine/src/cpu_infer.rs`) contain the actor **and** the critic trunk/heads. Our solver
replaces their approximate trick tree with an exact one for the fully modelled turn. So the most
direct path is:

> **exact turn expectations × pukey's own trained critic value**, then add search on the phases
> our solver does not cover, then add rollouts where the critic is still uncertain.

The plan below is ordered so each stage is testable on its own.

### Stage A — Actor with an exact-turn safety verifier (low risk, isolates combat)

Keep the actor as the policy. At `TrickPhase`/`SelectGlass`, run the exact solver. Use the solver
only to **veto**: if the actor's action is strictly dominated by another legal action under the
solver's exact outcome distribution, take the solver's action; otherwise take the actor's.
Define "dominated" carefully, e.g. solver `P(win now) + P(continue)` lower by more than δ, or a
much higher `P(bust)`. Break near-ties with the actor's log-probability, not with `ValueNet`.

This is a **trust-region** wrapper: it cannot be much worse than the actor on the solver's own
objective, and it preserves the actor's long-horizon behaviour (coins, shop, tempo) that the leaf
value lacks. Expected: recovers most of the 90.63% actor rate and shows whether the exact turn
arithmetic adds anything before we fix the value. Cost: small.

### Stage B — Exact turn solver + pukey's 4-head critic (the main idea)

Replace `ValueNet` leaf pricing with the **v9-student critic heads already in
`reference/pukey-ai/release-v9/model.pukey`**. `CpuNet` exposes `infer_batch_critic_seq` returning
`(v_round, v_rounds, p_clear, p_nd)`. It was validated by pukey's own search and needs **no
training and no new data**.

Map solver leaves the same way their search does:

- `WinNow`: next-round start state (`start_new_round` reset, victory coins as in
  `win_coins`), critic `p_clear`; on round 99, value 1.
- `Bust`: retry state with `lp - 1` (0 on the last life), critic `p_clear`.
- `Continue` / `Draw`: synthetic next-turn state (existing `continue_state` / `draw_state` in
  `reflux.rs`, with the hand from `LeafHand`), critic `p_clear`, `p_nd`, `v_rounds`, `v_round`.
- Combine with pukey's utility (or a re-tuned version):
  `U = W_ROUND*v_round + W_ROUNDS*v_rounds + W_CLEAR*p_clear + W_ND*p_nd − w_bust(lp)*bust`.

Two ways to use it, try the cheap one first:

1. **Leaf replacement**: keep `CampaignTurnValue` structure, use critic `p_clear` (or the full
   utility mapped to a `[bust_value, win_value]` scale) instead of `ValueNet`. The exact solver
   gives exact branch probabilities; the critic prices future states.
2. **Match pukey's utility at the root**: our solver produces exact `P(win_now)`, `P(bust)` and
   the exact distribution over `Continue` leaves. Evaluate the exact distribution of critic
   utilities. This is strictly more exact than pukey's 4-ply trick tree for the same critic and
   should dominate their search on combat turns, at roughly `~0.1–1 s` per episode instead of
   `>15 CPU-min`.

`p_nd` matters: `p_clear` saturates near 1 late in a run, while `p_nd` (clear with zero further
busts) stays informative in R19–R99. `v_rounds` gives a dense signal across the whole run. The
current `ValueNet` has none of these; that alone explains much of its flatness.

Verify first that the released `.pukey` file loads critic heads in our `CpuNet` and that
`write_obs` on synthetic states matches what the critic saw in training. Sample states from actor
episodes and compare critic `p_clear` with `ValueNet` predictions and CRN rollouts. If the critic
already matches search quality on those states, Stage B is a large, immediate win.

### Stage C — Search across rounds on the macro decisions

Pukey's search gains are not only in the trick tree. Their recipe lists exact/multi-step search on:

- `BoardReroll` (accept vs reroll over 4 pattern-stratified boards),
- `FamRuleSuggest` (accept vs change over top-6 proposals),
- `DiscardExcess` (mandatory-discard dominance + kept-multiset enumeration),
- `SoulShop` (all ≤8 purchase subsets, evaluated over the next-round board).

Our hybrid currently uses the actor for these (`reflux-trick`) or a weak `ValueNet` (`reflux-full`,
too slow and unbenchmarked). Early deaths concentrate in R1–26 (pukey's recipe: 198/201 v9 student
failures are in R1–26, and `R1–8` is a known bottleneck), so **macro decisions in early rounds
have the highest leverage**. Implement critic-guided lookahead for these phases, one at a time,
and benchmark each scope on 64 then 256 seeds:

- `BoardReroll`: evaluate `AcceptBoard` vs `RerollBoard` with critic utility on the resulting
  `TrickPhase` states, optionally one trick ply with the exact solver.
- `FamRuleSuggest`: evaluate accept/change with critic lookahead on the next turn.
- `DiscardExcess`: rank kept multisets by critic on resulting states; our solver already yields
  exact drawn-hand distributions for `Continue` leaves, so reuse that machinery.
- `SoulShop`: evaluate each valid purchase subset with critic at the resulting run state (and/or
  2-turn lookahead, mirroring pukey's `search_soul_shop`). Shop purchases have permanent effects
  and are where the long-horizon policy is weakest.

### Stage D — Rollout policy improvement for decisions the critic cannot resolve

Where critic differences are small (near-ties, low LP, late rounds), replace critic guesses by
**paired CRN rollouts of the actor from the candidate next state**. Because a full episode is ~4 s
on one core and a round is ~40 ms, rollouts are practical if gated:

- **Trick/pick near-ties**: after the exact turn solve, if the top two root actions are within a
  small utility margin, roll out the actor for the **rest of the round** (or to episode end if
  the round is early/close) from the top action's next-turn leaves, K=4–8 paired rollouts. This
  is exact expectation inside the turn and sampled beyond. It removes bias from critic
  miscalibration on the actions that matter.
- **Macro states** (`BoardReroll`, `FamRuleSuggest`, `SoulShop`, `DiscardExcess`, or `lp == 0`):
  roll out to **episode end** from each candidate state with K=4–8 CRN rollouts. There are only
  ~100–300 such decisions per episode, and only a few candidates each. This is where +5 points
  can come from, and it is still much cheaper than pukey search if gated to early rounds and
  low-LP states.
- **Gating rule** (suggested): run rollouts when (a) solver disagrees with actor, or (b) `lp == 0`,
  or (c) round ≤ 26, or (d) top-2 utility gap < margin. Log the cost per episode and keep the
  mean under ~10× the current 4 s if possible.

Implementation: one rollout = play the actor (or actor + Stage A verifier) on a cloned
`ChallengeState` with a fixed RNG stream (CRN uses the same seed stream across actions), until
terminal. Reuse the existing `run_episode` loop and `CpuNet` scratch state. Parallelize rollouts
across threads; episodes are independent. Cache `(state hash, action) -> rollout value` during an
episode to avoid duplicate work.

This is **rollout policy improvement / policy iteration**: with an exact turn tree inside and a
strong rollout policy outside, the greedy policy is at least as good as the rollout policy in
expectation, and strictly better where the old policy made avoidable mistakes. It is also a
principled use of our 200x speed advantage.

### Stage E — Distillation and self-play/iteration (for speed or a stronger policy)

Rollouts and critic-guided search give a strong **decision procedure**, not a faster greedy
policy. Only distill if we need speed for 1024-seed evaluation, live play, or iterative training:

- **Distill into a small policy on `pukey_sim` observations** (398-dim obs → MLP, or a compact
  attention net) using decisions from Stages B–D on states collected from many episodes
  (round-uniform sampling, early-round oversampling, plus crisis/low-LP states). This is a
  cheap "search → policy" distillation. The published student policy is 89.95–95%; matching
  search policy-only likely needs far more data/training, so treat this as secondary.
- **Retrain/fine-tune pukey's own actor-critic** using the pipeline in `reference/pukey-ai/main`
  (PPO + PVI). Their recipe ran ~2.5 h on an RTX 4090; an RTX 4070 (12 GB) can fit TEACHER_512
  VRAM (4.67 GB peak on 4090) but will be several times slower (~hours per stage). Also needs
  LibTorch/tch-rs and CUDA toolchain set up. Expected value is moderate: it reproduces pukey's
  method, and v8 is already at 95% policy. Higher-value use of a 4070 is Stage F (value/feature
  work) and generating training data.
- **Self-play** in this single-player game means policy iteration against the simulator: collect
  episodes with the current improved policy, fit critic/policy, repeat. Worth doing only after
  Stages B–D show a clear teacher above ~97%; otherwise we are distilling a weak teacher.

### Using the speed advantage

- Evaluation power: 200x cheaper than pukey's CPU search means we can run **1024–4096-symbol
  seed evaluations** in hours instead of weeks. Use that to avoid 64-seed noise and to compare
  architectures with paired seeds.
- Data generation: generate **5,000–20,000 actor episodes** (and improved-policy episodes) for
  value/critic training in an overnight run, instead of 160.
- Rollout search: gated CRN rollouts at high-leverage decisions, impossible at pukey's cost.
- No need to replicate pukey's GPU search. Our exact turn solver already does the expensive part
  of the combat tree exactly on CPU.

---

## 3. Cheapest ways to get a much better value model or policy

### 3.1 Zero-training win: use pukey's existing critic heads

The `.pukey` model already contains a 4-head critic trained on orders of magnitude more data than
`value_v2`. Using it as the leaf value (Stage B) is the cheapest large improvement in this whole
document: no data collection, no GPU, pure Rust inference already vendored. It also gives
`p_clear`, `p_nd`, `v_round`, `v_rounds`, which address the saturation problem directly.

### 3.2 If we train our own value model (v3), what actually helps

The current model is limited by **data size, feature information, target design and sampling**,
not by MLP capacity (a 72→64→64 network trained in 1 s on a 4070 is not underfitting compute).

1. **Features: use pukey's observation (398 dims) instead of 72 summaries.** The obs encoder
   already includes per-glass belief distributions (exact drink probabilities, bust/kill/draw
   probabilities), per-offer shop details, trick ranks, pending effects, unlocked drinks and
   active rules. The 72 features collapse shelf belief to "3 specials / intact count" and shop
   to "offers/3". Record obs via `ChallengeState::write_obs` in the data generator; if model
   parity/size matters, a 398→256→128→4 MLP is still only ~140k parameters and ~µs inference in
   pure Rust or via a new `.rvw`-like format. Simpler: extend the existing 72 features with
   (a) exact `W(p_max, f_max, p, f)` at the leaf, (b) `W` for the rematch, (c) round bucket
   one-hots, (d) per-slot belief summaries, (e) card-upgrade/rank info, (f) shop offer details.
   Keep `W` as a feature even if `pukey` critic is primary; it is exact and cheap.
2. **Multi-head targets, not just `clear`.** Train `p_clear`, `p_nd` (clear with zero further
   busts), `v_rounds` (expected remaining rounds cleared, 0–99), and `v_round` (round-win ×
   turn-speed) like pukey's critic. `clear` alone is a 0/1 target that saturates and is noisy
   with 22 val episodes. `round_win` alone is useless (0.994 mean). `p_nd` and `v_rounds` give
   dense signal in the saturation regime where the hybrid currently ties.
3. **More data and better sampling.** 160 episodes is far too few. With the fast simulator:
   generate **5,000–20,000 episodes** from a mix of policies (v9 actor, improved solver, some
   ε = 0.01–0.05 exploration, maybe v8 on v8 sim for diversity). **Sample states round-uniformly**
   (pukey's recipe lesson: R19–R99 is ~97% of steps, R1–18 has ~98% of deaths; uniform-over-steps
   starves early rounds). Also deliberately include **crisis states** (low LP, low max, late
   rounds, shop states) so the model learns bad positions; a 73–55% clear-rate rollout dataset
   mostly contains winning states. Label with episode outcome; grouped split by episode with at
   least 10% episodes in validation (e.g. 500 val episodes, not 22).
4. **Reduce label variance with CRN/MC rollouts.** For a subset of sampled states, run K=8–32
   independent continuations and use the empirical mean P(clear) as a soft target instead of a
   single episode's 0/1. This directly reduces within-episode label correlation, especially for
   states near the win/loss boundary. Cost is manageable if limited to 1–5% of states.
5. **Train on RTX 4070, validate on Kaggle dual T4.** Training a few-million-row MLP takes
   minutes on the 4070; the existing `train_value.py` presets (`rtx4070`, `t4x2`) and notebook
   already exist. The dual-T4 path is only smoke-tested on CPU; run a real 2-T4 job on Kaggle to
   use the notebook. But do not expect training capacity to fix a bad target/feature set; spend
   effort on data and features first. Evaluate on held-out episodes with **within-episode
   pairwise AUC**, calibration by round/LP bucket, and action-level sign accuracy, not just
   global AUC.

### 3.3 Policy improvements short of retraining

- **Macro-state policy**: the actor is strongest on combat and weakest on long-horizon shop/board
  choices (pukey's own ablations say early-round shop/Win-R1-17 is the bottleneck). A critic or
  rollout search over the ≤8 shop subsets and 2 board actions is cheap and directly attacks
  early deaths.
- **Conservative solver override**: never let the solver replace a high-confidence actor action
  unless the exact-turn gain exceeds a margin (Stage A). This removes the "solver is worse than
  actor" regression by construction.
- **Tie-break with actor prior**: replace `ValueNet`'s 1e-4 tie-break with the actor's action
  probability (or critic `p_clear` + `p_nd`). This alone should recover a large part of the
  10–14 point gap seen in the current hybrid.

---

## 4. What can be proven exact or near-exact, and embedding tables

### 4.1 Exact targets that are tractable

- **One turn with full cards, draws, Doping, Trick Tax, gauge, hand limit**: already exact up to
  the documented approximations (`docs/SOLVER.md` §2). We can tighten two:
  - **Resetting Shot self-roll**: solve as a small Markov fixed point over hand multisets (or
    increase the 512-multiset cap). The cycle is only through the reset distribution, so a
    value-iteration/fixed-point solve is possible; even a higher cap makes the error tiny.
  - **Belief `overridden` / smashed-glass / requirement-offset states**: extend the solver state
    or define an explicit fallback value instead of silently using the actor. Exactness is only
    useful if the state coverage is complete.
- **No-card continuation table `W(p, f)`**: exact, already computed on demand in ~0.6 ms per
  `(p_max, f_max)`. It is a real exact solution of the cardless round game (with free Change).
- **Exact turn outcome distributions** (win now / overkill / bust / draw / continue) for any
  represented state: already exact.
- **Exact Change/shelf odds** (`change::analyze`): exact enumeration of dealing rules and
  repeated-Change DP, already implemented.
- **Near-exact whole-round values for restricted games**: one can tabulate exact values when
  cards are absent and only `(p_max, f_max, p, f, gauge, rules)` vary. Rule sets are a small
  bitmask; shelf patterns are 4 base patterns plus specials. This is tractable as precomputed
  tables per rule combination but is close to what `W` + turn solver already compute; marginal
  value is low.
- **Exact campaign value**: not tractable. The state space includes 99 rounds × levels 20 ×
  2^41 soul subsets × coins 0–999 × hand multisets (up to 4^10 counts) × rule combos × glass
  states × RNG-derived beliefs. This is astronomically larger than any tabulation. Campaign
  value must stay learned or rollout-estimated.

### 4.2 Precomputed table embedding

- `W` tables need **not** be embedded: one table is only `(p_max+1) × (f_max+1)` ≈ 26k entries
  (≈100 KB f32) and builds in ~0.6 ms. Computing reachable tables at startup is simpler and
  smaller than shipping them. If desired, a compact precomputed snapshot for all reachable
  `(p_max, f_max)` pairs (≈99 Femme maxima × a handful of player maxima) is on the order of tens
  of MB and can be generated offline, but there is little reason to bloat the binary.
- **Precomputed exact next-turn/card tables**: too state-dependent to embed; the solver computes
  them faster on demand than a cache lookup would save.
- **Value model weights**: already embedded via `include_str!` (`models/value_v2.rvw`). A larger
  obs-based model can be embedded the same way if its size stays reasonable (a 140k-param MLP is
  ~0.5 MB binary/f16, fine; embedding a 6M-param actor is ~24 MB f32 / 12 MB f16, also possible
  but the existing `.pukey` file is already shipped separately).
- **Precomputed "exact no-card policy tables"** for live UI/advisor are possible and small, but
  not needed for campaign clear rate.

### 4.3 Honest limits of "exact"

Our turn solver is exact relative to its model, not to the game. Until we validate its outcome
buckets against simulator rollouts (Section 1.4 item 5), any claimed exactness should carry that
caveat. The campaign objective (P(clear 99 rounds)) is approximate no matter what; the question is
how good the approximation is and how it is used.

---

## 5. Ranked experiment list

Scores are rough: EV = expected gain toward beating 96.88% / 98.44%, cost = engineering + CPU/GPU
time. Seeds: use paired 64 seeds first for smoke, then 256–512 for decisions.

| # | Experiment | EV | Cost | Why / what it answers |
|---|---|---:|---:|---|
| 1 | **Failure autopsy + shadow CRN rollout on actor failures and solver disagreements** | Very high (diagnostic) | Low (hours CPU) | Tells us where the 8/64 actor failures and the 17–28 hybrid failures come from (R1–26? shop? combat? rule mismatch?). Shadow rollouts rank solver vs actor action without changing play. This is the first thing to run. |
| 2 | **Actor + exact solver trust-region veto** (actor tie-break, no `ValueNet`) | High | Low | Removes the current hybrid regression by construction. Tests whether exact turn arithmetic beats actor's combat calls on its own. Expect ~actor rate or better; if it trails actor, the solver model has a mismatch (see #4). |
| 3 | **Swap leaf value to pukey v9 critic 4-head utility** (exact turn solver + critic `p_clear/p_nd/v_rounds/v_round`) | Very high | Medium (code in `reflux.rs`; no training) | Biggest single expected jump. Uses a critic trained on ~120M PPO steps + PVI instead of a 160-episode MLP, and fixes saturation via `p_nd`/`v_rounds`. Our exact turn tree is deeper and more accurate than pukey's 4-ply trick search. |
| 4 | **Validate solver model vs simulator** (outcome buckets vs 1000 rollouts; fix Resetting Shot self-roll, overridden beliefs, translation gaps) | Medium-high | Medium | Prevents "exact" from meaning "wrong game". Also check critic inputs on synthetic states match training distribution. |
| 5 | **Critic-guided macro search**: `BoardReroll`, `FamRuleSuggest`, `DiscardExcess`, `SoulShop` (one phase at a time) | High | Medium-high | Early deaths concentrate in R1–26 and macro decisions have long-horizon effects the actor under-optimizes. Pukey's search gains partly come from these phases. |
| 6 | **Gated CRN rollout improvement** (round rollouts for trick/pick near-ties; episode rollouts for low-LP/early macro states) | High | Medium-high | Unbiased action values where critic is uncertain; uses our ~200x speed. Start with 1–2 candidates, K=4–8, strict gating; measure cost/episode. |
| 7 | **Value model v3**: obs-based or augmented features + `W` feature + multi-head targets + 5k–20k episodes round-uniform data | Medium-high | Medium (overnight data gen + minutes on 4070; test 2×T4 on Kaggle) | Only worth it if we need a trainable value outside pukey's critic, or to distill critic/search. Model capacity is not the bottleneck; data, targets and features are. |
| 8 | **Distill improved decisions into a compact policy** (obs→MLP or small net) | Medium | High | Speed for 1024+ seed eval and live use. Policy-only clear rate may stay below search unless data/model are large. Do after #3–#6 produce a clear >97% teacher. |
| 9 | **Retrain/polish pukey actor-critic via PPO/PVI on our RTX 4070** | Medium | Very high (hours, LibTorch/CUDA setup) | Reproduces pukey's 2.5 h RTX 4090 pipeline on slower hardware; v8 policy is already 95%. Lower priority than using their critic with our exact solver. |
| 10 | **Exactness upgrades and precomputed tables** (higher reset cap/fixed point, rule-combo round tables) | Low-medium | Low-medium | Mostly polish/advisor value; `W` is already tiny and fast to compute; full campaign tabulation is infeasible. |

### First 3 to run now

1. **Experiment 1 — autopsy + shadow CRN evaluation.** Cheapest way to replace guesses with facts:
   on the 8 actor failures and ~50 solver disagreements, record phase, round, LP, the two actions,
   solver exact outcomes, critic `p_clear`, and CRN rollout Q values. Deliverable: a table of where
   the hybrid loses and whether solver or actor actions are better in expectation.
2. **Experiment 2 — actor + exact solver trust-region veto.** Small change in `reflux.rs` (a new
   scope or flag): actor action unless solver shows strict dominance by margin δ; tie-break by
   actor prior. Benchmark on the 64 seeds (and 128 combined). If this does not at least match the
   actor, stop and fix solver/simulator mismatch (#4) before going further.
3. **Experiment 3 — exact solver + pukey critic leaf utility.** Wire `CpuNet::infer_batch_critic_seq`
   into `CampaignTurnValue` (or a parallel `CriticTurnValue`) using `p_clear/p_nd/v_rounds/v_round`
   and pukey's utility weights, with exact solver outcomes. First compare critic predictions with
   CRN rollouts on sampled states; then benchmark on 64 seeds; if ≥ the actor, scale to 256–512
   seeds and iterate on the utility weights and macro search (#5, #6).

### Evaluation protocol (so results are trustworthy)

- Report on the published seed ranges (`20000` and `9200000`) but decide with **paired 256+ seed
  sets**. On 64 seeds, 96.88% = 62/64 and 98.44% = 63/64; differences of 1–2 episodes are noise.
- Track clear rate, zero-death, mean LP, mean round, turns/round, decisions/episode, and wall
  time per episode together. A clear-rate gain that costs zero-death, LP, or tempo is suspect.
- Keep the pure actor baseline (`pukey-policy`) on the same seeds every time; the local 64-seed
  baseline is 87.50% / 93.75% (116/128), not the quoted 2000-episode 94–95% numbers.
- Quote upstream search numbers as quoted (64 episodes); do not claim to have reproduced them.

---

## Top 3 ideas, summarized

1. **Use pukey's own 4-head critic as the leaf value for our exact turn solver.** It is already in
   the vendored `.pukey` file, trained on ~120M PPO steps + PVI, and gives `p_clear`, `p_nd`,
   `v_rounds`, `v_round` — replacing a 160-episode, 72-feature `ValueNet` with AUC 0.754 and a
   saturated `W`. Exact turn expectations × a strong critic should beat pukey's truncated 4-ply
   search on combat turns at a tiny fraction of the cost.
2. **Stop the solver from overriding the actor without a trust margin.** The current hybrid loses
   10–14 points because `W` is exact only for the no-card game and flat late in the run, so safe
   actions are chosen nearly by noise (15.4 turns/round vs 11.8, LP 1.53 vs 2.47, zero-death
   21/128 vs 95/128). Use actor tie-break and a strict EV margin until the leaf value is proven.
3. **Spend the ~200x speed advantage on gated CRN rollouts and macro-phase search, then validate
   honestly.** Roll out the actor for a few paired continuations at high-leverage decisions
   (disagreements, low LP, early rounds, shop/board/fam/discard), and decide on 256–512 seeds, not
   64. Speed also makes 5k–20k-episode data generation and a multi-head value model cheap if the
   critic still needs a learned backup.

---

## 6. Fold-in from the fix chat (2026-12-24)

Status of the other chat, as stated there: it is diagnosing where the hybrid `reflux` agent
diverges from the v9 actor and loses a life. It added `src/bin/wprobe.rs` (probes the `W` table),
`src/bin/value_probe.rs` (probes `ValueNet` on realistic states) and `src/bin/reflux_diag.rs`
(paired divergence log with both actions, solver EV and one-step outcomes). No ranked cause list
has been published yet, so the mapping below is against the fix chat's stated facts and suspects.

Reminder of the design in `src/campaign/reflux.rs`:

- Scope is `reflux-pick` by default: the solver only overrides **glass picks**; the v9 actor
  still chooses the trick phase, shop, board, discard and Femme rules. So the 10–14 point gap on
  the 64-seed benchmarks comes from **pick decisions alone**, plus solver fallbacks.
- Leaf value: `WinNow` = `ValueNet` P(clear) for the next round with victory coins; `Bust` =
  `ValueNet` P(clear) with one life less; `Continue` = exact no-card `W`, mapped linearly between
  `bust_value` and `win_value`, with `ValueNet` breaking ties at weight `1e-4`: `Draw` = `W` at
  the rematch. Values are clamped so win > continue > bust.
- `reflux-trick` and `reflux-full` exist but were not benchmarked at 64 seeds: over 2 minutes per
  episode on one core with `ValueNet` leaf pricing. The "~4 s per episode vs >15 CPU-min" speed
  comparison applies to the current default `reflux` scope, not to those two scopes.
- Earlier value attempts: `W` blend 0/64; `ValueNet`-only leaf 10.9–17.2%; final `W` + model
  tie-break 73.4% / 82.8%.

### Cause → experiment mapping

| Cause / suspect from the fix chat | What it means | Top-3 experiment that fixes it |
|---|---|---|
| **`W`-blend cleared 0/64; `W` ties pick self-busts** | `W` alone is not an action-value leaf for this game. | **Experiment 2** adds a trust-region veto and actor tie-break so ties cannot pick busts; **Experiment 3** replaces `W` as primary leaf with the pukey critic (`p_clear`, `p_nd`, `v_rounds`, `v_round`). |
| **`ValueNet`-only leaf 10.9–17.2%, flat ranking, 15+ turns/round** | The 72-feature model trained on 160 episodes has no action-level resolution; `p_clear` saturates late. | **Experiment 3** (critic heads, with non-saturated `p_nd` and `v_rounds`) is the main fix; **Experiment 2** stops the solver from trading safety for a flat model's noise in the meantime. |
| **`ValueNet` tie-break at 1e-4, win/continue/bust clamp** | When `W = 0` or leaves are close, ordering is noise; the clamp only guarantees win > continue > bust, not that the best continue is chosen. | **Experiment 2** replaces the tie-break with the actor's prior and requires a clear EV margin before overriding; **Experiment 3** gives a meaningful continue value. **Experiment 1**'s paired Q values tell us how often the chosen continue is actually worse. |
| **Exact `W` valued above the actor's plan** | The actor optimises the real campaign (coins, shop, XP, tempo, survival); cardless `W` ignores cards, future rules, level-ups and shop. | **Experiment 2** (trust region: actor action unless solver is clearly better) directly addresses this; **Experiment 1** measures solver-vs-actor Q on those disagreements. |
| **Early-stop on Change** | `reflux-pick` does not run Change search; early Change decisions come from the actor. If divergence logs show pick differences right after accepting/stopping at a Change, the Change policy needs its own lookahead. | **Experiment 1** must split divergences by phase (including `BoardReroll`); **Experiment 2** protects picks around Change; the proper Change fix is Stage C macro search (Experiment 5), outside the top 3. |
| **Solver model/translation mismatch** (Resetting Shot self-roll, `belief.overridden` fallback, sealed/Limit cards, passive cards as `hand_offset`) | A confident exact EV on a state the solver models wrongly can beat the actor's trained choice. | **Experiment 1**'s shadow test (solver outcome buckets vs simulator rollouts, agreement by state type) surfaces it. If the diagnosis names this, fix the model **before** trusting Exp 2/3; Exp 2's margin limits damage in the meantime. |

Because the default scope only overrides **picks**, the diagnosis is especially informative: if the
first losing divergences are `SelectGlass` decisions, the fault is the pick leaf value (ties,
`W`, clamp, tie-break), which is exactly what Experiments 2 and 3 fix. If divergences are mostly
actor fallbacks or pre-pick card orders, it is a solver coverage/translation issue and must be
fixed first.

### What the diagnosis makes urgent

1. **Do not run `reflux-trick` / `reflux-full` at 64 seeds as-is.** At >2 min/episode they are not
   usable for tuning. If `ValueNet` batch evaluation is the bottleneck, Exp 3's critic (batched
   `infer_batch_critic_seq` with a leaf cache) is also the speed fix, but measure cost per episode
   explicitly and keep the default scope cheap until the table is rerun.
2. **Protect against solver overrides before any further benchmark.** The fix chat's own step 2
   (only override when EV is clearly better) is our Experiment 2. Doing that first gives a clean
   baseline: a hybrid that is at least close to the actor, so later changes (critic leaf, macro
   search) are measured against a non-regressed starting point.
3. **Use `reflux_diag` output as the Experiment 1 dataset.** Its per-divergence JSON already has
   both actions, solver EV and one-step outcome. Extend analysis (not necessarily the binary) to:
   count first-losing divergences by phase/round/LP bucket, check `W` monotonicity findings from
   `wprobe`, and check `ValueNet` ranking/calibration from `value_probe`. Then run the shadow CRN
   rollout on those exact states to confirm which action is really better.
4. **Recheck all cited benchmark numbers once the fix chat publishes.** The 73.44% / 82.81% hybrid
   rows in this doc are the pre-fix measurements; the fix chat's 64-seed rerun may replace them.
   Keep the actor rows (87.50% / 93.75% local; 95.02% / 94.10% quoted v8 policy; 96.88% / 98.44%
   quoted search) as the fixed comparison points.
5. **Coordinate the code edits.** The fix chat is editing `reflux.rs` and `solver.rs` right now.
   Experiment 2/3 wiring should wait for its fix to land, or be done in a separate branch/worktree,
   to avoid conflicting edits in the same files.

### Which experiment to run first once the diagnosis lands

**Experiment 2 — actor + exact solver trust-region veto with actor tie-break — first.** It is the
cheapest change, it directly neutralises every suspect the fix chat listed (`W` ties, flat
`ValueNet` tie-break, clamp, `W` outranking the actor's plan), and it gives a trustworthy
baseline before we change the leaf value. If the diagnosis instead finds a solver model/state
mismatch (wrong rules or fallback coverage), fix that first, then run Experiment 2; Experiment 3
(exact solver + pukey critic leaf) is the next step in either case.
