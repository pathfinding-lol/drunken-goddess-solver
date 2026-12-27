//! Reflux hybrid campaign agent.
//!
//! The agent combines three pieces:
//!
//! - **pukey-ai v9-student actor** (`CpuNet`) for the decisions our exact solver does not cover:
//!   Soul Shop purchases and Femme rule suggestion choices (and, in the narrower scopes, the
//!   board / discard / trick phases).
//! - **Our exact turn solver** (`solver::solve_turn_from` / `solver::best_pick_slots`) for the
//!   combat turn: every card order, reveal, belief world, Doping / Resetting Shot / card draw /
//!   Trick Tax and gauge branch is evaluated exactly.
//! - **Rest-of-run value** (`ValueNet` + exact `W`): `ValueNet` prices winning or losing the round;
//!   the exact no-card round-win table `W` prices mid-turn leaves.
//!
//! Scopes (`--agent <name>`):
//!
//! - `reflux-actor`: pure v9 greedy actor everywhere (baseline sanity; same as `pukey-policy`).
//! - `reflux-pick`: exact solver for the SelectGlass pick only; actor everywhere else.
//! - `reflux-trick`: exact solver for TrickPhase and SelectGlass picks; actor for BoardReroll,
//!   DiscardExcess, FamRuleSuggest and SoulShop.
//! - `reflux-full`: `reflux-trick` plus exact solver for the board accept/Change decision
//!   (`change::analyze_with`) and a value-model choice for hand-limit discards. The actor is
//!   used only for Soul Shop and Femme rule choices.
//! - `reflux-search`: `reflux-trick` with a per-episode wall-clock budget (`REFLUX_BUDGET_MS`,
//!   default 0 = off): gated exact trick search while the budget lasts, the gated pick solver
//!   throughout, and actor trick actions once the budget is spent. At the default 0 it plays
//!   exactly like `reflux` (trick phases are never solved). Each solve is capped at
//!   `REFLUX_NODES` expanded trick states (default 150,000).
//! - `reflux`: the scope selected as the default (see [`DEFAULT_SCOPE`]): `reflux-pick`.
//!
//! Safety: every decision is validated against the simulator's legal action mask. States with a
//! Heaven-or-Hell override (`belief.overridden`) are solved through general belief worlds
//! (`TurnInput::worlds` from `belief.consistent_worlds()`, `*_worlds` solver entry points); any
//! state the solver cannot represent (smashed glasses, requirement offsets), any solver error
//! and any illegal translation falls back to the actor's greedy legal action. The agent is
//! deterministic and never panics.
//!
//! Rest-of-run leaf value (`CampaignTurnValue`):
//! - `WinNow` -> `ValueNet` P(clear) at the start of the next round with the victory coins; 1.0
//!   on round 99.
//! - `Bust` -> `ValueNet` P(clear) for a retry of the same round with `lp - 1` (0 on the last
//!   life), kept at least 5% below the win value and 1e-6 below any safe continue.
//! - `Continue` -> the exact no-card round-win probability `W(p_max, f_max, p, f)` for the next
//!   turn, mapped linearly between `bust_value` and `win_value`, clamped between
//!   `bust_value + 1e-6` and `win_value - 1e-6`.
//! - `Draw` -> the same with `W(p_max, f_max, 0, 0)` (rematch: both back to 0, penalties kept).
//!
//! Scalarizing as `bust_value + (win_value - bust_value) * P(win the round)` makes the best
//! action the one with the highest round-win probability; the span cancels out. `ValueNet`'s
//! in-round and life-count gradients are not used (a probe found them flat and inverted). The
//! earlier ValueNet tie-break on Continue leaves is gone; exact ties follow the actor.
//!
//! Actor gating: the exact solver overrides the actor's pick (`choose_pick`) or trick action
//! (`choose_trick`) only when its EV is better by more than `margin * span`, where `span =
//! win_value - bust_value` (default `margin` 0.001, env `REFLUX_MARGIN`). Otherwise the actor's
//! action is played, so ties and near-ties follow the actor, which prices hand cards,
//! house-special glasses and the rest of the run.
//!
//! `reflux-search` is `reflux-trick` with a per-episode wall-clock budget (`REFLUX_BUDGET_MS`,
//! default 0 = off). SelectGlass picks always use the gated pick solver; TrickPhase exact search
//! runs while the budget lasts, then the agent plays the actor's trick actions for the rest of
//! the episode. One trick solve is capped at `REFLUX_NODES` expanded states (default 150,000);
//! above the cap the solve is abandoned and the actor's action is played (without the cap,
//! late-game hands expand millions of states and several GB of memo). Exact trick search loses
//! clear rate at every positive budget, with the `W` leaf and with the learned hand-card leaf
//! (cards leaf, 32 seeds: 25/32 at 0 ms, 27/32 at 2 s, 19/32 at 5 s, 6/32 at 10 s, 3/32 at
//! 30 s; at 128 seeds 2 s gave 46/64 on column 20000 against 55/64 at 0 ms), so the budget is
//! 0 by default. `REFLUX_CARD_BONUS` (default 0.0) adds an experimental option value per active
//! card left in hand at a leaf.
//!
//! `REFLUX_MACRO` (default empty = off) turns on the macro-phase critic lookahead
//! (`super::macro_leaf`): a comma list of `board`, `discard`, `fam`, `shop` (or `all`). For an
//! enabled phase the agent scores each legal macro action with pukey's 4-head critic utility and
//! overrides the actor only when the best action differs from the actor's legal action and beats
//! it by more than `REFLUX_MACRO_MARGIN` utility units (default 0.3). Measured on 64 seeds per
//! column (2026-12-24): no phase beats the actor on both columns - macro off 57/64 + 59/64,
//! board 0.2 58/57, fam 0.2 58/59, shop 0.3 57/54 (`docs/BENCHMARKS.md`) - so the default is off.
//! The coefficients `macro_phases` (bitmask), `macro_margin` and `macro_critic` hold the parsed
//! setting; `REFLUX_MACRO=all` costs about +55 s/episode on one core.
//!
//! `REFLUX_ROLLOUT` (default off: `none` or empty; the sixth-phase candidate default `nearbust`
//! was reverted 2026-12-24 after the fresh-seed check) turns on gated paired CRN rollouts at pick
//! decisions (`super::rollout_gate`): a comma list of triggers (or `all` / `none`):
//! - `lowlp`: last life (`lp == 0`);
//! - `neartie`: `|dp| <= REFLUX_ROLLOUT_TIE`, default 0.02 of the win-value span;
//! - `doping`: pending Doping casts (`pending_doping_casts != [0; 4]`) or the Doping card in
//!   hand with at least half of the player's max alcohol (`2 * player_alcohol >=
//!   player_alcohol_max`);
//! - `nearbust`: player alcohol within 6 of the max (`player_alcohol + 6 >= player_alcohol_max`)
//!   or Femme alcohol within 15 of her max (`fam_alcohol + 15 >= fam_alcohol_max`);
//! - `danger`: `lowlp` + `doping` + `nearbust` (pukey's adaptive `t+1` lookahead gate,
//!   `should_expand_second_turn` in `reference/pukey-ai/main/crates/pukey-engine/src/search.rs`);
//! - `all`: all four triggers (`lowlp` + `neartie` + `doping` + `nearbust`).
//!
//! At a triggered single-slot pick where the solver's best slot differs from the actor's slot,
//! `REFLUX_ROLLOUT_K` paired rolls (default 2) play both slots with the greedy actor to the end
//! of the round from the same random seed. The solver's slot replaces the actor's only when the
//! mean paired score difference is at least `REFLUX_ROLLOUT_MIN` (default 0.25); otherwise the
//! actor's slot stays. Measured on 2026-12-24: see `docs/BENCHMARKS.md`; the default is off.
//!
//! `REFLUX_LEAF` selects the mid-turn leaf: `w` (default since 2026-12-24) = exact cardless `W`;
//! `cards` = `W` plus the learned hand-card logit correction (`models/hand_values.json`);
//! `critic` = pukey's 4-head critic on synthetic next-turn states. Measured on 32 seeds: cards
//! 25/32, critic 23/32 (24/32 at margin 0.01), `W` 26/32. On 128 seeds the cards leaf with margin
//! 0.01 cleared 117 vs 116 for the actor (column 20000 57 vs 56, column 9200000 60 vs 60) with
//! lower zero-death (83 vs 95). On 2026-12-24 the `W` leaf with margin 0.01 was promoted after a
//! paired 256-seed check on fresh ranges 70000 and 14000000: clears 236 -> 238 and 233 -> 234,
//! zero-death 171 -> 184 and 173 -> 187 (pooled 469 -> 472 clears, p = 0.69; 344 -> 371
//! zero-death, p = 0.028) against the shipped default (cards leaf).
//!
//! Documented approximations:
//! - `WinNow` leaves do not simulate level-ups / XP or Soul Shop purchases (the model sees the
//!   pre-win level and current souls).
//! - `Bust` leaves with LP > 0 are a retry of the same round with `lp - 1`; max penalties from
//!   the current turn are not carried into the retry state.
//! - `Continue` / `Draw` leaves use only `W` (plus the hand cards already rolled and the max
//!   changes they caused).
//! - The discard choice and board analysis in `reflux-full` use `ValueNet` directly.

use super::critic_leaf::CriticLeaf;
use super::hand_leaf::HandValues;
use super::macro_leaf::{parse_macro_phases, MacroCritic};
use super::gate_critic::{FullGateCritic, GateCritic};
use super::rollout_gate::{RolloutGate, T1Gate};
use super::pukey;
use super::Agent;
use crate::change;
use crate::data::{GlassKind, RuleSet, NUM_TRICKS, T_CHECK, T_COOL_OFF, T_DOUBLE_FIST};
use crate::solver::{self, Glass, PickMode, RootAction, SolverInit, World};
use crate::types::{
    ChangeInput, ContinuationLookup, LeafHand, LeafOutcome, LeafState, PlayerInput, TurnConfig,
    TurnOptions, TurnValue,
};
use crate::value::ContinuationCache;
use crate::value_model::{ValueFeatures, ValueNet};
use pukey_engine::cpu_infer::CpuNet;
use pukey_sim::action::CardKind;
use pukey_sim::state::{
    HandBuf, HandCard, FAM_ARMAGEDDON, FAM_ASTAQUILA, FAM_BRAIN_FOG, FAM_DEMONS_DECREE,
    FAM_DOUBLE, FAM_FEMMES_BLESSING, FAM_HELLSPIRYTUS, FAM_LAST_CALL, FAM_LIMIT,
    FAM_SUDDEN_DEATH, FAM_TRICK_TAX, FAM_TRIPLE, FAM_WATER_CHASER, TRICK_DOPING,
};
use pukey_sim::{Action, ChallengeState, GameData, Phase, NUM_ACTIONS};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// Scope used for the plain `reflux` agent name.
///
/// `Pick` is the fastest hybrid scope and the only one whose cost is close to the pure actor
/// (see `docs/BENCHMARKS.md`); `reflux-trick` / `reflux-full` are much slower, and
/// `reflux-search` bounds the trick search with a per-episode time budget.
const DEFAULT_SCOPE: Scope = Scope::Pick;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Scope {
    Actor,
    Pick,
    Trick,
    Full,
    Search,
}

impl Scope {
    fn parse(name: &str) -> Option<Scope> {
        match name {
            "reflux" => Some(DEFAULT_SCOPE),
            "reflux-actor" => Some(Scope::Actor),
            "reflux-pick" => Some(Scope::Pick),
            "reflux-trick" => Some(Scope::Trick),
            "reflux-full" => Some(Scope::Full),
            "reflux-search" => Some(Scope::Search),
            _ => None,
        }
    }
}

/// Default actor-override margin in round-win probability units: the solver replaces the actor
/// only when its pick EV is better by more than this fraction of `win_value - bust_value`.
/// 0.01 is the best row of the 128-seed margin sweep with the cards leaf (column 20000 57/64
/// vs 56/64 for the actor, column 9200000 60/64 vs 60/64; 117 vs 116 pooled); it excludes the
/// small-EV overrides that hurt before. See `docs/BENCHMARKS.md` for the full sweep.
const DEFAULT_MARGIN: f64 = 0.01;
/// Leaf model used for mid-turn Continue / Draw leaves (`REFLUX_LEAF`):
///
/// - `W`: the exact cardless round-win table.
/// - `Cards`: `W` plus the learned hand-card logit correction (`models/hand_values.json`, see
///   [`super::hand_leaf`]) (default).
/// - `Critic`: pukey's 4-head critic from `model.pukey` evaluated on synthetic next-turn /
///   round-start states (`super::critic_leaf`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafKind {
    W,
    Cards,
    Critic,
}

impl LeafKind {
    fn parse(s: &str) -> Option<LeafKind> {
        match s.trim().to_ascii_lowercase().as_str() {
            "w" | "exact" => Some(LeafKind::W),
            "cards" | "hand" => Some(LeafKind::Cards),
            "critic" | "pukey" => Some(LeafKind::Critic),
            _ => None,
        }
    }
}

/// Leaf model used by plain `reflux` / `reflux-trick` / `reflux-search` when `REFLUX_LEAF` is
/// not set. `W` promoted 2026-12-24 (paired 256 on fresh ranges 70000 and 14000000 vs the cards
/// leaf: clears 472 vs 469, zero-death 371 vs 344; see `docs/BENCHMARKS.md`).
const DEFAULT_LEAF: LeafKind = LeafKind::W;

/// Default per-episode time budget of the `reflux-search` scope, in milliseconds. 0 = off: exact
/// trick search did not beat budget 0 with any leaf we tried, so `reflux-search` plays the gated
/// pick solver only, like `reflux`. Set `REFLUX_BUDGET_MS` to a positive value to turn it on.
const DEFAULT_SEARCH_BUDGET_MS: u64 = 0;
/// Default option value of one active card left in hand, in round-win probability units.
const DEFAULT_CARD_BONUS: f64 = 0.0;
/// Default cap on trick-phase states expanded by one exact trick solve (`REFLUX_NODES`).
/// A late-game hand can expand millions of states and gigabytes of memo; above this cap the
/// solve stops and the decision follows the actor.
const DEFAULT_TRICK_NODE_LIMIT: usize = 150_000;
/// Default gate margin of the macro-phase critic lookahead (`REFLUX_MACRO_MARGIN`), in pukey
/// utility units (U = 5*v_round + 0.5*v_rounds + 25*p_clear + 6*p_nd; the scale spans about
/// 38 units between a win and a bust). See [`super::macro_leaf`].
const DEFAULT_MACRO_MARGIN: f64 = 0.3;
/// Default trigger mask of the gated CRN rollouts (`REFLUX_ROLLOUT`): 0 = off (`none`).
/// `nearbust` was the sixth-phase candidate default with the s11 actor (paired 256-seed columns
/// 236 / 241 clears and 184 / 186 zero-death vs 235 / 234 and 167 / 177) and was reverted
/// 2026-12-24 after the fresh-seed check (468 / 347 vs the old default 481 / 337 on seeds
/// 50000 and 12300000; see `docs/BENCHMARKS.md`, sixth phase). `REFLUX_ROLLOUT=nearbust` turns
/// it on. Bits: `ROLLOUT_LOWLP`, `ROLLOUT_NEARTIE`, `ROLLOUT_DOPING`, `ROLLOUT_NEARBUST`. See
/// [`super::rollout_gate`].
const DEFAULT_ROLLOUT_TRIGGERS: u8 = 0;
/// Default number of paired CRN rollouts per side (`REFLUX_ROLLOUT_K`).
const DEFAULT_ROLLOUT_K: u32 = 2;
/// Default minimum mean paired rollout score difference to play the solver's slot
/// (`REFLUX_ROLLOUT_MIN`).
const DEFAULT_ROLLOUT_MIN: f64 = 0.25;
/// Default near-tie threshold on `|dp|` in win-value span units (`REFLUX_ROLLOUT_TIE`).
const DEFAULT_ROLLOUT_TIE: f64 = 0.02;
/// Default handling of states with a Heaven-or-Hell override (`REFLUX_OVERRIDDEN`): `solve`
/// (default) = exact general-worlds solve, `actor` = fall back to the actor, `lastlp` = solve
/// only on the last life (`lp == 0`).
const DEFAULT_OVERRIDDEN: u8 = OVERRIDDEN_ACTOR;
const OVERRIDDEN_SOLVE: u8 = 0;
const OVERRIDDEN_ACTOR: u8 = 1;
const OVERRIDDEN_LASTLP: u8 = 2;
/// Default non-fatal bust penalty in span units (`REFLUX_LIFE_PENALTY`, default 0.0 = off).
const DEFAULT_LIFE_PENALTY: f64 = 0.0;
/// Default blend weight of the exact clean-round table in the leaf (`REFLUX_CLEAN_ALPHA`,
/// default 0.0 = off): `P_eff = (1 - alpha) * P_win + alpha * P_clean`, where `P_win` is the
/// leaf round-win probability (`W` plus the learned hand-card correction) and `P_clean = W_clean`
/// is the exact probability to win the round with zero player busts (`src/value_clean.rs`;
/// `W_clean == W` for a cardless hand, so the blend changes only leaves that hold active cards).
const DEFAULT_CLEAN_ALPHA: f64 = 0.0;

fn clean_alpha() -> f64 {
    static ALPHA: OnceLock<f64> = OnceLock::new();
    *ALPHA.get_or_init(|| env_f64("REFLUX_CLEAN_ALPHA", DEFAULT_CLEAN_ALPHA).clamp(0.0, 1.0))
}

fn clean_cache() -> &'static crate::value_clean::CleanCache {
    static CACHE: OnceLock<crate::value_clean::CleanCache> = OnceLock::new();
    CACHE.get_or_init(crate::value_clean::CleanCache::new)
}

/// Default extra pick-override margin on the last life (`REFLUX_LASTLP_MARGIN`, default 0.0 =
/// off): when `lp == 0`, the solver overrides the actor only when its pick EV beats the actor's
/// by more than `max(REFLUX_MARGIN, REFLUX_LASTLP_MARGIN) * span`.
fn lastlp_margin() -> f64 {
    static M: OnceLock<f64> = OnceLock::new();
    *M.get_or_init(|| env_f64("REFLUX_LASTLP_MARGIN", 0.0).max(0.0))
}

/// Default bust-probability gate for pick overrides (`REFLUX_BUST_EPS`, default 0.0 = off). When
/// positive, an override is rejected if the solver's pick has a higher solo-bust probability on
/// this turn than the actor's pick by more than `eps` (solver `PickCandidate::bust`).
fn bust_gate_eps() -> f64 {
    static E: OnceLock<f64> = OnceLock::new();
    *E.get_or_init(|| env_f64("REFLUX_BUST_EPS", 0.0).max(0.0))
}

/// Actor-prior ratio gate weight `k` (`REFLUX_PRIOR_K`, default 0.0 = off): the pick-override
/// threshold becomes `max(margin, k * log(pi0(actor) / pi0(best)))` in span units (idea N4).
fn prior_gate_k() -> f64 {
    static K: OnceLock<f64> = OnceLock::new();
    *K.get_or_init(|| env_f64("REFLUX_PRIOR_K", 0.0).max(0.0))
}

/// Extra margin for Bell-of-Confusion picks (`REFLUX_BELL_MARGIN`, default 0.0 = off; idea N2).
fn bell_margin() -> f64 {
    static B: OnceLock<f64> = OnceLock::new();
    *B.get_or_init(|| env_f64("REFLUX_BELL_MARGIN", 0.0).max(0.0))
}

/// EV-tie lower-bust tie-break tolerance in span units (`REFLUX_TIE_BUST`, default 0.0 = off;
/// idea N3).
fn tie_bust_eps() -> f64 {
    static T: OnceLock<f64> = OnceLock::new();
    *T.get_or_init(|| env_f64("REFLUX_TIE_BUST", 0.0).max(0.0))
}

/// Parse `REFLUX_OVERRIDDEN`: `solve` (default), `actor` or `lastlp`.
fn parse_overridden_mode(s: &str) -> Option<u8> {
    match s.trim().to_ascii_lowercase().as_str() {
        "solve" => Some(OVERRIDDEN_SOLVE),
        "actor" => Some(OVERRIDDEN_ACTOR),
        "lastlp" => Some(OVERRIDDEN_LASTLP),
        _ => None,
    }
}

fn overridden_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        std::env::var("REFLUX_OVERRIDDEN")
            .ok()
            .and_then(|v| parse_overridden_mode(&v))
            .unwrap_or(DEFAULT_OVERRIDDEN)
    })
}

fn life_penalty() -> f64 {
    static LAMBDA: OnceLock<f64> = OnceLock::new();
    *LAMBDA.get_or_init(|| env_f64("REFLUX_LIFE_PENALTY", DEFAULT_LIFE_PENALTY))
}

/// Default weight of the `p_nd` head in the leaf's win / bust values (`REFLUX_PND_WEIGHT`,
/// default 0.0 = off). With a two-head value model (`models/value_v3.rvw`), the leaf prices a
/// round win at `p_clear + beta * p_nd` and a non-fatal bust at the retry state (one more
/// `total_busts`, so its `p_nd` is low): a larger `beta` means the solver needs a larger
/// round-win gain to accept a line that loses the zero-death chance. `p_nd` is 0 for a
/// single-head model, so the knob does nothing there.
const DEFAULT_PND_WEIGHT: f64 = 0.0;

fn pnd_weight() -> f64 {
    static BETA: OnceLock<f64> = OnceLock::new();
    *BETA.get_or_init(|| env_f64("REFLUX_PND_WEIGHT", DEFAULT_PND_WEIGHT))
}

/// Default tolerance of the refit value-model pick gate (`REFLUX_POST_GATE`, default 0.0 =
/// off). When positive, a single-slot pick override is kept only if the value model puts the
/// state after the solver's pick no more than `eps` below the state after the actor's pick,
/// where the state value is `p_clear + REFLUX_POST_W * p_nd` (two-head value model, loaded
/// with `REFLUX_VALUE_MODEL`).
const DEFAULT_POST_GATE: f64 = 0.0;
/// Default weight of `p_nd` in the pick-gate value (`REFLUX_POST_W`, default 0.24 = 6/25).
const DEFAULT_POST_W: f64 = 0.24;

fn post_gate_eps() -> f64 {
    static EPS: OnceLock<f64> = OnceLock::new();
    *EPS.get_or_init(|| env_f64("REFLUX_POST_GATE", DEFAULT_POST_GATE))
}

fn post_gate_w() -> f64 {
    static W: OnceLock<f64> = OnceLock::new();
    *W.get_or_init(|| env_f64("REFLUX_POST_W", DEFAULT_POST_W))
}
/// Rollout trigger: the player is on the last life (`lp == 0`).
pub const ROLLOUT_LOWLP: u8 = 1;
/// Rollout trigger: the solver and the actor are near a tie (`|dp| <= REFLUX_ROLLOUT_TIE`).
pub const ROLLOUT_NEARTIE: u8 = 2;
/// Rollout trigger: Doping danger (pending Doping casts, or Doping in hand at high alcohol).
pub const ROLLOUT_DOPING: u8 = 4;
/// Rollout trigger: player or Femme near bust (pukey's `+6` / `+15` thresholds).
pub const ROLLOUT_NEARBUST: u8 = 8;
/// Rollout trigger preset `danger` = `lowlp` + `doping` + `nearbust` (pukey's `t+1` gate).
pub const ROLLOUT_DANGER: u8 = ROLLOUT_LOWLP | ROLLOUT_DOPING | ROLLOUT_NEARBUST;
/// Rollout trigger preset `all` = every trigger (`lowlp` + `neartie` + `doping` + `nearbust`).
pub const ROLLOUT_ALL: u8 = ROLLOUT_LOWLP | ROLLOUT_NEARTIE | ROLLOUT_DOPING | ROLLOUT_NEARBUST;

/// Doping danger of a state: a pending Doping cast (`pending_doping_casts != [0; 4]`), or the
/// Doping card in hand with at least half of the player's max alcohol.
pub fn doping_danger(st: &ChallengeState) -> bool {
    st.pending_doping_casts.iter().any(|&c| c != 0)
        || (st.player_alcohol * 2 >= st.player_alcohol_max
            && st.hand
                .iter()
                .any(|c| matches!(c.kind, CardKind::Active(k) if k as usize == TRICK_DOPING)))
}

/// Near-bust danger of a state: player alcohol within 6 of the max, or Femme alcohol within 15
/// of her max (the same thresholds as pukey's `should_expand_second_turn`).
pub fn nearbust_danger(st: &ChallengeState) -> bool {
    st.player_alcohol + 6 >= st.player_alcohol_max || st.fam_alcohol + 15 >= st.fam_alcohol_max
}

/// Pukey's adaptive `t+1` lookahead gate: last life (`lp == 0`), Doping danger or near-bust.
pub fn danger_state(st: &ChallengeState) -> bool {
    st.lp <= 0 || doping_danger(st) || nearbust_danger(st)
}

/// True for a `TrickPhase` root action whose choice can change the next turn through a glass
/// pick or a next-turn risk change: the glass-pick trick actions (Double-Fist, Bell, Pukey
/// Kiss) and Cool Off (alcohol down, alcohol max up). Check, Demon's Blessing, Heaven-or-Hell,
/// Doping, Resetting Shot and Breakthrough are not compared (Doping and the other two made the
/// trick-root probe cost 0.685 s/ep, over the +0.35 s/ep bar); plain `EndTrickPhase` is the
/// comparison alternative.
fn trick_root_action_matters(idx: usize) -> bool {
    matches!(
        Action::from_index(idx),
        Some(
            Action::UseDoubleFist
                | Action::UseBellOfConfusion
                | Action::UseCoolOff
                | Action::UsePukeyKiss
        )
    )
}

/// Parse `REFLUX_ROLLOUT`: `none`/empty = 0, `all` = every trigger, `danger` = `lowlp` +
/// `doping` + `nearbust`, or a comma list of `lowlp`, `neartie`, `doping`, `nearbust`.
pub fn parse_rollout_triggers(s: &str) -> Option<u8> {
    let mut mask = 0u8;
    for part in s.split(',') {
        match part.trim().to_ascii_lowercase().as_str() {
            "" | "none" => {}
            "lowlp" => mask |= ROLLOUT_LOWLP,
            "neartie" => mask |= ROLLOUT_NEARTIE,
            "doping" => mask |= ROLLOUT_DOPING,
            "nearbust" => mask |= ROLLOUT_NEARBUST,
            "danger" => mask |= ROLLOUT_DANGER,
            "all" => mask |= ROLLOUT_ALL,
            _ => return None,
        }
    }
    Some(mask)
}

/// Whether a single-slot pick decision triggers the gated rollouts for trigger mask `mask`:
/// `st` is the root decision state and `dp_abs` the solver-vs-actor EV gap in win-value span
/// units (only read for the `neartie` trigger).
pub fn rollout_trigger(mask: u8, st: &ChallengeState, dp_abs: f64, tie: f64) -> bool {
    if mask & ROLLOUT_NEARTIE != 0 && dp_abs <= tie {
        return true;
    }
    if mask & ROLLOUT_DANGER == ROLLOUT_DANGER {
        return danger_state(st);
    }
    (mask & ROLLOUT_LOWLP != 0 && st.lp <= 0)
        || (mask & ROLLOUT_DOPING != 0 && doping_danger(st))
        || (mask & ROLLOUT_NEARBUST != 0 && nearbust_danger(st))
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(default)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

struct RefluxAgent {
    name: String,
    scope: Scope,
    net: Arc<CpuNet>,
    value_net: ValueNet,
    /// Exact no-card round-win tables W(p_max, f_max, p, f), cached across turns.
    cont: ContinuationCache,
    /// Slots queued for consecutive SelectGlass steps (solver-chosen Double-Fist pair, or the
    /// pick attached to a solver-chosen trick action).
    pending_picks: Vec<usize>,
    /// Actor-override margin in round-win probability units (`REFLUX_MARGIN`).
    margin: f64,
    /// Per-episode time budget of `reflux-search` in milliseconds (`REFLUX_BUDGET_MS`).
    budget_ms: u64,
    /// Wall-clock start of the current episode, set on the first decision.
    episode_start: Option<std::time::Instant>,
    /// Value of an active card left in hand at a leaf, in round-win probability units
    /// (`REFLUX_CARD_BONUS`).
    card_bonus: f64,
    /// Maximum trick-phase states one exact trick solve may expand (`REFLUX_NODES`).
    trick_nodes: usize,
    /// Leaf model for Continue / Draw leaves (`REFLUX_LEAF`, default [`DEFAULT_LEAF`]).
    leaf: LeafKind,
    /// Learned hand-card weights (loaded only for `LeafKind::Cards`).
    hand_values: Option<HandValues>,
    /// Macro-phase bitmask for the critic lookahead (`REFLUX_MACRO`, default 0 = off): bits
    /// `MACRO_BOARD`, `MACRO_DISCARD`, `MACRO_FAM`, `MACRO_SHOP`.
    macro_phases: u8,
    /// Gate margin of the macro lookahead in pukey utility units (`REFLUX_MACRO_MARGIN`).
    macro_margin: f64,
    /// Critic lookahead for the macro phases (created only when `macro_phases != 0`).
    macro_critic: Option<MacroCritic>,
    /// Trigger mask of the gated CRN rollouts (`REFLUX_ROLLOUT`, default 0 = off).
    rollout_triggers: u8,
    /// Paired CRN rollouts per side (`REFLUX_ROLLOUT_K`).
    rollout_k: u32,
    /// Minimum mean paired rollout score difference to play the solver's slot
    /// (`REFLUX_ROLLOUT_MIN`).
    rollout_min: f64,
    /// Near-tie threshold on `|dp|` (`REFLUX_ROLLOUT_TIE`).
    rollout_tie: f64,
    /// Paired CRN rollout gate (created only when `rollout_triggers != 0`).
    rollout_gate: Option<RolloutGate>,
    /// Near-bust t+1 pick lookahead (idea N1; default on since 2026-12-24 afternoon, set
    /// `REFLUX_T1_GATE=0` to disable).
    t1_gate: Option<T1Gate>,
    /// Paired CRN next-turn comparisons per side (`REFLUX_T1_K`, default 2).
    t1_k: u32,
    /// Minimum mean t+1 critic-utility difference to play the solver's slot (`REFLUX_T1_MIN`).
    t1_min: f64,
    /// Pick-root T1 gate on (`REFLUX_T1_GATE`, default on).
    t1_pick: bool,
    /// Trick-root T1 gate on (`REFLUX_T1_TRICK`, default off until it passes its screen).
    t1_trick: bool,
    /// `(round, turn_in_round)` of the last `TrickPhase` decision (the gate runs only at the
    /// first trick decision of a turn, the trick root).
    last_trick_root: Option<(usize, u16)>,
    /// Actor action computed in `choose_pick` / `choose_trick` and reused by the fallback when
    /// the solver does not override (speed edit S1: one actor forward per decision).
    last_actor_action: Option<usize>,
    /// Debug counters for speed edit S2 (picks that reached `choose_pick`; picks skipped
    /// because every legal slot has the same signature).
    s2_picks: u64,
    s2_skips: u64,
}

/// Build the named reflux agent. `model` is the `.pukey` actor path (default: v9-student, the
/// weights compatible with the fixed-rule simulator).
pub fn make(name: &str, model: Option<&Path>) -> Result<Box<dyn Agent>, String> {
    let scope = Scope::parse(name).ok_or_else(|| {
        format!(
            "unknown reflux agent '{name}' (available: reflux, reflux-actor, reflux-pick, reflux-trick, reflux-full, reflux-search)"
        )
    })?;
    let path = model
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(pukey::DEFAULT_MODEL_PATH));
    if !path.is_file() {
        return Err(format!(
            "pukey model not found at '{}' (pass --model; use {} with the fixed-rule simulator)",
            path.display(),
            pukey::DEFAULT_MODEL_PATH
        ));
    }
    let net = pukey::load_net(&path)?;
    let value_net = ValueNet::load_default()?;
    let leaf = match std::env::var("REFLUX_LEAF") {
        Ok(v) if LeafKind::parse(&v).is_some() => LeafKind::parse(&v).unwrap(),
        Ok(v) => {
            return Err(format!(
                "unknown REFLUX_LEAF '{v}' (expected w, cards or critic)"
            ));
        }
        Err(_) => DEFAULT_LEAF,
    };
    let hand_values = if leaf == LeafKind::Cards {
        Some(HandValues::load_default()?)
    } else {
        None
    };
    let macro_phases = match std::env::var("REFLUX_MACRO") {
        Ok(v) => parse_macro_phases(&v).ok_or_else(|| {
            format!(
                "unknown REFLUX_MACRO '{v}' (expected all, none or a comma list of board, discard, fam, shop)"
            )
        })?,
        Err(_) => 0,
    };
    let macro_critic = if macro_phases != 0 {
        Some(MacroCritic::new(net.clone()))
    } else {
        None
    };
    if let Ok(v) = std::env::var("REFLUX_OVERRIDDEN") {
        if parse_overridden_mode(&v).is_none() {
            return Err(format!(
                "unknown REFLUX_OVERRIDDEN '{v}' (expected solve, actor or lastlp)"
            ));
        }
    }
    let rollout_triggers = match std::env::var("REFLUX_ROLLOUT") {
        Ok(v) => parse_rollout_triggers(&v).ok_or_else(|| {
            format!(
                "unknown REFLUX_ROLLOUT '{v}' (expected all, none, danger or a comma list of lowlp, neartie, doping, nearbust)"
            )
        })?,
        Err(_) => DEFAULT_ROLLOUT_TRIGGERS,
    };
    let rollout_gate = if rollout_triggers != 0 {
        Some(RolloutGate::new(net.clone()))
    } else {
        None
    };
    let t1_pick = env_u64("REFLUX_T1_GATE", 1) != 0;
    let t1_trick = env_u64("REFLUX_T1_TRICK", 0) != 0;
    let gate_mode = env_u64("REFLUX_GATE_CRITIC", 0);
    let gate_critic = if gate_mode == 1 {
        Some(GateCritic::load_default()?)
    } else {
        None
    };
    let full_gate = if gate_mode == 2 {
        Some(FullGateCritic::load_default()?)
    } else {
        None
    };
    let full_thresh = env_f64("REFLUX_FULL_GATE_THRESH", 0.1);
    let t1_gate = if t1_pick || t1_trick {
        Some(T1Gate::new(net.clone(), gate_critic, full_gate, full_thresh))
    } else {
        None
    };
    Ok(Box::new(RefluxAgent {
        name: name.to_string(),
        scope,
        net,
        value_net,
        cont: ContinuationCache::new(),
        pending_picks: Vec::new(),
        margin: env_f64("REFLUX_MARGIN", DEFAULT_MARGIN),
        budget_ms: env_u64("REFLUX_BUDGET_MS", DEFAULT_SEARCH_BUDGET_MS),
        episode_start: None,
        card_bonus: env_f64("REFLUX_CARD_BONUS", DEFAULT_CARD_BONUS),
        trick_nodes: env_usize("REFLUX_NODES", DEFAULT_TRICK_NODE_LIMIT),
        leaf,
        hand_values,
        macro_phases,
        macro_margin: env_f64("REFLUX_MACRO_MARGIN", DEFAULT_MACRO_MARGIN),
        macro_critic,
        rollout_triggers,
        rollout_k: env_u64("REFLUX_ROLLOUT_K", DEFAULT_ROLLOUT_K as u64).clamp(1, 32) as u32,
        rollout_min: env_f64("REFLUX_ROLLOUT_MIN", DEFAULT_ROLLOUT_MIN),
        rollout_tie: env_f64("REFLUX_ROLLOUT_TIE", DEFAULT_ROLLOUT_TIE),
        rollout_gate,
        t1_gate,
        t1_k: env_u64("REFLUX_T1_K", 2).clamp(1, 32) as u32,
        t1_min: env_f64("REFLUX_T1_MIN", 0.0),
        t1_pick,
        t1_trick,
        last_trick_root: None,
        last_actor_action: None,
        s2_picks: 0,
        s2_skips: 0,
    }))
}

/// Pukey-style slot signature for a `SelectGlass` shelf slot: intact / opened / ABV multiplier
/// flags, whether the slot is the fixed first Double-Fist pick, and the quantized drink
/// distribution from the public belief. Used by speed edit S2.
type SlotSig = (bool, bool, i32, bool, [i64; pukey_sim::data::NUM_DRINKS]);

fn slot_signature(st: &ChallengeState, slot: usize) -> SlotSig {
    let dist = st.belief.slot_drink_distribution(slot);
    let mut q = [0i64; pukey_sim::data::NUM_DRINKS];
    for (i, &p) in dist.iter().enumerate() {
        q[i] = (p * 1_000_000.0).round() as i64;
    }
    (
        st.glass_intact[slot],
        st.glass_opened[slot],
        st.glass_mult[slot],
        st.first_player_pick == Some(slot),
        q,
    )
}

impl Agent for RefluxAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn act(&mut self, data: &GameData, st: &ChallengeState) -> usize {
        let _fast = pukey_engine::cpu_infer::FastFmaGuard::new();
        self.act_inner(data, st)
    }
}

impl RefluxAgent {
    fn act_inner(&mut self, data: &GameData, st: &ChallengeState) -> usize {
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(data, &mut mask);
        self.last_actor_action = None;
        let fallback = |net: &Arc<CpuNet>| pukey::greedy_action_masked(net, data, st, &mask);
        self.episode_start.get_or_insert_with(std::time::Instant::now);

        if self.scope == Scope::Actor {
            self.pending_picks.clear();
            return fallback(&self.net);
        }

        match st.phase {
            Phase::SelectGlass => {
                if !self.pending_picks.is_empty() {
                    let slot = self.pending_picks.remove(0);
                    if slot < 3 {
                        let a = Action::SelectGlass(slot).to_index();
                        if mask[a] {
                            return a;
                        }
                    }
                    self.pending_picks.clear();
                }
                // Speed edit S2: skip the pick solver when there is nothing to choose (one
                // legal slot, or every legal slot has the same signature). The solver can only
                // return equal-EV candidates there and the gate follows the actor on ties.
                let mut legal_slots = [0usize; 3];
                let mut n_legal = 0usize;
                for s in 0..3 {
                    let a = Action::SelectGlass(s).to_index();
                    if a < NUM_ACTIONS && mask[a] {
                        legal_slots[n_legal] = s;
                        n_legal += 1;
                    }
                }
                if n_legal > 0 {
                    self.s2_picks += 1;
                    if n_legal == 1 {
                        self.s2_skips += 1;
                        if dbg_on() {
                            eprintln!(
                                "DBG S2 r={} t={} skip=1 slots=1 all_same=true",
                                st.round, st.turn_in_round
                            );
                        }
                        return Action::SelectGlass(legal_slots[0]).to_index();
                    }
                    #[cfg(feature = "speed-profile")]
                    let t_sig = std::time::Instant::now();
                    let sig0 = slot_signature(st, legal_slots[0]);
                    let all_same =
                        (1..n_legal).all(|k| slot_signature(st, legal_slots[k]) == sig0);
                    #[cfg(feature = "speed-profile")]
                    crate::campaign::profile::prof::add_slot_sig(t_sig.elapsed().as_nanos() as u64);
                    // The T1 gate can override at an equal-EV pick in its danger states, so the
                    // skip is only exact when T1 cannot fire (gate off, not a danger state, or
                    // a Double-Fist pair pick, where T1 does not run).
                    let t1_pair = st.double_fist_remaining >= 2
                        || (st.double_fist_remaining >= 1 && st.first_player_pick.is_none());
                    let t1_can_override = self.t1_pick
                        && self.t1_gate.is_some()
                        && danger_state(st)
                        && !t1_pair;
                    if all_same
                        && !t1_can_override
                        && !st.belief.overridden.iter().any(|o| o.is_some())
                    {
                        self.s2_skips += 1;
                        if dbg_on() {
                            eprintln!(
                                "DBG S2 r={} t={} skip=1 slots={} all_same={}",
                                st.round, st.turn_in_round, n_legal, all_same
                            );
                        }
                        return fallback(&self.net);
                    }
                }
                if let Some(a) = self.choose_pick(data, st, &mask) {
                    return a;
                }
                if let Some(a) = self.last_actor_action.take() {
                    if a < NUM_ACTIONS && mask[a] {
                        return a;
                    }
                }
                fallback(&self.net)
            }
            Phase::TrickPhase => {
                self.pending_picks.clear();
                let trick_key = (st.round, st.turn_in_round);
                let is_trick_root = self.last_trick_root != Some(trick_key);
                self.last_trick_root = Some(trick_key);
                let solve = match self.scope {
                    Scope::Trick | Scope::Full => true,
                    Scope::Search => self.within_budget(),
                    _ => false,
                };
                if solve {
                    if let Some(a) = self.choose_trick(data, st, &mask) {
                        return a;
                    }
                    if let Some(a) = self.last_actor_action.take() {
                        if a < NUM_ACTIONS && mask[a] {
                            return a;
                        }
                    }
                }
                if self.t1_trick && is_trick_root && self.t1_gate.is_some() {
                    let actor_idx = pukey::greedy_action_masked(&self.net, data, st, &mask);
                    self.last_actor_action = Some(actor_idx);
                    if actor_idx < NUM_ACTIONS && mask[actor_idx] {
                        if let Some(alt) = self.trick_t1_override(data, st, &mask, actor_idx) {
                            return alt;
                        }
                        return actor_idx;
                    }
                }
                fallback(&self.net)
            }
            Phase::BoardReroll => {
                self.pending_picks.clear();
                if self.scope == Scope::Full {
                    if let Some(a) = self.choose_board(data, st, &mask) {
                        return a;
                    }
                }
                let actor_idx = fallback(&self.net);
                if let Some(a) = self.macro_choose(data, st, actor_idx) {
                    return a;
                }
                actor_idx
            }
            Phase::DiscardExcess => {
                self.pending_picks.clear();
                if self.scope == Scope::Full {
                    if let Some(a) = self.choose_discard(data, st, &mask) {
                        return a;
                    }
                }
                let actor_idx = fallback(&self.net);
                if let Some(a) = self.macro_choose(data, st, actor_idx) {
                    return a;
                }
                actor_idx
            }
            Phase::FamRuleSuggest | Phase::SoulShop => {
                self.pending_picks.clear();
                let actor_idx = fallback(&self.net);
                if let Some(a) = self.macro_choose(data, st, actor_idx) {
                    return a;
                }
                actor_idx
            }
            Phase::Terminal { .. } => {
                self.pending_picks.clear();
                if dbg_on() && (self.s2_picks > 0 || self.s2_skips > 0) {
                    eprintln!(
                        "DBG S2 picks={} skipped={}",
                        self.s2_picks, self.s2_skips
                    );
                }
                fallback(&self.net)
            }
        }
    }
}

fn t1_stats_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("REFLUX_T1_STATS")
            .map(|v| v != "0" && !v.is_empty())
            .unwrap_or(false)
    })
}

impl Drop for RefluxAgent {
    fn drop(&mut self) {
        #[cfg(feature = "speed-profile")]
        {
            if let Some(t1) = self.t1_gate.as_ref() {
                let (evals, compares, steps, eval_hits, step_hits) = t1.stats();
                crate::campaign::profile::prof::note_t1_stats(
                    evals, compares, steps, eval_hits, step_hits,
                );
            }
        }
        if dbg_on() || t1_stats_on() {
            if let Some(t1) = self.t1_gate.as_ref() {
                let (evals, compares, steps, eval_hits, step_hits) = t1.stats();
                let (full_hits, full_misses) = t1.full_stats();
                eprintln!(
                    "DBG T1STATS compares={} evals={} eval_hits={} steps={} step_hits={} pick_ms={:.3} compact_evals={} full_hits={} full_misses={}",
                    compares, evals, eval_hits, steps, step_hits, t1.pick_ms(), t1.compact_evals(),
                    full_hits, full_misses
                );
                let (tc, to, tms) = t1.trick_stats();
                if tc > 0 {
                    eprintln!(
                        "DBG T1TSTATS compares={} overrides={} ms={:.2}",
                        tc, to, tms
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// State conversion: ChallengeState -> solver input
// ---------------------------------------------------------------------------

pub struct TurnInput {
    pub cfg: TurnConfig,
    pub shelf: [Glass; 3],
    pub revealed: [Option<Glass>; 3],
    /// General belief worlds for a state with a Heaven-or-Hell override (slot replaced, the
    /// other slots are the rest of the original multiset). `None` for the normal shelf belief;
    /// when `Some`, the solver uses these worlds instead of the permutations of `shelf`.
    pub worlds: Option<Vec<World>>,
    pub opts: TurnOptions,
    pub init: SolverInit,
}

fn glass_from_drink(data: &GameData, d_idx: u8) -> Glass {
    let d = data.drink(d_idx as usize);
    let kind = if d.alcohol_follows_bartender {
        GlassKind::A
    } else if d.ignore_per_glass_effects {
        GlassKind::W
    } else if d.alcohol >= 9 {
        GlassKind::H
    } else if d.alcohol >= 4 {
        GlassKind::Q
    } else {
        GlassKind::M
    };
    let special = d
        .additional_special_skill
        .filter(|&t| t < NUM_TRICKS);
    Glass::new(kind, special)
}

fn map_rules(st: &ChallengeState) -> RuleSet {
    let has = |i: usize| st.has_active_fam_rule(i);
    RuleSet {
        double: has(FAM_DOUBLE),
        triple: has(FAM_TRIPLE),
        demons_decree: has(FAM_DEMONS_DECREE),
        last_call: has(FAM_LAST_CALL),
        femmes_blessing: has(FAM_FEMMES_BLESSING),
        brain_fog: has(FAM_BRAIN_FOG),
        trick_tax: has(FAM_TRICK_TAX),
        water_chaser: has(FAM_WATER_CHASER),
        hellspirytus: has(FAM_HELLSPIRYTUS),
        astaquila: has(FAM_ASTAQUILA),
        sudden_death: has(FAM_SUDDEN_DEATH),
        armageddon: has(FAM_ARMAGEDDON),
    }
}

pub fn build_turn_input(data: &GameData, st: &ChallengeState) -> Option<TurnInput> {
    // States our glass model cannot represent: smashed glasses, requirement offsets from souls.
    // Heaven-or-Hell overrides are handled through general belief worlds (`TurnInput::worlds`).
    if !st.glass_intact.iter().all(|&b| b) {
        return None;
    }
    if st.round_req_alcohol_offset != 0 {
        return None;
    }
    if st.glass_drinks.iter().any(|&d| d as usize >= data.drinks.len()) {
        return None;
    }

    let limit_active = st.has_active_fam_rule(FAM_LIMIT);
    let mut hand = [0u32; NUM_TRICKS];
    for card in st.hand.iter() {
        if card.sealed {
            continue;
        }
        if let CardKind::Active(i) = card.kind {
            let idx = i as usize;
            if idx >= NUM_TRICKS {
                continue;
            }
            if limit_active {
                if let Some(lock) = st.locked_trick_type {
                    if lock as usize != idx {
                        continue;
                    }
                }
            }
            hand[idx] = hand[idx].saturating_add(1);
        }
    }
    let mut ranks = [0u8; NUM_TRICKS];
    for (i, &r) in st.skill_ranks.iter().enumerate() {
        if i < NUM_TRICKS {
            ranks[i] = r;
        }
    }

    let unlocked_arr = st.unlocked_drinks_array();
    let mut unlocked_kinds: Vec<GlassKind> = Vec::new();
    let mut reset_pool: Vec<usize> = vec![T_CHECK, T_DOUBLE_FIST, T_COOL_OFF];
    for (i, &u) in unlocked_arr.iter().enumerate() {
        if !u || i >= data.drinks.len() {
            continue;
        }
        let d = data.drink(i);
        if let Some(t) = d.additional_special_skill {
            if t < NUM_TRICKS {
                reset_pool.push(t);
            }
        }
        let g = glass_from_drink(data, i as u8);
        if d.additional_special_skill.is_some() && matches!(g.kind, GlassKind::M | GlassKind::Q) {
            unlocked_kinds.push(g.kind);
        }
    }
    reset_pool.sort_unstable();
    reset_pool.dedup();

    let cfg = TurnConfig {
        p_alc: st.player_alcohol,
        p_max: st.player_alcohol_max,
        f_alc: st.fam_alcohol,
        f_max: st.fam_alcohol_max,
        rules: map_rules(st),
        hand,
        ranks,
        hand_offset: st.hand_alcohol_offset(),
        unlocked: unlocked_kinds,
    };

    let shelf = [
        glass_from_drink(data, st.glass_drinks[0]),
        glass_from_drink(data, st.glass_drinks[1]),
        glass_from_drink(data, st.glass_drinks[2]),
    ];
    let mut revealed: [Option<Glass>; 3] = [None; 3];
    let mut opened = 0u8;
    for i in 0..3 {
        if st.glass_opened[i] {
            revealed[i] = Some(shelf[i]);
            opened |= 1 << i;
        }
    }
    let init = SolverInit {
        mult: st.glass_mult,
        doping: st.pending_doping_casts,
        pending_checks: st.pending_draw_checks.clamp(0, 255) as u8,
        opened,
    };
    let opts = TurnOptions {
        coins: st.coins.max(0),
        gauge: st.fam_rule_gauge.max(0),
        hand_limit: st.hand_limit.max(1),
        discard_coin_per_card: data.hand_discard_coin_per_card.max(0),
        reset_pool,
        legacy: false,
    };
    // Heaven-or-Hell override: the belief is a general posterior over effective drinks, not the
    // permutations of a 3-glass shelf. `consistent_worlds` is the simulator's exact posterior
    // (override applied); opened slots must agree across worlds and become the revealed glass.
    // `REFLUX_OVERRIDDEN` can keep the actor's policy in these states (`actor`), or solve them
    // only on the last life (`lastlp`).
    let overridden_state = st.belief.overridden.iter().any(|o| o.is_some());
    if overridden_state {
        match overridden_mode() {
            OVERRIDDEN_ACTOR => return None,
            OVERRIDDEN_LASTLP if st.lp > 0 => return None,
            _ => {}
        }
    }
    let worlds = if overridden_state {
        let wc = st.belief.consistent_worlds();
        let ws: Vec<World> = wc
            .as_slice()
            .iter()
            .map(|(d, w)| World {
                drinks: [
                    glass_from_drink(data, d[0]),
                    glass_from_drink(data, d[1]),
                    glass_from_drink(data, d[2]),
                ],
                w: f64::from(*w),
            })
            .collect();
        if ws.is_empty() {
            return None;
        }
        for i in 0..3 {
            if st.glass_opened[i] {
                let g = ws[0].drinks[i];
                if ws.iter().any(|x| x.drinks[i] != g) {
                    return None;
                }
                revealed[i] = Some(g);
            } else {
                revealed[i] = None;
            }
        }
        Some(ws)
    } else {
        None
    };
    Some(TurnInput {
        cfg,
        shelf,
        revealed,
        worlds,
        opts,
        init,
    })
}

// ---------------------------------------------------------------------------
// Rest-of-run value: solver leaf -> synthetic campaign state -> ValueNet
// ---------------------------------------------------------------------------

/// Reset the turn-local and round-local fields to the start of a new turn (board phase, fresh
/// board, rules cleared, reroll counter 0, free Changes recomputed), keeping run-level fields.
fn turn_start(s: &mut ChallengeState, data: &GameData) {
    s.phase = Phase::BoardReroll;
    s.glass_intact = [true; 3];
    s.glass_opened = [false; 3];
    s.glass_mult = [1; 3];
    s.fam_rule_gauge = 0;
    s.active_fam_rules = 0;
    s.reroll_count = 0;
    s.free_changes_left = 1 + s.passive_free_change_bonus + s.round_free_change_bonus;
    s.double_fist_remaining = 0;
    s.double_fist_proc_pct = 0;
    s.first_player_pick = None;
    s.bell_of_confusion_active = false;
    s.bell_proc_pct = 0;
    s.skip_player_pick = false;
    s.pukey_kiss_active = false;
    s.pukey_kiss_keep_checks = 0;
    s.pending_draw_checks = 0;
    s.pending_doping_casts = [0; 4];
    s.locked_trick_type = None;
    s.req_alcohol_addition = 0;
    s.trick_coin_cost = 0;
    s.shop_is_lose = false;
    s.shop_offers = [None; 3];
    s.shop_searches_left = 0;
    s.trip_death_pending = false;
    let _ = data;
}

/// Decoded victory coins (base + overkill bonus, scaled by the coin multipliers, capped).
fn win_coins(data: &GameData, root: &ChallengeState, leaf: &LeafState) -> i32 {
    let p = leaf.you.alcohol.max(0);
    let f = leaf.femme.alcohol.max(0);
    let mut base = (p + f) * data.challenge.victory_coin_multiplier.max(0);
    let overflow = f - leaf.femme.max;
    if overflow >= data.overkill_alcohol_margin.max(1) {
        base += overflow * data.overkill_coin_per_alcohol.max(0);
    }
    let mult = root.round_coin_multiplier as f64 * root.glass_alcohol_rule_mult().max(1) as f64;
    let earned = (base.max(0) as f64 * mult).floor() as i32;
    (leaf.coins.clamp(0, data.max_coins) + earned).clamp(0, data.max_coins)
}

/// Build the start-of-round state for the round after (or the same round on a retry): the
/// simulator's `start_new_round` reset, with round bonuses rolled over from `next_round_*`.
fn round_start_state(
    data: &GameData,
    root: &ChallengeState,
    round: usize,
    lp: i32,
    coins: i32,
) -> ChallengeState {
    let mut s = root.clone();
    turn_start(&mut s, data);
    s.round = round;
    s.turn_in_round = 0;
    s.lp = lp;
    s.player_alcohol = 0;
    s.fam_alcohol = 0;
    s.fam_alcohol_max = data.challenge_fam_alcohol_max(round);
    s.round_alc_bonus = s.next_round_alc_bonus;
    s.round_femme_penalty = 0;
    s.round_free_change_bonus = s.next_round_free_change;
    s.round_req_alcohol_offset = s.next_round_req_offset;
    s.round_coin_multiplier = s.next_round_coin_mult;
    s.next_round_alc_bonus = 0;
    s.next_round_req_offset = 0;
    s.next_round_coin_mult = 1.0;
    s.next_round_free_change = 0;
    s.next_round_draw_count = 0;
    s.next_round_draw_soul = None;
    s.free_changes_left = 1 + s.passive_free_change_bonus + s.round_free_change_bonus;
    s.recompute_player_alcohol_max(data);
    s.coins = coins.clamp(0, data.max_coins);
    s.hand = HandBuf::new();
    s
}

/// Rest-of-run value: the exact no-card round-win probability `W` ranks mid-turn leaves, and
/// `ValueNet` P(clear the 99-round run) prices the win and bust ends of the round.
///
/// - `WinNow` -> ValueNet P(clear) at the start of the next round with the victory coins
///   (`win_coins`), at least `win_value` (the same prediction with the root coins); 1.0 on
///   round 99. Results are cached per coin count.
/// - `Bust` -> `bust_value` (ValueNet at this round start with `lp - 1`, 0 on the last life),
///   minus a 1e-6 tie-break so any safe line beats a bust.
/// - `Continue` -> `bust_value + (win_value - bust_value) * W(p_max, f_max, p, f)`, clamped to
///   `[bust_value + 1e-6, win_value - 1e-6]`.
/// - `Draw` -> the same with `W(p_max, f_max, 0, 0)` (rematch: both back to 0, penalties kept).
///
/// Why this form: inside a round, let `V_win` be the value of winning the round and `V_retry`
/// the value of losing it (retrying with one life fewer, or 0 on the last life). With
/// `V(continue at (p, f)) = V_retry + (V_win - V_retry) * W(p, f)`, an action's expected value
/// is `V_retry + (V_win - V_retry) * P(win the round)`, so the best action is the one with the
/// highest round-win probability; the scale `span = win_value - bust_value` cancels out. That
/// keeps the turn search independent of `ValueNet`'s in-round and life-count gradients, which
/// a probe showed to be flat and inverted (higher player alcohol and a Check card *raise* the
/// predicted P(clear); losing a life from 2 LP to 1 LP slightly *raises* it). ValueNet only
/// sets the two ends of the scale and the small victory-coin bonus of an immediate win.
///
/// The old synthetic-state ValueNet tie-break on Continue leaves (weight 1e-4) was removed: it
/// broke exact `W` ties in the wrong direction. Exact ties are now resolved by following the
/// actor's choice (see `choose_pick`), and callers can gate overrides on
/// `(ev_best - ev_other) / span`.
pub struct CampaignTurnValue<'a> {
    data: &'a GameData,
    root: &'a ChallengeState,
    net: &'a ValueNet,
    cont: &'a ContinuationCache,
    /// ValueNet P(clear) at the next round start (same lives, root coins); 1.0 on round 99.
    win_value: f64,
    /// ValueNet P(clear) after losing this round (0 when no lives remain).
    bust_value: f64,
    /// Cache of `WinNow` values keyed by the coins carried into the next round.
    win_coin_cache: Mutex<HashMap<i32, f64>>,
    /// Hoisted W tables for the root maxima (and the Femme's Blessing reduced player max).
    /// `ContinuationCache::w` locks a mutex and hashes on every lookup; the solver reads
    /// thousands of leaves per decision with the same maxima.
    w_pmax: i32,
    w_fmax: i32,
    w_tab: std::sync::Arc<crate::value::ContinuationTable>,
    w_low_pmax: i32,
    w_low_tab: std::sync::OnceLock<std::sync::Arc<crate::value::ContinuationTable>>,
    /// Optional value of one active card left in hand at a Continue / Draw leaf, in round-win
    /// probability units (`REFLUX_CARD_BONUS`; default 0.0 = cards are free in the W model).
    card_bonus: f64,
    /// Learned hand-card weights for `LeafKind::Cards` (None = plain `W`).
    hand_values: Option<&'a HandValues>,
    /// Precomputed round-leaf clamp bounds, span, bust leaf value and clean alpha
    /// (constant for this value; hoisted out of the per-leaf path).
    leaf_lo: f64,
    leaf_hi: f64,
    leaf_span: f64,
    bust_leaf: f64,
    clean_alpha: f64,
}

const TIE_EPS: f64 = 1e-6;

/// ValueNet round-end bounds `(win_value, bust_value)` for the leaf table at `root`.
/// Depends on the root round, lives, coins, total busts and the model/data; constant for all
/// pick decisions with the same key inside an episode.
fn leaf_bounds(data: &GameData, root: &ChallengeState, net: &ValueNet) -> (f64, f64) {
    let total_rounds = data.challenge.rounds.len().max(1);
    let beta = pnd_weight();
    let win_value = if root.round >= total_rounds {
        1.0
    } else {
        #[cfg(feature = "speed-profile")]
        let t_prep = std::time::Instant::now();
        let s = round_start_state(data, root, root.round + 1, root.lp, root.coins);
        let f = ValueFeatures::from_state(data, &s);
        #[cfg(feature = "speed-profile")]
        crate::campaign::profile::prof::add_pick_prep(t_prep.elapsed().as_nanos() as u64);
        #[cfg(feature = "speed-profile")]
        let t_net = std::time::Instant::now();
        let (pc, pnd) = net.predict_pair(&f);
        #[cfg(feature = "speed-profile")]
        crate::campaign::profile::prof::add_pick_net(t_net.elapsed().as_nanos() as u64);
        (pc + beta * pnd).clamp(0.0, 1.0)
    };
    let mut bust_value = if root.lp <= 0 {
        0.0
    } else {
        #[cfg(feature = "speed-profile")]
        let t_prep = std::time::Instant::now();
        let mut s = round_start_state(data, root, root.round, root.lp - 1, root.coins);
        if beta > 0.0 {
            // The retry state is reached after a bust, so its zero-death chance is priced at
            // the one-bust state (`p_nd` falls close to 0 there for a two-head model).
            s.total_busts = s.total_busts.saturating_add(1);
        }
        let f = ValueFeatures::from_state(data, &s);
        #[cfg(feature = "speed-profile")]
        crate::campaign::profile::prof::add_pick_prep(t_prep.elapsed().as_nanos() as u64);
        #[cfg(feature = "speed-profile")]
        let t_net = std::time::Instant::now();
        let (pc, pnd) = net.predict_pair(&f);
        #[cfg(feature = "speed-profile")]
        crate::campaign::profile::prof::add_pick_net(t_net.elapsed().as_nanos() as u64);
        (pc + beta * pnd).clamp(0.0, 1.0)
    };
    if bust_value >= win_value {
        bust_value = (win_value * 0.95).max(0.0);
    }
    // `REFLUX_LIFE_PENALTY` (lambda, default 0.0): on a non-final life, price a bust at
    // `bust_value - lambda * (win_value - bust_value)`, so the solver needs a larger
    // round-win gain to accept a higher bust chance (`lp == 0` stays 0).
    let lambda = life_penalty();
    if root.lp > 0 && lambda > 0.0 {
        let span = win_value - bust_value;
        bust_value = (bust_value - lambda * span).max(0.0);
    }
    (win_value, bust_value)
}

impl<'a> CampaignTurnValue<'a> {
    pub fn new(
        data: &'a GameData,
        root: &'a ChallengeState,
        net: &'a ValueNet,
        cont: &'a ContinuationCache,
    ) -> Self {
        let (win_value, bust_value) = leaf_bounds(data, root, net);
        Self::new_with_bounds(data, root, net, cont, win_value, bust_value)
    }

    /// Like [`CampaignTurnValue::new`] with precomputed round-end bounds (see [`leaf_bounds`]).
    pub fn new_with_bounds(
        data: &'a GameData,
        root: &'a ChallengeState,
        net: &'a ValueNet,
        cont: &'a ContinuationCache,
        win_value: f64,
        bust_value: f64,
    ) -> Self {
        let w_pmax = root.player_alcohol_max.max(1);
        let w_fmax = root.fam_alcohol_max.max(1);
        let w_tab = cont.table(w_pmax, w_fmax);
        let low_raw = (root.player_alcohol_max - crate::data::FEMME_BLESSING_PENALTY).max(0);
        let w_low_pmax = low_raw.max(1);
        let w_low_tab = std::sync::OnceLock::new();
        let leaf_lo = (bust_value + TIE_EPS).min(win_value);
        let leaf_hi = (win_value - TIE_EPS).max(leaf_lo);
        let leaf_span = win_value - bust_value;
        let bust_leaf = if root.lp <= 0 {
            0.0
        } else {
            (bust_value - TIE_EPS).max(0.0)
        };
        CampaignTurnValue {
            data,
            root,
            net,
            cont,
            win_value,
            bust_value,
            win_coin_cache: Mutex::new(HashMap::new()),
            w_pmax,
            w_fmax,
            w_tab,
            w_low_pmax,
            w_low_tab,
            card_bonus: 0.0,
            hand_values: None,
            leaf_lo,
            leaf_hi,
            leaf_span,
            bust_leaf,
            clean_alpha: clean_alpha(),
        }
    }

    /// Add `bonus` (in round-win probability units) for each active card in the leaf's next-turn
    /// hand. The plain `W` model treats cards as free, so trick-phase comparisons that spend
    /// cards need this option value to avoid over-playing them.
    pub fn with_card_bonus(mut self, bonus: f64) -> Self {
        self.card_bonus = bonus.max(0.0);
        self
    }

    /// Use the learned hand-card model (`LeafKind::Cards`) for Continue / Draw leaves.
    pub fn with_hand_values(mut self, hand_values: Option<&'a HandValues>) -> Self {
        self.hand_values = hand_values;
        self
    }

    /// Number of active trick cards in a leaf's hand (livers and buzz excluded).
    fn leaf_cards(hand: &LeafHand) -> u32 {
        hand.active.iter().sum()
    }

    /// ValueNet P(clear) at the next round start (same lives, root coins); 1.0 on round 99.
    pub fn win_value(&self) -> f64 {
        self.win_value
    }

    /// ValueNet P(clear) after losing this round (0 when no lives remain).
    pub fn bust_value(&self) -> f64 {
        self.bust_value
    }

    /// Value scale `win_value - bust_value` (> 0): expected-value differences are judged in
    /// units of this span (the solver's EV is `bust + span * P(win the round)` plus a small
    /// coin bonus and the 1e-6 tie-breaks).
    pub fn span(&self) -> f64 {
        (self.win_value - self.bust_value).max(TIE_EPS)
    }

    fn predict(&self, state: &ChallengeState) -> f64 {
        let (pc, pnd) = self.net.predict_state_pair(self.data, state);
        (pc + pnd_weight() * pnd).clamp(0.0, 1.0)
    }

    /// Value of winning the round now with `coins` carried into the next round.
    fn win_leaf_value(&self, coins: i32) -> f64 {
        let total = self.data.challenge.rounds.len().max(1);
        if self.root.round >= total {
            return 1.0;
        }
        let mut cache = self.win_coin_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = cache.get(&coins) {
            return *v;
        }
        let s = round_start_state(
            self.data,
            self.root,
            self.root.round + 1,
            self.root.lp,
            coins,
        );
        let v = self.predict(&s).max(self.win_value);
        cache.insert(coins, v);
        v
    }

    /// Mid-turn leaf value for a next turn starting at `(p_alc, f_alc)` with maxes
    /// `(p_max, f_max)` and hand `hand`: `bust + span * P(win the round)`, clamped so a safe
    /// line always beats a bust and never beats an immediate win. `P(win)` is `W` (plus the
    /// optional scalar card bonus), or with [`HandValues`] the learned `W + hand cards` logit
    /// model.
    #[allow(clippy::too_many_arguments)]
    fn round_leaf_value(
        &self,
        p_max: i32,
        f_max: i32,
        p_alc: i32,
        f_alc: i32,
        hand: &LeafHand,
    ) -> f64 {
        let p_max = p_max.max(1);
        let f_max = f_max.max(1);
        let p_alc = p_alc.max(0);
        let f_alc = f_alc.max(0);
        let p_win = if p_max == self.w_pmax && f_max == self.w_fmax {
            self.w_tab.get(p_alc, f_alc)
        } else if p_max == self.w_low_pmax && f_max == self.w_fmax {
            self.w_low_tab
                .get_or_init(|| self.cont.table(p_max, f_max))
                .get(p_alc, f_alc)
        } else {
            self.cont.w(p_max, f_max, p_alc, f_alc)
        }
        .clamp(0.0, 1.0);
        let with_cards = match self.hand_values {
            Some(hv) => hv.hand_prob(p_win, hand, p_alc, p_max, f_alc, f_max)
                + self.card_bonus * Self::leaf_cards(hand) as f64,
            None if self.card_bonus == 0.0 => {
                // `p_win + 0.0 * count` is `p_win` for every finite value except that a
                // negative zero becomes positive zero; keep that bit-exact without summing.
                if p_win == 0.0 {
                    p_win + 0.0
                } else {
                    p_win
                }
            }
            None => p_win + self.card_bonus * Self::leaf_cards(hand) as f64,
        };
        let alpha = self.clean_alpha;
        let p_eff = if alpha > 0.0 {
            let p_clean = clean_cache().w_clean(p_max, f_max, p_alc, f_alc);
            (1.0 - alpha) * with_cards + alpha * p_clean
        } else {
            with_cards
        };
        (self.bust_value + self.leaf_span * p_eff).clamp(self.leaf_lo, self.leaf_hi)
    }
}

impl TurnValue for CampaignTurnValue<'_> {
    /// Leaf value = rest-of-run value of the state this outcome leads to.
    ///
    /// - `WinNow`: ValueNet P(clear) at the next round start with the victory coins (base +
    ///   overkill bonus, scaled, capped), at least `win_value`; 1.0 on round 99. (Level-ups,
    ///   XP and the Soul Shop are not simulated.)
    /// - `Bust`: `bust_value` minus a 1e-6 tie-break, or 0.0 on the last life.
    /// - `Continue`: `bust + span * W(p_max, f_max, p, f)` for the next turn.
    /// - `Draw`: `bust + span * W(p_max, f_max, 0, 0)` for the rematch.
    fn value(&self, outcome: LeafOutcome, leaf: &LeafState) -> f64 {
        match outcome {
            LeafOutcome::WinNow { .. } => {
                self.win_leaf_value(win_coins(self.data, self.root, leaf))
            }
            LeafOutcome::Bust => self.bust_leaf,
            LeafOutcome::Continue => self.round_leaf_value(
                leaf.you.max,
                leaf.femme.max,
                leaf.you.alcohol,
                leaf.femme.alcohol,
                &leaf.hand,
            ),
            LeafOutcome::Draw => {
                self.round_leaf_value(leaf.you.max, leaf.femme.max, 0, 0, &leaf.hand)
            }
        }
    }

    fn hand_independent(&self) -> bool {
        self.hand_values.is_none() && self.card_bonus == 0.0
    }

    fn continue_value(&self, you: PlayerInput, femme: PlayerInput, _coins: i32, _gauge: i32) -> f64 {
        self.round_leaf_value(
            you.max,
            femme.max,
            you.alcohol,
            femme.alcohol,
            &LeafHand::default(),
        )
    }
}

/// Leaf evaluator for one solver decision: the `W` / `W + hand cards` model or pukey's critic
/// leaf. Both expose the override-gate scale `span()` in their own units (`W` mode: `ValueNet`
/// P(clear) span; critic mode: pukey utility span).
enum DecisionValue<'a> {
    W(CampaignTurnValue<'a>),
    Critic(CriticLeaf<'a>),
}

impl DecisionValue<'_> {
    fn span(&self) -> f64 {
        match self {
            DecisionValue::W(v) => v.span(),
            DecisionValue::Critic(c) => c.span(),
        }
    }
}

impl TurnValue for DecisionValue<'_> {
    fn value(&self, outcome: LeafOutcome, leaf: &LeafState) -> f64 {
        match self {
            DecisionValue::W(v) => v.value(outcome, leaf),
            DecisionValue::Critic(c) => c.value(outcome, leaf),
        }
    }

    fn hand_independent(&self) -> bool {
        match self {
            DecisionValue::W(v) => v.hand_independent(),
            DecisionValue::Critic(_) => false,
        }
    }

    fn continue_value(&self, you: PlayerInput, femme: PlayerInput, coins: i32, gauge: i32) -> f64 {
        match self {
            DecisionValue::W(v) => v.continue_value(you, femme, coins, gauge),
            DecisionValue::Critic(c) => {
                let leaf = LeafState {
                    outcome: LeafOutcome::Continue,
                    you,
                    femme,
                    coins,
                    gauge,
                    hand: LeafHand::default(),
                };
                c.value(LeafOutcome::Continue, &leaf)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Decisions
// ---------------------------------------------------------------------------

fn dbg_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("REFLUX_DEBUG").is_some())
}

/// Gate for overriding the actor: the solver's option must beat the actor's option by more
/// than `margin * span` (in round-win probability units), plus a tiny absolute floor so float
/// noise never counts as an improvement.
fn solver_overrides(solver_ev: f64, actor_ev: f64, span: f64, margin: f64) -> bool {
    solver_ev - actor_ev > margin * span + 1e-12
}

fn root_action_for(action: Action) -> Option<RootAction> {
    match action {
        Action::EndTrickPhase => Some(RootAction::Proceed),
        Action::UseCheck(slot) if slot < 3 => Some(RootAction::Check { slot }),
        Action::UseCoolOff => Some(RootAction::CoolOff),
        Action::UseDemonsBlessing(slot) if slot < 3 => Some(RootAction::DemonsBlessing { slot }),
        Action::UseHeavenOrHell { slot, want_hell } if slot < 3 => {
            Some(RootAction::HeavenOrHell { slot, want_hell })
        }
        Action::UseDoubleFist => Some(RootAction::DoubleFist),
        Action::UseBellOfConfusion => Some(RootAction::Bell),
        Action::UseBreakthrough(slot) if slot < 3 => Some(RootAction::Breakthrough { slot }),
        Action::UsePukeyKiss => Some(RootAction::PukeyKiss),
        Action::UseDoping => Some(RootAction::Doping),
        Action::UseResettingShot => Some(RootAction::ResettingShot),
        _ => None,
    }
}

impl RefluxAgent {
    /// Gated macro-phase critic lookahead (`REFLUX_MACRO`): returns the critic's action only
    /// when the phase is enabled, it differs from the actor's legal action and its utility
    /// beats the actor's by more than `macro_margin` (pukey utility units).
    fn macro_choose(&mut self, data: &GameData, st: &ChallengeState, actor_idx: usize) -> Option<usize> {
        let phases = self.macro_phases;
        if phases == 0 {
            return None;
        }
        let margin = self.macro_margin;
        let critic = self.macro_critic.as_mut()?;
        let d = critic.decide(data, st, phases, actor_idx, margin)?;
        let over = d.overrides(margin);
        if dbg_on() && d.best != d.actor {
            eprintln!(
                "DBG MACRO phase={} r={} t={} lp={} actor={} best={} v_actor={:.4} v_best={:.4} delta={:.4} margin={:.3} override={}",
                d.phase, st.round, st.turn_in_round, st.lp, d.actor, d.best, d.v_actor, d.v_best,
                d.delta(), margin, over
            );
        }
        if over {
            Some(d.best)
        } else {
            None
        }
    }

    /// Leaf evaluator for a decision at `st` according to the selected `REFLUX_LEAF`.
    fn decision_value<'a>(&'a self, data: &'a GameData, st: &'a ChallengeState) -> DecisionValue<'a> {
        if self.leaf == LeafKind::Critic {
            DecisionValue::Critic(CriticLeaf::new(data, st, &self.net))
        } else {
            let bounds = leaf_bounds(data, st, &self.value_net);
            DecisionValue::W(
                CampaignTurnValue::new_with_bounds(
                    data,
                    st,
                    &self.value_net,
                    &self.cont,
                    bounds.0,
                    bounds.1,
                )
                .with_card_bonus(self.card_bonus)
                .with_hand_values(self.hand_values.as_ref()),
            )
        }
    }

    /// True while the `reflux-search` scope still has time left in this episode's budget.
    fn within_budget(&self) -> bool {
        if self.budget_ms == 0 {
            return false;
        }
        match self.episode_start {
            Some(t0) => t0.elapsed().as_millis() as u64 <= self.budget_ms,
            None => true,
        }
    }

    /// Trick-root T1 gate for the actor's trick action: when `REFLUX_T1_TRICK=1`, the state is in
    /// the pick gate's danger set, and the actor chooses a trick action whose choice can matter
    /// (a glass-pick trick action or a next-turn risk action), compare `EndTrickPhase` (action A)
    /// with the actor action (action B) over `REFLUX_T1_K` CRN pairs with the same `T1Gate`
    /// critic estimate. Returns `Some(EndTrickPhase)` only when `diff >= REFLUX_T1_MIN`.
    fn trick_t1_override(
        &mut self,
        data: &GameData,
        st: &ChallengeState,
        mask: &[bool; NUM_ACTIONS],
        actor_idx: usize,
    ) -> Option<usize> {
        if !danger_state(st) || !trick_root_action_matters(actor_idx) {
            return None;
        }
        let alt_idx = Action::EndTrickPhase.to_index();
        if alt_idx >= NUM_ACTIONS || !mask[alt_idx] || alt_idx == actor_idx {
            return None;
        }
        let k_pairs = self.t1_k;
        let t1_min = self.t1_min;
        let seed = (st.round as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (st.turn_in_round as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ ((alt_idx as u64) << 8)
            ^ (actor_idx as u64);
        let diff = self
            .t1_gate
            .as_mut()?
            .compare_trick_actions(data, st, alt_idx, actor_idx, k_pairs, seed)?;
        let override_alt = diff > t1_min;
        if override_alt {
            if let Some(t1) = self.t1_gate.as_mut() {
                t1.note_trick_override();
            }
        }
        if dbg_on() {
            eprintln!(
                "DBG T1T r={} t={} lp={} p={}/{} f={}/{} actor={:?} alt={:?} diff={:.3} min={:.3} override={}",
                st.round, st.turn_in_round, st.lp, st.player_alcohol, st.player_alcohol_max,
                st.fam_alcohol, st.fam_alcohol_max, Action::from_index(actor_idx),
                Action::from_index(alt_idx), diff, t1_min, override_alt
            );
        }
        if override_alt {
            Some(alt_idx)
        } else {
            None
        }
    }

    /// Exact solver for a TrickPhase decision, gated against the actor.
    ///
    /// Returns `Some(action)` only when the solver's best first action differs from the actor's
    /// action and its EV beats the actor's action EV by more than `margin * span` (in round-win
    /// probability units). Otherwise returns `None` so the caller plays the actor's action.
    fn choose_trick(
        &mut self,
        data: &GameData,
        st: &ChallengeState,
        mask: &[bool; NUM_ACTIONS],
    ) -> Option<usize> {
        let input = build_turn_input(data, st)?;
        let value = self.decision_value(data, st);
        let span = value.span();
        let cands = match input.worlds.as_deref() {
            Some(worlds) => solver::root_candidates_limited_worlds(
                &input.cfg,
                worlds,
                input.revealed,
                &value,
                &input.opts,
                &input.init,
                self.trick_nodes,
            ),
            None => solver::root_candidates_limited(
                &input.cfg,
                input.shelf,
                input.revealed,
                &value,
                &input.opts,
                &input.init,
                self.trick_nodes,
            ),
        };
        let cands = match cands {
            Ok(cands) => cands,
            Err(e) => {
                if dbg_on() {
                    eprintln!(
                        "DBG TRICK r={} t={} hand={:?} solver stopped: {}",
                        st.round, st.turn_in_round, input.cfg.hand, e
                    );
                }
                return None;
            }
        };
        let (best, best_ev) = cands.first()?;
        let actor_idx = pukey::greedy_action_masked(&self.net, data, st, mask);
        self.last_actor_action = Some(actor_idx);
        if actor_idx >= NUM_ACTIONS || !mask[actor_idx] {
            return None;
        }
        let actor_action = Action::from_index(actor_idx)?;
        let actor_root = root_action_for(actor_action)?;
        let actor_ev = cands
            .iter()
            .find(|(d, _)| d.action == actor_root)
            .map(|(_, e)| *e)?;
        if best.action == actor_root {
            return None;
        }
        if !solver_overrides(*best_ev, actor_ev, span, self.margin) {
            return None;
        }
        if dbg_on() {
            let top: Vec<(String, f64)> = cands
                .iter()
                .take(6)
                .map(|(d, e)| (format!("{:?}{:?}", d.action, d.picks), *e))
                .collect();
            eprintln!(
                "DBG TRICK r={} t={} p={}/{} f={}/{} lp={} rules={} hand={:?} solver={:?}/{:?} best_ev={:.5} actor={:?} actor_ev={:.5} span={:.5} dp={:.4} margin={:.3} override=true top={:?}",
                st.round, st.turn_in_round, st.player_alcohol, st.player_alcohol_max,
                st.fam_alcohol, st.fam_alcohol_max, st.lp, st.active_fam_rules, input.cfg.hand,
                best.action, best.picks, best_ev, actor_action, actor_ev, span,
                (best_ev - actor_ev) / span, self.margin, top
            );
        }
        let (action, picks): (Action, Vec<usize>) = match best.action {
            RootAction::Proceed => (Action::EndTrickPhase, best.picks.clone()),
            RootAction::Check { slot } if slot < 3 => (Action::UseCheck(slot), Vec::new()),
            RootAction::CoolOff => (Action::UseCoolOff, Vec::new()),
            RootAction::DemonsBlessing { slot } if slot < 3 => {
                (Action::UseDemonsBlessing(slot), Vec::new())
            }
            RootAction::HeavenOrHell { slot, want_hell } if slot < 3 => (
                Action::UseHeavenOrHell { slot, want_hell },
                Vec::new(),
            ),
            RootAction::DoubleFist => (Action::UseDoubleFist, best.picks.clone()),
            RootAction::Bell => (Action::UseBellOfConfusion, best.picks.clone()),
            RootAction::Breakthrough { slot } if slot < 3 => {
                (Action::UseBreakthrough(slot), Vec::new())
            }
            RootAction::PukeyKiss => (Action::UsePukeyKiss, best.picks.clone()),
            RootAction::Doping => (Action::UseDoping, Vec::new()),
            RootAction::ResettingShot => (Action::UseResettingShot, Vec::new()),
            _ => return None,
        };
        let idx = action.to_index();
        if idx >= NUM_ACTIONS || !mask[idx] {
            return None;
        }
        // Trick-root T1 gate for the exact-solver scopes: at a danger root where the solver or
        // actor trick action can matter, keep the solver action only when the critic estimate
        // agrees (`diff = score(solver action) - score(actor action) >= REFLUX_T1_MIN`).
        if self.t1_trick
            && self.t1_gate.is_some()
            && danger_state(st)
            && (trick_root_action_matters(actor_idx) || trick_root_action_matters(idx))
        {
            let k_pairs = self.t1_k;
            let t1_min = self.t1_min;
            let seed = (st.round as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (st.turn_in_round as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                ^ ((idx as u64) << 8)
                ^ (actor_idx as u64);
            if let Some(diff) = self
                .t1_gate
                .as_mut()
                .and_then(|t1| t1.compare_trick_actions(data, st, idx, actor_idx, k_pairs, seed))
            {
                let keep = diff > t1_min;
                if dbg_on() {
                    eprintln!(
                        "DBG T1T solver r={} t={} lp={} solver={:?} actor={:?} diff={:.3} min={:.3} keep={}",
                        st.round, st.turn_in_round, st.lp, Action::from_index(idx),
                        Action::from_index(actor_idx), diff, t1_min, keep
                    );
                }
                if !keep {
                    return None;
                }
            }
        }
        self.pending_picks = picks.into_iter().filter(|&s| s < 3).collect();
        Some(idx)
    }

    /// Exact solver for a SelectGlass decision, gated against the actor.
    ///
    /// The solver evaluates every legal pick option (`pick_candidates`). Its pick replaces the
    /// actor's pick only when the two differ and the solver's EV beats the actor's pick EV by
    /// more than `margin * span` (in round-win probability units). Ties and near-ties follow
    /// the actor, because the actor's policy prices hand cards, house-special glasses and the
    /// rest of the run while `W` ignores them.
    fn choose_pick(
        &mut self,
        data: &GameData,
        st: &ChallengeState,
        mask: &[bool; NUM_ACTIONS],
    ) -> Option<usize> {
        #[cfg(feature = "speed-profile")]
        let t_bt = std::time::Instant::now();
        let input = match build_turn_input(data, st) {
            Some(input) => input,
            None => {
                #[cfg(feature = "speed-profile")]
                crate::campaign::profile::prof::add_build_turn(
                    t_bt.elapsed().as_nanos() as u64,
                );
                return None;
            }
        };
        #[cfg(feature = "speed-profile")]
        crate::campaign::profile::prof::add_build_turn(t_bt.elapsed().as_nanos() as u64);
        let mode = if st.double_fist_remaining > 0 {
            PickMode::DoubleFist {
                remaining: st.double_fist_remaining,
                first: st.first_player_pick,
            }
        } else if st.bell_of_confusion_active {
            PickMode::Bell
        } else if st.pukey_kiss_active {
            PickMode::PukeyKiss
        } else {
            PickMode::Normal
        };
        let double_fist_pair = matches!(
            mode,
            PickMode::DoubleFist { remaining, first } if remaining >= 2 || first.is_none()
        );
        let prior_k = prior_gate_k();
        let (actor_idx, actor_lp) = if prior_k > 0.0 {
            let mut lp = [0.0f32; NUM_ACTIONS];
            let idx = pukey::greedy_action_logprobs(&self.net, data, st, &mut lp);
            (idx, Some(lp))
        } else {
            (pukey::greedy_action_masked(&self.net, data, st, mask), None)
        };
        let actor_slot = match Action::from_index(actor_idx) {
            Some(Action::SelectGlass(s)) if s < 3 && mask[actor_idx] => s,
            _ => return None,
        };
        // Speed edit S3 dedups exchangeable slot sets in the solver. At a pick where the T1
        // gate can fire the solve is not deduplicated: T1 reads the first candidate's slot at
        // exact-EV ties. The same holds when any other pick gate is active; and when the
        // deduplicated solve would override, the solve is repeated without dedup (same value
        // object) so that the original floating-point slot choice at equal-EV ties is
        // reproduced exactly.
        let dedup0 = !(self.t1_pick && self.t1_gate.is_some() && danger_state(st) && !double_fist_pair);
        let (cands, span) = {
            #[cfg(feature = "speed-profile")]
            let t_solver = std::time::Instant::now();
            #[cfg(feature = "speed-profile")]
            let t_pv = std::time::Instant::now();
            let value = self.decision_value(data, st);
            #[cfg(feature = "speed-profile")]
            crate::campaign::profile::prof::add_pick_value(t_pv.elapsed().as_nanos() as u64);
            let span = value.span();
            let solve = |dedup: bool| -> Result<Vec<solver::PickCandidate>, String> {
                match input.worlds.as_deref() {
                    Some(worlds) => solver::pick_candidates_worlds_dedup(
                        &input.cfg,
                        worlds,
                        input.revealed,
                        &value,
                        &input.opts,
                        &input.init,
                        mode,
                        dedup,
                    ),
                    None => solver::pick_candidates_dedup(
                        &input.cfg,
                        input.shelf,
                        input.revealed,
                        &value,
                        &input.opts,
                        &input.init,
                        mode,
                        dedup,
                    ),
                }
            };
            let mut cands = match solve(dedup0) {
                Ok(c) => c,
                Err(_) => {
                    #[cfg(feature = "speed-profile")]
                    crate::campaign::profile::prof::add_pick_solver(
                        t_solver.elapsed().as_nanos() as u64,
                    );
                    return None;
                }
            };
            if dedup0 {
                let gates_on = tie_bust_eps() > 0.0
                    || prior_k > 0.0
                    || self.rollout_gate.is_some()
                    || post_gate_eps() > 0.0
                    || bust_gate_eps() > 0.0
                    || (matches!(mode, PickMode::Bell) && bell_margin() > 0.0);
                let basic_override = cands.first().is_some_and(|top| {
                    let actor_ev0 = if double_fist_pair {
                        cands
                            .iter()
                            .filter(|c| c.slots.contains(&actor_slot))
                            .map(|c| c.ev)
                            .fold(f64::NEG_INFINITY, f64::max)
                    } else {
                        cands
                            .iter()
                            .find(|c| c.slots.len() == 1 && c.slots[0] == actor_slot)
                            .map(|c| c.ev)
                            .unwrap_or(f64::NEG_INFINITY)
                    };
                    let m0 = if st.lp <= 0 {
                        self.margin.max(lastlp_margin())
                    } else {
                        self.margin
                    };
                    actor_ev0.is_finite() && solver_overrides(top.ev, actor_ev0, span, m0)
                });
                if basic_override || gates_on {
                    if dbg_on() {
                        eprintln!("DBG S3RERUN");
                    }
                    #[cfg(feature = "speed-profile")]
                    let t_rerun = std::time::Instant::now();
                    let rerun = solve(false);
                    #[cfg(feature = "speed-profile")]
                    crate::campaign::profile::prof::add_pick_rerun(
                        t_rerun.elapsed().as_nanos() as u64,
                    );
                    cands = match rerun {
                        Ok(c) => c,
                        Err(_) => {
                            #[cfg(feature = "speed-profile")]
                            crate::campaign::profile::prof::add_pick_solver(
                                t_solver.elapsed().as_nanos() as u64,
                            );
                            return None;
                        }
                    };
                }
            }
            #[cfg(feature = "speed-profile")]
            crate::campaign::profile::prof::add_pick_solver(t_solver.elapsed().as_nanos() as u64);
            (cands, span)
        };
        self.last_actor_action = Some(actor_idx);
        let tie_bust = tie_bust_eps();
        let best = if tie_bust > 0.0 {
            let top = cands.first()?;
            let cutoff = top.ev - tie_bust * span;
            cands
                .iter()
                .filter(|c| c.ev >= cutoff - 1e-12)
                .min_by(|a, b| {
                    a.bust
                        .partial_cmp(&b.bust)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| b.ev.partial_cmp(&a.ev).unwrap_or(std::cmp::Ordering::Equal))
                })
                .unwrap_or(top)
        } else {
            cands.first()?
        };
        // Solver EV of the actor's pick: for the first pick of a Double-Fist pair, the best pair
        // that contains the actor's slot; otherwise the single-slot candidate for that slot.
        let actor_ev = if double_fist_pair {
            cands
                .iter()
                .filter(|c| c.slots.contains(&actor_slot))
                .map(|c| c.ev)
                .fold(f64::NEG_INFINITY, f64::max)
        } else {
            cands
                .iter()
                .find(|c| c.slots.len() == 1 && c.slots[0] == actor_slot)
                .map(|c| c.ev)
                .unwrap_or(f64::NEG_INFINITY)
        };
        if !actor_ev.is_finite() {
            return None;
        }
        // Solo-bust probability on this turn of the actor's pick (same candidate choice as
        // `actor_ev`), used by the optional `REFLUX_BUST_EPS` gate below.
        let actor_bust = if double_fist_pair {
            cands
                .iter()
                .filter(|c| c.slots.contains(&actor_slot))
                .max_by(|a, b| a.ev.partial_cmp(&b.ev).unwrap_or(std::cmp::Ordering::Equal))
                .map(|c| c.bust)
                .unwrap_or(0.0)
        } else {
            cands
                .iter()
                .find(|c| c.slots.len() == 1 && c.slots[0] == actor_slot)
                .map(|c| c.bust)
                .unwrap_or(0.0)
        };
        // Same pick (or the actor's Double-Fist first slot is part of the solver's best pair or
        // an equal-EV pair): keep the actor's action; the next decision is evaluated again.
        let delta = best.ev - actor_ev;
        let mut margin = if st.lp <= 0 { self.margin.max(lastlp_margin()) } else { self.margin };
        if matches!(mode, PickMode::Bell) {
            margin = margin.max(bell_margin());
        }
        // Actor-prior ratio gate (`REFLUX_PRIOR_K`, default off): the override threshold is
        // `max(margin, k * log(pi0(actor) / pi0(best)))` in span units, pukey's KL-regularized
        // rule. Single-slot picks only; a pair keeps the flat margin.
        let prior_ratio = match actor_lp.as_ref() {
            Some(lp) if best.slots.len() == 1 && best.slots[0] < 3 => {
                let bi = Action::SelectGlass(best.slots[0]).to_index();
                if bi < NUM_ACTIONS {
                    (f64::from(lp[actor_idx]) - f64::from(lp[bi])).max(0.0)
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };
        let thresh = margin.max(prior_k * prior_ratio);
        let mut override_best = solver_overrides(best.ev, actor_ev, span, thresh);
        // EV-tie lower-bust tie-break (`REFLUX_TIE_BUST`, default off): among candidates within
        // eps * span of the best EV, take the lowest solo-bust chance; override the actor when
        // that slot differs and has a strictly lower bust chance.
        if tie_bust > 0.0
            && best.slots.len() == 1
            && best.slots[0] != actor_slot
            && best.bust + 1e-12 < actor_bust
            && delta >= -tie_bust * span - 1e-12
        {
            override_best = true;
        }
        if dbg_on() {
            eprintln!(
                "DBG PICK r={} t={} mode={:?} p={}/{} f={}/{} lp={} rules={} hand_sum={} solver={:?} ev={:.5} actor_slot={} actor_ev={:.5} span={:.5} dp={:.4} margin={:.3} override={} bust={:.4}/{:.4}",
                st.round, st.turn_in_round, mode, st.player_alcohol, st.player_alcohol_max,
                st.fam_alcohol, st.fam_alcohol_max, st.lp, st.active_fam_rules,
                input.cfg.hand.iter().sum::<u32>(), best.slots, best.ev, actor_slot, actor_ev,
                span, if span > 0.0 { delta / span } else { 0.0 }, margin, override_best,
                best.bust, actor_bust
            );
        }
        // Gated paired CRN rollouts (`REFLUX_ROLLOUT`): at a triggered single-slot pick the
        // rollouts decide between the solver's best slot and the actor's slot.
        let mut want_best = override_best;
        if self.rollout_gate.is_some() && !double_fist_pair && best.slots.len() == 1 {
            let s_best = best.slots[0];
            let dp = if span > 0.0 { delta / span } else { 0.0 };
            let trigger = rollout_trigger(self.rollout_triggers, st, dp.abs(), self.rollout_tie);
            if trigger && s_best != actor_slot {
                let seed = (st.round as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ (st.turn_in_round as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                    ^ ((s_best as u64) << 8)
                    ^ (actor_slot as u64);
                let gate = self.rollout_gate.as_mut().unwrap();
                if let Some(pair) =
                    gate.compare_slots(data, st, s_best, actor_slot, self.rollout_k, seed)
                {
                    want_best = pair.mean_diff >= self.rollout_min;
                    if dbg_on() {
                        eprintln!(
                            "DBG ROLLOUT solver_slot={} actor_slot={} lp={} dp={:.4} pairs={} mean_diff={:.3} min={:.3} override={}",
                            s_best, actor_slot, st.lp, dp, pair.pairs, pair.mean_diff,
                            self.rollout_min, want_best
                        );
                    }
                }
            }
        }
        // Near-bust t+1 pick lookahead (`REFLUX_T1_GATE`, default on since 2026-12-24 afternoon:
        // 1024-seed paired test +32 clears (p = 0.004), zero-death +26 (p = 0.18), clears won
        // on all four columns; `REFLUX_T1_GATE=0` disables). At a pick in pukey's
        // danger gate (`danger_state`: lp == 0, pending Doping / Doping at half max, player + 6
        // >= max, Femme + 15 >= max) a single-slot pick is decided by the mean t+1 critic
        // utility difference between the solver slot and the actor slot.
        if self.t1_pick {
            if let Some(t1) = self.t1_gate.as_mut() {
                if danger_state(st) && !double_fist_pair && best.slots.len() == 1 {
                    let s_best = best.slots[0];
                    if s_best != actor_slot {
                        let seed = (st.round as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                            ^ (st.turn_in_round as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                            ^ ((s_best as u64) << 8)
                            ^ (actor_slot as u64);
                        #[cfg(feature = "speed-profile")]
                        let t_t1 = std::time::Instant::now();
                        #[cfg(feature = "speed-profile")]
                        crate::campaign::profile::prof::enter_t1();
                        let t1_out =
                            t1.compare_slots(data, st, s_best, actor_slot, self.t1_k, seed);
                        #[cfg(feature = "speed-profile")]
                        crate::campaign::profile::prof::leave_t1();
                        #[cfg(feature = "speed-profile")]
                        crate::campaign::profile::prof::add_t1_compare(
                            t_t1.elapsed().as_nanos() as u64,
                        );
                        if let Some(diff) = t1_out {
                            want_best = diff >= self.t1_min;
                            if dbg_on() {
                                eprintln!(
                                    "DBG T1 solver_slot={} actor_slot={} lp={} turn={} p={}/{} f={}/{} dp={:.4} diff={:.3} min={:.3} override={}",
                                    s_best, actor_slot, st.lp, st.turn_in_round, st.player_alcohol,
                                    st.player_alcohol_max, st.fam_alcohol, st.fam_alcohol_max,
                                    if span > 0.0 { delta / span } else { 0.0 }, diff, self.t1_min,
                                    want_best
                                );
                            }
                        }
                    }
                }
            }
        }
        // Refit value-model gate (`REFLUX_POST_GATE`, default off): drop the override when the
        // refit critic (`p_clear + REFLUX_POST_W * p_nd`) puts the state after the solver's pick
        // below the state after the actor's pick by more than the tolerance. Single-slot picks.
        let post_eps = post_gate_eps();
        if want_best && post_eps > 0.0 && !double_fist_pair && best.slots.len() == 1 {
            let s_best = best.slots[0];
            if s_best != actor_slot {
                let a = Action::SelectGlass(s_best).to_index();
                let b = Action::SelectGlass(actor_slot).to_index();
                if a < NUM_ACTIONS && b < NUM_ACTIONS && mask[a] && mask[b] {
                    let post = |act: usize| -> f64 {
                        let mut s2 = st.clone();
                        s2.step(data, act);
                        let features = ValueFeatures::from_state(data, &s2);
                        let (pc, pnd) = self.value_net.predict_pair(&features);
                        pc + post_gate_w() * pnd
                    };
                    let v_solver = post(a);
                    let v_actor = post(b);
                    let ok = v_solver + post_eps >= v_actor;
                    if dbg_on() {
                        eprintln!(
                            "DBG POSTGATE solver_slot={} actor_slot={} v_solver={:.5} v_actor={:.5} eps={:.5} override={}",
                            s_best, actor_slot, v_solver, v_actor, post_eps, ok
                        );
                    }
                    if !ok {
                        want_best = false;
                    }
                }
            }
        }
        if !want_best {
            return None;
        }
        // Bust-probability gate (`REFLUX_BUST_EPS`, default off): reject an override whose pick
        // has a higher solo-bust probability on this turn than the actor's pick by more than eps.
        let bust_eps = bust_gate_eps();
        if bust_eps > 0.0 && best.bust > actor_bust + bust_eps {
            if dbg_on() {
                eprintln!(
                    "DBG BUSTGATE solver_slot={:?} actor_slot={} bust_best={:.5} bust_actor={:.5} eps={:.5} override=false",
                    best.slots, actor_slot, best.bust, actor_bust, bust_eps
                );
            }
            return None;
        }
        // The solver's pick wins: play it (and for a Double-Fist pair, queue the second slot).
        if double_fist_pair {
            if best.slots.len() == 2 && best.slots[0] != actor_slot && best.slots[1] != actor_slot {
                let first = best.slots[0];
                let second = best.slots[1];
                let a = Action::SelectGlass(first).to_index();
                let b = Action::SelectGlass(second).to_index();
                if first < 3 && second < 3 && mask[a] && mask[b] {
                    self.pending_picks = vec![second];
                    return Some(a);
                }
            }
            return None;
        }
        let s = *best.slots.first()?;
        if s < 3 {
            let a = Action::SelectGlass(s).to_index();
            if mask[a] {
                return Some(a);
            }
        }
        None
    }

    fn choose_board(
        &mut self,
        data: &GameData,
        st: &ChallengeState,
        mask: &[bool; NUM_ACTIONS],
    ) -> Option<usize> {
        let input = build_turn_input(data, st)?;
        if input.init.mult != [1, 1, 1]
            || input.init.doping != [0; 4]
            || input.init.opened != 0
            || input.init.pending_checks != 0
        {
            return None;
        }
        let value = CampaignTurnValue::new(data, st, &self.value_net, &self.cont);
        let lock = match input.worlds.as_deref() {
            Some(worlds) => solver::solve_turn_worlds(
                &input.cfg,
                worlds,
                input.revealed,
                &value,
                &input.opts,
                &input.init,
            ),
            None => solver::solve_turn_with(&input.cfg, input.shelf, [None; 3], &value, &input.opts),
        }
        .ok()?;
        let change_in = ChangeInput {
            free: st.free_changes_left.max(0),
            paid: st.reroll_count.max(0),
            base: st.current_board_reroll_cost(data).max(1),
            coins: st.coins.max(0),
            include: true,
        };
        let info = change::analyze_with(&input.cfg, lock.ev, &change_in, &value, &input.opts);
        let want = if info.verdict == "change" {
            Action::RerollBoard
        } else {
            Action::AcceptBoard
        };
        let idx = want.to_index();
        if idx < NUM_ACTIONS && mask[idx] {
            Some(idx)
        } else {
            None
        }
    }

    /// Hand-limit discard: try each distinct card kind, shape the resulting state as the start
    /// of the next turn and keep the choice with the highest rest-of-run value.
    fn choose_discard(
        &mut self,
        data: &GameData,
        st: &ChallengeState,
        mask: &[bool; NUM_ACTIONS],
    ) -> Option<usize> {
        let mut seen: Vec<CardKind> = Vec::new();
        let mut best: Option<usize> = None;
        let mut best_v = f64::NEG_INFINITY;
        for card in st.hand.iter() {
            if seen.contains(&card.kind) {
                continue;
            }
            seen.push(card.kind);
            let a = Action::DiscardCardType(card.kind).to_index();
            if a >= NUM_ACTIONS || !mask[a] {
                continue;
            }
            let mut s = st.clone();
            let mut cards: Vec<HandCard> = s.hand.iter().copied().collect();
            if let Some(pos) = cards.iter().position(|c| c.kind == card.kind) {
                cards.remove(pos);
            } else {
                continue;
            }
            s.hand = HandBuf::from_slice(&cards);
            let mult = s.round_coin_multiplier as f64 * s.glass_alcohol_rule_mult().max(1) as f64;
            let gain = (data.hand_discard_coin_per_card.max(0) as f64 * mult).floor() as i32;
            s.coins = (s.coins + gain).clamp(0, data.max_coins);
            turn_start(&mut s, data);
            let v = self.value_net.predict_state(data, &s);
            if v.is_finite() && v > best_v {
                best_v = v;
                best = Some(a);
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::LeafHand;

    fn leaf(alcohol: i32, max: i32, fam_alcohol: i32, fam_max: i32) -> LeafState {
        LeafState {
            outcome: LeafOutcome::Continue,
            you: crate::types::PlayerInput { alcohol, max },
            femme: crate::types::PlayerInput { alcohol: fam_alcohol, max: fam_max },
            coins: 0,
            gauge: 0,
            hand: LeafHand::default(),
        }
    }

    #[test]
    fn leaf_values_are_ordered_sensibly() {
        let data = GameData::load_embedded().expect("data");
        let net = ValueNet::load_default().expect("value model");
        let mut st = ChallengeState::new(&data, 9200000);
        st.phase = Phase::BoardReroll;
        let cont = ContinuationCache::new();
        let value = CampaignTurnValue::new(&data, &st, &net, &cont);
        let cont_v = value.value(LeafOutcome::Continue, &leaf(4, 15, 4, 15));
        let win = value.value(LeafOutcome::WinNow { overkill: false }, &leaf(0, 15, 10, 15));
        let bust_zero_lp = value.value(LeafOutcome::Bust, &leaf(0, 15, 0, 15));
        assert!((0.0..=1.0).contains(&cont_v), "cont={cont_v}");
        assert!((0.0..=1.0).contains(&win), "win={win}");
        assert_eq!(bust_zero_lp, 0.0, "bust with no lives must be 0");
        assert!(win > cont_v, "win_now {win} should beat continue {cont_v}");
        assert!(win > 0.0, "win value should be positive early in the run");

        let mut last = st.clone();
        last.round = data.challenge.rounds.len();
        let v_last = CampaignTurnValue::new(&data, &last, &net, &cont);
        assert_eq!(
            v_last.value(LeafOutcome::WinNow { overkill: true }, &leaf(0, 15, 20, 15)),
            1.0,
            "winning the last round must be a cleared run"
        );
    }

    #[test]
    fn gate_only_overrides_on_a_clear_improvement() {
        // span 0.02 with margin 0.02: the solver must win by more than 0.0004 in EV.
        let (span, m) = (0.02, 0.02);
        assert!(!solver_overrides(0.5, 0.5, span, m), "exact tie follows the actor");
        assert!(!solver_overrides(0.5 + 1e-9, 0.5, span, m), "float noise follows the actor");
        assert!(
            !solver_overrides(0.5 + 0.0002, 0.5, span, m),
            "below-margin delta follows the actor"
        );
        assert!(solver_overrides(0.5 + 0.001, 0.5, span, m), "clear improvement overrides");
        // The gate is normalised by span, so the same round-win delta gives the same verdict
        // whether ValueNet reports a wide (lp = 1) or collapsed (lp = 2) span.
        assert!(solver_overrides(0.01 * 0.3, 0.0, 0.01, 0.1));
        assert!(solver_overrides(0.2 * 0.3, 0.0, 0.2, 0.1));
        assert!(!solver_overrides(0.01 * 0.05, 0.0, 0.01, 0.1));
    }

    #[test]
    fn cards_leaf_prices_hand_cards_and_matches_w_when_empty() {
        let data = GameData::load_embedded().expect("data");
        let net = ValueNet::load_default().expect("value model");
        let mut st = ChallengeState::new(&data, 9200000);
        st.phase = Phase::BoardReroll;
        let cont = ContinuationCache::new();
        let plain = CampaignTurnValue::new(&data, &st, &net, &cont);
        let mut w = [0.0f64; crate::campaign::hand_leaf::HAND_FEATURE_DIM];
        w[crate::data::T_CHECK] = 0.6; // +0.6 logit per Check
        let hv = HandValues::from_weights(w);
        let cards = CampaignTurnValue::new(&data, &st, &net, &cont).with_hand_values(Some(&hv));
        let empty = leaf(5, 15, 2, 9);
        let v_plain = plain.value(LeafOutcome::Continue, &empty);
        let v_empty = cards.value(LeafOutcome::Continue, &empty);
        assert!((v_plain - v_empty).abs() < 1e-12, "empty hand must equal W");
        let mut with_check = empty.clone();
        with_check.hand.active[crate::data::T_CHECK] = 1;
        let v_check = cards.value(LeafOutcome::Continue, &with_check);
        assert!(v_check > v_empty, "a Check in hand must raise the leaf value");
        let v_plain_check = plain.value(LeafOutcome::Continue, &with_check);
        assert!((v_plain_check - v_plain).abs() < 1e-12, "plain W ignores cards");
        let mut draw = leaf(0, 15, 0, 9);
        draw.outcome = LeafOutcome::Draw;
        draw.hand.active[crate::data::T_CHECK] = 1;
        assert!(
            cards.value(LeafOutcome::Draw, &draw) > plain.value(LeafOutcome::Draw, &draw),
            "Draw leaves get the learned card value too"
        );
    }

    #[test]
    fn leaf_values_rank_win_safe_risky_bust_and_draw_uses_zero_alcohol() {
        let data = GameData::load_embedded().expect("data");
        let net = ValueNet::load_default().expect("value model");
        let mut st = ChallengeState::new(&data, 9200000);
        st.phase = Phase::BoardReroll;
        st.round = 30;
        st.lp = 2;
        let cont = ContinuationCache::new();
        let value = CampaignTurnValue::new(&data, &st, &net, &cont);
        assert!(value.span() > 0.0, "span must be positive");
        let win = value.value(LeafOutcome::WinNow { overkill: false }, &leaf(0, 15, 15, 15));
        let safe = value.value(LeafOutcome::Continue, &leaf(1, 15, 1, 15));
        let risky = value.value(LeafOutcome::Continue, &leaf(14, 15, 1, 15));
        let bust = value.value(LeafOutcome::Bust, &leaf(0, 15, 0, 15));
        assert!(win > safe, "win {win} must beat safe continue {safe}");
        assert!(safe > risky, "safe continue {safe} must beat risky {risky}");
        assert!(risky > bust, "even a risky safe line {risky} beats a bust {bust}");
        assert!(bust > 0.0, "a bust with lives in hand is still worth something");
        let draw = value.value(LeafOutcome::Draw, &leaf(5, 15, 10, 15));
        let zero = value.value(LeafOutcome::Continue, &leaf(0, 15, 0, 15));
        assert!((draw - zero).abs() < 1e-12, "draw uses W(0, 0): {draw} vs {zero}");

        let mut last_life = st.clone();
        last_life.lp = 0;
        let v = CampaignTurnValue::new(&data, &last_life, &net, &cont);
        assert_eq!(
            v.value(LeafOutcome::Bust, &leaf(0, 15, 0, 15)),
            0.0,
            "a bust on the last life ends the run"
        );
        let risky_last = v.value(LeafOutcome::Continue, &leaf(14, 15, 0, 15));
        assert!(risky_last > 0.0, "a safe line on the last life beats a bust");
    }

    fn direct_agent(scope: Scope, budget_ms: u64) -> RefluxAgent {
        let net = pukey::load_net(Path::new(pukey::DEFAULT_MODEL_PATH)).expect("actor");
        RefluxAgent {
            name: "direct".to_string(),
            scope,
            net,
            value_net: ValueNet::load_default().expect("value model"),
            cont: ContinuationCache::new(),
            pending_picks: Vec::new(),
            margin: DEFAULT_MARGIN,
            budget_ms,
            episode_start: None,
            card_bonus: DEFAULT_CARD_BONUS,
            trick_nodes: DEFAULT_TRICK_NODE_LIMIT,
            leaf: LeafKind::W,
            hand_values: None,
            macro_phases: 0,
            macro_margin: DEFAULT_MACRO_MARGIN,
            macro_critic: None,
            rollout_triggers: DEFAULT_ROLLOUT_TRIGGERS,
            rollout_k: DEFAULT_ROLLOUT_K,
            rollout_min: DEFAULT_ROLLOUT_MIN,
            rollout_tie: DEFAULT_ROLLOUT_TIE,
            rollout_gate: None,
            t1_gate: None,
            t1_k: 4,
            t1_min: 0.0,
            t1_pick: true,
            t1_trick: false,
            last_trick_root: None,
            last_actor_action: None,
            s2_picks: 0,
            s2_skips: 0,
        }
    }

    #[test]
    fn search_scope_spent_budget_plays_actor_tricks_and_keeps_gated_picks() {
        let data = GameData::load_embedded().expect("data");
        let mut search = direct_agent(Scope::Search, 5_000);
        let mut actor = direct_agent(Scope::Actor, 0);
        let mut pick = direct_agent(Scope::Pick, 0);
        // Force the budget to be already spent.
        search.episode_start = Some(std::time::Instant::now() - std::time::Duration::from_secs(60));
        let mut st = ChallengeState::new(&data, 9200000);
        let mut mask = [false; NUM_ACTIONS];
        let (mut picks, mut tricks) = (0, 0);
        for _ in 0..150 {
            if st.is_terminal() {
                break;
            }
            mask.fill(false);
            st.legal_action_mask(&data, &mut mask);
            let a = search.act(&data, &st);
            assert!(a < NUM_ACTIONS && mask[a], "legal action");
            match st.phase {
                Phase::TrickPhase => {
                    tricks += 1;
                    assert_eq!(a, actor.act(&data, &st), "spent budget: actor trick action");
                }
                Phase::SelectGlass => {
                    picks += 1;
                    assert_eq!(a, pick.act(&data, &st), "gated pick solver still runs");
                }
                _ => assert_eq!(a, actor.act(&data, &st), "other phases use the actor"),
            }
            st.step(&data, a);
        }
        assert!(picks > 0, "test must reach selects");
        let _ = tricks;

        // With budget left the search scope is deterministic in TrickPhase.
        let mut s1 = direct_agent(Scope::Search, 60_000);
        let mut s2 = direct_agent(Scope::Search, 60_000);
        let mut st = ChallengeState::new(&data, 9200000);
        let mut seen_trick = false;
        for _ in 0..60 {
            if st.is_terminal() {
                break;
            }
            let a1 = s1.act(&data, &st);
            let a2 = s2.act(&data, &st);
            assert_eq!(a1, a2, "search scope must be deterministic");
            if st.phase == Phase::TrickPhase {
                seen_trick = true;
            }
            st.step(&data, a1);
        }
        assert!(seen_trick, "test must reach a trick phase");
    }

    #[test]
    fn search_budget_zero_matches_pick_scope() {
        let data = GameData::load_embedded().expect("data");
        assert!(
            !direct_agent(Scope::Search, 0).within_budget(),
            "budget 0 must disable trick search even at elapsed 0 ms"
        );
        assert!(
            direct_agent(Scope::Search, 60_000).within_budget(),
            "a positive budget is active"
        );
        let mut search = direct_agent(Scope::Search, 0);
        let mut pick = direct_agent(Scope::Pick, 0);
        let mut actor = direct_agent(Scope::Actor, 0);
        let mut st = ChallengeState::new(&data, 9200000);
        let mut seen_trick = 0;
        for _ in 0..200 {
            if st.is_terminal() {
                break;
            }
            let a = search.act(&data, &st);
            assert_eq!(a, pick.act(&data, &st), "budget-0 search plays like the pick scope");
            if st.phase == Phase::TrickPhase {
                assert_eq!(a, actor.act(&data, &st), "trick phases use the actor");
                seen_trick += 1;
            }
            st.step(&data, a);
        }
        assert!(seen_trick > 0, "test must reach trick phases");
    }

    #[test]
    fn trick_search_node_limit_falls_back_to_actor() {
        let data = GameData::load_embedded().expect("data");
        let mut st = ChallengeState::new(&data, 9200000);
        let mut mask = [false; NUM_ACTIONS];
        let mut actor = direct_agent(Scope::Actor, 0);
        let mut found = false;
        for _ in 0..80 {
            if st.is_terminal() {
                break;
            }
            if st.phase == Phase::TrickPhase {
                let cards = st
                    .hand
                    .iter()
                    .filter(|c| matches!(c.kind, CardKind::Active(_)) && !c.sealed)
                    .count();
                if cards > 0 {
                    mask.fill(false);
                    st.legal_action_mask(&data, &mut mask);
                    let mut limited = direct_agent(Scope::Trick, 0);
                    limited.trick_nodes = 0;
                    assert_eq!(
                        limited.choose_trick(&data, &st, &mask),
                        None,
                        "a solve that cannot expand any state must follow the actor"
                    );
                    let mut unlimited = direct_agent(Scope::Trick, 0);
                    if let Some(a) = unlimited.choose_trick(&data, &st, &mask) {
                        assert!(a < NUM_ACTIONS && mask[a], "override must be a legal action");
                    }
                    found = true;
                    break;
                }
            }
            mask.fill(false);
            st.legal_action_mask(&data, &mut mask);
            let a = actor.act(&data, &st);
            st.step(&data, a);
        }
        assert!(found, "test must reach a trick phase with an active card");
    }
}
