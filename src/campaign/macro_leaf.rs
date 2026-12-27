//! Macro-phase critic lookahead (`REFLUX_MACRO`, experiment #3 of `docs/IDEAS_PUKEY_STRATEGY_V2.md`).
//!
//! The `reflux` hybrid uses pukey-ai's greedy actor for the four macro phases: `BoardReroll`
//! (Accept / Change), `DiscardExcess`, `FamRuleSuggest` (Accept / Change) and `SoulShop`
//! (buy an offer / leave). This module adds an optional one-step lookahead for those phases that
//! scores the state after each legal action with pukey's 4-head critic (the same critic and
//! utility as `super::critic_leaf` and `vendor/pukey-engine/src/search.rs`):
//!
//! ```text
//! U(state) = 5.0 * v_round * disc + 0.5 * v_rounds + 25.0 * p_clear + 6.0 * p_nd
//! w_bust   = 100.0 on the last life (lp == 0), else 2.0
//! disc     = 0.99 ^ (turns advanced since the decision)
//! ```
//!
//! Terminal states use the search leaf rules: a cleared run is `5 + 25 + 6 * [no new busts]`;
//! a lost run is `-w_bust`; a non-terminal state with a new bust is a bust leaf
//! (`0.5 * v_rounds + 25.0 * p_clear - w_bust`, `v_round = p_nd = 0`).
//!
//! Per phase (every branch is produced by the simulator's own CRN helpers; `root_crn` is
//! `st.root_crn_seed()`, and all branches of one decision share one small critic-head cache):
//!
//! - **BoardReroll** (`MACRO_BOARD`): accept = `U` after `AcceptBoard` (TrickPhase); reroll =
//!   weighted mean over `belief_board_reroll_branches(data, RerollBoard, crn, 0x1111)`, each
//!   branch (BoardReroll, paid, fresh board) stepped through `AcceptBoard` so both sides are
//!   compared in TrickPhase.
//! - **FamRuleSuggest** (`MACRO_FAM`): accept = weighted mean over
//!   `belief_fam_accept_branches(data, crn, 0x3333)`, each branch stepped through `AcceptBoard`;
//!   change = weighted mean over the top `FAM_CHANGE_TOP_K` proposals of
//!   `belief_fam_change_branches(data, crn, FAM_CHANGE_TOP_K)`, each proposal valued by its own
//!   accept branches (change, then accept).
//! - **DiscardExcess** (`MACRO_DISCARD`): for each distinct card kind in hand, step
//!   `DiscardCardType(kind)`; if the hand is still over the limit, take the best of the
//!   remaining discards (chain capped at `DISCARD_CHAIN_MAX` steps); else `U` of the state
//!   after the draw / new turn. Discards do not consume the simulator RNG, so all candidates
//!   share the same draw stream.
//! - **SoulShop** (`MACRO_SHOP`): leave = `U` after `LeaveSoulShop`; buy offer `k` = `U` after
//!   `BuySoulOffer(k)` and, if the shop is still open, `LeaveSoulShop` ("buy k then leave"
//!   against "leave now", both at the next-round state).
//!
//! Gate: the critic's action replaces the actor's only when it differs from the actor's legal
//! action and `U(best) - U(actor) > margin` (in utility units; [`MacroCritic::decide`] returns
//! the raw comparison so callers can sweep the margin). Ties and near-ties keep the actor's
//! action. The lookahead is deterministic and never panics.
//!
//! Documented approximations: one macro action only (no multi-step lookahead inside the chance
//! branches; e.g. "change, then accept" does not consider a second change), `FamRuleSuggest`
//! proposal set truncated to `FAM_CHANGE_TOP_K`, discard chain capped, and the critic is a
//! learned value function, not an exact continuation value.

use super::critic_leaf::{W_BUST_FATAL, W_BUST_NONFATAL, W_CLEAR, W_ND, W_ROUND, W_ROUNDS};
use pukey_engine::cpu_infer::{CpuNet, CpuScratch};
use pukey_sim::{Action, ChallengeState, GameData, Phase, NUM_ACTIONS, OBS_DIM, ROUND_TURN_GAMMA};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

/// Phase bits for [`MacroCritic::decide`] and [`parse_macro_phases`].
pub const MACRO_BOARD: u8 = 1;
pub const MACRO_DISCARD: u8 = 2;
pub const MACRO_FAM: u8 = 4;
pub const MACRO_SHOP: u8 = 8;
/// All four macro phases.
pub const MACRO_ALL: u8 = MACRO_BOARD | MACRO_DISCARD | MACRO_FAM | MACRO_SHOP;

/// Number of `ChangeFamRule` proposals valued by the FamRuleSuggest lookahead.
const FAM_CHANGE_TOP_K: usize = 3;
/// Maximum number of consecutive `DiscardCardType` steps valued in one discard candidate.
const DISCARD_CHAIN_MAX: u32 = 4;
/// Salt for the BoardReroll branch helper (same value pukey-search uses for its reroll branch).
const BOARD_SALT: u64 = 0x1111;
/// Salt for the FamRule accept branch helper (same value pukey-search uses).
const FAM_SALT: u64 = 0x3333;

/// Parse the `REFLUX_MACRO` value: `""` / `none` / `off` -> 0; `all` -> [`MACRO_ALL`];
/// comma-separated tokens `board`, `discard`|`excess`, `fam`|`famrule`, `shop`|`soulshop`.
/// Unknown tokens return `None`.
pub fn parse_macro_phases(s: &str) -> Option<u8> {
    let t = s.trim().to_ascii_lowercase();
    if t.is_empty() || t == "none" || t == "off" {
        return Some(0);
    }
    if t == "all" {
        return Some(MACRO_ALL);
    }
    let mut mask = 0u8;
    for tok in t.split(',') {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        mask |= match tok {
            "board" | "boardreroll" | "reroll" => MACRO_BOARD,
            "discard" | "excess" | "discardexcess" => MACRO_DISCARD,
            "fam" | "famrule" | "famrulesuggest" | "famrule_suggest" | "rule" => MACRO_FAM,
            "shop" | "soulshop" | "soul_shop" | "soul" => MACRO_SHOP,
            "none" | "off" => 0,
            _ => return None,
        };
    }
    Some(mask)
}

/// One lookahead comparison: the actor's action against the critic's best legal action.
#[derive(Clone, Copy, Debug)]
pub struct MacroDecision {
    /// `"board"`, `"discard"`, `"fam"` or `"shop"`.
    pub phase: &'static str,
    /// The actor's action index.
    pub actor: usize,
    /// The critic's best legal action index (== `actor` when the actor ties for best).
    pub best: usize,
    /// Critic utility of the actor's action.
    pub v_actor: f64,
    /// Critic utility of the best action (== `v_actor` when `best == actor`).
    pub v_best: f64,
}

impl MacroDecision {
    /// `v_best - v_actor` (utility units; `<= 0` when the actor is best).
    pub fn delta(&self) -> f64 {
        self.v_best - self.v_actor
    }

    /// True when the critic's best action differs from the actor's and beats it by more than
    /// `margin` utility units.
    pub fn overrides(&self, margin: f64) -> bool {
        self.best != self.actor && self.delta() > margin
    }
}

/// Root context shared by every leaf of one decision.
#[derive(Clone, Copy, Debug)]
struct Ctx {
    root_turn: i32,
    root_busts: u16,
    w_bust: f64,
}

impl Ctx {
    fn from_root(root: &ChallengeState) -> Self {
        Ctx {
            root_turn: i32::from(root.turn_in_round),
            root_busts: root.total_busts,
            w_bust: if root.lp <= 0 {
                W_BUST_FATAL
            } else {
                W_BUST_NONFATAL
            },
        }
    }
}

/// FNV-1a over the observation bit patterns; keys the per-decision critic-head cache.
fn obs_hash(obs: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in obs {
        h ^= u64::from(v.to_bits());
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Utility of a terminal state, or `None` for a live state.
fn terminal_value(ctx: &Ctx, st: &ChallengeState) -> Option<f64> {
    match st.phase {
        Phase::Terminal { cleared: true } => Some(
            W_ROUND
                + W_CLEAR
                + if st.total_busts == ctx.root_busts {
                    W_ND
                } else {
                    0.0
                },
        ),
        Phase::Terminal { cleared: false } => Some(-ctx.w_bust),
        _ => None,
    }
}

type HeadCache = HashMap<u64, [f64; 4]>;

/// Critic-based one-step lookahead for the four macro phases. Holds the shared actor/critic
/// network and one scratch buffer; create one per episode agent.
pub struct MacroCritic {
    net: Arc<CpuNet>,
    scratch: CpuScratch,
    eval_count: u64,
    eval_nanos: u64,
}

impl MacroCritic {
    pub fn new(net: Arc<CpuNet>) -> Self {
        MacroCritic {
            net,
            scratch: CpuScratch::new(),
            eval_count: 0,
            eval_nanos: 0,
        }
    }

    /// `(critic forwards, nanoseconds spent in forwards)` since this evaluator was created.
    pub fn eval_stats(&self) -> (u64, u64) {
        (self.eval_count, self.eval_nanos)
    }

    /// Critic heads `(v_rounds, v_round, p_clear, p_nd)` for `st`, cached by observation hash
    /// within one decision.
    fn heads(&mut self, data: &GameData, st: &ChallengeState, cache: &mut HeadCache) -> [f64; 4] {
        let mut obs = [0.0f32; OBS_DIM];
        st.write_obs(data, &mut obs);
        let key = obs_hash(&obs);
        if let Some(h) = cache.get(&key) {
            return *h;
        }
        let t0 = Instant::now();
        let (vrds, vr, pc, pnd) = self.net.infer_critic_one(&obs, &mut self.scratch);
        self.eval_count += 1;
        self.eval_nanos += t0.elapsed().as_nanos() as u64;
        let h = [
            f64::from(vrds),
            f64::from(vr),
            f64::from(pc),
            f64::from(pnd),
        ];
        cache.insert(key, h);
        h
    }

    /// Pukey-search utility of any simulator state reached from a decision with context `ctx`.
    fn state_value(
        &mut self,
        data: &GameData,
        ctx: &Ctx,
        st: &ChallengeState,
        cache: &mut HeadCache,
    ) -> f64 {
        if let Some(v) = terminal_value(ctx, st) {
            return v;
        }
        let h = self.heads(data, st, cache);
        if st.total_busts > ctx.root_busts {
            // Bust leaf (new bust, round not over yet): v_round = 0, p_nd = 0.
            return W_ROUNDS * h[0] + W_CLEAR * h[2] - ctx.w_bust;
        }
        let dt = (i32::from(st.turn_in_round) - ctx.root_turn).max(0);
        let disc = f64::from(ROUND_TURN_GAMMA).powi(dt);
        W_ROUND * disc * h[1] + W_ROUNDS * h[0] + W_CLEAR * h[2] + W_ND * h[3]
    }

    /// Value of "accept the pending Fam rule, then accept the board": weighted mean over the
    /// simulator's `belief_fam_accept_branches` (BoardReroll states), each stepped through
    /// `AcceptBoard` so the critic sees TrickPhase.
    fn fam_accept_value(
        &mut self,
        data: &GameData,
        ctx: &Ctx,
        st: &ChallengeState,
        crn: u64,
        cache: &mut HeadCache,
    ) -> Option<f64> {
        let branches = st.belief_fam_accept_branches(data, crn, FAM_SALT);
        let accept = Action::AcceptBoard.to_index();
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for (w, mut b) in branches {
            if b.phase == Phase::BoardReroll {
                b.step(data, accept);
            }
            let v = self.state_value(data, ctx, &b, cache);
            let w = f64::from(w);
            acc += w * v;
            wsum += w;
        }
        if wsum > 0.0 && wsum.is_finite() {
            Some(acc / wsum)
        } else {
            None
        }
    }

    /// BoardReroll candidates: AcceptBoard and (when legal) RerollBoard.
    fn eval_board(
        &mut self,
        data: &GameData,
        ctx: &Ctx,
        st: &ChallengeState,
        mask: &[bool; NUM_ACTIONS],
        cache: &mut HeadCache,
    ) -> Vec<(usize, f64)> {
        let mut out = Vec::with_capacity(2);
        let crn = st.root_crn_seed();
        let accept = Action::AcceptBoard.to_index();
        if mask[accept] {
            let mut s = st.clone();
            s.step(data, accept);
            out.push((accept, self.state_value(data, ctx, &s, cache)));
        }
        let reroll = Action::RerollBoard.to_index();
        if mask[reroll] {
            let branches = st.belief_board_reroll_branches(data, reroll, crn, BOARD_SALT);
            let mut acc = 0.0f64;
            let mut wsum = 0.0f64;
            for (w, mut b) in branches {
                if b.phase == Phase::BoardReroll {
                    b.step(data, accept);
                }
                let v = self.state_value(data, ctx, &b, cache);
                let w = f64::from(w);
                acc += w * v;
                wsum += w;
            }
            if wsum > 0.0 && wsum.is_finite() {
                out.push((reroll, acc / wsum));
            }
        }
        out
    }

    /// FamRuleSuggest candidates: AcceptFamRule and (when legal) ChangeFamRule -> accept.
    fn eval_fam(
        &mut self,
        data: &GameData,
        ctx: &Ctx,
        st: &ChallengeState,
        mask: &[bool; NUM_ACTIONS],
        cache: &mut HeadCache,
    ) -> Vec<(usize, f64)> {
        let mut out = Vec::with_capacity(2);
        let crn = st.root_crn_seed();
        let accept = Action::AcceptFamRule.to_index();
        if mask[accept] {
            if let Some(v) = self.fam_accept_value(data, ctx, st, crn, cache) {
                out.push((accept, v));
            }
        }
        let change = Action::ChangeFamRule.to_index();
        if mask[change] {
            let proposals = st.belief_fam_change_branches(data, crn, FAM_CHANGE_TOP_K);
            let mut acc = 0.0f64;
            let mut wsum = 0.0f64;
            for (w, p) in proposals {
                let v = if p.phase == Phase::FamRuleSuggest {
                    match self.fam_accept_value(data, ctx, &p, crn, cache) {
                        Some(v) => v,
                        None => continue,
                    }
                } else {
                    self.state_value(data, ctx, &p, cache)
                };
                let w = f64::from(w);
                acc += w * v;
                wsum += w;
            }
            if wsum > 0.0 && wsum.is_finite() {
                out.push((change, acc / wsum));
            }
        }
        out
    }

    /// Best value after discarding from a DiscardExcess state for at most `depth` more steps.
    fn discard_continuation(
        &mut self,
        data: &GameData,
        ctx: &Ctx,
        st: &ChallengeState,
        depth: u32,
        cache: &mut HeadCache,
    ) -> f64 {
        if depth == 0 || st.phase != Phase::DiscardExcess {
            return self.state_value(data, ctx, st, cache);
        }
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(data, &mut mask);
        let cands = discard_candidates(st, &mask);
        if cands.is_empty() {
            return self.state_value(data, ctx, st, cache);
        }
        let mut best = f64::NEG_INFINITY;
        for idx in cands {
            let mut s = st.clone();
            s.step(data, idx);
            let v = self.discard_continuation(data, ctx, &s, depth - 1, cache);
            if v > best {
                best = v;
            }
        }
        best
    }

    /// DiscardExcess candidates: one per distinct card kind in hand.
    fn eval_discard(
        &mut self,
        data: &GameData,
        ctx: &Ctx,
        st: &ChallengeState,
        mask: &[bool; NUM_ACTIONS],
        cache: &mut HeadCache,
    ) -> Vec<(usize, f64)> {
        let mut out = Vec::new();
        for idx in discard_candidates(st, mask) {
            let mut s = st.clone();
            s.step(data, idx);
            let v = self.discard_continuation(data, ctx, &s, DISCARD_CHAIN_MAX - 1, cache);
            out.push((idx, v));
        }
        out
    }

    /// SoulShop candidates: LeaveSoulShop and each legal BuySoulOffer(k) ("buy k, then leave").
    fn eval_shop(
        &mut self,
        data: &GameData,
        ctx: &Ctx,
        st: &ChallengeState,
        mask: &[bool; NUM_ACTIONS],
        cache: &mut HeadCache,
    ) -> Vec<(usize, f64)> {
        let mut out = Vec::new();
        let leave = Action::LeaveSoulShop.to_index();
        if mask[leave] {
            let mut s = st.clone();
            s.step(data, leave);
            out.push((leave, self.state_value(data, ctx, &s, cache)));
        }
        for k in 0..3 {
            let buy = Action::BuySoulOffer(k).to_index();
            if buy >= NUM_ACTIONS || !mask[buy] {
                continue;
            }
            let mut s = st.clone();
            s.step(data, buy);
            if s.phase == Phase::SoulShop {
                s.step(data, leave);
            }
            out.push((buy, self.state_value(data, ctx, &s, cache)));
        }
        out
    }

    /// Compare the actor's macro action with the critic's best legal action.
    ///
    /// Returns `None` when the phase bit for `st.phase` is not in `phases`, the state is not a
    /// macro phase, `actor_idx` is not a legal action, fewer than two legal actions exist, or a
    /// candidate value is not finite. `best` is the argmax over the phase's legal actions (ties
    /// keep the actor's action).
    pub fn decide(
        &mut self,
        data: &GameData,
        st: &ChallengeState,
        phases: u8,
        actor_idx: usize,
        margin: f64,
    ) -> Option<MacroDecision> {
        let _ = margin;
        let (phase_name, bit) = match st.phase {
            Phase::BoardReroll => ("board", MACRO_BOARD),
            Phase::DiscardExcess => ("discard", MACRO_DISCARD),
            Phase::FamRuleSuggest => ("fam", MACRO_FAM),
            Phase::SoulShop => ("shop", MACRO_SHOP),
            _ => return None,
        };
        if phases & bit == 0 {
            return None;
        }
        if actor_idx >= NUM_ACTIONS {
            return None;
        }
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(data, &mut mask);
        if !mask[actor_idx] {
            return None;
        }
        let legal_count = mask.iter().filter(|&&ok| ok).count();
        if legal_count < 2 {
            return None;
        }
        let ctx = Ctx::from_root(st);
        let mut cache: HeadCache = HashMap::new();
        let cands = match bit {
            MACRO_BOARD => self.eval_board(data, &ctx, st, &mask, &mut cache),
            MACRO_DISCARD => self.eval_discard(data, &ctx, st, &mask, &mut cache),
            MACRO_FAM => self.eval_fam(data, &ctx, st, &mask, &mut cache),
            _ => self.eval_shop(data, &ctx, st, &mask, &mut cache),
        };
        if cands.len() < 2 {
            return None;
        }
        if cands.iter().any(|(_, v)| !v.is_finite()) {
            return None;
        }
        let (_, v_actor) = cands.iter().find(|(a, _)| *a == actor_idx).copied()?;
        let mut best = actor_idx;
        let mut v_best = v_actor;
        for &(a, v) in &cands {
            if a != actor_idx && v > v_best {
                best = a;
                v_best = v;
            }
        }
        Some(MacroDecision {
            phase: phase_name,
            actor: actor_idx,
            best,
            v_actor,
            v_best: if best == actor_idx { v_actor } else { v_best },
        })
    }

    /// `Some(best)` when [`MacroCritic::decide`] says the critic's action differs from the
    /// actor's and beats it by more than `margin` utility units; else `None`.
    pub fn choose(
        &mut self,
        data: &GameData,
        st: &ChallengeState,
        phases: u8,
        actor_idx: usize,
        margin: f64,
    ) -> Option<usize> {
        let d = self.decide(data, st, phases, actor_idx, margin)?;
        if d.overrides(margin) {
            Some(d.best)
        } else {
            None
        }
    }
}

/// Distinct legal `DiscardCardType` action indices for the cards in hand.
fn discard_candidates(st: &ChallengeState, mask: &[bool; NUM_ACTIONS]) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    for card in st.hand.iter() {
        let idx = Action::DiscardCardType(card.kind).to_index();
        if idx < NUM_ACTIONS && mask[idx] && !out.contains(&idx) {
            out.push(idx);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn load_net() -> Arc<CpuNet> {
        Arc::new(
            CpuNet::load_pukey(Path::new("reference/pukey-ai/release-v9/model.pukey"))
                .expect("model"),
        )
    }

    #[test]
    fn parse_macro_phases_cases() {
        assert_eq!(parse_macro_phases(""), Some(0));
        assert_eq!(parse_macro_phases("  "), Some(0));
        assert_eq!(parse_macro_phases("none"), Some(0));
        assert_eq!(parse_macro_phases("OFF"), Some(0));
        assert_eq!(parse_macro_phases("all"), Some(MACRO_ALL));
        assert_eq!(parse_macro_phases("ALL"), Some(15));
        assert_eq!(parse_macro_phases("board"), Some(MACRO_BOARD));
        assert_eq!(parse_macro_phases("board, discard ,shop"), Some(11));
        assert_eq!(parse_macro_phases("excess"), Some(MACRO_DISCARD));
        assert_eq!(parse_macro_phases("famrule"), Some(MACRO_FAM));
        assert_eq!(parse_macro_phases("fam"), Some(MACRO_FAM));
        assert_eq!(parse_macro_phases("soulshop"), Some(MACRO_SHOP));
        assert_eq!(parse_macro_phases("board,fam,shop,discard"), Some(15));
        assert_eq!(parse_macro_phases("bogus"), None);
        assert_eq!(parse_macro_phases("board,bogus"), None);
    }

    #[test]
    fn decision_gate_and_delta() {
        let d = MacroDecision {
            phase: "board",
            actor: 0,
            best: 1,
            v_actor: 10.0,
            v_best: 10.5,
        };
        assert!((d.delta() - 0.5).abs() < 1e-12);
        assert!(d.overrides(0.3));
        assert!(!d.overrides(0.5));
        assert!(!d.overrides(0.6));
        let same = MacroDecision {
            phase: "board",
            actor: 0,
            best: 0,
            v_actor: 10.0,
            v_best: 10.0,
        };
        assert!(!same.overrides(-1.0), "same action never overrides");
        assert_eq!(same.delta(), 0.0);
    }

    #[test]
    fn terminal_utility_matches_pukey_search() {
        let data = GameData::load_embedded().expect("data");
        let mut st = ChallengeState::new(&data, 20000);
        let mut ctx = Ctx::from_root(&st);
        ctx.w_bust = W_BUST_FATAL;
        st.phase = Phase::Terminal { cleared: true };
        st.total_busts = ctx.root_busts;
        assert_eq!(terminal_value(&ctx, &st), Some(36.0));
        st.total_busts = ctx.root_busts + 1;
        assert_eq!(terminal_value(&ctx, &st), Some(30.0));
        st.phase = Phase::Terminal { cleared: false };
        assert_eq!(terminal_value(&ctx, &st), Some(-100.0));
        ctx.w_bust = W_BUST_NONFATAL;
        assert_eq!(terminal_value(&ctx, &st), Some(-2.0));
        // A live state has no terminal value.
        let fresh = ChallengeState::new(&data, 20000);
        assert_eq!(terminal_value(&ctx, &fresh), None);
    }

    #[test]
    fn disabled_phase_is_none_and_runs_no_critic() {
        let data = GameData::load_embedded().expect("data");
        let net = load_net();
        let mut st = ChallengeState::new(&data, 20000);
        assert_eq!(st.phase, Phase::BoardReroll);
        let actor = Action::AcceptBoard.to_index();
        let mut mc = MacroCritic::new(net);
        assert!(mc.decide(&data, &st, 0, actor, 0.0).is_none());
        assert!(mc
            .decide(&data, &st, MACRO_DISCARD | MACRO_FAM | MACRO_SHOP, actor, 0.0)
            .is_none());
        assert!(mc.choose(&data, &st, 0, actor, 0.0).is_none());
        assert_eq!(mc.eval_stats().0, 0, "no critic forwards for a disabled phase");
        // Out-of-range actor index is rejected without a critic call.
        assert!(mc.decide(&data, &st, MACRO_ALL, NUM_ACTIONS, 0.0).is_none());
        assert_eq!(mc.eval_stats().0, 0);
    }

    #[test]
    fn board_decide_returns_values() {
        let data = GameData::load_embedded().expect("data");
        let net = load_net();
        let mut st = ChallengeState::new(&data, 20000);
        st.coins = 400;
        let actor = Action::AcceptBoard.to_index();
        let mut mc = MacroCritic::new(net);
        let d = mc.decide(&data, &st, MACRO_BOARD, actor, 0.0).expect("decision");
        assert_eq!(d.phase, "board");
        assert_eq!(d.actor, actor);
        assert!(d.v_actor.is_finite() && d.v_best.is_finite());
        assert!(d.v_best >= d.v_actor - 1e-12);
        assert!(
            mc.eval_stats().0 >= 2,
            "accept + stratified reroll branches must run the critic, forwards = {}",
            mc.eval_stats().0
        );
        // Deterministic and stable across calls (fresh cache each decision).
        let d2 = mc.decide(&data, &st, MACRO_BOARD, actor, 0.0).expect("decision");
        assert_eq!(d2.best, d.best);
        assert_eq!(d2.v_actor, d.v_actor);
        assert_eq!(d2.v_best, d.v_best);
        // The actor's legal action must be accepted as `actor` (reroll is legal with coins).
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(&data, &mut mask);
        assert!(mask[Action::RerollBoard.to_index()]);
        let dr = mc
            .decide(&data, &st, MACRO_BOARD, Action::RerollBoard.to_index(), 0.0)
            .expect("decision");
        assert_eq!(dr.actor, Action::RerollBoard.to_index());
        assert!(dr.v_best >= dr.v_actor - 1e-12);
    }
}
