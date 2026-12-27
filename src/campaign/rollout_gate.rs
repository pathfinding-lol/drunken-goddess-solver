//! Gated paired CRN rollouts for the `reflux` agent (experiment #5 of
//! `docs/IDEAS_PUKEY_STRATEGY_V2.md`).
//!
//! At a single-slot `SelectGlass` pick decision the module compares two legal slots `A` and `B`
//! with `k_pairs` paired rollouts. Each pair clones the decision state twice, gives both clones
//! the same fresh simulator RNG seed (Common Random Numbers: `seed ^ gamma * (k + 1)`, a
//! SplitMix64 step, so the two legs see the same board draws / fam rule rolls), applies
//! `SelectGlass(slot_a)` to leg A and `SelectGlass(slot_b)` to leg B, and then plays both legs
//! with the greedy pukey actor (one forward pass per decision, single legal actions applied
//! directly, the same loop as `campaign::run_episode`) until the round is decided:
//!
//! - **won** (score 1.0): a cleared terminal state, or `rounds_cleared()` increased (round won,
//!   Win-Shop entered, or next round started);
//! - **lost** (score 0.0): a non-cleared terminal state, a new player bust (`total_busts`
//!   increased; a both-bust draw does not count), or the step cap [`MAX_ROLLOUT_STEPS`].
//!
//! The score of a pair is `score(A) - score(B)`; [`RolloutPair::mean_diff`] is the mean over the
//! pairs (`(a_wins - b_wins) / k_pairs`, ties count 0). The comparison is deterministic for a
//! given `(state, slot_a, slot_b, k_pairs, seed)` and never panics.
//!
//! Documented approximations: the continuations use the greedy actor only (no solver, no
//! lookahead), a rollout stops at the end of the round (not the episode), and a pick that leads
//! to a both-bust draw simply continues the rollout. Only single-slot picks are compared: the
//! first pick of a Double-Fist pair (two slots) returns `None`; the second pick of a pair is a
//! single-slot decision and is accepted.

use super::critic_leaf::{
    critic_heads_batch_cached, hash_obs, Heads, W_BUST_FATAL, W_BUST_NONFATAL, W_CLEAR, W_ND,
    W_ROUND, W_ROUNDS,
};
use super::gate_critic::{FullGateCritic, GateCritic};
use super::pukey::{greedy_action, greedy_action_masked};
use pukey_engine::cpu_infer::{CriticBatchScratch, CpuNet, CpuScratch};
use pukey_sim::{Action, ChallengeState, GameData, OBS_DIM, Phase, Rng, NUM_ACTIONS};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Maximum number of greedy-actor steps in one rollout; a rollout that has not reached a
/// round win or loss by then counts as lost.
pub const MAX_ROLLOUT_STEPS: u64 = 600;

/// SplitMix64 gamma used to derive the per-pair CRN seed.
const CRN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// Result of one paired-rollout comparison (see [`RolloutGate::compare_slots`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct RolloutPair {
    /// `(a_wins - b_wins) / pairs` in `[-1, 1]`.
    pub mean_diff: f64,
    /// Pairs where leg A won the round and leg B did not.
    pub a_wins: u32,
    /// Pairs where leg B won the round and leg A did not.
    pub b_wins: u32,
    /// Number of pairs played (`0` when both slots are equal).
    pub pairs: u32,
    /// Total greedy-actor steps over both legs of all pairs.
    pub steps: u64,
    /// Wall time of the whole comparison in nanoseconds (clones + rollouts).
    pub nanos: u64,
}

/// Paired CRN rollout evaluator; one instance per episode agent (it only holds the shared
/// network and counters, and is `Send`).
pub struct RolloutGate {
    net: Arc<CpuNet>,
    rollouts: u64,
    compares: u64,
}

impl RolloutGate {
    /// Build a gate around the actor network (the rollout policy is the greedy actor).
    pub fn new(net: Arc<CpuNet>) -> Self {
        Self {
            net,
            rollouts: 0,
            compares: 0,
        }
    }

    /// `(rollouts played, decisions compared)` since the last [`RolloutGate::reset_stats`].
    pub fn stats(&self) -> (u64, u64) {
        (self.rollouts, self.compares)
    }

    /// Reset the [`RolloutGate::stats`] counters.
    pub fn reset_stats(&mut self) {
        self.rollouts = 0;
        self.compares = 0;
    }

    /// Compare two legal single-slot picks `slot_a` and `slot_b` at the `SelectGlass` state
    /// `st` with `k_pairs` paired CRN rollouts (see the module docs).
    ///
    /// Returns `None` when `st` is not a single-slot `SelectGlass` decision state, when a slot
    /// is not legal (`slot >= 3` or its mask bit is clear), or when `k_pairs == 0`. Returns a
    /// zero comparison (`pairs == 0`) when `slot_a == slot_b`.
    pub fn compare_slots(
        &mut self,
        data: &GameData,
        st: &ChallengeState,
        slot_a: usize,
        slot_b: usize,
        k_pairs: u32,
        seed: u64,
    ) -> Option<RolloutPair> {
        if k_pairs == 0 || slot_a >= 3 || slot_b >= 3 || st.phase != Phase::SelectGlass {
            return None;
        }
        // First pick of a Double-Fist pair: two slots are still open, not a single-slot pick.
        if st.double_fist_remaining > 0 && st.first_player_pick.is_none() {
            return None;
        }
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(data, &mut mask);
        let mut any = false;
        for (a, &ok) in mask.iter().enumerate() {
            if !ok {
                continue;
            }
            match Action::from_index(a) {
                Some(Action::SelectGlass(s)) if s < 3 => any = true,
                _ => return None,
            }
        }
        if !any {
            return None;
        }
        let ia = Action::SelectGlass(slot_a).to_index();
        let ib = Action::SelectGlass(slot_b).to_index();
        if !mask[ia] || !mask[ib] {
            return None;
        }
        self.compares += 1;
        if slot_a == slot_b {
            return Some(RolloutPair::default());
        }
        let t0 = Instant::now();
        let root_rounds = st.rounds_cleared();
        let root_busts = st.total_busts;
        let mut out = RolloutPair {
            pairs: k_pairs,
            ..Default::default()
        };
        for k in 0..k_pairs {
            let pair_seed = seed ^ CRN_GAMMA.wrapping_mul(k as u64 + 1);
            let mut a = st.clone();
            let mut b = st.clone();
            a.rng = Rng::new(pair_seed);
            b.rng = Rng::new(pair_seed);
            a.step(data, ia);
            b.step(data, ib);
            let (wa, sa) = play_rollout(&self.net, data, &mut a, root_rounds, root_busts);
            let (wb, sb) = play_rollout(&self.net, data, &mut b, root_rounds, root_busts);
            out.steps += sa + sb;
            if wa && !wb {
                out.a_wins += 1;
            } else if wb && !wa {
                out.b_wins += 1;
            }
            self.rollouts += 2;
        }
        out.nanos = t0.elapsed().as_nanos() as u64;
        out.mean_diff = (out.a_wins as f64 - out.b_wins as f64) / k_pairs as f64;
        Some(out)
    }
}

/// Maximum number of greedy-actor steps after the pick before the t+1 state is scored
/// (non-combat phases such as DiscardExcess / FamRuleSuggest / SoulShop are stepped through).
pub const T1_MAX_STEPS: u64 = 24;

/// Near-bust turn `t+1` pick lookahead (idea N1 of `docs/IDEAS_PUKEY_STRATEGY_V3.md`). At a
/// single-slot `SelectGlass` pick, each leg applies the pick with the same CRN RNG seed and
/// walks to the state at the start of the next turn (BoardReroll / TrickPhase / SelectGlass with
/// `turn_in_round` advanced; non-combat phases in between are stepped through with the greedy
/// actor). The t+1 state is scored with pukey's 4-head critic utility
/// `5 v_round + 0.5 v_rounds + 25 p_clear + 6 p_nd`; a non-fatal player bust scores the critic
/// utility with `p_nd = 0` minus `W_BUST_NONFATAL`; a fatal bust or lost run scores
/// `-W_BUST_FATAL`; a round win scores `W_ROUND + W_CLEAR + W_ND * [no busts]`. The mean score
/// difference (leg A minus leg B) is compared against `REFLUX_T1_MIN` in critic utility units.
/// End of one T1 compare leg: a finished constant/terminal score, or a state that needs a
/// critic evaluation (deferred so all critic observations of a compare can run in one batch).
enum LegEnd {
    Score(f64),
    Critic {
        state: ChallengeState,
        p_nd: bool,
        bust: bool,
    },
}

pub struct T1Gate {
    net: Arc<CpuNet>,
    scratch: CpuScratch,
    batch_scratch: CriticBatchScratch,
    gate_critic: Option<GateCritic>,
    full_gate: Option<FullGateCritic>,
    full_thresh: f64,
    full_hits: u64,
    full_misses: u64,
    evals: u64,
    compares: u64,
    steps: u64,
    eval_hits: u64,
    step_hits: u64,
    compact_evals: u64,
    pick_nanos: u64,
    trick_compares: u64,
    trick_overrides: u64,
    trick_nanos: u64,
    dump_ep: Option<u64>,
    root_dump_ep: Option<u64>,
}

/// Optional data dump for the compact gate-critic workflow (`REFLUX_GATE_DUMP=<prefix>`,
/// default off). Each full-critic evaluation writes one fixed-width record to `<prefix>.bin`
/// (obs f32[398], full heads f32[4] = v_rounds/v_round/p_clear/p_nd, `p_nd` flag u8, episode
/// u32); each compared pick writes one JSON line to `<prefix>.cmps.jsonl` with its leg records.
struct GateDump {
    bin: File,
    cmps: File,
    rows: u64,
}

#[derive(Clone, Copy)]
struct DumpLeg {
    pair: u32,
    side: u8,
    row: u32,
    constant: f64,
}

static GATE_DUMP: OnceLock<Option<Mutex<GateDump>>> = OnceLock::new();
static GATE_DUMP_EP: AtomicU64 = AtomicU64::new(0);
static ROOT_DUMP: OnceLock<Option<Mutex<File>>> = OnceLock::new();
static ROOT_DUMP_EP: AtomicU64 = AtomicU64::new(0);

fn root_dump() -> &'static Option<Mutex<File>> {
    ROOT_DUMP.get_or_init(|| {
        let prefix = std::env::var("REFLUX_GATE_ROOT_DUMP").ok()?;
        let prefix = prefix.trim().to_string();
        if prefix.is_empty() {
            return None;
        }
        let path = format!("{prefix}.root.bin");
        let f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)
            .unwrap_or_else(|e| panic!("REFLUX_GATE_ROOT_DUMP: {path}: {e}"));
        Some(Mutex::new(f))
    })
}

fn write_root_row(
    ep: u64,
    obs: &[f32; OBS_DIM],
    slot_a: usize,
    slot_b: usize,
    k: u32,
    diff: f64,
) {
    let Some(d) = root_dump().as_ref() else { return };
    let mut buf = Vec::with_capacity(OBS_DIM * 4 + 25);
    for &v in obs.iter() {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&(slot_a as u32).to_le_bytes());
    buf.extend_from_slice(&(slot_b as u32).to_le_bytes());
    buf.extend_from_slice(&k.to_le_bytes());
    buf.extend_from_slice(&diff.to_le_bytes());
    buf.push(u8::from(diff >= 0.0));
    buf.extend_from_slice(&(ep as u32).to_le_bytes());
    d.lock()
        .unwrap_or_else(|e| e.into_inner())
        .write_all(&buf)
        .expect("REFLUX_GATE_ROOT_DUMP write");
}

fn gate_dump() -> &'static Option<Mutex<GateDump>> {
    GATE_DUMP.get_or_init(|| {
        let prefix = std::env::var("REFLUX_GATE_DUMP").ok()?;
        let prefix = prefix.trim().to_string();
        if prefix.is_empty() {
            return None;
        }
        let open = |suffix: &str| -> File {
            let path = format!("{prefix}{suffix}");
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&path)
                .unwrap_or_else(|e| panic!("REFLUX_GATE_DUMP: {path}: {e}"))
        };
        Some(Mutex::new(GateDump {
            bin: open(".bin"),
            cmps: open(".cmps.jsonl"),
            rows: 0,
        }))
    })
}

fn new_dump_ep() -> Option<u64> {
    gate_dump()
        .as_ref()
        .map(|_| GATE_DUMP_EP.fetch_add(1, Ordering::Relaxed))
}

impl GateDump {
    fn write_row(&mut self, obs: &[f32; OBS_DIM], heads: &Heads, p_nd: bool, ep: u64) -> u32 {
        let mut buf = Vec::with_capacity(OBS_DIM * 4 + 21);
        for &v in obs.iter() {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in [
            heads.v_rounds as f32,
            heads.v_round as f32,
            heads.p_clear as f32,
            heads.p_nd as f32,
        ] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.push(if p_nd { 1 } else { 0 });
        buf.extend_from_slice(&(ep as u32).to_le_bytes());
        self.bin
            .write_all(&buf)
            .expect("REFLUX_GATE_DUMP bin write");
        let row = self.rows as u32;
        self.rows += 1;
        row
    }

    fn write_compare(&mut self, ep: u64, k: u32, a: usize, b: usize, seed: u64, legs: &[DumpLeg]) {
        let mut line = String::new();
        let _ = write!(
            &mut line,
            "{{\"ep\":{ep},\"k\":{k},\"a\":{a},\"b\":{b},\"seed\":{seed},\"legs\":["
        );
        for (i, l) in legs.iter().enumerate() {
            if i > 0 {
                line.push(',');
            }
            let _ = write!(
                &mut line,
                "[{},{},{},{:?}]", l.pair, l.side, l.row, l.constant
            );
        }
        line.push_str("]}\n");
        self.cmps
            .write_all(line.as_bytes())
            .expect("REFLUX_GATE_DUMP compare write");
    }
}

/// Process-wide actor-step cache for the T1 leg walks: exact `(obs bytes, legal mask)` ->
/// greedy actor action (upstream `search.rs` actor cache). Results are a pure function of the
/// observation and mask, so hits are bit-identical to a fresh actor forward.
const ACTOR_CACHE_CAP: usize = 32_768;

struct ActorCache {
    map: HashMap<u128, usize>,
}

fn actor_cache() -> &'static Mutex<ActorCache> {
    static CACHE: OnceLock<Mutex<ActorCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(ActorCache { map: HashMap::new() }))
}

/// 128-bit key of `(obs, mask)`: `hash_obs` mixed with the legal-action mask bits.
fn actor_step_key(obs: &[f32; OBS_DIM], mask: &[bool; NUM_ACTIONS]) -> u128 {
    let mut m_bits = 0u64;
    for (i, &ok) in mask.iter().enumerate() {
        if ok && i < 64 {
            m_bits |= 1u64 << i;
        }
    }
    let m_lo = m_bits.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let m_hi = m_bits.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb);
    hash_obs(obs) ^ (((m_hi as u128) << 64) | (m_lo as u128))
}

impl T1Gate {
    pub fn new(
        net: Arc<CpuNet>,
        gate_critic: Option<GateCritic>,
        full_gate: Option<FullGateCritic>,
        full_thresh: f64,
    ) -> Self {
        let dump_ep = if gate_critic.is_none() && full_gate.is_none() {
            new_dump_ep()
        } else {
            None
        };
        let root_dump_ep = if root_dump().is_some() {
            Some(ROOT_DUMP_EP.fetch_add(1, Ordering::Relaxed))
        } else {
            None
        };
        Self {
            net,
            scratch: CpuScratch::new(),
            batch_scratch: CriticBatchScratch::new(),
            gate_critic,
            full_gate,
            full_thresh,
            full_hits: 0,
            full_misses: 0,
            evals: 0,
            compares: 0,
            steps: 0,
            eval_hits: 0,
            step_hits: 0,
            compact_evals: 0,
            pick_nanos: 0,
            trick_compares: 0,
            trick_overrides: 0,
            trick_nanos: 0,
            dump_ep,
            root_dump_ep,
        }
    }

    /// Wall time spent in pick `compare_slots` compares (milliseconds).
    pub fn pick_ms(&self) -> f64 {
        self.pick_nanos as f64 / 1_000_000.0
    }

    /// Critic evaluations served by the compact gate critic (`REFLUX_GATE_CRITIC`).
    pub fn compact_evals(&self) -> u64 {
        self.compact_evals
    }

    /// `(confident full-gate hits, fallbacks to the exact compare)`.
    pub fn full_stats(&self) -> (u64, u64) {
        (self.full_hits, self.full_misses)
    }

    /// `(critic evals, decisions compared, greedy actor steps in the legs, critic cache hits,
    /// actor cache hits)` since construction. `evals` / `steps` count every lookup; `eval_hits`
    /// / `step_hits` are the subset served from the process-wide caches. Legs = `2 * compares
    /// * k_pairs` (for distinct slots), so `steps / legs` is the mean walk length.
    pub fn stats(&self) -> (u64, u64, u64, u64, u64) {
        (self.evals, self.compares, self.steps, self.eval_hits, self.step_hits)
    }

    /// Trick-root subset: `(trick compares, trick overrides, milliseconds spent in trick
    /// compares)` since construction. `compares` / `evals` / `steps` include this work.
    pub fn trick_stats(&self) -> (u64, u64, f64) {
        (
            self.trick_compares,
            self.trick_overrides,
            self.trick_nanos as f64 / 1_000_000.0,
        )
    }

    pub fn note_trick_override(&mut self) {
        self.trick_overrides += 1;
    }

    /// Resolve a batch of leg end states: terminal/constant legs keep their score; critic legs
    /// are collected and evaluated with one custom batched forward per up-to-4 observations
    /// (cache hits and duplicate observations are served without a forward). Scores, cache
    /// hit counts and dump rows are identical to the per-leg path.
    fn resolve_legs(
        &mut self,
        data: &GameData,
        ends: Vec<LegEnd>,
    ) -> Vec<(f64, Option<(u32, f64)>)> {
        let mut out = vec![(0.0f64, None); ends.len()];
        let mut pending_idx: Vec<usize> = Vec::new();
        let mut pending_obs: Vec<[f32; OBS_DIM]> = Vec::new();
        let mut pending_pnd: Vec<bool> = Vec::new();
        let mut pending_bust: Vec<bool> = Vec::new();
        #[cfg(feature = "speed-profile")]
        let t_critic = Instant::now();
        let mut any_pending = false;
        for (idx, end) in ends.into_iter().enumerate() {
            match end {
                LegEnd::Score(v) => out[idx] = (v, None),
                LegEnd::Critic {
                    state,
                    p_nd,
                    bust,
                } => {
                    let mut obs = [0.0f32; OBS_DIM];
                    state.write_obs(data, &mut obs);
                    pending_idx.push(idx);
                    pending_obs.push(obs);
                    pending_pnd.push(p_nd);
                    pending_bust.push(bust);
                    any_pending = true;
                }
            }
        }
        if !any_pending {
            return out;
        }
        self.evals += pending_idx.len() as u64;
        if let Some(gc) = self.gate_critic.as_mut() {
            // Compact gate critic path (not batched; used only when configured).
            for pi in 0..pending_idx.len() {
                self.compact_evals += 1;
                let u = f64::from(gc.utility(&pending_obs[pi], pending_pnd[pi]));
                let (score, offset) = if pending_bust[pi] {
                    (u - W_BUST_NONFATAL, -W_BUST_NONFATAL)
                } else {
                    (u, 0.0)
                };
                let _ = offset;
                out[pending_idx[pi]] = (score, None);
            }
            #[cfg(feature = "speed-profile")]
            crate::campaign::profile::prof::add_t1_critic(t_critic.elapsed().as_nanos() as u64);
            return out;
        }
        let total = pending_idx.len();
        let mut start = 0usize;
        while start < total {
            let c = (total - start).min(4);
            let (heads, hits) = critic_heads_batch_cached(
                &self.net,
                &pending_obs[start..start + c],
                &mut self.scratch,
                &mut self.batch_scratch,
            );
            for j in 0..c {
                let pi = start + j;
                let h = heads[j];
                if hits[j] {
                    self.eval_hits += 1;
                }
                let u = W_ROUND * h.v_round
                    + W_ROUNDS * h.v_rounds
                    + W_CLEAR * h.p_clear
                    + if pending_pnd[pi] { W_ND * h.p_nd } else { 0.0 };
                let (score, offset) = if pending_bust[pi] {
                    (u - W_BUST_NONFATAL, -W_BUST_NONFATAL)
                } else {
                    (u, 0.0)
                };
                let row = if let Some(ep) = self.dump_ep {
                    gate_dump().as_ref().map(|d| {
                        d.lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .write_row(&pending_obs[pi], &h, pending_pnd[pi], ep)
                    })
                } else {
                    None
                };
                out[pending_idx[pi]] = (score, row.map(|r| (r, offset)));
            }
            start += c;
        }
        #[cfg(feature = "speed-profile")]
        crate::campaign::profile::prof::add_t1_critic(t_critic.elapsed().as_nanos() as u64);
        out
    }

    /// One greedy-actor step of a leg: cached by exact `(obs, mask)`; on a miss it uses
    /// `greedy_action_masked` with the mask the leg already computed.
    fn leg_actor_action(
        &mut self,
        data: &GameData,
        s: &ChallengeState,
        mask: &[bool; NUM_ACTIONS],
    ) -> usize {
        let mut obs = [0.0f32; OBS_DIM];
        s.write_obs(data, &mut obs);
        let key = actor_step_key(&obs, mask);
        if let Some(a) = {
            let c = actor_cache().lock().unwrap_or_else(|e| e.into_inner());
            c.map.get(&key).copied()
        } {
            self.step_hits += 1;
            return a;
        }
        let a = greedy_action_masked(&self.net, data, s, mask);
        let mut c = actor_cache().lock().unwrap_or_else(|e| e.into_inner());
        if c.map.len() >= ACTOR_CACHE_CAP {
            c.map.clear();
        }
        c.map.insert(key, a);
        a
    }

    fn leg_walk(
        &mut self,
        data: &GameData,
        st: &ChallengeState,
        action_idx: usize,
        root_rounds: usize,
        root_busts: u16,
        root_turn: u16,
    ) -> LegEnd {
        let mut s = st.clone();
        s.step(data, action_idx);
        let mut mask = [false; NUM_ACTIONS];
        let mut steps = 0u64;
        loop {
            if let Phase::Terminal { cleared } = s.phase {
                let v = if cleared {
                    W_ROUND + W_CLEAR + if s.total_busts == 0 { W_ND } else { 0.0 }
                } else {
                    -W_BUST_FATAL
                };
                return LegEnd::Score(v);
            }
            if s.rounds_cleared() > root_rounds {
                let v = W_ROUND + W_CLEAR + if s.total_busts == 0 { W_ND } else { 0.0 };
                return LegEnd::Score(v);
            }
            if s.total_busts > root_busts {
                return LegEnd::Critic {
                    state: s,
                    p_nd: false,
                    bust: true,
                };
            }
            let next_turn = s.turn_in_round > root_turn
                && matches!(s.phase, Phase::BoardReroll | Phase::TrickPhase | Phase::SelectGlass);
            if next_turn || steps >= T1_MAX_STEPS {
                return LegEnd::Critic {
                    state: s,
                    p_nd: true,
                    bust: false,
                };
            }
            s.legal_action_mask(data, &mut mask);
            let a = self.leg_actor_action(data, &s, &mask);
            s.step(data, a);
            steps += 1;
            self.steps += 1;
        }
    }

    /// Mean t+1 critic-utility difference (slot A minus slot B) over `k_pairs` CRN pairs at a
    /// legal single-slot `SelectGlass` state; `None` on an illegal/unsupported state.
    pub fn compare_slots(
        &mut self,
        data: &GameData,
        st: &ChallengeState,
        slot_a: usize,
        slot_b: usize,
        k_pairs: u32,
        seed: u64,
    ) -> Option<f64> {
        if k_pairs == 0 || slot_a >= 3 || slot_b >= 3 || st.phase != Phase::SelectGlass {
            return None;
        }
        if st.double_fist_remaining > 0 && st.first_player_pick.is_none() {
            return None;
        }
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(data, &mut mask);
        for (a, &ok) in mask.iter().enumerate() {
            if ok && !matches!(Action::from_index(a), Some(Action::SelectGlass(s)) if s < 3) {
                return None;
            }
        }
        let ia = Action::SelectGlass(slot_a).to_index();
        let ib = Action::SelectGlass(slot_b).to_index();
        if !mask[ia] || !mask[ib] {
            return None;
        }
        self.compares += 1;
        if slot_a == slot_b {
            return Some(0.0);
        }
        let t0 = Instant::now();
        // Full-size gate critic with a confidence gate: if the predicted utility margin
        // between slot A and slot B is at least `full_thresh`, use the critic answer and skip
        // the exact K-leg compare. Otherwise fall back to the exact compare below.
        if let Some(fg) = self.full_gate.as_mut() {
            let mut obs = [0.0f32; OBS_DIM];
            st.write_obs(data, &mut obs);
            let sa = f64::from(fg.score(&obs, slot_a as u8));
            let sb = f64::from(fg.score(&obs, slot_b as u8));
            if (sa - sb).abs() >= self.full_thresh {
                self.full_hits += 1;
                self.pick_nanos += t0.elapsed().as_nanos() as u64;
                return Some(sa - sb);
            }
            self.full_misses += 1;
        }
        let root_rounds = st.rounds_cleared();
        let root_busts = st.total_busts;
        let root_turn = st.turn_in_round;
        let mut sum = 0.0f64;
        let mut dump_legs = Vec::new();
        let dumping = self.dump_ep.is_some();
        let mut ends = Vec::with_capacity(2 * k_pairs as usize);
        for k in 0..k_pairs {
            let pair_seed = seed ^ CRN_GAMMA.wrapping_mul(k as u64 + 1);
            let mut a = st.clone();
            let mut b = st.clone();
            a.rng = Rng::new(pair_seed);
            b.rng = Rng::new(pair_seed);
            ends.push(self.leg_walk(data, &a, ia, root_rounds, root_busts, root_turn));
            ends.push(self.leg_walk(data, &b, ib, root_rounds, root_busts, root_turn));
        }
        let resolved = self.resolve_legs(data, ends);
        let mut ri = 0usize;
        for k in 0..k_pairs {
            let (sa, la) = resolved[ri];
            let (sb, lb) = resolved[ri + 1];
            ri += 2;
            sum += sa - sb;
            if dumping {
                for (side, (score, rec)) in [(0u8, (sa, la)), (1u8, (sb, lb))] {
                    let (row, constant) = match rec {
                        Some((r, c)) => (r, c),
                        None => (u32::MAX, score),
                    };
                    dump_legs.push(DumpLeg { pair: k, side, row, constant });
                }
            }
        }
        if let Some(ep) = self.dump_ep {
            gate_dump().as_ref().map(|d| {
                d.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .write_compare(ep, k_pairs, slot_a, slot_b, seed, &dump_legs)
            });
        }
        let diff = sum / k_pairs as f64;
        if let Some(ep) = self.root_dump_ep {
            let mut obs = [0.0f32; OBS_DIM];
            st.write_obs(data, &mut obs);
            write_root_row(ep, &obs, slot_a, slot_b, k_pairs, diff);
        }
        self.pick_nanos += t0.elapsed().as_nanos() as u64;
        Some(diff)
    }

    /// Mean t+1 critic-utility difference (action A minus action B) over `k_pairs` CRN pairs at a
    /// legal `TrickPhase` state; `None` on an illegal/unsupported state. Uses the same leg scorer
    /// as `compare_slots` (greedy actor continuation, critic at next turn), with no exact trick
    /// ply. `compares`, `evals` and `steps` include this work; `trick_stats()` reports the trick
    /// subset and its wall time.
    pub fn compare_trick_actions(
        &mut self,
        data: &GameData,
        st: &ChallengeState,
        action_a: usize,
        action_b: usize,
        k_pairs: u32,
        seed: u64,
    ) -> Option<f64> {
        if k_pairs == 0
            || st.phase != Phase::TrickPhase
            || action_a >= NUM_ACTIONS
            || action_b >= NUM_ACTIONS
        {
            return None;
        }
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(data, &mut mask);
        if !mask[action_a] || !mask[action_b] {
            return None;
        }
        let t0 = Instant::now();
        self.compares += 1;
        self.trick_compares += 1;
        let result = if action_a == action_b {
            Some(0.0)
        } else {
            let root_rounds = st.rounds_cleared();
            let root_busts = st.total_busts;
            let root_turn = st.turn_in_round;
            let mut sum = 0.0f64;
            let mut ends = Vec::with_capacity(2 * k_pairs as usize);
            for k in 0..k_pairs {
                let pair_seed = seed ^ CRN_GAMMA.wrapping_mul(k as u64 + 1);
                let mut a = st.clone();
                let mut b = st.clone();
                a.rng = Rng::new(pair_seed);
                b.rng = Rng::new(pair_seed);
                ends.push(self.leg_walk(data, &a, action_a, root_rounds, root_busts, root_turn));
                ends.push(self.leg_walk(data, &b, action_b, root_rounds, root_busts, root_turn));
            }
            let resolved = self.resolve_legs(data, ends);
            for k in 0..k_pairs as usize {
                let (sa, _) = resolved[2 * k];
                let (sb, _) = resolved[2 * k + 1];
                sum += sa - sb;
            }
            Some(sum / k_pairs as f64)
        };
        self.trick_nanos += t0.elapsed().as_nanos() as u64;
        result
    }
}

/// `Some(won)` when the rollout has reached a round decision, `None` while it continues.
fn rollout_done(st: &ChallengeState, root_rounds: usize, root_busts: u16) -> Option<bool> {
    if let Phase::Terminal { cleared } = st.phase {
        return Some(cleared);
    }
    if st.rounds_cleared() > root_rounds {
        return Some(true);
    }
    if st.total_busts > root_busts {
        return Some(false);
    }
    None
}

/// Play one leg with the greedy actor to the end of the round. Returns `(won, steps)`.
fn play_rollout(
    net: &CpuNet,
    data: &GameData,
    st: &mut ChallengeState,
    root_rounds: usize,
    root_busts: u16,
) -> (bool, u64) {
    let mut mask = [false; NUM_ACTIONS];
    let mut steps = 0u64;
    loop {
        if let Some(won) = rollout_done(st, root_rounds, root_busts) {
            return (won, steps);
        }
        if steps >= MAX_ROLLOUT_STEPS {
            return (false, steps);
        }
        st.legal_action_mask(data, &mut mask);
        let mut legal_cnt = 0usize;
        let mut single = 0usize;
        for (a, &ok) in mask.iter().enumerate() {
            if ok {
                single = a;
                legal_cnt += 1;
                if legal_cnt > 1 {
                    break;
                }
            }
        }
        let action = if legal_cnt == 1 {
            single
        } else {
            greedy_action(net, data, st)
        };
        st.step(data, action);
        steps += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn load() -> (GameData, Arc<CpuNet>) {
        let data = GameData::load_embedded().expect("embedded data");
        let net = Arc::new(
            CpuNet::load_pukey(Path::new("reference/pukey-ai/release-v9/model.pukey"))
                .expect("model"),
        );
        (data, net)
    }

    /// Walk a greedy-actor episode until the first single-slot `SelectGlass` state with at
    /// least two legal slots.
    fn pick_state(data: &GameData, net: &CpuNet, seed: u64) -> ChallengeState {
        let mut st = ChallengeState::new(data, seed);
        let mut mask = [false; NUM_ACTIONS];
        for _ in 0..400 {
            st.legal_action_mask(data, &mut mask);
            let legal: Vec<usize> = mask
                .iter()
                .enumerate()
                .filter_map(|(a, &ok)| ok.then_some(a))
                .collect();
            let multi_slot = legal.len() >= 2 && legal.iter().all(|&a| a >= 24);
            let first_of_double_fist = st.double_fist_remaining > 0 && st.first_player_pick.is_none();
            if st.phase == Phase::SelectGlass && multi_slot && !first_of_double_fist {
                return st;
            }
            let a = if legal.len() == 1 {
                legal[0]
            } else {
                greedy_action(net, data, &st)
            };
            st.step(data, a);
        }
        panic!("no single-slot pick state reached");
    }

    fn legal_slots(data: &GameData, st: &ChallengeState) -> Vec<usize> {
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(data, &mut mask);
        (0..3)
            .filter(|&s| mask[Action::SelectGlass(s).to_index()])
            .collect()
    }

    #[test]
    fn compare_slots_rejects_illegal_states() {
        let (data, net) = load();
        let mut gate = RolloutGate::new(Arc::clone(&net));
        let st = pick_state(&data, &net, 1);
        let slots = legal_slots(&data, &st);
        assert!(slots.len() >= 2, "need a pick state with two legal slots");
        let illegal = (0..3)
            .find(|s| !slots.contains(s))
            .unwrap_or(3);

        let ok = gate.compare_slots(&data, &st, slots[0], slots[1], 2, 7);
        assert!(ok.is_some());
        assert!(gate.compare_slots(&data, &st, illegal, slots[0], 2, 7).is_none());
        assert!(gate.compare_slots(&data, &st, slots[0], slots[1], 0, 7).is_none());
        assert!(gate.compare_slots(&data, &st, 3, slots[0], 2, 7).is_none());

        // Equal slots: a zero comparison that plays nothing.
        let before = gate.stats();
        let same = gate.compare_slots(&data, &st, slots[0], slots[0], 2, 7).unwrap();
        assert_eq!(same.mean_diff, 0.0);
        assert_eq!(same.pairs, 0);
        assert_eq!(same.steps, 0);
        assert_eq!(gate.stats().0, before.0, "equal-slot compare plays no rollout");

        // Terminal state.
        let mut term = st.clone();
        term.phase = Phase::Terminal { cleared: false };
        assert!(gate.compare_slots(&data, &term, slots[0], slots[1], 2, 7).is_none());

        // First pick of a Double-Fist pair (two slots open).
        let mut df = st.clone();
        df.double_fist_remaining = 2;
        df.first_player_pick = None;
        assert!(gate.compare_slots(&data, &df, slots[0], slots[1], 2, 7).is_none());
    }

    #[test]
    fn compare_slots_is_deterministic_bounded_and_antisymmetric() {
        let (data, net) = load();
        let mut gate = RolloutGate::new(Arc::clone(&net));
        let st = pick_state(&data, &net, 1);
        let slots = legal_slots(&data, &st);
        assert!(slots.len() >= 2, "need a pick state with two legal slots");

        let r1 = gate.compare_slots(&data, &st, slots[0], slots[1], 2, 0xabc).expect("pair 1");
        assert_eq!(gate.stats(), (4, 1));
        let r2 = gate.compare_slots(&data, &st, slots[0], slots[1], 2, 0xabc).expect("pair 2");
        // Deterministic: same seed, same state, same result.
        assert_eq!(r1.pairs, 2);
        assert_eq!(r1.a_wins, r2.a_wins);
        assert_eq!(r1.b_wins, r2.b_wins);
        assert_eq!(r1.steps, r2.steps);
        assert_eq!(r1.mean_diff, r2.mean_diff);
        // Bounded.
        assert!(r1.mean_diff.abs() <= 1.0);
        assert!(r1.a_wins + r1.b_wins <= r1.pairs);
        assert!(r1.steps <= 2 * 2 * MAX_ROLLOUT_STEPS);
        assert!(r1.nanos > 0);
        assert!((r1.mean_diff - (r1.a_wins as f64 - r1.b_wins as f64) / 2.0).abs() < 1e-12);

        // Swapping the legs swaps the wins and flips the sign of the mean difference.
        let r3 = gate.compare_slots(&data, &st, slots[1], slots[0], 2, 0xabc).expect("pair 3");
        assert_eq!(r3.a_wins, r1.b_wins);
        assert_eq!(r3.b_wins, r1.a_wins);
        assert_eq!(r3.steps, r1.steps);
        assert_eq!(r3.mean_diff, -r1.mean_diff);
        assert_eq!(gate.stats(), (12, 3));
        gate.reset_stats();
        assert_eq!(gate.stats(), (0, 0));
    }
}
