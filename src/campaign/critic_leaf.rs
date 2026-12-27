//! pukey's trained 4-head critic (`model.pukey`) as the leaf value of the exact turn solver.
//!
//! pukey-ai's own search evaluates its leaves with the critic on real post-turn simulator states
//! and folds the four heads into one utility (`vendor/pukey-engine/src/search.rs`):
//!
//! ```text
//! U = 5.0 * v_round + 0.5 * v_rounds + 25.0 * p_clear + 6.0 * p_nd - w_bust * bust
//! w_bust = 100.0 on the last life (lp == 0), else 2.0
//! ```
//!
//! Our exact solver works on abstract turn states, not simulator states, so this module builds
//! the matching synthetic `ChallengeState` for each solver leaf and runs the critic on its
//! observation (`ChallengeState::write_obs` + `CpuNet::infer_critic_one`):
//!
//! - `WinNow` -> start of the next round (`round + 1`, same `lp`, victory coins) with the fresh
//!   round board and a deterministic modal starting hand. `v_round` is the immediate win (1.0);
//!   `v_rounds`, `p_clear`, `p_nd` come from the critic. On round 99 the run is cleared:
//!   `U = 5 + 25 + 6 * [no busts so far]`.
//! - `Bust` -> on the last life the run ends: `U = -100`. Otherwise the retry state: start of the
//!   same round at `lp - 1` with the root coins. `v_round = 0`, `p_nd = 0`, `v_rounds` and
//!   `p_clear` from the critic, minus 2.
//! - `Continue` -> the next turn's `BoardReroll` state: `turn_in_round + 1`, the leaf's alcohol,
//!   max values, coins, rule gauge and hand, a fresh unopened board. `v_round` is discounted by
//!   `ROUND_TURN_GAMMA` (0.99) because the leaf is one turn after the decision.
//! - `Draw` -> the same rematch state (leaf alcohol is 0, maxes/coins/hand kept).
//!
//! Win floor: the critic's heads are slightly inconsistent across the round boundary (a
//! comfortable mid-round state can score above the start of the next round), so every `WinNow`
//! value (and `win_value`) carries a constant offset that lifts it just above the critic's
//! utility of the most favourable Continue state (see [`CriticLeaf::win_delta`]). Without it a
//! guaranteed win could lose to a continuation in the exact solver.
//!
//! Approximations (all documented):
//! - The next board is unknown at a solver leaf. Its observation features are averaged over the
//!   fresh-board prior (base weak/strong patterns; unlocked house specials and active rules are
//!   not modelled in the average).
//! - Round-start states do not simulate level-ups, XP or the Soul Shop; the starting hand is the
//!   modal hand (all Check cards, `min(TrickCount, hand_limit)` copies) instead of the random
//!   deal, and Blessed Soul extra starting draws are ignored.
//! - `leaf.you.max` is written into `player_alcohol_max`; the difference to the root max is
//!   attributed to the Femme's Blessing round penalty when it is at least 10 (the blessing
//!   penalty), else to the persistent max bonus (Cool Off max change).
//! - Hand cards are rebuilt with `remain_turns = -1`, `sealed = false`; livers and Bad Buzz are
//!   kept as permanent cards of the leaf like the solver does.
//!
//! Speed: `CriticLeaf` is built once per solver decision, so the per-decision `leaf_cache` only
//! helps repeated solver leaves inside one solve. Below it sits a process-wide, bounded cache of
//! critic heads keyed by a 128-bit hash of the exact synthetic observation bytes (`hash_obs`):
//! identical synthetic states (round-start states of the same coins, the win-floor grid,
//! next-turn states repeated across decisions and episodes) are served without a forward. The
//! cached value is the four critic heads, a pure function of the observation, so results are
//! bit-identical to the uncached path. Capacity `REFLUX_CRITIC_CACHE` entries (default
//! 131,072; 0 = off); when full, a quarter of the entries are dropped. `cache_stats` and
//! `clear_cache` are diagnostics.
//!
//! Root setup and caching: the per-decision root setup (`raw_win_value` at the root coins,
//! `bust_value` and the `win_delta` floor grid: up to 12 synthetic states) is built as one
//! observation list, served from a process-wide [`Setup`] cache keyed by a 128-bit mix of the
//! synthetic-observation hashes plus the last-round / last-life flags (any change of a root
//! field that changes a synthetic state changes the key), and on a miss evaluated through the
//! obs cache with single-sample forwards, exactly like the original path (bit-identical).
//! `prefetch_continue` evaluates several Continue leaves with one `infer_batch_critic_seq` call
//! for callers that hold a batch of leaves.
//!
//! Batching note (measured, `tests/critic_leaf_batch.rs`): on Windows `pukey-blas` uses its
//! pure-Rust fallback (no CBLAS), so `infer_batch_critic_seq` is NOT faster per sample than
//! `infer_critic_one` (batch 2: 2.29 ms/sample, batch 12: 2.47 ms/sample, single: 2.31 ms/sample)
//! and its f32 heads differ from the single-sample path by up to 3.1e-5. The solver paths
//! therefore keep single forwards (bit-identical to the pre-batching code); batching is only
//! used by `prefetch_continue` (values within 6e-6 of the single path) and on platforms with a
//! real CBLAS.

use crate::data::NUM_TRICKS;
use crate::types::{LeafHand, LeafOutcome, LeafState};
use pukey_engine::cpu_infer::{CriticBatchScratch, CpuNet, CpuScratch};
use pukey_sim::action::CardKind;
use pukey_sim::state::{HandBuf, HandCard};
use pukey_sim::{BoardBelief, ChallengeState, GameData, Phase, OBS_DIM, ROUND_TURN_GAMMA};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;

/// Pukey-search leaf utility weights (`vendor/pukey-engine/src/search.rs`).
pub const W_ROUND: f64 = 5.0;
pub const W_ROUNDS: f64 = 0.5;
pub const W_CLEAR: f64 = 25.0;
pub const W_ND: f64 = 6.0;
pub const W_BUST_FATAL: f64 = 100.0;
pub const W_BUST_NONFATAL: f64 = 2.0;

/// Femme's Blessing round max penalty; a `leaf.you.max` drop of at least this size is encoded as
/// that penalty instead of a Cool Off max change.
const FEMME_PENALTY_AT_LEAST: i32 = 10;

/// Base drink indices (see `data.drinks`): 0 = Hellmouth (ABV 1, weak), 1 = Hellquila (ABV 5,
/// strong).
///
/// A fresh board is unknown at a solver leaf, so the critic is evaluated on a small set of
/// representative fresh boards and averaged. The game's deck pattern weights are 5 / 45 / 45 / 5
/// for 1-1-1 / 5-1-1 / 5-5-1 / 5-5-5 (weak/strong). The default here averages the two middle
/// patterns (90% of the prior mass): over 30 real turn-start states its mean utility differs
/// from the full 4-pattern average by 0.09 U, while a single shelf differs by ~0.2 U, and it
/// costs 2 critic forwards per leaf instead of 4. To use the full prior, replace this constant
/// with `[([0, 0, 0], 0.05), ([0, 0, 1], 0.45), ([0, 1, 1], 0.45), ([1, 1, 1], 0.05)]`.
pub const FRESH_SHELVES: [([u8; 3], f64); 2] = [([0, 0, 1], 0.5), ([0, 1, 1], 0.5)];

// ---------------------------------------------------------------------------
// Synthetic simulator states
// ---------------------------------------------------------------------------

/// Reset the turn-local fields to the start of a new turn (BoardReroll, fresh board flags,
/// rules cleared, reroll counter 0, free Changes recomputed), keeping run-level fields.
/// Copy of `src/campaign/reflux.rs::turn_start`.
fn turn_start(s: &mut ChallengeState) {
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
}

/// Install a fresh, unopened shelf into the board fields and the belief state.
fn set_fresh_shelf(s: &mut ChallengeState, shelf: [u8; 3]) {
    s.glass_drinks = shelf;
    s.belief = BoardBelief::from_dealt(shelf);
    s.glass_intact = [true; 3];
    s.glass_opened = [false; 3];
    s.glass_mult = [1; 3];
}

/// Rebuild a simulator hand from a solver leaf hand (`remain_turns = -1`, unsealed), truncated
/// to the hand limit when one is given.
fn hand_buf(hand: &LeafHand, hand_limit: i32) -> HandBuf {
    let mut cards: Vec<HandCard> = Vec::new();
    for t in 0..NUM_TRICKS {
        for _ in 0..hand.active[t] {
            cards.push(HandCard { kind: CardKind::Active(t as u8), remain_turns: -1, sealed: false });
        }
    }
    for l in 0..4 {
        for _ in 0..hand.livers[l] {
            cards.push(HandCard {
                kind: CardKind::DemonsLiver((l + 1) as u8),
                remain_turns: -1,
                sealed: false,
            });
        }
    }
    for _ in 0..hand.buzz {
        cards.push(HandCard { kind: CardKind::BadBuzz, remain_turns: -1, sealed: false });
    }
    if hand_limit > 0 {
        cards.truncate(hand_limit as usize);
    }
    HandBuf::from_slice(&cards)
}

/// Deterministic modal starting hand at round start: `min(TrickCount, hand_limit)` Check cards.
/// (The real game draws each starting card with weights Check 70 / Double-Fist 20 / Cool Off 10
/// and decays per copy in hand, so the modal hand is all Checks.)
fn starting_hand(data: &GameData, s: &ChallengeState) -> HandBuf {
    let lvl = data.player_level(s.player_level);
    let n = lvl.trick_count.clamp(0, 5).min(s.hand_limit.max(0)) as usize;
    let cards = vec![HandCard { kind: CardKind::Active(0), remain_turns: -1, sealed: false }; n];
    HandBuf::from_slice(&cards)
}

/// Convert an integer key part to `u64` without collisions for the small value ranges used here.
fn enc(v: i32) -> u64 {
    (v as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Cache key for leaf values: everything that determines the synthetic states.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct LeafKey {
    tag: u8,
    a: u64,
}

impl LeafKey {
    fn continue_or_draw(tag: u8, leaf: &LeafState) -> Self {
        let mut h: u64 = 0;
        for (i, v) in [
            leaf.you.alcohol,
            leaf.you.max,
            leaf.femme.alcohol,
            leaf.femme.max,
            leaf.coins,
            leaf.gauge,
        ]
        .iter()
        .enumerate()
        {
            h ^= enc(*v).rotate_left((i as u32 * 7 + 1) % 63);
        }
        for (i, v) in leaf.hand.active.iter().enumerate() {
            h ^= enc(*v as i32).rotate_left((i as u32 * 5 + 3) % 63);
        }
        for (i, v) in leaf.hand.livers.iter().enumerate() {
            h ^= enc(*v as i32).rotate_left((i as u32 * 5 + 41) % 63);
        }
        h ^= enc(leaf.hand.buzz as i32).rotate_left(59);
        LeafKey { tag, a: h }
    }
}

/// Critic heads on one state: `(v_rounds, v_round, p_clear, p_nd)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Heads {
    pub v_rounds: f64,
    pub v_round: f64,
    pub p_clear: f64,
    pub p_nd: f64,
}

impl Heads {
    fn utility_continue(&self) -> f64 {
        let disc = f64::from(ROUND_TURN_GAMMA);
        W_ROUND * disc * self.v_round
            + W_ROUNDS * self.v_rounds
            + W_CLEAR * self.p_clear
            + W_ND * self.p_nd
    }
    fn utility_win(&self) -> f64 {
        W_ROUND + W_ROUNDS * self.v_rounds + W_CLEAR * self.p_clear + W_ND * self.p_nd
    }
    fn utility_bust(&self, w_bust: f64) -> f64 {
        W_ROUNDS * self.v_rounds + W_CLEAR * self.p_clear - w_bust
    }
}

/// Default capacity (entries) of the process-wide synthetic-observation cache
/// (`REFLUX_CRITIC_CACHE`, 0 = disabled).
const DEFAULT_OBS_CACHE_CAP: usize = 131_072;

fn obs_cache_cap() -> usize {
    std::env::var("REFLUX_CRITIC_CACHE")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_OBS_CACHE_CAP)
}

/// 128-bit key of a critic observation: two independent 64-bit mixes over the f32 bit
/// patterns (bitwise FNV-1a and a rotate/xor-multiply mix with a splitmix finalizer).
pub(crate) fn hash_obs(obs: &[f32]) -> u128 {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15;
    for &v in obs {
        let b = v.to_bits() as u64;
        h1 = (h1 ^ b).wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.rotate_left(27) ^ b.wrapping_add(0xa076_1d64_78bd_642f);
        h2 = h2.wrapping_mul(0xe703_7ed1_a0b4_28db);
    }
    h2 ^= h2 >> 29;
    h2 = h2.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h2 ^= h2 >> 32;
    h1 ^= h1 >> 33;
    h1 = h1.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h1 ^= h1 >> 33;
    ((h1 as u128) << 64) | (h2 as u128)
}

/// Bounded synthetic-observation -> critic heads cache (shared by all `CriticLeaf` instances
/// and threads in the process; entries are pure functions of the observation bytes).
struct ObsCache {
    map: HashMap<u128, Heads>,
    hits: u64,
    misses: u64,
    cap: usize,
}

fn obs_cache() -> &'static Mutex<ObsCache> {
    static CACHE: std::sync::OnceLock<Mutex<ObsCache>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(ObsCache { map: HashMap::new(), hits: 0, misses: 0, cap: obs_cache_cap() })
    })
}

/// Drop about a quarter of the entries of a bounded map when it is full.
fn evict_quarter<K: Clone + std::hash::Hash + Eq, V>(map: &mut HashMap<K, V>, cap: usize) {
    if cap == 0 {
        return;
    }
    if map.len() >= cap {
        let drop_n = (cap / 4).max(1);
        let keys: Vec<K> = map.keys().take(drop_n).cloned().collect();
        for k in keys {
            map.remove(&k);
        }
    }
}

/// Critic heads for one observation through the same process-wide synthetic-observation cache
/// as `CriticLeaf` (used by `T1Gate` legs). Returns `(heads, hit)`; on a miss runs
/// `infer_critic_one` with the caller's scratch and inserts the four heads. The result is
/// bit-identical to the uncached forward.
pub(crate) fn critic_heads_cached(
    net: &CpuNet,
    obs: &[f32; OBS_DIM],
    scratch: &mut CpuScratch,
) -> (Heads, bool) {
    let key = hash_obs(obs);
    {
        let mut c = obs_cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(h) = c.map.get(&key).copied() {
            c.hits += 1;
            return (h, true);
        }
        c.misses += 1;
    }
    #[cfg(feature = "speed-profile")]
    let t_fwd = Instant::now();
    let (vrds, vr, pc, pnd) = net.infer_critic_one(obs, scratch);
    #[cfg(feature = "speed-profile")]
    crate::campaign::profile::prof::add_t1_critic_fwd(t_fwd.elapsed().as_nanos() as u64);
    let heads = Heads {
        v_rounds: f64::from(vrds),
        v_round: f64::from(vr),
        p_clear: f64::from(pc),
        p_nd: f64::from(pnd),
    };
    let mut c = obs_cache().lock().unwrap_or_else(|e| e.into_inner());
    let cap = c.cap;
    if cap > 0 {
        evict_quarter(&mut c.map, cap);
        c.map.insert(key, heads);
    }
    (heads, false)
}

/// Batched version of [`critic_heads_cached`] for 1..=4 observations (used by `T1Gate` legs):
/// serves cache hits, deduplicates identical misses inside the batch, and runs the remaining
/// misses through one custom batched forward (`infer_critic_batch_same_order`; or
/// `infer_critic_one` for a single miss). Returns `(heads, hit)` per input in input order;
/// each head is bit-identical to `critic_heads_cached`.
pub(crate) fn critic_heads_batch_cached(
    net: &CpuNet,
    obs_list: &[[f32; OBS_DIM]],
    scratch: &mut CpuScratch,
    batch_scratch: &mut CriticBatchScratch,
) -> ([Heads; 4], [bool; 4]) {
    let n = obs_list.len();
    assert!(n <= 4);
    let mut heads = [Heads::default(); 4];
    let mut hits = [false; 4];
    if n == 0 {
        return (heads, hits);
    }
    let mut keys = [0u128; 4];
    for i in 0..n {
        keys[i] = hash_obs(&obs_list[i]);
    }
    let mut unique_obs = [[0.0f32; OBS_DIM]; 4];
    let mut unique_keys = [0u128; 4];
    let mut unique_dest = [usize::MAX; 4];
    let mut dest_unique = [usize::MAX; 4];
    let mut unique_n = 0usize;
    {
        let mut c = obs_cache().lock().unwrap_or_else(|e| e.into_inner());
        let cap = c.cap;
        for i in 0..n {
            if let Some(h) = c.map.get(&keys[i]).copied() {
                c.hits += 1;
                heads[i] = h;
                hits[i] = true;
                continue;
            }
            if cap > 0 {
                if let Some(p) = unique_keys[..unique_n].iter().position(|&k| k == keys[i]) {
                    // The first miss inserts this key; the later duplicate would hit the cache.
                    dest_unique[i] = p;
                    hits[i] = true;
                    continue;
                }
            }
            c.misses += 1;
            unique_obs[unique_n] = obs_list[i];
            unique_keys[unique_n] = keys[i];
            unique_dest[unique_n] = i;
            dest_unique[i] = unique_n;
            unique_n += 1;
        }
    }
    if unique_n > 0 {
        let mut ures = [Heads::default(); 4];
        let mut off = 0usize;
        while off < unique_n {
            let c = (unique_n - off).min(4);
            if c == 1 {
                #[cfg(feature = "speed-profile")]
                let t_fwd = Instant::now();
                let (vrds, vr, pc, pnd) = net.infer_critic_one(&unique_obs[off], scratch);
                #[cfg(feature = "speed-profile")]
                crate::campaign::profile::prof::add_t1_critic_fwd(t_fwd.elapsed().as_nanos() as u64);
                ures[off] = Heads {
                    v_rounds: f64::from(vrds),
                    v_round: f64::from(vr),
                    p_clear: f64::from(pc),
                    p_nd: f64::from(pnd),
                };
            } else {
                let mut flat = [0.0f32; 4 * OBS_DIM];
                for j in 0..c {
                    flat[j * OBS_DIM..(j + 1) * OBS_DIM]
                        .copy_from_slice(&unique_obs[off + j]);
                }
                let mut v = [0.0f32; 4];
                let mut pr = [0.0f32; 4];
                let mut pc = [0.0f32; 4];
                let mut pnd = [0.0f32; 4];
                #[cfg(feature = "speed-profile")]
                let t_fwd = Instant::now();
                net.infer_critic_batch_same_order(
                    &flat[..c * OBS_DIM],
                    c,
                    &mut v[..c],
                    &mut pr[..c],
                    &mut pc[..c],
                    &mut pnd[..c],
                    batch_scratch,
                );
                #[cfg(feature = "speed-profile")]
                crate::campaign::profile::prof::add_t1_critic_fwd(t_fwd.elapsed().as_nanos() as u64);
                for j in 0..c {
                    ures[off + j] = Heads {
                        v_rounds: f64::from(v[j]),
                        v_round: f64::from(pr[j]),
                        p_clear: f64::from(pc[j]),
                        p_nd: f64::from(pnd[j]),
                    };
                }
            }
            off += c;
        }
        let mut c = obs_cache().lock().unwrap_or_else(|e| e.into_inner());
        let cap = c.cap;
        for j in 0..unique_n {
            let h = ures[j];
            heads[unique_dest[j]] = h;
            if cap > 0 {
                evict_quarter(&mut c.map, cap);
                c.map.insert(unique_keys[j], h);
            }
        }
        for i in 0..n {
            let p = dest_unique[i];
            if p != usize::MAX {
                heads[i] = ures[p];
                if unique_dest[p] != i {
                    c.hits += 1;
                }
            }
        }
    }
    (heads, hits)
}

/// Root-level values of one `CriticLeaf`, all computed from the same synthetic-state batch:
/// `raw_win_root` = raw win value at the root coins, `bust` = bust value, `win_delta` = win-floor
/// offset. Pure function of the synthetic observations plus the last-round / last-life flags.
#[derive(Clone, Copy, Debug, Default)]
struct Setup {
    raw_win_root: f64,
    bust: f64,
    win_delta: f64,
}

/// Process-wide cache of [`Setup`] values keyed by [`setup_key`] (half the obs-cache capacity;
/// 0 = off).
struct SetupCache {
    map: HashMap<u128, Setup>,
    hits: u64,
    misses: u64,
    cap: usize,
}

fn setup_cache() -> &'static Mutex<SetupCache> {
    static CACHE: std::sync::OnceLock<Mutex<SetupCache>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        let cap = obs_cache_cap();
        Mutex::new(SetupCache {
            map: HashMap::new(),
            hits: 0,
            misses: 0,
            cap: if cap == 0 { 0 } else { (cap / 2).max(1) },
        })
    })
}

/// 128-bit key of a root setup: a mix of the synthetic-observation hashes (in generation order)
/// plus the flags that select the last-round / last-life formulas (`last_round`,
/// `fatal_bust`, `no_busts_so_far`). Every root field that changes a synthetic state changes
/// the observation bytes and therefore the key.
fn setup_key(keys: &[u128], last_round: bool, fatal_bust: bool, no_busts: bool) -> u128 {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325 ^ (keys.len() as u64);
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15 ^ ((keys.len() as u64) << 32);
    let flags = (last_round as u64) | ((fatal_bust as u64) << 1) | ((no_busts as u64) << 2);
    h1 = (h1 ^ flags.wrapping_mul(0x9e37_79b9_7f4a_7c15)).wrapping_mul(0x0000_0100_0000_01b3);
    h2 = (h2 ^ flags.wrapping_mul(0xd6e8_feb8_6659_fd93)).wrapping_mul(0xe703_7ed1_a0b4_28db);
    for &k in keys {
        let lo = k as u64;
        let hi = (k >> 64) as u64;
        h1 = (h1 ^ lo).wrapping_mul(0x0000_0100_0000_01b3);
        h1 = h1.rotate_left(17) ^ hi;
        h2 = (h2 ^ hi.wrapping_add(0xa076_1d64_78bd_642f)).wrapping_mul(0xe703_7ed1_a0b4_28db);
        h2 = h2.rotate_left(31) ^ lo;
    }
    h1 ^= h1 >> 33;
    h1 = h1.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h1 ^= h1 >> 33;
    h2 ^= h2 >> 29;
    h2 = h2.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h2 ^= h2 >> 32;
    ((h1 as u128) << 64) | (h2 as u128)
}

/// Weighted average of the fresh-shelf heads starting at `start` in `heads` (same accumulation
/// order as the original `heads_fresh`).
fn avg_heads(heads: &[Heads], start: usize) -> Heads {
    let mut acc = Heads::default();
    let mut wsum = 0.0f64;
    let mut j = 0usize;
    for &(_, w) in FRESH_SHELVES.iter() {
        if w <= 0.0 {
            continue;
        }
        let h = heads[start + j];
        acc.v_rounds += w * h.v_rounds;
        acc.v_round += w * h.v_round;
        acc.p_clear += w * h.p_clear;
        acc.p_nd += w * h.p_nd;
        wsum += w;
        j += 1;
    }
    if wsum > 0.0 {
        acc.v_rounds /= wsum;
        acc.v_round /= wsum;
        acc.p_clear /= wsum;
        acc.p_nd /= wsum;
    }
    acc
}

/// Pukey critic leaf evaluator for solver decisions at `root`.
pub struct CriticLeaf<'a> {
    data: &'a GameData,
    root: &'a ChallengeState,
    net: &'a CpuNet,
    total_rounds: usize,
    w_bust: f64,
    scratch: Mutex<CpuScratch>,
    leaf_cache: Mutex<HashMap<LeafKey, f64>>,
    win_cache: Mutex<HashMap<i32, f64>>,
    /// Lazy root setup: raw win value at the root coins, bust value, win-floor offset (one batch).
    setup: Mutex<Option<Setup>>,
    /// Diagnostics: number of critic forward calls (batch calls count once), total time in them,
    /// and number of observations inferred (a batch call of `m` misses adds `m`).
    eval_count: std::sync::atomic::AtomicU64,
    eval_samples: std::sync::atomic::AtomicU64,
    eval_nanos: std::sync::atomic::AtomicU64,
}

impl<'a> CriticLeaf<'a> {
    /// Build an evaluator for solver leaves at decision state `root`. Cheap: no inference runs
    /// until the first `value` / `win_value` / `bust_value` call.
    pub fn new(data: &'a GameData, root: &'a ChallengeState, net: &'a CpuNet) -> Self {
        CriticLeaf {
            data,
            root,
            net,
            total_rounds: data.challenge.rounds.len().max(1),
            w_bust: if root.lp <= 0 { W_BUST_FATAL } else { W_BUST_NONFATAL },
            scratch: Mutex::new(CpuScratch::new()),
            leaf_cache: Mutex::new(HashMap::new()),
            win_cache: Mutex::new(HashMap::new()),
            setup: Mutex::new(None),
            eval_count: std::sync::atomic::AtomicU64::new(0),
            eval_samples: std::sync::atomic::AtomicU64::new(0),
            eval_nanos: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Number of critic forward calls so far and total nanoseconds spent in them (diagnostics).
    /// A batch call counts once, whatever its batch size; see [`CriticLeaf::eval_samples`].
    pub fn eval_stats(&self) -> (u64, u64) {
        (
            self.eval_count.load(std::sync::atomic::Ordering::Relaxed),
            self.eval_nanos.load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Number of observations inferred so far: a batch call of `m` cache misses adds `m`.
    pub fn eval_samples(&self) -> u64 {
        self.eval_samples.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Root-setup cache counters: `(hits, misses, entries)` (process-wide).
    pub fn setup_cache_stats(&self) -> (u64, u64, usize) {
        let c = setup_cache().lock().unwrap_or_else(|e| e.into_inner());
        (c.hits, c.misses, c.map.len())
    }

    /// Run the critic on one simulator state; returns the four heads.
    pub fn heads_on(&self, state: &ChallengeState) -> Heads {
        let mut obs = [0.0f32; OBS_DIM];
        state.write_obs(self.data, &mut obs);
        self.heads_cached(&obs)
    }

    /// Critic heads for one observation vector, served from the process-wide
    /// synthetic-observation cache when the exact same observation bytes were evaluated
    /// before. A miss runs `infer_critic_one` and inserts the four heads; the result is
    /// bit-identical to the uncached forward.
    fn heads_cached(&self, obs: &[f32; OBS_DIM]) -> Heads {
        let key = hash_obs(obs);
        {
            let mut c = obs_cache().lock().unwrap_or_else(|e| e.into_inner());
            let hit = c.map.get(&key).copied();
            if let Some(h) = hit {
                c.hits += 1;
                return h;
            }
            c.misses += 1;
        }
        let t0 = Instant::now();
        let (vrds, vr, pc, pnd) = {
            let mut sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            self.net.infer_critic_one(obs, &mut sc)
        };
        self.eval_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.eval_samples.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.eval_nanos
            .fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let heads = Heads {
            v_rounds: f64::from(vrds),
            v_round: f64::from(vr),
            p_clear: f64::from(pc),
            p_nd: f64::from(pnd),
        };
        let mut c = obs_cache().lock().unwrap_or_else(|e| e.into_inner());
        if c.cap > 0 {
            if c.map.len() >= c.cap {
                let drop_n = (c.cap / 4).max(1);
                let keys: Vec<u128> = c.map.keys().take(drop_n).copied().collect();
                for k in keys {
                    c.map.remove(&k);
                }
            }
            c.map.insert(key, heads);
        }
        heads
    }

    /// Synthetic-observation cache counters: `(hits, misses, entries)`. The cache is
    /// process-wide, so the counters cover every `CriticLeaf` instance and thread.
    pub fn cache_stats(&self) -> (u64, u64, usize) {
        let c = obs_cache().lock().unwrap_or_else(|e| e.into_inner());
        (c.hits, c.misses, c.map.len())
    }

    /// Critic heads for a batch of observations: obs-cache hits are served directly, all misses
    /// run through one `infer_batch_critic_seq` call (it tiles internally), and the results are
    /// inserted into the process-wide obs cache. `eval_count` rises by one per batch call.
    /// Not used by the solver paths: on the Windows fallback BLAS the batch call is not faster
    /// per sample than single forwards and differs from them by up to 3.1e-5; see the module
    /// docs. Used by `prefetch_continue` and the batch tests.
    fn heads_batch(&self, obs_list: &[[f32; OBS_DIM]]) -> Vec<Heads> {
        let keys: Vec<u128> = obs_list.iter().map(|o| hash_obs(o)).collect();
        self.heads_batch_keys(obs_list, &keys)
    }

    /// [`CriticLeaf::heads_batch`] with precomputed observation hashes `keys` (same order).
    fn heads_batch_keys(&self, obs_list: &[[f32; OBS_DIM]], keys: &[u128]) -> Vec<Heads> {
        let n = obs_list.len();
        let mut out = vec![Heads::default(); n];
        if n == 0 {
            return out;
        }
        let mut miss_idx: Vec<usize> = Vec::new();
        {
            let mut c = obs_cache().lock().unwrap_or_else(|e| e.into_inner());
            for (i, key) in keys.iter().enumerate() {
                let hit = c.map.get(key).copied();
                if let Some(h) = hit {
                    c.hits += 1;
                    out[i] = h;
                } else {
                    c.misses += 1;
                    miss_idx.push(i);
                }
            }
        }
        if miss_idx.is_empty() {
            return out;
        }
        let m = miss_idx.len();
        let mut flat: Vec<f32> = Vec::with_capacity(m * OBS_DIM);
        for &i in &miss_idx {
            flat.extend_from_slice(&obs_list[i]);
        }
        let mut v = vec![0.0f32; m];
        let mut pr = vec![0.0f32; m];
        let mut pc = vec![0.0f32; m];
        let mut pnd = vec![0.0f32; m];
        let t0 = Instant::now();
        self.net.infer_batch_critic_seq(&flat, m, &mut v, &mut pr, &mut pc, &mut pnd);
        self.eval_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.eval_samples.fetch_add(m as u64, std::sync::atomic::Ordering::Relaxed);
        self.eval_nanos
            .fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let mut c = obs_cache().lock().unwrap_or_else(|e| e.into_inner());
        for (j, &i) in miss_idx.iter().enumerate() {
            let h = Heads {
                v_rounds: f64::from(v[j]),
                v_round: f64::from(pr[j]),
                p_clear: f64::from(pc[j]),
                p_nd: f64::from(pnd[j]),
            };
            out[i] = h;
            let cap = c.cap;
            if cap > 0 {
                evict_quarter(&mut c.map, cap);
                c.map.insert(keys[i], h);
            }
        }
        out
    }

    /// Clear the synthetic-observation cache and the root-setup cache and reset their hit / miss
    /// counters (both caches are process-wide, so this clears them for every `CriticLeaf`).
    pub fn clear_cache(&mut self) {
        let mut c = obs_cache().lock().unwrap_or_else(|e| e.into_inner());
        c.map.clear();
        c.hits = 0;
        c.misses = 0;
        drop(c);
        let mut s = setup_cache().lock().unwrap_or_else(|e| e.into_inner());
        s.map.clear();
        s.hits = 0;
        s.misses = 0;
    }

    /// Decoded victory coins (base + overkill bonus, scaled, capped); copy of
    /// `src/campaign/reflux.rs::win_coins`.
    fn win_coins(&self, leaf: &LeafState) -> i32 {
        let data = self.data;
        let root = self.root;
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

    /// Build the synthetic `BoardReroll` state of the next turn for a Continue / Draw leaf with
    /// the given fresh shelf. Public for diagnostics and tests.
    pub fn next_turn_state(&self, leaf: &LeafState, shelf: [u8; 3]) -> ChallengeState {
        let data = self.data;
        let root = self.root;
        let mut s = root.clone();
        turn_start(&mut s);
        s.turn_in_round = root.turn_in_round.saturating_add(1);
        s.player_alcohol = leaf.you.alcohol;
        // Make the recomputed max equal `leaf.you.max`, then force the field itself as well.
        let target_max = leaf.you.max.clamp(0, data.max_alcohol_max);
        let delta = target_max - s.player_alcohol_max;
        if delta != 0 {
            if delta <= -FEMME_PENALTY_AT_LEAST {
                s.round_femme_penalty += -delta;
            } else {
                s.persistent_alcohol_max_bonus += delta;
            }
            s.recompute_player_alcohol_max(data);
        }
        s.player_alcohol_max = target_max;
        s.fam_alcohol = leaf.femme.alcohol;
        s.fam_alcohol_max = leaf.femme.max.max(1);
        s.coins = leaf.coins.clamp(0, data.max_coins);
        s.fam_rule_gauge = leaf.gauge.max(0);
        s.hand = hand_buf(&leaf.hand, root.hand_limit);
        set_fresh_shelf(&mut s, shelf);
        s.phase = Phase::BoardReroll;
        s
    }

    /// Build the synthetic round-start state for `round`, `lp`, `coins` with the given fresh
    /// shelf and the modal starting hand. Copy of `src/campaign/reflux.rs::round_start_state`
    /// plus the starting hand and board. Public for diagnostics and tests.
    pub fn round_start_state(
        &self,
        round: usize,
        lp: i32,
        coins: i32,
        shelf: [u8; 3],
    ) -> ChallengeState {
        let data = self.data;
        let root = self.root;
        let mut s = root.clone();
        turn_start(&mut s);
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
        s.hand = starting_hand(data, &s);
        set_fresh_shelf(&mut s, shelf);
        s.phase = Phase::BoardReroll;
        s
    }

    /// Average the critic heads over the fresh-board prior for a synthetic state (single-sample
    /// forwards through the process-wide obs cache).
    fn heads_fresh(&self, make: impl Fn([u8; 3]) -> ChallengeState) -> Heads {
        let mut acc = Heads::default();
        let mut wsum = 0.0f64;
        for &(shelf, w) in FRESH_SHELVES.iter() {
            if w <= 0.0 {
                continue;
            }
            let s = make(shelf);
            let h = self.heads_on(&s);
            acc.v_rounds += w * h.v_rounds;
            acc.v_round += w * h.v_round;
            acc.p_clear += w * h.p_clear;
            acc.p_nd += w * h.p_nd;
            wsum += w;
        }
        if wsum > 0.0 {
            acc.v_rounds /= wsum;
            acc.v_round /= wsum;
            acc.p_clear /= wsum;
            acc.p_nd /= wsum;
        }
        acc
    }

    /// Compute the root setup in one batch: raw win value at the root coins, bust value and the
    /// win-floor offset (`win_delta`). The synthetic states are the same ones the unbatched
    /// paths built: `raw_win_value` (2 shelves, next round start at root coins), `bust_value`
    /// (2 shelves, retry state at `lp - 1`) and the `win_delta` floor grid (4 leaves x 2 shelves).
    /// The result is served from the process-wide setup cache when the same observation list
    /// was computed before.
    fn compute_setup(&self) -> Setup {
        let mut obs_list: Vec<[f32; OBS_DIM]> = Vec::with_capacity(12);
        let mut obs = [0.0f32; OBS_DIM];
        let mut raw_start: Option<usize> = None;
        let mut bust_start: Option<usize> = None;
        let mut grid_starts: Vec<usize> = Vec::with_capacity(4);
        let last_round = self.root.round >= self.total_rounds;
        if !last_round {
            raw_start = Some(obs_list.len());
            for &(shelf, w) in FRESH_SHELVES.iter() {
                if w <= 0.0 {
                    continue;
                }
                let s = self.round_start_state(self.root.round + 1, self.root.lp, self.root.coins, shelf);
                s.write_obs(self.data, &mut obs);
                obs_list.push(obs);
            }
        }
        if self.root.lp > 0 {
            bust_start = Some(obs_list.len());
            for &(shelf, w) in FRESH_SHELVES.iter() {
                if w <= 0.0 {
                    continue;
                }
                let s = self.round_start_state(self.root.round, self.root.lp - 1, self.root.coins, shelf);
                s.write_obs(self.data, &mut obs);
                obs_list.push(obs);
            }
        }
        if !last_round {
            let pmax = self.root.player_alcohol_max.max(1);
            let fmax = self.root.fam_alcohol_max.max(1);
            let cards = self.root.hand_limit.max(0) as u32;
            for f in [fmax / 2, fmax - 1] {
                for checks in [0u32, cards] {
                    let mut hand = LeafHand::default();
                    hand.active[0] = checks;
                    let leaf = LeafState {
                        outcome: LeafOutcome::Continue,
                        you: crate::types::PlayerInput { alcohol: 0, max: pmax },
                        femme: crate::types::PlayerInput { alcohol: f, max: fmax },
                        coins: self.root.coins.clamp(0, self.data.max_coins),
                        gauge: 0,
                        hand,
                    };
                    grid_starts.push(obs_list.len());
                    for &(shelf, w) in FRESH_SHELVES.iter() {
                        if w <= 0.0 {
                            continue;
                        }
                        let s = self.next_turn_state(&leaf, shelf);
                        s.write_obs(self.data, &mut obs);
                        obs_list.push(obs);
                    }
                }
            }
        }
        let keys: Vec<u128> = obs_list.iter().map(|o| hash_obs(o)).collect();
        let no_busts = self.root.total_busts == 0;
        let key = setup_key(&keys, last_round, self.root.lp <= 0, no_busts);
        {
            let mut sc = setup_cache().lock().unwrap_or_else(|e| e.into_inner());
            let hit = sc.map.get(&key).copied();
            if let Some(s) = hit {
                sc.hits += 1;
                return s;
            }
            sc.misses += 1;
        }
        // Single-sample forwards through the process-wide obs cache: bit-identical to the
        // original unbatched setup (batching gives no speedup on the Windows fallback BLAS).
        let heads: Vec<Heads> = obs_list.iter().map(|o| self.heads_cached(o)).collect();
        let raw_win_root = if last_round {
            let p_nd = if no_busts { 1.0 } else { 0.0 };
            W_ROUND + W_CLEAR + W_ND * p_nd
        } else {
            avg_heads(&heads, raw_start.unwrap_or(0)).utility_win()
        };
        let bust = if self.root.lp <= 0 {
            -W_BUST_FATAL
        } else {
            avg_heads(&heads, bust_start.unwrap_or(0)).utility_bust(self.w_bust)
        };
        let win_delta = if last_round {
            0.0
        } else {
            let mut floor = f64::NEG_INFINITY;
            for &start in &grid_starts {
                floor = floor.max(avg_heads(&heads, start).utility_continue());
            }
            (floor + 0.1 - raw_win_root).max(0.0)
        };
        let s = Setup { raw_win_root, bust, win_delta };
        {
            let mut sc = setup_cache().lock().unwrap_or_else(|e| e.into_inner());
            let cap = sc.cap;
            if cap > 0 {
                evict_quarter(&mut sc.map, cap);
                sc.map.insert(key, s);
            }
        }
        s
    }

    /// Root setup values of this evaluator (computed once, from the process-wide setup cache
    /// when the same synthetic observation list was seen before).
    fn setup(&self) -> Setup {
        if let Some(s) = *self.setup.lock().unwrap_or_else(|e| e.into_inner()) {
            return s;
        }
        let s = self.compute_setup();
        *self.setup.lock().unwrap_or_else(|e| e.into_inner()) = Some(s);
        s
    }

    /// Raw pukey utility of winning the round now with `coins` carried into the next round:
    /// `5.0 + 0.5*v_rounds + 25.0*p_clear + 6.0*p_nd` from the critic at the next round start
    /// (lower rounds), or `5.0 + 25.0 + 6.0 * [no busts so far]` on the last round. No win-floor
    /// offset.
    pub fn raw_win_value(&self, coins: i32) -> f64 {
        let coins = coins.clamp(0, self.data.max_coins);
        if coins == self.root.coins.clamp(0, self.data.max_coins) {
            // The root coins are part of the batched root setup.
            return self.setup().raw_win_root;
        }
        if let Some(v) = self
            .win_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&coins)
        {
            return *v;
        }
        let v = if self.root.round >= self.total_rounds {
            let p_nd = if self.root.total_busts == 0 { 1.0 } else { 0.0 };
            W_ROUND + W_CLEAR + W_ND * p_nd
        } else {
            let h = self.heads_fresh(|shelf| {
                self.round_start_state(self.root.round + 1, self.root.lp, coins, shelf)
            });
            h.utility_win()
        };
        self.win_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(coins, v);
        v
    }

    /// Win-floor offset that keeps `WinNow` above every possible `Continue` leaf.
    ///
    /// The critic's heads are slightly inconsistent across the round boundary: the same critic
    /// rates a comfortable mid-round state (round `r`, low alcohol, mid/high Femme alcohol, full
    /// hand) up to ~3 utility units above the start of round `r + 1`, because its
    /// `p_clear`/`v_rounds` for mid-round states run high relative to round-start states. A
    /// guaranteed win must never lose to a continuation in the solver, so the win value is
    /// shifted up by `max(0, best_continue_floor + 0.1 - raw_win(root.coins))`, where the floor
    /// is the largest critic utility over a small grid of the most favourable Continue states:
    /// zero player alcohol, Femme at half of her max and one below bust, with an empty hand and
    /// with a full hand of Check cards (the most likely draw). The critic is not monotone in
    /// Femme's alcohol (its utility drops again close to her max), hence the two Femme values.
    /// The offset is a constant per evaluator; it is added to every `WinNow` value and included
    /// in `span()`. On the last round the offset is 0 (the terminal cleared value 36.0 already
    /// dominates every continuation, which stays below 36.0 because of the turn discount).
    pub fn win_delta(&self) -> f64 {
        self.setup().win_delta
    }

    /// Utility of winning the round now with `coins` carried into the next round: the raw
    /// pukey utility plus the win-floor offset [`CriticLeaf::win_delta`].
    pub fn win_value(&self, coins: i32) -> f64 {
        self.raw_win_value(coins) + self.win_delta()
    }

    /// Utility of losing the round now: `-100.0` on the last life (fatal death), otherwise the
    /// retry state (same round at `lp - 1`, root coins) with `v_round = 0`, `p_nd = 0`:
    /// `0.5*v_rounds + 25.0*p_clear - 2.0`.
    pub fn bust_value(&self) -> f64 {
        self.setup().bust
    }

    /// Override-gate scale: `(win_value(root.coins) - bust_value()).max(1e-6)`.
    pub fn span(&self) -> f64 {
        (self.win_value(self.root.coins) - self.bust_value()).max(1e-6)
    }

    /// Utility of a Continue (or Draw: rematch restarts the turn counter at 1) state.
    fn continue_value(&self, leaf: &LeafState, draw: bool) -> f64 {
        self.heads_fresh(|shelf| {
            let mut s = self.next_turn_state(leaf, shelf);
            if draw {
                // A double bust restarts the round's turn counter (`handle_both_bust` sets
                // `turn_in_round = 0`, then `setup_turn_board` makes it 1).
                s.turn_in_round = 1;
            }
            s
        })
        .utility_continue()
    }

    /// Evaluate the Continue value of several leaves with ONE batch of critic forwards (all
    /// leaves x fresh shelves, obs-cache hits skipped) and store them in the per-evaluator leaf
    /// cache. Leaves already cached are skipped. Returns the number of leaves evaluated. The
    /// stored values are identical to calling [`CriticLeaf::value`] with `LeafOutcome::Continue`
    /// on each leaf (same synthetic states, same average).
    pub fn prefetch_continue(&self, leaves: &[LeafState]) -> usize {
        let mut todo: Vec<LeafKey> = Vec::new();
        {
            let cache = self.leaf_cache.lock().unwrap_or_else(|e| e.into_inner());
            for leaf in leaves {
                let key = LeafKey::continue_or_draw(0, leaf);
                if !cache.contains_key(&key) && !todo.contains(&key) {
                    todo.push(key);
                }
            }
        }
        if todo.is_empty() {
            return 0;
        }
        // Rebuild the leaf for each key (keys are derived from the leaf fields; look the leaves
        // up again in order).
        let mut obs_list: Vec<[f32; OBS_DIM]> = Vec::with_capacity(todo.len() * FRESH_SHELVES.len());
        let mut obs = [0.0f32; OBS_DIM];
        let mut order: Vec<LeafKey> = Vec::with_capacity(todo.len());
        for leaf in leaves {
            let key = LeafKey::continue_or_draw(0, leaf);
            if !todo.contains(&key) || order.contains(&key) {
                continue;
            }
            for &(shelf, w) in FRESH_SHELVES.iter() {
                if w <= 0.0 {
                    continue;
                }
                let s = self.next_turn_state(leaf, shelf);
                s.write_obs(self.data, &mut obs);
                obs_list.push(obs);
            }
            order.push(key);
        }
        let heads = self.heads_batch(&obs_list);
        let per_leaf = obs_list.len() / order.len().max(1);
        let mut cache = self.leaf_cache.lock().unwrap_or_else(|e| e.into_inner());
        for (j, key) in order.iter().enumerate() {
            let v = avg_heads(&heads, j * per_leaf).utility_continue();
            cache.insert(*key, v);
        }
        order.len()
    }

    /// Pukey-search utility of one solver leaf.
    pub fn value(&self, outcome: LeafOutcome, leaf: &LeafState) -> f64 {
        let key = match outcome {
            LeafOutcome::WinNow { .. } => {
                return self.win_value(self.win_coins(leaf));
            }
            LeafOutcome::Bust => return self.bust_value(),
            LeafOutcome::Continue => LeafKey::continue_or_draw(0, leaf),
            LeafOutcome::Draw => LeafKey::continue_or_draw(1, leaf),
        };
        if let Some(v) = self
            .leaf_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return *v;
        }
        let v = self.continue_value(leaf, matches!(outcome, LeafOutcome::Draw));
        self.leaf_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, v);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::PlayerInput;
    use pukey_sim::NUM_ACTIONS;
    use std::path::Path;

    fn load() -> (GameData, std::sync::Arc<CpuNet>) {
        let data = GameData::load_embedded().expect("data");
        let net = CpuNet::load_pukey(Path::new("reference/pukey-ai/release-v9/model.pukey"))
            .expect("model");
        (data, std::sync::Arc::new(net))
    }

    /// Advance a fresh state with the greedy actor until `pred` is true (bounded).
    fn advance_to(
        data: &GameData,
        net: &CpuNet,
        st: &mut ChallengeState,
        max_steps: usize,
        pred: impl Fn(&ChallengeState) -> bool,
    ) -> bool {
        let mut obs = [0.0f32; OBS_DIM];
        let mut mask = [false; NUM_ACTIONS];
        let mut lp = [0.0f32; NUM_ACTIONS];
        for _ in 0..max_steps {
            if st.is_terminal() {
                return false;
            }
            if pred(st) {
                return true;
            }
            st.write_obs(data, &mut obs);
            st.legal_action_mask(data, &mut mask);
            net.infer_actor_one_tls(&obs, &mask, &mut lp);
            let a = pukey_engine::select_greedy_action(&lp, &mask);
            st.step(data, a);
        }
        false
    }

    fn empty_leaf(alc: i32, max: i32, f_alc: i32, f_max: i32) -> LeafState {
        LeafState {
            outcome: LeafOutcome::Continue,
            you: PlayerInput { alcohol: alc, max },
            femme: PlayerInput { alcohol: f_alc, max: f_max },
            coins: 300,
            gauge: 0,
            hand: LeafHand::default(),
        }
    }

    #[test]
    fn critic_leaf_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<CriticLeaf<'static>>();
    }

    #[test]
    fn synthetic_next_turn_state_matches_leaf_fields() {
        let (data, net) = load();
        let mut st = ChallengeState::new(&data, 20000);
        assert!(advance_to(&data, &net, &mut st, 200, |s| {
            s.phase == Phase::BoardReroll && s.turn_in_round >= 3
        }));
        let root = st.clone();
        let critic = CriticLeaf::new(&data, &root, &net);
        let mut leaf = empty_leaf(7, root.player_alcohol_max + 2, 4, root.fam_alcohol_max);
        leaf.coins = 512;
        leaf.gauge = 2;
        leaf.hand.active[crate::data::T_CHECK] = 1;
        leaf.hand.livers[1] = 1;
        leaf.hand.buzz = 1;
        let s = critic.next_turn_state(&leaf, [0, 1, 1]);
        assert_eq!(s.phase, Phase::BoardReroll);
        assert_eq!(s.turn_in_round, root.turn_in_round + 1);
        assert_eq!(s.player_alcohol, 7);
        assert_eq!(s.player_alcohol_max, leaf.you.max);
        assert_eq!(s.fam_alcohol, 4);
        assert_eq!(s.fam_alcohol_max, leaf.femme.max);
        assert_eq!(s.coins, 512);
        assert_eq!(s.fam_rule_gauge, 2);
        assert_eq!(s.free_changes_left, 1 + root.passive_free_change_bonus);
        assert_eq!(s.active_fam_rules, 0);
        assert_eq!(s.glass_intact, [true; 3]);
        assert_eq!(s.glass_opened, [false; 3]);
        assert_eq!(s.belief, BoardBelief::from_dealt([0, 1, 1]));
        let cards: Vec<CardKind> = s.hand.iter().map(|c| c.kind).collect();
        assert!(cards.contains(&CardKind::Active(crate::data::T_CHECK as u8)));
        assert!(cards.contains(&CardKind::DemonsLiver(2)));
        assert_eq!(s.hand.len(), root.hand_limit.max(0) as usize, "leaf hand is truncated to the hand limit");
        assert!(cards.iter().all(|_| s.hand.len() <= root.hand_limit.max(0) as usize));

        // A 10-point max drop is encoded as the Femme's Blessing round penalty.
        let mut leaf_b = empty_leaf(3, root.player_alcohol_max - 10, 0, root.fam_alcohol_max);
        leaf_b.coins = 300;
        let sb = critic.next_turn_state(&leaf_b, [0, 0, 0]);
        assert_eq!(sb.player_alcohol_max, leaf_b.you.max);
        assert!(sb.round_femme_penalty >= 10, "penalty {} ", sb.round_femme_penalty);
    }

    #[test]
    fn synthetic_round_start_state_has_modal_starting_hand_and_board() {
        let (data, net) = load();
        let mut st = ChallengeState::new(&data, 20000);
        assert!(advance_to(&data, &net, &mut st, 200, |s| {
            s.phase == Phase::BoardReroll && s.turn_in_round >= 1
        }));
        let critic = CriticLeaf::new(&data, &st, &net);
        let s = critic.round_start_state(st.round + 1, st.lp, 350, [0, 1, 1]);
        assert_eq!(s.round, st.round + 1);
        assert_eq!(s.turn_in_round, 0);
        assert_eq!(s.player_alcohol, 0);
        assert_eq!(s.fam_alcohol, 0);
        assert_eq!(s.fam_alcohol_max, data.challenge_fam_alcohol_max(st.round + 1));
        assert_eq!(s.coins, 350);
        assert_eq!(s.phase, Phase::BoardReroll);
        let init = data.player_level(s.player_level).trick_count.clamp(0, 5).min(s.hand_limit.max(0)) as usize;
        assert_eq!(s.hand.len(), init);
        assert!(s.hand.iter().all(|c| c.kind == CardKind::Active(0)));
        assert_eq!(s.belief, BoardBelief::from_dealt([0, 1, 1]));
    }

    #[test]
    fn leaf_values_order_win_continue_bust_and_respect_alcohol() {
        let (data, net) = load();
        let mut st = ChallengeState::new(&data, 20000);
        assert!(advance_to(&data, &net, &mut st, 200, |s| {
            s.phase == Phase::BoardReroll && s.turn_in_round >= 2 && s.lp > 0
        }));
        let root = st.clone();
        let critic = CriticLeaf::new(&data, &root, &net);
        let pmax = root.player_alcohol_max;
        let fmax = root.fam_alcohol_max;
        let win_leaf = LeafState {
            outcome: LeafOutcome::WinNow { overkill: false },
            you: PlayerInput { alcohol: 0, max: pmax },
            femme: PlayerInput { alcohol: fmax, max: fmax },
            coins: root.coins,
            gauge: 0,
            hand: LeafHand::default(),
        };
        let win = critic.value(LeafOutcome::WinNow { overkill: false }, &win_leaf);
        let mut safe_leaf = empty_leaf(1, pmax, 1, fmax);
        safe_leaf.coins = root.coins;
        let safe = critic.value(LeafOutcome::Continue, &safe_leaf);
        // A recoverable risky state (headroom 4: a weak glass is safe, a strong glass busts).
        let mut risk_leaf = empty_leaf(pmax - 4, pmax, 1, fmax);
        risk_leaf.coins = root.coins;
        let risky = critic.value(LeafOutcome::Continue, &risk_leaf);
        // One below max with an empty hand is a certain bust next turn: Bust may beat it.
        let mut doomed_leaf = empty_leaf(pmax - 1, pmax, 1, fmax);
        doomed_leaf.coins = root.coins;
        let doomed = critic.value(LeafOutcome::Continue, &doomed_leaf);
        let bust = critic.value(LeafOutcome::Bust, &empty_leaf(pmax, pmax, 0, fmax));
        assert!(win > safe, "win {win} must beat safe continue {safe}");
        assert!(safe > risky, "safe {safe} must beat risky continue {risky}");
        assert!(risky > bust, "risky continue {risky} must beat bust {bust}");
        assert!(doomed < safe, "doomed continue {doomed} below safe {safe}");
        assert!(critic.span() > 0.0);
        assert!((critic.win_value(root.coins) - (critic.raw_win_value(root.coins) + critic.win_delta())).abs() < 1e-12);
        assert!(win >= critic.win_value(root.coins), "victory coins must not lower the win value");
        let _ = &critic;
    }

    #[test]
    fn check_cards_do_not_lower_value_and_cache_is_consistent() {
        let (data, net) = load();
        let mut st = ChallengeState::new(&data, 20007);
        assert!(advance_to(&data, &net, &mut st, 200, |s| {
            s.phase == Phase::BoardReroll && s.turn_in_round >= 2
        }));
        let root = st.clone();
        let critic = CriticLeaf::new(&data, &root, &net);
        let pmax = root.player_alcohol_max;
        let fmax = root.fam_alcohol_max;
        let mut base = empty_leaf(2, pmax, 2, fmax);
        base.coins = root.coins;
        let v0 = critic.value(LeafOutcome::Continue, &base);
        let mut with_checks = base.clone();
        with_checks.hand.active[crate::data::T_CHECK] = 2;
        let v2 = critic.value(LeafOutcome::Continue, &with_checks);
        assert!(v2 >= v0 - 1e-6, "2 Checks must not lower the Continue value: {v0} -> {v2}");
        let (n0, _) = critic.eval_stats();
        let v2_again = critic.value(LeafOutcome::Continue, &with_checks);
        assert_eq!(v2, v2_again, "cached value must be identical");
        let (n1, _) = critic.eval_stats();
        assert_eq!(n0, n1, "second call must be served from the cache");
        // Determinism across two evaluators.
        let critic_b = CriticLeaf::new(&data, &root, &net);
        assert!((critic_b.value(LeafOutcome::Continue, &with_checks) - v2).abs() < 1e-12);
    }

    #[test]
    fn obs_cache_is_bit_identical_and_serves_repeats_without_a_forward() {
        let (data, net) = load();
        let mut st = ChallengeState::new(&data, 20003);
        assert!(advance_to(&data, &net, &mut st, 200, |s| {
            s.phase == Phase::BoardReroll && s.turn_in_round >= 2
        }));
        let root = st.clone();
        let mut critic = CriticLeaf::new(&data, &root, &net);
        let leaf = empty_leaf(2, root.player_alcohol_max, 1, root.fam_alcohol_max);
        let s = critic.next_turn_state(&leaf, [0, 1, 1]);
        // First lookup: cold cache (cleared here) -> one forward.
        critic.clear_cache();
        let a = critic.heads_on(&s);
        let (fa, _) = critic.eval_stats();
        assert_eq!(fa, 1, "first lookup after a clear must run the critic once");
        let (h_before, _, _) = critic.cache_stats();
        // Second lookup of the same observation: served from the cache, no forward.
        let b = critic.heads_on(&s);
        let (fb, _) = critic.eval_stats();
        assert_eq!(fa, fb, "second lookup of the same observation must not run the critic");
        let (h_after, _, len_after) = critic.cache_stats();
        assert!(h_after > h_before, "hit counter must rise: {h_before} -> {h_after}");
        assert!(len_after >= 1);
        assert_eq!(a.v_rounds.to_bits(), b.v_rounds.to_bits());
        assert_eq!(a.v_round.to_bits(), b.v_round.to_bits());
        assert_eq!(a.p_clear.to_bits(), b.p_clear.to_bits());
        assert_eq!(a.p_nd.to_bits(), b.p_nd.to_bits());
        // Cleared-cache path agrees bit for bit with the cached value.
        let mut fresh = CriticLeaf::new(&data, &root, &net);
        fresh.clear_cache();
        let c = fresh.heads_on(&s);
        let (fc, _) = fresh.eval_stats();
        assert_eq!(fc, 1);
        assert_eq!(a.v_rounds.to_bits(), c.v_rounds.to_bits());
        assert_eq!(a.v_round.to_bits(), c.v_round.to_bits());
        assert_eq!(a.p_clear.to_bits(), c.p_clear.to_bits());
        assert_eq!(a.p_nd.to_bits(), c.p_nd.to_bits());
        // A different observation (other shelf) is a miss and a different state.
        let s2 = critic.next_turn_state(&leaf, [0, 0, 0]);
        let _ = critic.heads_on(&s2);
        let (fd, _) = critic.eval_stats();
        assert!(fd >= fb + 1, "a new observation must run a forward");
        let _ = critic.cache_stats();
    }

    #[test]
    fn obs_hash_separates_small_changes() {
        let mut a = [0.0f32; OBS_DIM];
        a[0] = 0.25;
        a[17] = -1.5;
        let mut b = a;
        b[17] = -1.25;
        let mut c = [0.0f32; OBS_DIM];
        c[0] = 0.25;
        c[17] = 1.5;
        assert_ne!(hash_obs(&a), hash_obs(&b));
        assert_ne!(hash_obs(&a), hash_obs(&c));
        assert_eq!(hash_obs(&a), hash_obs(&a.clone()));
        assert_ne!(hash_obs(&a), hash_obs(&[0.0f32; OBS_DIM]));
    }

    #[test]
    fn last_life_bust_is_fatal_and_last_round_win_is_cleared() {
        let (data, net) = load();
        let mut st = ChallengeState::new(&data, 20000);
        assert!(advance_to(&data, &net, &mut st, 200, |s| {
            s.phase == Phase::BoardReroll && s.turn_in_round >= 1
        }));
        let mut zero_life = st.clone();
        zero_life.lp = 0;
        let critic = CriticLeaf::new(&data, &zero_life, &net);
        let bust = critic.value(LeafOutcome::Bust, &empty_leaf(0, 15, 0, 9));
        assert_eq!(bust, -100.0, "fatal bust must be -100");

        let mut last = st.clone();
        last.round = data.challenge.rounds.len();
        last.total_busts = 0;
        let critic_last = CriticLeaf::new(&data, &last, &net);
        let win_leaf = LeafState {
            outcome: LeafOutcome::WinNow { overkill: false },
            you: PlayerInput { alcohol: 0, max: 15 },
            femme: PlayerInput { alcohol: 20, max: 9 },
            coins: 300,
            gauge: 0,
            hand: LeafHand::default(),
        };
        let w0 = critic_last.value(LeafOutcome::WinNow { overkill: false }, &win_leaf);
        assert!((w0 - 36.0).abs() < 1e-12, "cleared run with no busts = 5+25+6, got {w0}");
        let mut last_bust = last.clone();
        last_bust.total_busts = 3;
        let critic_busted = CriticLeaf::new(&data, &last_bust, &net);
        let w3 = critic_busted.value(LeafOutcome::WinNow { overkill: false }, &win_leaf);
        assert!((w3 - 30.0).abs() < 1e-12, "cleared run with busts = 5+25, got {w3}");
    }
}
