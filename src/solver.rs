//! Exact turn solver: belief expectimax over the three glass positions, every playable card,
//! every card order, every reveal and every random roll of the turn.
//!
//! The rules implemented here mirror the decoded Ver.1.0.2 simulator (see
//! `reference/pukey-ai_game-rules.md` and `reference/pukey-ai/main/crates/pukey-sim/src/state.rs`):
//! cards are played in any order until a forcing card (Double-Fist, Bell of Confusion,
//! Breakthrough, Pukey Kiss) or Proceed; the three glass positions are a belief over permutations
//! of the shelf multiset, narrowed by Check / Demon's Blessing / Heaven or Hell reveals. All
//! terminal outcomes are averaged over the belief, Femme's uniform picks, the Bell and
//! Double-Fist procs, and Heaven or Hell coins.
//!
//! Two modes share one search engine:
//!
//! * **Legacy** (`solve_turn`, used by `api::solve` without run context): no next-turn draws, no
//!   Trick Tax spend, Doping and Resetting Shot are not searched, and continuation values come
//!   from the no-card `ContinuationLookup` table.
//! * **Full** (`solve_turn_with`, used by `api::solve_with_value` and `api::solve` with run
//!   context): Doping, Resetting Shot and Trick Tax are legal and priced, a surviving turn
//!   produces the exact distribution of the next-turn hand (70/20/10 draws with hand-count
//!   decay, guaranteed house-special cards, Breakthrough / Resetting Shot / Pukey Kiss queued
//!   Checks, Doping Demon's Livers), the hand limit discards excess cards for coins, and the
//!   Femme rule gauge is carried in the leaf. Every leaf is valued by a caller-supplied
//!   `TurnValue` (rest-of-run value, round-win table, or anything else).
//!
//! Rule details taken from `state.rs` (Ver.1.0.2, commit 3c5293d):
//! * Random card draw per drank glass: Check / Double-Fist / Cool Off with base weights
//!   70 / 20 / 10; weight of Double-Fist and Cool Off is multiplied by `HandCountDrawDecay`
//!   (0.7) for every copy of that card already in hand; Check decay is 1.0. A house-special
//!   glass then adds its `AdditionalSpecialSkill` card for free (no decay).
//! * Doping (rank r): each cast adds one Demon's Liver Lv.(r+1) per glass the player drank this
//!   turn (0 for Breakthrough; Pukey Kiss and Double-Fist count the glasses actually drunk).
//! * Resetting Shot (rank r): legal only with at least one other Active card in hand; replaces
//!   every remaining Active card with a uniformly random card from the pool
//!   {Check, Double-Fist, Cool Off} + the special cards of unlocked house specials (Resetting
//!   Shot itself included, exactly like the simulator's `draw_random_active_from_pool`), then
//!   rolls `proc_pct[r]` (25/50/100%) for `secondary[r]` (1) extra Check. Rank 0 (0%) adds none.
//! * Trick Tax: every trick card costs 100 x rule multiplier (Double 2, Triple 3) coins; a card
//!   you cannot pay for is not legal.
//! * Hand limit: after the draw, cards above the limit are discarded one at a time for
//!   `HandDiscardCoinPerCard` (20) x rule multiplier coins each (coin cap 999); the player picks
//!   which cards to discard, so the solver maximizes over the discard choices.
//! * Femme's rule gauge: adds `glasses Femme drank x rule multiplier` each turn.
//!
//! Known approximations (documented, not hidden): if Resetting Shot would replace so many cards
//! that more than `MAX_RESET_OUTCOMES` (512) hand multisets exist, the most likely multisets are
//! kept and renormalised; pre-existing passive cards (Demon's Liver / Bad Buzz already in hand
//! before this turn) are represented only by `TurnConfig::hand_offset` and are not part of the
//! output leaf hand. A re-rolled Resetting Shot can be played again, but at most
//! `MAX_RESET_CHAIN` (2) Resetting Shots per turn are modelled: after the second one the
//! re-rolled hand is played without another Resetting Shot, so chains of three or more resets
//! are cut (the simulator allows any number). The re-rolled cards' sealed state under the
//! `FamLimit` rule is not modelled (the pool draw is treated as unsealed).

use crate::data::*;
use crate::types::*;
use std::collections::HashMap;

const EPS: f64 = 1e-12;

/// Sentinel for [`Glass::special`]: this glass grants no guaranteed card.
pub const NO_SPECIAL: u8 = 255;
/// Maximum number of distinct hand multisets enumerated for Resetting Shot.
const MAX_RESET_OUTCOMES: usize = 512;
/// Maximum number of Resetting Shot plays modelled per turn (the simulator allows any number when
/// a re-rolled hand contains Resetting Shot again; chains longer than this are cut).
const MAX_RESET_CHAIN: u8 = 2;
/// Coin cap from the game data (`MaxCoins`).
const MAX_COINS: i32 = 999;

#[derive(Clone, Debug)]
pub struct TurnResult {
    pub ev: f64,
    pub outcomes: Outcomes,
    pub actions: Vec<ActionOption>,
    pub plan: PlanNode,
    /// Machine-readable root decision (action + follow-up pick slots).
    pub root: RootDecision,
}

/// Initial state for a mid-turn solve. `SolverInit::default()` is a fresh turn
/// (all glass multipliers 1, no queued Doping casts or Checks, no opened slots).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SolverInit {
    /// Per-glass ABV multiplier (Demon's Blessing).
    pub mult: [i32; 3],
    /// Pending Doping casts per level index (0 = Lv.1 .. 3 = Lv.MAX).
    pub doping: [u8; 4],
    /// Queued Checks from Breakthrough / Resetting Shot, added at the next draw.
    pub pending_checks: u8,
    /// Bitmask of slots already opened (in addition to `revealed`).
    pub opened: u8,
}

impl Default for SolverInit {
    fn default() -> Self {
        SolverInit {
            mult: [1, 1, 1],
            doping: [0; 4],
            pending_checks: 0,
            opened: 0,
        }
    }
}

/// Machine-readable root action chosen by the solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootAction {
    Proceed,
    Check { slot: usize },
    CoolOff,
    DemonsBlessing { slot: usize },
    HeavenOrHell { slot: usize, want_hell: bool },
    DoubleFist,
    Bell,
    Breakthrough { slot: usize },
    PukeyKiss,
    Doping,
    ResettingShot,
}

/// Root decision: the chosen action and the glass picks that follow it (in pick order; empty
/// for actions that do not lead to a pick phase).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootDecision {
    pub action: RootAction,
    pub picks: Vec<usize>,
}

/// Pick-only decision mode for [`best_pick_slots`] (used in the SelectGlass phase).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickMode {
    /// Ordinary single pick (Proceed).
    Normal,
    /// Double-Fist pick. `remaining == 2` picks both glasses at once; `remaining == 1` picks the
    /// second glass when `first` was already taken.
    DoubleFist { remaining: u8, first: Option<usize> },
    /// Bell of Confusion pick (one glass, Femme may drink both others).
    Bell,
    /// Pukey Kiss pick (one glass, your gain moves to Femme).
    PukeyKiss,
}

fn mask_slots(mask: u8) -> Vec<usize> {
    let mut out = Vec::new();
    for s in 0..3 {
        if mask & (1 << s) != 0 {
            out.push(s);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Glasses and beliefs
// ---------------------------------------------------------------------------

/// One glass on the shelf: its ABV behaviour class plus, for house specials, the guaranteed
/// card it gives the player when drunk (a trick index, or `NO_SPECIAL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Glass {
    pub kind: GlassKind,
    pub special: u8,
}

impl Glass {
    /// A glass with no guaranteed house-special card (Hellmouth, Hellquila, Water, ...).
    pub fn plain(kind: GlassKind) -> Self {
        Glass { kind, special: NO_SPECIAL }
    }

    pub fn new(kind: GlassKind, special: Option<usize>) -> Self {
        Glass {
            kind,
            special: match special {
                Some(t) if t < NUM_TRICKS => t as u8,
                _ => NO_SPECIAL,
            },
        }
    }

    pub fn has_special(&self) -> bool {
        self.special != NO_SPECIAL
    }

    /// Trick index of the guaranteed card this glass gives when drunk by the player.
    pub fn special_trick(&self) -> Option<usize> {
        if self.has_special() {
            Some(self.special as usize)
        } else {
            None
        }
    }

    /// Parse a drink key (canonical name, short code or ABV shorthand). House-special names
    /// keep their guaranteed card; shorthands (`+1`, `+5`, `M`, `Q`, `hellmouth`, `hellquila`)
    /// have `special = NO_SPECIAL`.
    pub fn from_key(raw: &str) -> Option<Glass> {
        let kind = GlassKind::from_drink_key(raw)?;
        let key: String = raw
            .chars()
            .filter(|c| !matches!(c, '_' | '-' | ' '))
            .flat_map(|c| c.to_lowercase())
            .collect();
        let special = match key.as_str() {
            "lucifabsinthe" => Some(T_HEAVEN_OR_HELL),
            "belphemead" => Some(T_BELL),
            "asmoretto" => Some(T_PUKEY_KISS),
            "satavodka" => Some(T_BREAKTHROUGH),
            "mammotreau" => Some(T_DEMONS_BLESSING),
            "leviavit" => Some(T_RESETTING_SHOT),
            "beelzebourbon" => Some(T_DOPING),
            _ => None,
        };
        Some(Glass::new(kind, special))
    }

    /// Human label for the glass class (used in reveal branch labels).
    pub fn label(&self) -> &'static str {
        self.kind.label()
    }
}

/// Guaranteed-card trick index of an unlocked house-special drink key (None for base drinks or
/// shorthands that carry no special identity).
pub fn special_for_drink_key(raw: &str) -> Option<usize> {
    Glass::from_key(raw).and_then(|g| g.special_trick())
}

#[derive(Clone, Debug)]
pub struct World {
    /// Effective drink of each shelf slot (left, center, right), override already applied.
    pub drinks: [Glass; 3],
    /// Probability within the current belief (weights sum to 1).
    pub w: f64,
}

fn quantize(w: f64) -> i64 {
    (w * 1_000_000_000_000.0).round() as i64
}

/// Merge identical arrangements, drop zero weights, sort and normalise to sum 1.
fn normalize_worlds(mut worlds: Vec<World>) -> Vec<World> {
    worlds.sort_by(|a, b| a.drinks.cmp(&b.drinks));
    let mut merged: Vec<World> = Vec::with_capacity(worlds.len());
    for w in worlds {
        if let Some(last) = merged.last_mut() {
            if last.drinks == w.drinks {
                last.w += w.w;
                continue;
            }
        }
        merged.push(w);
    }
    merged.retain(|w| w.w > 1e-15);
    let sum: f64 = merged.iter().map(|w| w.w).sum();
    if sum > 0.0 {
        for w in &mut merged {
            w.w /= sum;
        }
    }
    merged
}

/// Validate and normalise caller-given belief worlds for the `*_worlds` entry points.
///
/// Rejects an empty list, non-finite or negative weights, a zero weight sum, and any world that
/// disagrees with a revealed slot (same rule as [`initial_worlds`]: the glass kind must match,
/// and the special identity must match when the revealed glass carries one). Identical drink
/// arrays are merged and the weights are normalised to sum to 1.
pub fn validate_worlds(
    worlds: &[World],
    revealed: [Option<Glass>; 3],
) -> Result<Vec<World>, String> {
    if worlds.is_empty() {
        return Err("world list is empty".into());
    }
    let mut out = Vec::with_capacity(worlds.len());
    let mut sum = 0.0f64;
    for w in worlds {
        if !w.w.is_finite() || w.w < 0.0 {
            return Err(format!("invalid world weight {}", w.w));
        }
        for i in 0..3 {
            if let Some(r) = revealed[i] {
                let g = w.drinks[i];
                if g.kind != r.kind || (r.has_special() && g.special != r.special) {
                    return Err(format!(
                        "world drinks {:?} disagree with revealed slot {i} ({r:?})",
                        w.drinks
                    ));
                }
            }
        }
        sum += w.w;
        out.push(w.clone());
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err("world weights sum to zero".into());
    }
    let out = normalize_worlds(out);
    if out.is_empty() {
        return Err("no world with positive weight".into());
    }
    Ok(out)
}

/// Belief at the start of the turn: the distinct permutations of the shelf glasses that agree
/// with the revealed slots, each weighted equally.
///
/// A revealed slot with a specific special identity must match it exactly; a revealed generic
/// class (`+1`, `hellmouth`, ...) matches any glass of that class.
fn initial_worlds(
    shelf: [Glass; 3],
    revealed: [Option<Glass>; 3],
) -> Result<Vec<World>, String> {
    let mut perms: Vec<[Glass; 3]> = Vec::with_capacity(6);
    for a in 0..3 {
        for b in 0..3 {
            if b == a {
                continue;
            }
            let c = 3 - a - b;
            let arr = [shelf[a], shelf[b], shelf[c]];
            let mut ok = true;
            for i in 0..3 {
                if let Some(r) = revealed[i] {
                    if arr[i].kind != r.kind || (r.has_special() && arr[i].special != r.special) {
                        ok = false;
                    }
                }
            }
            if ok && !perms.contains(&arr) {
                perms.push(arr);
            }
        }
    }
    if perms.is_empty() {
        return Err("revealed positions leave no valid arrangement of the shelf".into());
    }
    let worlds: Vec<World> = perms.into_iter().map(|d| World { drinks: d, w: 1.0 }).collect();
    Ok(normalize_worlds(worlds))
}

struct RevealBranch {
    glass: Glass,
    prob: f64,
    worlds: Vec<World>,
}

/// Group the belief by what a slot holds (sorted by glass), with each group normalised.
fn reveal_branches(worlds: &[World], slot: usize) -> Vec<RevealBranch> {
    let mut groups: Vec<(Glass, Vec<World>)> = Vec::new();
    for w in worlds {
        let k = w.drinks[slot];
        if let Some((_, v)) = groups.iter_mut().find(|(kk, _)| *kk == k) {
            v.push(w.clone());
        } else {
            groups.push((k, vec![w.clone()]));
        }
    }
    groups.sort_by_key(|(k, _)| *k);
    groups
        .into_iter()
        .map(|(glass, ws)| {
            let prob: f64 = ws.iter().map(|w| w.w).sum();
            let norm = normalize_worlds(ws);
            RevealBranch { glass, prob, worlds: norm }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Search state, options and memo keys
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct TState {
    hand: [u32; NUM_TRICKS],
    worlds: Vec<World>,
    /// Bit i set when slot i has been opened (Check / Demon's Blessing / Heaven or Hell / input).
    opened: u8,
    /// Bit i set when the glass in slot i is still on the board.
    intact: u8,
    /// Per-glass ABV multiplier from Demon's Blessing (1 = none).
    mult: [i32; 3],
    p_alc: i32,
    p_max: i32,
    f_alc: i32,
    /// Coins left after Trick Tax spend in this turn.
    coins: i32,
    /// Pending Doping casts per level index (0 = Lv.1 .. 3 = Lv.MAX).
    doping: [u8; 4],
    /// Queued Checks from Breakthrough (added at the next draw).
    pending_checks: u8,
    /// Resetting Shot plays already made in this turn (bounds the re-roll chain).
    resets_done: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PickOpts {
    count: u8,
    bell_pct: i32,
    double_fist_pct: i32,
    pukey: bool,
    /// Pukey Kiss: number of Checks kept after the hand wipe (`secondary[rank]`).
    pukey_keep: u8,
    skip_player: bool,
}

impl PickOpts {
    fn pick1() -> Self {
        PickOpts {
            count: 1,
            bell_pct: 0,
            double_fist_pct: 0,
            pukey: false,
            pukey_keep: 0,
            skip_player: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum BestAction {
    Proceed,
    Check { slot: usize },
    CoolOff,
    DemonsBlessing { slot: usize },
    HeavenOrHell { slot: usize, want_hell: bool },
    DoubleFist,
    Bell,
    Breakthrough { slot: usize },
    PukeyKiss,
    Doping,
    ResettingShot,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct TrickKey {
    hand: [u32; NUM_TRICKS],
    worlds: Vec<([Glass; 3], i64)>,
    opened: u8,
    intact: u8,
    mult: [i32; 3],
    p_alc: i32,
    p_max: i32,
    f_alc: i32,
    coins: i32,
    doping: [u8; 4],
    pending_checks: u8,
    resets_done: u8,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PickKey {
    worlds: Vec<([Glass; 3], i64)>,
    intact: u8,
    mult: [i32; 3],
    hand: [u32; NUM_TRICKS],
    p_alc: i32,
    p_max: i32,
    f_alc: i32,
    picks_mask: u8,
    bell_pct: i32,
    double_fist_pct: i32,
    pukey: bool,
    pukey_keep: u8,
    skip_player: bool,
    coins: i32,
    doping: [u8; 4],
    pending_checks: u8,
}

fn worlds_key(worlds: &[World]) -> Vec<([Glass; 3], i64)> {
    worlds.iter().map(|w| (w.drinks, quantize(w.w))).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TermKind {
    Win,
    Bust,
    Draw,
    Cont,
}

#[derive(Clone, Copy, Debug)]
struct TermEval {
    ev: f64,
    kind: TermKind,
    overkill: bool,
}

/// Outcome distribution plus expectation along a recommended line.
#[derive(Clone, Copy, Debug, Default)]
struct LineStats {
    ev: f64,
    win_now: f64,
    overkill: f64,
    bust: f64,
    draw: f64,
    cont: f64,
}

impl LineStats {
    fn from_outcomes(ev: f64, o: &Outcomes) -> Self {
        LineStats {
            ev,
            win_now: o.win_now,
            overkill: o.overkill,
            bust: o.bust,
            draw: o.draw,
            cont: o.cont,
        }
    }

    fn add_scaled(&mut self, o: &LineStats, k: f64) {
        self.ev += o.ev * k;
        self.win_now += o.win_now * k;
        self.overkill += o.overkill * k;
        self.bust += o.bust * k;
        self.draw += o.draw * k;
        self.cont += o.cont * k;
    }

    fn outcomes(&self) -> Outcomes {
        Outcomes {
            win_now: self.win_now,
            overkill: self.overkill,
            bust: self.bust,
            draw: self.draw,
            cont: self.cont,
        }
    }
}

#[derive(Clone)]
struct LoseInfo {
    label: String,
    leaf: LeafState,
}

#[derive(Clone)]
enum Step {
    /// Continue the trick phase from another info state.
    Trick(TState),
    /// Pick decision at `state` with the given options.
    Pick(TState, PickOpts),
    /// Cheer resolves from `state` with no player pick (Breakthrough).
    Cheer(TState, PickOpts, String),
    /// Immediate loss from a trick effect (Cool Off bust / self-destruct).
    Lose(LoseInfo),
}

struct Branch {
    prob: f64,
    label: String,
    step: Step,
}

fn slot_name(s: usize) -> &'static str {
    match s {
        0 => "Left",
        1 => "Center",
        _ => "Right",
    }
}

fn consume(mut hand: [u32; NUM_TRICKS], t: usize) -> [u32; NUM_TRICKS] {
    hand[t] = hand[t].saturating_sub(1);
    hand
}

fn pick_combos(intact: u8, count: u8) -> Vec<u8> {
    let slots: Vec<usize> = (0..3).filter(|&s| intact & (1 << s) != 0).collect();
    let mut out = Vec::new();
    if count == 0 {
        out.push(0u8);
    } else if count == 1 {
        for &a in &slots {
            out.push(1u8 << a);
        }
    } else if count == 2 {
        for i in 0..slots.len() {
            for j in (i + 1)..slots.len() {
                out.push((1u8 << slots[i]) | (1u8 << slots[j]));
            }
        }
    } else {
        let mut mask = 0u8;
        for &a in &slots {
            mask |= 1u8 << a;
        }
        if slots.len() >= count as usize {
            out.push(mask);
        }
    }
    out
}

/// Permutation of the three slots that maps the set bits of `m1` onto the set bits of `m2`
/// (an involution that swaps pairs of slots). `None` when the masks have different sizes or
/// the mapping is not a consistent permutation.
fn mask_swap_perm(m1: u8, m2: u8) -> Option<[usize; 3]> {
    let a: Vec<usize> = (0..3).filter(|&i| (m1 >> i) & 1 == 1).collect();
    let b: Vec<usize> = (0..3).filter(|&i| (m2 >> i) & 1 == 1).collect();
    if a.len() != b.len() {
        return None;
    }
    let mut perm = [0usize, 1, 2];
    for k in 0..a.len() {
        let (x, y) = (a[k], b[k]);
        if perm[x] != x && perm[x] != y {
            return None;
        }
        if perm[y] != y && perm[y] != x {
            return None;
        }
        perm[x] = y;
        perm[y] = x;
    }
    let mut seen = [false; 3];
    for &p in &perm {
        if p >= 3 || seen[p] {
            return None;
        }
        seen[p] = true;
    }
    Some(perm)
}

/// True when relabeling slots by `mask_swap_perm(m1, m2)` leaves `root` equivalent: the same
/// `intact` / `opened` / `mult` per mapped slot and the same sorted quantized world
/// distribution. The pick EV, `bust` and `win_now` of `m1` and `m2` are then identical, so one
/// solve can be shared (speed edit S3).
fn masks_exchangeable(root: &TState, m1: u8, m2: u8) -> bool {
    if m1 == m2 {
        return true;
    }
    let Some(perm) = mask_swap_perm(m1, m2) else {
        return false;
    };
    for i in 0..3 {
        let j = perm[i];
        if ((root.intact >> i) & 1) != ((root.intact >> j) & 1)
            || ((root.opened >> i) & 1) != ((root.opened >> j) & 1)
            || root.mult[i] != root.mult[j]
        {
            return false;
        }
    }
    let mut a: Vec<([Glass; 3], i64)> = root
        .worlds
        .iter()
        .map(|w| (w.drinks, quantize(w.w)))
        .collect();
    let mut b: Vec<([Glass; 3], i64)> = root
        .worlds
        .iter()
        .map(|w| {
            let mut s = [w.drinks[0]; 3];
            for i in 0..3 {
                s[perm[i]] = w.drinks[i];
            }
            (s, quantize(w.w))
        })
        .collect();
    a.sort();
    b.sort();
    a == b
}

fn add_weighted_hand(dist: &mut Vec<([u32; NUM_TRICKS], f64)>, hand: [u32; NUM_TRICKS], p: f64) {
    if let Some(entry) = dist.iter_mut().find(|(h, _)| *h == hand) {
        entry.1 += p;
    } else {
        dist.push((hand, p));
    }
}

fn binom_f(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut out = 1.0f64;
    for i in 0..k {
        out = out * (n - i) as f64 / (i + 1) as f64;
    }
    out
}

/// Distribution of the hand after Resetting Shot replaces `n` active cards, each independently
/// and uniformly from `pool` (distinct trick indices). Probabilities sum to 1.
fn reset_hand_outcomes(n: usize, pool: &[usize]) -> Vec<([u32; NUM_TRICKS], f64)> {
    if n == 0 || pool.is_empty() {
        return vec![([0u32; NUM_TRICKS], 1.0)];
    }
    fn rec(
        i: usize,
        remaining: usize,
        ways: f64,
        pool: &[usize],
        counts: &mut [u32; NUM_TRICKS],
        out: &mut Vec<([u32; NUM_TRICKS], f64)>,
    ) {
        if i == pool.len() {
            if remaining == 0 {
                out.push((*counts, ways));
            }
            return;
        }
        for c in 0..=remaining {
            counts[pool[i]] = c as u32;
            rec(i + 1, remaining - c, ways * binom_f(remaining, c), pool, counts, out);
        }
        counts[pool[i]] = 0;
    }
    let mut out = Vec::new();
    let mut counts = [0u32; NUM_TRICKS];
    rec(0, n, 1.0, pool, &mut counts, &mut out);
    let scale = (pool.len() as f64).powi(n as i32);
    for e in &mut out {
        e.1 /= scale;
    }
    if out.len() > MAX_RESET_OUTCOMES {
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.truncate(MAX_RESET_OUTCOMES);
        let sum: f64 = out.iter().map(|e| e.1).sum();
        if sum > 0.0 {
            for e in &mut out {
                e.1 /= sum;
            }
        }
    }
    out
}

/// Distribution of the hand after Resetting Shot (at effective `rank`) replaces `active_cards`
/// remaining Active cards, each uniformly from `pool`, and then rolls its rank-based Check
/// draw (rank 0: none; rank 1: 25% +1 Check; rank 2: 50% +1 Check; rank 3: 100% +1 Check).
/// Probabilities sum to 1. Very large hands are capped at `MAX_RESET_OUTCOMES` multisets.
pub fn resetting_shot_distribution(
    active_cards: u32,
    pool: &[usize],
    rank: usize,
) -> Vec<([u32; NUM_TRICKS], f64)> {
    let rank = rank.min(3);
    let pct = TRICKS[T_RESETTING_SHOT].proc_pct[rank].clamp(0, 100);
    let count = TRICKS[T_RESETTING_SHOT].secondary[rank].clamp(0, 1) as u32;
    let hit = pct as f64 / 100.0;
    let mut out: Vec<([u32; NUM_TRICKS], f64)> = Vec::new();
    for (h, p) in reset_hand_outcomes(active_cards as usize, pool) {
        if count == 0 || pct <= 0 {
            add_weighted_hand(&mut out, h, p);
        } else {
            if 1.0 - hit > EPS {
                add_weighted_hand(&mut out, h, p * (1.0 - hit));
            }
            let mut hc = h;
            hc[T_CHECK] = hc[T_CHECK].saturating_add(count);
            add_weighted_hand(&mut out, hc, p * hit);
        }
    }
    out
}

const HAND_KINDS: usize = NUM_TRICKS + 5; // 10 active + 4 Demon's Liver levels + Bad Buzz

/// Enumerate every distinct multiset of `excess` cards that can be discarded from `counts`
/// (index order: active tricks 0..10, livers Lv.1..4, buzz) and call `f` with the remaining hand.
fn for_each_discard(counts: &[u32; HAND_KINDS], excess: usize, f: &mut dyn FnMut(&[u32; HAND_KINDS])) {
    fn rec(
        idx: usize,
        left: usize,
        counts: &[u32; HAND_KINDS],
        cur: &mut [u32; HAND_KINDS],
        f: &mut dyn FnMut(&[u32; HAND_KINDS]),
    ) {
        if left == 0 {
            let mut rem = [0u32; HAND_KINDS];
            for i in 0..HAND_KINDS {
                rem[i] = counts[i] - cur[i];
            }
            f(&rem);
            return;
        }
        if idx >= HAND_KINDS {
            return;
        }
        let mut cur_rest = 0u32;
        let mut cnt_rest = 0u32;
        for i in idx..HAND_KINDS {
            cur_rest += cur[i];
            cnt_rest += counts[i];
        }
        if (cnt_rest - cur_rest) as usize <= 0 {
            return;
        }
        let max_take = counts[idx].min(left as u32);
        for take in 0..=max_take {
            cur[idx] = take;
            rec(idx + 1, left - take as usize, counts, cur, f);
        }
        cur[idx] = 0;
    }
    let mut cur = [0u32; HAND_KINDS];
    rec(0, excess, counts, &mut cur, f);
}

fn leaf_hand_from_counts(rem: &[u32; HAND_KINDS]) -> LeafHand {
    let mut active = [0u32; NUM_TRICKS];
    active.copy_from_slice(&rem[0..NUM_TRICKS]);
    let mut livers = [0u32; 4];
    livers.copy_from_slice(&rem[NUM_TRICKS..NUM_TRICKS + 4]);
    LeafHand { active, livers, buzz: rem[NUM_TRICKS + 4] }
}

fn hand_label(hand: &[u32; NUM_TRICKS]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for (t, &c) in hand.iter().enumerate() {
        if c > 0 {
            if c == 1 {
                parts.push(TRICKS[t].name.to_string());
            } else {
                parts.push(format!("{c} {}", TRICKS[t].name));
            }
        }
    }
    if parts.is_empty() {
        "no active cards".to_string()
    } else {
        parts.join(", ")
    }
}

/// Round-win continuation adapter: `WinNow = 1`, `Bust = 0`, `Draw`/`Continue` from the
/// continuation table. It ignores the next-turn hand, coins and gauge, which reproduces the
/// legacy solver exactly.
pub struct RoundWinValue<'a> {
    cont: &'a dyn ContinuationLookup,
}

impl<'a> RoundWinValue<'a> {
    pub fn new(cont: &'a dyn ContinuationLookup) -> Self {
        RoundWinValue { cont }
    }
}

impl TurnValue for RoundWinValue<'_> {
    fn value(&self, outcome: LeafOutcome, leaf: &LeafState) -> f64 {
        match outcome {
            LeafOutcome::WinNow { .. } => 1.0,
            LeafOutcome::Bust => 0.0,
            LeafOutcome::Draw => self.cont.draw(leaf.you.max, leaf.femme.max),
            LeafOutcome::Continue => self
                .cont
                .w(leaf.you.max, leaf.femme.max, leaf.you.alcohol, leaf.femme.alcohol),
        }
    }
}

struct Solver<'a> {
    cfg: &'a TurnConfig,
    value: &'a dyn TurnValue,
    opts: &'a TurnOptions,
    /// Legacy mode: no draws, no Trick Tax cost, Doping/Resetting not searched.
    legacy: bool,
    /// Coin cost of playing one trick card (0 unless Trick Tax is active in full mode).
    trick_cost: i32,
    trick_memo: HashMap<TrickKey, (f64, BestAction)>,
    cheer_memo: HashMap<PickKey, f64>,
    /// Expansion cap for trick-phase states (`usize::MAX` = no cap).
    trick_limit: usize,
    /// Trick-phase states expanded so far in this call.
    trick_expansions: usize,
    /// Set when the expansion cap is hit; the root call then returns an error instead of a
    /// value computed from truncated subtrees.
    aborted: bool,
}

impl<'a> Solver<'a> {
    fn new(cfg: &'a TurnConfig, value: &'a dyn TurnValue, opts: &'a TurnOptions) -> Self {
        let legacy = opts.legacy;
        let trick_cost = if legacy {
            0
        } else if cfg.rules.trick_tax {
            100 * cfg.rules.rule_mult().max(1)
        } else {
            0
        };
        Solver {
            cfg,
            value,
            opts,
            legacy,
            trick_cost,
            trick_memo: HashMap::new(),
            cheer_memo: HashMap::new(),
            trick_limit: usize::MAX,
            trick_expansions: 0,
            aborted: false,
        }
    }

    /// Give up (and flag `aborted`) after expanding `limit` trick-phase states.
    fn with_trick_limit(mut self, limit: usize) -> Self {
        self.trick_limit = limit;
        self
    }

    // -- state helpers -----------------------------------------------------

    fn tkey(&self, s: &TState) -> TrickKey {
        TrickKey {
            hand: s.hand,
            worlds: worlds_key(&s.worlds),
            opened: s.opened,
            intact: s.intact,
            mult: s.mult,
            p_alc: s.p_alc,
            p_max: s.p_max,
            f_alc: s.f_alc,
            coins: s.coins,
            doping: s.doping,
            pending_checks: s.pending_checks,
            resets_done: s.resets_done,
        }
    }

    fn pkey(&self, s: &TState, picks_mask: u8, opts: PickOpts) -> PickKey {
        PickKey {
            worlds: worlds_key(&s.worlds),
            intact: s.intact,
            mult: s.mult,
            hand: s.hand,
            p_alc: s.p_alc,
            p_max: s.p_max,
            f_alc: s.f_alc,
            picks_mask,
            bell_pct: opts.bell_pct,
            double_fist_pct: opts.double_fist_pct,
            pukey: opts.pukey,
            pukey_keep: opts.pukey_keep,
            skip_player: opts.skip_player,
            coins: s.coins,
            doping: s.doping,
            pending_checks: s.pending_checks,
        }
    }

    /// Consume one copy of trick `t` and pay its Trick Tax cost (if any).
    fn play_card(&self, state: &TState, t: usize) -> TState {
        let mut st = state.clone();
        st.hand = consume(state.hand, t);
        st.coins = (st.coins - self.trick_cost).max(0);
        st
    }

    /// Required alcohol for trick `t` at `rank` in the given state.
    fn threshold(&self, state: &TState, t: usize, rank: usize) -> i32 {
        let def = &TRICKS[t];
        let mut req = if def.offset_from_max {
            state.p_max + def.thresholds[rank]
        } else {
            def.thresholds[rank]
        };
        if self.cfg.rules.brain_fog {
            req += 20;
        }
        req.max(0)
    }

    /// Highest effective rank (0..3) of trick `t` at the current alcohol, capped by the
    /// soul-upgraded base rank. `None` when even rank 0 is unusable.
    fn effective_rank(&self, state: &TState, t: usize) -> Option<usize> {
        let mut r = (self.cfg.ranks[t].min(3)) as usize;
        while r > 0 && state.p_alc < self.threshold(state, t, r) {
            r -= 1;
        }
        if state.p_alc < self.threshold(state, t, 0) {
            None
        } else {
            Some(r)
        }
    }

    /// Effective ABV of one glass for one side.
    /// `fam_alc_now` is Femme's alcohol at the moment this side's picks are summed.
    fn glass_delta(&self, kind: GlassKind, glass_mult: i32, fam_alc_now: i32) -> i32 {
        let rule_mult = self.cfg.rules.rule_mult();
        let base = if kind.follows_femme() { fam_alc_now } else { kind.abv().unwrap_or(0) };
        if kind.ignores_per_glass() {
            base
        } else {
            (base * rule_mult * glass_mult).clamp(-99, 99)
        }
    }

    /// Demon's Decree inversion and Last Call finish applied to a Femme turn delta.
    fn effective_fam_delta(&self, current_fam: i32, raw: i32) -> i32 {
        let mut delta = raw;
        if self.cfg.rules.demons_decree {
            if delta > 0 {
                delta = -delta.min(current_fam.max(0));
            } else if delta < 0 {
                delta = (-delta).clamp(-99, 99);
            }
        }
        let fmax = self.cfg.f_max;
        let next = (current_fam + delta).max(0);
        if self.cfg.rules.last_call && next >= fmax && next < fmax + OVERKILL_MARGIN.max(1) {
            return (fmax - 6).max(0) - current_fam;
        }
        delta
    }

    // -- next-turn leaf construction ---------------------------------------

    fn bust_leaf(&self, state: &TState, p_alc: i32, p_max: i32) -> LeafState {
        LeafState {
            outcome: LeafOutcome::Bust,
            you: PlayerInput { alcohol: p_alc, max: p_max },
            femme: PlayerInput { alcohol: state.f_alc, max: self.cfg.f_max },
            coins: state.coins,
            gauge: 0,
            hand: LeafHand::default(),
        }
    }

    /// Best value after discarding `excess` cards from the next-turn hand (player's choice,
    /// each discarded card refunds coins).
    fn best_discard_value(
        &self,
        active: &[u32; NUM_TRICKS],
        livers: &[u32; 4],
        excess: usize,
        refund_each: i32,
        you: PlayerInput,
        femme: PlayerInput,
        coins: i32,
        gauge: i32,
    ) -> f64 {
        let coins2 = (coins + excess as i32 * refund_each.max(0)).min(MAX_COINS);
        if self.value.hand_independent() {
            return self.value.continue_value(you, femme, coins2, gauge);
        }
        let mut counts = [0u32; HAND_KINDS];
        counts[..NUM_TRICKS].copy_from_slice(active);
        counts[NUM_TRICKS..NUM_TRICKS + 4].copy_from_slice(livers);
        let mut best = f64::NEG_INFINITY;
        for_each_discard(&counts, excess, &mut |rem| {
            let leaf = LeafState {
                outcome: LeafOutcome::Continue,
                you,
                femme,
                coins: coins2,
                gauge,
                hand: leaf_hand_from_counts(rem),
            };
            let v = self.value.value(LeafOutcome::Continue, &leaf);
            if v > best {
                best = v;
            }
        });
        if best.is_finite() {
            best
        } else {
            self.value.value(
                LeafOutcome::Continue,
                &LeafState {
                    outcome: LeafOutcome::Continue,
                    you,
                    femme,
                    coins: coins2,
                    gauge,
                    hand: LeafHand { active: *active, livers: *livers, buzz: 0 },
                },
            )
        }
    }

    /// Expected value of a "nobody busts" leaf: enumerates next-turn card draws, Doping
    /// livers, queued Checks, the hand limit and the player's discard choice, then calls
    /// `TurnValue` for every resulting leaf.
    #[allow(clippy::too_many_arguments)]
    fn continue_leaf_value(
        &self,
        kept_active: [u32; NUM_TRICKS],
        drank: &[Glass],
        opts: PickOpts,
        doping: &[u8; 4],
        pending_checks: u8,
        you: PlayerInput,
        femme: PlayerInput,
        coins: i32,
        gauge: i32,
    ) -> f64 {
        if self.legacy {
            let leaf = LeafState {
                outcome: LeafOutcome::Continue,
                you,
                femme,
                coins,
                gauge,
                hand: LeafHand { active: kept_active, livers: [0; 4], buzz: 0 },
            };
            return self.value.value(LeafOutcome::Continue, &leaf);
        }
        // Demon's Liver draws queued by Doping: one per cast per glass the player drank.
        let mut livers = [0u32; 4];
        let drank_n = drank.len() as u32;
        for lvl in 0..4 {
            livers[lvl] = doping[lvl] as u32 * drank_n;
        }

        if self.value.hand_independent() {
            // The leaf value ignores the next-turn hand. Keep the exact draw-probability
            // distribution and accumulation order, but a hand only differs by its drawn
            // Check / Double-Fist / Cool-Off counts (the kept hand and specials are the same
            // base for every branch). Evaluate the leaf once and skip per-hand leaf
            // construction and discard-choice enumeration.
            let limit = self.opts.hand_limit;
            let refund_each =
                self.opts.discard_coin_per_card.max(0) * self.cfg.rules.rule_mult().max(1);
            let livers_sum: u32 = livers.iter().sum();
            let coin_for_cards = |n: u32| -> i32 {
                if limit > 0 && n > limit as u32 {
                    let excess = (n - limit as u32) as usize;
                    (coins + excess as i32 * refund_each).min(MAX_COINS)
                } else {
                    coins
                }
            };
            let eval_once = |coins2: i32| -> f64 {
                self.value.continue_value(you, femme, coins2, gauge)
            };
            if opts.pukey {
                let n = opts.pukey_keep as u32 + livers_sum;
                let v = eval_once(coin_for_cards(n));
                let mut total_ev = 0.0;
                total_ev += 1.0 * v;
                return total_ev;
            }
            let mut base_df = kept_active[T_DOUBLE_FIST];
            let mut base_co = kept_active[T_COOL_OFF];
            static POW07: std::sync::OnceLock<[f64; 65]> = std::sync::OnceLock::new();
            let tab = POW07.get_or_init(|| std::array::from_fn(|i| 0.7f64.powi(i as i32)));
            let p07 = |k: u32| -> f64 {
                if (k as usize) < tab.len() {
                    tab[k as usize]
                } else {
                    0.7f64.powi(k as i32)
                }
            };
            let active_base = kept_active.iter().sum::<u32>()
                + drank.iter().filter(|g| g.has_special()).count() as u32
                + pending_checks as u32;
            if drank_n == 0 {
                let n = active_base + livers_sum;
                let v = eval_once(coin_for_cards(n));
                let mut total_ev = 0.0;
                total_ev += 1.0 * v;
                return total_ev;
            }
            if drank_n == 1 {
                let g = &drank[0];
                let w_check = 70.0f64;
                let w_df = 20.0 * p07(base_df);
                let w_co = 10.0 * p07(base_co);
                let total = w_check + w_df + w_co;
                let p0 = 1.0f64 * w_check / total;
                let p1 = 1.0f64 * w_df / total;
                let p2 = 1.0f64 * w_co / total;
                let n = active_base + 1 + g.has_special() as u32 + livers_sum;
                let v = eval_once(coin_for_cards(n));
                let mut total_ev = 0.0;
                total_ev += p0 * v;
                total_ev += p1 * v;
                total_ev += p2 * v;
                return total_ev;
            }
            if drank_n == 2 {
                let g0 = &drank[0];
                let w_check = 70.0f64;
                let total0 = w_check + 20.0 * p07(base_df) + 10.0 * p07(base_co);
                let w_df0 = 20.0 * p07(base_df);
                let w_co0 = 10.0 * p07(base_co);
                let p_c0 = 1.0f64 * w_check / total0;
                let p_d0 = 1.0f64 * w_df0 / total0;
                let p_o0 = 1.0f64 * w_co0 / total0;
                let mut s_df = base_df;
                let mut s_co = base_co;
                if g0.has_special() {
                    let s = g0.special as usize;
                    if s == T_DOUBLE_FIST {
                        s_df += 1;
                    } else if s == T_COOL_OFF {
                        s_co += 1;
                    }
                }
                // Second-glass transitions in the original (first-draw outer, outcome inner)
                // order; only the three symmetric pairs merge into one hand.
                let tc = w_check + 20.0 * p07(s_df) + 10.0 * p07(s_co);
                let p0 = p_c0 * w_check / tc;
                let p1a = p_c0 * (20.0 * p07(s_df)) / tc;
                let p2a = p_c0 * (10.0 * p07(s_co)) / tc;
                let td = 70.0f64 + 20.0 * p07(s_df + 1) + 10.0 * p07(s_co);
                let p1 = {
                    let a = p1a;
                    a + p_d0 * 70.0f64 / td
                };
                let p3 = p_d0 * (20.0 * p07(s_df + 1)) / td;
                let p4a = p_d0 * (10.0 * p07(s_co)) / td;
                let to = 70.0f64 + 20.0 * p07(s_df) + 10.0 * p07(s_co + 1);
                let p2 = p2a + p_o0 * 70.0f64 / to;
                let p4 = p4a + p_o0 * (20.0 * p07(s_df)) / to;
                let p5 = p_o0 * (10.0 * p07(s_co + 1)) / to;
                let n = active_base + 2 + livers_sum;
                let v = eval_once(coin_for_cards(n));
                let mut total_ev = 0.0;
                total_ev += p0 * v;
                total_ev += p1 * v;
                total_ev += p2 * v;
                total_ev += p3 * v;
                total_ev += p4 * v;
                total_ev += p5 * v;
                return total_ev;
            }
            let mut dist: [([u32; 3], f64); 32] = [([0u32; 3], 0.0); 32];
            let mut dist_n = 1usize;
            dist[0] = ([0, 0, 0], 1.0);
            for g in drank {
                let mut next: [([u32; 3], f64); 32] = [([0u32; 3], 0.0); 32];
                let mut next_n = 0usize;
                for di in 0..dist_n {
                    let (h, p) = dist[di];
                    let w_check = 70.0f64;
                    let w_df = 20.0 * p07(base_df + h[1]);
                    let w_co = 10.0 * p07(base_co + h[2]);
                    let total = w_check + w_df + w_co;
                    for (t, w) in [(0usize, w_check), (1usize, w_df), (2usize, w_co)] {
                        if w <= 0.0 || total <= 0.0 {
                            continue;
                        }
                        let mut h2 = h;
                        h2[t] += 1;
                        let add_p = p * w / total;
                        let mut found = false;
                        for ei in 0..next_n {
                            if next[ei].0 == h2 {
                                next[ei].1 += add_p;
                                found = true;
                                break;
                            }
                        }
                        if !found {
                            next[next_n] = (h2, add_p);
                            next_n += 1;
                        }
                    }
                }
                dist = next;
                dist_n = next_n;
                if g.has_special() {
                    let s = g.special as usize;
                    if s == T_DOUBLE_FIST {
                        base_df += 1;
                    } else if s == T_COOL_OFF {
                        base_co += 1;
                    }
                }
            }
            let n = active_base + drank_n + livers_sum;
            let v = eval_once(coin_for_cards(n));
            let mut total_ev = 0.0;
            for hi in 0..dist_n {
                total_ev += dist[hi].1 * v;
            }
            return total_ev;
        }

        // Distribution of the active cards in hand after the draw (stack arrays: at most
        // 3 glasses x 3 outcomes = 27 hands; no per-leaf heap allocation).
        let mut hands: [([u32; NUM_TRICKS], f64); 32] = [([0u32; NUM_TRICKS], 0.0); 32];
        let hands_n: usize;
        if opts.pukey {
            // Pukey Kiss: hand is replaced by the kept Checks; random draws and queued
            // Breakthrough Checks are skipped (Doping livers still resolve afterwards).
            let mut h = [0u32; NUM_TRICKS];
            h[T_CHECK] = opts.pukey_keep as u32;
            hands[0] = (h, 1.0);
            hands_n = 1;
        } else {
            let mut dist: [([u32; NUM_TRICKS], f64); 32] = [([0u32; NUM_TRICKS], 0.0); 32];
            let mut dist_n = 1usize;
            dist[0] = (kept_active, 1.0);
            for g in drank {
                let mut next: [([u32; NUM_TRICKS], f64); 32] = [([0u32; NUM_TRICKS], 0.0); 32];
                let mut next_n = 0usize;
                for di in 0..dist_n {
                    let (h, p) = dist[di];
                    // Check decay 1.0, Double-Fist / Cool Off decay 0.7 per copy in hand.
                    let w_check = 70.0f64;
                    let w_df = 20.0 * 0.7f64.powi(h[T_DOUBLE_FIST] as i32);
                    let w_co = 10.0 * 0.7f64.powi(h[T_COOL_OFF] as i32);
                    let total = w_check + w_df + w_co;
                    for (t, w) in [(T_CHECK, w_check), (T_DOUBLE_FIST, w_df), (T_COOL_OFF, w_co)] {
                        if w <= 0.0 || total <= 0.0 {
                            continue;
                        }
                        let mut h2 = h;
                        h2[t] += 1;
                        // A house-special glass adds its guaranteed card on top of the random
                        // draw (same hand, same probability mass; never a separate branch).
                        if g.has_special() {
                            h2[g.special as usize] += 1;
                        }
                        let add_p = p * w / total;
                        let mut found = false;
                        for ei in 0..next_n {
                            if next[ei].0 == h2 {
                                next[ei].1 += add_p;
                                found = true;
                                break;
                            }
                        }
                        if !found {
                            next[next_n] = (h2, add_p);
                            next_n += 1;
                        }
                    }
                }
                dist = next;
                dist_n = next_n;
            }
            for di in 0..dist_n {
                let (mut h, p) = dist[di];
                h[T_CHECK] = h[T_CHECK].saturating_add(pending_checks as u32);
                hands[di] = (h, p);
            }
            hands_n = dist_n;
        }

        // Hand limit: discard excess cards for coins; the player chooses which cards go.
        let limit = self.opts.hand_limit;
        let refund_each = self.opts.discard_coin_per_card.max(0) * self.cfg.rules.rule_mult().max(1);
        let mut total_ev = 0.0;
        for hi in 0..hands_n {
            let (active, p) = hands[hi];
            let n = active.iter().sum::<u32>() + livers.iter().sum::<u32>();
            if limit <= 0 || n <= limit as u32 {
                let leaf = LeafState {
                    outcome: LeafOutcome::Continue,
                    you,
                    femme,
                    coins,
                    gauge,
                    hand: LeafHand { active, livers, buzz: 0 },
                };
                let v = self.value.value(LeafOutcome::Continue, &leaf);
                total_ev += p * v;
            } else {
                let excess = (n - limit as u32) as usize;
                let best = if pick_prof::on() {
                    let t0 = std::time::Instant::now();
                    pick_prof::BESTDISC_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let r = self.best_discard_value(
                        &active, &livers, excess, refund_each, you, femme, coins, gauge,
                    );
                    pick_prof::add(&pick_prof::BESTDISC_NS, t0);
                    r
                } else {
                    self.best_discard_value(
                        &active, &livers, excess, refund_each, you, femme, coins, gauge,
                    )
                };
                total_ev += p * best;
            }
        }
        total_ev
    }

    // -- terminal evaluation -----------------------------------------------

    /// Resolve the cheer for one world and one pick set, returning the priced outcome.
    fn eval_terminal(
        &self,
        state: &TState,
        drinks: &[Glass; 3],
        picks: &[usize],
        fam_picks: &[usize],
        opts: PickOpts,
        halve: bool,
    ) -> TermEval {
        let f_max = self.cfg.f_max;
        let rule_mult = self.cfg.rules.rule_mult().max(1);

        // 1. Femme drinks first.
        let fam_alc_before = state.f_alc;
        let mut fam_after = fam_alc_before;
        let mut fam_busted = false;
        let mut fam_turn_delta = 0i32;
        if !fam_picks.is_empty() {
            let mut raw = 0i32;
            for &s in fam_picks {
                raw += self.glass_delta(drinks[s].kind, state.mult[s], fam_alc_before);
            }
            let eff = self.effective_fam_delta(fam_alc_before, raw);
            fam_turn_delta = eff;
            fam_after = (fam_alc_before + eff).max(0);
            fam_busted = fam_after >= f_max;
        }
        let mut overkill = fam_busted && fam_after - f_max >= OVERKILL_MARGIN;

        // 2. Player drinks second (unless Breakthrough skipped the player pick).
        let drank = !picks.is_empty();
        let mut player_after = state.p_alc;
        let mut player_busted = false;
        let mut player_turn_delta = 0i32;
        if drank {
            // Astaquila on the player's side mirrors Femme's alcohol after her own drink.
            let fam_alc_for_player = fam_after;
            let mut raw = 0i32;
            for &s in picks {
                raw += self.glass_delta(drinks[s].kind, state.mult[s], fam_alc_for_player);
            }
            let mut delta = raw + self.cfg.hand_offset;
            if halve && delta > 0 {
                delta /= 2;
            }
            if opts.pukey {
                player_turn_delta = 0;
                let shifted = delta.max(0);
                let eff2 = self.effective_fam_delta(fam_after, shifted);
                fam_after = (fam_after + eff2).max(0);
                fam_busted |= fam_after >= f_max;
                overkill = fam_busted && fam_after - f_max >= OVERKILL_MARGIN;
            } else {
                player_turn_delta = delta;
                player_after = (state.p_alc + delta).max(0);
                player_busted = player_after >= state.p_max;
            }
        }

        // 3. Femme's Blessing: both drank and your actual turn delta <= Femme's.
        let mut p_max2 = state.p_max;
        if self.cfg.rules.femmes_blessing
            && !fam_picks.is_empty()
            && drank
            && player_turn_delta <= fam_turn_delta
        {
            p_max2 = (state.p_max - FEMME_BLESSING_PENALTY).max(0);
            if player_after >= p_max2 {
                player_busted = true;
            }
        }

        // 4. Outcome and leaf value.
        let gauge_after = self.opts.gauge.saturating_add(fam_picks.len() as i32 * rule_mult);
        let coins = state.coins;
        let (kind, ev) = if fam_busted && player_busted {
            let leaf = LeafState {
                outcome: LeafOutcome::Draw,
                you: PlayerInput { alcohol: 0, max: p_max2 },
                femme: PlayerInput { alcohol: 0, max: f_max },
                coins,
                gauge: 0,
                hand: LeafHand { active: state.hand, livers: [0; 4], buzz: 0 },
            };
            (TermKind::Draw, self.value.value(LeafOutcome::Draw, &leaf))
        } else if fam_busted {
            let outcome = LeafOutcome::WinNow { overkill };
            let leaf = LeafState {
                outcome,
                you: PlayerInput { alcohol: player_after, max: p_max2 },
                femme: PlayerInput { alcohol: fam_after, max: f_max },
                coins,
                gauge: 0,
                hand: LeafHand::default(),
            };
            (TermKind::Win, self.value.value(outcome, &leaf))
        } else if player_busted {
            let outcome = LeafOutcome::Bust;
            let leaf = LeafState {
                outcome,
                you: PlayerInput { alcohol: player_after, max: p_max2 },
                femme: PlayerInput { alcohol: fam_after, max: f_max },
                coins,
                gauge: 0,
                hand: LeafHand::default(),
            };
            (TermKind::Bust, self.value.value(outcome, &leaf))
        } else {
            let mut drank_buf = [drinks[0]; 4];
            let mut drank_n = 0usize;
            for &s in picks {
                drank_buf[drank_n] = drinks[s];
                drank_n += 1;
            }
            let drank_glasses = &drank_buf[..drank_n];
            let ev = if pick_prof::on() {
                let t0 = std::time::Instant::now();
                pick_prof::CONTLEAF_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let r = self.continue_leaf_value(
                    state.hand,
                    drank_glasses,
                    opts,
                    &state.doping,
                    state.pending_checks,
                    PlayerInput { alcohol: player_after, max: p_max2 },
                    PlayerInput { alcohol: fam_after, max: f_max },
                    coins,
                    gauge_after,
                );
                pick_prof::add(&pick_prof::CONTLEAF_NS, t0);
                r
            } else {
                self.continue_leaf_value(
                    state.hand,
                    drank_glasses,
                    opts,
                    &state.doping,
                    state.pending_checks,
                    PlayerInput { alcohol: player_after, max: p_max2 },
                    PlayerInput { alcohol: fam_after, max: f_max },
                    coins,
                    gauge_after,
                )
            };
            (TermKind::Cont, ev)
        };
        TermEval { ev, kind, overkill }
    }

    // -- Cheer evaluation --------------------------------------------------

    /// Expected value (and optional outcome buckets) of the cheer after `picks_mask`.
    fn cheer_accum(
        &self,
        state: &TState,
        picks_mask: u8,
        opts: PickOpts,
        mut stats: Option<&mut Outcomes>,
    ) -> f64 {
        let t_cheer = if pick_prof::on() {
            pick_prof::CHEER_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(std::time::Instant::now())
        } else { None };
        let mut pick_slots = [0usize; 3];
        let mut pick_n = 0usize;
        for s in 0..3 {
            if picks_mask & (1 << s) != 0 {
                pick_slots[pick_n] = s;
                pick_n += 1;
            }
        }
        let mut pool = [0usize; 3];
        let mut pool_n = 0usize;
        for s in 0..3 {
            if state.intact & (1 << s) != 0 && picks_mask & (1 << s) == 0 {
                pool[pool_n] = s;
                pool_n += 1;
            }
        }

        // Femme pick sets with their probabilities.
        let mut fam_sets = [([0usize; 3], 0usize, 0.0f64); 4];
        let mut fam_n = 0usize;
        if pool_n == 0 {
            fam_sets[0] = ([0usize; 3], 0usize, 1.0);
            fam_n = 1;
        } else if opts.skip_player {
            let p = 1.0 / pool_n as f64;
            for pi in 0..pool_n {
                let mut a = [0usize; 3];
                a[0] = pool[pi];
                fam_sets[pi] = (a, 1usize, p);
            }
            fam_n = pool_n;
        } else {
            let q = if opts.bell_pct > 0 && pool_n >= 2 {
                (opts.bell_pct as f64 / 100.0).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if q > 0.0 {
                fam_sets[fam_n] = (pool, pool_n, q);
                fam_n += 1;
            }
            let single_p = (1.0 - q) / pool_n as f64;
            if single_p > 0.0 {
                for pi in 0..pool_n {
                    let mut a = [0usize; 3];
                    a[0] = pool[pi];
                    fam_sets[fam_n] = (a, 1usize, single_p);
                    fam_n += 1;
                }
            }
        }

        let halve_p = if opts.double_fist_pct > 0 {
            (opts.double_fist_pct as f64 / 100.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut halve_variants = [(false, 1.0f64); 2];
        let mut halve_n = 1usize;
        if halve_p > 0.0 {
            halve_variants[0] = (true, halve_p);
            halve_variants[1] = (false, 1.0 - halve_p);
            halve_n = 2;
        }

        let mut total = 0.0;
        for world in &state.worlds {
            for fi in 0..fam_n {
                let (fam_arr, fam_len, fp) = fam_sets[fi];
                let fam = &fam_arr[..fam_len];
                for hi in 0..halve_n {
                    let (halve, hp) = halve_variants[hi];
                    let t = if pick_prof::on() {
                        let t0 = std::time::Instant::now();
                        pick_prof::EVALTERM_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let r = self.eval_terminal(state, &world.drinks, &pick_slots[..pick_n], fam, opts, halve);
                        pick_prof::add(&pick_prof::EVALTERM_NS, t0);
                        r
                    } else {
                        self.eval_terminal(state, &world.drinks, &pick_slots[..pick_n], fam, opts, halve)
                    };
                    let wgt = world.w * fp * hp;
                    total += wgt * t.ev;
                    if let Some(acc) = stats.as_deref_mut() {
                        match t.kind {
                            TermKind::Win => {
                                acc.win_now += wgt;
                                if t.overkill {
                                    acc.overkill += wgt;
                                }
                            }
                            TermKind::Bust => acc.bust += wgt,
                            TermKind::Draw => acc.draw += wgt,
                            TermKind::Cont => acc.cont += wgt,
                        }
                    }
                }
            }
        }
        if let Some(t0) = t_cheer { pick_prof::add(&pick_prof::CHEER_NS, t0); }
        total
    }

    fn eval_cheer(&mut self, state: &TState, picks_mask: u8, opts: PickOpts) -> f64 {
        if self.aborted {
            return 0.0;
        }
        let key = self.pkey(state, picks_mask, opts);
        if let Some(v) = self.cheer_memo.get(&key) {
            return *v;
        }
        let v = self.cheer_accum(state, picks_mask, opts, None);
        self.cheer_memo.insert(key, v);
        v
    }

    fn best_pick_mask(&mut self, state: &TState, opts: PickOpts) -> u8 {
        let combos = pick_combos(state.intact, opts.count);
        if combos.is_empty() {
            return 0;
        }
        let mut best = combos[0];
        let mut best_ev = f64::NEG_INFINITY;
        for &m in &combos {
            let ev = self.eval_cheer(state, m, opts);
            if ev > best_ev + EPS {
                best_ev = ev;
                best = m;
            }
        }
        best
    }

    /// Best pick value for the given pick options.
    fn eval_pick(&mut self, state: &TState, opts: PickOpts) -> f64 {
        if self.aborted {
            return 0.0;
        }
        let mask = self.best_pick_mask(state, opts);
        self.eval_cheer(state, mask, opts)
    }

    // -- trick-phase actions ------------------------------------------------

    /// All playable card instantiations in this state, in a stable order.
    fn usable_actions(&self, state: &TState) -> Vec<BestAction> {
        let mut out = Vec::new();
        if state.coins < self.trick_cost {
            // Trick Tax: no card is affordable.
            return out;
        }
        let intact_slots: Vec<usize> = (0..3).filter(|&s| state.intact & (1 << s) != 0).collect();
        let active_total: u32 = state.hand.iter().sum();
        for t in 0..NUM_TRICKS {
            if state.hand[t] == 0 {
                continue;
            }
            if self.legacy && (t == T_DOPING || t == T_RESETTING_SHOT) {
                continue;
            }
            if self.effective_rank(state, t).is_none() {
                continue;
            }
            match t {
                T_CHECK => {
                    for &s in &intact_slots {
                        if state.opened & (1 << s) == 0 {
                            out.push(BestAction::Check { slot: s });
                        }
                    }
                }
                T_DOUBLE_FIST => out.push(BestAction::DoubleFist),
                T_COOL_OFF => out.push(BestAction::CoolOff),
                T_DEMONS_BLESSING => {
                    for &s in &intact_slots {
                        out.push(BestAction::DemonsBlessing { slot: s });
                    }
                }
                T_BELL => out.push(BestAction::Bell),
                T_BREAKTHROUGH => {
                    for &s in &intact_slots {
                        out.push(BestAction::Breakthrough { slot: s });
                    }
                }
                T_DOPING => out.push(BestAction::Doping),
                T_HEAVEN_OR_HELL => {
                    // Same legality rule as the simulator: below Lv.2 the only legal guess is
                    // Water (want_hell = false).
                    let allow_hell =
                        self.effective_rank(state, T_HEAVEN_OR_HELL).unwrap_or(0) >= 1;
                    for &s in &intact_slots {
                        out.push(BestAction::HeavenOrHell { slot: s, want_hell: false });
                        if allow_hell {
                            out.push(BestAction::HeavenOrHell { slot: s, want_hell: true });
                        }
                    }
                }
                T_PUKEY_KISS => out.push(BestAction::PukeyKiss),
                T_RESETTING_SHOT => {
                    // pukey-sim requires at least one other Active card in hand. A re-rolled
                    // Resetting Shot can be played again, up to `MAX_RESET_CHAIN` per turn.
                    if active_total >= 2 && state.resets_done < MAX_RESET_CHAIN {
                        out.push(BestAction::ResettingShot);
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// The play label for a trick action.
    fn action_label(&self, state: &TState, action: &BestAction) -> String {
        match action {
            BestAction::Proceed => "Proceed to glass pick".to_string(),
            BestAction::Check { slot } => {
                let r = self.effective_rank(state, T_CHECK).unwrap_or(0);
                format!("Play Check on {} glass (Lv.{})", slot_name(*slot), r + 1)
            }
            BestAction::CoolOff => {
                let r = self.effective_rank(state, T_COOL_OFF).unwrap_or(0);
                format!("Play Cool Off (Lv.{})", r + 1)
            }
            BestAction::DemonsBlessing { slot } => {
                let r = self.effective_rank(state, T_DEMONS_BLESSING).unwrap_or(0);
                let mult = TRICKS[T_DEMONS_BLESSING].primary[r].max(2);
                format!("Play Demon's Blessing on {} glass (x{}, Lv.{})", slot_name(*slot), mult, r + 1)
            }
            BestAction::HeavenOrHell { slot, want_hell } => format!(
                "Play Heaven or Hell on {} glass (want {})",
                slot_name(*slot),
                if *want_hell { "Hellspirytus +9" } else { "Water -3" }
            ),
            BestAction::DoubleFist => {
                let r = self.effective_rank(state, T_DOUBLE_FIST).unwrap_or(0);
                let proc = TRICKS[T_DOUBLE_FIST].proc_pct[r];
                if proc > 0 {
                    format!("Play Double-Fist — pick 2 glasses (Lv.{}, {}% chance to halve your gain)", r + 1, proc)
                } else {
                    format!("Play Double-Fist — pick 2 glasses (Lv.{})", r + 1)
                }
            }
            BestAction::Bell => {
                let r = self.effective_rank(state, T_BELL).unwrap_or(0);
                let proc = TRICKS[T_BELL].proc_pct[r];
                format!("Play Bell of Confusion — pick 1 glass (Lv.{}, {}% chance Femme drinks both remaining)", r + 1, proc)
            }
            BestAction::Breakthrough { slot } => {
                format!("Play Breakthrough — smash {} glass", slot_name(*slot))
            }
            BestAction::PukeyKiss => {
                let r = self.effective_rank(state, T_PUKEY_KISS).unwrap_or(0);
                format!("Play Pukey Kiss — pick 1 glass (Lv.{})", r + 1)
            }
            BestAction::Doping => {
                let r = self.effective_rank(state, T_DOPING).unwrap_or(0);
                format!("Play Doping (Lv.{})", r + 1)
            }
            BestAction::ResettingShot => {
                let r = self.effective_rank(state, T_RESETTING_SHOT).unwrap_or(0);
                format!("Play Resetting Shot — reroll your active cards (Lv.{})", r + 1)
            }
        }
    }

    /// Expand an action into chance branches. Each branch leads to the next trick state, a
    /// pick decision, an immediate cheer, or an immediate loss. Probabilities sum to 1.
    fn action_branches(&self, state: &TState, action: &BestAction) -> Vec<Branch> {
        let mut out: Vec<Branch> = Vec::new();
        match action {
            BestAction::Proceed => {
                out.push(Branch {
                    prob: 1.0,
                    label: String::new(),
                    step: Step::Pick(state.clone(), PickOpts::pick1()),
                });
            }
            BestAction::Check { slot } => {
                let slot = *slot;
                let r = self.effective_rank(state, T_CHECK).unwrap_or(0);
                let extra = (TRICKS[T_CHECK].proc_pct[r] as f64 / 100.0).clamp(0.0, 1.0);
                let st0 = self.play_card(state, T_CHECK);
                let others: Vec<usize> = (0..3)
                    .filter(|&j| j != slot && state.intact & (1 << j) != 0 && state.opened & (1 << j) == 0)
                    .collect();
                for b in reveal_branches(&state.worlds, slot) {
                    let mut st1 = st0.clone();
                    st1.opened |= 1 << slot;
                    st1.worlds = b.worlds.clone();
                    if extra <= 0.0 || others.is_empty() {
                        out.push(Branch {
                            prob: b.prob,
                            label: format!("{} shows {}", slot_name(slot), b.glass.label()),
                            step: Step::Trick(st1),
                        });
                    } else {
                        if 1.0 - extra > EPS {
                            out.push(Branch {
                                prob: b.prob * (1.0 - extra),
                                label: format!("{} shows {}, no extra reveal", slot_name(slot), b.glass.label()),
                                step: Step::Trick(st1.clone()),
                            });
                        }
                        for &j in &others {
                            for b2 in reveal_branches(&st1.worlds, j) {
                                let mut st2 = st1.clone();
                                st2.opened |= 1 << j;
                                st2.worlds = b2.worlds;
                                out.push(Branch {
                                    prob: b.prob * extra / others.len() as f64 * b2.prob,
                                    label: format!(
                                        "{} shows {}, extra reveal: {} = {}",
                                        slot_name(slot),
                                        b.glass.label(),
                                        slot_name(j),
                                        b2.glass.label()
                                    ),
                                    step: Step::Trick(st2),
                                });
                            }
                        }
                    }
                }
            }
            BestAction::CoolOff => {
                let r = self.effective_rank(state, T_COOL_OFF).unwrap_or(0);
                let alc_delta = TRICKS[T_COOL_OFF].primary[r];
                let max_delta = TRICKS[T_COOL_OFF].secondary[r];
                let p_alc = (state.p_alc + alc_delta).max(0);
                let p_max = (state.p_max + max_delta).max(0);
                let st_after = self.play_card(state, T_COOL_OFF);
                let step = if p_max <= 0 {
                    Step::Lose(LoseInfo {
                        label: "Cool Off drops your max to 0 — self-destruct (END06)".to_string(),
                        leaf: self.bust_leaf(&st_after, p_alc, p_max),
                    })
                } else if p_alc >= p_max {
                    Step::Lose(LoseInfo {
                        label: format!("Cool Off leaves you at {p_alc}/{p_max} — you bust"),
                        leaf: self.bust_leaf(&st_after, p_alc, p_max),
                    })
                } else {
                    let mut st = st_after;
                    st.p_alc = p_alc;
                    st.p_max = p_max;
                    Step::Trick(st)
                };
                out.push(Branch { prob: 1.0, label: String::new(), step });
            }
            BestAction::DemonsBlessing { slot } => {
                let slot = *slot;
                let r = self.effective_rank(state, T_DEMONS_BLESSING).unwrap_or(0);
                let gain = TRICKS[T_DEMONS_BLESSING].primary[r].max(2);
                let mut mult_new = state.mult;
                mult_new[slot] = (mult_new[slot] * gain).min(125);
                let opened_new = state.opened | (1 << slot);
                if state.opened & (1 << slot) != 0 {
                    let mut st = self.play_card(state, T_DEMONS_BLESSING);
                    st.opened = opened_new;
                    st.mult = mult_new;
                    out.push(Branch { prob: 1.0, label: String::new(), step: Step::Trick(st) });
                } else {
                    for b in reveal_branches(&state.worlds, slot) {
                        let mut st = self.play_card(state, T_DEMONS_BLESSING);
                        st.opened = opened_new;
                        st.mult = mult_new;
                        st.worlds = b.worlds;
                        out.push(Branch {
                            prob: b.prob,
                            label: format!("{} shows {}", slot_name(slot), b.glass.label()),
                            step: Step::Trick(st),
                        });
                    }
                }
            }
            BestAction::HeavenOrHell { slot, want_hell } => {
                let slot = *slot;
                let want_hell = *want_hell;
                let r = self.effective_rank(state, T_HEAVEN_OR_HELL).unwrap_or(0);
                let p_hit = TRICKS[T_HEAVEN_OR_HELL].hoh_hit[r].clamp(0.0, 1.0);
                for (hit, prob) in [(true, p_hit), (false, 1.0 - p_hit)] {
                    if prob <= EPS {
                        continue;
                    }
                    let kind = if hit == want_hell { GlassKind::H } else { GlassKind::W };
                    let new_glass = Glass::plain(kind);
                    let ws: Vec<World> = state
                        .worlds
                        .iter()
                        .map(|w| {
                            let mut d = w.drinks;
                            d[slot] = new_glass;
                            World { drinks: d, w: w.w }
                        })
                        .collect();
                    let worlds = normalize_worlds(ws);
                    let mut st = self.play_card(state, T_HEAVEN_OR_HELL);
                    st.opened |= 1 << slot;
                    st.mult[slot] = 1;
                    st.worlds = worlds;
                    out.push(Branch {
                        prob,
                        label: format!("Coin lands on {}", kind.label()),
                        step: Step::Trick(st),
                    });
                }
            }
            BestAction::DoubleFist => {
                let r = self.effective_rank(state, T_DOUBLE_FIST).unwrap_or(0);
                let opts = PickOpts {
                    count: 2,
                    bell_pct: 0,
                    double_fist_pct: TRICKS[T_DOUBLE_FIST].proc_pct[r],
                    pukey: false,
                    pukey_keep: 0,
                    skip_player: false,
                };
                let st = self.play_card(state, T_DOUBLE_FIST);
                out.push(Branch { prob: 1.0, label: String::new(), step: Step::Pick(st, opts) });
            }
            BestAction::Bell => {
                let r = self.effective_rank(state, T_BELL).unwrap_or(0);
                let opts = PickOpts {
                    count: 1,
                    bell_pct: TRICKS[T_BELL].proc_pct[r],
                    double_fist_pct: 0,
                    pukey: false,
                    pukey_keep: 0,
                    skip_player: false,
                };
                let st = self.play_card(state, T_BELL);
                out.push(Branch { prob: 1.0, label: String::new(), step: Step::Pick(st, opts) });
            }
            BestAction::PukeyKiss => {
                let r = self.effective_rank(state, T_PUKEY_KISS).unwrap_or(0);
                let keep = TRICKS[T_PUKEY_KISS].secondary[r].clamp(0, 3) as u8;
                let opts = PickOpts {
                    count: 1,
                    bell_pct: 0,
                    double_fist_pct: 0,
                    pukey: true,
                    pukey_keep: keep,
                    skip_player: false,
                };
                let st = self.play_card(state, T_PUKEY_KISS);
                out.push(Branch { prob: 1.0, label: String::new(), step: Step::Pick(st, opts) });
            }
            BestAction::Breakthrough { slot } => {
                let r = self.effective_rank(state, T_BREAKTHROUGH).unwrap_or(0);
                let mut st = self.play_card(state, T_BREAKTHROUGH);
                st.intact &= !(1u8 << *slot);
                let opts = PickOpts {
                    count: 0,
                    bell_pct: 0,
                    double_fist_pct: 0,
                    pukey: false,
                    pukey_keep: 0,
                    skip_player: true,
                };
                let label = "Femme drinks one of the 2 remaining glasses (uniform)".to_string();
                let count = TRICKS[T_BREAKTHROUGH].secondary[r].clamp(0, 2) as u8;
                let pct = TRICKS[T_BREAKTHROUGH].proc_pct[r].clamp(0, 100);
                if self.legacy || count == 0 || pct <= 0 {
                    out.push(Branch { prob: 1.0, label: String::new(), step: Step::Cheer(st, opts, label) });
                } else {
                    let hit = pct as f64 / 100.0;
                    if 1.0 - hit > EPS {
                        out.push(Branch {
                            prob: 1.0 - hit,
                            label: "Breakthrough queues no Check".to_string(),
                            step: Step::Cheer(st.clone(), opts, label.clone()),
                        });
                    }
                    let mut st2 = st;
                    st2.pending_checks = st2.pending_checks.saturating_add(count);
                    out.push(Branch {
                        prob: hit,
                        label: format!("Breakthrough queues {count} Check{}", if count == 1 { "" } else { "s" }),
                        step: Step::Cheer(st2, opts, label),
                    });
                }
            }
            BestAction::Doping => {
                let r = self.effective_rank(state, T_DOPING).unwrap_or(0).min(3);
                let mut st = self.play_card(state, T_DOPING);
                st.doping[r] = st.doping[r].saturating_add(1);
                out.push(Branch { prob: 1.0, label: String::new(), step: Step::Trick(st) });
            }
            BestAction::ResettingShot => {
                let r = self.effective_rank(state, T_RESETTING_SHOT).unwrap_or(0);
                let st = self.play_card(state, T_RESETTING_SHOT);
                let n: u32 = st.hand.iter().sum();
                // Pool: base 3 cards + special cards of unlocked house specials (distinct),
                // Resetting Shot itself included when it is unlocked - exactly the simulator's
                // `draw_random_active_from_pool`. A re-rolled Resetting Shot can be played
                // again; `resets_done` bounds the chain (see MAX_RESET_CHAIN).
                let mut pool: Vec<usize> = self
                    .opts
                    .reset_pool
                    .iter()
                    .copied()
                    .filter(|&t| t < NUM_TRICKS)
                    .collect();
                for t in [T_CHECK, T_DOUBLE_FIST, T_COOL_OFF] {
                    if !pool.contains(&t) {
                        pool.push(t);
                    }
                }
                pool.sort_unstable();
                pool.dedup();
                for (new_hand, p) in resetting_shot_distribution(n, &pool, r) {
                    if p <= 0.0 {
                        continue;
                    }
                    let mut st2 = st.clone();
                    st2.hand = new_hand;
                    st2.resets_done = state.resets_done.saturating_add(1);
                    out.push(Branch {
                        prob: p,
                        label: format!("Resetting Shot gives: {}", hand_label(&new_hand)),
                        step: Step::Trick(st2),
                    });
                }
            }
        }
        out
    }

    fn step_ev(&mut self, step: &Step) -> f64 {
        match step {
            Step::Trick(st) => self.eval_trick(st),
            Step::Pick(st, opts) => self.eval_pick(st, *opts),
            Step::Cheer(st, opts, _) => self.eval_cheer(st, 0, *opts),
            Step::Lose(info) => self.value.value(LeafOutcome::Bust, &info.leaf),
        }
    }

    fn eval_action(&mut self, state: &TState, action: &BestAction) -> Option<f64> {
        if self.aborted {
            return None;
        }
        if matches!(action, BestAction::Proceed) {
            return Some(self.eval_pick(state, PickOpts::pick1()));
        }
        let branches = self.action_branches(state, action);
        if branches.is_empty() {
            return None;
        }
        let mut ev = 0.0;
        for b in &branches {
            ev += b.prob * self.step_ev(&b.step);
            if self.aborted {
                return None;
            }
        }
        Some(ev)
    }

    /// Exact belief-expectimax value of a trick-phase info state (memoised).
    fn eval_trick(&mut self, state: &TState) -> f64 {
        if self.aborted {
            return 0.0;
        }
        let key = self.tkey(state);
        if let Some((ev, _)) = self.trick_memo.get(&key) {
            return *ev;
        }
        if self.trick_expansions >= self.trick_limit {
            self.aborted = true;
            return 0.0;
        }
        self.trick_expansions += 1;
        // Tie-break order: Proceed first (keeps cards when values are equal), then cards in
        // `usable_actions` order; later candidates replace the best only when strictly better.
        let ev_proceed = self.eval_pick(state, PickOpts::pick1());
        let mut best_ev = ev_proceed;
        let mut best_action = BestAction::Proceed;
        for action in self.usable_actions(state) {
            if let Some(ev) = self.eval_action(state, &action) {
                if ev > best_ev + EPS {
                    best_ev = ev;
                    best_action = action;
                }
            }
            if self.aborted {
                break;
            }
        }
        if self.aborted {
            return 0.0;
        }
        self.trick_memo.insert(key, (best_ev, best_action));
        best_ev
    }

    /// All root candidates (Proceed plus each playable card instantiation) with their values.
    fn trick_candidates(&mut self, state: &TState) -> Vec<(BestAction, f64)> {
        let ev_proceed = self.eval_pick(state, PickOpts::pick1());
        let mut out = vec![(BestAction::Proceed, ev_proceed)];
        for action in self.usable_actions(state) {
            if let Some(ev) = self.eval_action(state, &action) {
                out.push((action, ev));
            }
        }
        out
    }

    // -- policy statistics (root outcome breakdown) -------------------------

    fn cheer_stats(&mut self, state: &TState, picks_mask: u8, opts: PickOpts) -> (f64, Outcomes) {
        let mut o = Outcomes::default();
        let ev = self.cheer_accum(state, picks_mask, opts, Some(&mut o));
        let sum = o.win_now + o.bust + o.draw + o.cont;
        if sum > 0.0 {
            o.win_now /= sum;
            o.overkill /= sum;
            o.bust /= sum;
            o.draw /= sum;
            o.cont /= sum;
        }
        (ev, o)
    }

    fn policy_stats_pick(&mut self, state: &TState, opts: PickOpts) -> LineStats {
        let mask = self.best_pick_mask(state, opts);
        let (ev, o) = self.cheer_stats(state, mask, opts);
        LineStats::from_outcomes(ev, &o)
    }

    /// Outcome split of playing `action` at `state` and then following the optimal line
    /// (recursive). Memoized state values are reused; the outcome split itself is recomputed.
    /// If a sub-state cannot be evaluated (trick-expansion limit hit), its split is zero.
    fn policy_stats_action(&mut self, state: &TState, action: &BestAction) -> LineStats {
        if *action == BestAction::Proceed {
            return self.policy_stats_pick(state, PickOpts::pick1());
        }
        let branches = self.action_branches(state, action);
        let mut total = LineStats::default();
        for b in branches {
            let sub = match &b.step {
                Step::Trick(st) => self.policy_stats_trick(st),
                Step::Pick(st, opts) => self.policy_stats_pick(st, *opts),
                Step::Cheer(st, opts, _) => {
                    let (ev, o) = self.cheer_stats(st, 0, *opts);
                    LineStats::from_outcomes(ev, &o)
                }
                Step::Lose(info) => LineStats {
                    ev: self.value.value(LeafOutcome::Bust, &info.leaf),
                    bust: 1.0,
                    ..Default::default()
                },
            };
            total.add_scaled(&sub, b.prob);
        }
        total
    }

    /// Follow the stored best action from `state` and accumulate the outcome buckets.
    fn policy_stats_trick(&mut self, state: &TState) -> LineStats {
        let key = self.tkey(state);
        if !self.trick_memo.contains_key(&key) {
            self.eval_trick(state);
        }
        let Some((_, best)) = self.trick_memo.get(&key) else {
            // The trick-expansion limit stopped the evaluation before this state was stored.
            return LineStats::default();
        };
        let best = best.clone();
        self.policy_stats_action(state, &best)
    }

    // -- plan tree ----------------------------------------------------------

    fn build_pick_node(&mut self, state: &TState, opts: PickOpts, prob: f64) -> PlanNode {
        let mask = self.best_pick_mask(state, opts);
        let (ev, outcomes) = self.cheer_stats(state, mask, opts);
        let slots: Vec<usize> = (0..3).filter(|&s| mask & (1 << s) != 0).collect();
        let label = match (opts.count, slots.len()) {
            (2, 2) => format!("Pick {} + {} glasses", slot_name(slots[0]), slot_name(slots[1])),
            (1, 1) => {
                if opts.pukey {
                    format!("Pick {} glass — Pukey Kiss moves your gain to Femme", slot_name(slots[0]))
                } else {
                    format!("Pick {} glass", slot_name(slots[0]))
                }
            }
            _ => "Pick glasses".to_string(),
        };
        PlanNode {
            label,
            kind: "pick".into(),
            prob,
            ev,
            children: Vec::new(),
            outcomes: Some(outcomes),
        }
    }

    fn build_step_node(&mut self, step: Step, prob: f64, budget: &mut usize) -> Option<PlanNode> {
        if *budget == 0 {
            return None;
        }
        match step {
            Step::Trick(st) => Some(self.build_trace(&st, prob, budget)),
            Step::Pick(st, opts) => {
                *budget -= 1;
                Some(self.build_pick_node(&st, opts, prob))
            }
            Step::Cheer(st, opts, label) => {
                *budget -= 1;
                let (ev, outcomes) = self.cheer_stats(&st, 0, opts);
                Some(PlanNode {
                    label,
                    kind: "pick".into(),
                    prob,
                    ev,
                    children: Vec::new(),
                    outcomes: Some(outcomes),
                })
            }
            Step::Lose(info) => {
                *budget -= 1;
                let ev = self.value.value(LeafOutcome::Bust, &info.leaf);
                Some(PlanNode {
                    label: info.label,
                    kind: "done".into(),
                    prob,
                    ev,
                    children: Vec::new(),
                    outcomes: Some(Outcomes { bust: 1.0, ..Default::default() }),
                })
            }
        }
    }

    /// Build the recommended-line plan tree rooted at a trick-phase info state.
    fn build_trace(&mut self, state: &TState, prob: f64, budget: &mut usize) -> PlanNode {
        let key = self.tkey(state);
        if !self.trick_memo.contains_key(&key) {
            self.eval_trick(state);
        }
        let (ev, best) = self.trick_memo[&key].clone();
        *budget = budget.saturating_sub(1);

        if best == BestAction::Proceed {
            return self.build_pick_node(state, PickOpts::pick1(), prob);
        }

        let label = self.action_label(state, &best);
        let branches = self.action_branches(state, &best);
        let mut node = PlanNode {
            label,
            kind: "action".into(),
            prob,
            ev,
            children: Vec::new(),
            outcomes: None,
        };
        let branch_count = branches.len();
        for b in &branches {
            if branch_count == 1 && b.label.is_empty() && b.prob > 1.0 - 1e-9 {
                match self.build_step_node(b.step.clone(), prob, budget) {
                    Some(child) => node.children.push(child),
                    None => break,
                }
            } else {
                if *budget == 0 {
                    break;
                }
                *budget -= 1;
                let sev = self.step_ev(&b.step);
                let bprob = prob * b.prob;
                let mut branch_node = PlanNode {
                    label: format!("{} ({:.1}%)", b.label, b.prob * 100.0),
                    kind: "branch".into(),
                    prob: bprob,
                    ev: sev,
                    children: Vec::new(),
                    outcomes: None,
                };
                if let Some(child) = self.build_step_node(b.step.clone(), bprob, budget) {
                    branch_node.children.push(child);
                }
                node.children.push(branch_node);
            }
        }
        node
    }

    // -- action descriptions ------------------------------------------------

    fn describe_action(&self, state: &TState, action: &BestAction, ev: f64) -> ActionOption {
        match action {
            BestAction::Proceed => ActionOption {
                label: "Proceed: pick 1 glass".into(),
                kind: "proceed".into(),
                ev,
                detail: None,
            },
            BestAction::Check { slot } => {
                let r = self.effective_rank(state, T_CHECK).unwrap_or(0);
                let proc = TRICKS[T_CHECK].proc_pct[r];
                ActionOption {
                    label: format!("Check on {}", slot_name(*slot)),
                    kind: "check".into(),
                    ev,
                    detail: Some(if proc > 0 {
                        format!("Lv.{}: {}% chance to reveal a second glass", r + 1, proc)
                    } else {
                        format!("Lv.{}: reveals one glass", r + 1)
                    }),
                }
            }
            BestAction::CoolOff => {
                let r = self.effective_rank(state, T_COOL_OFF).unwrap_or(0);
                ActionOption {
                    label: "Cool Off".into(),
                    kind: "coolOff".into(),
                    ev,
                    detail: Some(format!(
                        "Lv.{}: {} alcohol, {} max",
                        r + 1,
                        TRICKS[T_COOL_OFF].primary[r],
                        TRICKS[T_COOL_OFF].secondary[r]
                    )),
                }
            }
            BestAction::DemonsBlessing { slot } => {
                let r = self.effective_rank(state, T_DEMONS_BLESSING).unwrap_or(0);
                ActionOption {
                    label: format!("Demon's Blessing on {}", slot_name(*slot)),
                    kind: "demonsBlessing".into(),
                    ev,
                    detail: Some(format!("x{} at Lv.{}", TRICKS[T_DEMONS_BLESSING].primary[r].max(2), r + 1)),
                }
            }
            BestAction::HeavenOrHell { slot, want_hell } => {
                let r = self.effective_rank(state, T_HEAVEN_OR_HELL).unwrap_or(0);
                ActionOption {
                    label: format!(
                        "Heaven or Hell on {} (want {})",
                        slot_name(*slot),
                        if *want_hell { "Hellspirytus" } else { "Water" }
                    ),
                    kind: "heavenOrHell".into(),
                    ev,
                    detail: Some(format!(
                        "Lv.{}: {:.0}% hit chance",
                        r + 1,
                        TRICKS[T_HEAVEN_OR_HELL].hoh_hit[r] * 100.0
                    )),
                }
            }
            BestAction::DoubleFist => {
                let r = self.effective_rank(state, T_DOUBLE_FIST).unwrap_or(0);
                let proc = TRICKS[T_DOUBLE_FIST].proc_pct[r];
                ActionOption {
                    label: "Double-Fist (pick 2 glasses)".into(),
                    kind: "doubleFist".into(),
                    ev,
                    detail: Some(if proc > 0 {
                        format!("Lv.{}: {}% chance to halve your gain", r + 1, proc)
                    } else {
                        format!("Lv.{}", r + 1)
                    }),
                }
            }
            BestAction::Bell => {
                let r = self.effective_rank(state, T_BELL).unwrap_or(0);
                ActionOption {
                    label: "Bell of Confusion (pick 1 glass)".into(),
                    kind: "bell".into(),
                    ev,
                    detail: Some(format!(
                        "Lv.{}: {}% chance Femme drinks both remaining glasses",
                        r + 1,
                        TRICKS[T_BELL].proc_pct[r]
                    )),
                }
            }
            BestAction::Breakthrough { slot } => {
                let r = self.effective_rank(state, T_BREAKTHROUGH).unwrap_or(0);
                ActionOption {
                    label: format!("Breakthrough (smash {})", slot_name(*slot)),
                    kind: "breakthrough".into(),
                    ev,
                    detail: Some(format!("Lv.{}: skip your pick, Femme drinks 1 of the remaining 2", r + 1)),
                }
            }
            BestAction::PukeyKiss => {
                let r = self.effective_rank(state, T_PUKEY_KISS).unwrap_or(0);
                ActionOption {
                    label: "Pukey Kiss (pick 1 glass)".into(),
                    kind: "pukeyKiss".into(),
                    ev,
                    detail: Some(format!("Lv.{}: your gain is moved to Femme", r + 1)),
                }
            }
            BestAction::Doping => {
                let r = self.effective_rank(state, T_DOPING).unwrap_or(0);
                ActionOption {
                    label: "Doping".into(),
                    kind: "doping".into(),
                    ev,
                    detail: Some(format!(
                        "Lv.{}: queues one Demon's Liver Lv.{} per glass you drink this turn",
                        r + 1,
                        r + 1
                    )),
                }
            }
            BestAction::ResettingShot => {
                let r = self.effective_rank(state, T_RESETTING_SHOT).unwrap_or(0);
                let pct = TRICKS[T_RESETTING_SHOT].proc_pct[r];
                ActionOption {
                    label: "Resetting Shot".into(),
                    kind: "resettingShot".into(),
                    ev,
                    detail: Some(if pct > 0 {
                        format!("Lv.{}: rerolls active cards, {}% chance of +1 Check", r + 1, pct)
                    } else {
                        format!("Lv.{}: rerolls active cards", r + 1)
                    }),
                }
            }
        }
    }
}

impl<'a> Solver<'a> {
    /// Every legal pick choice at a SelectGlass state with its exact EV, best first.
    /// One pick candidate for pick mask `m`: EV and outcome split from `cheer_stats` (the same
    /// accumulation arithmetic as `eval_cheer`) plus the given slot list.
    fn pick_candidate(
        &mut self,
        slots: Vec<usize>,
        root: &TState,
        m: u8,
        po: PickOpts,
    ) -> PickCandidate {
        let (ev, o) = self.cheer_stats(root, m, po);
        PickCandidate {
            slots,
            ev,
            bust: o.bust,
            win_now: o.win_now,
        }
    }

    /// One pick candidate per distinct slot equivalence class for the given pick masks; rows
    /// for equivalent masks copy the representative's `ev`, `bust` and `win_now`, with their
    /// own `slots` (speed edit S3). `out` keeps one row per mask in `combos` order.
    fn push_pick_masks(
        &mut self,
        out: &mut Vec<PickCandidate>,
        root: &TState,
        combos: Vec<u8>,
        po: PickOpts,
        slots_of: impl Fn(u8) -> Vec<usize>,
        dedup: bool,
    ) {
        let mut done: Vec<(u8, PickCandidate)> = Vec::new();
        let mut reused = 0usize;
        let total = combos.len();
        for m in combos {
            let rep = if dedup {
                done.iter()
                    .find(|(rm, _)| masks_exchangeable(root, *rm, m))
                    .map(|(_, c)| c.clone())
            } else {
                None
            };
            if let Some(mut c) = rep {
                c.slots = slots_of(m);
                reused += 1;
                out.push(c);
            } else {
                let c = self.pick_candidate(slots_of(m), root, m, po);
                if dedup {
                    done.push((m, c.clone()));
                }
                out.push(c);
            }
        }
        if dedup && reused > 0 && std::env::var_os("REFLUX_DEBUG").is_some() {
            eprintln!("DBG S3 total={} reused={}", total, reused);
        }
    }

    fn pick_options(
        &mut self,
        root: &TState,
        mode: PickMode,
        dedup: bool,
    ) -> Result<Vec<PickCandidate>, String> {
        let mut out: Vec<PickCandidate> = Vec::new();
        match mode {
            PickMode::Normal => {
                let po = PickOpts::pick1();
                let combos = pick_combos(root.intact, 1);
                self.push_pick_masks(&mut out, root, combos, po, mask_slots, dedup);
            }
            PickMode::Bell => {
                let r = self.effective_rank(root, T_BELL).unwrap_or(0);
                let po = PickOpts {
                    count: 1,
                    bell_pct: TRICKS[T_BELL].proc_pct[r],
                    double_fist_pct: 0,
                    pukey: false,
                    pukey_keep: 0,
                    skip_player: false,
                };
                let combos = pick_combos(root.intact, 1);
                self.push_pick_masks(&mut out, root, combos, po, mask_slots, dedup);
            }
            PickMode::PukeyKiss => {
                let r = self.effective_rank(root, T_PUKEY_KISS).unwrap_or(0);
                let keep = TRICKS[T_PUKEY_KISS].secondary[r].clamp(0, 3) as u8;
                let po = PickOpts {
                    count: 1,
                    bell_pct: 0,
                    double_fist_pct: 0,
                    pukey: true,
                    pukey_keep: keep,
                    skip_player: false,
                };
                let combos = pick_combos(root.intact, 1);
                self.push_pick_masks(&mut out, root, combos, po, mask_slots, dedup);
            }
            PickMode::DoubleFist { remaining, first } => {
                let r = self.effective_rank(root, T_DOUBLE_FIST).unwrap_or(0);
                let pct = TRICKS[T_DOUBLE_FIST].proc_pct[r];
                if remaining >= 2 || first.is_none() {
                    let count = if remaining >= 2 { 2 } else { 1 };
                    let po = PickOpts {
                        count,
                        bell_pct: 0,
                        double_fist_pct: pct,
                        pukey: false,
                        pukey_keep: 0,
                        skip_player: false,
                    };
                    let combos = pick_combos(root.intact, count);
                    self.push_pick_masks(&mut out, root, combos, po, mask_slots, dedup);
                } else {
                    let f = first.unwrap();
                    if f >= 3 || root.intact & (1 << f) == 0 {
                        return Err("invalid first Double-Fist pick".into());
                    }
                    let po = PickOpts {
                        count: 1,
                        bell_pct: 0,
                        double_fist_pct: pct,
                        pukey: false,
                        pukey_keep: 0,
                        skip_player: false,
                    };
                    let combos: Vec<u8> = (0..3)
                        .filter(|&x| x != f && root.intact & (1 << x) != 0)
                        .map(|x| (1u8 << f) | (1u8 << x))
                        .collect();
                    self.push_pick_masks(
                        &mut out, root, combos, po, |m| {
                            mask_slots(m).into_iter().filter(|&s| s != f).collect()
                        },
                        dedup,
                    );
                }
            }
        }
        out.sort_by(|a, b| b.ev.partial_cmp(&a.ev).unwrap_or(std::cmp::Ordering::Equal));
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// Legacy turn solve: no next-turn draws, no Trick Tax spend, Doping and Resetting Shot are not
/// searched, and continuation values come from `cont` (the no-card round-win table).
pub fn solve_turn(
    cfg: &TurnConfig,
    shelf: [GlassKind; 3],
    revealed: [Option<GlassKind>; 3],
    cont: &dyn ContinuationLookup,
) -> Result<TurnResult, String> {
    let value = RoundWinValue::new(cont);
    let mut opts = TurnOptions::default();
    opts.legacy = true;
    solve_turn_from(
        cfg,
        shelf.map(Glass::plain),
        revealed.map(|r| r.map(Glass::plain)),
        &value,
        &opts,
        &SolverInit::default(),
    )
}

/// Full-model turn solve against a caller-supplied rest-of-run value.
///
/// `shelf` glasses keep their house-special identity (`Glass::from_key`), so the solver knows
/// which guaranteed card each drunk special glass adds to the next-turn hand. `opts` carries
/// coins, the rule gauge, the hand limit and the Resetting Shot pool.
pub fn solve_turn_with(
    cfg: &TurnConfig,
    shelf: [Glass; 3],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
) -> Result<TurnResult, String> {
    solve_turn_from(cfg, shelf, revealed, value, opts, &SolverInit::default())
}

/// Full-model turn solve that starts from a mid-turn state: per-glass ABV multipliers
/// (Demon's Blessing), pending Doping casts, queued Checks and already-opened slots.
pub fn solve_turn_from(
    cfg: &TurnConfig,
    shelf: [Glass; 3],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
) -> Result<TurnResult, String> {
    solve_internal(cfg, shelf, revealed, value, opts, init)
}

/// Full-model turn solve from a caller-given belief over the shelf (general worlds).
///
/// Use this when the simulator belief cannot be expressed as the permutations of a 3-glass
/// shelf, for example after `Heaven or Hell` replaced a slot (`BoardBelief::overridden`):
/// `worlds` are the distinct effective drink assignments with their posterior weights, and they
/// must agree with `revealed` on every revealed slot (see [`validate_worlds`]). Everything else
/// matches [`solve_turn_from`].
pub fn solve_turn_worlds(
    cfg: &TurnConfig,
    worlds: &[World],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
) -> Result<TurnResult, String> {
    let root = make_root_worlds(cfg, worlds, revealed, opts, init)?;
    solve_from_root(cfg, root, value, opts)
}

/// One pick candidate for a SelectGlass decision: the slot(s) taken and the exact solver EV of
/// that pick set (in the caller's `TurnValue` units).
#[derive(Clone, Debug, PartialEq)]
pub struct PickCandidate {
    /// Slots in pick order. Ordinary / Bell / Pukey Kiss picks have one slot; a Double-Fist
    /// first pick (`remaining >= 2`) has both slots in ascending order; a Double-Fist second
    /// pick (`remaining == 1`) has the second slot only.
    pub slots: Vec<usize>,
    pub ev: f64,
    /// Probability that the player busts alone on this turn after this pick (the round is lost
    /// by a bust, fatal or not). Exact solver outcome split over the belief worlds, weighted and
    /// normalized like `Outcomes`; a double-bust draw (rematch) is not counted here.
    pub bust: f64,
    /// Probability that the round is won on this turn after this pick (Femme busts, you do
    /// not). Same aggregation as `bust`.
    pub win_now: f64,
}

/// All legal pick choices for a SelectGlass decision with their exact solver EVs, best first.
///
/// Use this to compare the solver's pick against another policy's pick (for example the actor's)
/// without re-solving: every legal option is listed with the same value function. Each
/// candidate also carries `bust` and `win_now` (idea Z4 in `docs/IDEAS_PUKEY_STRATEGY_V3.md`).
pub fn pick_candidates(
    cfg: &TurnConfig,
    shelf: [Glass; 3],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
    mode: PickMode,
) -> Result<Vec<PickCandidate>, String> {
    pick_candidates_dedup(cfg, shelf, revealed, value, opts, init, mode, true)
}

/// [`pick_candidates`] with explicit control of the exchangeable-slot dedup (speed edit S3).
/// `dedup = false` evaluates every legal slot set independently (needed by the T1 gate, which
/// reads the first candidate's slot at exact-EV ties).
pub fn pick_candidates_dedup(
    cfg: &TurnConfig,
    shelf: [Glass; 3],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
    mode: PickMode,
    dedup: bool,
) -> Result<Vec<PickCandidate>, String> {
    let t0 = if pick_prof::on() { Some(std::time::Instant::now()) } else { None };
    let root = make_root(cfg, shelf, revealed, opts, init)?;
    if let Some(t0) = t0 { pick_prof::add(&pick_prof::ROOT_NS, t0); }
    pick_candidates_from_root(cfg, root, value, opts, mode, dedup)
}

/// [`pick_candidates`] from an already-built root state (shared by the shelf and worlds paths).
fn pick_candidates_from_root(
    cfg: &TurnConfig,
    root: TState,
    value: &dyn TurnValue,
    opts: &TurnOptions,
    mode: PickMode,
    dedup: bool,
) -> Result<Vec<PickCandidate>, String> {
    let mut solver = Solver::new(cfg, value, opts);
    if pick_prof::on() {
        let t0 = std::time::Instant::now();
        let r = solver.pick_options(&root, mode, dedup);
        pick_prof::add(&pick_prof::TOTAL_NS, t0);
        pick_prof::emit();
        r
    } else {
        solver.pick_options(&root, mode, dedup)
    }
}

/// [`pick_candidates`] with a caller-given belief over the shelf (general worlds), e.g. after a
/// `Heaven or Hell` override. See [`solve_turn_worlds`].
pub fn pick_candidates_worlds(
    cfg: &TurnConfig,
    worlds: &[World],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
    mode: PickMode,
) -> Result<Vec<PickCandidate>, String> {
    pick_candidates_worlds_dedup(cfg, worlds, revealed, value, opts, init, mode, true)
}

/// [`pick_candidates_worlds`] with explicit control of the exchangeable-slot dedup.
pub fn pick_candidates_worlds_dedup(
    cfg: &TurnConfig,
    worlds: &[World],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
    mode: PickMode,
    dedup: bool,
) -> Result<Vec<PickCandidate>, String> {
    let t0 = if pick_prof::on() { Some(std::time::Instant::now()) } else { None };
    let root = make_root_worlds(cfg, worlds, revealed, opts, init)?;
    if let Some(t0) = t0 { pick_prof::add(&pick_prof::ROOT_NS, t0); }
    pick_candidates_from_root(cfg, root, value, opts, mode, dedup)
}

/// Best glass pick(s) for a SelectGlass decision, without playing any more cards.
///
/// `mode` selects the pick rules: ordinary pick, Double-Fist (both picks at once when
/// `remaining >= 2`, or the best second pick when `first` is already taken), Bell of Confusion
/// or Pukey Kiss. Returns the chosen slot(s) in ascending order.
pub fn best_pick_slots(
    cfg: &TurnConfig,
    shelf: [Glass; 3],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
    mode: PickMode,
) -> Result<Vec<usize>, String> {
    Ok(pick_candidates(cfg, shelf, revealed, value, opts, init, mode)?
        .into_iter()
        .next()
        .map(|c| c.slots)
        .unwrap_or_default())
}

/// Every legal first action at a trick-phase state with its exact solver EV, best first. The
/// returned decision's `picks` are the solver's optimal follow-up picks for that first action.
///
/// Use this to compare the solver's first action against another policy's action (for example
/// the actor's) under the same value function.
pub fn root_candidates(
    cfg: &TurnConfig,
    shelf: [Glass; 3],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
) -> Result<Vec<(RootDecision, f64)>, String> {
    root_candidates_impl(cfg, shelf, revealed, value, opts, init, usize::MAX)
}

/// Same as [`root_candidates`], but stops with an error after expanding `max_expansions`
/// trick-phase states. Use this on states with large hands, where the exact trick tree can grow
/// without bound and exhaust memory.
pub fn root_candidates_limited(
    cfg: &TurnConfig,
    shelf: [Glass; 3],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
    max_expansions: usize,
) -> Result<Vec<(RootDecision, f64)>, String> {
    root_candidates_impl(cfg, shelf, revealed, value, opts, init, max_expansions)
}

/// [`root_candidates_limited`] with a caller-given belief over the shelf (general worlds), e.g.
/// after a `Heaven or Hell` override. See [`solve_turn_worlds`].
pub fn root_candidates_limited_worlds(
    cfg: &TurnConfig,
    worlds: &[World],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
    max_expansions: usize,
) -> Result<Vec<(RootDecision, f64)>, String> {
    let root = make_root_worlds(cfg, worlds, revealed, opts, init)?;
    root_candidates_from_root(cfg, root, value, opts, max_expansions)
}

/// One root candidate (a trick-phase first action) with its exact solver EV and its outcome
/// split along the candidate's optimal continuation line (idea Z4 in
/// `docs/IDEAS_PUKEY_STRATEGY_V3.md`).
#[derive(Clone, Debug, PartialEq)]
pub struct RootCandidate {
    /// The first action and the solver's optimal follow-up picks for it.
    pub decision: RootDecision,
    /// Exact solver EV in the caller's `TurnValue` units; the same value as the tuple returned by
    /// [`root_candidates`].
    pub ev: f64,
    /// Probability that the round is lost by a player bust on this turn along the candidate's
    /// optimal line (solo player bust, fatal or not; a double-bust draw/rematch is not counted).
    /// Exact solver outcome split, mean over the belief worlds, weighted like `ev`.
    pub bust: f64,
    /// Probability that the round is won on this turn along the candidate's optimal line. Same
    /// aggregation as `bust`.
    pub win_now: f64,
}

/// [`root_candidates`] with the `bust` / `win_now` outcome split of every candidate.
///
/// Costs more than [`root_candidates`]: the outcome split follows the optimal line below every
/// root candidate (memoized state values are reused; the outcome split itself is recomputed).
pub fn root_candidates_stats(
    cfg: &TurnConfig,
    shelf: [Glass; 3],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
) -> Result<Vec<RootCandidate>, String> {
    root_candidates_stats_impl(cfg, shelf, revealed, value, opts, init, usize::MAX)
}

/// [`root_candidates_limited`] with the `bust` / `win_now` outcome split of every candidate.
pub fn root_candidates_limited_stats(
    cfg: &TurnConfig,
    shelf: [Glass; 3],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
    max_expansions: usize,
) -> Result<Vec<RootCandidate>, String> {
    root_candidates_stats_impl(cfg, shelf, revealed, value, opts, init, max_expansions)
}

/// [`root_candidates_limited_worlds`] with the `bust` / `win_now` outcome split of every
/// candidate. See [`solve_turn_worlds`].
pub fn root_candidates_limited_worlds_stats(
    cfg: &TurnConfig,
    worlds: &[World],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
    max_expansions: usize,
) -> Result<Vec<RootCandidate>, String> {
    let root = make_root_worlds(cfg, worlds, revealed, opts, init)?;
    root_candidates_stats_from_root(cfg, root, value, opts, max_expansions)
}

fn root_candidates_stats_impl(
    cfg: &TurnConfig,
    shelf: [Glass; 3],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
    max_expansions: usize,
) -> Result<Vec<RootCandidate>, String> {
    let root = make_root(cfg, shelf, revealed, opts, init)?;
    root_candidates_stats_from_root(cfg, root, value, opts, max_expansions)
}

/// Shared body of the root-candidate stats entry points. Candidate order is the same as
/// [`root_candidates_from_root`] (EV, best first, stable).
fn root_candidates_stats_from_root(
    cfg: &TurnConfig,
    root: TState,
    value: &dyn TurnValue,
    opts: &TurnOptions,
    max_expansions: usize,
) -> Result<Vec<RootCandidate>, String> {
    let mut solver = Solver::new(cfg, value, opts).with_trick_limit(max_expansions);
    solver.eval_trick(&root);
    if solver.aborted {
        return Err(format!(
            "trick search stopped after {} expanded states (limit {max_expansions})",
            solver.trick_expansions
        ));
    }
    let mut cands = solver.trick_candidates(&root);
    if solver.aborted {
        return Err(format!(
            "trick search stopped after {} expanded states (limit {max_expansions})",
            solver.trick_expansions
        ));
    }
    cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = Vec::with_capacity(cands.len());
    for (a, e) in cands {
        let stats = solver.policy_stats_action(&root, &a);
        let sum = stats.win_now + stats.bust + stats.draw + stats.cont;
        let (bust, win_now) = if sum > 0.0 {
            (stats.bust / sum, stats.win_now / sum)
        } else {
            (0.0, 0.0)
        };
        let picks = picks_for_action(&mut solver, &root, &a);
        out.push(RootCandidate {
            decision: RootDecision {
                action: root_action_of(&a),
                picks,
            },
            ev: e,
            bust,
            win_now,
        });
    }
    Ok(out)
}

fn root_candidates_impl(
    cfg: &TurnConfig,
    shelf: [Glass; 3],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
    max_expansions: usize,
) -> Result<Vec<(RootDecision, f64)>, String> {
    let root = make_root(cfg, shelf, revealed, opts, init)?;
    root_candidates_from_root(cfg, root, value, opts, max_expansions)
}

/// Shared body of the root-candidate entry points: evaluate one already-built root state.
fn root_candidates_from_root(
    cfg: &TurnConfig,
    root: TState,
    value: &dyn TurnValue,
    opts: &TurnOptions,
    max_expansions: usize,
) -> Result<Vec<(RootDecision, f64)>, String> {
    let mut solver = Solver::new(cfg, value, opts).with_trick_limit(max_expansions);
    solver.eval_trick(&root);
    if solver.aborted {
        return Err(format!(
            "trick search stopped after {} expanded states (limit {max_expansions})",
            solver.trick_expansions
        ));
    }
    let mut cands = solver.trick_candidates(&root);
    if solver.aborted {
        return Err(format!(
            "trick search stopped after {} expanded states (limit {max_expansions})",
            solver.trick_expansions
        ));
    }
    cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    Ok(cands
        .into_iter()
        .map(|(a, e)| {
            let picks = picks_for_action(&mut solver, &root, &a);
            (
                RootDecision {
                    action: root_action_of(&a),
                    picks,
                },
                e,
            )
        })
        .collect())
}

fn make_root(
    cfg: &TurnConfig,
    mut shelf: [Glass; 3],
    revealed: [Option<Glass>; 3],
    opts: &TurnOptions,
    init: &SolverInit,
) -> Result<TState, String> {
    shelf.sort();
    let worlds = initial_worlds(shelf, revealed)?;
    let mut opened = init.opened & 0b111;
    for (i, r) in revealed.iter().enumerate() {
        if r.is_some() {
            opened |= 1 << i;
        }
    }
    Ok(TState {
        hand: cfg.hand,
        worlds,
        opened,
        intact: 0b111,
        mult: init.mult,
        p_alc: cfg.p_alc,
        p_max: cfg.p_max,
        f_alc: cfg.f_alc,
        coins: opts.coins.max(0),
        doping: init.doping,
        pending_checks: init.pending_checks,
        resets_done: 0,
    })
}

/// Root state from a caller-given belief (general worlds). See [`solve_turn_worlds`].
fn make_root_worlds(
    cfg: &TurnConfig,
    worlds: &[World],
    revealed: [Option<Glass>; 3],
    opts: &TurnOptions,
    init: &SolverInit,
) -> Result<TState, String> {
    let worlds = validate_worlds(worlds, revealed)?;
    let mut opened = init.opened & 0b111;
    for (i, r) in revealed.iter().enumerate() {
        if r.is_some() {
            opened |= 1 << i;
        }
    }
    Ok(TState {
        hand: cfg.hand,
        worlds,
        opened,
        intact: 0b111,
        mult: init.mult,
        p_alc: cfg.p_alc,
        p_max: cfg.p_max,
        f_alc: cfg.f_alc,
        coins: opts.coins.max(0),
        doping: init.doping,
        pending_checks: init.pending_checks,
        resets_done: 0,
    })
}

fn root_action_of(action: &BestAction) -> RootAction {
    match *action {
        BestAction::Proceed => RootAction::Proceed,
        BestAction::Check { slot } => RootAction::Check { slot },
        BestAction::CoolOff => RootAction::CoolOff,
        BestAction::DemonsBlessing { slot } => RootAction::DemonsBlessing { slot },
        BestAction::HeavenOrHell { slot, want_hell } => RootAction::HeavenOrHell { slot, want_hell },
        BestAction::DoubleFist => RootAction::DoubleFist,
        BestAction::Bell => RootAction::Bell,
        BestAction::Breakthrough { slot } => RootAction::Breakthrough { slot },
        BestAction::PukeyKiss => RootAction::PukeyKiss,
        BestAction::Doping => RootAction::Doping,
        BestAction::ResettingShot => RootAction::ResettingShot,
    }
}

/// Follow-up pick slots for the solver's chosen action (matches the internal pick evaluation,
/// i.e. computed on the post-card state for card actions that lead to a pick).
fn picks_for_action(solver: &mut Solver, state: &TState, action: &BestAction) -> Vec<usize> {
    match action {
        BestAction::Proceed => mask_slots(solver.best_pick_mask(state, PickOpts::pick1())),
        BestAction::DoubleFist => {
            let r = solver.effective_rank(state, T_DOUBLE_FIST).unwrap_or(0);
            let po = PickOpts {
                count: 2,
                bell_pct: 0,
                double_fist_pct: TRICKS[T_DOUBLE_FIST].proc_pct[r],
                pukey: false,
                pukey_keep: 0,
                skip_player: false,
            };
            let st = solver.play_card(state, T_DOUBLE_FIST);
            mask_slots(solver.best_pick_mask(&st, po))
        }
        BestAction::Bell => {
            let r = solver.effective_rank(state, T_BELL).unwrap_or(0);
            let po = PickOpts {
                count: 1,
                bell_pct: TRICKS[T_BELL].proc_pct[r],
                double_fist_pct: 0,
                pukey: false,
                pukey_keep: 0,
                skip_player: false,
            };
            let st = solver.play_card(state, T_BELL);
            mask_slots(solver.best_pick_mask(&st, po))
        }
        BestAction::PukeyKiss => {
            let r = solver.effective_rank(state, T_PUKEY_KISS).unwrap_or(0);
            let keep = TRICKS[T_PUKEY_KISS].secondary[r].clamp(0, 3) as u8;
            let po = PickOpts {
                count: 1,
                bell_pct: 0,
                double_fist_pct: 0,
                pukey: true,
                pukey_keep: keep,
                skip_player: false,
            };
            let st = solver.play_card(state, T_PUKEY_KISS);
            mask_slots(solver.best_pick_mask(&st, po))
        }
        _ => Vec::new(),
    }
}

fn solve_internal(
    cfg: &TurnConfig,
    shelf: [Glass; 3],
    revealed: [Option<Glass>; 3],
    value: &dyn TurnValue,
    opts: &TurnOptions,
    init: &SolverInit,
) -> Result<TurnResult, String> {
    let root = make_root(cfg, shelf, revealed, opts, init)?;
    solve_from_root(cfg, root, value, opts)
}

/// Shared body of the turn-solve entry points: evaluate one already-built root state.
fn solve_from_root(
    cfg: &TurnConfig,
    root: TState,
    value: &dyn TurnValue,
    opts: &TurnOptions,
) -> Result<TurnResult, String> {
    let mut solver = Solver::new(cfg, value, opts);
    let ev = solver.eval_trick(&root);

    // Ranked first actions (best action from the memo is moved to the front).
    let best_action = solver.trick_memo[&solver.tkey(&root)].1.clone();
    let picks = picks_for_action(&mut solver, &root, &best_action);
    let root_decision = RootDecision {
        action: root_action_of(&best_action),
        picks,
    };
    let mut cands = solver.trick_candidates(&root);
    cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    if let Some(pos) = cands.iter().position(|(a, _)| *a == best_action) {
        if pos > 0 {
            let item = cands.remove(pos);
            cands.insert(0, item);
        }
    }
    let actions: Vec<ActionOption> = cands
        .iter()
        .map(|(a, e)| solver.describe_action(&root, a, *e))
        .collect();

    // Outcome breakdown along the recommended line.
    let stats = solver.policy_stats_trick(&root);
    let mut outcomes = stats.outcomes();
    let sum = outcomes.win_now + outcomes.bust + outcomes.draw + outcomes.cont;
    if sum > 0.0 {
        outcomes.win_now /= sum;
        outcomes.overkill /= sum;
        outcomes.bust /= sum;
        outcomes.draw /= sum;
        outcomes.cont /= sum;
    }

    // Plan tree (bounded node count; statistics above are always exact).
    let mut budget = 250usize;
    let plan = solver.build_trace(&root, 1.0, &mut budget);

    Ok(TurnResult { ev, outcomes, actions, plan, root: root_decision })
}

#[cfg(test)]
mod reset_tests {
    use super::*;

    struct ConstValue(f64);
    impl TurnValue for ConstValue {
        fn value(&self, outcome: LeafOutcome, _leaf: &LeafState) -> f64 {
            match outcome {
                LeafOutcome::WinNow { .. } => 1.0,
                LeafOutcome::Bust => 0.0,
                LeafOutcome::Continue | LeafOutcome::Draw => self.0,
            }
        }
    }

    /// Resetting Shot includes itself in the re-roll pool (like the simulator) and the
    /// re-rolled card can be played again, bounded by `MAX_RESET_CHAIN`.
    #[test]
    fn resetting_shot_rolls_itself_and_bounds_the_chain() {
        let mut hand = [0u32; NUM_TRICKS];
        hand[T_CHECK] = 2;
        hand[T_RESETTING_SHOT] = 1;
        let cfg = TurnConfig {
            p_alc: 10,
            p_max: 40,
            f_alc: 0,
            f_max: 200,
            rules: RuleSet::default(),
            hand,
            ranks: [0; NUM_TRICKS],
            hand_offset: 0,
            unlocked: Vec::new(),
        };
        let shelf = [
            Glass::from_key("water").unwrap(),
            Glass::from_key("water").unwrap(),
            Glass::from_key("water").unwrap(),
        ];
        let mut opts = TurnOptions::full();
        opts.reset_pool = vec![T_CHECK, T_DOUBLE_FIST, T_COOL_OFF, T_RESETTING_SHOT];
        let value = ConstValue(0.5);
        let root = make_root(&cfg, shelf, [None, None, None], &opts, &SolverInit::default())
            .expect("root");
        let mut solver = Solver::new(&cfg, &value, &opts);

        // Chain bound: Resetting Shot is usable at depth 0 and 1, not at MAX_RESET_CHAIN.
        assert!(solver.usable_actions(&root).contains(&BestAction::ResettingShot));
        let mut s1 = root.clone();
        s1.resets_done = 1;
        assert!(solver.usable_actions(&s1).contains(&BestAction::ResettingShot));
        let mut s2 = root.clone();
        s2.resets_done = MAX_RESET_CHAIN;
        assert!(!solver.usable_actions(&s2).contains(&BestAction::ResettingShot));

        // First roll: 2 cards uniform over the 4-card pool; the pool contains Resetting Shot.
        let branches = solver.action_branches(&root, &BestAction::ResettingShot);
        let total: f64 = branches.iter().map(|b| b.prob).sum();
        assert!((total - 1.0).abs() < 1e-12, "prob sum {total}");
        let mut rs_mass = 0.0;
        let mut expect = 0.0;
        for b in &branches {
            let Step::Trick(st) = &b.step else {
                panic!("reset branch must lead to a trick state");
            };
            assert_eq!(st.resets_done, 1);
            assert_eq!(st.hand.iter().sum::<u32>(), 2);
            assert_eq!(st.hand[T_RESETTING_SHOT] > 0, st.hand[T_RESETTING_SHOT] > 0);
            if st.hand[T_RESETTING_SHOT] > 0 {
                rs_mass += b.prob;
            }
            expect += b.prob * st.hand[T_RESETTING_SHOT] as f64;
        }
        // P(at least one Resetting Shot in the 2-card roll over 4 types) = 1 - (3/4)^2.
        assert!((rs_mass - 0.4375).abs() < 1e-12, "rs_mass {rs_mass}");
        // E[Resetting Shots] = 2 * (1/4).
        assert!((expect - 0.5).abs() < 1e-12, "expect {expect}");

        // The chain terminates: a re-rolled Resetting Shot is played again at most
        // MAX_RESET_CHAIN times, then the hand is played without it.
        let ev = solver.eval_trick(&root);
        assert!(ev.is_finite());
        assert!(solver.trick_expansions < 500, "expansions {}", solver.trick_expansions);
    }
}
/// Coarse pick-solver timers behind `REFLUX_PICK_PROF=1` (default off).
pub mod pick_prof {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::OnceLock;
    use std::time::Instant;

    pub static ON: OnceLock<bool> = OnceLock::new();
    pub static N: AtomicU64 = AtomicU64::new(0);
    pub static TOTAL_NS: AtomicU64 = AtomicU64::new(0);
    pub static CHEER_NS: AtomicU64 = AtomicU64::new(0);
    pub static EVALTERM_NS: AtomicU64 = AtomicU64::new(0);
    pub static CONTLEAF_NS: AtomicU64 = AtomicU64::new(0);
    pub static BESTDISC_NS: AtomicU64 = AtomicU64::new(0);
    pub static ROOT_NS: AtomicU64 = AtomicU64::new(0);
    pub static CHEER_N: AtomicU64 = AtomicU64::new(0);
    pub static EVALTERM_N: AtomicU64 = AtomicU64::new(0);
    pub static CONTLEAF_N: AtomicU64 = AtomicU64::new(0);
    pub static BESTDISC_N: AtomicU64 = AtomicU64::new(0);

    #[inline]
    pub fn on() -> bool {
        *ON.get_or_init(|| std::env::var_os("REFLUX_PICK_PROF").is_some())
    }
    #[inline]
    pub fn add(ns: &AtomicU64, t: Instant) {
        ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
    pub fn emit() {
        let n = N.fetch_add(1, Relaxed) + 1;
        if n % 512 == 0 || n == 1 {
            eprintln!(
                "PICKPROF n={} total={} cheer={}/{} eval={}/{} cont={}/{} disc={}/{} root={}",
                n,
                TOTAL_NS.load(Relaxed),
                CHEER_NS.load(Relaxed), CHEER_N.load(Relaxed),
                EVALTERM_NS.load(Relaxed), EVALTERM_N.load(Relaxed),
                CONTLEAF_NS.load(Relaxed), CONTLEAF_N.load(Relaxed),
                BESTDISC_NS.load(Relaxed), BESTDISC_N.load(Relaxed),
                ROOT_NS.load(Relaxed),
            );
        }
    }
}


