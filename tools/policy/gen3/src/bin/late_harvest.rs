//! late_harvest: harvest late-game class states and label them with the cheap local labeler
//! (`docs/IDEAS_PUKEY_STRATEGY_V3.md`, "Late-game teacher path: single-bust and one-life
//! labels").
//!
//! For each seed the episode is played on the vendored fast simulator with either the current
//! default hybrid (`--play default`: `reflux` = `reflux-pick`, exact pick solver + T1 gate) or
//! the base actor (`--play actor`: greedy pukey v9, same as `pukey-policy`). At every decision
//! with >= 2 legal actions in `SelectGlass` / `TrickPhase` the state is tagged:
//!   3 = one_life_early: R1-18, lp == 0, max_lp <= 1
//!   1 = single_bust_early: R5-11, lp <= 1, and (p+6 >= pmax or f+15 >= fmax or Bell in hand or
//!       turn_in_round >= 4)
//!   2 = single_bust_late: R27-99, lp >= 2, and (p+6 >= pmax or f+15 >= fmax or Bell in hand or
//!       turn_in_round >= 10)
//! Priority when rules overlap: 3, then 1, then 2. Every class decision is recorded and labeled;
//! non-class decisions are kept as normal (actor-only) rows at hash rate `--normal-mod` (0 = off).
//!
//! Labels (cheapest exact method first, spec Step 2):
//! - `SelectGlass` rows: local exact turn solver (`pick_candidates_*`, plain `W` leaf, same
//!   `CampaignTurnValue` as the default's pick solver, `dedup=false`): every legal pick gets
//!   `U = (ev - bust_value) / span` (round-win probability units); teacher = highest-U pick.
//!   If the exact solver cannot model the state (e.g. overridden Heaven-or-Hell states are
//!   actor-only in the default), the `t+1` slot gate is the fallback.
//! - `TrickPhase` rows: `t+1` gate (`T1Gate::compare_trick_actions`, `--t1-k` CRN pairs vs the
//!   actor action): candidates are the actor action, `EndTrickPhase` (if legal and different),
//!   then the actor's top legal actions by pi_0 up to `--cand-k`; `U(actor) = 0`,
//!   `U(alt) = diff / 25.0` (W_CLEAR = 25: pukey-normalized utility scale); teacher = argmax U
//!   when it is > 0, else the actor action.
//! - `act.u8` = teacher action; `w.f32` = 1.0 when teacher == actor greedy action, else
//!   `--override-weight` (2.0). `soft_n.u8` / `soft_idx.u8` / `soft_u.f16` hold up to 3
//!   candidates sorted by U descending. Normal rows: `act` = actor greedy, `w` = 1, `soft_n` = 0.
//! - Sidecars: `class.u8` (0 normal, 1/2/3 tag), `max_lp.u8`. `meta.txt` adds class counts,
//!   teacher, `teacher_gate`, label timing and per-state costs.
//!
//! Usage: late_harvest --seeds 700000:230 --out tools/policy/data/late_teacher_v1/700000-230-default \
//!            --jobs 16 --play default [--model PATH] [--cand-k 3] [--t1-k 4]
//!            [--override-weight 2.0] [--normal-mod 16] [--max-labels 0]

use pukey_engine::cpu_infer::CpuNet;
use pukey_engine::select_greedy_action;
use pukey_sim::action::CardKind;
use pukey_sim::state::TRICK_BELL_OF_CONFUSION;
use pukey_sim::{Action, ChallengeState, GameData, Phase, NUM_ACTIONS, OBS_DIM};
use reflux_solver::campaign::make_agent;
use reflux_solver::campaign::reflux::{build_turn_input, CampaignTurnValue};
use reflux_solver::campaign::rollout_gate::T1Gate;
use reflux_solver::solver::{self, PickMode};
use reflux_solver::value::ContinuationCache;
use reflux_solver::value_model::ValueNet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

const GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
const SOFT_K: usize = 3;
/// W_CLEAR in pukey's critic utility (T1Gate); diff / W_CLEAR keeps U in round-win-prob units.
const W_CLEAR: f64 = 25.0;

#[derive(Clone)]
struct Cfg {
    override_weight: f32,
    cand_k: usize,
    /// CRN pairs for the pick-row fallback slot compare (`SelectGlass` rows where the exact
    /// pick solver returns None).
    t1_k: u32,
    /// CRN pairs for `TrickPhase` class row labels (second pass: 16).
    trick_k: u32,
    /// Minimum U margin of the argmax trick action over the second best (second pass: 0.02).
    /// `TrickPhase` class rows below this margin are dropped from the label set.
    trick_margin: f64,
    normal_mod: u64,
    max_labels: usize,
    max_per_class: usize,
    play_actor: bool,
    model: String,
}

struct EpRec {
    seed: u64,
    obs: Vec<u16>,
    masks: Vec<u64>,
    acts: Vec<u8>,
    weights: Vec<f32>,
    rounds: Vec<u8>,
    lps: Vec<u8>,
    busts: Vec<u8>,
    phases: Vec<u8>,
    soft_n: Vec<u8>,
    soft_idx: Vec<u8>,
    soft_u: Vec<u16>,
    classes: Vec<u8>,
    max_lps: Vec<u8>,
    overrides: u64,
    labeled: u64,
    label_pick: u64,
    label_trick: u64,
    label_pick_nanos: u128,
    label_trick_nanos: u128,
    unlabeled_class: u64,
    dropped_trick: [u64; 4],
    class_seen: [u64; 4],
    clears: bool,
    zero_death: bool,
}

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(GAMMA);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x007f_ffff;
    if exp == 0xff {
        let m = if mant != 0 { 0x0200 | ((mant >> 13) as u16) } else { 0 };
        return sign | 0x7c00 | m;
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rounded = (m + half - 1 + ((m >> shift) & 1)) >> shift;
        return sign | rounded as u16;
    }
    let m = mant >> 13;
    let rem = mant & 0x1fff;
    let mut h = ((e as u16) << 10) | (m as u16);
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        h += 1;
    }
    sign | h
}

fn phase_code(st: &ChallengeState) -> u8 {
    match st.phase {
        Phase::SelectGlass => 0,
        Phase::TrickPhase => 1,
        Phase::DiscardExcess => 2,
        Phase::FamRuleSuggest => 3,
        Phase::SoulShop | Phase::BoardReroll => 4,
        Phase::Terminal { .. } => 5,
    }
}

fn bell_in_hand(st: &ChallengeState) -> bool {
    st.hand.iter().any(|c| {
        !c.sealed && c.kind == CardKind::Active(TRICK_BELL_OF_CONFUSION as u8)
    })
}

/// Late-game class tag of a decision state. 0 = normal. Priority 3 > 1 > 2 when rules overlap.
fn class_tag(st: &ChallengeState) -> u8 {
    if !matches!(st.phase, Phase::SelectGlass | Phase::TrickPhase) {
        return 0;
    }
    let near = st.player_alcohol + 6 >= st.player_alcohol_max
        || st.fam_alcohol + 15 >= st.fam_alcohol_max;
    let bell = bell_in_hand(st);
    let r = st.round;
    if (1..=18).contains(&r) && st.lp == 0 && st.max_lp <= 1 {
        return 3;
    }
    if (5..=11).contains(&r) && st.lp <= 1 && (near || bell || st.turn_in_round >= 4) {
        return 1;
    }
    if (27..=99).contains(&r) && st.lp >= 2 && (near || bell || st.turn_in_round >= 10) {
        return 2;
    }
    0
}

/// Sort scored candidates by U descending; ties keep the explicit tie-order (actor first if
/// present, then lower action id).
fn sort_scored(scored: &mut Vec<(usize, f64)>, actor_idx: usize) {
    scored.sort_by(|x, y| {
        y.1.partial_cmp(&x.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                let xa = x.0 == actor_idx;
                let ya = y.0 == actor_idx;
                if xa != ya {
                    if xa { std::cmp::Ordering::Less } else { std::cmp::Ordering::Greater }
                } else {
                    x.0.cmp(&y.0)
                }
            })
    });
}

/// Local exact pick-solver label: `U = (ev - bust_value) / span` for every legal pick action
/// (candidates deduplicated per action; for Double-Fist pairs the first slot is the action),
/// teacher = highest-U pick (actor on an exact tie).
fn pick_label(
    data: &GameData,
    st: &ChallengeState,
    mask: &[bool; NUM_ACTIONS],
    actor_idx: usize,
    value_net: &ValueNet,
    cont: &ContinuationCache,
    cand_k: usize,
) -> Option<(usize, Vec<(usize, f64)>)> {
    let input = build_turn_input(data, st)?;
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
    let value = CampaignTurnValue::new(data, st, value_net, cont);
    let span = value.span();
    let bust = value.bust_value();
    let cands = match input.worlds.as_deref() {
        Some(worlds) => solver::pick_candidates_worlds_dedup(
            &input.cfg,
            worlds,
            input.revealed,
            &value,
            &input.opts,
            &input.init,
            mode,
            false,
        ),
        None => solver::pick_candidates_dedup(
            &input.cfg,
            input.shelf,
            input.revealed,
            &value,
            &input.opts,
            &input.init,
            mode,
            false,
        ),
    }
    .ok()?;
    let mut scored: Vec<(usize, f64)> = Vec::new();
    for c in &cands {
        let s = match c.slots.first() {
            Some(&s) if s < 3 => s,
            _ => continue,
        };
        let a = Action::SelectGlass(s).to_index();
        if a >= NUM_ACTIONS || !mask[a] {
            continue;
        }
        let u = ((c.ev - bust) / span).clamp(0.0, 1.0);
        match scored.iter_mut().find(|x| x.0 == a) {
            Some(e) => {
                if u > e.1 {
                    e.1 = u;
                }
            }
            None => scored.push((a, u)),
        }
    }
    if scored.is_empty() {
        return None;
    }
    sort_scored(&mut scored, actor_idx);
    scored.truncate(cand_k.clamp(1, SOFT_K));
    let mut teacher = scored[0].0;
    if let Some(actor_u) = scored.iter().find(|x| x.0 == actor_idx).map(|x| x.1) {
        if (scored[0].1 - actor_u).abs() <= 1e-12 {
            teacher = actor_idx;
        }
    }
    Some((teacher, scored))
}

/// Fallback for SelectGlass rows the exact solver cannot model: `t+1` slot gate vs the actor.
fn t1_slot_label(
    t1: &mut T1Gate,
    data: &GameData,
    st: &ChallengeState,
    mask: &[bool; NUM_ACTIONS],
    actor_idx: usize,
    cfg: &Cfg,
    seed: u64,
) -> Option<(usize, Vec<(usize, f64)>)> {
    let actor_slot = match Action::from_index(actor_idx) {
        Some(Action::SelectGlass(s)) if s < 3 && mask[actor_idx] => s,
        _ => return None,
    };
    let mut scored: Vec<(usize, f64)> = vec![(actor_idx, 0.0)];
    for s in 0..3 {
        if s == actor_slot {
            continue;
        }
        let a = Action::SelectGlass(s).to_index();
        if a >= NUM_ACTIONS || !mask[a] {
            continue;
        }
        if let Some(diff) = t1.compare_slots(data, st, s, actor_slot, cfg.t1_k, seed) {
            scored.push((a, diff / W_CLEAR));
        }
    }
    if scored.len() <= 1 {
        return None;
    }
    sort_scored(&mut scored, actor_idx);
    scored.truncate(cfg.cand_k.clamp(1, SOFT_K));
    let teacher = if scored[0].1 > 0.0 { scored[0].0 } else { actor_idx };
    Some((teacher, scored))
}

/// `t+1` gate label for a `TrickPhase` card-play state.
fn t1_trick_label(
    t1: &mut T1Gate,
    data: &GameData,
    st: &ChallengeState,
    mask: &[bool; NUM_ACTIONS],
    actor_idx: usize,
    lp: &[f32; NUM_ACTIONS],
    cfg: &Cfg,
    seed: u64,
) -> Option<(usize, Vec<(usize, f64)>)> {
    if actor_idx >= NUM_ACTIONS || !mask[actor_idx] {
        return None;
    }
    let cand_k = cfg.cand_k.clamp(1, SOFT_K);
    let mut cands: Vec<usize> = vec![actor_idx];
    let end = Action::EndTrickPhase.to_index();
    if end != actor_idx && end < NUM_ACTIONS && mask[end] && cands.len() < cand_k {
        cands.push(end);
    }
    let mut legal: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
    legal.sort_by(|&x, &y| {
        lp[y]
            .partial_cmp(&lp[x])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(x.cmp(&y))
    });
    for a in legal {
        if cands.len() >= cand_k {
            break;
        }
        if !cands.contains(&a) {
            cands.push(a);
        }
    }
    let mut scored: Vec<(usize, f64)> = vec![(actor_idx, 0.0)];
    for &a in cands.iter().skip(1) {
        if let Some(diff) = t1.compare_trick_actions(data, st, a, actor_idx, cfg.trick_k, seed) {
            scored.push((a, diff / W_CLEAR));
        }
    }
    if scored.len() <= 1 {
        return None;
    }
    sort_scored(&mut scored, actor_idx);
    scored.truncate(cand_k);
    let teacher = if scored[0].1 > 0.0 { scored[0].0 } else { actor_idx };
    Some((teacher, scored))
}

struct Caps {
    global: AtomicUsize,
    per_class: [AtomicUsize; 4],
}

fn take_slot(counter: &AtomicUsize, limit: usize) -> bool {
    if limit == 0 {
        return true;
    }
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        if cur >= limit {
            return false;
        }
        match counter.compare_exchange_weak(cur, cur + 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(c) => cur = c,
        }
    }
}

struct RowIn<'a> {
    st: &'a ChallengeState,
    mask: &'a [bool; NUM_ACTIONS],
    obs: &'a [f32; OBS_DIM],
    lp: &'a [f32; NUM_ACTIONS],
    bits: u64,
    actor_idx: usize,
    tag: u8,
    h: u64,
}

fn push_row(rec: &mut EpRec, st: &ChallengeState, bits: u64, act: usize, w: f32) -> usize {
    let row = rec.acts.len();
    rec.masks.push(bits);
    rec.acts.push(act as u8);
    rec.weights.push(w);
    rec.rounds.push(st.round.min(255) as u8);
    rec.lps.push(st.lp.clamp(0, 255) as u8);
    rec.busts.push(st.total_busts.min(255) as u8);
    rec.phases.push(phase_code(st));
    rec.classes.push(0);
    rec.max_lps.push(st.max_lp.clamp(0, 255) as u8);
    row
}

#[allow(clippy::too_many_arguments)]
fn record_decision(
    rec: &mut EpRec,
    data: &GameData,
    row: &RowIn<'_>,
    cfg: &Cfg,
    t1: &mut T1Gate,
    value_net: &ValueNet,
    cont: &ContinuationCache,
    cap: &Caps,
) {
    let mut o16 = [0u16; OBS_DIM];
    for i in 0..OBS_DIM {
        o16[i] = f32_to_f16(row.obs[i]);
    }
    if row.tag == 0 {
        // Normal row: actor-only, weight 1, soft_n = 0.
        let r = push_row(rec, row.st, row.bits, row.actor_idx, 1.0);
        rec.obs.extend_from_slice(&o16);
        rec.soft_n.push(0);
        rec.soft_idx.extend_from_slice(&[255u8; SOFT_K]);
        rec.soft_u.extend_from_slice(&[0u16; SOFT_K]);
        debug_assert_eq!(r + 1, rec.acts.len());
        return;
    }
    let is_pick = matches!(row.st.phase, Phase::SelectGlass);
    let t0 = Instant::now();
    let label = if is_pick {
        // SelectGlass rows unchanged: local exact pick solver, then T1 slot fallback.
        pick_label(data, row.st, row.mask, row.actor_idx, value_net, cont, cfg.cand_k)
            .or_else(|| t1_slot_label(t1, data, row.st, row.mask, row.actor_idx, cfg, row.h))
    } else {
        // TrickPhase rows: K=16 gate, keep only when the argmax U margin over the second
        // best is at least trick_margin; drop the rest from the label set.
        match t1_trick_label(t1, data, row.st, row.mask, row.actor_idx, row.lp, cfg, row.h) {
            Some((teacher, scored))
                if scored.len() >= 2
                    && scored[0].1 - scored[1].1 >= cfg.trick_margin =>
            {
                Some((teacher, scored))
            }
            _ => None,
        }
    };
    let dt = t0.elapsed().as_nanos() as u64;
    if is_pick {
        rec.label_pick += 1;
        rec.label_pick_nanos += dt as u128;
    } else {
        rec.label_trick += 1;
        rec.label_trick_nanos += dt as u128;
    }
    if !is_pick && label.is_none() {
        rec.dropped_trick[row.tag as usize] += 1;
        return;
    }
    if label.is_none() && std::env::var_os("LATE_DEBUG").is_some() {
        let bt = build_turn_input(data, row.st).is_some();
        let n_legal = row.mask.iter().filter(|&&b| b).count();
        eprintln!(
            "UNLAB seed={} phase={:?} r={} turn={} lp={} max_lp={} dfs={} first={:?} bell={} kiss={} legal={} build_turn_input={} actor={} lps_only_glass={}",
            rec.seed, row.st.phase, row.st.round, row.st.turn_in_round, row.st.lp, row.st.max_lp,
            row.st.double_fist_remaining, row.st.first_player_pick, row.st.bell_of_confusion_active,
            row.st.pukey_kiss_active, n_legal, bt, row.actor_idx,
            (0..NUM_ACTIONS).filter(|&a| row.mask[a]).all(|a| matches!(Action::from_index(a), Some(Action::SelectGlass(s)) if s < 3))
        );
    }
    // Class row: piloted cap check (global and per-class).
    if !take_slot(&cap.global, cfg.max_labels) {
        return;
    }
    if !take_slot(&cap.per_class[row.tag as usize], cfg.max_per_class) {
        return;
    }
    let (act, w, soft_n, idx, uu) = match &label {
        Some((teacher, scored)) => {
            let teacher = *teacher;
            let w = if teacher == row.actor_idx { 1.0 } else { cfg.override_weight };
            let mut idx = [255u8; SOFT_K];
            let mut uu = [0u16; SOFT_K];
            for (j, &(a, val)) in scored.iter().take(SOFT_K).enumerate() {
                idx[j] = a as u8;
                uu[j] = f32_to_f16(val as f32);
            }
            (teacher, w, scored.len().min(SOFT_K) as u8, idx, uu)
        }
        None => {
            rec.unlabeled_class += 1;
            (row.actor_idx, 1.0, 0u8, [255u8; SOFT_K], [0u16; SOFT_K])
        }
    };
    if act != row.actor_idx {
        rec.overrides += 1;
    }
    if soft_n > 0 {
        rec.labeled += 1;
    }
    let r = push_row(rec, row.st, row.bits, act, w);
    rec.obs.extend_from_slice(&o16);
    rec.classes[r] = row.tag;
    rec.soft_n.push(soft_n);
    rec.soft_idx.extend_from_slice(&idx);
    rec.soft_u.extend_from_slice(&uu);
}

fn harvest_seed(
    data: &GameData,
    seed: u64,
    cfg: &Cfg,
    net: &Arc<CpuNet>,
    t1: &mut T1Gate,
    value_net: &ValueNet,
    cont: &ContinuationCache,
    cap: &Caps,
) -> Result<EpRec, String> {
    let mut policy = if cfg.play_actor {
        None
    } else {
        Some(make_agent("reflux", Some(Path::new(&cfg.model)))?)
    };
    let mut st = ChallengeState::new(data, seed);
    let mut mask = [false; NUM_ACTIONS];
    let mut obs = [0.0f32; OBS_DIM];
    let mut lp = [0.0f32; NUM_ACTIONS];
    let mut rec = EpRec {
        seed,
        obs: Vec::new(),
        masks: Vec::new(),
        acts: Vec::new(),
        weights: Vec::new(),
        rounds: Vec::new(),
        lps: Vec::new(),
        busts: Vec::new(),
        phases: Vec::new(),
        soft_n: Vec::new(),
        soft_idx: Vec::new(),
        soft_u: Vec::new(),
        classes: Vec::new(),
        max_lps: Vec::new(),
        overrides: 0,
        labeled: 0,
        label_pick: 0,
        label_trick: 0,
        label_pick_nanos: 0,
        label_trick_nanos: 0,
        unlabeled_class: 0,
        dropped_trick: [0; 4],
        class_seen: [0; 4],
        clears: false,
        zero_death: false,
    };
    let mut decisions: u64 = 0;
    while !st.is_terminal() {
        st.legal_action_mask(data, &mut mask);
        let mut legal_cnt = 0usize;
        let mut single = 0usize;
        let mut bits = 0u64;
        for (a, &ok) in mask.iter().enumerate() {
            if ok {
                single = a;
                bits |= 1u64 << a;
                legal_cnt += 1;
            }
        }
        if legal_cnt <= 1 {
            st.step(data, single);
            continue;
        }
        let di = decisions;
        decisions += 1;
        let tag = class_tag(&st);
        if tag > 0 {
            rec.class_seen[tag as usize] += 1;
        }
        let h = splitmix64(seed ^ di.wrapping_mul(GAMMA));
        let is_normal = tag == 0 && cfg.normal_mod > 0 && h % cfg.normal_mod == 0;
        let action;
        if cfg.play_actor {
            st.write_obs(data, &mut obs);
            net.infer_actor_one_tls(&obs, &mask, &mut lp);
            let a = select_greedy_action(&lp, &mask);
            let actor_idx = if a < NUM_ACTIONS && mask[a] { a } else { single };
            if tag > 0 || is_normal {
                let row = RowIn { st: &st, mask: &mask, obs: &obs, lp: &lp, bits, actor_idx, tag, h };
                record_decision(&mut rec, data, &row, cfg, t1, value_net, cont, cap);
            }
            action = actor_idx;
        } else {
            let t = policy.as_mut().unwrap().act(data, &st);
            if t >= NUM_ACTIONS || !mask[t] {
                return Err(format!(
                    "policy returned illegal action {t} (seed {seed}, round {}, phase {:?})",
                    st.round, st.phase
                ));
            }
            if tag > 0 || is_normal {
                st.write_obs(data, &mut obs);
                net.infer_actor_one_tls(&obs, &mask, &mut lp);
                let a = select_greedy_action(&lp, &mask);
                let actor_idx = if a < NUM_ACTIONS && mask[a] { a } else { single };
                let row = RowIn { st: &st, mask: &mask, obs: &obs, lp: &lp, bits, actor_idx, tag, h };
                record_decision(&mut rec, data, &row, cfg, t1, value_net, cont, cap);
            }
            action = t;
        }
        st.step(data, action);
    }
    rec.clears = matches!(st.phase, Phase::Terminal { cleared: true });
    rec.zero_death = rec.clears && st.total_busts == 0;
    Ok(rec)
}

fn write_u16_le(w: &mut BufWriter<File>, v: u16) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut seeds_s = String::from("700000:8");
    let mut out = String::from("tools/policy/data/late_teacher_v1/pilot");
    let mut jobs: usize = 8;
    let mut override_weight: f32 = 2.0;
    let mut cand_k: usize = 3;
    let mut t1_k: u32 = 4;
    let mut trick_k: u32 = 16;
    let mut trick_margin: f64 = 0.02;
    let mut normal_mod: u64 = 0;
    let mut max_labels: usize = 0;
    let mut max_per_class: usize = 0;
    let mut play = String::from("default");
    let mut model = String::from("reference/pukey-ai/release-v9/model.pukey");
    let mut i = 0;
    while i < args.len() {
        let need = |i: usize| -> String {
            args.get(i + 1)
                .cloned()
                .unwrap_or_else(|| panic!("missing value for {}", args[i]))
        };
        match args[i].as_str() {
            "--seeds" => { seeds_s = need(i); i += 2; }
            "--out" => { out = need(i); i += 2; }
            "--jobs" => { jobs = need(i).parse().expect("--jobs number"); i += 2; }
            "--override-weight" => { override_weight = need(i).parse().expect("--override-weight number"); i += 2; }
            "--cand-k" => { cand_k = need(i).parse().expect("--cand-k number"); i += 2; }
            "--t1-k" => { t1_k = need(i).parse().expect("--t1-k number"); i += 2; }
            "--trick-k" => { trick_k = need(i).parse().expect("--trick-k number"); i += 2; }
            "--trick-margin" => { trick_margin = need(i).parse().expect("--trick-margin number"); i += 2; }
            "--normal-mod" => { normal_mod = need(i).parse().expect("--normal-mod number"); i += 2; }
            "--max-labels" => { max_labels = need(i).parse().expect("--max-labels number"); i += 2; }
            "--max-per-class" => { max_per_class = need(i).parse().expect("--max-per-class number"); i += 2; }
            "--play" => { play = need(i); i += 2; }
            "--model" => { model = need(i); i += 2; }
            "-h" | "--help" => {
                println!(
                    "late_harvest --seeds START:COUNT --out DIR --jobs N --play default|actor \
                     [--model PATH] [--override-weight 2.0] [--cand-k 3] [--t1-k 4] \
                     [--trick-k 16] [--trick-margin 0.02] \
                     [--normal-mod 0] [--max-labels 0] [--max-per-class 0]"
                );
                return;
            }
            other => {
                eprintln!("unknown argument '{other}'");
                std::process::exit(2);
            }
        }
    }
    let (start, count) = match seeds_s.split_once(':') {
        Some((a, b)) => (
            a.parse::<u64>().expect("seed start"),
            b.parse::<usize>().expect("seed count"),
        ),
        None => (seeds_s.parse::<u64>().expect("seed start"), 1usize),
    };
    if count == 0 || t1_k == 0 || trick_k == 0 {
        eprintln!("bad --seeds, --t1-k or --trick-k");
        std::process::exit(2);
    }
    let cand_k = cand_k.clamp(1, SOFT_K);
    let jobs = jobs.clamp(1, count);
    let play_actor = match play.as_str() {
        "default" | "actor" => play == "actor",
        other => {
            eprintln!("unknown --play '{other}' (expected default or actor)");
            std::process::exit(2);
        }
    };
    let cfg = Cfg {
        override_weight,
        cand_k,
        t1_k,
        trick_k,
        trick_margin,
        normal_mod,
        max_labels,
        max_per_class,
        play_actor,
        model: model.clone(),
    };
    let t0 = Instant::now();
    let data = GameData::load_embedded().expect("embedded game data is valid");
    let net = Arc::new(
        CpuNet::load_pukey(Path::new(&model))
            .unwrap_or_else(|e| panic!("cannot load actor model '{model}': {e}")),
    );
    let cap = Caps {
        global: AtomicUsize::new(0),
        per_class: [
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        ],
    };

    let per_thread: Vec<Result<Vec<EpRec>, String>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..jobs)
            .map(|tid| {
                let data = &data;
                let net = &net;
                let cfg = &cfg;
                let cap = &cap;
                s.spawn(move || -> Result<Vec<EpRec>, String> {
                    let value_net = ValueNet::load_default()?;
                    let cont = ContinuationCache::new();
                    let mut t1 = T1Gate::new(net.clone(), None);
                    let mut v = Vec::new();
                    let mut k = tid;
                    while k < count {
                        v.push(harvest_seed(
                            data,
                            start + k as u64,
                            cfg,
                            net,
                            &mut t1,
                            &value_net,
                            &cont,
                            cap,
                        )?);
                        k += jobs;
                    }
                    Ok(v)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("worker thread panicked".to_string())))
            .collect()
    });
    let mut recs: Vec<EpRec> = Vec::with_capacity(count);
    for r in per_thread {
        match r {
            Ok(v) => recs.extend(v),
            Err(e) => {
                eprintln!("FAILED: {e}");
                std::process::exit(1);
            }
        }
    }
    recs.sort_by_key(|r| r.seed);
    let seconds = t0.elapsed().as_secs_f64();

    let out_dir = PathBuf::from(&out);
    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("cannot create {}: {e}", out_dir.display());
        std::process::exit(1);
    }
    let n: usize = recs.iter().map(|r| r.acts.len()).sum();
    let overrides: u64 = recs.iter().map(|r| r.overrides).sum();
    let labeled: u64 = recs.iter().map(|r| r.labeled).sum();
    let label_pick: u64 = recs.iter().map(|r| r.label_pick).sum();
    let label_trick: u64 = recs.iter().map(|r| r.label_trick).sum();
    let pick_nanos: u128 = recs.iter().map(|r| r.label_pick_nanos).sum();
    let trick_nanos: u128 = recs.iter().map(|r| r.label_trick_nanos).sum();
    let unlabeled_class: u64 = recs.iter().map(|r| r.unlabeled_class).sum();
    let mut dropped_trick = [0u64; 4];
    for r in &recs {
        for t in 1..4 {
            dropped_trick[t] += r.dropped_trick[t];
        }
    }
    let dropped_trick_total: u64 = dropped_trick.iter().sum();
    let mut class_counts = [0u64; 4];
    for r in &recs {
        for &c in &r.classes {
            class_counts[c as usize] += 1;
        }
    }
    let mut class_seen = [0u64; 4];
    for r in &recs {
        for t in 1..4 {
            class_seen[t] += r.class_seen[t];
        }
    }
    let clears: u64 = recs.iter().filter(|r| r.clears).count() as u64;
    let zd: u64 = recs.iter().filter(|r| r.zero_death).count() as u64;

    let io = || -> std::io::Result<()> {
        let f = File::create(out_dir.join("obs.f16"))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        for r in &recs {
            for &v in &r.obs {
                write_u16_le(&mut w, v)?;
            }
        }
        w.flush()?;
        let f = File::create(out_dir.join("mask.u64"))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        for r in &recs {
            for &m in &r.masks {
                w.write_all(&m.to_le_bytes())?;
            }
        }
        w.flush()?;
        let mut f = BufWriter::new(File::create(out_dir.join("act.u8"))?);
        for r in &recs {
            f.write_all(&r.acts)?;
        }
        f.flush()?;
        let f = File::create(out_dir.join("w.f32"))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        for r in &recs {
            for &x in &r.weights {
                w.write_all(&x.to_le_bytes())?;
            }
        }
        w.flush()?;
        for (name, get) in [
            ("round.u8", (|r: &EpRec| r.rounds.clone()) as fn(&EpRec) -> Vec<u8>),
            ("lp.u8", |r: &EpRec| r.lps.clone()),
            ("busts.u8", |r: &EpRec| r.busts.clone()),
            ("phase.u8", |r: &EpRec| r.phases.clone()),
            ("soft_n.u8", |r: &EpRec| r.soft_n.clone()),
            ("soft_idx.u8", |r: &EpRec| r.soft_idx.clone()),
            ("class.u8", |r: &EpRec| r.classes.clone()),
            ("max_lp.u8", |r: &EpRec| r.max_lps.clone()),
        ] {
            let mut f = BufWriter::with_capacity(1 << 20, File::create(out_dir.join(name))?);
            for r in &recs {
                f.write_all(&get(r))?;
            }
            f.flush()?;
        }
        let f = File::create(out_dir.join("soft_u.f16"))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        for r in &recs {
            for &u in &r.soft_u {
                write_u16_le(&mut w, u)?;
            }
        }
        w.flush()?;
        Ok(())
    };
    if let Err(e) = io() {
        eprintln!("write error: {e}");
        std::process::exit(1);
    }

    let pick_ms = pick_nanos as f64 / 1e6;
    let trick_ms = trick_nanos as f64 / 1e6;
    let label_ms = pick_ms + trick_ms;
    let pick_per = if label_pick > 0 { pick_ms / label_pick as f64 } else { 0.0 };
    let trick_per = if label_trick > 0 { trick_ms / label_trick as f64 } else { 0.0 };
    let all_per = if label_pick + label_trick > 0 {
        label_ms / (label_pick + label_trick) as f64
    } else {
        0.0
    };
    let meta = format!(
        "version=2\nn={n}\nepisodes={count}\nseeds={seeds_s}\nobs_dim={OBS_DIM}\nnum_actions={NUM_ACTIONS}\n\
         policy={play}\noverrides={overrides}\noverride_weight={override_weight}\n\
         teacher=local_exact_pick+t1_gate_trick\nteacher_gate=not_run\n\
         teacher_leaf=w\nt1_k={t1_k}\ntrick_k={trick_k}\ntrick_margin={trick_margin}\n\
         clears={clears}\nzero_death={zd}\nseconds={seconds:.3}\n\
         cand_k={SOFT_K}\nsoft_k={SOFT_K}\nlabel_every=class\nlabeled={labeled}\nlabel_ms={label_ms:.1}\n\
         labeled_pick={label_pick}\nlabeled_trick={label_trick}\nlabel_ms_pick={pick_ms:.1}\n\
         label_ms_trick={trick_ms:.1}\nlabel_ms_per_state_pick={pick_per:.3}\n\
         label_ms_per_state_trick={trick_per:.3}\nlabel_ms_per_state={all_per:.3}\n\
         unlabeled_class={unlabeled_class}\n\
         dropped_trick_total={dropped_trick_total}\ndropped_trick=1:{},2:{},3:{}\n\
         normal_mod={normal_mod}\nmax_labels={max_labels}\nmax_per_class={max_per_class}\n\
         class_counts=0:{},1:{},2:{},3:{}\n\
         class_counts_named=normal:{},single_bust_early:{},single_bust_late:{},one_life_early:{}\n\
         class_seen_after_cap=1:{},2:{},3:{}\ntau_combat=2\ntau_macro=3\n",
        dropped_trick[1], dropped_trick[2], dropped_trick[3],
        class_counts[0], class_counts[1], class_counts[2], class_counts[3],
        class_counts[0], class_counts[1], class_counts[2], class_counts[3],
        class_seen[1], class_seen[2], class_seen[3],
    );
    if let Err(e) = fs::write(out_dir.join("meta.txt"), meta) {
        eprintln!("cannot write meta.txt: {e}");
        std::process::exit(1);
    }

    println!(
        "SUMMARY play={} episodes={} rows={} class_rows={} (1:{} 2:{} 3:{}) normal={} labeled={} \
         unlabeled_class={} dropped_trick={} (1:{} 2:{} 3:{}) class_seen=1:{} 2:{} 3:{} overrides={} ({:.1}%) \
         label_ms={:.1} pick={} states {:.2} ms/state trick={} states {:.2} ms/state all={:.2} ms/state \
         trick_k={} trick_margin={} seconds={:.1} clears={} zero_death={} out={}",
        play,
        count,
        n,
        class_counts[1] + class_counts[2] + class_counts[3],
        class_counts[1],
        class_counts[2],
        class_counts[3],
        class_counts[0],
        labeled,
        unlabeled_class,
        dropped_trick_total,
        dropped_trick[1],
        dropped_trick[2],
        dropped_trick[3],
        class_seen[1],
        class_seen[2],
        class_seen[3],
        overrides,
        100.0 * overrides as f64 / n.max(1) as f64,
        label_ms,
        label_pick,
        pick_per,
        label_trick,
        trick_per,
        all_per,
        trick_k,
        trick_margin,
        seconds,
        clears,
        zd,
        out
    );
}
