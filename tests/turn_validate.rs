//! Experiment #4: solver model validation against the simulator (turn-model gaps).
//!
//! Two checks, both deterministic:
//!
//! 1. `resetting_shot_law_matches_simulator`: the solver's Resetting Shot hand law must match the
//!    simulator's `UseResettingShot` law. The simulator replaces every remaining Active card
//!    with a uniform draw from `draw_random_active_from_pool` (base 3 cards + unlocked house
//!    specials, which includes Resetting Shot itself), then rolls its rank Check draw. The old
//!    solver pool dropped Resetting Shot (TV ~ 0.29 against the simulator); with the fix the
//!    empirical and solver laws agree within sampling noise.
//!
//! 2. `overridden_state_worlds_match_simulator`: after `Heaven or Hell` replaces a shelf slot,
//!    `BoardBelief::overridden` is set and the posterior over the shelf is the simulator's
//!    `consistent_worlds()` (a general weighted world list, not permutations of a 3-glass
//!    shelf). The general-worlds entry points (`pick_candidates_worlds`) must price the pick
//!    slots like simulator rollouts over the same posterior.

use pukey_engine::cpu_infer::CpuNet;
use pukey_engine::select_greedy_action;
use pukey_sim::action::CardKind;
use pukey_sim::state::{
    FAM_ARMAGEDDON, FAM_ASTAQUILA, FAM_BRAIN_FOG, FAM_DEMONS_DECREE, FAM_DOUBLE,
    FAM_FEMMES_BLESSING, FAM_HELLSPIRYTUS, FAM_LAST_CALL, FAM_LIMIT, FAM_SUDDEN_DEATH,
    FAM_TRICK_TAX, FAM_TRIPLE, FAM_WATER_CHASER, TRICK_RESETTING_SHOT,
};
use pukey_sim::{Action, ChallengeState, GameData, Phase, Rng, NUM_ACTIONS, OBS_DIM};
use reflux_solver::data::{GlassKind, RuleSet, NUM_TRICKS};
use reflux_solver::solver::{self, Glass, PickMode, SolverInit, World};
use reflux_solver::types::{LeafOutcome, LeafState, TurnConfig, TurnOptions, TurnValue};
use std::path::Path;

fn load() -> (GameData, CpuNet) {
    let data = GameData::load_embedded().expect("data");
    let net = CpuNet::load_pukey(Path::new("reference/pukey-ai/release-v9/model.pukey"))
        .expect("pukey model");
    (data, net)
}

fn greedy(net: &CpuNet, data: &GameData, st: &ChallengeState) -> usize {
    let mut obs = [0.0f32; OBS_DIM];
    let mut mask = [false; NUM_ACTIONS];
    let mut lp = [0.0f32; NUM_ACTIONS];
    st.write_obs(data, &mut obs);
    st.legal_action_mask(data, &mut mask);
    net.infer_actor_one_tls(&obs, &mask, &mut lp);
    select_greedy_action(&lp, &mask)
}

fn hand_counts(st: &ChallengeState) -> [u32; NUM_TRICKS] {
    let mut out = [0u32; NUM_TRICKS];
    for c in st.hand.iter() {
        if let CardKind::Active(i) = c.kind {
            if (i as usize) < NUM_TRICKS {
                out[i as usize] += 1;
            }
        }
    }
    out
}

/// Sim-identical Resetting Shot pool: Check, Double-Fist, Cool Off + distinct special cards of
/// unlocked drinks (includes Resetting Shot when its house special is unlocked).
fn sim_pool(data: &GameData, st: &ChallengeState) -> Vec<usize> {
    let mut pool = vec![0usize, 1, 2];
    for (idx, d) in data.drinks.iter().enumerate() {
        if st.is_drink_unlocked(idx) {
            if let Some(sp) = d.additional_special_skill {
                if sp < NUM_TRICKS && !pool.contains(&sp) {
                    pool.push(sp);
                }
            }
        }
    }
    pool.sort_unstable();
    pool
}

fn tv(a: &[([u32; NUM_TRICKS], f64)], b: &[([u32; NUM_TRICKS], f64)]) -> f64 {
    let mut all: Vec<[u32; NUM_TRICKS]> = Vec::new();
    for (h, _) in a.iter().chain(b.iter()) {
        if !all.contains(h) {
            all.push(*h);
        }
    }
    let mut d = 0.0;
    for h in all {
        let pa: f64 = a.iter().filter(|(x, _)| *x == h).map(|(_, p)| *p).sum();
        let pb: f64 = b.iter().filter(|(x, _)| *x == h).map(|(_, p)| *p).sum();
        d += (pa - pb).abs();
    }
    0.5 * d
}

/// Walk seed `20000` with the greedy actor (stepping Resetting Shot whenever it is legal, like
/// the `turn_probe reset-find` probe) and return the first state where playing Resetting Shot
/// leaves a single Active card (a 9-atom hand law, so the empirical TV is small and clean).
fn find_reset_state(data: &GameData, net: &CpuNet) -> ChallengeState {
    for seed in 20000..20010u64 {
        let mut st = ChallengeState::new(data, seed);
        let mut steps = 0usize;
        while !st.is_terminal() && steps < 60000 {
            let mut mask = [false; NUM_ACTIONS];
            st.legal_action_mask(data, &mut mask);
            let reset_idx = Action::UseResettingShot.to_index();
            if st.phase == Phase::TrickPhase && mask[reset_idx] {
                let hand = hand_counts(&st);
                let n_after = hand.iter().sum::<u32>() - hand[TRICK_RESETTING_SHOT];
                if n_after == 1 {
                    return st;
                }
                st.step(data, reset_idx);
                steps += 1;
                continue;
            }
            let a = greedy(net, data, &st);
            st.step(data, a);
            steps += 1;
        }
    }
    panic!("no single-card Resetting Shot state found on seeds 20000..20010");
}

#[test]
fn resetting_shot_law_matches_simulator() {
    let (data, net) = load();
    let st = find_reset_state(&data, &net);
    let pool = sim_pool(&data, &st);
    assert!(
        pool.contains(&TRICK_RESETTING_SHOT),
        "the reset pool must contain Resetting Shot when it is unlocked"
    );
    let hand = hand_counts(&st);
    let n_after: u32 = hand.iter().sum::<u32>() - hand[TRICK_RESETTING_SHOT];
    assert_eq!(n_after, 1, "state must leave one Active card");
    let rank = st.effective_rank(&data, TRICK_RESETTING_SHOT) as usize;

    // Simulator empirical first-roll law.
    let m = 20000u64;
    let mut sim_hist: Vec<([u32; NUM_TRICKS], f64)> = Vec::new();
    for k in 0..m {
        let mut c = st.clone();
        c.rng = Rng::new(0x51ed_270b_0000_0001 ^ k);
        c.step(&data, Action::UseResettingShot.to_index());
        let h = hand_counts(&c);
        if let Some(e) = sim_hist.iter_mut().find(|(x, _)| *x == h) {
            e.1 += 1.0;
        } else {
            sim_hist.push((h, 1.0));
        }
    }
    for e in &mut sim_hist {
        e.1 /= m as f64;
    }

    let sol_new = solver::resetting_shot_distribution(n_after, &pool, rank);
    let pool_old: Vec<usize> = pool
        .iter()
        .copied()
        .filter(|&t| t != TRICK_RESETTING_SHOT)
        .collect();
    let sol_old = solver::resetting_shot_distribution(n_after, &pool_old, rank);
    let d_new = tv(&sim_hist, &sol_new);
    let d_old = tv(&sim_hist, &sol_old);
    let rs_mass = |law: &[([u32; NUM_TRICKS], f64)]| -> f64 {
        law.iter()
            .filter(|(h, _)| h[TRICK_RESETTING_SHOT] > 0)
            .map(|(_, p)| *p)
            .sum()
    };
    println!(
        "reset state: round={} turn={} rank={} n_after={} pool={:?}",
        st.round, st.turn_in_round, rank, n_after, pool
    );
    println!(
        "TV(new law)={d_new:.4} TV(old filtered pool)={d_old:.4} P(RS in hand) sim={:.4} new={:.4} old={:.4}",
        rs_mass(&sim_hist),
        rs_mass(&sol_new),
        rs_mass(&sol_old)
    );
    assert!(
        d_new < 0.03,
        "solver Resetting Shot law must match the simulator (TV {d_new:.4})"
    );
    assert!(
        d_old > 0.05,
        "the old filtered pool must be clearly off (TV {d_old:.4})"
    );
    // The single re-rolled card is uniform over the pool: every pool card has mass 1/pool.len()
    // when the rank Check draw is 0, and the Resetting Shot atom must be present.
    let expect_rs = if pool.len() > 0 { 1.0 / pool.len() as f64 } else { 0.0 };
    let pct = data.active_tricks[TRICK_RESETTING_SHOT].proc_percent[rank.min(3)];
    if pct == 0 {
        assert!((rs_mass(&sol_new) - expect_rs).abs() < 1e-12);
    }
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

/// Solver inputs for a mid-turn simulator state with intact glasses (same construction as
/// `campaign::reflux::build_turn_input`, with a general world list).
fn solver_inputs(
    data: &GameData,
    st: &ChallengeState,
    worlds: &[World],
) -> (TurnConfig, [Option<Glass>; 3], TurnOptions, SolverInit) {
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
            hand[idx] += 1;
        }
    }
    let mut ranks = [0u8; NUM_TRICKS];
    for (i, &r) in st.skill_ranks.iter().enumerate() {
        if i < NUM_TRICKS {
            ranks[i] = r;
        }
    }
    let cfg = TurnConfig {
        p_alc: st.player_alcohol,
        p_max: st.player_alcohol_max,
        f_alc: st.fam_alcohol,
        f_max: st.fam_alcohol_max,
        rules: map_rules(st),
        hand,
        ranks,
        hand_offset: st.hand_alcohol_offset(),
        unlocked: Vec::new(),
    };
    let mut revealed: [Option<Glass>; 3] = [None; 3];
    let mut opened = 0u8;
    for i in 0..3 {
        if st.glass_opened[i] {
            revealed[i] = Some(worlds[0].drinks[i]);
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
        reset_pool: sim_pool(data, st),
        legacy: false,
    };
    (cfg, revealed, opts, init)
}

struct WinOnly;
impl TurnValue for WinOnly {
    fn value(&self, outcome: LeafOutcome, _leaf: &LeafState) -> f64 {
        match outcome {
            LeafOutcome::WinNow { .. } => 1.0,
            _ => 0.0,
        }
    }
}

fn round_won_now(root_round: usize, st: &ChallengeState) -> bool {
    match st.phase {
        Phase::Terminal { cleared: true } => true,
        Phase::SoulShop => !st.shop_is_lose,
        _ => st.round > root_round,
    }
}

/// Build a SelectGlass state whose belief has a Heaven-or-Hell override and several worlds: at
/// the round-`seed` start accept the board, replace slot 0 with Water exactly like
/// `UseHeavenOrHell { want_hell: false }` does (`glass_drinks[0] = water`, `glass_opened[0] =
/// true`, `glass_mult[0] = 1`, `belief.set_override(0, water)`), end the trick phase (->
/// SelectGlass) and set Femme's alcohol to `fam_alc` so that a pick can bust her.
fn build_overridden_pick_state(data: &GameData, seed: u64, fam_alc: i32) -> ChallengeState {
    let mut st = ChallengeState::new(data, seed);
    st.step(data, Action::AcceptBoard.to_index());
    assert_eq!(st.phase, Phase::TrickPhase);
    let water = data.water_idx as u8;
    st.glass_drinks[0] = water;
    st.glass_opened[0] = true;
    st.glass_mult[0] = 1;
    st.belief.set_override(0, water);
    st.step(data, Action::EndTrickPhase.to_index());
    assert_eq!(st.phase, Phase::SelectGlass);
    st.fam_alcohol = fam_alc;
    st
}

/// Simulator estimate of P(win the round on this pick) for one slot over the posterior: for each
/// world set the board to the world's effective drinks and step the pick with fresh RNG streams.
fn sim_win_now_ev(
    data: &GameData,
    st: &ChallengeState,
    world_entries: &[([u8; 3], f32)],
    slot: usize,
    m: u64,
) -> f64 {
    let root_round = st.round;
    let mut ev = 0.0f64;
    for (wi, (d, w)) in world_entries.iter().enumerate() {
        let mut won = 0u64;
        for k in 0..m {
            let mut c = st.clone();
            c.glass_drinks = *d;
            c.rng = Rng::new(k ^ ((wi as u64 + 1).wrapping_mul(0x9e37_79b9)));
            c.step(data, Action::SelectGlass(slot).to_index());
            if round_won_now(root_round, &c) {
                won += 1;
            }
        }
        ev += f64::from(*w) * (won as f64 / m as f64);
    }
    ev
}

#[test]
fn overridden_state_worlds_match_simulator() {
    let data = GameData::load_embedded().expect("data");
    // Build an overridden pick state whose pick outcome actually differs between the slots
    // (cheap simulator estimate spread > 0.04), so the comparison is not a row of zeros.
    let t_find = std::time::Instant::now();
    let mut chosen: Option<ChallengeState> = None;
    let mut best_spread = -1.0f64;
    'outer: for seed in 20000..20016u64 {
        let probe = build_overridden_pick_state(&data, seed, 0);
        let f_max = probe.fam_alcohol_max;
        for off in [1, 2, 3, 4, 6, 8, 10, 13, 16, 20, 25, 30] {
            let st = build_overridden_pick_state(&data, seed, (f_max - off).max(0));
            let wc = st.belief.consistent_worlds();
            if wc.len < 2 {
                continue;
            }
            let evs: Vec<f64> = (0..3)
                .map(|slot| sim_win_now_ev(&data, &st, wc.as_slice(), slot, 24))
                .collect();
            let hi = evs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lo = evs.iter().copied().fold(f64::INFINITY, f64::min);
            let spread = hi - lo;
            if spread > best_spread {
                best_spread = spread;
                chosen = Some(st.clone());
            }
            if spread > 0.04 {
                break 'outer;
            }
        }
    }
    let st = chosen.expect("no overridden pick state with a multi-world posterior");
    let wc = st.belief.consistent_worlds();
    assert!(wc.len >= 2, "need a multi-world posterior");
    println!(
        "built overridden pick state in {:.3} s: round={} f={}/{} p={}/{} hand={:?} worlds={:?} spread={:.3}",
        t_find.elapsed().as_secs_f64(),
        st.round,
        st.fam_alcohol,
        st.fam_alcohol_max,
        st.player_alcohol,
        st.player_alcohol_max,
        hand_counts(&st),
        wc.as_slice(),
        best_spread
    );
    assert!(
        best_spread > 0.02,
        "need a state where the pick outcome differs between slots (spread {best_spread:.4})"
    );
    let worlds: Vec<World> = wc
        .as_slice()
        .iter()
        .map(|(d, w)| World {
            drinks: [
                glass_from_drink(&data, d[0]),
                glass_from_drink(&data, d[1]),
                glass_from_drink(&data, d[2]),
            ],
            w: f64::from(*w),
        })
        .collect();
    // Every world must agree with the opened slots.
    for i in 0..3 {
        if st.glass_opened[i] {
            for w in &worlds {
                assert_eq!(w.drinks[i], worlds[0].drinks[i], "opened slot {i} disagrees");
            }
        }
    }
    let (cfg, revealed, opts, init) = solver_inputs(&data, &st, &worlds);
    let t_solve = std::time::Instant::now();
    let cands = solver::pick_candidates_worlds(
        &cfg,
        &worlds,
        revealed,
        &WinOnly,
        &opts,
        &init,
        PickMode::Normal,
    )
    .expect("worlds pick solve");
    println!("solver pick solve: {:.3} s", t_solve.elapsed().as_secs_f64());
    let mut mask = [false; NUM_ACTIONS];
    st.legal_action_mask(&data, &mut mask);
    let mut legal: Vec<usize> = (0..3)
        .filter(|&s| mask[Action::SelectGlass(s).to_index()])
        .collect();
    legal.sort_unstable();
    let mut solver_ev: Vec<(usize, f64)> = Vec::new();
    for &slot in &legal {
        let ev = cands
            .iter()
            .find(|c| c.slots == vec![slot])
            .map(|c| c.ev)
            .unwrap_or_else(|| panic!("solver has no candidate for slot {slot}: {cands:?}"));
        solver_ev.push((slot, ev));
    }

    // Simulator rollouts over the same posterior: for each world set the board to the world's
    // effective drinks and step the pick with a fresh RNG stream; count immediate round wins.
    let m = 2000u64;
    let root_round = st.round;
    let mut sim_ev: Vec<(usize, f64)> = Vec::new();
    for &slot in &legal {
        let mut ev = 0.0f64;
        for (wi, (d, w)) in wc.as_slice().iter().enumerate() {
            let mut won = 0u64;
            for k in 0..m {
                let mut c = st.clone();
                c.glass_drinks = *d;
                c.rng = Rng::new(k ^ ((wi as u64 + 1).wrapping_mul(0x9e37_79b9)));
                c.step(&data, Action::SelectGlass(slot).to_index());
                if round_won_now(root_round, &c) {
                    won += 1;
                }
            }
            ev += f64::from(*w) * (won as f64 / m as f64);
        }
        sim_ev.push((slot, ev));
    }

    println!(
        "overridden pick state: seed-walk round={} turn={} p={}/{} f={}/{} hand={:?} opened={:?} overridden={:?} worlds={:?}",
        st.round, st.turn_in_round, st.player_alcohol, st.player_alcohol_max, st.fam_alcohol,
        st.fam_alcohol_max, hand_counts(&st), st.glass_opened, st.belief.overridden, wc.as_slice()
    );
    for &(slot, ev) in &solver_ev {
        let (_, sev) = sim_ev.iter().find(|(s, _)| *s == slot).copied().unwrap();
        println!("  slot {slot}: solver P(win now) = {ev:.4}  sim = {sev:.4}  diff = {:.4}", ev - sev);
    }
    for &(slot, ev) in &solver_ev {
        let (_, sev) = sim_ev.iter().find(|(s, _)| *s == slot).copied().unwrap();
        assert!(
            (ev - sev).abs() < 0.035,
            "slot {slot}: solver EV {ev:.4} vs simulator {sev:.4} differ by more than Monte Carlo noise"
        );
    }
    // Ordering agreement for every pair that the solver separates clearly (> 0.02).
    for a in 0..solver_ev.len() {
        for b in a + 1..solver_ev.len() {
            let (sa, ea) = solver_ev[a];
            let (sb, eb) = solver_ev[b];
            let (_, fa) = sim_ev.iter().find(|(s, _)| *s == sa).copied().unwrap();
            let (_, fb) = sim_ev.iter().find(|(s, _)| *s == sb).copied().unwrap();
            if (ea - eb).abs() > 0.02 {
                assert_eq!(
                    ea > eb,
                    fa > fb,
                    "slot ordering disagrees: solver {sa}={ea:.4} vs {sb}={eb:.4}; sim {sa}={fa:.4} vs {sb}={fb:.4}"
                );
            }
        }
    }
}

#[test]
fn validate_worlds_rejects_bad_input() {
    let g = Glass::plain(GlassKind::M);
    let ok = [World { drinks: [g; 3], w: 1.0 }];
    assert!(solver::validate_worlds(&[], [None; 3]).is_err());
    assert!(solver::validate_worlds(&[World { drinks: [g; 3], w: f64::NAN }], [None; 3]).is_err());
    assert!(solver::validate_worlds(&[World { drinks: [g; 3], w: -1.0 }], [None; 3]).is_err());
    let h = Glass::plain(GlassKind::H);
    let q = Glass::plain(GlassKind::Q);
    // Revealed slot 1 is Q, world has M there -> error.
    assert!(solver::validate_worlds(&ok, [None, Some(q), None]).is_err());
    // Agreeing revealed slot is accepted.
    assert!(solver::validate_worlds(&ok, [Some(g), None, None]).is_ok());
    // Identical worlds merge and the weights are normalised.
    let w2 = solver::validate_worlds(
        &[
            World { drinks: [g; 3], w: 2.0 },
            World { drinks: [g; 3], w: 2.0 },
        ],
        [None; 3],
    )
    .unwrap();
    assert_eq!(w2.len(), 1);
    assert!((w2[0].w - 1.0).abs() < 1e-12);
    // Distinct worlds keep their weights (normalised).
    let w3 = solver::validate_worlds(
        &[
            World { drinks: [g; 3], w: 1.0 },
            World { drinks: [h; 3], w: 3.0 },
        ],
        [None; 3],
    )
    .unwrap();
    assert_eq!(w3.len(), 2);
    let sum: f64 = w3.iter().map(|w| w.w).sum();
    assert!((sum - 1.0).abs() < 1e-12);
}
