//! Probe for experiment #4 (turn-model validation against simulator rollouts).
//!
//! Commands:
//!   reset-find <seed>:<count>        find TrickPhase states where the actor holds Resetting Shot
//!   reset-tv <seed>                  total-variation distance: solver Resetting Shot law vs sim

use pukey_engine::cpu_infer::CpuNet;
use pukey_engine::select_greedy_action;
use pukey_sim::action::CardKind;
use pukey_sim::state::TRICK_RESETTING_SHOT;
use pukey_sim::{Action, ChallengeState, GameData, Phase, Rng, NUM_ACTIONS, OBS_DIM};
use reflux_solver::campaign::reflux::build_turn_input;
use reflux_solver::data::NUM_TRICKS;
use reflux_solver::solver;
use std::path::Path;

fn load() -> (GameData, CpuNet) {
    let data = GameData::load_embedded().expect("data");
    let net = CpuNet::load_pukey(Path::new("reference/pukey-ai/release-v9/model.pukey"))
        .expect("model");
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

fn active_count(st: &ChallengeState, kind: Option<usize>) -> usize {
    st.hand
        .iter()
        .filter(|c| match (kind, c.kind) {
            (Some(k), CardKind::Active(i)) => i as usize == k,
            (None, CardKind::Active(_)) => true,
            _ => false,
        })
        .count()
}

/// True when the sim allows `UseResettingShot` here (unsealed card, threshold, >=2 active).
fn reset_legal(data: &GameData, st: &ChallengeState) -> bool {
    let mut mask = [false; NUM_ACTIONS];
    st.legal_action_mask(data, &mut mask);
    mask[Action::UseResettingShot.to_index()]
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

/// Sim-identical pool: Check, Double-Fist, Cool Off + distinct specials of unlocked drinks.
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

fn fmt_hand(h: &[u32; NUM_TRICKS]) -> String {
    let mut s = String::new();
    for (i, &c) in h.iter().enumerate() {
        for _ in 0..c {
            s.push_str(&format!("{i},"));
        }
    }
    if s.is_empty() {
        s.push('-');
    }
    s
}

fn cmd_reset_find(data: &GameData, net: &CpuNet, start: u64, count: u64, min_rank: u8) {
    let mut found = 0;
    for seed in start..start + count {
        let mut st = ChallengeState::new(data, seed);
        let mut steps = 0usize;
        while !st.is_terminal() && steps < 20000 {
            if st.phase == Phase::TrickPhase && reset_legal(data, &st) {
                let r = st.effective_rank(data, TRICK_RESETTING_SHOT);
                if r >= min_rank {
                    let inp = build_turn_input(data, &st);
                    found += 1;
                    println!(
                        "seed={seed} round={} turn={} p={}/{} f={}/{} hand={:?} actives={} rs={} rank={} pool_sim={:?} solver_pool={:?} build_ok={}",
                        st.round, st.turn_in_round, st.player_alcohol, st.player_alcohol_max,
                        st.fam_alcohol, st.fam_alcohol_max, hand_counts(&st),
                        active_count(&st, None), active_count(&st, Some(TRICK_RESETTING_SHOT)), r,
                        sim_pool(data, &st), inp.as_ref().map(|i| i.opts.reset_pool.clone()),
                        inp.is_some(),
                    );
                    if found >= 6 {
                        return;
                    }
                }
                st.step(data, Action::UseResettingShot.to_index());
                steps += 1;
                continue;
            }
            let a = greedy(net, data, &st);
            st.step(data, a);
            steps += 1;
        }
    }
    println!("found {found} reset states (min_rank {min_rank}) in {start}:{count}");
}

fn cmd_reset_tv(data: &GameData, net: &CpuNet, seed: u64, skip: usize) {
    let mut st = ChallengeState::new(data, seed);
    let mut steps = 0usize;
    let mut seen = 0usize;
    while !st.is_terminal() && steps < 40000 {
        if st.phase == Phase::TrickPhase && reset_legal(data, &st) {
            if seen == skip {
                break;
            }
            seen += 1;
            st.step(data, Action::UseResettingShot.to_index());
            steps += 1;
            continue;
        }
        let a = greedy(net, data, &st);
        st.step(data, a);
        steps += 1;
    }
    assert!(st.phase == Phase::TrickPhase && reset_legal(data, &st), "no reset state in seed {seed}");
    let r_sim = st.effective_rank(data, TRICK_RESETTING_SHOT) as usize;
    let inp = build_turn_input(data, &st).expect("turn input");
    let mut pool = inp.opts.reset_pool.clone();
    for t in [0usize, 1, 2] {
        if !pool.contains(&t) {
            pool.push(t);
        }
    }
    pool.sort_unstable();
    pool.dedup();
    let hand = hand_counts(&st);
    let n_after: u32 = hand.iter().sum::<u32>() - hand[TRICK_RESETTING_SHOT];
    println!(
        "state: round={} turn={} p={}/{} hand={} rank_sim={} rank_solver_ok={} pool={:?}",
        st.round, st.turn_in_round, st.player_alcohol, st.player_alcohol_max, fmt_hand(&hand),
        r_sim, inp.opts.reset_pool.contains(&TRICK_RESETTING_SHOT), pool
    );
    let def = &data.active_tricks[TRICK_RESETTING_SHOT];
    println!("sim def: proc={:?} secondary={:?}", def.proc_percent, def.secondary_value);
    // (a) sim empirical law, M clones with fresh RNG streams.
    let m = 40000u64;
    let mut sim_hist: Vec<([u32; NUM_TRICKS], f64)> = Vec::new();
    for k in 0..m {
        let mut c = st.clone();
        c.rng = Rng::new(0x51ed_270b_0000_0001 ^ k);
        c.step(data, Action::UseResettingShot.to_index());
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
    // (b) solver law with the full pool (after the fix) and with Resetting Shot filtered out
    // (the solver model before the fix).
    let sol = solver::resetting_shot_distribution(n_after, &pool, r_sim);
    let pool_old: Vec<usize> = pool.iter().copied().filter(|&t| t != TRICK_RESETTING_SHOT).collect();
    let sol_old = solver::resetting_shot_distribution(n_after, &pool_old, r_sim);
    let d = tv(&sim_hist, &sol);
    let d_old = tv(&sim_hist, &sol_old);
    println!("TV(sim empirical vs solver law) = {:.4}  (sim supports {}, solver supports {})", d, sim_hist.len(), sol.len());
    println!("TV(sim empirical vs OLD filtered-pool law) = {:.4}", d_old);
    let chi2 = |law: &[([u32; NUM_TRICKS], f64)]| -> (f64, usize) {
        let mut c = 0.0;
        let mut df = 0usize;
        for (h, p) in law {
            let exp = m as f64 * p;
            if exp < 5.0 {
                continue;
            }
            let obs: f64 = sim_hist.iter().filter(|(x, _)| x == h).map(|(_, q)| *q * m as f64).sum();
            c += (obs - exp) * (obs - exp) / exp;
            df += 1;
        }
        (c, df)
    };
    let (c_new, df) = chi2(&sol);
    let (c_old, _) = chi2(&sol_old);
    let thr = df as f64 + 6.0 * (2.0 * df as f64).sqrt();
    println!("chi2 new = {:.1} (df={} pass<{:.0}), chi2 old = {:.1}", c_new, df, thr, c_old);
    let rs_mass = |law: &[([u32; NUM_TRICKS], f64)]| -> f64 {
        law.iter().filter(|(h, _)| h[TRICK_RESETTING_SHOT] > 0).map(|(_, p)| *p).sum()
    };
    let sim_rs: f64 = sim_hist.iter().filter(|(h, _)| h[TRICK_RESETTING_SHOT] > 0).map(|(_, p)| *p).sum();
    println!("P(hand contains Resetting Shot): sim={:.4} new_law={:.4} old_law={:.4}", sim_rs, rs_mass(&sol), rs_mass(&sol_old));
    // Top discrepancies.
    let mut diffs: Vec<([u32; NUM_TRICKS], f64, f64)> = Vec::new();
    for (h, p) in &sol {
        let q: f64 = sim_hist.iter().filter(|(x, _)| x == h).map(|(_, p)| *p).sum();
        diffs.push((*h, *p, q));
    }
    for (h, p) in &sim_hist {
        if !sol.iter().any(|(x, _)| x == h) {
            diffs.push((*h, 0.0, *p));
        }
    }
    diffs.sort_by(|a, b| (b.1 - b.2).abs().total_cmp(&(a.1 - a.2).abs()));
    for (h, p, q) in diffs.iter().take(8) {
        println!("  hand={} solver={:.5} sim={:.5}", fmt_hand(h), p, q);
    }
}

fn dummy_value() -> impl reflux_solver::types::TurnValue {
    struct V;
    impl reflux_solver::types::TurnValue for V {
        fn value(&self, outcome: reflux_solver::types::LeafOutcome, leaf: &reflux_solver::types::LeafState) -> f64 {
            match outcome {
                reflux_solver::types::LeafOutcome::WinNow { .. } => 1.0,
                reflux_solver::types::LeafOutcome::Bust => 0.0,
                reflux_solver::types::LeafOutcome::Continue => {
                    0.5 + 0.01 * (leaf.you.alcohol + leaf.femme.alcohol) as f64
                }
                reflux_solver::types::LeafOutcome::Draw => 0.5,
            }
        }
    }
    V
}

fn cmd_reset_bench(data: &GameData, net: &CpuNet, seed: u64, skip: usize, limit: usize) {
    let mut st = ChallengeState::new(data, seed);
    let mut steps = 0usize;
    let mut seen = 0usize;
    while !st.is_terminal() && steps < 60000 {
        if st.phase == Phase::TrickPhase && reset_legal(data, &st) {
            if seen == skip {
                break;
            }
            seen += 1;
            st.step(data, Action::UseResettingShot.to_index());
            steps += 1;
            continue;
        }
        let a = greedy(net, data, &st);
        st.step(data, a);
        steps += 1;
    }
    if !(st.phase == Phase::TrickPhase && reset_legal(data, &st)) {
        println!("no reset state at skip={skip} in seed {seed}");
        return;
    }
    let inp = build_turn_input(data, &st).expect("turn input");
    let value = dummy_value();
    let t0 = std::time::Instant::now();
    let res = solver::root_candidates_limited(&inp.cfg, inp.shelf, inp.revealed, &value, &inp.opts, &inp.init, limit);
    let dt = t0.elapsed().as_secs_f64();
    match res {
        Ok(cands) => {
            let rs = cands.iter().find(|(d, _)| d.action == reflux_solver::solver::RootAction::ResettingShot).map(|(_, e)| *e);
            println!(
                "state round={} turn={} p={}/{} hand={} -> {} candidates in {:.3} s; best={:?} ev={:.5}; reset_ev={:?}",
                st.round, st.turn_in_round, st.player_alcohol, st.player_alcohol_max,
                fmt_hand(&hand_counts(&st)), cands.len(), dt, cands[0].0.action, cands[0].1, rs
            );
        }
        Err(e) => println!("state round={} turn={} hand={} -> error after {:.3} s: {e}", st.round, st.turn_in_round, fmt_hand(&hand_counts(&st)), dt),
    }
}

fn cmd_hoh_scan(data: &GameData, net: &CpuNet, start: u64, count: u64) {
    for seed in start..start + count {
        let mut st = ChallengeState::new(data, seed);
        let mut steps = 0usize;
        let mut over_trick = 0usize;
        let mut over_pick = 0usize;
        let mut over_turns: Vec<(usize, u16)> = Vec::new();
        let mut hoh_legal = 0usize;
        let mut hoh_plays = 0usize;
        while !st.is_terminal() && steps < 80000 {
            let has_ov = st.belief.overridden.iter().any(|o| o.is_some());
            let mut mask = [false; NUM_ACTIONS];
            st.legal_action_mask(data, &mut mask);
            let legal = mask.iter().filter(|&&b| b).count();
            if has_ov {
                if !over_turns.contains(&(st.round, st.turn_in_round)) {
                    over_turns.push((st.round, st.turn_in_round));
                }
                if legal >= 2 {
                    if st.phase == Phase::TrickPhase {
                        over_trick += 1;
                    }
                    if st.phase == Phase::SelectGlass {
                        over_pick += 1;
                    }
                }
            }
            if st.phase == Phase::TrickPhase
                && mask[Action::UseHeavenOrHell { slot: 0, want_hell: false }.to_index()]
            {
                hoh_legal += 1;
            }
            let a = greedy(net, data, &st);
            if matches!(Action::from_index(a), Some(Action::UseHeavenOrHell { .. })) {
                hoh_plays += 1;
            }
            st.step(data, a);
            steps += 1;
        }
        println!(
            "seed={seed} cleared={} round={} over_trick={over_trick} over_pick={over_pick} over_turns={} hoh_legal={hoh_legal} hoh_actor_plays={hoh_plays}",
            matches!(st.phase, Phase::Terminal { cleared: true }),
            st.round,
            over_turns.len()
        );
    }
}

fn cmd_hoh_show(data: &GameData, net: &CpuNet, seed: u64, force: bool, min_worlds: usize) {
    let mut st = ChallengeState::new(data, seed);
    let mut steps = 0usize;
    let mut played = false;
    let mut forced_at: Option<usize> = None;
    while !st.is_terminal() && steps < 80000 {
        let has_ov = st.belief.overridden.iter().any(|o| o.is_some());
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(data, &mut mask);
        if has_ov && st.phase == Phase::SelectGlass {
            let slots: Vec<usize> = (0..3)
                .filter(|&s| mask[Action::SelectGlass(s).to_index()])
                .collect();
            let wc = st.belief.consistent_worlds();
            if slots.len() >= 2 && wc.len >= min_worlds {
                println!(
                    "seed={seed} force={force} step={steps} round={} turn={} p={}/{} f={}/{} lp={} hand={:?} opened={:?} overridden={:?} glass_drinks={:?} valid_mask={:#x} invented={played}",
                    st.round, st.turn_in_round, st.player_alcohol, st.player_alcohol_max,
                    st.fam_alcohol, st.fam_alcohol_max, st.lp, hand_counts(&st), st.glass_opened,
                    st.belief.overridden, st.glass_drinks, st.belief.valid_mask
                );
                println!("  worlds={:?}", wc.as_slice());
                return;
            }
        }
        let mut a = greedy(net, data, &st);
        if matches!(Action::from_index(a), Some(Action::UseHeavenOrHell { .. })) {
            played = true;
        }
        if force && forced_at.is_none() && !has_ov && st.phase == Phase::TrickPhase {
            if let Some(slot) = (0..3).find(|&s| mask[Action::UseHeavenOrHell { slot: s, want_hell: false }.to_index()]) {
                a = Action::UseHeavenOrHell { slot, want_hell: false }.to_index();
                forced_at = Some(steps);
                println!("  forced HoH at step {steps}: round={} turn={} slot={slot} p={}/{}", st.round, st.turn_in_round, st.player_alcohol, st.player_alcohol_max);
            }
        }
        st.step(data, a);
        steps += 1;
    }
    println!("seed={seed} force={force}: no overridden SelectGlass state found (hoh_played={played})");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (data, net) = load();
    match args.first().map(String::as_str) {
        Some("hoh-scan") => {
            let spec = args.get(1).cloned().unwrap_or_else(|| "20000:1".into());
            let (a, b) = spec.split_once(':').unwrap();
            cmd_hoh_scan(&data, &net, a.parse().unwrap(), b.parse().unwrap());
        }
        Some("hoh-show") => {
            let seed: u64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20000);
            let force = args
                .get(2)
                .map(|s| s == "force" || s == "1")
                .unwrap_or(false);
            let min_worlds: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
            cmd_hoh_show(&data, &net, seed, force, min_worlds);
        }
        Some("reset-find") => {
            let spec = args.get(1).cloned().unwrap_or_else(|| "20000:10".into());
            let (a, b) = spec.split_once(':').unwrap();
            let min_rank: u8 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
            cmd_reset_find(&data, &net, a.parse().unwrap(), b.parse().unwrap(), min_rank);
        }
        Some("reset-tv") => {
            let seed: u64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20000);
            let skip: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
            cmd_reset_tv(&data, &net, seed, skip);
        }
        Some("reset-bench") => {
            let seed: u64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20000);
            let skip: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
            let limit: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(150_000);
            cmd_reset_bench(&data, &net, seed, skip, limit);
        }
        _ => eprintln!("usage: turn_probe reset-find <seed>:<count> | reset-tv <seed>"),
    }
}
