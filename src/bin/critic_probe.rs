//! Validation probe for the critic leaf (`src/campaign/critic_leaf.rs`), diagnostics only.
//!
//! Prints: leaf value components at a real decision state; fresh-shelf spread over real
//! turn-start states; synthetic vs real next-turn critic heads; critic calibration on real
//! turn-start states; and inference timing. Section 6 (also alone with `critic_probe cache`)
//! measures the process-wide synthetic-observation cache (`CriticLeaf::cache_stats`): cold vs
//! warm cost of a realistic per-decision leaf sequence along one greedy-actor episode.
use pukey_engine::cpu_infer::CpuNet;
use pukey_sim::{ChallengeState, GameData, Phase, NUM_ACTIONS, OBS_DIM};
use reflux_solver::campaign::critic_leaf::{
    CriticLeaf, FRESH_SHELVES, W_BUST_NONFATAL, W_CLEAR, W_ND, W_ROUND, W_ROUNDS,
};
use reflux_solver::types::{LeafHand, LeafOutcome, LeafState, PlayerInput};
use std::path::Path;
use std::time::Instant;

const ALL_SHELVES: [([u8; 3], f64); 4] = [
    ([0, 0, 0], 0.05),
    ([0, 0, 1], 0.45),
    ([0, 1, 1], 0.45),
    ([1, 1, 1], 0.05),
];

fn greedy_action(net: &CpuNet, data: &GameData, st: &ChallengeState) -> usize {
    let mut obs = [0.0f32; OBS_DIM];
    let mut mask = [false; NUM_ACTIONS];
    let mut lp = [0.0f32; NUM_ACTIONS];
    st.write_obs(data, &mut obs);
    st.legal_action_mask(data, &mut mask);
    net.infer_actor_one_tls(&obs, &mask, &mut lp);
    pukey_engine::select_greedy_action(&lp, &mask)
}

fn empty_leaf(alc: i32, max: i32, f_alc: i32, f_max: i32, coins: i32) -> LeafState {
    LeafState {
        outcome: LeafOutcome::Continue,
        you: PlayerInput { alcohol: alc, max },
        femme: PlayerInput { alcohol: f_alc, max: f_max },
        coins,
        gauge: 0,
        hand: LeafHand::default(),
    }
}

fn u_continue(h: (f32, f32, f32, f32)) -> f64 {
    W_ROUND * 0.99 * f64::from(h.1)
        + W_ROUNDS * f64::from(h.0)
        + W_CLEAR * f64::from(h.2)
        + W_ND * f64::from(h.3)
}

fn hv(h: &reflux_solver::campaign::critic_leaf::Heads) -> (f32, f32, f32, f32) {
    (h.v_rounds as f32, h.v_round as f32, h.p_clear as f32, h.p_nd as f32)
}

fn real_to_leaf_hand(st: &ChallengeState) -> LeafHand {
    let mut hand = LeafHand::default();
    for c in st.hand.iter() {
        match c.kind {
            pukey_sim::action::CardKind::Active(t) => {
                if (t as usize) < hand.active.len() {
                    hand.active[t as usize] += 1;
                }
            }
            pukey_sim::action::CardKind::DemonsLiver(l) => {
                let li = (l as usize).saturating_sub(1).min(3);
                hand.livers[li] += 1;
            }
            pukey_sim::action::CardKind::BadBuzz => hand.buzz += 1,
        }
    }
    hand
}

fn advance_until(
    net: &CpuNet,
    data: &GameData,
    st: &mut ChallengeState,
    max_steps: usize,
    pred: impl Fn(&ChallengeState) -> bool,
) -> bool {
    for _ in 0..max_steps {
        if st.is_terminal() {
            return false;
        }
        if pred(st) {
            return true;
        }
        let a = greedy_action(net, data, st);
        st.step(data, a);
    }
    false
}

/// Exercise one critic-leaf decision at `root` the way the solver does with
/// `REFLUX_LEAF=critic`: a fresh `CriticLeaf`, `span()` (win-floor grid + raw win + bust) and
/// six leaf values around the actual state. Returns `(critic forward calls, inferred samples,
/// wall ms, forward ms, value bits)`.
fn exercise_decision(
    data: &GameData,
    net: &CpuNet,
    root: &ChallengeState,
    out: &mut Vec<u64>,
) -> (u64, u64, f64, f64) {
    let t0 = Instant::now();
    let c = CriticLeaf::new(data, root, net);
    let pm = root.player_alcohol_max.max(1);
    let fm = root.fam_alcohol_max.max(1);
    let hand = real_to_leaf_hand(root);
    let coins = root.coins;
    let mut vals: Vec<f64> = Vec::with_capacity(8);
    vals.push(c.span());
    for &(p, f, with_hand) in &[
        (0, fm / 2, true),
        (pm / 2, fm / 2, true),
        (pm - 4, 1, false),
        (pm - 1, 1, true),
    ] {
        let mut l = empty_leaf(p.max(0), pm, f, fm, coins);
        if with_hand {
            l.hand = hand.clone();
        }
        vals.push(c.value(LeafOutcome::Continue, &l));
    }
    let mut d = empty_leaf(0, pm, 0, fm, coins);
    d.hand = hand;
    vals.push(c.value(LeafOutcome::Draw, &d));
    let wl = LeafState {
        outcome: LeafOutcome::WinNow { overkill: false },
        you: PlayerInput { alcohol: 0, max: pm },
        femme: PlayerInput { alcohol: fm, max: fm },
        coins,
        gauge: 0,
        hand: LeafHand::default(),
    };
    vals.push(c.value(LeafOutcome::WinNow { overkill: false }, &wl));
    vals.push(c.value(LeafOutcome::Bust, &empty_leaf(pm, pm, 0, fm, coins)));
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    for v in vals {
        out.push(v.to_bits());
    }
    let (n, ns) = c.eval_stats();
    (n, c.eval_samples(), wall_ms, ns as f64 / 1e6)
}

/// Section 6: synthetic-observation cache, cold vs warm, along one greedy-actor episode.
fn run_cache_bench(data: &GameData, net: &CpuNet) {
    let mut st = ChallengeState::new(data, 20000);
    let mut roots: Vec<ChallengeState> = Vec::new();
    let mut steps = 0usize;
    while roots.len() < 400 && !st.is_terminal() && steps < 40_000 {
        if st.phase == Phase::BoardReroll {
            roots.push(st.clone());
        }
        let a = greedy_action(net, data, &st);
        st.step(data, a);
        steps += 1;
    }
    let decisions = roots.len() as f64;
    let run = |clear: bool| -> (u64, u64, f64, f64, u64, Vec<u64>, (u64, u64, usize), (u64, u64, usize)) {
        let mut cl = CriticLeaf::new(data, &roots[0], net);
        if clear {
            cl.clear_cache();
        }
        let mut bits = Vec::with_capacity(roots.len() * 7);
        let mut fwd = 0u64;
        let mut smp = 0u64;
        let mut wall = 0.0f64;
        let mut fms = 0.0f64;
        for r in &roots {
            let (n, s, w, f) = exercise_decision(data, net, r, &mut bits);
            fwd += n;
            smp += s;
            wall += w;
            fms += f;
        }
        let (h, m, len) = cl.cache_stats();
        let su = cl.setup_cache_stats();
        (fwd, smp, wall, fms, bits.len() as u64, bits, (h, m, len), su)
    };
    let (f1, s1, w1, n1, k1, b1, stats1, setup1) = run(true);
    let (f2, s2, w2, n2, _k2, b2, stats2, setup2) = run(false);
    let (f3, s3, w3, _n3, _k3, b3, _, _) = run(false);
    let identical = b1 == b2 && b2 == b3;
    let per_fwd_us = |fwd: u64, ns: f64| if fwd > 0 { ns * 1000.0 / fwd as f64 } else { 0.0 };
    let cold_hits = stats1.0;
    let cold_hit_rate = 100.0 * cold_hits as f64 / (cold_hits as f64 + f1 as f64).max(1.0);
    println!(
        "cache bench (seed 20000, {:.0} decisions, {:?}/decision: span + 4 Continue + Draw + WinNow + Bust):",
        decisions, k1 / roots.len().max(1) as u64
    );
    println!(
        "  cold: {f1} forwards ({:.1}/decision, {s1} samples), {:.1} ms total, {:.2} ms/decision, forward {:.0} us, in-pass hits {cold_hits} (hit rate {cold_hit_rate:.1}%), setup cache hits {} misses {}",
        f1 as f64 / decisions,
        w1,
        w1 / decisions,
        per_fwd_us(f1, n1),
        setup1.0, setup1.1
    );
    println!(
        "  warm: {f2} forwards ({:.1}/decision, {s2} samples), {:.1} ms total, {:.2} ms/decision, hit rate {:.1}%, forward {:.0} us, setup cache hits {} misses {}",
        f2 as f64 / decisions,
        w2,
        w2 / decisions,
        100.0 * (1.0 - f2 as f64 / f1.max(1) as f64),
        per_fwd_us(f2, n2),
        setup2.0, setup2.1
    );
    println!(
        "  warm repeat: {f3} forwards ({s3} samples), {:.1} ms total, {:.3} ms/decision, hit rate {:.1}%",
        w3,
        w3 / decisions,
        100.0 * (1.0 - f3 as f64 / f1.max(1) as f64),
    );
    println!(
        "  values bit-identical cold/warm/warm: {identical}; obs cache hits {} misses {} entries {} (after pass 2)",
        stats2.0, stats2.1, stats2.2
    );
    // Pure hit cost: one synthetic state looked up 10,000 times.
    {
        let c0 = CriticLeaf::new(data, &roots[0], net);
        let pm = roots[0].player_alcohol_max.max(1);
        let fm = roots[0].fam_alcohol_max.max(1);
        let leaf = empty_leaf(1, pm, 1, fm, roots[0].coins);
        let s = c0.next_turn_state(&leaf, FRESH_SHELVES[0].0);
        let _ = c0.heads_on(&s);
        let (h0, _, _) = c0.cache_stats();
        let t = Instant::now();
        for _ in 0..10_000 {
            std::hint::black_box(c0.heads_on(&s));
        }
        let per_hit_us = t.elapsed().as_secs_f64() * 1e6 / 10_000.0;
        let (h1, _, _) = c0.cache_stats();
        println!(
            "  cached heads_on lookup: {:.3} us/call (10000 hits: {})",
            per_hit_us,
            h1 - h0
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cache_only = args.iter().any(|a| a == "cache" || a == "--cache");
    let data = GameData::load_embedded().expect("data");
    let net = CpuNet::load_pukey(Path::new("reference/pukey-ai/release-v9/model.pukey")).expect("net");
    if cache_only {
        run_cache_bench(&data, &net);
        return;
    }
    println!("fresh shelves in use: {:?}", FRESH_SHELVES);

    // ---- 1. Leaf components at a real round-3 decision state (seed 20000, lp > 0) ----
    let mut st = ChallengeState::new(&data, 20000);
    assert!(advance_until(&net, &data, &mut st, 400, |s| {
        s.phase == Phase::BoardReroll && s.turn_in_round >= 2 && s.lp > 0
    }));
    {
        let c = CriticLeaf::new(&data, &st, &net);
        let pm = st.player_alcohol_max;
        let fm = st.fam_alcohol_max;
        println!(
            "root r{} t{} lp {} p {}/{} f {}/{} hl {} coins {} | raw_win {:.3} win_delta {:.3} win {:.3} bust {:.3} span {:.3}",
            st.round, st.turn_in_round, st.lp, st.player_alcohol, pm, st.fam_alcohol, fm,
            st.hand_limit, st.coins, c.raw_win_value(st.coins), c.win_delta(),
            c.win_value(st.coins), c.bust_value(), c.span()
        );
        for &(p, f, checks) in &[
            (0, 0, 0u32),
            (1, 1, 0),
            (1, 1, 1),
            (1, 1, 3),
            (pm / 2, fm / 2, 0),
            (pm - 4, 1, 0),
            (pm - 2, 1, 0),
            (pm - 1, 1, 0),
            (pm - 1, fm - 1, 0),
        ] {
            let mut leaf = empty_leaf(p, pm, f, fm, st.coins);
            leaf.hand.active[0] = checks;
            let s = c.next_turn_state(&leaf, FRESH_SHELVES[0].0);
            let u = c.value(LeafOutcome::Continue, &leaf);
            let _ = s;
            println!(
                "  continue p {p:2}/{pm} f {f:2}/{fm} checks {checks}: U {u:.3} (single-shelf heads {} )",
                {
                    let h = c.heads_on(&c.next_turn_state(&leaf, FRESH_SHELVES[0].0));
                    format!("vr {:.3} pc {:.3} pnd {:.3}", h.v_round, h.p_clear, h.p_nd)
                }
            );
        }
        let wl = LeafState {
            outcome: LeafOutcome::WinNow { overkill: false },
            you: PlayerInput { alcohol: 0, max: pm },
            femme: PlayerInput { alcohol: fm, max: fm },
            coins: st.coins,
            gauge: 0,
            hand: LeafHand::default(),
        };
        println!(
            "  WinNow leaf (Femme at max, coins root) U {:.3}; Bust leaf U {:.3}",
            c.value(LeafOutcome::WinNow { overkill: false }, &wl),
            c.value(LeafOutcome::Bust, &empty_leaf(pm, pm, 0, fm, st.coins))
        );
    }

    // ---- 2. Fresh-shelf spread over real turn-start states ----
    {
        let mut st = ChallengeState::new(&data, 20000);
        let mut last_key = (0usize, 0u16);
        let mut dev = [0.0f64; 4];
        let mut dev_mid2 = 0.0f64;
        let mut range_u = Vec::new();
        let mut range_pc = Vec::new();
        let mut cnt = 0usize;
        let mut steps = 0usize;
        while cnt < 30 && steps < 9000 && !st.is_terminal() {
            if st.phase == Phase::BoardReroll && (st.round, st.turn_in_round) != last_key {
                last_key = (st.round, st.turn_in_round);
                let c0 = CriticLeaf::new(&data, &st, &net);
                let mut us = [0.0f64; 4];
                let mut pcs = [0.0f64; 4];
                for (i, &(shelf, _)) in ALL_SHELVES.iter().enumerate() {
                    let mut s = st.clone();
                    s.glass_drinks = shelf;
                    s.belief = pukey_sim::BoardBelief::from_dealt(shelf);
                    s.glass_intact = [true; 3];
                    s.glass_opened = [false; 3];
                    s.glass_mult = [1; 3];
                    let h = c0.heads_on(&s);
                    us[i] = u_continue(hv(&h));
                    pcs[i] = h.p_clear;
                }
                let all4 = 0.05 * us[0] + 0.45 * us[1] + 0.45 * us[2] + 0.05 * us[3];
                let mid2 = 0.5 * us[1] + 0.5 * us[2];
                for i in 0..4 {
                    dev[i] += (us[i] - all4).abs();
                }
                dev_mid2 += (mid2 - all4).abs();
                range_u.push(us.iter().cloned().fold(f64::MIN, f64::max) - us.iter().cloned().fold(f64::MAX, f64::min));
                range_pc.push(pcs.iter().cloned().fold(f64::MIN, f64::max) - pcs.iter().cloned().fold(f64::MAX, f64::min));
                cnt += 1;
            }
            let a = greedy_action(&net, &data, &st);
            st.step(&data, a);
            steps += 1;
        }
        let mean = |v: &Vec<f64>| v.iter().sum::<f64>() / v.len().max(1) as f64;
        println!(
            "shelf spread over {cnt} real turn-start states: mean U range {:.3} (max {:.3}), mean p_clear range {:.4}",
            mean(&range_u), range_u.iter().cloned().fold(0.0, f64::max), mean(&range_pc)
        );
        println!(
            "  mean |U - avg4|: shelf 000 {:.3} | 001 {:.3} | 011 {:.3} | 111 {:.3} | mean of 001+011 {:.3}",
            dev[0] / cnt as f64, dev[1] / cnt as f64, dev[2] / cnt as f64, dev[3] / cnt as f64, dev_mid2 / cnt as f64
        );
    }

    // ---- 3. Synthetic vs real next-turn states ----
    {
        let mut st = ChallengeState::new(&data, 20000);
        let mut prev_root: Option<(ChallengeState, u16, usize)> = None;
        let mut d_vrds = Vec::new();
        let mut d_vr = Vec::new();
        let mut d_pc = Vec::new();
        let mut d_pnd = Vec::new();
        let mut d_u = Vec::new();
        let mut max_pc = 0f64;
        let mut steps = 0usize;
        while d_u.len() < 80 && steps < 20000 && !st.is_terminal() {
            if st.phase == Phase::SelectGlass || st.phase == Phase::TrickPhase {
                let need_new = match &prev_root {
                    Some((_, t, r)) => *t != st.turn_in_round || *r != st.round,
                    None => true,
                };
                if need_new {
                    prev_root = Some((st.clone(), st.turn_in_round, st.round));
                }
            }
            if st.phase == Phase::BoardReroll {
                if let Some((root, t, r)) = prev_root.clone() {
                    if st.round == r && st.turn_in_round > t {
                        let critic = CriticLeaf::new(&data, &root, &net);
                        let leaf = LeafState {
                            outcome: LeafOutcome::Continue,
                            you: PlayerInput { alcohol: st.player_alcohol, max: st.player_alcohol_max },
                            femme: PlayerInput { alcohol: st.fam_alcohol, max: st.fam_alcohol_max },
                            coins: st.coins,
                            gauge: st.fam_rule_gauge,
                            hand: real_to_leaf_hand(&st),
                        };
                        let h_real = critic.heads_on(&st);
                        let mut acc = [0.0f64; 4];
                        for &(shelf, w) in FRESH_SHELVES.iter() {
                            let s = critic.next_turn_state(&leaf, shelf);
                            let h = critic.heads_on(&s);
                            acc[0] += w * h.v_rounds;
                            acc[1] += w * h.v_round;
                            acc[2] += w * h.p_clear;
                            acc[3] += w * h.p_nd;
                        }
                        d_vrds.push((h_real.v_rounds - acc[0]).abs());
                        d_vr.push((h_real.v_round - acc[1]).abs());
                        let dpc = (h_real.p_clear - acc[2]).abs();
                        max_pc = max_pc.max(dpc);
                        d_pc.push(dpc);
                        d_pnd.push((h_real.p_nd - acc[3]).abs());
                        let ur = 5.0 * 0.99 * h_real.v_round + 0.5 * h_real.v_rounds + 25.0 * h_real.p_clear + 6.0 * h_real.p_nd;
                        d_u.push((ur - u_continue((acc[0] as f32, acc[1] as f32, acc[2] as f32, acc[3] as f32))).abs());
                        prev_root = None;
                    }
                }
            }
            if st.is_terminal() {
                break;
            }
            let a = greedy_action(&net, &data, &st);
            st.step(&data, a);
            steps += 1;
        }
        let mean = |v: &Vec<f64>| v.iter().sum::<f64>() / v.len().max(1) as f64;
        println!(
            "synthetic vs real next-turn states ({} pairs): mean |d| vrds {:.2} vr {:.4} p_clear {:.4} (max {:.4}) p_nd {:.4} | U {:.3}",
            d_u.len(), mean(&d_vrds), mean(&d_vr), mean(&d_pc), max_pc, mean(&d_pnd), mean(&d_u)
        );
    }

    // ---- 4. Timing ----
    {
        let mut st = ChallengeState::new(&data, 9200000);
        assert!(advance_until(&net, &data, &mut st, 400, |s| {
            s.phase == Phase::BoardReroll && s.turn_in_round >= 2
        }));
        let t = Instant::now();
        let c = CriticLeaf::new(&data, &st, &net);
        let _ = c.span();
        let _ = c.win_delta();
        let setup_ms = t.elapsed().as_secs_f64() * 1e3;
        let (n0, ns0) = c.eval_stats();
        println!(
            "setup (span + win_delta, 12 critic forwards): {:.1} ms; one critic forward: {:.0} us",
            setup_ms, ns0 as f64 / n0.max(1) as f64 / 1000.0
        );
        let base = empty_leaf(1, st.player_alcohol_max, 1, st.fam_alcohol_max, st.coins);
        let iters = 60u32;
        let t = Instant::now();
        for i in 0..iters {
            let mut leaf = base.clone();
            leaf.you.alcohol = (i % 5) as i32;
            leaf.coins = st.coins + i as i32;
            std::hint::black_box(c.value(LeafOutcome::Continue, &leaf));
        }
        let per_us = t.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
        let (n1, _) = c.eval_stats();
        let t = Instant::now();
        for _ in 0..1000 {
            std::hint::black_box(c.value(LeafOutcome::Continue, &base));
        }
        let hit_us = t.elapsed().as_secs_f64() * 1e6 / 1000.0;
        println!(
            "Continue value uncached: {:.0} us/leaf ({} forwards per leaf = {} shelves); cache hit {:.2} us",
            per_us,
            (n1 - n0) / iters as u64,
            FRESH_SHELVES.len(),
            hit_us
        );
    }

    // ---- 5. Critic calibration on real turn-start states ----
    {
        let mut n = 0usize;
        let mut sum_vr = 0.0f64;
        let mut sum_won = 0.0f64;
        for seed in [20000u64, 20007, 9200000] {
            let mut st = ChallengeState::new(&data, seed);
            let mut won = std::collections::HashSet::new();
            let mut rows: Vec<(usize, f64)> = Vec::new();
            let mut last_key = (0usize, 0u16);
            let mut steps = 0usize;
            while !st.is_terminal() && steps < 12000 {
                if st.phase == Phase::BoardReroll && (st.round, st.turn_in_round) != last_key {
                    last_key = (st.round, st.turn_in_round);
                    let c = CriticLeaf::new(&data, &st, &net);
                    rows.push((st.round, c.heads_on(&st).v_round));
                }
                if st.phase == Phase::SoulShop && !st.shop_is_lose {
                    won.insert(st.round);
                }
                if let Phase::Terminal { cleared: true } = st.phase {
                    won.insert(st.round);
                }
                let a = greedy_action(&net, &data, &st);
                st.step(&data, a);
                steps += 1;
            }
            for (r, vr) in rows {
                n += 1;
                sum_vr += vr;
                if won.contains(&r) {
                    sum_won += 1.0;
                }
            }
        }
        println!(
            "real turn-start states (3 seeds): n {n}, mean critic v_round {:.4}, actual round win rate {:.4}",
            sum_vr / n as f64, sum_won / n as f64
        );
        let _ = W_BUST_NONFATAL;
    }

    // ---- 6. Synthetic-observation cache (also alone with `critic_probe cache`) ----
    run_cache_bench(&data, &net);
}
