//! Temporary probe: how the embedded ValueNet behaves on realistic campaign states (deleted after diagnosis).

use pukey_sim::action::CardKind;
use pukey_sim::state::{HandBuf, HandCard};
use pukey_sim::{Action, ChallengeState, GameData, Phase, NUM_ACTIONS};
use reflux_solver::campaign::make_agent;
use reflux_solver::value_model::ValueNet;
use std::collections::BTreeMap;

// --- copy of reflux.rs turn_start / round_start_state (same synthetic state builder) ---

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

fn round_start_state(data: &GameData, root: &ChallengeState, round: usize, lp: i32, coins: i32) -> ChallengeState {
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
    s.hand = HandBuf::new();
    s
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
}

fn pct(v: &[f64], q: f64) -> f64 {
    if v.is_empty() { return f64::NAN; }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let i = ((s.len() - 1) as f64 * q).round() as usize;
    s[i]
}

fn bucket(round: usize) -> &'static str {
    match round {
        1..=9 => "1-9",
        10..=29 => "10-29",
        30..=59 => "30-59",
        60..=98 => "60-98",
        99.. => "99",
        _ => "?",
    }
}

#[derive(Default)]
struct Bucket {
    n: usize,
    base: Vec<f64>,
    base_nd: Vec<f64>,
    round_up: Vec<f64>,
    round_down: Vec<f64>,
    lp_down: Vec<f64>,
    lp_down_nd: Vec<f64>,
    lp0_n: usize,
    lpgt_n: usize,
    span: Vec<f64>,
    win_gt_bust: usize,
}

#[derive(Default)]
struct Sens {
    p_plus: Vec<f64>,
    p_minus: Vec<f64>,
    f_plus: Vec<f64>,
    f_minus: Vec<f64>,
    w_shift: Vec<f64>,
    check: Vec<f64>,
    df: Vec<f64>,
    co: Vec<f64>,
}

fn main() {
    let data = GameData::load_embedded().expect("data");
    let net = ValueNet::load_default().expect("value net");
    let seeds: [u64; 5] = [20000, 20001, 20002, 20003, 20004];
    let mut buckets: BTreeMap<&'static str, Bucket> = BTreeMap::new();
    let mut by_round: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
    let mut by_round_win_minus_bust: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
    let mut sens = Sens::default();
    let mut flat_counts = [0usize; 4];
    let mut total_states = 0usize;
    let mut round99_spans = Vec::new();
    let mut lp0_win = Vec::new();
    let mut lpgt_win = Vec::new();
    let mut base_vs_round_reached: Vec<(f64, f64, usize, i32)> = Vec::new();
    let mut by_lp: BTreeMap<i32, (Vec<f64>, Vec<f64>, Vec<f64>)> = BTreeMap::new(); // (span, lp_down delta, round_up delta)

    for &seed in &seeds {
        let mut agent = make_agent("pukey-policy", None).expect("actor");
        let mut st = ChallengeState::new(&data, seed);
        let mut mask = [false; NUM_ACTIONS];
        while !st.is_terminal() {
            st.legal_action_mask(&data, &mut mask);
            let legal: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
            if legal.len() == 1 {
                st.step(&data, legal[0]);
                continue;
            }
            if st.phase == Phase::BoardReroll {
                // Sample at every turn-start state.
                total_states += 1;
                let base = net.predict_state(&data, &st);
                let (_, base_nd) = net.predict_state_pair(&data, &st);
                let b = bucket(st.round);
                let total_rounds = data.challenge.rounds.len();
                let ent = buckets.entry(b).or_default();
                ent.n += 1;
                ent.base.push(base);
                ent.base_nd.push(base_nd);
                if st.lp <= 0 { ent.lp0_n += 1; } else { ent.lpgt_n += 1; }
                by_round.entry(b).or_default().push(base);
                base_vs_round_reached.push((base, 0.0, st.round, st.lp));

                // next round start (same lp)
                let win_state = if st.round < total_rounds {
                    Some(round_start_state(&data, &st, st.round + 1, st.lp, st.coins))
                } else { None };
                let win_pred = match &win_state {
                    Some(s) => net.predict_state(&data, s),
                    None => 1.0,
                };
                if let Some(s) = &win_state {
                    let w = net.predict_state(&data, s);
                    ent.round_up.push(w - base);
                    by_round.entry("__delta_round_up").or_default().push(w - base);
                }
                // previous round start
                if st.round > 1 {
                    let s = round_start_state(&data, &st, st.round - 1, st.lp, st.coins);
                    let w = net.predict_state(&data, &s);
                    ent.round_down.push(w - base);
                    by_round.entry("__delta_round_down").or_default().push(w - base);
                }
                // same-round retry with lp-1
                let bust_pred = if st.lp > 0 {
                    let s = round_start_state(&data, &st, st.round, st.lp - 1, st.coins);
                    let w = net.predict_state(&data, &s).clamp(0.0, 1.0);
                    ent.lp_down.push(w - base);
                    let (_, w_nd) = net.predict_state_pair(&data, &s);
                    ent.lp_down_nd.push(w_nd.clamp(0.0, 1.0) - base_nd);
                    if st.round < total_rounds {
                        by_round.entry("__delta_lp_down").or_default().push(w - base);
                    }
                    w
                } else { 0.0 };
                if st.lp > 0 {
                    ent.lpgt_n += 0;
                    // span uses clamped bust (mirrors reflux: bust kept <= 0.95*win)
                    let wv = win_pred;
                    let mut bv = bust_pred;
                    if bv >= wv { bv = (wv * 0.95).max(0.0); }
                    let span = wv - bv;
                    let ent_lp = by_lp.entry(st.lp).or_default();
                    if st.round < total_rounds {
                        ent_lp.0.push(span);
                        ent_lp.1.push(bust_pred - base);
                        ent_lp.2.push(win_pred - base);
                    }
                    if st.round < total_rounds {
                        ent.span.push(span);
                        by_round_win_minus_bust.entry(b).or_default().push(span);
                    } else {
                        round99_spans.push(span);
                    }
                    if span > 0.0 { ent.win_gt_bust += 1; }
                    lpgt_win.push(win_pred);
                } else {
                    lp0_win.push(win_pred);
                }
                if st.round < total_rounds {
                    let _ = &win_state;
                }

                // Sensitivity to in-round position.
                let mut s2 = st.clone();
                if s2.player_alcohol_max > 1 {
                    s2.player_alcohol = (st.player_alcohol + 5).min(st.player_alcohol_max - 1);
                    let d = net.predict_state(&data, &s2) - base;
                    sens.p_plus.push(d);
                    s2 = st.clone();
                    s2.player_alcohol = (st.player_alcohol - 5).max(0);
                    sens.p_minus.push(net.predict_state(&data, &s2) - base);
                }
                if st.fam_alcohol_max > 1 {
                    s2 = st.clone();
                    s2.fam_alcohol = (st.fam_alcohol + 5).min(st.fam_alcohol_max - 1);
                    sens.f_plus.push(net.predict_state(&data, &s2) - base);
                    s2 = st.clone();
                    s2.fam_alcohol = (st.fam_alcohol - 5).max(0);
                    sens.f_minus.push(net.predict_state(&data, &s2) - base);
                }
                // W-like difference: player -3, Femme +3
                s2 = st.clone();
                s2.player_alcohol = (st.player_alcohol - 3).max(0);
                s2.fam_alcohol = (st.fam_alcohol + 3).min((st.fam_alcohol_max - 1).max(0));
                let d = net.predict_state(&data, &s2) - base;
                sens.w_shift.push(d);
                if d.abs() < 0.001 { flat_counts[0] += 1; }
                else if d.abs() < 0.005 { flat_counts[1] += 1; }
                else if d.abs() < 0.01 { flat_counts[2] += 1; }
                else { flat_counts[3] += 1; }

                // Hand card sensitivity (only if we can add a card).
                for (which, card) in [
                    (0, CardKind::Active(reflux_solver::data::T_CHECK as u8)),
                    (1, CardKind::Active(reflux_solver::data::T_DOUBLE_FIST as u8)),
                    (2, CardKind::Active(reflux_solver::data::T_COOL_OFF as u8)),
                ] {
                    s2 = st.clone();
                    let mut cards: Vec<HandCard> = s2.hand.iter().copied().collect();
                    cards.push(HandCard { kind: card, remain_turns: -1, sealed: false });
                    s2.hand = HandBuf::from_slice(&cards);
                    let d = net.predict_state(&data, &s2) - base;
                    match which {
                        0 => sens.check.push(d),
                        1 => sens.df.push(d),
                        _ => sens.co.push(d),
                    }
                }
            }
            let a = agent.act(&data, &st);
            assert!(a < NUM_ACTIONS && mask[a], "illegal actor action {a} in {:?}", st.phase);
            let _ = Action::from_index(a);
            st.step(&data, a);
        }
    }

    println!("samples: {total_states} turn-start states over {} seeds", seeds.len());
    println!();
    println!("## 1. ValueNet level, round progress, life loss, and win-bust span by round bucket");
    println!();
    println!("| bucket | n | mean P(clear) base | mean delta round+1 | mean delta lp-1 | mean win-bust span | span p10 | p50 | p90 | mean p_nd base | mean delta p_nd lp-1 |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for (b, e) in &buckets {
        let sp = &e.span;
        println!(
            "| {} | {} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:+.4} |",
            b, e.n, mean(&e.base), mean(&e.round_up), mean(&e.lp_down),
            mean(sp), pct(sp, 0.1), pct(sp, 0.5), pct(sp, 0.9), mean(&e.base_nd), mean(&e.lp_down_nd)
        );
    }
    let all_span: Vec<f64> = buckets.values().flat_map(|e| e.span.iter().copied()).collect();
    println!();
    println!("All buckets (round < 99, lp > 0): span mean {:.4}, p10 {:.4}, p25 {:.4}, p50 {:.4}, p75 {:.4}, p90 {:.4} (n={})",
        mean(&all_span), pct(&all_span, 0.1), pct(&all_span, 0.25), pct(&all_span, 0.5), pct(&all_span, 0.75), pct(&all_span, 0.9), all_span.len());
    let all_lp_span: Vec<f64> = buckets.values().flat_map(|e| e.span.iter().copied()).collect();
    println!("  share of lp>0 states with span < 0.01: {:.1}%, < 0.02: {:.1}%, < 0.05: {:.1}%",
        100.0 * all_lp_span.iter().filter(|&&x| x < 0.01).count() as f64 / all_lp_span.len().max(1) as f64,
        100.0 * all_lp_span.iter().filter(|&&x| x < 0.02).count() as f64 / all_lp_span.len().max(1) as f64,
        100.0 * all_lp_span.iter().filter(|&&x| x < 0.05).count() as f64 / all_lp_span.len().max(1) as f64);
    println!("  round 99 spans: mean {:.4} (n={})", mean(&round99_spans), round99_spans.len());
    println!();
    println!("Delta tables (mean):");
    for (name, pick) in [
        ("P(clear) round+1 start - base", 0),
        ("P(clear) round-1 start - base", 1),
        ("P(clear) same-round retry lp-1 - base", 2),
    ] {
        print!("  {name}: ");
        for b in ["1-9", "10-29", "30-59", "60-98", "99"] {
            if let Some(e) = buckets.get(b) {
                let v = match pick { 0 => &e.round_up, 1 => &e.round_down, _ => &e.lp_down };
                if !v.is_empty() { print!("{b}: {:+.4} (n={})  ", mean(v), v.len()); }
            }
        }
        println!();
    }
    println!();
    println!("Mean P(clear) at round+1 start: lp==0 states {:.4} (n={}), lp>0 states {:.4} (n={})",
        mean(&lp0_win), lp0_win.len(), mean(&lpgt_win), lpgt_win.len());
    println!();
    println!("## 2. In-round position sensitivity (same state, ValueNet delta)");
    println!();
    let show = |name: &str, v: &[f64]| {
        let neg = v.iter().filter(|&&x| x < 0.0).count();
        let pos = v.iter().filter(|&&x| x > 0.0).count();
        println!("| {name} | {} | {:+.5} | {:+.5} | {:+.5} | {:.1}% / {:.1}% |",
            v.len(), mean(v), pct(v, 0.1), pct(v, 0.9),
            100.0 * neg as f64 / v.len().max(1) as f64, 100.0 * pos as f64 / v.len().max(1) as f64);
    };
    println!("| change | n | mean delta | p10 | p90 | share negative / positive |");
    println!("|---|---:|---:|---:|---:|---:|");
    show("player alcohol +5 (clamped)", &sens.p_plus);
    show("player alcohol -5", &sens.p_minus);
    show("Femme alcohol +5 (clamped)", &sens.f_plus);
    show("Femme alcohol -5", &sens.f_minus);
    show("player -3, Femme +3 (W-like shift)", &sens.w_shift);
    println!();
    let n = sens.w_shift.len().max(1) as f64;
    println!("W-like shift absolute delta distribution: <0.001: {:.1}%, 0.001-0.005: {:.1}%, 0.005-0.01: {:.1}%, >=0.01: {:.1}%",
        100.0 * flat_counts[0] as f64 / n, 100.0 * flat_counts[1] as f64 / n, 100.0 * flat_counts[2] as f64 / n, 100.0 * flat_counts[3] as f64 / n);
    println!();
    println!("## 3. Hand card sensitivity (add one active card at turn start)");
    println!();
    println!("| card added | n | mean delta | p10 | p90 |");
    println!("|---|---:|---:|---:|---:|");
    for (name, v) in [("Check", &sens.check), ("Double-Fist", &sens.df), ("Cool Off", &sens.co)] {
        println!("| {name} | {} | {:+.5} | {:+.5} | {:+.5} |", v.len(), mean(v), pct(v, 0.1), pct(v, 0.9));
    }
    println!();
    println!("## 4. Span and deltas by lives left (round < 99, lp > 0)");
    println!();
    println!("| lp | n | mean span | p10 | p50 | p90 | mean lp-1 delta | mean round+1 delta | share span < 0.01 |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for (lp, (sp, ld, ru)) in &by_lp {
        let smaller = sp.iter().filter(|&&x| x < 0.01).count() as f64 / sp.len().max(1) as f64;
        println!("| {} | {} | {:.4} | {:.4} | {:.4} | {:.4} | {:+.4} | {:+.4} | {:.1}% |",
            lp, sp.len(), mean(sp), pct(sp, 0.1), pct(sp, 0.5), pct(sp, 0.9), mean(ld), mean(ru), 100.0 * smaller);
    }
    println!();
    println!("## 5. Bucket detail: lp=0 vs lp>0 sample counts");
    for (b, e) in &buckets {
        println!("  {b}: n={} lp0={} lp>0={} mean base_span(lp>0)={:.4} win>bust share={:.1}%",
            e.n, e.lp0_n, e.lpgt_n, mean(&e.span), 100.0 * e.win_gt_bust as f64 / e.span.len().max(1) as f64);
    }
    let _ = &base_vs_round_reached;
}
