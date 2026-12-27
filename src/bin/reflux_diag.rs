//! Paired divergence diagnostic for the hybrid `reflux` agent against the pukey-ai v9 actor.
//!
//! For each seed it plays one episode with the tested agent (default `reflux`) and, at every
//! decision where the agent is asked, also asks a `pukey-policy` actor for its action. Every
//! difference is logged as one JSON line with the full visible state, both actions, the solver
//! EV of both choices, and the immediate (one-step) outcome of both actions on the same state.
//!
//! Usage: reflux_diag --seeds 20000:32 --jobs 8 --out benchmarks/diag/divergences.jsonl
//!                    [--agent reflux]

use pukey_sim::{Action, ChallengeState, GameData, Phase, NUM_ACTIONS};
use rayon::prelude::*;
use reflux_solver::campaign::reflux::{build_turn_input, CampaignTurnValue};
use reflux_solver::campaign::make_agent;
use reflux_solver::solver::{pick_candidates, root_candidates, PickMode, RootAction};
use reflux_solver::value::{ContinuationCache, ContinuationTable};
use reflux_solver::value_model::ValueNet;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

fn brand_action(idx: usize) -> String {
    match Action::from_index(idx) {
        Some(a) => format!("{a:?}"),
        None => format!("unknown({idx})"),
    }
}

fn strip_parens(s: &str) -> &str {
    s.split('(').next().unwrap_or(s)
}

/// Coarse action kind used for matching solver root candidates (`UseCheck(0)` -> `UseCheck`).
fn action_key(idx: usize) -> String {
    strip_parens(&brand_action(idx)).to_string()
}

fn action_to_root(idx: usize) -> Option<RootAction> {
    match Action::from_index(idx)? {
        Action::EndTrickPhase => Some(RootAction::Proceed),
        Action::UseCheck(s) => Some(RootAction::Check { slot: s }),
        Action::UseCoolOff => Some(RootAction::CoolOff),
        Action::UseDemonsBlessing(s) => Some(RootAction::DemonsBlessing { slot: s }),
        Action::UseHeavenOrHell { slot, want_hell } => {
            Some(RootAction::HeavenOrHell { slot, want_hell })
        }
        Action::UseDoubleFist => Some(RootAction::DoubleFist),
        Action::UseBellOfConfusion => Some(RootAction::Bell),
        Action::UseBreakthrough(s) => Some(RootAction::Breakthrough { slot: s }),
        Action::UsePukeyKiss => Some(RootAction::PukeyKiss),
        Action::UseDoping => Some(RootAction::Doping),
        Action::UseResettingShot => Some(RootAction::ResettingShot),
        _ => None,
    }
}

fn pick_mode_of(st: &ChallengeState) -> PickMode {
    if st.double_fist_remaining > 0 {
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
    }
}

fn classify_after(before: &ChallengeState, after: &ChallengeState) -> &'static str {
    let cleared = matches!(after.phase, Phase::Terminal { cleared: true });
    if after.round > before.round
        || cleared
        || (matches!(after.phase, Phase::SoulShop) && !after.shop_is_lose)
    {
        return "win";
    }
    if after.lp < before.lp
        || matches!(after.phase, Phase::Terminal { cleared: false })
        || (matches!(after.phase, Phase::SoulShop) && after.shop_is_lose)
    {
        return "bust";
    }
    if after.turn_in_round == 1
        && after.player_alcohol == 0
        && after.fam_alcohol == 0
        && after.round == before.round
    {
        return "draw";
    }
    "continue"
}

struct ForkResult {
    kind: &'static str,
    round: usize,
    lp: i32,
    p_alc: i32,
    p_max: i32,
    f_alc: i32,
    f_max: i32,
    w: Option<f64>,
}

fn w_of(
    cache: &mut HashMap<(i32, i32), ContinuationTable>,
    round: usize,
    lp: i32,
    p_alc: i32,
    p_max: i32,
    f_alc: i32,
    f_max: i32,
) -> Option<f64> {
    if p_max <= 0 || f_max <= 0 {
        return None;
    }
    let key = (p_max, f_max);
    let table = cache
        .entry(key)
        .or_insert_with(|| ContinuationTable::compute(p_max, f_max));
    let w = table.get(p_alc, f_alc);
    if w.is_finite() {
        Some(w)
    } else {
        let _ = (round, lp);
        None
    }
}

fn fork_after(
    data: &GameData,
    st: &ChallengeState,
    action: usize,
    wcache: &mut HashMap<(i32, i32), ContinuationTable>,
) -> ForkResult {
    let mut after = st.clone();
    after.step(data, action);
    let kind = classify_after(st, &after);
    let w = if kind == "continue" || kind == "draw" {
        w_of(
            wcache,
            after.round,
            after.lp,
            after.player_alcohol,
            after.player_alcohol_max,
            after.fam_alcohol,
            after.fam_alcohol_max,
        )
    } else {
        None
    };
    ForkResult {
        kind,
        round: after.round,
        lp: after.lp,
        p_alc: after.player_alcohol,
        p_max: after.player_alcohol_max,
        f_alc: after.fam_alcohol,
        f_max: after.fam_alcohol_max,
        w,
    }
}

fn fork_json(f: &ForkResult) -> Value {
    json!({
        "kind": f.kind,
        "round": f.round,
        "lp": f.lp,
        "p_alc": f.p_alc,
        "p_max": f.p_max,
        "f_alc": f.f_alc,
        "f_max": f.f_max,
        "w": f.w,
    })
}

fn run_seed(data: &GameData, seed: u64, agent_name: &str) -> (Vec<Value>, Value) {
    let t0 = Instant::now();
    let mut agent = make_agent(agent_name, None).expect("tested agent builds");
    let mut actor = make_agent("pukey-policy", None).expect("actor builds");
    let vnet = ValueNet::load_default().expect("value model");
    let cont = ContinuationCache::new();
    let mut wcache: HashMap<(i32, i32), ContinuationTable> = HashMap::new();

    let mut st = ChallengeState::new(data, seed);
    let mut mask = [false; NUM_ACTIONS];
    let mut step = 0usize;
    let mut divergences = 0usize;
    let mut events: Vec<Value> = Vec::new();
    let mut first_divergence = true;

    while !st.is_terminal() {
        st.legal_action_mask(data, &mut mask);
        let legal: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
        if legal.len() == 1 {
            st.step(data, legal[0]);
            step += 1;
            continue;
        }
        let agent_action = agent.act(data, &st);
        let actor_action = actor.act(data, &st);

        if agent_action != actor_action {
            divergences += 1;
            let phase = format!("{:?}", st.phase);
            let mut mode_str = String::from("none");
            let mut solver_best: Option<String> = None;
            let mut solver_best_slots: Option<Vec<usize>> = None;
            let mut ev_agent: Option<f64> = None;
            let mut ev_actor: Option<f64> = None;
            let mut ev_best: Option<f64> = None;
            let mut span: Option<f64> = None;
            let mut win_value: Option<f64> = None;
            let mut bust_value: Option<f64> = None;
            let mut actor_in_best: Option<bool> = None;

            if let Some(input) = build_turn_input(data, &st) {
                let cval = CampaignTurnValue::new(data, &st, &vnet, &cont);
                let wv = cval.win_value();
                let bv = cval.bust_value();
                win_value = Some(wv);
                bust_value = Some(bv);
                span = Some(wv - bv);
                match st.phase {
                    Phase::SelectGlass => {
                        let mode = pick_mode_of(&st);
                        mode_str = format!("{mode:?}");
                        if let Ok(cands) = pick_candidates(
                            &input.cfg,
                            input.shelf,
                            input.revealed,
                            &cval,
                            &input.opts,
                            &input.init,
                            mode,
                        ) {
                            if let Some(best) = cands.first() {
                                ev_best = Some(best.ev);
                                solver_best = Some(format!("{:?}", best.slots));
                                solver_best_slots = Some(best.slots.clone());
                            }
                            let slot_of = |idx: usize| -> Option<usize> {
                                match Action::from_index(idx) {
                                    Some(Action::SelectGlass(s)) => Some(s),
                                    _ => None,
                                }
                            };
                            let pair_mode = matches!(
                                mode,
                                PickMode::DoubleFist { remaining, first }
                                    if remaining >= 2 || first.is_none()
                            );
                            let ev_for_slot = |slot: usize| -> Option<f64> {
                                if pair_mode {
                                    cands
                                        .iter()
                                        .filter(|c| c.slots.contains(&slot))
                                        .map(|c| c.ev)
                                        .fold(None, |acc: Option<f64>, ev| match acc {
                                            Some(a) if a >= ev => Some(a),
                                            _ => Some(ev),
                                        })
                                } else {
                                    cands
                                        .iter()
                                        .find(|c| c.slots == vec![slot])
                                        .map(|c| c.ev)
                                }
                            };
                            if let Some(s) = slot_of(agent_action) {
                                ev_agent = ev_for_slot(s);
                            }
                            if let Some(s) = slot_of(actor_action) {
                                ev_actor = ev_for_slot(s);
                                if pair_mode {
                                    actor_in_best = cands
                                        .first()
                                        .map(|c| c.slots.contains(&s));
                                }
                            }
                            if ev_agent.is_none() {
                                ev_agent = ev_best;
                            }
                        }
                    }
                    Phase::TrickPhase => {
                        mode_str = "trick".to_string();
                        if let Ok(cands) = root_candidates(
                            &input.cfg,
                            input.shelf,
                            input.revealed,
                            &cval,
                            &input.opts,
                            &input.init,
                        ) {
                            if let Some((best, ev)) = cands.first() {
                                ev_best = Some(*ev);
                                solver_best = Some(format!("{best:?}"));
                            }
                            let ev_of = |idx: usize| -> Option<f64> {
                                let ra = action_to_root(idx)?;
                                cands
                                    .iter()
                                    .find(|(d, _)| d.action == ra)
                                    .map(|(_, e)| *e)
                            };
                            ev_agent = ev_of(agent_action);
                            ev_actor = ev_of(actor_action);
                            if ev_agent.is_none() {
                                ev_agent = ev_best;
                            }
                        }
                    }
                    _ => {}
                }
            }

            let fa = fork_after(data, &st, actor_action, &mut wcache);
            let fb = fork_after(data, &st, agent_action, &mut wcache);

            let dists: Vec<Vec<[f64; 2]>> = (0..3)
                .map(|slot| {
                    st.belief
                        .slot_drink_distribution(slot)
                        .iter()
                        .enumerate()
                        .filter(|(_, &p)| p > 0.0)
                        .map(|(d, &p)| [d as f64, p as f64])
                        .collect()
                })
                .collect();
            let hand: Vec<Value> = st
                .hand
                .iter()
                .map(|c| {
                    json!({
                        "kind": format!("{:?}", c.kind),
                        "remain": c.remain_turns,
                        "sealed": c.sealed,
                    })
                })
                .collect();

            let ev = json!({
                "type": "divergence",
                "seed": seed,
                "step": step,
                "round": st.round,
                "turn": st.turn_in_round,
                "lp": st.lp,
                "max_lp": st.max_lp,
                "total_busts": st.total_busts,
                "phase": phase,
                "p_alc": st.player_alcohol,
                "p_max": st.player_alcohol_max,
                "f_alc": st.fam_alcohol,
                "f_max": st.fam_alcohol_max,
                "coins": st.coins,
                "gauge": st.fam_rule_gauge,
                "rules": st.active_fam_rules,
                "player_level": st.player_level,
                "xp": st.total_battle_xp,
                "hand": hand,
                "opened": st.glass_opened,
                "mult": st.glass_mult,
                "glass_drinks": st.glass_drinks,
                "dists": dists,
                "mode": mode_str,
                "actor_action": {"idx": actor_action, "name": brand_action(actor_action), "key": action_key(actor_action)},
                "agent_action": {"idx": agent_action, "name": brand_action(agent_action), "key": action_key(agent_action)},
                "solver_best": solver_best,
                "solver_best_slots": solver_best_slots,
                "ev_best": ev_best,
                "ev_agent": ev_agent,
                "ev_actor": ev_actor,
                "actor_in_best": actor_in_best,
                "span": span,
                "win_value": win_value,
                "bust_value": bust_value,
                "first_of_episode": first_divergence,
                "fork_actor": fork_json(&fa),
                "fork_agent": fork_json(&fb),
            });
            events.push(ev);
            first_divergence = false;
        }

        st.step(data, agent_action);
        step += 1;
    }

    let cleared = matches!(st.phase, Phase::Terminal { cleared: true });
    let episode = json!({
        "type": "episode",
        "seed": seed,
        "agent": agent_name,
        "cleared": cleared,
        "round": st.round,
        "lp": st.lp,
        "max_lp": st.max_lp,
        "total_busts": st.total_busts,
        "decisions": step,
        "divergences": divergences,
        "wall_ms": t0.elapsed().as_secs_f64() * 1000.0,
    });
    (events, episode)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut seeds = String::from("20000:8");
    let mut jobs = 0usize;
    let mut out = String::from("benchmarks/diag/divergences.jsonl");
    let mut agent = String::from("reflux");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seeds" if i + 1 < args.len() => {
                seeds = args[i + 1].clone();
                i += 2;
            }
            "--jobs" if i + 1 < args.len() => {
                jobs = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out = args[i + 1].clone();
                i += 2;
            }
            "--agent" if i + 1 < args.len() => {
                agent = args[i + 1].clone();
                i += 2;
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    let (start, count) = match seeds.split_once(':') {
        Some((a, b)) => (
            a.parse::<u64>().unwrap_or(0),
            b.parse::<u64>().unwrap_or(0),
        ),
        None => {
            eprintln!("--seeds must be <start>:<count>");
            std::process::exit(2);
        }
    };
    if count == 0 {
        eprintln!("--seeds count must be >= 1");
        std::process::exit(2);
    }
    let data = GameData::load_embedded().expect("embedded data");
    let jobs = if jobs == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        jobs
    };
    let t0 = Instant::now();
    eprintln!("reflux_diag: seeds {start}..{} agent={agent} jobs={jobs}", start + count);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs)
        .build()
        .expect("rayon pool");
    let seeds_vec: Vec<u64> = (start..start + count).collect();
    let results: Vec<(Vec<Value>, Value)> = pool.install(|| {
        seeds_vec
            .par_iter()
            .map(|&seed| run_seed(&data, seed, &agent))
            .collect()
    });
    let mut results = results;
    results.sort_by_key(|(_, ep)| ep["seed"].as_u64().unwrap_or(0));
    let file = File::create(&out).unwrap_or_else(|e| {
        eprintln!("cannot create {out}: {e}");
        std::process::exit(1);
    });
    let mut w = BufWriter::new(file);
    let mut total_div = 0u64;
    for (events, ep) in &results {
        for e in events {
            writeln!(w, "{}", serde_json::to_string(e).unwrap()).expect("write event");
            total_div += 1;
        }
        writeln!(w, "{}", serde_json::to_string(ep).unwrap()).expect("write episode");
    }
    w.flush().expect("flush");
    let wall = t0.elapsed().as_secs_f64();
    let clears = results
        .iter()
        .filter(|(_, ep)| ep["cleared"].as_bool().unwrap_or(false))
        .count();
    println!(
        "DIAG agent={agent} seeds={start}:{count} episodes={} divergences={total_div} episodes_with_divergences={} clears={clears} wall_s={wall:.1} out={out}",
        results.len(),
        results
            .iter()
            .filter(|(_, ep)| ep["divergences"].as_u64().unwrap_or(0) > 0)
            .count()
    );
}
