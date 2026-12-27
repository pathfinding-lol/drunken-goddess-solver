//! Probe for the macro-phase critic lookahead (`src/campaign/macro_leaf.rs`), diagnostics only.
//!
//! Plays `--seeds <start>:<count>` episodes (default `20000:1`) with the greedy actor and, at
//! every `BoardReroll` / `DiscardExcess` / `FamRuleSuggest` / `SoulShop` state with at least two
//! legal actions, compares the actor's action with the macro critic (`MacroCritic::decide`).
//! Prints per phase: decisions, actor != best count, override counts at several margins, delta
//! quantiles, action pairs, and timing. The actor's own action is always played (baseline
//! trajectory); the probe only measures what the lookahead would change.
use pukey_engine::cpu_infer::CpuNet;
use pukey_sim::{ChallengeState, GameData, Phase, NUM_ACTIONS, OBS_DIM};
use reflux_solver::campaign::macro_leaf::{MacroCritic, MACRO_ALL};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

const PHASE_NAMES: [&str; 4] = ["board", "discard", "fam", "shop"];
const MARGINS: [f64; 5] = [0.1, 0.2, 0.3, 0.5, 1.0];

fn greedy_action(net: &CpuNet, data: &GameData, st: &ChallengeState) -> usize {
    let mut obs = [0.0f32; OBS_DIM];
    let mut mask = [false; NUM_ACTIONS];
    let mut lp = [0.0f32; NUM_ACTIONS];
    st.write_obs(data, &mut obs);
    st.legal_action_mask(data, &mut mask);
    net.infer_actor_one_tls(&obs, &mask, &mut lp);
    let a = pukey_engine::select_greedy_action(&lp, &mask);
    if a < NUM_ACTIONS && mask[a] {
        a
    } else {
        mask.iter().position(|&ok| ok).unwrap_or(0)
    }
}

#[derive(Default)]
struct Stats {
    decisions: u64,
    disagree: u64,
    overrides: [u64; 5],
    deltas: Vec<f64>,
    pairs: HashMap<(usize, usize), u64>,
    decide_nanos: u64,
    forwards: u64,
    forward_nanos: u64,
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() {
    let mut spec = "20000:1".to_string();
    let mut bench = false;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--seeds" && i + 1 < args.len() {
            spec = args[i + 1].clone();
            i += 2;
        } else if args[i] == "--bench" {
            bench = true;
            i += 1;
        } else {
            i += 1;
        }
    }
    let (start, count) = spec
        .split_once(':')
        .and_then(|(a, b)| Some((a.parse::<u64>().ok()?, b.parse::<u64>().ok()?)))
        .unwrap_or_else(|| {
            eprintln!("bad --seeds '{spec}', using 20000:1");
            (20000, 1)
        });

    let data = GameData::load_embedded().expect("data");
    let net = std::sync::Arc::new(
        CpuNet::load_pukey(Path::new("reference/pukey-ai/release-v9/model.pukey")).expect("model"),
    );
    let mut mc = MacroCritic::new(net.clone());
    if bench {
        // Single-forward vs batched critic timing on real states (diagnostics only).
        let mut obs_flat: Vec<f32> = Vec::new();
        let mut st = ChallengeState::new(&data, 20000);
        let mut steps = 0;
        while !st.is_terminal() && steps < 4000 && obs_flat.len() < 64 * OBS_DIM {
            let mut obs = [0.0f32; OBS_DIM];
            st.write_obs(&data, &mut obs);
            obs_flat.extend_from_slice(&obs);
            let a = greedy_action(&net, &data, &st);
            st.step(&data, a);
            steps += 1;
        }
        let n = obs_flat.len() / OBS_DIM;
        let mut sc = pukey_engine::cpu_infer::CpuScratch::new();
        let one = |net: &CpuNet, sc: &mut pukey_engine::cpu_infer::CpuScratch| {
            let t0 = Instant::now();
            let mut acc = 0.0f32;
            for k in 0..n {
                let (a, b, c, d) = net.infer_critic_one(&obs_flat[k * OBS_DIM..(k + 1) * OBS_DIM], sc);
                acc += a + b + c + d;
            }
            (t0.elapsed().as_nanos() as f64 / n as f64, acc)
        };
        let (ns_one, acc_one) = one(&net, &mut sc);
        let (ns_one2, _) = one(&net, &mut sc);
        let mut v = vec![0.0f32; n];
        let mut pr = vec![0.0f32; n];
        let mut pc = vec![0.0f32; n];
        let mut pnd = vec![0.0f32; n];
        let t0 = Instant::now();
        net.infer_batch_critic_seq(&obs_flat, n, &mut v, &mut pr, &mut pc, &mut pnd);
        let ns_batch = t0.elapsed().as_nanos() as f64 / n as f64;
        let t0 = Instant::now();
        net.infer_batch_critic_seq(&obs_flat, n, &mut v, &mut pr, &mut pc, &mut pnd);
        let ns_batch2 = t0.elapsed().as_nanos() as f64 / n as f64;
        let acc_batch: f32 = (0..n).map(|k| v[k] + pr[k] + pc[k] + pnd[k]).sum();
        println!(
            "bench n={n}: single {:.0} / {:.0} ns per forward; batch {:.0} / {:.0} ns per forward; checksum diff {:.5}",
            ns_one, ns_one2, ns_batch, ns_batch2, (acc_one - acc_batch).abs()
        );
        return;
    }
    let mut stats: [Stats; 4] = Default::default();
    let wall = Instant::now();

    for seed in start..start + count {
        let mut st = ChallengeState::new(&data, seed);
        let mut steps = 0usize;
        while !st.is_terminal() && steps < 200_000 {
            let mut mask = [false; NUM_ACTIONS];
            st.legal_action_mask(&data, &mut mask);
            let legal: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
            let actor = if legal.len() == 1 {
                legal[0]
            } else {
                greedy_action(&net, &data, &st)
            };
            if legal.len() > 1 {
                let pi = match st.phase {
                    Phase::BoardReroll => Some(0),
                    Phase::DiscardExcess => Some(1),
                    Phase::FamRuleSuggest => Some(2),
                    Phase::SoulShop => Some(3),
                    _ => None,
                };
                if let Some(pi) = pi {
                    let (f0, n0) = mc.eval_stats();
                    let t0 = Instant::now();
                    let d = mc.decide(&data, &st, MACRO_ALL, actor, 0.0);
                    let el = t0.elapsed().as_nanos() as u64;
                    let (f1, n1) = mc.eval_stats();
                    if let Some(d) = d {
                        let s = &mut stats[pi];
                        s.decisions += 1;
                        s.decide_nanos += el;
                        s.forwards += f1 - f0;
                        s.forward_nanos += n1 - n0;
                        if d.best != d.actor {
                            s.disagree += 1;
                            s.deltas.push(d.delta());
                            for (mi, m) in MARGINS.iter().enumerate() {
                                if d.overrides(*m) {
                                    s.overrides[mi] += 1;
                                }
                            }
                            *s.pairs.entry((d.actor, d.best)).or_insert(0) += 1;
                        }
                    }
                }
            }
            st.step(&data, actor);
            steps += 1;
        }
        let cleared = matches!(st.phase, Phase::Terminal { cleared: true });
        println!(
            "seed {seed}: steps {steps} round {} lp {} cleared {} total_busts {}",
            st.round, st.lp, cleared, st.total_busts
        );
    }

    println!("wall {:.1} s", wall.elapsed().as_secs_f64());
    println!(
        "{:<8} {:>6} {:>12} {:>8} {:>8} {:>8} {:>8} {:>8}  {:>9} {:>8} {:>8} | {:>8} {:>7} {:>8}",
        "phase",
        "dec",
        "actor!=best",
        "ovr@0.1",
        "ovr@0.2",
        "ovr@0.3",
        "ovr@0.5",
        "ovr@1.0",
        "mean_d",
        "p50_d",
        "p90_d",
        "us/dec",
        "fwd/dec",
        "ns/fwd"
    );
    for (pi, s) in stats.iter().enumerate() {
        let mut d = s.deltas.clone();
        d.sort_by(|a, b| a.total_cmp(b));
        let mean = if d.is_empty() {
            f64::NAN
        } else {
            d.iter().sum::<f64>() / d.len() as f64
        };
        let us_dec = if s.decisions > 0 {
            s.decide_nanos as f64 / s.decisions as f64 / 1000.0
        } else {
            0.0
        };
        let fwd_dec = if s.decisions > 0 {
            s.forwards as f64 / s.decisions as f64
        } else {
            0.0
        };
        let ns_fwd = if s.forwards > 0 {
            s.forward_nanos as f64 / s.forwards as f64
        } else {
            0.0
        };
        println!(
            "{:<8} {:>6} {:>12} {:>8} {:>8} {:>8} {:>8} {:>8}  {:>9.3} {:>8.3} {:>8.3} | {:>8.1} {:>7.2} {:>8.0}",
            PHASE_NAMES[pi],
            s.decisions,
            s.disagree,
            s.overrides[0],
            s.overrides[1],
            s.overrides[2],
            s.overrides[3],
            s.overrides[4],
            mean,
            quantile(&d, 0.50),
            quantile(&d, 0.90),
            us_dec,
            fwd_dec,
            ns_fwd
        );
    }
    for (pi, s) in stats.iter().enumerate() {
        if s.pairs.is_empty() {
            continue;
        }
        let mut pairs: Vec<((usize, usize), u64)> = s.pairs.iter().map(|(k, v)| (*k, *v)).collect();
        pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        pairs.truncate(8);
        let txt: Vec<String> = pairs.iter().map(|((a, b), n)| format!("{a}->{b}:{n}")).collect();
        println!("{} actor->best pairs: {}", PHASE_NAMES[pi], txt.join(" "));
    }
    let (fc, fnanos) = mc.eval_stats();
    println!(
        "critic forwards total {fc}, {:.0} ns/forward",
        if fc > 0 { fnanos as f64 / fc as f64 } else { 0.0 }
    );
}
