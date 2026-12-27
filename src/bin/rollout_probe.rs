//! Probe for gated paired CRN rollouts (`src/campaign/rollout_gate.rs`), diagnostics only.
//!
//! Plays `--seeds <start>:<count>` episodes (default `20000:2`) with the greedy actor and
//! records the decision profile a rollout gate would see: decisions per phase, single-slot
//! `SelectGlass` picks with at least two legal slots, how many of them happen at `lp == 0` and
//! `lp == 1`, and the cost of `RolloutGate::compare_slots` at `k = 2` and `k = --k` (default 4)
//! on up to `--sample` sampled picks per episode. The actor's own action is always played, so
//! the probe only measures the baseline trajectory.
//!
//! Usage: `rollout_probe [--seeds 20000:2] [--jobs 1] [--sample 8] [--k 4]`

use pukey_engine::cpu_infer::CpuNet;
use pukey_sim::{Action, ChallengeState, GameData, Phase, NUM_ACTIONS, OBS_DIM};
use reflux_solver::campaign::rollout_gate::RolloutGate;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

const MODEL: &str = "reference/pukey-ai/release-v9/model.pukey";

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

fn phase_idx(p: Phase) -> usize {
    match p {
        Phase::BoardReroll => 0,
        Phase::TrickPhase => 1,
        Phase::SelectGlass => 2,
        Phase::DiscardExcess => 3,
        Phase::FamRuleSuggest => 4,
        Phase::SoulShop => 5,
        Phase::Terminal { .. } => 6,
    }
}

#[derive(Default)]
struct Sample {
    lp: i32,
    k: u32,
    diff: f64,
    ms: f64,
    steps: f64,
    ext_ms: f64,
}

#[derive(Default)]
struct SeedOut {
    seed: u64,
    decisions: u64,
    wall_ms: f64,
    multi: [u64; 6],
    picks_multi: u64,
    lp0: u64,
    lp1: u64,
    lp2: u64,
    double_fist_first: u64,
    samples: Vec<Sample>,
}

fn run_seed(data: &GameData, net: &Arc<CpuNet>, seed: u64, sample_max: usize, k_big: u32) -> SeedOut {
    let t0 = Instant::now();
    let mut gate = RolloutGate::new(Arc::clone(net));
    let mut out = SeedOut {
        seed,
        ..Default::default()
    };
    let mut st = ChallengeState::new(data, seed);
    let mut mask = [false; NUM_ACTIONS];
    while !st.is_terminal() {
        st.legal_action_mask(data, &mut mask);
        let legal: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(a, &ok)| ok.then_some(a))
            .collect();
        let action = if legal.len() == 1 {
            legal[0]
        } else {
            out.multi[phase_idx(st.phase)] += 1;
            if st.phase == Phase::SelectGlass {
                let all_slots = legal
                    .iter()
                    .all(|&a| matches!(Action::from_index(a), Some(Action::SelectGlass(s)) if s < 3));
                if all_slots && st.double_fist_remaining > 0 && st.first_player_pick.is_none() {
                    out.double_fist_first += 1;
                } else if all_slots {
                    out.picks_multi += 1;
                    if st.lp <= 0 {
                        out.lp0 += 1;
                    } else if st.lp == 1 {
                        out.lp1 += 1;
                    } else {
                        out.lp2 += 1;
                    }
                    // Sample every 8th pick, up to `sample_max` per episode.
                    if (out.picks_multi - 1) % 8 == 0 && out.samples.len() < sample_max {
                        let slots: Vec<usize> = legal
                            .iter()
                            .filter_map(|&a| match Action::from_index(a) {
                                Some(Action::SelectGlass(s)) => Some(s),
                                _ => None,
                            })
                            .collect();
                        if slots.len() >= 2 {
                            let sseed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ out.picks_multi;
                            let e0 = Instant::now();
                            let p = gate
                                .compare_slots(data, &st, slots[0], slots[1], 2, sseed)
                                .expect("pick state");
                            let ext = e0.elapsed().as_secs_f64() * 1000.0;
                            out.samples.push(Sample {
                                lp: st.lp,
                                k: 2,
                                diff: p.mean_diff,
                                ms: p.nanos as f64 / 1e6,
                                steps: if p.pairs > 0 {
                                    p.steps as f64 / (2 * p.pairs) as f64
                                } else {
                                    0.0
                                },
                                ext_ms: ext,
                            });
                            let e0 = Instant::now();
                            let p = gate
                                .compare_slots(data, &st, slots[0], slots[1], k_big, sseed)
                                .expect("pick state");
                            let ext = e0.elapsed().as_secs_f64() * 1000.0;
                            out.samples.push(Sample {
                                lp: st.lp,
                                k: k_big,
                                diff: p.mean_diff,
                                ms: p.nanos as f64 / 1e6,
                                steps: if p.pairs > 0 {
                                    p.steps as f64 / (2 * p.pairs) as f64
                                } else {
                                    0.0
                                },
                                ext_ms: ext,
                            });
                        }
                    }
                }
            }
            greedy_action(net, data, &st)
        };
        st.step(data, action);
        out.decisions += 1;
    }
    out.wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut seeds_s = String::from("20000:2");
    let mut jobs = 1usize;
    let mut sample = 8usize;
    let mut k_big: u32 = 4;
    let mut i = 0;
    while i < args.len() {
        let need = |i: usize| -> String {
            args.get(i + 1)
                .unwrap_or_else(|| panic!("missing value for {}", args[i]))
                .clone()
        };
        match args[i].as_str() {
            "--seeds" => {
                seeds_s = need(i);
                i += 2;
            }
            "--jobs" => {
                jobs = need(i).parse().expect("--jobs");
                i += 2;
            }
            "--sample" => {
                sample = need(i).parse().expect("--sample");
                i += 2;
            }
            "--k" => {
                k_big = need(i).parse().expect("--k");
                i += 2;
            }
            other => panic!("unknown argument {other}"),
        }
    }
    let (start, count) = match seeds_s.split_once(':') {
        Some((a, b)) => (a.parse::<u64>().expect("seed start"), b.parse::<usize>().expect("seed count")),
        None => (seeds_s.parse::<u64>().expect("seed"), 1),
    };
    let data = GameData::load_embedded().expect("data");
    let net = Arc::new(CpuNet::load_pukey(Path::new(MODEL)).expect("model"));
    let jobs = jobs.max(1).min(count.max(1));
    let next = AtomicUsize::new(0);
    let t0 = Instant::now();
    let mut outs: Vec<SeedOut> = Vec::new();
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..jobs {
            let data = &data;
            let net = &net;
            let next = &next;
            handles.push(s.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= count {
                        break;
                    }
                    local.push(run_seed(data, net, start + idx as u64, sample, k_big));
                }
                local
            }));
        }
        for h in handles {
            outs.extend(h.join().expect("probe thread"));
        }
    });
    outs.sort_by_key(|o| o.seed);
    let total_wall = t0.elapsed().as_secs_f64();

    let mut decisions = 0u64;
    let mut multi = [0u64; 6];
    let (mut picks, mut lp0, mut lp1, mut lp2, mut dff) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut k2_ms = Vec::new();
    let mut kb_ms = Vec::new();
    let mut k2_steps = Vec::new();
    let mut kb_steps = Vec::new();
    let mut k2_diff = Vec::new();
    let mut kb_diff = Vec::new();
    let mut cpu_ms = 0.0f64;
    for o in &outs {
        let dps = o.decisions as f64 / (o.wall_ms / 1000.0).max(1e-9);
        println!(
            "seed={} decisions={} wall_ms={:.0} decisions_per_sec={:.0} picks_multi={} lp0={} lp1={} lp2={} double_fist_first={} multi=[board:{} trick:{} pick:{} discard:{} fam:{} shop:{}] samples={}",
            o.seed, o.decisions, o.wall_ms, dps, o.picks_multi, o.lp0, o.lp1, o.lp2,
            o.double_fist_first, o.multi[0], o.multi[1], o.multi[2], o.multi[3], o.multi[4],
            o.multi[5], o.samples.len() / 2
        );
        decisions += o.decisions;
        for j in 0..6 {
            multi[j] += o.multi[j];
        }
        picks += o.picks_multi;
        lp0 += o.lp0;
        lp1 += o.lp1;
        lp2 += o.lp2;
        dff += o.double_fist_first;
        cpu_ms += o.wall_ms;
        for smp in &o.samples {
            println!(
                "  sample k={} lp={} diff={:+.2} ms={:.1} ext_ms={:.1} steps_per_rollout={:.1}",
                smp.k, smp.lp, smp.diff, smp.ms, smp.ext_ms, smp.steps
            );
            if smp.k == 2 {
                k2_ms.push(smp.ms);
                k2_steps.push(smp.steps);
                k2_diff.push(smp.diff);
            } else {
                kb_ms.push(smp.ms);
                kb_steps.push(smp.steps);
                kb_diff.push(smp.diff);
            }
        }
    }
    let mean = |v: &[f64]| -> f64 {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        }
    };
    let eps = outs.len() as f64;
    println!(
        "SUMMARY seeds={}:{} episodes={} decisions={} decisions_per_sec={:.0} picks_multi={} picks_multi_per_ep={:.1} lp0={} lp1={} lp2={} lp0_per_ep={:.2} lp1_per_ep={:.2} double_fist_first={} multi_board={} multi_trick={} multi_pick={} multi_discard={} multi_fam={} multi_shop={} samples={} k2_ms={:.1} kbig_ms={:.1} kbig={} k2_ext_ms={:.1} steps_rollout_k2={:.1} steps_rollout_kbig={:.1} mean_diff_k2={:.3} mean_diff_kbig={:.3} mean_abs_diff_k2={:.3} wall_s={:.1}",
        start, count, outs.len(), decisions, decisions as f64 / total_wall.max(1e-9), picks,
        picks as f64 / eps.max(1.0), lp0, lp1, lp2, lp0 as f64 / eps.max(1.0),
        lp1 as f64 / eps.max(1.0), dff, multi[0], multi[1], multi[2], multi[3], multi[4],
        multi[5], k2_ms.len(), mean(&k2_ms), mean(&kb_ms), k_big, mean(&k2_ms),
        mean(&k2_steps), mean(&kb_steps), mean(&k2_diff), mean(&kb_diff),
        mean(&k2_diff.iter().map(|d| d.abs()).collect::<Vec<_>>()), total_wall
    );
    let _ = cpu_ms;
}
