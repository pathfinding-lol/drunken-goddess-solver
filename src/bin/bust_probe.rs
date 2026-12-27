//! Probe for solver bust-probability exposure (idea Z4 in `docs/IDEAS_PUKEY_STRATEGY_V3.md`).
//!
//! Plays greedy-actor episodes and, at single-slot `SelectGlass` picks with at least two legal
//! slots (normal, Bell or Pukey Kiss picks; normal shelf belief, no Heaven-or-Hell worlds),
//! compares the solver's best pick with the actor's pick under the default cards + margin 0.01
//! gate: how many picks would be overridden, and among those how often the solver's pick has a
//! higher immediate bust probability than the actor's slot (the "win more often but bust more
//! often" case a bust-risk gate would reject).
//!
//! Usage: `bust_probe [--seeds 20000:1] [--max-picks 200] [--show 25]`

use pukey_engine::cpu_infer::CpuNet;
use pukey_engine::select_greedy_action;
use pukey_sim::{Action, ChallengeState, GameData, Phase, NUM_ACTIONS, OBS_DIM};
use reflux_solver::campaign::hand_leaf::HandValues;
use reflux_solver::campaign::reflux::{build_turn_input, CampaignTurnValue};
use reflux_solver::solver::{self, PickMode};
use reflux_solver::value::ContinuationCache;
use reflux_solver::value_model::ValueNet;
use std::path::Path;
use std::time::Instant;

const MODEL: &str = "reference/pukey-ai/release-v9/model.pukey";
const MARGIN: f64 = 0.01;

fn greedy(net: &CpuNet, data: &GameData, st: &ChallengeState) -> usize {
    let mut obs = [0.0f32; OBS_DIM];
    let mut mask = [false; NUM_ACTIONS];
    let mut lp = [0.0f32; NUM_ACTIONS];
    st.write_obs(data, &mut obs);
    st.legal_action_mask(data, &mut mask);
    net.infer_actor_one_tls(&obs, &mask, &mut lp);
    let a = select_greedy_action(&lp, &mask);
    if a < NUM_ACTIONS && mask[a] {
        a
    } else {
        mask.iter().position(|&ok| ok).unwrap_or(0)
    }
}

#[derive(Default)]
struct Totals {
    eligible: u64,
    examined: u64,
    overrides: u64,
    bust_hi_001: u64,
    bust_hi_002: u64,
    deltas: Vec<f64>,
    dp_over: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn run_seed(
    data: &GameData,
    net: &CpuNet,
    value_net: &ValueNet,
    hand_values: Option<&HandValues>,
    cont: &ContinuationCache,
    seed: u64,
    max_picks: usize,
    totals: &mut Totals,
    show: &mut usize,
) {
    let mut st = ChallengeState::new(data, seed);
    let mut mask = [false; NUM_ACTIONS];
    while !st.is_terminal() && (totals.examined as usize) < max_picks {
        st.legal_action_mask(data, &mut mask);
        let legal: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(a, &ok)| ok.then_some(a))
            .collect();
        let action = if legal.len() == 1 {
            legal[0]
        } else {
            let actor_idx = greedy(net, data, &st);
            if st.phase == Phase::SelectGlass && st.double_fist_remaining == 0 && legal.len() >= 2 {
                let all_slots = legal.iter().all(
                    |&a| matches!(Action::from_index(a), Some(Action::SelectGlass(s)) if s < 3),
                );
                if all_slots {
                    if let Some(input) = build_turn_input(data, &st) {
                        if input.worlds.is_none() {
                            examine_pick(
                                data,
                                &st,
                                &mask,
                                &input,
                                actor_idx,
                                value_net,
                                hand_values,
                                cont,
                                totals,
                                show,
                            );
                        }
                    }
                }
            }
            actor_idx
        };
        st.step(data, action);
    }
}

#[allow(clippy::too_many_arguments)]
fn examine_pick(
    data: &GameData,
    st: &ChallengeState,
    mask: &[bool; NUM_ACTIONS],
    input: &reflux_solver::campaign::reflux::TurnInput,
    actor_idx: usize,
    value_net: &ValueNet,
    hand_values: Option<&HandValues>,
    cont: &ContinuationCache,
    totals: &mut Totals,
    show: &mut usize,
) {
    totals.eligible += 1;
    let actor_slot = match Action::from_index(actor_idx) {
        Some(Action::SelectGlass(s)) if s < 3 && mask[actor_idx] => s,
        _ => return,
    };
    let mode = if st.bell_of_confusion_active {
        PickMode::Bell
    } else if st.pukey_kiss_active {
        PickMode::PukeyKiss
    } else {
        PickMode::Normal
    };
    let value = CampaignTurnValue::new(data, st, value_net, cont)
        .with_card_bonus(0.0)
        .with_hand_values(hand_values);
    let span = value.span();
    if span <= 0.0 {
        return;
    }
    let cands = match solver::pick_candidates(
        &input.cfg,
        input.shelf,
        input.revealed,
        &value,
        &input.opts,
        &input.init,
        mode,
    ) {
        Ok(c) => c,
        Err(_) => return,
    };
    let Some(best) = cands.first() else {
        return;
    };
    let Some(actor_c) = cands
        .iter()
        .find(|c| c.slots.len() == 1 && c.slots[0] == actor_slot)
    else {
        return;
    };
    totals.examined += 1;
    let dp = (best.ev - actor_c.ev) / span;
    if best.ev - actor_c.ev > MARGIN * span + 1e-12 {
        totals.overrides += 1;
        let delta = best.bust - actor_c.bust;
        totals.deltas.push(delta);
        totals.dp_over.push(dp);
        if delta > 0.01 {
            totals.bust_hi_001 += 1;
        }
        if delta > 0.02 {
            totals.bust_hi_002 += 1;
        }
        if *show > 0 {
            *show -= 1;
            println!(
                "over r={} t={} lp={} p={}/{} f={}/{} dp={:.4} solver_slot={:?} actor_slot={} ev_s={:.5} ev_a={:.5} bust_s={:.4} bust_a={:.4} win_s={:.4} win_a={:.4} delta_bust={:+.4}",
                st.round,
                st.turn_in_round,
                st.lp,
                st.player_alcohol,
                st.player_alcohol_max,
                st.fam_alcohol,
                st.fam_alcohol_max,
                dp,
                best.slots,
                actor_slot,
                best.ev,
                actor_c.ev,
                best.bust,
                actor_c.bust,
                best.win_now,
                actor_c.win_now,
                delta
            );
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut seeds = "20000:1".to_string();
    let mut max_picks = 200usize;
    let mut show = 25usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seeds" => {
                i += 1;
                seeds = args[i].clone();
            }
            "--max-picks" => {
                i += 1;
                max_picks = args[i].parse().expect("--max-picks");
            }
            "--show" => {
                i += 1;
                show = args[i].parse().expect("--show");
            }
            "-h" | "--help" => {
                println!("bust_probe [--seeds 20000:1] [--max-picks 200] [--show 25]");
                return;
            }
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let (start, count) = seeds.split_once(':').expect("--seeds START:COUNT");
    let start: u64 = start.parse().expect("seed start");
    let count: u64 = count.parse().expect("seed count");
    let data = GameData::load_embedded().expect("data");
    let net = CpuNet::load_pukey(Path::new(MODEL)).expect("model");
    let value_net = ValueNet::load_default().expect("value model");
    let hand_values = HandValues::load_default().ok();
    let cont = ContinuationCache::new();
    let t0 = Instant::now();
    let mut totals = Totals::default();
    for seed in start..start + count {
        run_seed(
            &data,
            &net,
            &value_net,
            hand_values.as_ref(),
            &cont,
            seed,
            max_picks,
            &mut totals,
            &mut show,
        );
    }
    totals
        .deltas
        .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = totals.deltas.len();
    let mean = if n > 0 {
        totals.deltas.iter().sum::<f64>() / n as f64
    } else {
        0.0
    };
    let median = if n > 0 {
        if n % 2 == 1 {
            totals.deltas[n / 2]
        } else {
            0.5 * (totals.deltas[n / 2 - 1] + totals.deltas[n / 2])
        }
    } else {
        0.0
    };
    let dp_mean = if n > 0 {
        totals.dp_over.iter().sum::<f64>() / n as f64
    } else {
        0.0
    };
    let dp_max = totals.dp_over.iter().cloned().fold(0.0f64, f64::max);
    println!(
        "SUMMARY seeds={seeds} eligible={} examined={} overrides={} (margin={MARGIN}) bust_delta_gt_0.01={} bust_delta_gt_0.02={} mean_delta={:+.4} median_delta={:+.4} mean_dp={:.4} max_dp={:.4} elapsed_s={:.1}",
        totals.eligible,
        totals.examined,
        totals.overrides,
        totals.bust_hi_001,
        totals.bust_hi_002,
        mean,
        median,
        dp_mean,
        dp_max,
        t0.elapsed().as_secs_f64()
    );
}
