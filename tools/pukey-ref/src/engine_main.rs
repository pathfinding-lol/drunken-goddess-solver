//! Vendored main-branch engine (vendor/pukey-sim, vendor/pukey-engine, vendor/pukey-blas; fixed Ver.1.0.2 rules).

use crate::{AgentKind, Args, EpRow};
use anyhow::Result;
use pukey_engine_main::cpu_infer::CpuNet;
use pukey_engine_main::search::{LeafCache, select_action_for_distill_cached};
use pukey_sim_main::{Action, ChallengeState, GameData, NUM_ACTIONS, OBS_DIM, Phase};
use rayon::prelude::*;
use std::time::Instant;

fn will_cheer(st: &ChallengeState, act: usize) -> bool {
    match (st.phase, Action::from_index(act)) {
        (Phase::TrickPhase, Some(Action::UseBreakthrough(_))) => true,
        (Phase::SelectGlass, Some(Action::SelectGlass(_))) => st.double_fist_remaining != 2,
        _ => false,
    }
}

pub fn run_episodes(args: &Args) -> Result<Vec<EpRow>> {
    let data = GameData::load_embedded()?;
    let net = CpuNet::load_pukey(&args.model)?;
    let rows: Vec<EpRow> = (0..args.episodes)
        .into_par_iter()
        .map(|ep| {
            let seed = args.seed + ep as u64;
            let t0 = Instant::now();
            let mut st = ChallengeState::new(&data, seed);
            let mut cache = LeafCache::new();
            let mut obs = [0.0f32; OBS_DIM];
            let mut mask = [false; NUM_ACTIONS];
            let mut lp = [0.0f32; NUM_ACTIONS];
            let mut decisions = 0usize;
            let mut turns = 0usize;
            while !st.is_terminal() {
                st.legal_action_mask(&data, &mut mask);
                let mut legal_cnt = 0usize;
                let mut single = 0usize;
                for (a, &ok) in mask.iter().enumerate() {
                    if ok {
                        single = a;
                        legal_cnt += 1;
                        if legal_cnt > 1 {
                            break;
                        }
                    }
                }
                let action = if legal_cnt == 1 {
                    single
                } else if args.agent == AgentKind::Search {
                    select_action_for_distill_cached(&data, &net, &st, &mut cache).action
                } else {
                    st.write_obs(&data, &mut obs);
                    net.infer_actor_one_tls(&obs, &mask, &mut lp);
                    pukey_engine_main::select_greedy_action(&lp, &mask)
                };
                if will_cheer(&st, action) {
                    turns += 1;
                }
                st.step(&data, action);
                decisions += 1;
            }
            let cleared = matches!(st.phase, Phase::Terminal { cleared: true });
            EpRow {
                seed,
                cleared,
                zero_death: cleared && st.total_busts == 0,
                round_reached: st.round,
                lp: st.lp,
                max_lp: st.max_lp,
                total_busts: st.total_busts,
                decisions,
                turns,
                wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
            }
        })
        .collect();
    Ok(rows)
}
