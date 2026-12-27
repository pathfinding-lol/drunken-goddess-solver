//! 99-round Challenge campaign layer.
//!
//! This module runs full seeded campaigns on the vendored `pukey-sim` simulator (99 rounds, LP,
//! coins, XP/levels, souls, Femme rules, card draws, shops) so strategies can be compared on the
//! same seeds as pukey-ai's published benchmarks.
//!
//! # Metric definitions (mirrors pukey-ai's `eval.rs` / `summarize`)
//!
//! - `cleared`: the run ended in `Phase::Terminal { cleared: true }` (round 99 won).
//! - `zero_death`: `cleared` and the final `total_busts == 0`.
//! - `round_reached`: the final `ChallengeState::round` (99 when cleared; the round of the loss
//!   otherwise). `mean_round` is its mean over episodes.
//! - `mean_lp`: mean of the final `lp` over episodes.
//! - `turns`: a step counts as a turn when the action triggers the Cheer resolution, exactly like
//!   pukey-ai's `will_cheer`: `UseBreakthrough` in `TrickPhase`, or `SelectGlass` in `SelectGlass`
//!   phase while `double_fist_remaining != 2` (the first pick of a Double-Fist is not counted; the
//!   second pick is).
//! - `turns_per_round`: `total_turns / max(sum(round_reached), 1)` (the same denominator pukey-ai
//!   uses: `sum(rounds)`).
//! - `decisions`: every simulator step, including steps where only one action was legal (pukey-ai's
//!   `fast_forward_eval_ep` also counts those). When exactly one action is legal, the runner
//!   applies it without calling the agent.
//!
//! Seeding: episode `e` uses `seed_start + e`, matching pukey-ai's `base_seed + e as u64`. Episodes
//! are independent, so running with any `jobs` count gives the same per-episode results.

mod agents;
pub mod critic_leaf;
pub mod profile;
pub mod gate_critic;
pub mod hand_leaf;
pub mod macro_leaf;
mod pukey;
pub mod reflux;
pub mod rollout_gate;

use pukey_sim::{Action, ChallengeState, GameData, Phase, NUM_ACTIONS};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;

pub use agents::{HeuristicAgent, RandomAgent};

/// A policy that chooses one legal action index (`0..NUM_ACTIONS`) for the current state.
pub trait Agent {
    fn name(&self) -> &str;
    fn act(&mut self, data: &GameData, st: &ChallengeState) -> usize;
}

/// Result of one seeded 99-round episode.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct EpisodeResult {
    pub seed: u64,
    pub cleared: bool,
    pub zero_death: bool,
    /// Final `ChallengeState::round` (99 when cleared, otherwise the round of the loss).
    pub round_reached: usize,
    pub lp: i32,
    pub max_lp: i32,
    pub total_busts: u16,
    /// Steps that trigger the Cheer resolution (see module docs).
    pub turns: usize,
    /// All simulator steps, including forced single-action steps.
    pub decisions: usize,
    pub wall_ms: f64,
}

/// Aggregate metrics over a batch of seeded episodes (fields and formulas follow pukey-ai's
/// `EvalSummary` / `summarize`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CampaignSummary {
    pub agent: String,
    pub seeds_start: u64,
    pub episodes: u64,
    pub clears: u64,
    pub clear_rate: f64,
    pub zero_deaths: u64,
    pub zero_death_rate: f64,
    pub mean_round: f64,
    pub mean_lp: f64,
    pub turns_per_round: f64,
    pub mean_turns: f64,
    pub mean_decisions: f64,
    pub total_turns: u64,
    pub total_decisions: u64,
    pub wall_s: f64,
    pub episodes_detail: Vec<EpisodeResult>,
}

impl CampaignSummary {
    /// Build a summary from finished episode results (sorted by seed). `wall_s` is the measured
    /// wall-clock time of the batch.
    pub fn from_episodes(
        agent: &str,
        seeds_start: u64,
        wall_s: f64,
        mut episodes_detail: Vec<EpisodeResult>,
    ) -> Self {
        episodes_detail.sort_by_key(|e| e.seed);
        let n = episodes_detail.len();
        let nf = n.max(1) as f64;
        let clears = episodes_detail.iter().filter(|e| e.cleared).count() as u64;
        let zero_deaths = episodes_detail.iter().filter(|e| e.zero_death).count() as u64;
        let total_rounds: u64 = episodes_detail.iter().map(|e| e.round_reached as u64).sum();
        let total_lp: i64 = episodes_detail.iter().map(|e| e.lp as i64).sum();
        let total_turns: u64 = episodes_detail.iter().map(|e| e.turns as u64).sum();
        let total_decisions: u64 = episodes_detail.iter().map(|e| e.decisions as u64).sum();
        CampaignSummary {
            agent: agent.to_string(),
            seeds_start,
            episodes: n as u64,
            clears,
            clear_rate: clears as f64 / nf,
            zero_deaths,
            zero_death_rate: zero_deaths as f64 / nf,
            mean_round: total_rounds as f64 / nf,
            mean_lp: total_lp as f64 / nf,
            turns_per_round: total_turns as f64 / total_rounds.max(1) as f64,
            mean_turns: total_turns as f64 / nf,
            mean_decisions: total_decisions as f64 / nf,
            total_turns,
            total_decisions,
            wall_s,
            episodes_detail,
        }
    }

    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("cannot encode campaign summary: {e}"))
    }
}

/// True when `action` triggers the Cheer resolution in pukey-ai's evaluator (`will_cheer`).
fn action_counts_as_turn(phase: Phase, action: usize, double_fist_remaining: u8) -> bool {
    match (phase, Action::from_index(action)) {
        (Phase::TrickPhase, Some(Action::UseBreakthrough(_))) => true,
        (Phase::SelectGlass, Some(Action::SelectGlass(_))) => double_fist_remaining != 2,
        _ => false,
    }
}

/// Run one seeded 99-round episode. `agent` must return a legal action index whenever more than
/// one action is legal; forced single-action states are stepped directly without asking the agent.
pub fn run_episode(data: &GameData, seed: u64, agent: &mut dyn Agent) -> EpisodeResult {
    let t0 = Instant::now();
    let mut st = ChallengeState::new(data, seed);
    let mut mask = [false; NUM_ACTIONS];
    let mut decisions = 0usize;
    let mut turns = 0usize;
    #[cfg(feature = "action-dump")]
    let mut action_dump = crate::campaign::profile::dump::open(seed);

    while !st.is_terminal() {
        #[cfg(feature = "speed-profile")]
        let t_mask = Instant::now();
        st.legal_action_mask(data, &mut mask);
        #[cfg(feature = "speed-profile")]
        crate::campaign::profile::prof::add_runner_mask(t_mask.elapsed().as_nanos() as u64);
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
        } else {
            #[cfg(feature = "speed-profile")]
            crate::campaign::profile::prof::note_act_call();
            #[cfg(feature = "speed-profile")]
            let t_agent = Instant::now();
            let a = agent.act(data, &st);
            #[cfg(feature = "speed-profile")]
            crate::campaign::profile::prof::add_agent_act(t_agent.elapsed().as_nanos() as u64);
            assert!(
                a < NUM_ACTIONS && mask[a],
                "agent '{}' returned illegal action {a} in phase {:?} (round {}, seed {seed})",
                agent.name(),
                st.phase,
                st.round
            );
            a
        };
        #[cfg(feature = "action-dump")]
        if let Some(d) = action_dump.as_mut() {
            d.push(action);
        }
        if action_counts_as_turn(st.phase, action, st.double_fist_remaining) {
            turns += 1;
        }
        #[cfg(feature = "speed-profile")]
        crate::campaign::profile::prof::note_decision_phase(&st, legal_cnt == 1, action);
        #[cfg(feature = "speed-profile")]
        let t_step = Instant::now();
        st.step(data, action);
        #[cfg(feature = "speed-profile")]
        crate::campaign::profile::prof::add_sim_step(t_step.elapsed().as_nanos() as u64);
        decisions += 1;
    }

    #[cfg(feature = "action-dump")]
    if let Some(d) = action_dump {
        d.finish();
    }
    let elapsed = t0.elapsed();
    #[cfg(feature = "speed-profile")]
    {
        crate::campaign::profile::prof::add_episode_wall(elapsed.as_nanos() as u64);
        crate::campaign::profile::prof::note_decisions(decisions as u64);
    }
    let cleared = matches!(st.phase, Phase::Terminal { cleared: true });
    EpisodeResult {
        seed,
        cleared,
        zero_death: cleared && st.total_busts == 0,
        round_reached: st.round,
        lp: st.lp,
        max_lp: st.max_lp,
        total_busts: st.total_busts,
        turns,
        decisions,
        wall_ms: elapsed.as_secs_f64() * 1000.0,
    }
}

/// Run `episodes` seeded episodes (`seed_start .. seed_start + episodes`) in parallel.
///
/// `make_agent` is called once per episode so every episode gets a fresh agent. `jobs == 0` uses
/// all available cores. Results do not depend on `jobs`.
pub fn run_campaign(
    data: &GameData,
    seed_start: u64,
    episodes: u64,
    make_agent: impl Fn() -> Box<dyn Agent> + Sync + Send,
    jobs: usize,
) -> CampaignSummary {
    let names = make_agent();
    let agent_name = names.name().to_string();
    let wall = Instant::now();
    if episodes == 0 {
        return CampaignSummary::from_episodes(&agent_name, seed_start, 0.0, Vec::new());
    }
    let jobs = if jobs == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        jobs
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs)
        .build()
        .expect("cannot build rayon thread pool");
    let detail: Vec<EpisodeResult> = pool.install(|| {
        (0..episodes)
            .into_par_iter()
            .map(|ep| {
                let mut agent = make_agent();
                run_episode(data, seed_start + ep, agent.as_mut())
            })
            .collect()
    });
    CampaignSummary::from_episodes(&agent_name, seed_start, wall.elapsed().as_secs_f64(), detail)
}

/// Build a campaign agent by name. `model` is forwarded to agents that load weights (ignored by
/// `heuristic` and `random`).
///
/// Extension point: strong agents (`pukey-policy`, `pukey-search`, `reflux`) are registered here
/// by their modules. Until then, unknown names return a clear error.
pub fn make_agent(name: &str, model: Option<&Path>) -> Result<Box<dyn Agent>, String> {
    match name {
        "heuristic" => Ok(Box::new(HeuristicAgent)),
        "random" => Ok(Box::new(RandomAgent::new())),
        "pukey-policy" | "pukey-search" => pukey::make(name, model),
        n if n == "reflux" || n.starts_with("reflux-") => reflux::make(n, model),
        other => Err(format!(
            "unknown campaign agent '{other}' (available: heuristic, random, pukey-policy, pukey-search, reflux)"
        )),
    }
}

/// Run a named agent over `episodes` seeds starting at `seed_start` in parallel.
pub fn run_campaign_named(
    data: &GameData,
    seed_start: u64,
    episodes: u64,
    agent_name: &str,
    model: Option<&Path>,
    jobs: usize,
) -> Result<CampaignSummary, String> {
    // Validate the agent name before starting a long run.
    let _ = make_agent(agent_name, model)?;
    let name_owned = agent_name.to_string();
    let model_owned = model.map(Path::to_path_buf);
    Ok(run_campaign(
        data,
        seed_start,
        episodes,
        move || {
            make_agent(&name_owned, model_owned.as_deref()).expect("agent name was validated")
        },
        jobs,
    ))
}

/// Parse `--seeds <start>:<count>`.
pub fn parse_seeds(spec: &str) -> Result<(u64, u64), String> {
    let (a, b) = spec
        .split_once(':')
        .ok_or_else(|| format!("--seeds must look like <start>:<count>, got '{spec}'"))?;
    if b.contains(':') {
        return Err(format!("--seeds must look like <start>:<count>, got '{spec}'"));
    }
    let start: u64 = a
        .trim()
        .parse()
        .map_err(|_| format!("invalid seed start in --seeds: '{a}'"))?;
    let count: u64 = b
        .trim()
        .parse()
        .map_err(|_| format!("invalid episode count in --seeds: '{b}'"))?;
    if count == 0 {
        return Err("--seeds count must be at least 1".to_string());
    }
    if start.checked_add(count - 1).is_none() {
        return Err("--seeds range overflows u64".to_string());
    }
    Ok((start, count))
}

/// One summary line, close to pukey-ai's evaluation SUMMARY line.
pub fn format_summary(s: &CampaignSummary) -> String {
    format!(
        "SUMMARY agent={} seeds={}:{} episodes={} clears={}/{} ({:.2}%) zero_death={}/{} ({:.2}%) mean_round={:.2} mean_lp={:.2} turns/round={:.2} decisions/ep={:.1} wall_s={:.1}",
        s.agent,
        s.seeds_start,
        s.episodes,
        s.episodes,
        s.clears,
        s.episodes,
        100.0 * s.clear_rate,
        s.zero_deaths,
        s.episodes,
        100.0 * s.zero_death_rate,
        s.mean_round,
        s.mean_lp,
        s.turns_per_round,
        s.mean_decisions,
        s.wall_s
    )
}

/// One per-episode line for `--verbose`.
pub fn format_episode(e: &EpisodeResult) -> String {
    format!(
        "ep seed={} cleared={} round={} lp={}/{} busts={} turns={} decisions={} wall_ms={:.0}",
        e.seed,
        e.cleared,
        e.round_reached,
        e.lp,
        e.max_lp,
        e.total_busts,
        e.turns,
        e.decisions,
        e.wall_ms
    )
}
