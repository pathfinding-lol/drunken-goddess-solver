//! Local baseline harness for pukey-ai v8 (AcrylicShrimp/pukey-ai, MIT OR Apache-2.0).
//!
//! Two engines, same metric definitions as pukey-ai's `eval.rs`:
//!   --engine v8    the v8-champion tag crates (code behind the published numbers)
//!   --engine main  the vendored main-branch crates in `vendor/` (fixed Ver.1.0.2 rules)
//! Agents:
//!   --agent policy  greedy actor (write_obs -> legal mask -> actor -> argmax)
//!   --agent search  oracle belief search (select_action_for_distill_cached)

mod engine_main;
mod engine_v8;

use anyhow::{Result, bail};
use serde::Serialize;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineKind {
    V8,
    Main,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentKind {
    Policy,
    Search,
}

#[derive(Clone, Debug, Serialize)]
pub struct EpRow {
    pub seed: u64,
    pub cleared: bool,
    pub zero_death: bool,
    pub round_reached: usize,
    pub lp: i32,
    pub max_lp: i32,
    pub total_busts: u16,
    pub decisions: usize,
    pub turns: usize,
    pub wall_ms: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Summary {
    pub engine: String,
    pub agent: String,
    pub model: String,
    pub seed: u64,
    pub episodes: usize,
    pub clears: usize,
    pub clear_rate: f64,
    pub zero_deaths: usize,
    pub zero_death_rate: f64,
    pub mean_round: f64,
    pub mean_lp: f64,
    pub turns_per_round: f64,
    pub total_turns: usize,
    pub total_decisions: usize,
    pub mean_decisions: f64,
    pub mean_lp_max: f64,
    pub wall_s: f64,
    pub episodes_detail: Vec<EpRow>,
}

pub struct Args {
    pub engine: EngineKind,
    pub agent: AgentKind,
    pub model: PathBuf,
    pub episodes: usize,
    pub seed: u64,
    pub jobs: usize,
    pub json: Option<PathBuf>,
    pub verbose: bool,
}

fn parse_args() -> Result<Args> {
    let mut engine = EngineKind::V8;
    let mut agent = AgentKind::Policy;
    let mut model = PathBuf::from("reference/pukey-ai/release-v8/model.pukey");
    let mut episodes = 1usize;
    let mut seed = 9_200_000u64;
    let mut jobs = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let mut json = None;
    let mut verbose = false;
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut val = |name: &str| -> Result<String> {
            it.next().ok_or_else(|| anyhow::anyhow!("missing value for {name}"))
        };
        match k.as_str() {
            "--engine" => {
                engine = match val("--engine")?.as_str() {
                    "v8" => EngineKind::V8,
                    "main" => EngineKind::Main,
                    other => bail!("unknown engine '{other}' (expected v8 or main)"),
                }
            }
            "--agent" => {
                agent = match val("--agent")?.as_str() {
                    "policy" => AgentKind::Policy,
                    "search" => AgentKind::Search,
                    other => bail!("unknown agent '{other}' (expected policy or search)"),
                }
            }
            "--model" => model = PathBuf::from(val("--model")?),
            "--episodes" => episodes = val("--episodes")?.parse()?,
            "--seed" => seed = val("--seed")?.parse()?,
            "--jobs" => jobs = val("--jobs")?.parse::<usize>()?.max(1),
            "--json" => json = Some(PathBuf::from(val("--json")?)),
            "--verbose" => verbose = true,
            "--help" | "-h" => {
                println!(
                    "pukey-ref --engine v8|main --agent policy|search --model <model.pukey> --episodes N --seed S [--jobs J] [--json out.json] [--verbose]"
                );
                std::process::exit(0);
            }
            other => bail!("unknown argument '{other}'"),
        }
    }
    Ok(Args {
        engine,
        agent,
        model,
        episodes,
        seed,
        jobs,
        json,
        verbose,
    })
}

pub fn summarize(
    engine: &str,
    agent: &str,
    model: &str,
    seed: u64,
    episodes: usize,
    rows: Vec<EpRow>,
    wall_s: f64,
) -> Summary {
    let n = rows.len().max(1) as f64;
    let clears = rows.iter().filter(|r| r.cleared).count();
    let zero_deaths = rows.iter().filter(|r| r.zero_death).count();
    let total_rounds: usize = rows.iter().map(|r| r.round_reached).sum();
    let total_turns: usize = rows.iter().map(|r| r.turns).sum();
    let total_decisions: usize = rows.iter().map(|r| r.decisions).sum();
    let mean_round = total_rounds as f64 / n;
    let mean_lp = rows.iter().map(|r| r.lp as f64).sum::<f64>() / n;
    let mean_lp_max = rows.iter().map(|r| r.max_lp as f64).sum::<f64>() / n;
    Summary {
        engine: engine.to_string(),
        agent: agent.to_string(),
        model: model.to_string(),
        seed,
        episodes,
        clears,
        clear_rate: clears as f64 / n,
        zero_deaths,
        zero_death_rate: zero_deaths as f64 / n,
        mean_round,
        mean_lp,
        turns_per_round: total_turns as f64 / total_rounds.max(1) as f64,
        total_turns,
        total_decisions,
        mean_decisions: total_decisions as f64 / n,
        mean_lp_max,
        wall_s,
        episodes_detail: rows,
    }
}

fn run(args: Args) -> Result<()> {
    let t0 = Instant::now();
    let rows = if args.engine == EngineKind::V8 {
        engine_v8::run_episodes(&args)?
    } else {
        engine_main::run_episodes(&args)?
    };
    let wall_s = t0.elapsed().as_secs_f64();
    let engine = if args.engine == EngineKind::V8 { "v8" } else { "main" };
    let agent = if args.agent == AgentKind::Policy { "policy" } else { "search" };
    let summary = summarize(
        engine,
        agent,
        &args.model.display().to_string(),
        args.seed,
        args.episodes,
        rows,
        wall_s,
    );
    if args.verbose {
        for r in &summary.episodes_detail {
            println!(
                "ep seed={} cleared={} round={} lp={}/{} busts={} decisions={} turns={} wall_s={:.1}",
                r.seed,
                r.cleared,
                r.round_reached,
                r.lp,
                r.max_lp,
                r.total_busts,
                r.decisions,
                r.turns,
                r.wall_ms / 1000.0
            );
        }
    }
    println!(
        "SUMMARY engine={} agent={} seed={} episodes={} clears={}/{} ({:.2}%) zero_death={}/{} ({:.2}%) mean_round={:.2} mean_lp={:.2} turns_per_round={:.2} mean_decisions={:.1} wall_s={:.1}",
        summary.engine,
        summary.agent,
        summary.seed,
        summary.episodes,
        summary.clears,
        summary.episodes,
        100.0 * summary.clear_rate,
        summary.zero_deaths,
        summary.episodes,
        100.0 * summary.zero_death_rate,
        summary.mean_round,
        summary.mean_lp,
        summary.turns_per_round,
        summary.mean_decisions,
        summary.wall_s
    );
    if let Some(path) = &args.json {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(&summary)?)?;
        println!("wrote {}", path.display());
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let jobs = args.jobs;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs)
        .thread_name(|i| format!("pukey-ref-{i}"))
        .build()?;
    pool.install(|| run(args))
}
