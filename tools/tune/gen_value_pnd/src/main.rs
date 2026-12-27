//! Dataset generator for the two-head rest-of-run value model (`p_clear` + `p_nd`).
//!
//! Copy of `tools/tune/gen_value_data` with one extra label per row:
//!   - `<name>.pnd`  rows x 1 byte: per-row `p_nd` = 1 iff the episode cleared all 99 rounds
//!     AND the final `total_busts` equals `total_busts` at this row (zero further busts from
//!     this point). (`p_clear` stays label byte 0 of `<name>.labels`; the 4-byte `.labels`
//!     layout is unchanged.)
//!   - Rows are sampled at every `SelectGlass` / `TrickPhase` entry (pick-phase states only),
//!     with the per-row round and `total_busts` stored for the label.
//!
//! Plays seeded 99-round Challenge episodes on the simulator this crate is built against
//! (`gen_value_data` = vendored fixed-rule pukey-sim; `gen_value_data_v8` = v8-champion
//! pukey-sim) with the pukey-ai actor weights passed by `--model` (greedy, optional epsilon
//! exploration), records the `ValueFeatures` vector at the start of every turn, and labels each
//! row with:
//!   - `clear`:      1 if the episode cleared all 99 rounds, else 0
//!   - `round_win`:  1 if the player won the round the row belongs to, else 0
//!   - `episode`:    index of the episode (0-based) for grouped train/val splits
//!
//! Match the weights to the simulator: the fixed-rule simulator needs pukey-ai v9-student
//! (`reference/pukey-ai/release-v9/model.pukey`); the v8-champion simulator needs
//! `reference/pukey-ai/release-v8/model.pukey` (the observation layout changed after v8).
//!
//! Output files (under `--out`, default `tools/tune/data`):
//!   <name>.f32       rows x 72 f32 little-endian features
//!   <name>.labels    rows x 4 bytes: [clear u8, round_win u8, episode u16 LE]
//!   <name>.meta.json dataset metadata (feature spec, seeds, label balance, per-episode summary)
//!
//! Usage (fixed-rule simulator, v9-student actor):
//!   gen_value_data --out tools/tune/data --name value_v2 --episodes 160 --seed 9700000 \
//!                  --model reference/pukey-ai/release-v9/model.pukey --jobs 8 --epsilon 0.05

use anyhow::{Context, Result, bail};
use pukey_engine::cpu_infer::CpuNet;
use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS, OBS_DIM, Phase};
use rayon::prelude::*;
// Share the exact feature extractor with the solver crate without building the whole crate
// (the solver workstream may be mid-edit). `include_str!` inside value_model.rs resolves
// relative to that file, so `models/value_v1.rvw` is still found.
#[allow(dead_code)]
#[path = "../../../../src/value_model.rs"]
mod value_model;
use value_model::{
    VALUE_FEATURE_DIM, VALUE_FEATURE_NAMES, VALUE_FEATURE_SPEC, ValueFeatures,
};
use serde::Serialize;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

struct Args {
    out_dir: PathBuf,
    name: String,
    episodes: u64,
    seed: u64,
    model: PathBuf,
    jobs: usize,
    epsilon: f64,
}

fn parse_args() -> Result<Args> {
    let mut out = Args {
        out_dir: PathBuf::from("tools/tune/data"),
        name: "value_v2".into(),
        episodes: 160,
        seed: 9_700_000,
        model: PathBuf::from("reference/pukey-ai/release-v9/model.pukey"),
        jobs: std::thread::available_parallelism()
            .map(|n| n.get().min(12))
            .unwrap_or(4),
        epsilon: 0.0,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut val = |name: &str| -> Result<String> {
            it.next().with_context(|| format!("missing value for {name}"))
        };
        match k.as_str() {
            "--out" => out.out_dir = PathBuf::from(val("--out")?),
            "--name" => out.name = val("--name")?,
            "--episodes" => out.episodes = val("--episodes")?.parse()?,
            "--seed" => out.seed = val("--seed")?.parse()?,
            "--model" => out.model = PathBuf::from(val("--model")?),
            "--jobs" => out.jobs = val("--jobs")?.parse::<usize>()?.max(1),
            "--epsilon" => out.epsilon = val("--epsilon")?.parse()?,
            "--help" | "-h" => {
                println!(
                    "gen_value_data [--out DIR] [--name NAME] [--episodes N] [--seed S] [--model PATH] [--jobs N] [--epsilon P]"
                );
                std::process::exit(0);
            }
            other => bail!("unknown argument: {other}"),
        }
    }
    if out.episodes == 0 {
        bail!("--episodes must be at least 1");
    }
    if out.episodes > u16::MAX as u64 {
        bail!("--episodes must fit in u16 for the dataset format");
    }
    if !(0.0..=0.5).contains(&out.epsilon) {
        bail!("--epsilon must be in 0..=0.5");
    }
    Ok(out)
}

#[derive(Serialize, Clone)]
struct EpisodeOut {
    episode: u16,
    seed: u64,
    cleared: bool,
    round_reached: usize,
    lp: i32,
    max_lp: i32,
    total_busts: u16,
    decisions: usize,
    rows: usize,
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// One episode: returns its summary and the sampled rows `(features, round, label_round_win)`.
/// `label_round_win` is filled after the episode ends.
fn run_episode(
    data: &GameData,
    net: &CpuNet,
    ep: u16,
    seed: u64,
    epsilon: f64,
) -> Result<(EpisodeOut, Vec<ValueFeatures>, Vec<u16>, Vec<u8>)> {
    let mut st = ChallengeState::new(data, seed);
    let mut obs = [0.0f32; OBS_DIM];
    let mut mask = [false; NUM_ACTIONS];
    let mut lp = [0.0f32; NUM_ACTIONS];
    let mut decisions = 0usize;
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;

    let mut feats: Vec<ValueFeatures> = Vec::with_capacity(3200);
    let mut rounds: Vec<u16> = Vec::with_capacity(3200);
    let mut busts: Vec<u16> = Vec::with_capacity(3200);
    let mut last_key: Option<(usize, u16, u8, u8)> = None;

    while !st.is_terminal() {
        // Pick-phase rows only: sample once at each SelectGlass / TrickPhase entry (states at
        // the post-pick gate are SelectGlass / next-turn phases). Card plays inside a
        // TrickPhase keep the same key, so one row per entry is recorded.
        if matches!(st.phase, Phase::SelectGlass | Phase::TrickPhase) {
            let ph = if matches!(st.phase, Phase::TrickPhase) { 0u8 } else { 1u8 };
            let key = (
                st.round,
                st.turn_in_round,
                ph,
                u8::from(st.first_player_pick.is_some()),
            );
            if last_key != Some(key) {
                last_key = Some(key);
                feats.push(ValueFeatures::from_state(data, &st));
                rounds.push(st.round as u16);
                busts.push(st.total_busts);
            }
        }

        let action = if epsilon > 0.0 && (xorshift64(&mut rng) as f64 / u64::MAX as f64) < epsilon {
            st.legal_action_mask(data, &mut mask);
            let legal: Vec<usize> = (0..NUM_ACTIONS).filter(|&i| mask[i]).collect();
            if legal.is_empty() {
                bail!("ep {ep}: no legal action at phase {:?}", st.phase);
            }
            legal[(xorshift64(&mut rng) as usize) % legal.len()]
        } else {
            st.write_obs(data, &mut obs);
            st.legal_action_mask(data, &mut mask);
            net.infer_actor_one_tls(&obs, &mask, &mut lp);
            pukey_engine::select_greedy_action(&lp, &mask)
        };
        st.step(data, action);
        decisions += 1;
        if decisions > 200_000 {
            bail!("ep {ep}: episode exceeded 200000 decisions (stuck?)");
        }
    }

    let cleared = matches!(st.phase, Phase::Terminal { cleared: true });
    let final_round = st.round as u16;
    let labels: Vec<u16> = rounds
        .iter()
        .map(|&r| {
            let won = if cleared { true } else { r < final_round };
            u16::from(won)
        })
        .collect();
    // Per-row p_nd label: cleared with zero further busts after this row.
    let pnd_rows: Vec<u8> = busts
        .iter()
        .map(|&b| u8::from(cleared && st.total_busts == b))
        .collect();

    let out = EpisodeOut {
        episode: ep,
        seed,
        cleared,
        round_reached: st.round,
        lp: st.lp,
        max_lp: st.max_lp,
        total_busts: st.total_busts,
        decisions,
        rows: feats.len(),
    };
    Ok((out, feats, labels, pnd_rows))
}

#[derive(Serialize)]
struct Meta {
    name: String,
    format: &'static str,
    feature_spec: &'static str,
    feature_dim: usize,
    feature_names: &'static [&'static str],
    policy: String,
    model: String,
    seed_start: u64,
    episodes: u64,
    rows: usize,
    decisions: usize,
    clears: usize,
    clear_rate: f64,
    label_clear_mean: f64,
    zero_deaths: usize,
    zero_death_rate: f64,
    label_pnd_mean: f64,
    label_round_win_mean: f64,
    epsilon: f64,
    files: Files,
    per_episode: Vec<EpisodeOut>,
}

#[derive(Serialize)]
struct Files {
    features_f32: String,
    labels_u8x4: String,
    pnd_u8: String,
}

/// Human-readable policy label for the dataset metadata, derived from the weight path and
/// exploration rate so the fixed-rule (v9) and v8-champion runs are never confused.
fn policy_label(model: &std::path::Path, epsilon: f64) -> String {
    let s = model.to_string_lossy().replace('\\', "/");
    let weights = if s.contains("release-v9") || s.contains("v9") {
        "pukey-ai v9-student actor"
    } else if s.contains("release-v8") || s.contains("v8") {
        "pukey-ai v8 actor"
    } else {
        "pukey-ai actor"
    };
    if epsilon > 0.0 {
        format!("{weights} greedy + epsilon {epsilon:.3} uniform legal")
    } else {
        format!("{weights} greedy")
    }
}

fn main() -> Result<()> {
    let args = parse_args()?;
    // Embedded tables: main uses the fixed-rule data, the v8 build uses v8-champion's own data.
    let data = GameData::load_embedded().context("load simulator data")?;
    if !args.model.exists() {
        bail!("model file not found: {}", args.model.display());
    }
    // Load once up-front to fail fast on a bad model path; each worker loads its own copy
    // because CpuNet holds thread-local scratch state internally.
    let _ = CpuNet::load_pukey(&args.model).context("load pukey model")?;

    std::fs::create_dir_all(&args.out_dir)?;
    let t0 = std::time::Instant::now();

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.jobs)
        .build()?;
    let ep_indices: Vec<u16> = (0..args.episodes as u16).collect();
    let results: Vec<Result<(EpisodeOut, Vec<ValueFeatures>, Vec<u16>, Vec<u8>)>> = pool.install(|| {
        ep_indices
            .par_iter()
            .map(|&ep| {
                let net = CpuNet::load_pukey(&args.model)?;
                let seed = args.seed + ep as u64;
                run_episode(&data, &net, ep, seed, args.epsilon)
            })
            .collect()
    });

    let mut episodes_out: Vec<EpisodeOut> = Vec::with_capacity(results.len());
    let mut all_feats: Vec<f32> = Vec::new();
    let mut all_labels: Vec<u8> = Vec::new();
    let mut all_pnd: Vec<u8> = Vec::new();
    for r in results {
        let (out, feats, round_win, pnd_rows) = r?;
        for ((f, lw), pnd) in feats.iter().zip(round_win.iter()).zip(pnd_rows.iter()) {
            all_feats.extend_from_slice(f.as_slice());
            all_labels.push(u8::from(out.cleared));
            all_labels.push(*lw as u8);
            all_labels.extend_from_slice(&out.episode.to_le_bytes());
            all_pnd.push(*pnd);
        }
        episodes_out.push(out);
    }

    let rows = episodes_out.iter().map(|e| e.rows).sum::<usize>();
    let clears = episodes_out.iter().filter(|e| e.cleared).count();
    let decisions = episodes_out.iter().map(|e| e.decisions).sum::<usize>();
    debug_assert_eq!(all_feats.len(), rows * VALUE_FEATURE_DIM);
    debug_assert_eq!(all_labels.len(), rows * 4);
    debug_assert_eq!(all_pnd.len(), rows);

    let feat_path = args.out_dir.join(format!("{}.f32", args.name));
    let label_path = args.out_dir.join(format!("{}.labels", args.name));
    let pnd_path = args.out_dir.join(format!("{}.pnd", args.name));
    let meta_path = args.out_dir.join(format!("{}.meta.json", args.name));

    {
        let mut w = BufWriter::new(File::create(&feat_path)?);
        let bytes: Vec<u8> = all_feats.iter().flat_map(|v| v.to_le_bytes()).collect();
        w.write_all(&bytes)?;
        w.flush()?;
    }
    std::fs::write(&label_path, &all_labels)?;
    std::fs::write(&pnd_path, &all_pnd)?;

    let clear_mean = all_labels.chunks_exact(4).map(|c| c[0] as f64).sum::<f64>() / rows.max(1) as f64;
    let round_mean = all_labels.chunks_exact(4).map(|c| c[1] as f64).sum::<f64>() / rows.max(1) as f64;
    let pnd_mean = all_pnd.iter().map(|&v| v as f64).sum::<f64>() / rows.max(1) as f64;
    let zero_deaths = episodes_out
        .iter()
        .filter(|e| e.cleared && e.total_busts == 0)
        .count();
    let meta = Meta {
        name: args.name.clone(),
        format: "reflux-value-dataset-v1",
        feature_spec: VALUE_FEATURE_SPEC,
        feature_dim: VALUE_FEATURE_DIM,
        feature_names: &VALUE_FEATURE_NAMES[..],
        policy: policy_label(&args.model, args.epsilon),
        model: args.model.display().to_string(),
        seed_start: args.seed,
        episodes: args.episodes,
        rows,
        decisions,
        clears,
        clear_rate: clears as f64 / args.episodes as f64,
        label_clear_mean: clear_mean,
        label_round_win_mean: round_mean,
        zero_deaths,
        zero_death_rate: zero_deaths as f64 / args.episodes as f64,
        label_pnd_mean: pnd_mean,
        epsilon: args.epsilon,
        files: Files {
            features_f32: feat_path.display().to_string(),
            labels_u8x4: label_path.display().to_string(),
            pnd_u8: pnd_path.display().to_string(),
        },
        per_episode: episodes_out,
    };
    std::fs::write(&meta_path, serde_json::to_string_pretty(&meta)?)?;

    println!(
        "gen_value_pnd: episodes={} clears={}/{} ({:.1}%) zero_deaths={}/{} ({:.1}%) rows={} decisions={} clear_label_mean={:.3} pnd_mean={:.3} round_win_mean={:.3} wall_s={:.1}",
        args.episodes,
        clears,
        args.episodes,
        100.0 * clears as f64 / args.episodes as f64,
        zero_deaths,
        args.episodes,
        100.0 * zero_deaths as f64 / args.episodes as f64,
        rows,
        decisions,
        clear_mean,
        pnd_mean,
        round_mean,
        t0.elapsed().as_secs_f64()
    );
    println!("  features: {} ({:.1} MB)", feat_path.display(), rows as f64 * VALUE_FEATURE_DIM as f64 * 4.0 / 1e6);
    println!("  labels:   {}", label_path.display());
    println!("  pnd:      {}", pnd_path.display());
    println!("  meta:     {}", meta_path.display());
    Ok(())
}
