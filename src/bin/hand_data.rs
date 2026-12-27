//! Turn-start dataset for the learned hand-card value (`models/hand_values.json`).
//!
//! Plays seeded 99-round episodes with the greedy v9 actor and writes one row per turn start
//! (first `BoardReroll` state of each `(round, turn_in_round)`):
//!
//! - 39 hand + headroom features, exactly `campaign::hand_leaf::hand_features` (f32 LE);
//! - label `round_won` (1 if the player won the round the row belongs to), episode, round and
//!   turn index (8 bytes per row: u8 round_won, u8 pad, u16 episode, u16 round, u16 turn).
//!
//! Usage:
//!   hand_data --seeds 20000:128 --seeds 9200000:128 --out tools/tune/data --name handrows \
//!             --jobs 6 --model reference/pukey-ai/release-v9/model.pukey

use pukey_engine::cpu_infer::CpuNet;
use pukey_sim::action::CardKind;
use pukey_sim::{ChallengeState, GameData, Phase, NUM_ACTIONS, OBS_DIM};
use rayon::prelude::*;
use reflux_solver::campaign::hand_leaf::{hand_feature_names, hand_features, HAND_FEATURE_DIM};
use reflux_solver::types::ContinuationLookup;
use reflux_solver::value::ContinuationCache;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct Args {
    seeds: Vec<u64>,
    out_dir: PathBuf,
    name: String,
    jobs: usize,
    model: PathBuf,
    /// Probability of replacing a SelectGlass pick by a uniformly random legal pick.
    pick_noise: f64,
}

fn parse_seeds(s: &str) -> Result<Vec<u64>, String> {
    let (a, b) = s
        .split_once(':')
        .ok_or_else(|| format!("--seeds expects <start>:<count>, got '{s}'"))?;
    let start: u64 = a.trim().parse().map_err(|e| format!("bad seed start '{a}': {e}"))?;
    let count: u64 = b.trim().parse().map_err(|e| format!("bad seed count '{b}': {e}"))?;
    Ok((start..start + count).collect())
}

fn parse_args() -> Result<Args, String> {
    let mut seeds: Vec<u64> = Vec::new();
    let mut out_dir = PathBuf::from("tools/tune/data");
    let mut name = String::from("handrows");
    let mut jobs = 6usize;
    let mut model = PathBuf::from("reference/pukey-ai/release-v9/model.pukey");
    let mut pick_noise = 0.0f64;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let mut val = |what: &str| -> Result<String, String> {
            it.next().ok_or_else(|| format!("missing value for {what}"))
        };
        match a.as_str() {
            "--seeds" => seeds.extend(parse_seeds(&val("--seeds")?)?),
            "--out" => out_dir = PathBuf::from(val("--out")?),
            "--name" => name = val("--name")?,
            "--jobs" => {
                jobs = val("--jobs")?.parse().map_err(|e| format!("bad --jobs: {e}"))?;
                jobs = jobs.max(1);
            }
            "--model" => model = PathBuf::from(val("--model")?),
            "--pick-noise" => {
                pick_noise = val("--pick-noise")?
                    .parse()
                    .map_err(|e| format!("bad --pick-noise: {e}"))?;
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    if seeds.is_empty() {
        return Err("no seeds (use --seeds <start>:<count>)".to_string());
    }
    Ok(Args { seeds, out_dir, name, jobs, model, pick_noise })
}

#[inline]
fn next_u64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_f64(s: &mut u64) -> f64 {
    (next_u64(s) >> 11) as f64 / (1u64 << 53) as f64
}

#[derive(Clone)]
struct Row {
    feats: [f32; HAND_FEATURE_DIM],
    w: f32,
    round_won: u8,
    episode: u16,
    round: u16,
    turn: u16,
}

struct EpisodeOut {
    rows: Vec<Row>,
    cleared: bool,
    rounds_won: usize,
    seed: u64,
}

fn make_row(st: &ChallengeState, cont: &ContinuationCache, episode: u16) -> Row {
    let p_alc = st.player_alcohol;
    let p_max = st.player_alcohol_max.max(1);
    let f_alc = st.fam_alcohol;
    let f_max = st.fam_alcohol_max.max(1);
    let mut hand = reflux_solver::types::LeafHand::default();
    for card in st.hand.iter() {
        match card.kind {
            CardKind::Active(idx) => {
                let t = idx as usize;
                if t < hand.active.len() {
                    hand.active[t] = hand.active[t].saturating_add(1);
                }
            }
            CardKind::DemonsLiver(lvl) => {
                let l = (lvl as usize).saturating_sub(1).min(3);
                hand.livers[l] = hand.livers[l].saturating_add(1);
            }
            CardKind::BadBuzz => hand.buzz = hand.buzz.saturating_add(1),
        }
    }
    let phi = hand_features(&hand, p_alc, p_max, f_alc, f_max);
    let mut feats = [0.0f32; HAND_FEATURE_DIM];
    for (o, x) in feats.iter_mut().zip(phi.iter()) {
        *o = *x as f32;
    }
    let w = cont
        .w(p_max, f_max, p_alc.max(0), f_alc.max(0))
        .clamp(0.0, 1.0) as f32;
    Row {
        feats,
        w,
        round_won: 0,
        episode,
        round: st.round.min(u16::MAX as usize) as u16,
        turn: st.turn_in_round,
    }
}

fn run_episode(
    data: &GameData,
    net: &CpuNet,
    cont: &ContinuationCache,
    seed: u64,
    episode: u16,
    pick_noise: f64,
) -> EpisodeOut {
    let mut rng = seed ^ 0xD1B5_4A32_D192_ED03;
    let mut st = ChallengeState::new(data, seed);
    let mut rows: Vec<Row> = Vec::new();
    let mut won_rounds: Vec<u16> = Vec::new();
    let mut last_turn: Option<(usize, u16)> = None;
    let mut obs = [0.0f32; OBS_DIM];
    let mut mask = [false; NUM_ACTIONS];
    let mut lp = [0.0f32; NUM_ACTIONS];
    let mut steps = 0usize;
    while !st.is_terminal() {
        if st.phase == Phase::BoardReroll {
            let key = (st.round, st.turn_in_round);
            if last_turn != Some(key) {
                last_turn = Some(key);
                rows.push(make_row(&st, cont, episode));
            }
        }
        mask.fill(false);
        st.legal_action_mask(data, &mut mask);
        let legal = mask.iter().filter(|&&b| b).count();
        let action = if legal <= 1 {
            mask.iter().position(|&b| b).unwrap_or(0)
        } else {
            st.write_obs(data, &mut obs);
            net.infer_actor_one_tls(&obs, &mask, &mut lp);
            let mut a = pukey_engine::select_greedy_action(&lp, &mask);
            if !(a < NUM_ACTIONS && mask[a]) {
                a = mask.iter().position(|&b| b).unwrap_or(0);
            }
            if pick_noise > 0.0 && st.phase == Phase::SelectGlass {
                let u = next_f64(&mut rng);
                if u < pick_noise {
                    let k = next_u64(&mut rng) as usize % legal.max(1);
                    a = mask
                        .iter()
                        .enumerate()
                        .filter(|&(_, &b)| b)
                        .nth(k)
                        .map(|(i, _)| i)
                        .unwrap_or(a);
                }
            }
            a
        };
        let prev_round = st.round;
        let res = st.step(data, action);
        if res.round_cleared && prev_round <= u16::MAX as usize {
            won_rounds.push(prev_round as u16);
        }
        steps += 1;
        if steps > 2_000_000 {
            break;
        }
    }
    for row in rows.iter_mut() {
        row.round_won = u8::from(won_rounds.contains(&row.round));
    }
    EpisodeOut {
        rows,
        cleared: matches!(st.phase, Phase::Terminal { cleared: true }),
        rounds_won: won_rounds.len(),
        seed,
    }
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("hand_data: {e}");
        std::process::exit(1);
    }
}

fn real_main() -> Result<(), String> {
    let args = parse_args()?;
    let data = Arc::new(GameData::load_embedded().map_err(|e| format!("data: {e}"))?);
    let net = Arc::new(
        CpuNet::load_pukey(&args.model)
            .map_err(|e| format!("cannot load model {}: {e}", args.model.display()))?,
    );
    let cont = Arc::new(ContinuationCache::new());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.jobs)
        .build()
        .map_err(|e| format!("rayon pool: {e}"))?;
    let total = args.seeds.len();
    let done = AtomicUsize::new(0);
    eprintln!(
        "hand_data: {} episodes, {} jobs, model {}, pick_noise {}",
        total,
        args.jobs,
        args.model.display(),
        args.pick_noise
    );
    let outs: Vec<EpisodeOut> = pool.install(|| {
        args.seeds
            .par_iter()
            .enumerate()
            .map(|(i, &seed)| {
                let ep = u16::try_from(i).map_err(|_| "more than 65535 episodes".to_string())?;
                let out = run_episode(&data, &net, &cont, seed, ep, args.pick_noise);
                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                if n % 8 == 0 || n == total {
                    eprintln!(
                        "[{n}/{total}] seed={} cleared={} rounds_won={} rows={}",
                        seed,
                        out.cleared,
                        out.rounds_won,
                        out.rows.len()
                    );
                }
                Ok(out)
            })
            .collect::<Result<Vec<_>, String>>()
    })?;

    std::fs::create_dir_all(&args.out_dir).map_err(|e| format!("mkdir: {e}"))?;
    let f32_path = args.out_dir.join(format!("{}.f32", args.name));
    let labels_path = args.out_dir.join(format!("{}.labels", args.name));
    let w_path = args.out_dir.join(format!("{}.w", args.name));
    let meta_path = args.out_dir.join(format!("{}.meta.json", args.name));
    let mut f32_out = BufWriter::new(File::create(&f32_path).map_err(|e| format!("create: {e}"))?);
    let mut lbl_out =
        BufWriter::new(File::create(&labels_path).map_err(|e| format!("create: {e}"))?);
    let mut w_out = BufWriter::new(File::create(&w_path).map_err(|e| format!("create: {e}"))?);
    let mut total_rows = 0usize;
    let mut total_clears = 0usize;
    let mut won_rows = 0usize;
    let mut sum_w = 0.0f64;
    let mut card_rows = [0u64; 10];
    let mut liver_rows = 0u64;
    let mut buzz_rows = 0u64;
    let mut sum_cards = 0u64;
    let mut eps_json: Vec<String> = Vec::new();
    for out in &outs {
        total_clears += usize::from(out.cleared);
        total_rows += out.rows.len();
        for row in &out.rows {
            for x in &row.feats {
                f32_out
                    .write_all(&x.to_le_bytes())
                    .map_err(|e| format!("write: {e}"))?;
            }
            let mut lbl = [0u8; 8];
            lbl[0] = row.round_won;
            lbl[2..4].copy_from_slice(&row.episode.to_le_bytes());
            lbl[4..6].copy_from_slice(&row.round.to_le_bytes());
            lbl[6..8].copy_from_slice(&row.turn.to_le_bytes());
            lbl_out.write_all(&lbl).map_err(|e| format!("write: {e}"))?;
            w_out
                .write_all(&row.w.to_le_bytes())
                .map_err(|e| format!("write: {e}"))?;
            won_rows += row.round_won as usize;
            sum_w += f64::from(row.w);
            let mut cards = 0u64;
            for t in 0..10 {
                if row.feats[t] > 0.0 {
                    card_rows[t] += 1;
                    cards += row.feats[t] as u64;
                }
            }
            if row.feats[10] + row.feats[11] + row.feats[12] + row.feats[13] > 0.0 {
                liver_rows += 1;
            }
            if row.feats[14] > 0.0 {
                buzz_rows += 1;
            }
            sum_cards += cards;
        }
        eps_json.push(format!(
            "{{\"episode\":{},\"seed\":{},\"cleared\":{},\"rounds_won\":{},\"rows\":{}}}",
            out.rows.first().map(|r| r.episode).unwrap_or(0),
            out.seed,
            out.cleared,
            out.rounds_won,
            out.rows.len()
        ));
    }
    f32_out.flush().map_err(|e| format!("flush: {e}"))?;
    lbl_out.flush().map_err(|e| format!("flush: {e}"))?;
    w_out.flush().map_err(|e| format!("flush: {e}"))?;

    let names = hand_feature_names();
    let names_json: Vec<String> = names.iter().map(|n| format!("\"{n}\"")).collect();
    let trick_names = [
        "check", "double_fist", "cool_off", "demons_blessing", "bell", "breakthrough", "doping",
        "heaven_or_hell", "pukey_kiss", "resetting_shot",
    ];
    let card_json: Vec<String> = (0..10)
        .map(|t| format!("\"{}\":{}", trick_names[t], card_rows[t]))
        .collect();
    let meta = format!(
        "{{\n \"name\":\"{}\",\n \"seeds\":[{}],\n \"episodes\":{},\n \"jobs\":{},\n \"model\":\"{}\",\n \"pick_noise\":{:.3},\n \"rows\":{},\n \"episodes_cleared\":{},\n \"round_win_rate\":{:.6},\n \"mean_w\":{:.6},\n \"mean_active_cards_per_row\":{:.4},\n \"rows_with_card\":{{{}}},\n \"rows_with_livers\":{},\n \"rows_with_buzz\":{},\n \"features\":[{}],\n \"feature_spec\":\"15 base counts (10 active, 4 livers, buzz) + 12 count groups x ph, x fh; ph=clamp(1-p_alc/p_max,0,1), fh=clamp(1-f_alc/f_max,0,1)\",\n \"label_format\":\"8 bytes/row: round_won u8, pad u8, episode u16 LE, round u16 LE, turn_in_round u16 LE\",\n \"w_file\":\"{}.w\",\n \"per_episode\":[{}]\n}}\n",
        args.name,
        args.seeds.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(","),
        total,
        args.jobs,
        args.model.display(),
        args.pick_noise,
        total_rows,
        total_clears,
        won_rows as f64 / total_rows.max(1) as f64,
        sum_w / total_rows.max(1) as f64,
        sum_cards as f64 / total_rows.max(1) as f64,
        card_json.join(","),
        liver_rows,
        buzz_rows,
        names_json.join(","),
        args.name,
        eps_json.join(",")
    );
    std::fs::write(&meta_path, meta).map_err(|e| format!("write meta: {e}"))?;
    eprintln!(
        "hand_data: wrote {} rows from {} episodes ({} cleared, round_win_rate {:.3}) to {}",
        total_rows,
        total,
        total_clears,
        won_rows as f64 / total_rows.max(1) as f64,
        args.out_dir.display()
    );
    Ok(())
}
