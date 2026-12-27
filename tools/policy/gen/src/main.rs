//! policy_gen: imitation + soft-target data for actor (pukey v9 policy) fine-tuning.
//!
//! For each seed it plays one episode on the vendored fast simulator with the default `reflux`
//! agent as the teacher (actor + exact solver hybrid: cards leaf, margin 0.01, macro lookahead
//! off; env knobs pass through) and the plain `pukey-policy` actor for the override flag. At
//! every decision where the legal mask has >= 2 actions it records shard format **v2**:
//!
//! v1 files (unchanged meaning):
//! - `obs.f16`   N x OBS_DIM little-endian IEEE half floats (the actor's observation vector)
//! - `mask.u64`  N little-endian u64 legal-action bitmasks (bit i = action i legal)
//! - `act.u8`    N bytes, the teacher's chosen action
//! - `w.f32`     N little-endian f32 weights: 1.0 when teacher == actor greedy action, else
//!               `--override-weight` (default 2.0)
//!
//! v2 additions (ideas T2/T3 of `docs/IDEAS_PUKEY_STRATEGY_V3.md`):
//! - `round.u8`  N bytes, `st.round` clamped to 0..255
//! - `lp.u8`     N bytes, `st.lp` clamped to 0..255
//! - `busts.u8`  N bytes, `st.total_busts` clamped to 0..255
//! - `phase.u8`  N bytes: 0 = SelectGlass pick (single-slot pick, or the first pick of a
//!               Double-Fist pair), 1 = TrickPhase, 2 = DiscardExcess, 3 = FamRuleSuggest,
//!               4 = SoulShop / BoardReroll (macro), 5 = other
//! - `soft_n.u8` N bytes: number of candidate actions stored for the row (0 = unlabeled row)
//! - `soft_idx.u8`  N x 3 action ids (255-padded, sorted by utility U descending)
//! - `soft_u.f16`   N x 3 utilities (IEEE half, 0-padded)
//!
//! Labeling rule: at a recorded decision with per-episode index `i`,
//! `h = splitmix64(seed ^ (i * 0x9e3779b97f4a7c15))`; the row is labeled when
//! `--label-every E` (default 30, 0 = never) is > 0 and `h % E == 0`. Deterministic and
//! independent of the thread count.
//!
//! Labeled rows: candidates = the teacher's action + the base actor's top (`cand_k - 1`) legal
//! actions by the actor's masked log-prob pi_0 (dedup, at most `cand_k`, default 3). For each
//! candidate `a` and each `k in 0..rollout_k` (default 2): clone the decision state, set the
//! clone's rng to `Rng::new(h ^ ((k + 1) * 0x9e3779b97f4a7c15))` (the same seed for every
//! candidate at the same `k`: CRN), apply `a`, then play the greedy actor until the round ends:
//! won = cleared terminal or `rounds_cleared()` grew; lost = non-cleared terminal,
//! `total_busts` grew (a solo bust ends the round as lost; a both-bust draw does not count),
//! or 600 decisions. `clean_k = won_k && total_busts == root_busts` (with this stop rule every
//! won rollout is clean: a bust ends the rollout as lost).
//! `U(a) = (sum_k [won_k] + clean_bonus * sum_k [clean_k]) / rollout_k`, default clean_bonus
//! 0.24 (6/25, pukey's p_nd to p_clear ratio).
//!
//! Usage: policy_gen --seeds 30000:4 --out tools/policy/data/soft_smoke --jobs 4 \
//!            [--override-weight 2.0] [--label-every 30] [--rollout-k 2] [--clean-bonus 0.24] \
//!            [--cand-k 3] [--model reference/pukey-ai/release-v9/model.pukey]

use pukey_engine::cpu_infer::CpuNet;
use pukey_engine::select_greedy_action;
use pukey_sim::{ChallengeState, GameData, Phase, Rng, NUM_ACTIONS, OBS_DIM};
use reflux_solver::campaign::make_agent;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Maximum number of greedy-actor steps in one rollout; after that the rollout counts as lost.
const MAX_ROLLOUT_STEPS: u64 = 600;
/// SplitMix64 gamma.
const GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
/// Fixed width of the soft-target block (cand_k <= 3).
const SOFT_K: usize = 3;

#[derive(Clone, Copy)]
struct GenCfg {
    override_weight: f32,
    label_every: u64,
    rollout_k: u32,
    clean_bonus: f64,
    cand_k: usize,
}

struct EpRec {
    seed: u64,
    obs: Vec<f32>,
    masks: Vec<u64>,
    acts: Vec<u8>,
    weights: Vec<f32>,
    rounds: Vec<u8>,
    lps: Vec<u8>,
    busts: Vec<u8>,
    phases: Vec<u8>,
    soft_n: Vec<u8>,
    soft_idx: Vec<u8>,
    soft_u: Vec<u16>,
    overrides: u64,
    labeled: u64,
    label_nanos: u64,
    cleared: bool,
    zero_death: bool,
}

/// SplitMix64 finalizer with the standard increment (deterministic, no state).
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(GAMMA);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// IEEE 754 binary32 -> binary16, round to nearest even. No extra crate needed.
fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x007f_ffff;
    if exp == 0xff {
        // Inf or NaN: keep a quiet NaN payload if any.
        let m = if mant != 0 { 0x0200 | ((mant >> 13) as u16) } else { 0 };
        return sign | 0x7c00 | m;
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rounded = (m + half - 1 + ((m >> shift) & 1)) >> shift;
        return sign | rounded as u16;
    }
    let m = mant >> 13;
    let rem = mant & 0x1fff;
    let mut h = ((e as u16) << 10) | (m as u16);
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        h += 1;
    }
    sign | h
}

/// Phase code stored in `phase.u8` (tau hint: 0/1 = combat, 2..4 = macro, 5 = other).
fn phase_code(st: &ChallengeState) -> u8 {
    match st.phase {
        Phase::SelectGlass => 0,
        Phase::TrickPhase => 1,
        Phase::DiscardExcess => 2,
        Phase::FamRuleSuggest => 3,
        Phase::SoulShop | Phase::BoardReroll => 4,
        Phase::Terminal { .. } => 5,
    }
}

/// `Some(won)` when the rollout has reached a round decision, `None` while it continues.
fn rollout_done(st: &ChallengeState, root_rounds: usize, root_busts: u16) -> Option<bool> {
    if let Phase::Terminal { cleared } = st.phase {
        return Some(cleared);
    }
    if st.rounds_cleared() > root_rounds {
        return Some(true);
    }
    if st.total_busts > root_busts {
        return Some(false);
    }
    None
}

/// Play one rollout leg with the greedy actor to the end of the round. Returns `(won, clean, steps)`.
fn play_rollout(
    net: &CpuNet,
    data: &GameData,
    st: &mut ChallengeState,
    root_rounds: usize,
    root_busts: u16,
) -> (bool, bool, u64) {
    let mut mask = [false; NUM_ACTIONS];
    let mut obs = [0.0f32; OBS_DIM];
    let mut lp = [0.0f32; NUM_ACTIONS];
    let mut steps = 0u64;
    loop {
        if let Some(won) = rollout_done(st, root_rounds, root_busts) {
            let clean = won && st.total_busts == root_busts;
            return (won, clean, steps);
        }
        if steps >= MAX_ROLLOUT_STEPS {
            return (false, false, steps);
        }
        st.legal_action_mask(data, &mut mask);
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
            st.write_obs(data, &mut obs);
            net.infer_actor_one_tls(&obs, &mask, &mut lp);
            let a = select_greedy_action(&lp, &mask);
            if a < NUM_ACTIONS && mask[a] {
                a
            } else {
                single
            }
        };
        st.step(data, action);
        steps += 1;
    }
}

/// Compute the soft-target block for one labeled decision. Returns `(n, idx[3], u[3])`.
fn soft_target(
    net: &CpuNet,
    data: &GameData,
    st: &ChallengeState,
    mask: &[bool; NUM_ACTIONS],
    obs: &[f32],
    teacher_action: usize,
    h: u64,
    cfg: &GenCfg,
) -> (u8, [u8; SOFT_K], [u16; SOFT_K]) {
    // Candidate set: teacher's action + the actor's top (cand_k - 1) legal actions by pi_0.
    let mut lp = [0.0f32; NUM_ACTIONS];
    net.infer_actor_one_tls(obs, mask, &mut lp);
    let mut legal: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
    legal.sort_by(|&x, &y| {
        lp[y]
            .partial_cmp(&lp[x])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(x.cmp(&y))
    });
    let mut cands: Vec<usize> = Vec::with_capacity(SOFT_K);
    cands.push(teacher_action);
    for &a in &legal {
        if cands.len() >= cfg.cand_k.min(SOFT_K) {
            break;
        }
        if !cands.contains(&a) {
            cands.push(a);
        }
    }
    let root_rounds = st.rounds_cleared();
    let root_busts = st.total_busts;
    let mut scored: Vec<(usize, f64)> = Vec::with_capacity(cands.len());
    for &a in &cands {
        let mut win_sum = 0u64;
        let mut clean_sum = 0u64;
        for k in 0..cfg.rollout_k {
            let mut c = st.clone();
            c.rng = Rng::new(h ^ ((k as u64 + 1).wrapping_mul(GAMMA)));
            c.step(data, a);
            let (won, clean, _steps) = play_rollout(net, data, &mut c, root_rounds, root_busts);
            if won {
                win_sum += 1;
            }
            if clean {
                clean_sum += 1;
            }
        }
        let kf = cfg.rollout_k.max(1) as f64;
        let u = (win_sum as f64 + cfg.clean_bonus * clean_sum as f64) / kf;
        scored.push((a, u));
    }
    // Sort by utility descending (stable: ties keep the teacher-first order).
    scored.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut idx = [255u8; SOFT_K];
    let mut u = [0u16; SOFT_K];
    for (j, &(a, val)) in scored.iter().take(SOFT_K).enumerate() {
        idx[j] = a as u8;
        u[j] = f32_to_f16(val as f32);
    }
    (scored.len().min(SOFT_K) as u8, idx, u)
}

fn gen_seed(data: &GameData, seed: u64, cfg: &GenCfg, net: &CpuNet) -> Result<EpRec, String> {
    let mut teacher = make_agent("reflux", None)?;
    let mut actor = make_agent("pukey-policy", None)?;
    let mut st = ChallengeState::new(data, seed);
    let mut mask = [false; NUM_ACTIONS];
    let mut rec = EpRec {
        seed,
        obs: Vec::new(),
        masks: Vec::new(),
        acts: Vec::new(),
        weights: Vec::new(),
        rounds: Vec::new(),
        lps: Vec::new(),
        busts: Vec::new(),
        phases: Vec::new(),
        soft_n: Vec::new(),
        soft_idx: Vec::new(),
        soft_u: Vec::new(),
        overrides: 0,
        labeled: 0,
        label_nanos: 0,
        cleared: false,
        zero_death: false,
    };
    let mut obs = [0.0f32; OBS_DIM];

    while !st.is_terminal() {
        st.legal_action_mask(data, &mut mask);
        let mut legal_cnt = 0usize;
        let mut single = 0usize;
        let mut bits = 0u64;
        for (a, &ok) in mask.iter().enumerate() {
            if ok {
                single = a;
                bits |= 1u64 << a;
                legal_cnt += 1;
            }
        }
        let action = if legal_cnt <= 1 {
            single
        } else {
            let t = teacher.act(data, &st);
            if t >= NUM_ACTIONS || !mask[t] {
                return Err(format!(
                    "teacher returned illegal action {t} (seed {seed}, round {}, phase {:?})",
                    st.round, st.phase
                ));
            }
            let a = actor.act(data, &st);
            st.write_obs(data, &mut obs);
            rec.obs.extend_from_slice(&obs);
            rec.masks.push(bits);
            rec.acts.push(t as u8);
            if t == a {
                rec.weights.push(1.0);
            } else {
                rec.weights.push(cfg.override_weight);
                rec.overrides += 1;
            }
            rec.rounds.push(st.round.min(255) as u8);
            rec.lps.push(st.lp.clamp(0, 255) as u8);
            rec.busts.push(st.total_busts.min(255) as u8);
            rec.phases.push(phase_code(&st));

            let di = (rec.acts.len() - 1) as u64;
            let h = splitmix64(seed ^ di.wrapping_mul(GAMMA));
            if cfg.label_every > 0 && h % cfg.label_every == 0 {
                let t0 = Instant::now();
                let (n, idx, u) =
                    soft_target(net, data, &st, &mask, &obs, t, h, cfg);
                rec.label_nanos += t0.elapsed().as_nanos() as u64;
                rec.labeled += 1;
                rec.soft_n.push(n);
                rec.soft_idx.extend_from_slice(&idx);
                rec.soft_u.extend_from_slice(&u);
            } else {
                rec.soft_n.push(0);
                rec.soft_idx.extend_from_slice(&[255u8; SOFT_K]);
                rec.soft_u.extend_from_slice(&[0u16; SOFT_K]);
            }
            t
        };
        st.step(data, action);
    }

    rec.cleared = matches!(st.phase, Phase::Terminal { cleared: true });
    rec.zero_death = rec.cleared && st.total_busts == 0;
    Ok(rec)
}

fn write_u16_le(w: &mut BufWriter<File>, v: u16) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut seeds_s = String::from("20000:2");
    let mut out = String::from("tools/policy/data/smoke");
    let mut jobs: usize = 2;
    let mut override_weight: f32 = 2.0;
    let mut label_every: u64 = 30;
    let mut rollout_k: u32 = 2;
    let mut clean_bonus: f64 = 0.24;
    let mut cand_k: usize = 3;
    let mut model = String::from("reference/pukey-ai/release-v9/model.pukey");
    let mut i = 0;
    while i < args.len() {
        let need = |i: usize| -> String {
            args.get(i + 1)
                .cloned()
                .unwrap_or_else(|| panic!("missing value for {}", args[i]))
        };
        match args[i].as_str() {
            "--seeds" => {
                seeds_s = need(i);
                i += 2;
            }
            "--out" => {
                out = need(i);
                i += 2;
            }
            "--jobs" => {
                jobs = need(i).parse().expect("--jobs number");
                i += 2;
            }
            "--override-weight" => {
                override_weight = need(i).parse().expect("--override-weight number");
                i += 2;
            }
            "--label-every" => {
                label_every = need(i).parse().expect("--label-every number");
                i += 2;
            }
            "--rollout-k" => {
                rollout_k = need(i).parse().expect("--rollout-k number");
                i += 2;
            }
            "--clean-bonus" => {
                clean_bonus = need(i).parse().expect("--clean-bonus number");
                i += 2;
            }
            "--cand-k" => {
                cand_k = need(i).parse().expect("--cand-k number");
                i += 2;
            }
            "--model" => {
                model = need(i);
                i += 2;
            }
            "-h" | "--help" => {
                println!(
                    "policy_gen --seeds START:COUNT --out DIR --jobs N [--override-weight 2.0] \
                     [--label-every 30] [--rollout-k 2] [--clean-bonus 0.24] [--cand-k 3] [--model PATH]"
                );
                return;
            }
            other => {
                eprintln!("unknown argument '{other}'");
                std::process::exit(2);
            }
        }
    }
    let (start, count) = match seeds_s.split_once(':') {
        Some((a, b)) => (
            a.parse::<u64>().expect("seed start"),
            b.parse::<usize>().expect("seed count"),
        ),
        None => (seeds_s.parse::<u64>().expect("seed start"), 1usize),
    };
    if count == 0 {
        eprintln!("seed count is 0");
        std::process::exit(2);
    }
    if rollout_k == 0 {
        eprintln!("--rollout-k must be >= 1");
        std::process::exit(2);
    }
    if cand_k == 0 || cand_k > SOFT_K {
        eprintln!("--cand-k must be 1..={SOFT_K}");
        std::process::exit(2);
    }
    let jobs = jobs.clamp(1, count);
    let t0 = Instant::now();
    let data = GameData::load_embedded().expect("embedded game data is valid");
    let net = Arc::new(
        CpuNet::load_pukey(Path::new(&model))
            .unwrap_or_else(|e| panic!("cannot load actor model '{model}': {e}")),
    );
    let cfg = GenCfg {
        override_weight,
        label_every,
        rollout_k,
        clean_bonus,
        cand_k,
    };

    // Round-robin seeds over threads; each thread returns its records; merge in seed order.
    let per_thread: Vec<Result<Vec<EpRec>, String>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..jobs)
            .map(|tid| {
                let data = &data;
                let net = &net;
                let cfg = &cfg;
                s.spawn(move || -> Result<Vec<EpRec>, String> {
                    let mut v = Vec::new();
                    let mut k = tid;
                    while k < count {
                        v.push(gen_seed(data, start + k as u64, cfg, net)?);
                        k += jobs;
                    }
                    Ok(v)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("worker thread panicked".to_string())))
            .collect()
    });

    let mut recs: Vec<EpRec> = Vec::with_capacity(count);
    for r in per_thread {
        match r {
            Ok(v) => recs.extend(v),
            Err(e) => {
                eprintln!("FAILED: {e}");
                std::process::exit(1);
            }
        }
    }
    recs.sort_by_key(|r| r.seed);
    let seconds = t0.elapsed().as_secs_f64();

    let out_dir = PathBuf::from(&out);
    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("cannot create {}: {e}", out_dir.display());
        std::process::exit(1);
    }
    let n: usize = recs.iter().map(|r| r.masks.len()).sum();
    let overrides: u64 = recs.iter().map(|r| r.overrides).sum();
    let labeled: u64 = recs.iter().map(|r| r.labeled).sum();
    let label_nanos: u64 = recs.iter().map(|r| r.label_nanos).sum();
    let clears: u64 = recs.iter().filter(|r| r.cleared).count() as u64;
    let zd: u64 = recs.iter().filter(|r| r.zero_death).count() as u64;

    let io = || -> std::io::Result<()> {
        let f = File::create(out_dir.join("obs.f16"))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        for r in &recs {
            for &v in &r.obs {
                write_u16_le(&mut w, f32_to_f16(v))?;
            }
        }
        w.flush()?;
        let f = File::create(out_dir.join("mask.u64"))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        for r in &recs {
            for &m in &r.masks {
                w.write_all(&m.to_le_bytes())?;
            }
        }
        w.flush()?;
        let mut f = BufWriter::new(File::create(out_dir.join("act.u8"))?);
        for r in &recs {
            f.write_all(&r.acts)?;
        }
        f.flush()?;
        let f = File::create(out_dir.join("w.f32"))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        for r in &recs {
            for &x in &r.weights {
                w.write_all(&x.to_le_bytes())?;
            }
        }
        w.flush()?;
        // v2 metadata blocks.
        for (name, get) in [
            ("round.u8", (|r: &EpRec| r.rounds.clone()) as fn(&EpRec) -> Vec<u8>),
            ("lp.u8", |r: &EpRec| r.lps.clone()),
            ("busts.u8", |r: &EpRec| r.busts.clone()),
            ("phase.u8", |r: &EpRec| r.phases.clone()),
            ("soft_n.u8", |r: &EpRec| r.soft_n.clone()),
            ("soft_idx.u8", |r: &EpRec| r.soft_idx.clone()),
        ] {
            let mut f = BufWriter::with_capacity(1 << 20, File::create(out_dir.join(name))?);
            for r in &recs {
                f.write_all(&get(r))?;
            }
            f.flush()?;
        }
        let f = File::create(out_dir.join("soft_u.f16"))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        for r in &recs {
            for &u in &r.soft_u {
                write_u16_le(&mut w, u)?;
            }
        }
        w.flush()?;
        Ok(())
    };
    if let Err(e) = io() {
        eprintln!("write error: {e}");
        std::process::exit(1);
    }

    let meta = format!(
        "version=2\nn={n}\nepisodes={count}\nseeds={seeds_s}\nobs_dim={OBS_DIM}\nnum_actions={NUM_ACTIONS}\n\
         overrides={overrides}\noverride_weight={override_weight}\nteacher=reflux\nteacher_margin=0.01\n\
         teacher_leaf=cards\nteacher_macro=off\nclears={clears}\nzero_death={zd}\nseconds={seconds:.3}\n\
         cand_k={cand_k}\nsoft_k={SOFT_K}\nlabel_every={label_every}\nrollout_k={rollout_k}\n\
         clean_bonus={clean_bonus}\nlabeled={labeled}\nlabel_ms={:.1}\ntau_combat=2\ntau_macro=3\n",
        label_nanos as f64 / 1e6
    );
    if let Err(e) = fs::write(out_dir.join("meta.txt"), meta) {
        eprintln!("cannot write meta.txt: {e}");
        std::process::exit(1);
    }

    let mb = (n as f64) * (OBS_DIM as f64 * 2.0 + 8.0 + 1.0 + 4.0 + 4.0 + 1.0 + SOFT_K as f64 * 3.0) / 1_048_576.0;
    let rate = if seconds > 0.0 { n as f64 / seconds } else { 0.0 };
    println!(
        "SUMMARY episodes={count} decisions={n} overrides={overrides} ({:.1}%) labeled={labeled} label_ms={:.1} mb={mb:.2} seconds={seconds:.1} decisions_per_s={rate:.1} clears={clears} zero_death={zd} out={out}",
        100.0 * overrides as f64 / n.max(1) as f64,
        label_nanos as f64 / 1e6
    );
}
