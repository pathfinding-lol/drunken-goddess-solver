//! policy_gen (gen3): imitation + soft-target data for actor (pukey v9 policy) fine-tuning,
//! with a BATCHED soft-target labeler.
//!
//! `gen3` is a copy of `tools/policy/gen` (v2 writer, same shard semantics) with one change:
//! the rollout labeler runs many lanes in lockstep through `CpuNet::infer_batch_actor_seq`
//! instead of one lane at a time through `infer_actor_one_tls`. The shard bytes are identical
//! to the old generator for the same flags and seeds; only `meta.txt`'s `seconds`, `label_ms`
//! and the new `label_batch` line differ.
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
//! gen3 batching: label jobs are queued during the episode (state clone + candidates + h) and
//! processed after it in batches of `--label-batch` rows (default 32) inside the episode's own
//! thread; all lanes of a batch step with one `infer_batch_actor_seq` call per round of the
//! lockstep loop. A lane with exactly one legal action steps without inference, as before.
//!
//! Usage: policy_gen --seeds 30000:4 --out tools/policy/data/soft_smoke --jobs 4 \
//!            [--override-weight 2.0] [--label-every 30] [--rollout-k 2] [--clean-bonus 0.24] \
//!            [--cand-k 3] [--label-batch 32] [--model reference/pukey-ai/release-v9/model.pukey]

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
/// Default rows per rollout batch (`--label-batch`).
const DEFAULT_LABEL_BATCH: usize = 32;
/// Maximum rows per rollout batch.
const MAX_LABEL_BATCH: usize = 256;

#[derive(Clone, Copy)]
struct GenCfg {
    override_weight: f32,
    label_every: u64,
    rollout_k: u32,
    clean_bonus: f64,
    cand_k: usize,
    label_batch: usize,
    /// 0 = batched labeler (default), 1 = original one-lane-at-a-time labeler (for the
    /// byte-identity check; `--label-mode old`).
    label_mode: u8,
}

/// One pending label job (a decision row that received a soft target).
struct LabelJob {
    /// Row index inside the episode record (`rec.soft_n[row]` is filled after the rollouts).
    row: usize,
    /// Decision state (cloned before the episode continued from it).
    st: ChallengeState,
    /// Candidate actions: teacher action first, then actor top actions by pi_0 (dedup).
    cands: Vec<usize>,
    /// Per-row CRN seed base `h` (same formula as the old generator).
    h: u64,
    root_rounds: usize,
    root_busts: u16,
}

/// One rollout lane: a (job, candidate, k) triple with its own cloned state.
struct Lane {
    /// Local job index inside the current batch (0..batch rows).
    job: usize,
    /// Candidate index inside `job.cands`.
    ci: usize,
    st: ChallengeState,
    steps: u64,
    done: bool,
    root_rounds: usize,
    root_busts: u16,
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

/// Original one-lane-at-a-time rollout (kept for `--label-mode old`, the identity check).
/// Returns `(won, clean, steps)`.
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

/// Original soft-target computation for one labeled decision (`--label-mode old`).
/// Returns `(n, idx[3], u[3])`.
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
    let mut lp = [0.0f32; NUM_ACTIONS];
    net.infer_actor_one_tls(obs, mask, &mut lp);
    let cands = candidates_for(&lp, mask, teacher_action, cfg.cand_k);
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
    scored.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut idx = [255u8; SOFT_K];
    let mut u = [0u16; SOFT_K];
    for (j, &(a, val)) in scored.iter().take(SOFT_K).enumerate() {
        idx[j] = a as u8;
        u[j] = f32_to_f16(val as f32);
    }
    (scored.len().min(SOFT_K) as u8, idx, u)
}

/// Candidate list of one labeled row: the teacher action first, then the actor's top
/// (`cand_k - 1`) legal actions by its masked log-prob `lp`, deduplicated, capped at `cand_k`.
/// Same order as `tools/policy/gen`'s `soft_target`.
fn candidates_for(
    lp: &[f32; NUM_ACTIONS],
    mask: &[bool; NUM_ACTIONS],
    teacher_action: usize,
    cand_k: usize,
) -> Vec<usize> {
    let mut legal: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
    legal.sort_by(|&x, &y| {
        lp[y]
            .partial_cmp(&lp[x])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(x.cmp(&y))
    });
    let mut cands: Vec<usize> = Vec::with_capacity(cand_k.min(SOFT_K));
    cands.push(teacher_action);
    for &a in &legal {
        if cands.len() >= cand_k.min(SOFT_K) {
            break;
        }
        if !cands.contains(&a) {
            cands.push(a);
        }
    }
    cands
}

/// Batched labeler: plays every pending rollout of `jobs` to the end of its round, many lanes at
/// a time through `infer_batch_actor_seq` (dynamic lane pool: a finished lane is refilled at
/// once, so one long rollout never stalls a fixed batch), then writes `soft_n` / `soft_idx` /
/// `soft_u` into `rec` for each job's row. Semantics match the old one-lane-at-a-time labeler.
fn finish_labels(net: &CpuNet, data: &GameData, jobs: &[LabelJob], rec: &mut EpRec, cfg: &GenCfg) {
    let batch_rows = cfg.label_batch.clamp(1, MAX_LABEL_BATCH);
    let mut n_steps = 0u64;
    let mut n_infer_calls = 0u64;
    let mut n_infer_lanes = 0u64;
    let mut t_infer = 0u128;
    let mut t_loop = 0u128;
    for chunk in jobs.chunks(batch_rows) {
        let n_jobs = chunk.len();
        let rollouts_k = cfg.rollout_k.max(1) as usize;
        let mut legs: Vec<(usize, usize, u32)> = Vec::with_capacity(n_jobs * cfg.cand_k * rollouts_k);
        for (j, job) in chunk.iter().enumerate() {
            for ci in 0..job.cands.len() {
                for k in 0..cfg.rollout_k {
                    legs.push((j, ci, k));
                }
            }
        }
        let pool = (n_jobs * cfg.cand_k.max(1) * rollouts_k).max(1);
        let mut win_sum = vec![0u64; n_jobs * SOFT_K];
        let mut clean_sum = vec![0u64; n_jobs * SOFT_K];
        let mut active: Vec<Lane> = Vec::with_capacity(pool);
        let mut next_leg = 0usize;
        let mut obs_flat: Vec<f32> = Vec::new();
        let mut mask_flat: Vec<bool> = Vec::new();
        let mut lp_flat: Vec<f32> = Vec::new();
        let mut idx_list: Vec<usize> = Vec::new();
        let mut mask = [false; NUM_ACTIONS];
        let mut obs_buf = [0.0f32; OBS_DIM];
        loop {
            let tl = Instant::now();
            while active.len() < pool && next_leg < legs.len() {
                let (j, ci, k) = legs[next_leg];
                next_leg += 1;
                let job = &chunk[j];
                let mut c = job.st.clone();
                c.rng = Rng::new(job.h ^ ((k as u64 + 1).wrapping_mul(GAMMA)));
                c.step(data, job.cands[ci]);
                active.push(Lane {
                    job: j,
                    ci,
                    st: c,
                    steps: 0,
                    done: false,
                    root_rounds: job.root_rounds,
                    root_busts: job.root_busts,
                });
            }
            if active.is_empty() {
                if next_leg >= legs.len() {
                    break;
                }
                continue;
            }
            obs_flat.clear();
            mask_flat.clear();
            idx_list.clear();
            for (ai, lane) in active.iter_mut().enumerate() {
                if lane.done {
                    continue;
                }
                if let Some(won) = rollout_done(&lane.st, lane.root_rounds, lane.root_busts) {
                    lane.done = true;
                    if won {
                        let slot = lane.job * SOFT_K + lane.ci;
                        win_sum[slot] += 1;
                        if lane.st.total_busts == lane.root_busts {
                            clean_sum[slot] += 1;
                        }
                    }
                    continue;
                }
                if lane.steps >= MAX_ROLLOUT_STEPS {
                    lane.done = true;
                    continue;
                }
                lane.st.legal_action_mask(data, &mut mask);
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
                if legal_cnt <= 1 {
                    // Zero or one legal action: no inference, same as the old `play_rollout`.
                    lane.st.step(data, single);
                    lane.steps += 1;
                    n_steps += 1;
                } else {
                    lane.st.write_obs(data, &mut obs_buf);
                    obs_flat.extend_from_slice(&obs_buf);
                    mask_flat.extend_from_slice(&mask);
                    idx_list.push(ai);
                }
            }
            let pending = idx_list.len();
            if pending > 0 {
                lp_flat.clear();
                lp_flat.resize(pending * NUM_ACTIONS, 0.0);
                let ti = Instant::now();
                net.infer_batch_actor_seq(&obs_flat, &mask_flat, pending, &mut lp_flat);
                t_infer += ti.elapsed().as_nanos();
                n_infer_calls += 1;
                n_infer_lanes += pending as u64;
                for (bi, &ai) in idx_list.iter().enumerate() {
                    let lane = &mut active[ai];
                    let lp = &lp_flat[bi * NUM_ACTIONS..(bi + 1) * NUM_ACTIONS];
                    let m = &mask_flat[bi * NUM_ACTIONS..(bi + 1) * NUM_ACTIONS];
                    let mut single = 0usize;
                    for (a, &ok) in m.iter().enumerate() {
                        if ok {
                            single = a;
                            break;
                        }
                    }
                    let cand = select_greedy_action(lp, m);
                    let action = if cand < NUM_ACTIONS && m[cand] { cand } else { single };
                    lane.st.step(data, action);
                    lane.steps += 1;
                    n_steps += 1;
                }
            }
            active.retain(|l| !l.done);
            t_loop += tl.elapsed().as_nanos();
        }
        // Utilities and the sorted soft block for every row of this chunk.
        let kf = cfg.rollout_k.max(1) as f64;
        for (j, job) in chunk.iter().enumerate() {
            let mut scored: Vec<(usize, f64)> = Vec::with_capacity(job.cands.len());
            for (ci, &a) in job.cands.iter().enumerate() {
                let slot = j * SOFT_K + ci;
                let u = (win_sum[slot] as f64 + cfg.clean_bonus * clean_sum[slot] as f64) / kf;
                scored.push((a, u));
            }
            // Sort by utility descending (stable: ties keep the teacher-first order).
            scored.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut idx = [255u8; SOFT_K];
            let mut u = [0u16; SOFT_K];
            for (t, &(a, val)) in scored.iter().take(SOFT_K).enumerate() {
                idx[t] = a as u8;
                u[t] = f32_to_f16(val as f32);
            }
            let n = scored.len().min(SOFT_K) as u8;
            let row = job.row;
            rec.soft_n[row] = n;
            for t in 0..SOFT_K {
                rec.soft_idx[row * SOFT_K + t] = idx[t];
                rec.soft_u[row * SOFT_K + t] = u[t];
            }
        }
    }
    if std::env::var("GEN3_STATS").is_ok() {
        eprintln!(
            "GEN3_STATS jobs={} lanes={} lane_steps={} infer_calls={} infer_lanes={} loop_ms={:.1} infer_ms={:.1} other_ms={:.1}",
            jobs.len(),
            n_infer_lanes,
            n_steps,
            n_infer_calls,
            n_infer_lanes,
            t_loop as f64 / 1e6,
            t_infer as f64 / 1e6,
            (t_loop.saturating_sub(t_infer)) as f64 / 1e6
        );
    }
}

fn gen_seed(data: &GameData, seed: u64, cfg: &GenCfg, net: &CpuNet, model: &str) -> Result<EpRec, String> {
    // PVI: `--model` drives the teacher's actor, the plain actor (override flag) and the
    // rollout policy (`net`, loaded from the same file in main).
    let model_path = Path::new(model);
    let mut teacher = make_agent("reflux", Some(model_path))?;
    let mut actor = make_agent("pukey-policy", Some(model_path))?;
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
    let mut jobs: Vec<LabelJob> = Vec::new();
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
                if cfg.label_mode == 1 {
                    let t0 = Instant::now();
                    let (n, idx, u) = soft_target(net, data, &st, &mask, &obs, t, h, cfg);
                    rec.label_nanos += t0.elapsed().as_nanos() as u64;
                    rec.labeled += 1;
                    rec.soft_n.push(n);
                    rec.soft_idx.extend_from_slice(&idx);
                    rec.soft_u.extend_from_slice(&u);
                } else {
                let t0 = Instant::now();
                let mut lp = [0.0f32; NUM_ACTIONS];
                net.infer_actor_one_tls(&obs, &mask, &mut lp);
                let cands = candidates_for(&lp, &mask, t, cfg.cand_k);
                rec.label_nanos += t0.elapsed().as_nanos() as u64;
                rec.labeled += 1;
                jobs.push(LabelJob {
                    row: di as usize,
                    st: st.clone(),
                    cands,
                    h,
                    root_rounds: st.rounds_cleared(),
                    root_busts: st.total_busts,
                });
                rec.soft_n.push(0);
                rec.soft_idx.extend_from_slice(&[255u8; SOFT_K]);
                rec.soft_u.extend_from_slice(&[0u16; SOFT_K]);
                }
            } else {
                rec.soft_n.push(0);
                rec.soft_idx.extend_from_slice(&[255u8; SOFT_K]);
                rec.soft_u.extend_from_slice(&[0u16; SOFT_K]);
            }
            t
        };
        st.step(data, action);
    }

    if !jobs.is_empty() {
        let t0 = Instant::now();
        finish_labels(net, data, &jobs, &mut rec, cfg);
        rec.label_nanos += t0.elapsed().as_nanos() as u64;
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
    let mut label_batch: usize = DEFAULT_LABEL_BATCH;
    let mut label_mode: u8 = 0;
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
            "--label-batch" => {
                label_batch = need(i).parse().expect("--label-batch number");
                i += 2;
            }
            "--label-mode" => {
                let v = need(i);
                label_mode = match v.trim().to_ascii_lowercase().as_str() {
                    "batch" => 0,
                    "old" => 1,
                    other => {
                        eprintln!("unknown --label-mode '{other}' (expected old or batch)");
                        std::process::exit(2);
                    }
                };
                i += 2;
            }
            "--model" => {
                model = need(i);
                i += 2;
            }
            "-h" | "--help" => {
                println!(
                    "policy_gen (gen3 batch) --seeds START:COUNT --out DIR --jobs N [--override-weight 2.0] \
                     [--label-every 30] [--rollout-k 2] [--clean-bonus 0.24] [--cand-k 3] [--label-batch 32] [--label-mode batch|old] [--model PATH]"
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
    let label_batch = label_batch.clamp(1, MAX_LABEL_BATCH);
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
        label_batch,
        label_mode,
    };

    // Round-robin seeds over threads; each thread returns its records; merge in seed order.
    let per_thread: Vec<Result<Vec<EpRec>, String>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..jobs)
            .map(|tid| {
                                    let data = &data;
                    let net = &net;
                    let cfg = &cfg;
                    let model = &model;
                s.spawn(move || -> Result<Vec<EpRec>, String> {
                    let mut v = Vec::new();
                    let mut k = tid;
                    while k < count {
                        v.push(gen_seed(data, start + k as u64, cfg, net, &model)?);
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
         clean_bonus={clean_bonus}\nlabeled={labeled}\nlabel_ms={:.1}\ntau_combat=2\ntau_macro=3\nlabel_batch={label_batch}\nlabel_mode={label_mode}\n",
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
