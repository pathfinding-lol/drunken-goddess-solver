//! Tests for the batched critic leaf path (`src/campaign/critic_leaf.rs`): batched critic
//! forwards, the batched root setup, the root-setup cache and `prefetch_continue`.
//!
//! Run with `--nocapture` to see the timing report and the batch-vs-single differences.

use pukey_engine::cpu_infer::{CpuNet, CpuScratch};
use pukey_sim::{ChallengeState, GameData, Phase, NUM_ACTIONS, OBS_DIM};
use reflux_solver::campaign::critic_leaf::CriticLeaf;
use reflux_solver::types::{LeafHand, LeafOutcome, LeafState, PlayerInput};
use std::path::Path;
use std::time::Instant;

fn load() -> (GameData, CpuNet) {
    let data = GameData::load_embedded().expect("data");
    let net = CpuNet::load_pukey(Path::new("reference/pukey-ai/release-v9/model.pukey")).expect("net");
    (data, net)
}

fn greedy_action(net: &CpuNet, data: &GameData, st: &ChallengeState) -> usize {
    let mut obs = [0.0f32; OBS_DIM];
    let mut mask = [false; NUM_ACTIONS];
    let mut lp = [0.0f32; NUM_ACTIONS];
    st.write_obs(data, &mut obs);
    st.legal_action_mask(data, &mut mask);
    net.infer_actor_one_tls(&obs, &mask, &mut lp);
    pukey_engine::select_greedy_action(&lp, &mask)
}

fn advance_to(
    data: &GameData,
    net: &CpuNet,
    st: &mut ChallengeState,
    max_steps: usize,
    pred: impl Fn(&ChallengeState) -> bool,
) -> bool {
    for _ in 0..max_steps {
        if st.is_terminal() {
            return false;
        }
        if pred(st) {
            return true;
        }
        let a = greedy_action(net, data, st);
        st.step(data, a);
    }
    false
}

fn empty_leaf(alc: i32, max: i32, f_alc: i32, f_max: i32, coins: i32) -> LeafState {
    LeafState {
        outcome: LeafOutcome::Continue,
        you: PlayerInput { alcohol: alc, max },
        femme: PlayerInput { alcohol: f_alc, max: f_max },
        coins,
        gauge: 0,
        hand: LeafHand::default(),
    }
}

fn max_abs_diff(a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)) -> f32 {
    let mut m = 0.0f32;
    for (x, y) in [(a.0, b.0), (a.1, b.1), (a.2, b.2), (a.3, b.3)] {
        m = m.max((x - y).abs());
    }
    m
}

/// Up to 24 real turn-start observations from two seeds.
fn sample_obs(data: &GameData, net: &CpuNet) -> Vec<[f32; OBS_DIM]> {
    let mut out = Vec::new();
    for seed in [20000u64, 20007] {
        let mut st = ChallengeState::new(data, seed);
        let mut obs = [0.0f32; OBS_DIM];
        let mut steps = 0usize;
        while out.len() < 24 && steps < 6000 && !st.is_terminal() {
            if st.phase == Phase::BoardReroll {
                st.write_obs(data, &mut obs);
                out.push(obs);
            }
            let a = greedy_action(net, data, &st);
            st.step(data, a);
            steps += 1;
        }
    }
    out
}

/// The batched critic path (`infer_batch_critic_seq`) is numerically close to, but not equal
/// to, the single-sample path: the f32 BLAS batch rounds differently. Measured worst difference
/// over batch sizes 2..16 is 3.05e-5 (> 1e-6), so the solver paths in `critic_leaf.rs` keep
/// single forwards (bit-identical to the pre-batching code); batching is only exposed through
/// `prefetch_continue`. This test records the bound.
#[test]
fn batch_heads_differ_from_single_by_at_most_1e4_ulps() {
    let (data, net) = load();
    let obs_list = sample_obs(&data, &net);
    assert!(obs_list.len() >= 16, "need enough observations, got {}", obs_list.len());
    let n = obs_list.len();
    let mut single = vec![(0.0f32, 0.0f32, 0.0f32, 0.0f32); n];
    let mut scratch = CpuScratch::new();
    for (i, obs) in obs_list.iter().enumerate() {
        single[i] = net.infer_critic_one(obs, &mut scratch);
    }
    let mut worst = 0.0f32;
    for &batch in &[2usize, 3, 8, 12, 16] {
        if batch > n {
            continue;
        }
        let flat: Vec<f32> = obs_list[..batch].iter().flat_map(|o| o.iter().copied()).collect();
        let mut v = vec![0.0f32; batch];
        let mut pr = vec![0.0f32; batch];
        let mut pc = vec![0.0f32; batch];
        let mut pnd = vec![0.0f32; batch];
        net.infer_batch_critic_seq(&flat, batch, &mut v, &mut pr, &mut pc, &mut pnd);
        let mut worst_b = 0.0f32;
        for j in 0..batch {
            let d = max_abs_diff(single[j], (v[j], pr[j], pc[j], pnd[j]));
            worst_b = worst_b.max(d);
        }
        worst = worst.max(worst_b);
        println!("batch {batch:2}: max |batch - single| = {worst_b:.3e}");
    }
    println!("batch vs single worst diff over all batch sizes: {worst:.3e}");
    assert!(worst <= 1e-4, "batched critic heads differ from single by {worst:e}");
}

#[test]
fn setup_is_bit_identical_and_served_from_the_setup_cache() {
    let (data, net) = load();
    let mut st = ChallengeState::new(&data, 20000);
    assert!(advance_to(&data, &net, &mut st, 400, |s| {
        s.phase == Phase::BoardReroll && s.turn_in_round >= 3 && s.lp > 0
    }));
    let root = st.clone();
    let mut critic = CriticLeaf::new(&data, &root, &net);

    // Single-forward reference for the three setup values (no batch, cold caches).
    critic.clear_cache();
    let pm = root.player_alcohol_max.max(1);
    let fm = root.fam_alcohol_max.max(1);
    let cards = root.hand_limit.max(0) as u32;
    let mut obs = [0.0f32; OBS_DIM];
    let mut avg = |states: Vec<ChallengeState>| -> (f32, f32, f32, f32) {
        let mut acc = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for s in states {
            s.write_obs(&data, &mut obs);
            let h = net.infer_critic_one(&obs, &mut CpuScratch::new());
            acc.0 += 0.5 * h.0;
            acc.1 += 0.5 * h.1;
            acc.2 += 0.5 * h.2;
            acc.3 += 0.5 * h.3;
        }
        acc
    };
    let w = avg(vec![
        critic.round_start_state(root.round + 1, root.lp, root.coins, [0, 0, 1]),
        critic.round_start_state(root.round + 1, root.lp, root.coins, [0, 1, 1]),
    ]);
    let b = avg(vec![
        critic.round_start_state(root.round, root.lp - 1, root.coins, [0, 0, 1]),
        critic.round_start_state(root.round, root.lp - 1, root.coins, [0, 1, 1]),
    ]);
    let mut floor = f32::NEG_INFINITY;
    for f in [fm / 2, fm - 1] {
        for checks in [0u32, cards] {
            let mut leaf = empty_leaf(0, pm, f, fm, root.coins.clamp(0, data.max_coins));
            leaf.hand.active[0] = checks;
            let c = avg(vec![
                critic.next_turn_state(&leaf, [0, 0, 1]),
                critic.next_turn_state(&leaf, [0, 1, 1]),
            ]);
            floor = floor.max(5.0 * 0.99 * c.1 + 0.5 * c.0 + 25.0 * c.2 + 6.0 * c.3);
        }
    }
    let utility_win = 5.0 + 0.5 * w.0 + 25.0 * w.2 + 6.0 * w.3;
    let bust_ref = 0.5 * b.0 + 25.0 * b.2 - 2.0;
    let delta_ref = (floor + 0.1 - utility_win).max(0.0);

    // The setup path on a cleared cache: 12 single forwards through the obs cache (same as the
    // original code), bit-identical to the single-forward reference above.
    critic.clear_cache();
    let raw = critic.raw_win_value(root.coins);
    let bust = critic.bust_value();
    let delta = critic.win_delta();
    let (calls, _) = critic.eval_stats();
    let samples = critic.eval_samples();
    assert_eq!(calls, 12, "the root setup is 12 single forwards");
    assert_eq!(samples, 12);
    let dw = (raw as f32 - utility_win).abs();
    let db = (bust as f32 - bust_ref).abs();
    let dd = (delta as f32 - delta_ref).abs();
    println!("setup cold: 12 single forwards; |d| raw_win {dw:.3e} bust {db:.3e} delta {dd:.3e}");
    assert!(dw <= 1e-5 && db <= 1e-5 && dd <= 1e-5, "setup differs from single path: {dw} {db} {dd}");
    // One evaluator's setup is computed once: a second call runs no forward.
    let t = Instant::now();
    let _ = critic.span();
    let setup_hit_us = t.elapsed().as_secs_f64() * 1e6;
    assert_eq!(critic.eval_stats().0, 12, "second setup call must be cached");
    println!("setup cached in evaluator: {setup_hit_us:.2} us");

    // A new evaluator at the same root: the setup cache serves all three values without a
    // forward and without touching the obs cache.
    let (h0, m0, _) = critic.setup_cache_stats();
    let c2 = CriticLeaf::new(&data, &root, &net);
    let raw2 = c2.raw_win_value(root.coins);
    let bust2 = c2.bust_value();
    let delta2 = c2.win_delta();
    let (calls2, _) = c2.eval_stats();
    let (h1, m1, _) = c2.setup_cache_stats();
    assert_eq!(calls2, 0, "warm setup must not run a forward");
    assert!(h1 > h0, "setup cache hits must rise: {h0} -> {h1}");
    assert!(m1 >= m0);
    assert_eq!(raw, raw2);
    assert_eq!(bust, bust2);
    assert_eq!(delta, delta2);
    assert!((c2.win_value(root.coins) - (raw2 + delta2)).abs() < 1e-12);
}

#[test]
fn prefetch_continue_matches_value_and_uses_one_batch() {
    let (data, net) = load();
    let mut st = ChallengeState::new(&data, 20007);
    assert!(advance_to(&data, &net, &mut st, 400, |s| {
        s.phase == Phase::BoardReroll && s.turn_in_round >= 2
    }));
    let root = st.clone();
    let pm = root.player_alcohol_max.max(1);
    let fm = root.fam_alcohol_max.max(1);
    let coins = root.coins;
    let mut leaves: Vec<LeafState> = Vec::new();
    for (p, f) in [(0, 0), (1, pm / 2), (pm / 2, fm / 2), (pm - 4, 1)] {
        let mut l = empty_leaf(p, pm, f, fm, coins);
        l.hand.active[0] = 1;
        leaves.push(l);
    }
    let mut critic = CriticLeaf::new(&data, &root, &net);
    critic.clear_cache();
    let n = critic.prefetch_continue(&leaves);
    assert_eq!(n, leaves.len());
    let (calls, _) = critic.eval_stats();
    let samples = critic.eval_samples();
    assert_eq!(calls, 1, "prefetch must be one batch call");
    assert_eq!(samples as usize, leaves.len() * 2);
    let mut vals = Vec::new();
    for l in &leaves {
        let (c0, _) = critic.eval_stats();
        let v = critic.value(LeafOutcome::Continue, l);
        let (c1, _) = critic.eval_stats();
        assert_eq!(c0, c1, "prefetched leaf must be served from the leaf cache");
        vals.push(v);
    }
    // Reference: single-leaf path with cold obs cache.
    let mut reference = Vec::new();
    for l in &leaves {
        let mut fresh = CriticLeaf::new(&data, &root, &net);
        fresh.clear_cache();
        reference.push(fresh.value(LeafOutcome::Continue, l));
    }
    let mut worst = 0.0f64;
    for (a, b) in vals.iter().zip(reference.iter()) {
        worst = worst.max((a - b).abs());
    }
    println!("prefetch_continue: {n} leaves, {calls} batch call, {samples} samples, max |diff| vs single path = {worst:.3e}");
    assert!(worst <= 5e-5, "prefetched values differ from single path by {worst:e}");
    // A second prefetch of the same leaves does nothing.
    assert_eq!(critic.prefetch_continue(&leaves), 0);
}

#[test]
fn timing_report() {
    let (data, net) = load();
    let mut st = ChallengeState::new(&data, 20000);
    assert!(advance_to(&data, &net, &mut st, 400, |s| {
        s.phase == Phase::BoardReroll && s.turn_in_round >= 3 && s.lp > 0
    }));
    let root = st.clone();
    let obs_list = sample_obs(&data, &net);
    let mut scratch = CpuScratch::new();
    let t = Instant::now();
    for o in obs_list.iter().take(12) {
        std::hint::black_box(net.infer_critic_one(o, &mut scratch));
    }
    let single_us = t.elapsed().as_secs_f64() * 1e6 / 12.0;
    let mut batch_us = Vec::new();
    for &batch in &[2usize, 6, 12] {
        let flat: Vec<f32> = obs_list[..batch].iter().flat_map(|o| o.iter().copied()).collect();
        let mut v = vec![0.0f32; batch];
        let mut pr = vec![0.0f32; batch];
        let mut pc = vec![0.0f32; batch];
        let mut pnd = vec![0.0f32; batch];
        let reps = (36 / batch).max(1);
        let t = Instant::now();
        for _ in 0..reps {
            net.infer_batch_critic_seq(&flat, batch, &mut v, &mut pr, &mut pc, &mut pnd);
        }
        let per_call = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        batch_us.push((batch, per_call, per_call / batch as f64));
    }
    println!(
        "single critic forward {single_us:.0} us; ",
    );
    for (b, call, per) in &batch_us {
        println!("  batch {b:2}: {call:.0} us/call = {per:.0} us/sample");
    }
    let mut critic = CriticLeaf::new(&data, &root, &net);
    critic.clear_cache();
    let t = Instant::now();
    let _ = critic.span();
    let setup_cold_ms = t.elapsed().as_secs_f64() * 1e3;
    let (calls, _) = critic.eval_stats();
    let samples = critic.eval_samples();
    let t = Instant::now();
    let _ = critic.span();
    let setup_hit_us = t.elapsed().as_secs_f64() * 1e6;
    let mut c2 = CriticLeaf::new(&data, &root, &net);
    let t = Instant::now();
    let _ = c2.span();
    let setup_cached_other_us = t.elapsed().as_secs_f64() * 1e6;
    let leaf = empty_leaf(1, root.player_alcohol_max, 1, root.fam_alcohol_max, root.coins + 7);
    let t = Instant::now();
    let _ = critic.value(LeafOutcome::Continue, &leaf);
    let cont_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    for _ in 0..1000 {
        std::hint::black_box(critic.value(LeafOutcome::Continue, &leaf));
    }
    let hit_us = t.elapsed().as_secs_f64() * 1e6 / 1000.0;
    println!(
        "setup cold {setup_cold_ms:.2} ms ({calls} forwards, {samples} samples); same evaluator hit {setup_hit_us:.1} us; new evaluator (setup cache hit) {setup_cached_other_us:.1} us ({} forwards)",
        c2.eval_stats().0
    );
    println!("Continue uncached {cont_ms:.2} ms; cache hit {hit_us:.2} us");
    let _ = data;
}
