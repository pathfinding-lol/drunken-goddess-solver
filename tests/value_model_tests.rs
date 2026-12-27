//! Tests for the rest-of-run value model (features, `.rvw` codec, default trained model).

use pukey_sim::{ChallengeState, GameData};
use reflux_solver::value_model::{
    VALUE_FEATURE_DIM, VALUE_FEATURE_NAMES, VALUE_FEATURE_SPEC, VALUE_MODEL_FORMAT,
    VALUE_MODEL_VERSION, VALUE_MODEL_VERSION_PAIR, ValueFeatures, ValueNet,
};

fn data() -> GameData {
    GameData::load_embedded().expect("embedded simulator data")
}

#[test]
fn feature_vector_is_deterministic_and_finite() {
    let data = data();
    let st = ChallengeState::new(&data, 9_200_000);
    let a = ValueFeatures::from_state(&data, &st);
    let b = ValueFeatures::from_state(&data, &st);
    assert_eq!(a, b);
    assert_eq!(a.v.len(), VALUE_FEATURE_DIM);
    assert_eq!(VALUE_FEATURE_NAMES.len(), VALUE_FEATURE_DIM);
    assert_eq!(VALUE_FEATURE_SPEC, "reflux-v1");
    for (i, x) in a.v.iter().enumerate() {
        assert!(x.is_finite(), "feature {} ({}) not finite", i, VALUE_FEATURE_NAMES[i]);
        assert!(
            (-1.0..=1.5).contains(x),
            "feature {} ({}) out of range: {x}",
            i,
            VALUE_FEATURE_NAMES[i]
        );
    }
    // Fresh run: round 1 of 99, no lives lost, level 1, phase BoardReroll.
    assert!((a.v[0] - 1.0 / 99.0).abs() < 1e-6);
    assert!(a.v[4] > 0.5, "lp_zero flag should be set at run start (lp = 0)");
    assert!(a.v[50] > 0.5, "phase_board_reroll should be set on a fresh state");
    // Slice round trip.
    assert_eq!(ValueFeatures::from_slice(&a.to_vec()), Some(a.clone()));
    assert_eq!(ValueFeatures::from_slice(&a.v[..10]), None);
}

#[test]
fn features_track_campaign_fields() {
    let data = data();
    let mut st = ChallengeState::new(&data, 9_200_000);
    st.round = 50;
    st.lp = 2;
    st.max_lp = 2;
    st.player_alcohol_max = 28;
    let f = ValueFeatures::from_state(&data, &st);
    assert!((f.v[0] - 50.0 / 99.0).abs() < 1e-6);
    assert!((f.v[2] - 1.0).abs() < 1e-6, "lp / max_lp");
    assert!(f.v[4] < 0.5, "lp zero flag cleared");
    assert!(f.v[10] > 0.0, "player max feature");
}

#[test]
fn forward_pass_matches_manual_math() {
    // hidden1 = 2, hidden2 = 2; only input feature 0 is used.
    let mut net = ValueNet::zero(2, 2);
    // w1 rows: [2, 0, ...], [0, ...]
    net.w1[0] = 2.0;
    net.b1[0] = 0.0;
    net.b1[1] = 0.0;
    // w2: row 0 takes hidden1[0] * 0.5, row 1 all zero
    net.w2[0] = 0.5;
    net.w3[0] = 4.0;
    net.w3[1] = 0.0;
    net.b3 = -1.0;
    net.checksum = String::new(); // to_json recomputes; validate via from_json
    let json = net.to_json();
    let net = ValueNet::from_json(&json).expect("valid net");

    let mut f = ValueFeatures::from_slice(&vec![0.0f32; VALUE_FEATURE_DIM]).unwrap();
    f.v[0] = 0.25;
    // h1[0] = silu(2 * 0.25) = silu(0.5); h2[0] = silu(0.5 * h1[0]); logit = 4*h2[0] - 1.
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let h1 = silu(0.5);
    let h2 = silu(0.5 * h1);
    let expect_logit = 4.0 * h2 - 1.0;
    let got = net.logit(&f);
    assert!((got - expect_logit).abs() < 1e-5, "logit {got} vs {expect_logit}");
    let expect_p = 1.0 / (1.0 + (-(expect_logit as f64)).exp());
    assert!((net.predict(&f) - expect_p).abs() < 1e-6);
    assert!((0.0..=1.0).contains(&net.predict(&f)));
}

#[test]
fn json_round_trip_and_validation_errors() {
    // Pseudo-random small net so checksum covers non-trivial values.
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / 16_777_216.0) - 0.5
    };
    let mut net = ValueNet::zero(8, 8);
    for v in net.w1.iter_mut().chain(net.w2.iter_mut()).chain(net.w3.iter_mut()) {
        *v = next();
    }
    let json = net.to_json();
    let parsed = ValueNet::from_json(&json).expect("round trip parses");
    assert_eq!(parsed.hidden1, 8);
    assert_eq!(parsed.hidden2, 8);
    let data = data();
    let st = ChallengeState::new(&data, 7);
    let f = ValueFeatures::from_state(&data, &st);
    assert!((parsed.predict(&f) - ValueNet::from_json(&json).unwrap().predict(&f)).abs() < 1e-12);

    // Tampered weight -> checksum error.
    let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();
    value["w1"][0] = serde_json::json!(0.123456);
    let bad_checksum = serde_json::to_string(&value).unwrap();
    let err = ValueNet::from_json(&bad_checksum).unwrap_err();
    assert!(err.contains("checksum"), "expected checksum error, got: {err}");

    // Wrong format / spec / version / sizes.
    let mut v2: serde_json::Value = serde_json::from_str(&json).unwrap();
    v2["format"] = serde_json::json!("something-else");
    assert!(ValueNet::from_json(&serde_json::to_string(&v2).unwrap()).is_err());
    let mut v3: serde_json::Value = serde_json::from_str(&json).unwrap();
    v3["feature_spec"] = serde_json::json!("reflux-v2");
    assert!(ValueNet::from_json(&serde_json::to_string(&v3).unwrap()).is_err());
    let mut v4: serde_json::Value = serde_json::from_str(&json).unwrap();
    v4["version"] = serde_json::json!(VALUE_MODEL_VERSION + 99);
    assert!(ValueNet::from_json(&serde_json::to_string(&v4).unwrap()).is_err());
    // Version 2 without the p_nd head is invalid.
    let mut v4b: serde_json::Value = serde_json::from_str(&json).unwrap();
    v4b["version"] = serde_json::json!(VALUE_MODEL_VERSION_PAIR);
    assert!(ValueNet::from_json(&serde_json::to_string(&v4b).unwrap()).is_err());
    // Version 1 carrying a p_nd head is invalid.
    let mut v4c: serde_json::Value = serde_json::from_str(&json).unwrap();
    v4c["w3_pnd"] = serde_json::json!(vec![0.0f32; 8]);
    v4c["b3_pnd"] = serde_json::json!(0.0f32);
    assert!(ValueNet::from_json(&serde_json::to_string(&v4c).unwrap()).is_err());
    let mut v5: serde_json::Value = serde_json::from_str(&json).unwrap();
    v5["w3"] = serde_json::json!([0.0]);
    assert!(ValueNet::from_json(&serde_json::to_string(&v5).unwrap()).is_err());
    assert!(ValueNet::from_json("not json").is_err());
    assert_eq!(VALUE_MODEL_FORMAT, "reflux-value-net");
}

#[test]
fn pair_model_round_trip_and_prediction() {
    // Version 2 net: p_clear head (all zero weights -> logit 0 -> 0.5) and p_nd head
    // (all zero weights, bias -0.5 -> sigmoid(-0.5)).
    let mut net = ValueNet::zero(4, 4);
    net.version = VALUE_MODEL_VERSION_PAIR;
    net.w3_pnd = Some(vec![0.0; 4]);
    net.b3_pnd = Some(-0.5);
    let json = net.to_json();
    let parsed = ValueNet::from_json(&json).expect("v2 round trip parses");
    assert_eq!(parsed.version, VALUE_MODEL_VERSION_PAIR);
    assert!(parsed.has_pnd());
    let data = data();
    let st = ChallengeState::new(&data, 7);
    let f = ValueFeatures::from_state(&data, &st);
    let (pc, pnd) = parsed.predict_pair(&f);
    let (pc_state, pnd_state) = parsed.predict_state_pair(&data, &st);
    assert!((pc - 0.5).abs() < 1e-9, "zero p_clear head gives 0.5, got {pc}");
    let want_pnd = 1.0 / (1.0 + 0.5f64.exp());
    assert!((pnd - want_pnd).abs() < 1e-9, "p_nd {pnd} vs {want_pnd}");
    assert_eq!((pc, pnd), (pc_state, pnd_state));
    // A version 1 net has no p_nd head: its p_nd is 0.0 and p_clear is unchanged by predict_pair.
    let v1 = ValueNet::zero(4, 4);
    let (c1, n1) = v1.predict_pair(&f);
    assert_eq!(n1, 0.0);
    assert_eq!(c1, v1.predict(&f));

    // Tampered p_nd weight -> checksum error.
    let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();
    value["w3_pnd"][0] = serde_json::json!(0.123456);
    let err = ValueNet::from_json(&serde_json::to_string(&value).unwrap()).unwrap_err();
    assert!(err.contains("checksum"), "expected checksum error, got: {err}");
    // Missing b3_pnd / wrong w3_pnd length -> error.
    let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
    v.as_object_mut().unwrap().remove("b3_pnd");
    assert!(ValueNet::from_json(&serde_json::to_string(&v).unwrap()).is_err());
    let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
    v["w3_pnd"] = serde_json::json!([0.0]);
    assert!(ValueNet::from_json(&serde_json::to_string(&v).unwrap()).is_err());
}

#[test]
fn save_and_load_file_round_trip() {
    let net = ValueNet::zero(4, 4);
    let dir = std::env::temp_dir();
    let path = dir.join(format!("reflux_value_test_{}.rvw", std::process::id()));
    net.save(&path).expect("save");
    let loaded = ValueNet::load(&path).expect("load");
    assert_eq!(loaded.hidden1, 4);
    let _ = std::fs::remove_file(&path);
    assert!(ValueNet::load(&path).is_err(), "missing file must error");
}

#[test]
fn default_model_loads_and_predicts_sensibly() {
    let net = ValueNet::load_default().expect("embedded default value model must load");
    let data = data();

    // Fresh run: round 1 of 99, no lives, level 1. P(clear) should be moderate (the data policy
    // cleared 55% of fixed-rule episodes; the fresh-run prediction is ~0.6 with value_v2), not
    // 1.0 and not the 0.5 placeholder.
    let early = ChallengeState::new(&data, 9_200_000);
    let p_early = net.predict_state(&data, &early);
    assert!(p_early.is_finite() && (0.0..=1.0).contains(&p_early));

    // Healthy mid-run state (round 50, 2/2 lives, grown build): must be worth more than a
    // fresh run, because 49 rounds are already banked.
    let mut mid = ChallengeState::new(&data, 9_200_000);
    mid.round = 50;
    mid.player_level = 12;
    mid.total_battle_xp = 600;
    mid.player_alcohol_max = 28;
    mid.base_player_alcohol_max = 28;
    mid.hand_limit = 5;
    mid.max_lp = 2;
    mid.lp = 2;
    mid.coins = 400;
    mid.owned_unique_souls = 0x0000_0000_0000_0fff;
    mid.skill_ranks = [1; 10];
    let p_mid = net.predict_state(&data, &mid);
    assert!(p_mid.is_finite() && (0.0..=1.0).contains(&p_mid));

    // Healthy round-98 state, full build with 3/3 lives: should be well above a fresh run.
    let mut late_safe = ChallengeState::new(&data, 9_200_000);
    late_safe.round = 98;
    late_safe.player_level = 20;
    late_safe.total_battle_xp = 1900;
    late_safe.player_alcohol_max = 34;
    late_safe.base_player_alcohol_max = 34;
    late_safe.hand_limit = 7;
    late_safe.max_lp = 3;
    late_safe.lp = 3;
    late_safe.coins = 600;
    late_safe.owned_unique_souls = 0x0000_ffff_ffff_ffff;
    late_safe.skill_ranks = [3; 10];
    let p_safe = net.predict_state(&data, &late_safe);
    assert!(p_safe.is_finite() && (0.0..=1.0).contains(&p_safe));

    // Fragile round-98 state: zero lives left, thinned-out max (Cool Off penalties), low coins.
    let mut late_fragile = late_safe.clone();
    late_fragile.player_alcohol_max = 22;
    late_fragile.persistent_alcohol_max_bonus = -12;
    late_fragile.lp = 0;
    late_fragile.coins = 40;
    late_fragile.skill_ranks = [1; 10];
    let p_fragile = net.predict_state(&data, &late_fragile);
    assert!(p_fragile.is_finite() && (0.0..=1.0).contains(&p_fragile));

    // Monotonicity checks that must hold for a useful rest-of-run value:
    assert!(
        p_mid > p_early + 0.05,
        "banked progress should raise P(clear): fresh {p_early:.4}, mid {p_mid:.4}"
    );
    assert!(
        p_safe > p_early + 0.05,
        "a healthy round-98 state should beat a fresh run: {p_safe:.4} vs {p_early:.4}"
    );
    assert!(
        p_safe > p_fragile + 0.05,
        "zero lives + thinned max + low coins must lower P(clear): safe {p_safe:.4}, fragile {p_fragile:.4}"
    );
    assert!(
        p_safe > 0.80,
        "a healthy full-build round-98 state should be near certain: {p_safe:.4}"
    );
    assert!(
        (p_early - 0.5).abs() > 0.02 || (p_safe - 0.5).abs() > 0.02,
        "embedded model looks like the untrained placeholder"
    );
}
