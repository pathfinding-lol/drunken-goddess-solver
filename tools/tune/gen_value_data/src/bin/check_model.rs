//! Loads a `.rvw` value model in Rust and prints sanity predictions on synthetic states.
//!
//! Usage: check_value_model <model.rvw>
//! Built by tools/tune/gen_value_data (both the fixed-rule and v8 variants use this bin).

use pukey_sim::{ChallengeState, GameData};

#[allow(dead_code)]
#[path = "../../../../../src/value_model.rs"]
mod value_model;
use value_model::{ValueFeatures, ValueNet};

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: check_value_model <model.rvw>");
        std::process::exit(2);
    });
    let net = match ValueNet::load(std::path::Path::new(&path)) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("load failed: {e}");
            std::process::exit(1);
        }
    };
    let data = GameData::load_embedded().expect("load data");
    println!(
        "loaded {path}: hidden {}/{} checksum {} metrics {:?}",
        net.hidden1, net.hidden2, net.checksum, net.metrics
    );

    let mut cases: Vec<(&str, ChallengeState)> = Vec::new();
    let early = ChallengeState::new(&data, 9_200_000);
    cases.push(("fresh run (round 1, lp 0, level 1)", early));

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
    mid.skill_ranks = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    cases.push(("mid run (round 50, lp 2/2)", mid));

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
    cases.push(("late run (round 98, lp 3/3, full build)", late_safe));

    let mut late_fragile = ChallengeState::new(&data, 9_200_000);
    late_fragile.round = 98;
    late_fragile.player_level = 20;
    late_fragile.total_battle_xp = 1900;
    late_fragile.player_alcohol_max = 22;
    late_fragile.base_player_alcohol_max = 34;
    late_fragile.persistent_alcohol_max_bonus = -12;
    late_fragile.hand_limit = 7;
    late_fragile.max_lp = 3;
    late_fragile.lp = 0;
    late_fragile.coins = 40;
    late_fragile.skill_ranks = [1; 10];
    cases.push(("late run (round 98, lp 0/3, fragile build)", late_fragile));

    for (label, st) in &cases {
        let f = ValueFeatures::from_state(&data, st);
        let p = net.predict(&f);
        println!("  P(clear | {label}) = {:.4}  (logit {:.3})", p, net.logit(&f));
    }

    // Optional parity mode: `check_value_model <model.rvw> --row <features.f32> <index>`
    // prints the model prediction for a raw feature row from a dataset file (used to check
    // that the Rust forward pass matches the Python trainer).
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 5 && args[2] == "--row" {
        let bytes = std::fs::read(&args[3]).expect("read features file");
        let row: usize = args[4].parse().expect("row index");
        let stride = value_model::VALUE_FEATURE_DIM * 4;
        assert!(bytes.len() >= (row + 1) * stride, "row out of range");
        let mut v = Vec::with_capacity(value_model::VALUE_FEATURE_DIM);
        for i in 0..value_model::VALUE_FEATURE_DIM {
            let off = row * stride + i * 4;
            v.push(f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]));
        }
        let f = ValueFeatures::from_slice(&v).unwrap();
        println!(
            "row {}: logit={:.6} predict={:.6}",
            row,
            net.logit(&f),
            net.predict(&f)
        );
    }
}
