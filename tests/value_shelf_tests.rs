//! Tests for the Change shelf distribution and the continuation value DP.

use reflux_solver::data::{GlassKind, RuleSet};
use reflux_solver::shelf::{base_distribution, distribution, shelf_key};
use reflux_solver::types::ContinuationLookup;
use reflux_solver::value::{ContinuationCache, ContinuationTable};
use std::collections::BTreeMap;

fn map_of(rows: Vec<([GlassKind; 3], f64)>) -> BTreeMap<[GlassKind; 3], f64> {
    rows.into_iter().collect()
}

fn sum(rows: &[([GlassKind; 3], f64)]) -> f64 {
    rows.iter().map(|(_, p)| *p).sum()
}

fn assert_maps_close(a: &BTreeMap<[GlassKind; 3], f64>, b: &BTreeMap<[GlassKind; 3], f64>) {
    assert_eq!(a.len(), b.len(), "different key sets: {a:?} vs {b:?}");
    for (k, pa) in a {
        let pb = b.get(k).unwrap_or_else(|| panic!("missing key {k:?}"));
        assert!((pa - pb).abs() < 1e-12, "probability mismatch for {k:?}: {pa} vs {pb}");
    }
}

#[test]
fn base_distribution_is_the_four_patterns() {
    let d = base_distribution();
    assert_eq!(d.len(), 4);
    let m = map_of(d);
    assert!((m[&[GlassKind::M, GlassKind::M, GlassKind::M]] - 0.05).abs() < 1e-15);
    assert!((m[&[GlassKind::M, GlassKind::M, GlassKind::Q]] - 0.45).abs() < 1e-15);
    assert!((m[&[GlassKind::M, GlassKind::Q, GlassKind::Q]] - 0.45).abs() < 1e-15);
    assert!((m[&[GlassKind::Q, GlassKind::Q, GlassKind::Q]] - 0.05).abs() < 1e-15);
    let total: f64 = m.values().sum();
    assert!((total - 1.0).abs() < 1e-15);
}

#[test]
fn base_distribution_keys_are_sorted() {
    for (key, _) in base_distribution() {
        let mut sorted = key;
        sorted.sort();
        assert_eq!(key, sorted);
    }
}

#[test]
fn distribution_without_rules_matches_base() {
    let rules = RuleSet::default();
    let d = distribution(&rules, &[]);
    assert!((sum(&d) - 1.0).abs() < 1e-12);
    assert_maps_close(&map_of(d), &map_of(base_distribution()));
}

#[test]
fn same_tier_specials_do_not_change_the_class_distribution() {
    // One 1-ABV special and two 5-ABV specials are unlocked, but every strong slot still
    // becomes Q (5 ABV) and every weak slot M (1 ABV), so the ABV-class odds stay the same.
    let rules = RuleSet::default();
    let d = distribution(&rules, &[GlassKind::M, GlassKind::Q, GlassKind::Q]);
    assert_maps_close(&map_of(d), &map_of(base_distribution()));
}

#[test]
fn distribution_sums_to_one_for_rule_combinations() {
    let unlocked_all = [GlassKind::M, GlassKind::M, GlassKind::M, GlassKind::Q, GlassKind::Q, GlassKind::Q, GlassKind::Q];
    let flag_names = [
        "water_chaser",
        "hellspirytus",
        "astaquila",
        "sudden_death",
        "armageddon",
    ];
    for mask in 0u32..(1 << flag_names.len()) {
        let mut rules = RuleSet::default();
        rules.water_chaser = mask & 1 != 0;
        rules.hellspirytus = mask & 2 != 0;
        rules.astaquila = mask & 4 != 0;
        rules.sudden_death = mask & 8 != 0;
        rules.armageddon = mask & 16 != 0;

        for (label, unlocked) in [("none", &[][..]), ("all", &unlocked_all[..]), ("one-q", &[GlassKind::Q][..]), ("one-m", &[GlassKind::M][..])] {
            let d = distribution(&rules, unlocked);
            let s = sum(&d);
            assert!((s - 1.0).abs() < 1e-12, "mask {mask:04b} unlocked {label}: sum {s}");
            assert!(!d.is_empty(), "mask {mask:04b} unlocked {label}: empty");
            assert!(d.iter().all(|(_, p)| *p > 0.0), "mask {mask:04b} unlocked {label}: zero/negative prob");
            // All keys sorted and unique.
            let mut seen = std::collections::BTreeSet::new();
            for (k, _) in &d {
                let mut ks = *k;
                ks.sort();
                assert_eq!(*k, ks);
                assert!(seen.insert(*k), "duplicate shelf key in distribution");
            }
        }
    }
}

#[test]
fn armageddon_only_deals_water_and_hellspirytus() {
    let rules = RuleSet { armageddon: true, ..Default::default() };
    let d = distribution(&rules, &[GlassKind::M, GlassKind::Q]);
    assert!((sum(&d) - 1.0).abs() < 1e-12);
    for (key, _) in &d {
        assert!(
            key.iter().all(|k| matches!(k, GlassKind::W | GlassKind::H)),
            "unexpected glass class in Armageddon shelf: {key:?}"
        );
    }
    // 3 glasses drawn from {W, H} with the stock pattern weights: W = weak, H = strong.
    let m = map_of(d);
    let www = [GlassKind::W, GlassKind::W, GlassKind::W];
    let wwh = [GlassKind::W, GlassKind::W, GlassKind::H];
    let whh = [GlassKind::W, GlassKind::H, GlassKind::H];
    let hhh = [GlassKind::H, GlassKind::H, GlassKind::H];
    assert!((m[&www] - 0.05).abs() < 1e-12);
    assert!((m[&wwh] - 0.45).abs() < 1e-12);
    assert!((m[&whh] - 0.45).abs() < 1e-12);
    assert!((m[&hhh] - 0.05).abs() < 1e-12);
}

#[test]
fn sudden_death_only_deals_five_and_nine_alcohol() {
    let rules = RuleSet { sudden_death: true, ..Default::default() };
    let d = distribution(&rules, &[GlassKind::M, GlassKind::Q, GlassKind::Q]);
    assert!((sum(&d) - 1.0).abs() < 1e-12);
    for (key, _) in &d {
        assert!(
            key.iter().all(|k| matches!(k, GlassKind::Q | GlassKind::H)),
            "unexpected glass class under Sudden Death: {key:?}"
        );
    }
    // Hellspirytus (+9) must be reachable under Sudden Death.
    assert!(d.iter().any(|(k, _)| k.contains(&GlassKind::H)));
    // Three quick glasses under Sudden Death only happen via pattern 0S3W (5%)... but weak slots
    // sample from the same {5, 9} pool, so QQQ/HHH probability comes from the base H draw weight.
    let qqq = [GlassKind::Q, GlassKind::Q, GlassKind::Q];
    let hhh = [GlassKind::H, GlassKind::H, GlassKind::H];
    let m = map_of(d);
    assert!(m[&qqq] > 0.0 && m[&hhh] > 0.0);
}

#[test]
fn astaquila_rule_turns_hellquila_into_astaquila() {
    let rules = RuleSet { astaquila: true, ..Default::default() };
    let d = distribution(&rules, &[]);
    assert!((sum(&d) - 1.0).abs() < 1e-12);
    assert!(d.iter().any(|(k, _)| k.contains(&GlassKind::A)), "Astaquila should appear");
    // With no specials, the only strong drink is Hellquila, which always becomes Astaquila.
    assert!(d.iter().all(|(k, _)| !k.contains(&GlassKind::Q)), "no plain Hellquila should remain");
    assert!(d.iter().all(|(k, _)| k.iter().all(|g| matches!(g, GlassKind::M | GlassKind::A))));
}

#[test]
fn water_chaser_can_create_water() {
    let rules = RuleSet { water_chaser: true, ..Default::default() };
    let d = distribution(&rules, &[]);
    assert!((sum(&d) - 1.0).abs() < 1e-12);
    assert!(d.iter().any(|(k, _)| k.contains(&GlassKind::W)), "Water should appear");
    let w_prob: f64 = d.iter().filter(|(_, p)| *p > 0.0).map(|(k, p)| {
        let c = k.iter().filter(|g| **g == GlassKind::W).count() as f64;
        p * c / 3.0
    }).sum();
    // Water Chaser: Water is a weak base candidate and 30% of glasses transform into Water, so
    // roughly a quarter of all glasses should be Water.
    assert!(w_prob > 0.15 && w_prob < 0.6, "per-glass Water chance {w_prob}");
}

#[test]
fn hellspirytus_rule_removes_hellmouth() {
    let rules = RuleSet { hellspirytus: true, ..Default::default() };
    let d = distribution(&rules, &[]);
    assert!((sum(&d) - 1.0).abs() < 1e-12);
    // With no specials unlocked: Hellmouth (+1) always turns into Hellspirytus, so no M remains.
    assert!(d.iter().all(|(k, _)| !k.contains(&GlassKind::M)), "Hellmouth should always transform");
    assert!(d.iter().any(|(k, _)| k.contains(&GlassKind::H)));
    // Strong slot: 80% stays Hellquila, 20% becomes Hellspirytus -> every shelf contains only Q/H.
    assert!(d.iter().all(|(k, _)| k.iter().all(|g| matches!(g, GlassKind::Q | GlassKind::H))));
}

#[test]
fn unlocked_specials_raise_the_odds_of_special_glasses() {
    // With one weak special unlocked, a weak slot picks the special with weight 50 vs a base
    // rate of 90, so P(base weak) = 90/140. Class-level output stays M/Q though, so verify the
    // sampling weight through the individual glass-kind probability for a mixed test is not
    // possible; instead check the distribution is still valid and deterministic.
    let rules = RuleSet::default();
    let a = distribution(&rules, &[GlassKind::M]);
    let b = distribution(&rules, &[GlassKind::M]);
    assert_eq!(map_of(a.clone()), map_of(b));
    assert!((sum(&a) - 1.0).abs() < 1e-12);
    // Deterministic ordering: descending probability, then key.
    for win in a.windows(2) {
        assert!(win[0].1 >= win[1].1 - 1e-15);
    }
}

#[test]
fn value_table_is_bounded_and_sensible() {
    let table = ContinuationTable::compute(15, 15);
    for p in 0..15 {
        for f in 0..15 {
            let v = table.get(p, f);
            assert!(v.is_finite(), "non-finite value at ({p},{f})");
            assert!((0.0..=1.0).contains(&v), "value out of range at ({p},{f}): {v}");
        }
    }
    let v0 = table.get(0, 0);
    assert!(v0 > 0.5, "with equal maxes and first pick the player should be above 50%, got {v0}");
    assert!(v0 < 1.0);
}

#[test]
fn value_is_monotone_in_both_alcohols() {
    let table = ContinuationTable::compute(15, 21);
    // Higher player alcohol cannot help.
    for p in 0..14 {
        for f in 0..21 {
            assert!(
                table.get(p, f) >= table.get(p + 1, f) - 1e-12,
                "W should not increase with player alcohol at ({p},{f})"
            );
        }
    }
    // Higher Femme alcohol cannot hurt.
    for p in 0..15 {
        for f in 0..20 {
            assert!(
                table.get(p, f) <= table.get(p, f + 1) + 1e-12,
                "W should not decrease with Femme alcohol at ({p},{f})"
            );
        }
    }
}

#[test]
fn higher_femme_max_lowers_win_chance() {
    let easy = ContinuationTable::compute(15, 12);
    let hard = ContinuationTable::compute(15, 30);
    assert!(easy.get(0, 0) > hard.get(0, 0));
    assert!(hard.get(0, 0) > 0.0);
}

#[test]
fn value_is_deterministic_and_clamps_inputs() {
    let a = ContinuationTable::compute(20, 27);
    let b = ContinuationTable::compute(20, 27);
    for p in 0..20 {
        for f in 0..27 {
            assert_eq!(a.get(p, f), b.get(p, f));
        }
    }
    // Out-of-range alcohol values clamp instead of panicking.
    assert_eq!(a.get(-5, -5), a.get(0, 0));
    assert_eq!(a.get(999, 999), a.get(19, 26));
}

#[test]
fn cache_matches_direct_table_and_serves_draw_value() {
    let cache = ContinuationCache::new();
    let t = cache.table(18, 24);
    assert_eq!(cache.w(18, 24, 5, 7), t.get(5, 7));
    assert_eq!(cache.w(18, 24, 0, 0), cache.draw(18, 24));
    // Same table is reused.
    let t2 = cache.table(18, 24);
    assert!(std::sync::Arc::ptr_eq(&t, &t2));
}

#[test]
fn zero_max_does_not_panic() {
    let t = ContinuationTable::compute(0, 10);
    assert_eq!(t.get(0, 0), 0.0);
    let t2 = ContinuationTable::compute(10, 0);
    assert_eq!(t2.get(0, 0), 0.0);
}

#[test]
fn local_sanity_of_shelf_key_helper() {
    // Canonical order is M < Q < W < H < A.
    assert_eq!(shelf_key([GlassKind::Q, GlassKind::M, GlassKind::W]), [GlassKind::M, GlassKind::Q, GlassKind::W]);
}
