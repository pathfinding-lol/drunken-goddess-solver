//! Shelf dealing and Change (reroll) distribution for Ver.1.0.2.
//!
//! Mirrors `SetupDrinkDeck` / `sample_single_drink` / `apply_drink_transforms` of the
//! decoded game (see `reference/pukey-ai_game-rules.md` section 8):
//!
//! * Pattern weights: (1 strong, 2 weak) 45, (2 strong, 1 weak) 45, (0 strong, 3 weak) 5,
//!   (3 strong, 0 weak) 5. Strong = ABV >= 4, weak = ABV < 4.
//! * Each slot: base drink vs unlocked house specials. Base weight floor is 60, each unlocked
//!   special for that tier has weight 50 (`base_rate = max(60, 100 - 10 * n_specials)`).
//! * Active rule transforms run before base transforms:
//!   Armageddon, Astaquila (Hellquila -> Astaquila), Hellspirytus (Hellmouth -> Hellspirytus
//!   100%, strong -> Hellspirytus 20%), Water Chaser (30% -> Water).
//!   The base `DrinkTransformRules` (Hellmouth -> Water / Hellspirytus) need their target drink
//!   "unlocked", which the release build never does, so they are skipped.
//!
//! Only the ABV behaviour class of a glass matters inside one turn, so every 1-ABV house
//! special maps to `GlassKind::M` and every 5-ABV house special maps to `GlassKind::Q`.

use crate::data::{GlassKind, RuleSet};
use std::collections::BTreeMap;

pub type ShelfKey = [GlassKind; 3];

/// Sort three glasses into the canonical multiset key.
pub fn shelf_key(mut g: [GlassKind; 3]) -> ShelfKey {
    g.sort();
    g
}

/// Distribution of the three glass ABV classes at the start of a new turn (no rules active).
///
/// The four base patterns only: 1-1-1 (5%), 5-1-1 (45%), 5-5-1 (45%), 5-5-5 (5%).
/// Unlocked house specials share the ABV of their tier (1 or 5), so the class distribution
/// does not depend on unlocks.
pub fn base_distribution() -> Vec<(ShelfKey, f64)> {
    vec![
        ([GlassKind::M, GlassKind::M, GlassKind::M], 0.05),
        ([GlassKind::M, GlassKind::M, GlassKind::Q], 0.45),
        ([GlassKind::M, GlassKind::Q, GlassKind::Q], 0.45),
        ([GlassKind::Q, GlassKind::Q, GlassKind::Q], 0.05),
    ]
}

/// Raw drink IDs (same numbering as `data/drinks.json`) used while sampling and transforming.
const ID_HELLMOUTH: u32 = 10;
const ID_HELLQUILA: u32 = 20;
const ID_WATER: u32 = 30;
const ID_HELLSPIRYTUS: u32 = 40;
const ID_ASTAQUILA: u32 = 120;

/// Weak house specials (ABV 1) in drink-ID order: Lucifabsinthe, Belphemead, Asmoretto.
const WEAK_SPECIAL_IDS: [u32; 3] = [50, 60, 70];
/// Strong house specials (ABV 5) in drink-ID order: Satavodka, Mammotreau, Leviavit, Beelzebourbon.
const STRONG_SPECIAL_IDS: [u32; 4] = [80, 90, 100, 110];

#[inline]
fn drink_abv(id: u32) -> i32 {
    match id {
        ID_HELLMOUTH => 1,
        ID_HELLQUILA => 5,
        ID_WATER => -3,
        ID_HELLSPIRYTUS => 9,
        50 | 60 | 70 => 1,
        80 | 90 | 100 | 110 => 5,
        ID_ASTAQUILA => 1, // placeholder; follows Femme's alcohol at resolution time
        _ => 0,
    }
}

/// Class of a finished (post-transform) drink.
fn kind_of(id: u32) -> GlassKind {
    match id {
        ID_WATER => GlassKind::W,
        ID_HELLSPIRYTUS => GlassKind::H,
        ID_ASTAQUILA => GlassKind::A,
        _ => {
            if drink_abv(id) >= 4 {
                GlassKind::Q
            } else {
                GlassKind::M
            }
        }
    }
}

/// Final distribution of a drink ID after all `apply_drink_transforms` steps.
///
/// Mirrors the early-return order of the game:
/// 1. Armageddon: strong -> Hellspirytus, weak -> Water.
/// 2. Astaquila rule + Hellquila -> Astaquila.
/// 3. Hellspirytus rule: Hellmouth -> Hellspirytus (100%); strong -> Hellspirytus (20%).
///    A successful transform returns immediately and skips Water Chaser.
/// 4. Water Chaser active: 30% -> Water.
fn transform_dist(id: u32, rules: &RuleSet) -> Vec<(u32, f64)> {
    let strong = drink_abv(id) >= 4;

    if rules.armageddon {
        return vec![(if strong { ID_HELLSPIRYTUS } else { ID_WATER }, 1.0)];
    }
    if rules.astaquila && id == ID_HELLQUILA {
        return vec![(ID_ASTAQUILA, 1.0)];
    }

    // Branches that did not early-return from the Hellspirytus rule go through Water Chaser.
    let mut out: Vec<(u32, f64)> = Vec::new();
    let mut survives = 1.0f64; // probability mass that reaches the Water Chaser step unchanged

    if rules.hellspirytus {
        if id == ID_HELLMOUTH {
            return vec![(ID_HELLSPIRYTUS, 1.0)];
        }
        if strong {
            out.push((ID_HELLSPIRYTUS, 0.2));
            survives = 0.8;
        }
    }

    if rules.water_chaser && survives > 0.0 {
        out.push((ID_WATER, survives * 0.3));
        out.push((id, survives * 0.7));
    } else {
        out.push((id, survives));
    }

    out
}

/// Sample one slot's pre-transform drink ID: `is_strong` selects the tier (ignored under
/// Sudden Death, which keeps only ABV 5 or 9 candidates).
fn slot_dist(is_strong: bool, rules: &RuleSet, unlocked_m: usize, unlocked_q: usize) -> Vec<(u32, f64)> {
    // Armageddon samples directly: strong slots Hellspirytus, weak slots Water.
    // (Under Sudden Death the weak slots are sampled with is_strong = true, matching the game.)
    if rules.armageddon {
        return vec![(
            if is_strong { ID_HELLSPIRYTUS } else { ID_WATER },
            1.0,
        )];
    }

    let sd = rules.sudden_death;
    let wc = rules.water_chaser;

    // (id, special?) candidates in drink-table order. Hellmouth/Hellquila are always unlocked.
    let mut candidates: Vec<(u32, bool)> = vec![(ID_HELLMOUTH, false), (ID_HELLQUILA, false)];
    // Transform-only drinks enter the pool as temporary drawable candidates under rules:
    // Hellspirytus under Sudden Death, Water under Water Chaser.
    if sd {
        candidates.push((ID_HELLSPIRYTUS, false));
    }
    if wc {
        candidates.push((ID_WATER, false));
    }
    for i in 0..unlocked_q.min(STRONG_SPECIAL_IDS.len() * 8) {
        candidates.push((STRONG_SPECIAL_IDS[i % STRONG_SPECIAL_IDS.len()], true));
    }
    for i in 0..unlocked_m.min(WEAK_SPECIAL_IDS.len() * 8) {
        candidates.push((WEAK_SPECIAL_IDS[i % WEAK_SPECIAL_IDS.len()], true));
    }

    let mut base: Vec<u32> = Vec::new();
    let mut specials: Vec<u32> = Vec::new();

    for (id, special) in candidates {
        let abv = drink_abv(id);
        if sd {
            if !matches!(abv, 5 | 9) {
                continue;
            }
        } else if (abv >= 4) != is_strong {
            continue;
        }
        if special {
            specials.push(id);
        } else {
            base.push(id);
        }
    }

    if specials.is_empty() || base.is_empty() {
        if !base.is_empty() {
            let p = 1.0 / base.len() as f64;
            return base.into_iter().map(|id| (id, p)).collect();
        }
        if !specials.is_empty() {
            // Every house special has the same tier weight (50), so this is uniform.
            let p = 1.0 / specials.len() as f64;
            return specials.into_iter().map(|id| (id, p)).collect();
        }
        // Defensive fallback: should not happen because Hellquila always survives Sudden Death
        // and Hellmouth always survives the tier filter.
        return vec![(if is_strong { ID_HELLQUILA } else { ID_HELLMOUTH }, 1.0)];
    }

    let n_sp = specials.len() as f64;
    let base_rate = (100.0 - 10.0 * n_sp).clamp(60.0, 100.0);
    let special_weight = 50.0;
    let total = base_rate + special_weight * n_sp;

    let mut out: Vec<(u32, f64)> = Vec::with_capacity(base.len() + specials.len());
    let pb = base_rate / total / base.len() as f64;
    for id in base {
        out.push((id, pb));
    }
    let ps = special_weight / total;
    for id in specials {
        out.push((id, ps));
    }
    out
}

fn add_combos(
    slot_dists: &[Vec<(u32, f64)>],
    idx: usize,
    cur: &mut Vec<u32>,
    prob: f64,
    out: &mut BTreeMap<Vec<u32>, f64>,
) {
    if idx == slot_dists.len() {
        *out.entry(cur.clone()).or_insert(0.0) += prob;
        return;
    }
    for (id, p) in &slot_dists[idx] {
        if *p <= 0.0 {
            continue;
        }
        cur.push(*id);
        add_combos(slot_dists, idx + 1, cur, prob * *p, out);
        cur.pop();
    }
}

fn transform_combos(
    sampled: &BTreeMap<Vec<u32>, f64>,
    rules: &RuleSet,
    out: &mut BTreeMap<Vec<u32>, f64>,
) {
    fn rec(
        ids: &[u32],
        idx: usize,
        cur: &mut Vec<u32>,
        prob: f64,
        rules: &RuleSet,
        out: &mut BTreeMap<Vec<u32>, f64>,
    ) {
        if idx == ids.len() {
            *out.entry(cur.clone()).or_insert(0.0) += prob;
            return;
        }
        for (final_id, p) in transform_dist(ids[idx], rules) {
            if p <= 0.0 {
                continue;
            }
            cur.push(final_id);
            rec(ids, idx + 1, cur, prob * p, rules, out);
            cur.pop();
        }
    }

    let mut cur = Vec::with_capacity(3);
    for (ids, p) in sampled {
        rec(ids, 0, &mut cur, *p, rules, out);
    }
}

/// Distribution of the three glasses after a Change, honouring the active rules and the
/// unlocked house specials. `unlocked` holds one entry per unlocked special (`M` = 1-ABV
/// special, `Q` = 5-ABV special).
///
/// Returns sorted `ShelfKey`s with summed probabilities; sorted by descending probability,
/// then by key. Probabilities sum to 1.
pub fn distribution(rules: &RuleSet, unlocked: &[GlassKind]) -> Vec<(ShelfKey, f64)> {
    let unlocked_m = unlocked.iter().filter(|k| **k == GlassKind::M).count();
    let unlocked_q = unlocked.iter().filter(|k| **k == GlassKind::Q).count();

    let strong_dist = slot_dist(true, rules, unlocked_m, unlocked_q);
    let weak_dist = if rules.sudden_death {
        // Sudden Death samples every slot from the strong (ABV 5 or 9) pool.
        strong_dist.clone()
    } else {
        slot_dist(false, rules, unlocked_m, unlocked_q)
    };

    // (strong count, weak count, weight) in SetupDrinkDeck order.
    let patterns: [(usize, usize, f64); 4] = [
        (1, 2, 45.0),
        (2, 1, 45.0),
        (0, 3, 5.0),
        (3, 0, 5.0),
    ];
    let total_weight: f64 = patterns.iter().map(|p| p.2).sum();

    let mut by_kind: BTreeMap<ShelfKey, f64> = BTreeMap::new();

    for (strong_n, weak_n, weight) in patterns {
        let pattern_prob = weight / total_weight;

        // Sample the three slots (strong slots first, weak slots after, as in the game).
        let mut slot_dists: Vec<Vec<(u32, f64)>> = Vec::with_capacity(3);
        for _ in 0..strong_n {
            slot_dists.push(strong_dist.clone());
        }
        for _ in 0..weak_n {
            slot_dists.push(weak_dist.clone());
        }

        let mut sampled: BTreeMap<Vec<u32>, f64> = BTreeMap::new();
        let mut cur = Vec::with_capacity(3);
        add_combos(&slot_dists, 0, &mut cur, 1.0, &mut sampled);

        // Apply transforms glass by glass.
        let mut transformed: BTreeMap<Vec<u32>, f64> = BTreeMap::new();
        transform_combos(&sampled, rules, &mut transformed);

        for (ids, p) in transformed {
            let mut kinds = [GlassKind::M; 3];
            for (i, id) in ids.iter().take(3).enumerate() {
                kinds[i] = kind_of(*id);
            }
            kinds.sort();
            *by_kind.entry(kinds).or_insert(0.0) += pattern_prob * p;
        }
    }

    let mut out: Vec<(ShelfKey, f64)> = by_kind
        .into_iter()
        .filter(|(_, p)| *p > 0.0)
        .collect();
    out.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    out
}
