//! Learned hand-card value added to the exact `W` leaf.
//!
//! The exact continuation table `W(p_max, f_max, p_alc, f_alc)` prices the cardless game
//! (`src/value.rs`). Cards left in hand change the round-win probability. This module adds a
//! small learned correction:
//!
//! ```text
//! logit P(win the round | next-turn leaf) = logit(clamp(W, 1e-3, 1 - 1e-3)) + sum_j w_j phi_j
//! ```
//!
//! where `phi_j` are 39 hand + context features (counts of each active trick, Demon's Liver
//! cards and Bad Buzz, plus counts x player headroom and counts x Femme headroom). With an
//! empty hand every feature is zero and the value is exactly `W`.
//!
//! Weights come from `models/hand_values.json` (fitted on seeded simulator episodes by
//! `tools/tune/fit_hand_values.py`; see `docs/SOLVER.md`). Feature names in the JSON must match
//! [`hand_feature_names`]; the weights are reordered into the canonical order at load time.

use crate::data::NUM_TRICKS;
use crate::types::LeafHand;
use serde_json::Value;
use std::path::Path;
use std::sync::OnceLock;

/// Base feature names (before interactions): 10 active trick counts, 4 liver counts, buzz.
pub const BASE_HAND_FEATURES: [&str; 15] = [
    "check",
    "double_fist",
    "cool_off",
    "demons_blessing",
    "bell",
    "breakthrough",
    "doping",
    "heaven_or_hell",
    "pukey_kiss",
    "resetting_shot",
    "liver1",
    "liver2",
    "liver3",
    "liver4",
    "buzz",
];

/// Count groups used for the headroom interactions: 10 active tricks, liver total, buzz.
const INTERACT_GROUPS: [&str; 12] = [
    "check",
    "double_fist",
    "cool_off",
    "demons_blessing",
    "bell",
    "breakthrough",
    "doping",
    "heaven_or_hell",
    "pukey_kiss",
    "resetting_shot",
    "liver_total",
    "buzz",
];

/// Total feature count: 15 base + 12 groups x 2 headroom interactions.
pub const HAND_FEATURE_DIM: usize = 39;

/// Canonical feature names in weight order.
pub fn hand_feature_names() -> Vec<String> {
    let mut names: Vec<String> = Vec::with_capacity(HAND_FEATURE_DIM);
    for b in BASE_HAND_FEATURES {
        names.push(b.to_string());
    }
    for g in INTERACT_GROUPS {
        names.push(format!("{g}_x_ph"));
        names.push(format!("{g}_x_fh"));
    }
    names
}

/// Compute the 39 features for a leaf hand and leaf alcohol state.
///
/// `ph = clamp(1 - p_alc / p_max, 0, 1)` is the player's remaining headroom fraction and
/// `fh = clamp(1 - f_alc / f_max, 0, 1)` is Femme's remaining headroom fraction.
pub fn hand_features(
    hand: &LeafHand,
    p_alc: i32,
    p_max: i32,
    f_alc: i32,
    f_max: i32,
) -> [f64; HAND_FEATURE_DIM] {
    let mut counts = [0.0f64; 12];
    for t in 0..NUM_TRICKS {
        counts[t] = f64::from(hand.active[t]);
    }
    let liver_total: u32 = hand.livers.iter().sum();
    counts[10] = f64::from(liver_total);
    counts[11] = f64::from(hand.buzz);

    let pm = p_max.max(1) as f64;
    let fm = f_max.max(1) as f64;
    let ph = (1.0 - f64::from(p_alc) / pm).clamp(0.0, 1.0);
    let fh = (1.0 - f64::from(f_alc) / fm).clamp(0.0, 1.0);

    let mut out = [0.0f64; HAND_FEATURE_DIM];
    for t in 0..NUM_TRICKS {
        out[t] = f64::from(hand.active[t]);
    }
    for (i, l) in hand.livers.iter().enumerate() {
        out[NUM_TRICKS + i] = f64::from(*l);
    }
    out[14] = f64::from(hand.buzz);
    let mut k = 15usize;
    for &c in &counts {
        out[k] = c * ph;
        out[k + 1] = c * fh;
        k += 2;
    }
    out
}

/// Learned hand-card weights for the `W` leaf (see module docs).
#[derive(Clone, Debug)]
pub struct HandValues {
    /// Weights in canonical [`hand_feature_names`] order.
    weights: [f64; HAND_FEATURE_DIM],
    /// Validation metrics from the JSON (for diagnostics only).
    meta: String,
}

impl HandValues {
    /// Load weights from a JSON file (`features` names + `weights`).
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("hand values: cannot read {}: {e}", path.display()))?;
        Self::from_json(&text)
    }

    /// Load the default weights: `REFLUX_HAND_VALUES` env path if set, else the JSON embedded
    /// at build time from `models/hand_values.json`.
    pub fn load_default() -> Result<Self, String> {
        static EMBEDDED: OnceLock<Result<HandValues, String>> = OnceLock::new();
        if let Ok(path) = std::env::var("REFLUX_HAND_VALUES") {
            if !path.trim().is_empty() {
                return Self::load(Path::new(path.trim()));
            }
        }
        EMBEDDED
            .get_or_init(|| Self::from_json(include_str!("../../models/hand_values.json")))
            .clone()
    }

    /// Parse the JSON model, mapping feature names onto the canonical order.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("hand values: bad JSON: {e}"))?;
        let feats = v
            .get("features")
            .and_then(|f| f.as_array())
            .ok_or_else(|| "hand values: missing 'features' array".to_string())?;
        let ws = v
            .get("weights")
            .and_then(|w| w.as_array())
            .ok_or_else(|| "hand values: missing 'weights' array".to_string())?;
        if feats.len() != HAND_FEATURE_DIM || ws.len() != HAND_FEATURE_DIM {
            return Err(format!(
                "hand values: expected {HAND_FEATURE_DIM} features and weights, got {} and {}",
                feats.len(),
                ws.len()
            ));
        }
        let canon = hand_feature_names();
        let mut weights = [0.0f64; HAND_FEATURE_DIM];
        let mut seen = [false; HAND_FEATURE_DIM];
        for (name_v, weight_v) in feats.iter().zip(ws.iter()) {
            let name = name_v
                .as_str()
                .ok_or_else(|| "hand values: feature name is not a string".to_string())?;
            let idx = canon
                .iter()
                .position(|c| c == name)
                .ok_or_else(|| format!("hand values: unknown feature '{name}'"))?;
            if seen[idx] {
                return Err(format!("hand values: duplicate feature '{name}'"));
            }
            let w = weight_v
                .as_f64()
                .ok_or_else(|| format!("hand values: weight for '{name}' is not a number"))?;
            if !w.is_finite() {
                return Err(format!("hand values: non-finite weight for '{name}'"));
            }
            weights[idx] = w;
            seen[idx] = true;
        }
        if seen.iter().any(|s| !s) {
            return Err("hand values: some canonical features are missing".to_string());
        }
        let mut meta = String::new();
        if let Some(val) = v.get("val") {
            meta = val.to_string();
        }
        Ok(HandValues { weights, meta })
    }

    /// Build from weights already in canonical feature order (tests, experiments).
    pub fn from_weights(weights: [f64; HAND_FEATURE_DIM]) -> Self {
        HandValues { weights, meta: String::new() }
    }

    /// Weights in canonical feature order.
    pub fn weights(&self) -> &[f64; HAND_FEATURE_DIM] {
        &self.weights
    }

    /// Validation metrics text from the model file (may be empty).
    pub fn meta(&self) -> &str {
        &self.meta
    }

    /// Logit correction `sum_j w_j phi_j` for a leaf hand at leaf state `(p_alc, p_max, f_alc, f_max)`.
    pub fn logit_offset(
        &self,
        hand: &LeafHand,
        p_alc: i32,
        p_max: i32,
        f_alc: i32,
        f_max: i32,
    ) -> f64 {
        let phi = hand_features(hand, p_alc, p_max, f_alc, f_max);
        let mut acc = 0.0f64;
        for (w, x) in self.weights.iter().zip(phi.iter()) {
            acc += w * x;
        }
        acc
    }

    /// Round-win probability `sigmoid(logit(W) + offset)` for a next-turn leaf: `W` clamped to
    /// `[1e-3, 1 - 1e-3]`, corrected by the learned hand value.
    pub fn hand_prob(
        &self,
        w: f64,
        hand: &LeafHand,
        p_alc: i32,
        p_max: i32,
        f_alc: i32,
        f_max: i32,
    ) -> f64 {
        let wc = w.clamp(1e-3, 1.0 - 1e-3);
        let logit = (wc / (1.0 - wc)).ln() + self.logit_offset(hand, p_alc, p_max, f_alc, f_max);
        1.0 / (1.0 + (-logit).exp())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hand(active: &[(usize, u32)], livers: [u32; 4], buzz: u32) -> LeafHand {
        let mut h = LeafHand { active: [0; NUM_TRICKS], livers, buzz };
        for &(t, n) in active {
            h.active[t] = n;
        }
        h
    }

    #[test]
    fn feature_list_matches_dimension_and_is_unique() {
        let names = hand_feature_names();
        assert_eq!(names.len(), HAND_FEATURE_DIM);
        for (i, a) in names.iter().enumerate() {
            assert!(!names[..i].contains(a), "duplicate feature {a}");
        }
    }

    #[test]
    fn empty_hand_has_zero_offset_and_returns_w() {
        let hv = HandValues { weights: [0.25; HAND_FEATURE_DIM], meta: String::new() };
        let h = LeafHand::default();
        for (w, p, pm, f, fm) in [(0.0f64, 0, 15, 0, 9), (0.42, 7, 15, 4, 9), (1.0, 14, 15, 8, 9)] {
            assert_eq!(hv.logit_offset(&h, p, pm, f, fm), 0.0);
            let expect = w.clamp(1e-3, 1.0 - 1e-3);
            assert!((hv.hand_prob(w, &h, p, pm, f, fm) - expect).abs() < 1e-12);
        }
    }

    #[test]
    fn features_count_cards_and_headroom() {
        let h = hand(&[(0, 2), (2, 1)], [0, 1, 0, 0], 1);
        let phi = hand_features(&h, 8, 16, 3, 12);
        assert_eq!(phi[0], 2.0); // check
        assert_eq!(phi[2], 1.0); // cool off
        assert_eq!(phi[11], 1.0); // liver2
        assert_eq!(phi[14], 1.0); // buzz
        // ph = 0.5, fh = 0.75
        assert!((phi[15] - 1.0).abs() < 1e-12); // check x ph
        assert!((phi[16] - 1.5).abs() < 1e-12); // check x fh
        // liver_total group is group 10 -> features 15 + 20, 15 + 21
        assert!((phi[35] - 0.5).abs() < 1e-12);
        assert!((phi[36] - 0.75).abs() < 1e-12);
        // buzz group is group 11 -> features 15 + 22, 15 + 23
        assert!((phi[37] - 0.5).abs() < 1e-12);
        assert!((phi[38] - 0.75).abs() < 1e-12);
    }

    #[test]
    fn json_roundtrip_reorders_features_by_name() {
        let names = hand_feature_names();
        let mut rev: Vec<String> = names.clone();
        rev.reverse();
        let ws: Vec<f64> = (0..HAND_FEATURE_DIM).rev().map(|i| i as f64 * 0.01).collect();
        let json = serde_json::json!({ "version": 1, "features": rev, "weights": ws });
        let hv = HandValues::from_json(&json.to_string()).unwrap();
        for i in 0..HAND_FEATURE_DIM {
            assert!((hv.weights()[i] - i as f64 * 0.01).abs() < 1e-12, "feature {i}");
        }
    }

    #[test]
    fn json_rejects_missing_duplicate_and_unknown_features() {
        let names = hand_feature_names();
        let ws = vec![0.0; HAND_FEATURE_DIM];
        let mut missing = names.clone();
        missing.pop();
        let bad = serde_json::json!({ "features": missing, "weights": ws });
        assert!(HandValues::from_json(&bad.to_string()).is_err());
        let mut dup = names.clone();
        dup[0] = names[1].clone();
        let bad = serde_json::json!({ "features": dup, "weights": ws });
        assert!(HandValues::from_json(&bad.to_string()).is_err());
        let mut unknown = names.clone();
        unknown[0] = "nope".to_string();
        let bad = serde_json::json!({ "features": unknown, "weights": ws });
        assert!(HandValues::from_json(&bad.to_string()).is_err());
    }

    #[test]
    fn positive_check_weight_raises_probability_monotonically() {
        let mut weights = [0.0; HAND_FEATURE_DIM];
        weights[0] = 0.5; // +0.5 logit per Check
        let hv = HandValues { weights, meta: String::new() };
        let none = LeafHand::default();
        let one = hand(&[(0, 1)], [0; 4], 0);
        let two = hand(&[(0, 2)], [0; 4], 0);
        let p0 = hv.hand_prob(0.4, &none, 5, 15, 2, 9);
        let p1 = hv.hand_prob(0.4, &one, 5, 15, 2, 9);
        let p2 = hv.hand_prob(0.4, &two, 5, 15, 2, 9);
        assert!(p0 < p1 && p1 < p2);
        let expect = 1.0 / (1.0 + (-((0.4f64 / 0.6).ln() + 0.5)).exp());
        assert!((p1 - expect).abs() < 1e-12);
    }
}
