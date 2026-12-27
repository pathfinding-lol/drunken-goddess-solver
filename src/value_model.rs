//! Rest-of-run value model for the 99-round Challenge campaign.
//!
//! The turn solver answers "what happens inside this turn". To price the future beyond the
//! turn it needs a value: the probability that the player clears the remaining rounds of the
//! run from a given campaign state. This module defines:
//!
//! - [`ValueFeatures`]: a fixed, documented vector of 72 normalized features extracted from a
//!   `pukey_sim::ChallengeState` (the 99-round simulator rules, shared with the benchmark).
//! - [`ValueNet`]: a small deterministic MLP (72 -> 64 -> 64 -> 1, SiLU, sigmoid) that maps
//!   features to `P(clear the run)`; version 2 files add a second output head `p_nd` =
//!   `P(clear the run with zero busts)` ([`ValueNet::predict_state_pair`]).
//! - Save / load in the `.rvw` JSON format (`reflux-value-net` v1 single head, v2 with the
//!   optional `p_nd` head) with a feature-spec id and an FNV-1a 64 checksum over the raw
//!   little-endian f32 weights.
//!
//! The weights are trained by `tools/tune/train_value.py` on GPU (CUDA; RTX 4070 and Kaggle
//! dual T4 presets) from seeded campaign rollouts of the reference policy. The trained file
//! (`models/value_v2.rvw`, trained on fixed-rule simulator rollouts of the pukey-ai v9-student
//! actor) is embedded as the default; `models/value_v1.rvw` (v8-simulator data) is kept for
//! history. A pure-Rust feature extraction lives here so the campaign layer and the tuning
//! tools share the exact same encoding.

use pukey_sim::action::CardKind;
use pukey_sim::data::SoulCategory;
use pukey_sim::state::{
    FAM_DEMONS_DECREE, FAM_DOUBLE, FAM_FEMMES_BLESSING, FAM_LAST_CALL, FAM_LIMIT, FAM_TRICK_TAX,
    FAM_TRIPLE,
};
use pukey_sim::{ChallengeState, GameData, Phase};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::OnceLock;

/// Identifier of the feature layout below. Any change to the feature list must bump this and
/// the model version, because old weights would silently misread new features.
pub const VALUE_FEATURE_SPEC: &str = "reflux-v1";
/// Number of features in [`ValueFeatures`].
pub const VALUE_FEATURE_DIM: usize = 72;
/// `.rvw` format tag.
pub const VALUE_MODEL_FORMAT: &str = "reflux-value-net";
/// `.rvw` format version.
pub const VALUE_MODEL_VERSION: u32 = 1;
/// Version 2 `.rvw` files add the optional second output head `p_nd` = P(clear the run with zero
/// busts) stored in `w3_pnd` / `b3_pnd`. Version 1 files stay valid: their `p_nd` is 0.0.
pub const VALUE_MODEL_VERSION_PAIR: u32 = 2;

/// Names of the 72 features, in index order. Kept next to the extractor so the two cannot
/// drift apart; the Python trainer never needs these (it reads `meta.json`).
pub const VALUE_FEATURE_NAMES: [&str; VALUE_FEATURE_DIM] = [
    // 0..20 run context
    "round_frac",                    // 0  round / 99
    "rounds_left_frac",              // 1  (99 - rounds played) / 99
    "lp_frac",                       // 2  lp / max_lp
    "max_lp_frac",                   // 3  max_lp / 3
    "lp_zero_flag",                  // 4  1 when lp == 0 (next loss ends the run)
    "player_level_frac",             // 5  player_level / 20
    "xp_progress_frac",              // 6  progress within the current level, 0..1
    "total_xp_frac",                 // 7  total_battle_xp / max challenge XP
    "coins_frac",                    // 8  coins / 999
    "coins_sqrt_frac",               // 9  sqrt(coins / 999): resolution at low coins
    "player_max_frac",               // 10 player_alcohol_max / max level value (34)
    "base_player_max_frac",          // 11 base_player_alcohol_max / 34
    "hand_limit_frac",               // 12 hand_limit / 7
    "unique_souls_frac",             // 13 owned unique souls / 41
    "unlocked_specials_frac",        // 14 unlocked house-special drinks / 8
    "mean_skill_rank_frac",          // 15 mean skill rank / 3
    "sum_skill_ranks_frac",          // 16 sum of skill ranks / 30
    "persistent_max_bonus_frac",     // 17 persistent_alcohol_max_bonus / 34 (negative)
    "run_alcohol_consumed_frac",     // 18 run_alcohol_consumed / 1000
    "total_busts_frac",              // 19 total_busts / 12
    // 20..35 turn and board
    "player_alcohol_ratio",          // 20 player_alcohol / player_alcohol_max
    "player_margin_frac",            // 21 (player_max - player_alcohol) / player_max, clamped 0..1
    "fam_alcohol_ratio",             // 22 fam_alcohol / fam_alcohol_max
    "fam_max_frac",                  // 23 fam_alcohol_max / 258
    "fam_margin_frac",               // 24 (fam_max - fam_alcohol) / fam_max, clamped -0.5..1
    "fam_rule_gauge_frac",           // 25 fam_rule_gauge / 3
    "free_changes_frac",             // 26 free_changes_left / 3
    "turn_in_round_frac",            // 27 turn_in_round / 30
    "hand_size_frac",                // 28 hand size / hand_limit
    "demon_liver_total_frac",        // 29 sum of Demon's Liver levels / 8
    "bad_buzz_total_frac",           // 30 Bad Buzz count / 4
    "shelf_specials_frac",           // 31 special drinks among intact glasses / 3
    "intact_glasses_frac",           // 32 intact glasses / 3
    "opened_glasses_frac",           // 33 opened glasses / 3
    "glass_mult_frac",               // 34 (max glass multiplier - 1) / 4
    "passive_free_change_frac",      // 35 passive_free_change_bonus / 2
    // 36..52 rules, round buffs and phase
    "rule_double",                   // 36 Double active
    "rule_triple",                   // 37 Triple active
    "rule_demons_decree",            // 38 Demon's Decree active
    "rule_last_call",                // 39 Last Call active
    "rule_femmes_blessing",          // 40 Femme's Blessing active
    "rule_trick_tax",                // 41 Trick Tax active
    "rule_limit",                    // 42 Limit active
    "active_rule_count_frac",        // 43 number of active rules / 4
    "glass_rule_mult_frac",          // 44 glass ABV multiplier (1/2/3) / 3
    "round_coin_mult_frac",          // 45 round_coin_multiplier / 3
    "round_free_change_frac",        // 46 round_free_change_bonus / 3
    "round_req_offset_frac",         // 47 round_req_alcohol_offset / 20
    "fam_table_level_frac",          // 48 effective Fam table level / 4
    "milestone_round_flag",          // 49 Level-4 milestone round
    "phase_board_reroll",            // 50 phase == BoardReroll
    "phase_trick",                   // 51 phase == TrickPhase
    "phase_select_glass",            // 52 phase == SelectGlass
    "phase_discard_excess",          // 53 phase == DiscardExcess
    "phase_fam_rule_suggest",        // 54 phase == FamRuleSuggest
    "phase_soul_shop",               // 55 phase == SoulShop
    "shop_is_lose_flag",             // 56 lose shop (retry after a bust)
    "shop_offers_frac",              // 57 non-empty shop offers / 3
    "next_round_alc_bonus_frac",     // 58 next_round_alc_bonus / 20
    "next_round_coin_mult_frac",     // 59 next_round_coin_mult / 3
    "next_round_free_change_frac",   // 60 next_round_free_change / 3
    "round_femme_penalty_frac",      // 61 round_femme_penalty / 20
    // 62..72 active cards in hand
    "hand_check",                    // 62 Check count / 3
    "hand_double_fist",              // 63 Double-Fist count / 3
    "hand_cool_off",                 // 64 Cool Off count / 3
    "hand_demons_blessing",          // 65 Demon's Blessing count / 3
    "hand_bell_of_confusion",        // 66 Bell of Confusion count / 3
    "hand_breakthrough",             // 67 Breakthrough count / 3
    "hand_doping",                   // 68 Doping count / 3
    "hand_heaven_or_hell",           // 69 Heaven or Hell count / 3
    "hand_pukey_kiss",               // 70 Pukey Kiss count / 3
    "hand_resetting_shot",           // 71 Resetting Shot count / 3
];

/// Fixed-size normalized feature vector. See [`VALUE_FEATURE_NAMES`] for the layout.
#[derive(Clone, Debug, PartialEq)]
pub struct ValueFeatures {
    pub v: [f32; VALUE_FEATURE_DIM],
}

impl ValueFeatures {
    /// Extract the feature vector from a campaign state.
    ///
    /// Deterministic, allocation-free, and defined for every `ChallengeState` (including
    /// terminal states). All values are finite; the clamps below are documented in
    /// [`VALUE_FEATURE_NAMES`].
    pub fn from_state(data: &GameData, st: &ChallengeState) -> Self {
        let mut f = [0.0f32; VALUE_FEATURE_DIM];

        // --- 0..20 run context -------------------------------------------------------
        let rounds_total = data.challenge.rounds.len().max(1) as f32;
        let round = st.round.clamp(1, data.challenge.rounds.len().max(1)) as f32;
        f[0] = round / rounds_total;
        f[1] = ((rounds_total - round) / rounds_total).clamp(0.0, 1.0);
        let max_lp = st.max_lp.max(1) as f32;
        f[2] = (st.lp as f32 / max_lp).clamp(0.0, 1.0);
        f[3] = (st.max_lp as f32 / 3.0).clamp(0.0, 1.0);
        f[4] = if st.lp <= 0 { 1.0 } else { 0.0 };
        let levels_total = data.player_levels.len().max(1) as f32;
        f[5] = (st.player_level as f32 / levels_total).clamp(0.0, 1.0);
        let (xp_lo, xp_hi) = data.challenge_xp_bounds(st.player_level.max(1));
        f[6] = if xp_hi > xp_lo {
            ((st.total_battle_xp - xp_lo) as f32 / (xp_hi - xp_lo) as f32).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let max_xp = data
            .challenge_xp_bounds(data.player_levels.len().max(1))
            .1
            .max(1) as f32;
        f[7] = (st.total_battle_xp.max(0) as f32 / max_xp).clamp(0.0, 1.25);
        let coin_max = data.max_coins.max(1) as f32;
        let coins = st.coins.max(0) as f32;
        f[8] = (coins / coin_max).clamp(0.0, 1.0);
        f[9] = (coins / coin_max).max(0.0).sqrt().clamp(0.0, 1.0);
        let max_level_alc = data
            .player_levels
            .iter()
            .map(|l| l.alcohol_max)
            .max()
            .unwrap_or(34)
            .max(1) as f32;
        f[10] = (st.player_alcohol_max as f32 / max_level_alc).clamp(0.0, 1.5);
        f[11] = (st.base_player_alcohol_max as f32 / max_level_alc).clamp(0.0, 1.5);
        let hand_limit_cap = 7.0f32;
        f[12] = (st.hand_limit.max(1) as f32 / hand_limit_cap).clamp(0.0, 1.0);
        let unique_total = data
            .souls
            .iter()
            .filter(|s| s.category == SoulCategory::Unique)
            .count()
            .max(1) as f32;
        f[13] = (st.owned_unique_souls.count_ones() as f32 / unique_total).clamp(0.0, 1.0);
        let unlocked_specials = (st.unlocked_drinks & data.special_drink_mask).count_ones() as f32;
        f[14] = (unlocked_specials / 8.0).clamp(0.0, 1.0);
        let rank_sum: f32 = st.skill_ranks.iter().map(|&r| r as f32).sum();
        let rank_cap = (st.skill_ranks.len() * 3).max(1) as f32;
        f[15] = (rank_sum / st.skill_ranks.len().max(1) as f32 / 3.0).clamp(0.0, 1.0);
        f[16] = (rank_sum / rank_cap).clamp(0.0, 1.0);
        f[17] = (st.persistent_alcohol_max_bonus as f32 / max_level_alc).clamp(-1.0, 0.0);
        f[18] = (st.run_alcohol_consumed.max(0) as f32 / 1000.0).clamp(0.0, 1.5);
        f[19] = (st.total_busts as f32 / 12.0).clamp(0.0, 1.0);

        // --- 20..35 turn and board ---------------------------------------------------
        let pmax = st.player_alcohol_max.max(1) as f32;
        let palc = st.player_alcohol.max(0) as f32;
        f[20] = (palc / pmax).clamp(0.0, 1.5);
        f[21] = ((pmax - palc) / pmax).clamp(0.0, 1.0);
        let fmax = st.fam_alcohol_max.max(1) as f32;
        let falc = st.fam_alcohol.max(0) as f32;
        f[22] = (falc / fmax).clamp(0.0, 1.5);
        // Challenge FamAlcoholMax cap: last round table value x HardFamAlcoholMaxMultiplier
        // (1.5 in the decoded rules; 172 x 1.5 = 258). Computed from the round table directly
        // so the feature extractor compiles against both the v8 and the fixed-rule simulator.
        let fam_cap = (data
            .challenge
            .rounds
            .iter()
            .map(|r| r.fam_alcohol_max)
            .max()
            .unwrap_or(1) as f32
            * 1.5)
            .max(1.0);
        f[23] = (st.fam_alcohol_max.max(0) as f32 / fam_cap).clamp(0.0, 1.5);
        f[24] = ((fmax - falc) / fmax).clamp(-0.5, 1.0);
        f[25] = (st.fam_rule_gauge as f32 / 3.0).clamp(0.0, 1.0);
        f[26] = (st.free_changes_left.max(0) as f32 / 3.0).clamp(0.0, 1.0);
        f[27] = (st.turn_in_round as f32 / 30.0).clamp(0.0, 1.0);
        let hand_size = st.hand.len() as f32;
        f[28] = (hand_size / st.hand_limit.max(1) as f32).clamp(0.0, 2.0);
        let mut trick_counts = [0.0f32; 10];
        let mut liver_total = 0.0f32;
        let mut buzz_total = 0.0f32;
        for card in st.hand.iter() {
            match card.kind {
                CardKind::Active(i) if (i as usize) < 10 => trick_counts[i as usize] += 1.0,
                CardKind::DemonsLiver(level) => liver_total += level as f32,
                CardKind::BadBuzz => buzz_total += 1.0,
                _ => {}
            }
        }
        f[29] = (liver_total / 8.0).clamp(0.0, 1.0);
        f[30] = (buzz_total / 4.0).clamp(0.0, 1.0);
        let mut shelf_specials = 0.0f32;
        let mut intact = 0.0f32;
        let mut opened = 0.0f32;
        let mut max_mult = 1i32;
        for i in 0..3 {
            if st.glass_intact[i] {
                intact += 1.0;
                let d = st.glass_drinks[i] as usize;
                if d < data.drinks.len() && ((data.special_drink_mask >> d) & 1) != 0 {
                    shelf_specials += 1.0;
                }
                max_mult = max_mult.max(st.glass_mult[i]);
            }
            if st.glass_opened[i] {
                opened += 1.0;
            }
        }
        f[31] = (shelf_specials / 3.0).clamp(0.0, 1.0);
        f[32] = (intact / 3.0).clamp(0.0, 1.0);
        f[33] = (opened / 3.0).clamp(0.0, 1.0);
        f[34] = (((max_mult.max(1) - 1).min(4)) as f32 / 4.0).clamp(0.0, 1.0);
        f[35] = (st.passive_free_change_bonus.max(0) as f32 / 2.0).clamp(0.0, 1.0);

        // --- 36..52 rules, round buffs and phase -------------------------------------
        f[36] = if st.has_active_fam_rule(FAM_DOUBLE) { 1.0 } else { 0.0 };
        f[37] = if st.has_active_fam_rule(FAM_TRIPLE) { 1.0 } else { 0.0 };
        f[38] = if st.has_active_fam_rule(FAM_DEMONS_DECREE) { 1.0 } else { 0.0 };
        f[39] = if st.has_active_fam_rule(FAM_LAST_CALL) { 1.0 } else { 0.0 };
        f[40] = if st.has_active_fam_rule(FAM_FEMMES_BLESSING) { 1.0 } else { 0.0 };
        f[41] = if st.has_active_fam_rule(FAM_TRICK_TAX) { 1.0 } else { 0.0 };
        f[42] = if st.has_active_fam_rule(FAM_LIMIT) { 1.0 } else { 0.0 };
        f[43] = (st.active_fam_rules.count_ones() as f32 / 4.0).clamp(0.0, 1.0);
        f[44] = (st.glass_alcohol_rule_mult() as f32 / 3.0).clamp(0.0, 1.0);
        f[45] = (st.round_coin_multiplier / 3.0).clamp(0.0, 1.0);
        f[46] = (st.round_free_change_bonus.max(0) as f32 / 3.0).clamp(0.0, 1.0);
        f[47] = (st.round_req_alcohol_offset.max(0) as f32 / 20.0).clamp(0.0, 1.0);
        f[48] = (st.effective_fam_table_level(data) as f32 / 4.0).clamp(0.0, 1.0);
        f[49] = if st.is_level4_milestone(data) { 1.0 } else { 0.0 };
        match st.phase {
            Phase::BoardReroll => f[50] = 1.0,
            Phase::TrickPhase => f[51] = 1.0,
            Phase::SelectGlass => f[52] = 1.0,
            Phase::DiscardExcess => f[53] = 1.0,
            Phase::FamRuleSuggest => f[54] = 1.0,
            Phase::SoulShop => f[55] = 1.0,
            Phase::Terminal { .. } => {}
        }
        f[56] = if st.shop_is_lose { 1.0 } else { 0.0 };
        let offers = st.shop_offers.iter().filter(|o| o.is_some()).count() as f32;
        f[57] = (offers / 3.0).clamp(0.0, 1.0);
        f[58] = (st.next_round_alc_bonus.max(0) as f32 / 20.0).clamp(0.0, 1.0);
        f[59] = (st.next_round_coin_mult / 3.0).clamp(0.0, 1.0);
        f[60] = (st.next_round_free_change.max(0) as f32 / 3.0).clamp(0.0, 1.0);
        f[61] = (st.round_femme_penalty.max(0) as f32 / 20.0).clamp(0.0, 1.0);

        // --- 62..72 active cards in hand ---------------------------------------------
        for i in 0..10 {
            f[62 + i] = (trick_counts[i] / 3.0).clamp(0.0, 1.0);
        }

        debug_assert!(f.iter().all(|x| x.is_finite()));
        Self { v: f }
    }

    /// Borrow the raw vector.
    pub fn as_slice(&self) -> &[f32] {
        &self.v
    }

    /// Copy the raw vector.
    pub fn to_vec(&self) -> Vec<f32> {
        self.v.to_vec()
    }

    /// Build from a raw slice (length must equal [`VALUE_FEATURE_DIM`]).
    pub fn from_slice(s: &[f32]) -> Option<Self> {
        if s.len() != VALUE_FEATURE_DIM {
            return None;
        }
        let mut v = [0.0f32; VALUE_FEATURE_DIM];
        v.copy_from_slice(s);
        Some(Self { v })
    }
}

/// Optional metrics stored alongside the weights in a `.rvw` file (informational only; the
/// checksum covers the weights, not this block).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ValueNetMetrics {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_bce: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_brier: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_acc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_rows: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_rows: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epochs: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_meta: Option<serde_json::Value>,
}

/// Small deterministic MLP: `D -> hidden1 -> hidden2 -> 1` (version 1) or `-> 2` (version 2:
/// `p_clear` and `p_nd`), SiLU activations, sigmoid outputs.
///
/// Weight layout (row-major, as stored in `.rvw` JSON):
/// - `w1`: `[hidden1][D]`, `b1`: `[hidden1]`
/// - `w2`: `[hidden2][hidden1]`, `b2`: `[hidden2]`
/// - `w3`: `[hidden2]`, `b3`: scalar (output 0 = `p_clear`, P(clear the run))
/// - `w3_pnd`: `[hidden2]`, `b3_pnd`: scalar (output 1 = `p_nd`, P(clear the run with zero
///   busts); version 2 files only, `None` in version 1 files)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ValueNet {
    pub format: String,
    pub version: u32,
    pub feature_spec: String,
    pub activation: String,
    pub hidden1: usize,
    pub hidden2: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub w3: Vec<f32>,
    pub b3: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w3_pnd: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b3_pnd: Option<f32>,
    #[serde(default)]
    pub checksum: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<ValueNetMetrics>,
}

fn fnv1a64_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn weights_checksum(net: &ValueNet) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for slice in [&net.w1, &net.b1, &net.w2, &net.b2, &net.w3] {
        for v in slice {
            h = fnv1a64_update(h, &v.to_le_bytes());
        }
    }
    h = fnv1a64_update(h, &net.b3.to_le_bytes());
    // Version 2: the optional p_nd head is covered by the checksum after `b3`.
    if let (Some(w3_pnd), Some(b3_pnd)) = (&net.w3_pnd, net.b3_pnd) {
        for v in w3_pnd {
            h = fnv1a64_update(h, &v.to_le_bytes());
        }
        h = fnv1a64_update(h, &b3_pnd.to_le_bytes());
    }
    format!("{h:016x}")
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl ValueNet {
    /// Build a net with zero output bias and small deterministic pseudo-random weights
    /// (useful as a placeholder before training). The output is always 0.5 with zero weights.
    pub fn zero(hidden1: usize, hidden2: usize) -> Self {
        let mut net = Self {
            format: VALUE_MODEL_FORMAT.to_string(),
            version: VALUE_MODEL_VERSION,
            feature_spec: VALUE_FEATURE_SPEC.to_string(),
            activation: "silu".to_string(),
            hidden1,
            hidden2,
            w1: vec![0.0; hidden1 * VALUE_FEATURE_DIM],
            b1: vec![0.0; hidden1],
            w2: vec![0.0; hidden2 * hidden1],
            b2: vec![0.0; hidden2],
            w3: vec![0.0; hidden2],
            b3: 0.0,
            w3_pnd: None,
            b3_pnd: None,
            checksum: String::new(),
            metrics: None,
        };
        net.checksum = weights_checksum(&net);
        net
    }

    /// Validate dimensions, finiteness, format fields and checksum.
    pub fn validate(&self) -> Result<(), String> {
        if self.format != VALUE_MODEL_FORMAT {
            return Err(format!(
                "value model: unsupported format '{}' (expected '{VALUE_MODEL_FORMAT}')",
                self.format
            ));
        }
        if self.version != VALUE_MODEL_VERSION && self.version != VALUE_MODEL_VERSION_PAIR {
            return Err(format!(
                "value model: unsupported version {} (expected {VALUE_MODEL_VERSION} or {VALUE_MODEL_VERSION_PAIR})",
                self.version
            ));
        }
        if self.feature_spec != VALUE_FEATURE_SPEC {
            return Err(format!(
                "value model: feature spec '{}' does not match '{VALUE_FEATURE_SPEC}'",
                self.feature_spec
            ));
        }
        if self.activation != "silu" {
            return Err(format!(
                "value model: unsupported activation '{}' (expected 'silu')",
                self.activation
            ));
        }
        if self.hidden1 == 0 || self.hidden1 > 1024 || self.hidden2 == 0 || self.hidden2 > 1024 {
            return Err(format!(
                "value model: bad hidden sizes {} / {}",
                self.hidden1, self.hidden2
            ));
        }
        let d = VALUE_FEATURE_DIM;
        let (h1, h2) = (self.hidden1, self.hidden2);
        if self.w1.len() != h1 * d || self.b1.len() != h1 {
            return Err(format!(
                "value model: layer 1 size mismatch (w1 {}, b1 {}, expected {h1}*{d}, {h1})",
                self.w1.len(),
                self.b1.len()
            ));
        }
        if self.w2.len() != h2 * h1 || self.b2.len() != h2 {
            return Err(format!(
                "value model: layer 2 size mismatch (w2 {}, b2 {}, expected {h2}*{h1}, {h2})",
                self.w2.len(),
                self.b2.len()
            ));
        }
        if self.w3.len() != h2 {
            return Err(format!(
                "value model: output layer size mismatch (w3 {}, expected {h2})",
                self.w3.len()
            ));
        }
        match (self.version, &self.w3_pnd, self.b3_pnd) {
            (VALUE_MODEL_VERSION, None, None) => {}
            (VALUE_MODEL_VERSION, _, _) => {
                return Err("value model: version 1 file must not carry a p_nd head".to_string());
            }
            (_, Some(w3_pnd), Some(_)) => {
                if w3_pnd.len() != h2 {
                    return Err(format!(
                        "value model: p_nd output layer size mismatch (w3_pnd {}, expected {h2})",
                        w3_pnd.len()
                    ));
                }
            }
            _ => {
                return Err(format!(
                    "value model: version {} file needs both w3_pnd and b3_pnd",
                    self.version
                ));
            }
        }
        if !self
            .w1
            .iter()
            .chain(self.b1.iter())
            .chain(self.w2.iter())
            .chain(self.b2.iter())
            .chain(self.w3.iter())
            .chain(std::iter::once(&self.b3))
            .chain(self.w3_pnd.iter().flat_map(|v| v.iter()))
            .chain(self.b3_pnd.iter())
            .all(|v| v.is_finite())
        {
            return Err("value model: non-finite weight".to_string());
        }
        let expected = weights_checksum(self);
        if self.checksum != expected {
            return Err(format!(
                "value model: checksum mismatch (file '{}', computed '{expected}')",
                self.checksum
            ));
        }
        Ok(())
    }

    /// Forward pass up to both output logits: `(logit p_clear, logit p_nd)`. The `p_nd` logit is
    /// `0.0` for version 1 files (which have no `p_nd` head; use [`ValueNet::has_pnd`] to tell).
    pub fn logit_pair(&self, f: &ValueFeatures) -> (f32, f32) {
        let d = VALUE_FEATURE_DIM;
        let h1 = self.hidden1;
        let h2 = self.hidden2;
        let mut a1 = [0.0f32; 128];
        let mut a2 = [0.0f32; 128];
        debug_assert!(h1 <= 128 && h2 <= 128);
        for i in 0..h1 {
            let row = &self.w1[i * d..(i + 1) * d];
            let mut acc = self.b1[i];
            for j in 0..d {
                acc += row[j] * f.v[j];
            }
            a1[i] = silu(acc);
        }
        for i in 0..h2 {
            let row = &self.w2[i * h1..(i + 1) * h1];
            let mut acc = self.b2[i];
            for j in 0..h1 {
                acc += row[j] * a1[j];
            }
            a2[i] = silu(acc);
        }
        let mut out = self.b3;
        for j in 0..h2 {
            out += self.w3[j] * a2[j];
        }
        let out_pnd = match (&self.w3_pnd, self.b3_pnd) {
            (Some(w3_pnd), Some(b3_pnd)) => {
                let mut z = b3_pnd;
                for j in 0..h2 {
                    z += w3_pnd[j] * a2[j];
                }
                z
            }
            _ => 0.0,
        };
        (out, out_pnd)
    }

    /// Forward pass up to the `p_clear` logit.
    pub fn logit(&self, f: &ValueFeatures) -> f32 {
        self.logit_pair(f).0
    }

    /// True when the model carries the `p_nd` head (version 2 files).
    pub fn has_pnd(&self) -> bool {
        self.w3_pnd.is_some() && self.b3_pnd.is_some()
    }

    /// Predict `P(clear the run)` for a feature vector, in `[0, 1]`.
    pub fn predict(&self, f: &ValueFeatures) -> f64 {
        let z = self.logit(f) as f64;
        1.0 / (1.0 + (-z).exp())
    }

    /// Predict `(P(clear the run), P(clear the run with zero busts))` for a feature vector.
    /// The second value is 0.0 for version 1 files (no `p_nd` head).
    pub fn predict_pair(&self, f: &ValueFeatures) -> (f64, f64) {
        let (zc, znd) = self.logit_pair(f);
        let pc = 1.0 / (1.0 + (-(zc as f64)).exp());
        let pnd = if self.has_pnd() {
            1.0 / (1.0 + (-(znd as f64)).exp())
        } else {
            0.0
        };
        (pc, pnd)
    }

    /// Predict directly from a campaign state.
    pub fn predict_state(&self, data: &GameData, st: &ChallengeState) -> f64 {
        self.predict(&ValueFeatures::from_state(data, st))
    }

    /// Predict `(p_clear, p_nd)` directly from a campaign state (`p_nd` = 0.0 for version 1).
    pub fn predict_state_pair(&self, data: &GameData, st: &ChallengeState) -> (f64, f64) {
        self.predict_pair(&ValueFeatures::from_state(data, st))
    }

    /// Serialize to `.rvw` JSON, recomputing the checksum.
    pub fn to_json(&self) -> String {
        let mut copy = self.clone();
        copy.checksum = weights_checksum(&copy);
        serde_json::to_string(&copy).expect("ValueNet serialization cannot fail")
    }

    /// Parse and validate `.rvw` JSON.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let net: ValueNet =
            serde_json::from_str(text).map_err(|e| format!("value model: invalid JSON: {e}"))?;
        net.validate()?;
        Ok(net)
    }

    /// Write the model to a file.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        std::fs::write(path, self.to_json())
            .map_err(|e| format!("value model: cannot write {}: {e}", path.display()))
    }

    /// Read a model from a file.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("value model: cannot read {}: {e}", path.display()))?;
        Self::from_json(&text)
    }

    /// Load the default trained model.
    ///
    /// Order: `REFLUX_VALUE_MODEL` environment variable (a `.rvw` path), then the model
    /// embedded at build time from `models/value_v2.rvw`.
    pub fn load_default() -> Result<Self, String> {
        static EMBEDDED: OnceLock<Result<ValueNet, String>> = OnceLock::new();
        if let Ok(path) = std::env::var("REFLUX_VALUE_MODEL") {
            if !path.trim().is_empty() {
                return Self::load(Path::new(path.trim()));
            }
        }
        EMBEDDED
            .get_or_init(|| Self::from_json(include_str!("../models/value_v2.rvw")))
            .clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_names_match_dim() {
        assert_eq!(VALUE_FEATURE_NAMES.len(), VALUE_FEATURE_DIM);
        assert_eq!(VALUE_FEATURE_NAMES[0], "round_frac");
        assert_eq!(VALUE_FEATURE_NAMES[VALUE_FEATURE_DIM - 1], "hand_resetting_shot");
    }

    #[test]
    fn zero_net_is_half() {
        let net = ValueNet::zero(64, 64);
        let data = GameData::load_default().expect("data");
        let st = ChallengeState::new(&data, 1);
        let f = ValueFeatures::from_state(&data, &st);
        assert!((net.predict(&f) - 0.5).abs() < 1e-9);
        net.validate().expect("valid zero net");
    }
}
