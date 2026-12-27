//! Simple campaign agents used as baselines and for tests.
//!
//! The agents here are deliberately weak, honest baselines. The strong agents (`pukey-policy`,
//! `pukey-search`, `reflux`) are added by other modules and registered in
//! [`super::make_agent`].

use super::Agent;
use pukey_sim::state::TRICK_CHECK;
use pukey_sim::{Action, ChallengeState, GameData, Phase, NUM_ACTIONS};

/// Deterministic uniform-random legal-action agent. Every instance starts from the same internal
/// seed, so a fresh `RandomAgent` always plays the same actions from the same state.
pub struct RandomAgent {
    state: u64,
}

impl RandomAgent {
    pub fn new() -> Self {
        Self::with_seed(0x9E37_79B9_7F4A_7C15)
    }

    pub fn with_seed(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0xA5A5_5A5A_1234_5678 } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

impl Default for RandomAgent {
    fn default() -> Self {
        Self::new()
    }
}

impl Agent for RandomAgent {
    fn name(&self) -> &str {
        "random"
    }

    fn act(&mut self, data: &GameData, st: &ChallengeState) -> usize {
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(data, &mut mask);
        let mut legal = [0usize; NUM_ACTIONS];
        let mut n = 0usize;
        for (idx, &ok) in mask.iter().enumerate() {
            if ok {
                legal[n] = idx;
                n += 1;
            }
        }
        if n == 0 {
            return 0;
        }
        let pick = (self.next_u64() % n as u64) as usize;
        legal[pick]
    }
}

/// A weak hand-written baseline policy. It shows the campaign layer end to end; it is not meant to
/// be competitive with the trained/search agents.
///
/// - Board: accept, unless a free Change is available and no strong glass is on the known multiset.
/// - Trick phase: play Check on an unopened glass when possible, Cool Off when the smallest
///   possible positive drink would bust, otherwise Proceed.
/// - Glass pick: the legal slot estimated safest for the player and most likely to bust Femme,
///   using only the public belief (`BoardBelief::slot_drink_distribution`).
/// - Discard: first legal card. Rule suggestion: accept. Soul shop: leave.
pub struct HeuristicAgent;

impl Agent for HeuristicAgent {
    fn name(&self) -> &str {
        "heuristic"
    }

    fn act(&mut self, data: &GameData, st: &ChallengeState) -> usize {
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(data, &mut mask);
        let first_legal = || mask.iter().position(|&b| b).unwrap_or(0);

        match st.phase {
            Phase::BoardReroll => {
                if mask[Action::RerollBoard.to_index()]
                    && st.free_changes_left > 0
                    && board_is_weak(data, st)
                {
                    Action::RerollBoard.to_index()
                } else {
                    Action::AcceptBoard.to_index()
                }
            }
            Phase::TrickPhase => {
                if st.has_usable_active_trick(data, TRICK_CHECK) {
                    for slot in 0..3 {
                        let a = Action::UseCheck(slot).to_index();
                        if mask[a] {
                            return a;
                        }
                    }
                }
                let cool = Action::UseCoolOff.to_index();
                if mask[cool] && st.player_alcohol + st.hand_alcohol_offset() + 1 >= st.player_alcohol_max {
                    return cool;
                }
                if mask[Action::EndTrickPhase.to_index()] {
                    Action::EndTrickPhase.to_index()
                } else {
                    first_legal()
                }
            }
            Phase::SelectGlass => {
                let mut best = first_legal();
                let mut best_score = f64::NEG_INFINITY;
                for slot in 0..3 {
                    let a = Action::SelectGlass(slot).to_index();
                    if !mask[a] {
                        continue;
                    }
                    let score = slot_score(data, st, slot);
                    if score > best_score {
                        best_score = score;
                        best = a;
                    }
                }
                best
            }
            Phase::DiscardExcess
            | Phase::FamRuleSuggest
            | Phase::SoulShop
            | Phase::Terminal { .. } => first_legal(),
        }
    }
}

fn board_is_weak(data: &GameData, st: &ChallengeState) -> bool {
    !st.belief
        .multiset_drinks
        .iter()
        .any(|&d| data.drink(d as usize).alcohol >= 4)
}

/// Expected player alcohol delta for taking `slot`, using the public belief only.
fn expected_player_delta(data: &GameData, st: &ChallengeState, slot: usize) -> f64 {
    let dist = st.belief.slot_drink_distribution(slot);
    let rule_mult = st.glass_alcohol_rule_mult();
    let glass_mult = st.glass_mult[slot];
    let mut exp = 0.0f64;
    for (d, &p) in dist.iter().enumerate() {
        if p <= 0.0 {
            continue;
        }
        let drink = data.drink(d);
        let base = if drink.alcohol_follows_bartender {
            // Femme drinks first; approximate Astaquila with her current alcohol.
            st.fam_alcohol
        } else {
            drink.alcohol
        };
        let val = if drink.ignore_per_glass_effects {
            base
        } else {
            (base * rule_mult * glass_mult).clamp(-99, 99)
        };
        exp += p as f64 * val as f64;
    }
    exp + st.hand_alcohol_offset() as f64
}

/// Average probability that Femme busts when she drinks one of the glasses left after the player
/// takes `slot` (uniform over the remaining intact slots, public belief only).
fn expected_femme_bust_prob(data: &GameData, st: &ChallengeState, slot: usize) -> f64 {
    let rule_mult = st.glass_alcohol_rule_mult();
    let mut total = 0.0f64;
    let mut count = 0usize;
    for other in 0..3 {
        if other == slot || !st.glass_intact[other] {
            continue;
        }
        let dist = st.belief.slot_drink_distribution(other);
        let glass_mult = st.glass_mult[other];
        let mut bust_p = 0.0f64;
        for (d, &p) in dist.iter().enumerate() {
            if p <= 0.0 {
                continue;
            }
            let drink = data.drink(d);
            let delta = st.preview_fam_drink_delta(drink, rule_mult, glass_mult);
            let after = st.preview_fam_after_drink_from(data, st.fam_alcohol, delta);
            if after >= st.fam_alcohol_max {
                bust_p += p as f64;
            }
        }
        total += bust_p;
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        total / count as f64
    }
}

fn slot_score(data: &GameData, st: &ChallengeState, slot: usize) -> f64 {
    let p_delta = expected_player_delta(data, st, slot);
    let p_after = st.player_alcohol as f64 + p_delta;
    let no_bust = if st.pukey_kiss_active {
        true
    } else {
        p_after < st.player_alcohol_max as f64
    };
    let safety = if no_bust { 100.0 } else { -p_after };
    let bust_p = expected_femme_bust_prob(data, st, slot);
    safety + 60.0 * bust_p - 0.25 * p_delta.max(0.0) + 0.05 * p_delta.min(0.0)
}
