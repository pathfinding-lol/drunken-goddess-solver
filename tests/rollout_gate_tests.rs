//! Tests for the `REFLUX_ROLLOUT` danger triggers (`lowlp`, `neartie`, `doping`, `nearbust`,
//! `danger`, `all`) and the `danger_state` helper in `campaign::reflux`.
//!
//! `danger_state` copies pukey's adaptive `t+1` lookahead gate
//! (`should_expand_second_turn` in `reference/pukey-ai/main/crates/pukey-engine/src/search.rs`):
//! last life, pending Doping casts, Doping in hand at high player alcohol, player alcohol
//! within 6 of the max, or Femme alcohol within 15 of her max.

use pukey_sim::action::CardKind;
use pukey_sim::state::{HandBuf, HandCard, TRICK_DOPING};
use pukey_sim::{ChallengeState, GameData};
use reflux_solver::campaign::reflux::{
    danger_state, doping_danger, nearbust_danger, parse_rollout_triggers, rollout_trigger,
    ROLLOUT_ALL, ROLLOUT_DANGER, ROLLOUT_DOPING, ROLLOUT_LOWLP, ROLLOUT_NEARBUST, ROLLOUT_NEARTIE,
};

/// A state outside every danger condition: lp 2, player 3/10 alcohol, Femme 10/40 alcohol,
/// no pending Doping cast, empty hand.
fn neutral_state() -> ChallengeState {
    let data = GameData::load_embedded().expect("embedded game data loads");
    let mut st = ChallengeState::new(&data, 12_345);
    st.lp = 2;
    st.player_alcohol_max = 10;
    st.player_alcohol = 3;
    st.fam_alcohol_max = 40;
    st.fam_alcohol = 10;
    st.pending_doping_casts = [0; 4];
    st.hand = HandBuf::new();
    st
}

fn doping_card() -> HandCard {
    HandCard {
        kind: CardKind::Active(TRICK_DOPING as u8),
        remain_turns: 0,
        sealed: false,
    }
}

fn check_card() -> HandCard {
    HandCard {
        kind: CardKind::Active(0),
        remain_turns: 0,
        sealed: false,
    }
}

#[test]
fn neutral_state_is_not_dangerous() {
    let st = neutral_state();
    assert!(!doping_danger(&st));
    assert!(!nearbust_danger(&st));
    assert!(!danger_state(&st));
}

#[test]
fn parse_rollout_triggers_accepts_all_names() {
    assert_eq!(parse_rollout_triggers(""), Some(0));
    assert_eq!(parse_rollout_triggers("none"), Some(0));
    assert_eq!(parse_rollout_triggers("lowlp"), Some(ROLLOUT_LOWLP));
    assert_eq!(parse_rollout_triggers("neartie"), Some(ROLLOUT_NEARTIE));
    assert_eq!(parse_rollout_triggers("doping"), Some(ROLLOUT_DOPING));
    assert_eq!(parse_rollout_triggers("nearbust"), Some(ROLLOUT_NEARBUST));
    assert_eq!(parse_rollout_triggers("danger"), Some(ROLLOUT_DANGER));
    assert_eq!(parse_rollout_triggers("all"), Some(ROLLOUT_ALL));
    assert_eq!(
        parse_rollout_triggers("lowlp, doping"),
        Some(ROLLOUT_LOWLP | ROLLOUT_DOPING)
    );
    assert_eq!(parse_rollout_triggers(" Danger "), Some(ROLLOUT_DANGER));
    assert_eq!(
        parse_rollout_triggers("neartie,lowlp,doping,nearbust"),
        Some(ROLLOUT_ALL)
    );
}

#[test]
fn parse_rollout_triggers_bit_values_are_stable() {
    assert_eq!(ROLLOUT_LOWLP, 1);
    assert_eq!(ROLLOUT_NEARTIE, 2);
    assert_eq!(ROLLOUT_DOPING, 4);
    assert_eq!(ROLLOUT_NEARBUST, 8);
    // `danger` is pukey's gate (no neartie); `all` adds neartie.
    assert_eq!(ROLLOUT_DANGER, 13);
    assert_eq!(ROLLOUT_ALL, 15);
}

#[test]
fn parse_rollout_triggers_rejects_unknown_names() {
    assert_eq!(parse_rollout_triggers("bogus"), None);
    assert_eq!(parse_rollout_triggers("lowlp,bogus"), None);
}

#[test]
fn last_life_triggers_only_lowlp_and_danger() {
    let mut st = neutral_state();
    st.lp = 0;
    assert!(danger_state(&st));
    assert!(!doping_danger(&st));
    assert!(!nearbust_danger(&st));
    assert!(rollout_trigger(ROLLOUT_LOWLP, &st, 0.9, 0.02));
    assert!(rollout_trigger(ROLLOUT_DANGER, &st, 0.9, 0.02));
    assert!(!rollout_trigger(ROLLOUT_DOPING, &st, 0.9, 0.02));
    assert!(!rollout_trigger(ROLLOUT_NEARBUST, &st, 0.9, 0.02));
}

#[test]
fn pending_doping_casts_trigger_doping_and_danger() {
    let mut st = neutral_state();
    st.pending_doping_casts[2] = 1;
    assert!(doping_danger(&st));
    assert!(!nearbust_danger(&st));
    assert!(danger_state(&st));
    assert!(rollout_trigger(ROLLOUT_DOPING, &st, 0.9, 0.02));
    assert!(rollout_trigger(ROLLOUT_DANGER, &st, 0.9, 0.02));
    assert!(!rollout_trigger(ROLLOUT_LOWLP, &st, 0.9, 0.02));
    assert!(!rollout_trigger(ROLLOUT_NEARBUST, &st, 0.9, 0.02));
}

#[test]
fn doping_in_hand_counts_only_at_high_player_alcohol() {
    let mut st = neutral_state();
    // Max 20 so that alcohol 10 is "half or more" without being near bust (10 + 6 < 20).
    st.player_alcohol_max = 20;
    st.hand = HandBuf::from_slice(&[doping_card(), check_card()]);
    // player_alcohol 9 of 20: 2*9 = 18 < 20 -> not high enough.
    st.player_alcohol = 9;
    assert!(!nearbust_danger(&st));
    assert!(!doping_danger(&st));
    assert!(!danger_state(&st));
    // player_alcohol 10 of 20: 2*10 = 20 >= 20 -> Doping danger, still not near bust.
    st.player_alcohol = 10;
    assert!(!nearbust_danger(&st));
    assert!(doping_danger(&st));
    assert!(danger_state(&st));
    assert!(rollout_trigger(ROLLOUT_DOPING, &st, 0.9, 0.02));
    assert!(!rollout_trigger(ROLLOUT_NEARBUST, &st, 0.9, 0.02));
    // A hand without the Doping card is not Doping danger at the same alcohol.
    st.hand = HandBuf::from_slice(&[check_card(), check_card()]);
    assert!(!doping_danger(&st));
    assert!(!danger_state(&st));
}

#[test]
fn player_and_femme_near_bust_thresholds() {
    let mut st = neutral_state();
    // Player: +6 threshold. 3/10 is safe, 4/10 is near bust.
    assert!(!nearbust_danger(&st));
    st.player_alcohol = 4;
    assert!(nearbust_danger(&st));
    assert!(danger_state(&st));
    assert!(rollout_trigger(ROLLOUT_NEARBUST, &st, 0.9, 0.02));
    assert!(!rollout_trigger(ROLLOUT_DOPING, &st, 0.9, 0.02));
    // Femme: +15 threshold. Back to a safe player, 24/40 is safe, 25/40 is near bust.
    st.player_alcohol = 3;
    st.fam_alcohol = 24;
    assert!(!nearbust_danger(&st));
    st.fam_alcohol = 25;
    assert!(nearbust_danger(&st));
    assert!(danger_state(&st));
}

#[test]
fn neartie_trigger_uses_the_tie_threshold_only() {
    let st = neutral_state();
    assert!(!danger_state(&st));
    assert!(rollout_trigger(ROLLOUT_NEARTIE, &st, 0.01, 0.02));
    assert!(rollout_trigger(ROLLOUT_NEARTIE, &st, 0.02, 0.02));
    assert!(!rollout_trigger(ROLLOUT_NEARTIE, &st, 0.03, 0.02));
    assert!(rollout_trigger(ROLLOUT_ALL, &st, 0.01, 0.02));
    assert!(!rollout_trigger(ROLLOUT_ALL, &st, 0.03, 0.02));
    assert!(!rollout_trigger(ROLLOUT_DANGER, &st, 0.0, 0.02));
    assert!(!rollout_trigger(0, &st, 0.0, 0.02));
}
