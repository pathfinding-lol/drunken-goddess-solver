//! Reference cases for the public `api::solve` entry point.
//!
//! These pin the turn-level outcome buckets (win now / overkill / bust / draw / continue)
//! against hand-checked situations and the public pukeygoddesscalc worked example.
//! The continuation value itself is covered by `value_shelf_tests.rs`.

use reflux_solver::api;
use reflux_solver::types::{Outcomes, SolveOutput, StateInput};
use serde_json::{json, Value};

fn state(v: Value) -> StateInput {
    serde_json::from_value(v).expect("test state must match StateInput")
}

fn solve(v: Value) -> SolveOutput {
    api::solve(&state(v)).expect("solve must succeed")
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-6,
        "expected {expected:.6}, got {actual:.6}"
    );
}

fn outcome_sum(o: &Outcomes) -> f64 {
    o.win_now + o.bust + o.draw + o.cont
}

fn assert_valid(out: &SolveOutput) {
    assert!(out.ok);
    assert!(out.ev.is_finite() && (0.0..=1.0).contains(&out.ev), "ev out of range: {}", out.ev);
    let sum = outcome_sum(&out.outcomes);
    close(sum, 1.0);
    assert!(out.outcomes.overkill <= out.outcomes.win_now + 1e-9);
}

// ---------------------------------------------------------------------------
// 1. Worked example (pukeygoddesscalc): Femme 41/45, you 19/23, shelf 5-1-1
// ---------------------------------------------------------------------------

#[test]
fn worked_example_blind_pick() {
    let out = solve(json!({
        "you": {"alcohol": 19, "max": 23},
        "femme": {"alcohol": 41, "max": 45},
        "shelf": ["hellquila", "hellmouth", "hellmouth"]
    }));
    assert_valid(&out);

    // No cards: the only first action is to proceed and pick a glass.
    assert_eq!(out.actions.len(), 1);
    assert_eq!(out.actions[0].kind, "proceed");

    // Pick +5 (1/3) -> 24 >= 23: you bust alone.
    // Pick +1 (2/3) -> 20; Femme takes +5 with 1/2 (46 >= 45: win) or +1 with 1/2 (continue).
    close(out.outcomes.win_now, 1.0 / 3.0);
    close(out.outcomes.bust, 1.0 / 3.0);
    close(out.outcomes.draw, 0.0);
    close(out.outcomes.cont, 1.0 / 3.0);
    close(out.outcomes.overkill, 0.0);
}

#[test]
fn worked_example_with_check() {
    let blind = solve(json!({
        "you": {"alcohol": 19, "max": 23},
        "femme": {"alcohol": 41, "max": 45},
        "shelf": ["hellquila", "hellmouth", "hellmouth"]
    }));
    let out = solve(json!({
        "you": {"alcohol": 19, "max": 23},
        "femme": {"alcohol": 41, "max": 45},
        "shelf": ["hellquila", "hellmouth", "hellmouth"],
        "hand": {"check": 1}
    }));
    assert_valid(&out);

    assert_eq!(out.actions[0].kind, "check");
    // Check reveals one glass safely: win-now 50%, bust 0%.
    close(out.outcomes.win_now, 0.5);
    close(out.outcomes.bust, 0.0);
    close(out.outcomes.draw, 0.0);
    close(out.outcomes.cont, 0.5);
    // Check must be at least as good as the blind pick.
    assert!(out.ev >= blind.ev - 1e-12);
    // The plan starts with the Check and branches on the two possible reveals.
    assert_eq!(out.plan.kind, "action");
    assert!(out.plan.label.contains("Check"));
    assert_eq!(out.plan.children.len(), 2);
}

// ---------------------------------------------------------------------------
// 2. Both bust -> draw rematch
// ---------------------------------------------------------------------------

#[test]
fn both_bust_is_a_draw() {
    let out = solve(json!({
        "you": {"alcohol": 10, "max": 15},
        "femme": {"alcohol": 10, "max": 13},
        "shelf": ["hellquila", "hellquila", "hellquila"]
    }));
    assert_valid(&out);
    close(out.outcomes.win_now, 0.0);
    close(out.outcomes.bust, 0.0);
    close(out.outcomes.draw, 1.0);
    close(out.outcomes.cont, 0.0);
}

// ---------------------------------------------------------------------------
// 3. Triple rule overkill: Femme 8/12, +5 x3 = +15 -> 23 (11 over max)
// ---------------------------------------------------------------------------

#[test]
fn triple_overkill_win() {
    let out = solve(json!({
        "you": {"alcohol": 0, "max": 40},
        "femme": {"alcohol": 8, "max": 12},
        "shelf": ["hellquila", "hellquila", "hellquila"],
        "rules": {"triple": true}
    }));
    assert_valid(&out);
    close(out.outcomes.win_now, 1.0);
    close(out.outcomes.overkill, 1.0);
    close(out.outcomes.bust, 0.0);
    close(out.outcomes.draw, 0.0);
    close(out.outcomes.cont, 0.0);
}

// ---------------------------------------------------------------------------
// 4. Femme's Blessing: equal turn deltas drop your max by 10
// ---------------------------------------------------------------------------

#[test]
fn femmes_blessing_busts_you() {
    let out = solve(json!({
        "you": {"alcohol": 5, "max": 15},
        "femme": {"alcohol": 0, "max": 30},
        "shelf": ["hellmouth", "hellmouth", "hellmouth"],
        "rules": {"femmesBlessing": true}
    }));
    assert_valid(&out);
    // Both drink +1: your turn delta (1) <= Femme's (1) -> your max becomes 5; 6 >= 5 busts you.
    close(out.outcomes.bust, 1.0);
    close(out.outcomes.win_now, 0.0);
    close(out.outcomes.cont, 0.0);
    close(out.ev, 0.0);
}

// ---------------------------------------------------------------------------
// 5. Pukey Kiss: you never drink, so you never bust
// ---------------------------------------------------------------------------

#[test]
fn pukey_kiss_never_busts_you() {
    let out = solve(json!({
        "you": {"alcohol": 11, "max": 15},
        "femme": {"alcohol": 0, "max": 20},
        "shelf": ["hellquila", "hellmouth", "hellmouth"],
        "hand": {"pukeyKiss": 1}
    }));
    assert_valid(&out);
    // Pukey Kiss Lv.1 needs max - 4 = 11 alcohol, so it is usable here and is the best first move.
    assert!(out.actions.iter().any(|a| a.kind == "pukeyKiss"), "actions: {:?}", out.actions);
    assert_eq!(out.actions[0].kind, "pukeyKiss");
    close(out.outcomes.bust, 0.0);
    close(out.outcomes.win_now, 0.0);
    close(out.outcomes.draw, 0.0);
    close(out.outcomes.cont, 1.0);
}

// ---------------------------------------------------------------------------
// 6. Demon's Decree: Femme's positive delta becomes a reduction
// ---------------------------------------------------------------------------

#[test]
fn demons_decree_inverts_femme_gain() {
    let out = solve(json!({
        "you": {"alcohol": 0, "max": 30},
        "femme": {"alcohol": 3, "max": 20},
        "shelf": ["hellquila", "hellmouth", "hellmouth"],
        "rules": {"demonsDecree": true}
    }));
    assert_valid(&out);
    // Femme +5 -> -min(5, 3) = -3 -> 0. Femme +1 -> -1 -> 2. Nobody busts this turn.
    close(out.outcomes.win_now, 0.0);
    close(out.outcomes.bust, 0.0);
    close(out.outcomes.draw, 0.0);
    close(out.outcomes.cont, 1.0);
}

// ---------------------------------------------------------------------------
// 7. Last Call: Femme only busts at max + 10; otherwise she drops to max - 6
// ---------------------------------------------------------------------------

#[test]
fn last_call_prevents_normal_bust() {
    let out = solve(json!({
        "you": {"alcohol": 0, "max": 40},
        "femme": {"alcohol": 10, "max": 12},
        "shelf": ["hellquila", "hellmouth", "hellmouth"],
        "rules": {"lastCall": true}
    }));
    assert_valid(&out);
    // Femme +5 would be 15: inside [12, 22), so she is set to 12 - 6 = 6 instead. Femme +1 -> 11.
    close(out.outcomes.win_now, 0.0);
    close(out.outcomes.bust, 0.0);
    close(out.outcomes.draw, 0.0);
    close(out.outcomes.cont, 1.0);
}

// ---------------------------------------------------------------------------
// 8. Change (Lock in vs Change) analysis
// ---------------------------------------------------------------------------

#[test]
fn change_analysis_with_free_change_and_coins() {
    let out = solve(json!({
        "you": {"alcohol": 19, "max": 23},
        "femme": {"alcohol": 41, "max": 45},
        "shelf": ["hellquila", "hellmouth", "hellmouth"],
        "hand": {"check": 1},
        "change": {"free": 2, "paid": 0, "base": 10, "coins": 100, "include": true}
    }));
    assert_valid(&out);
    let ch = out.change.as_ref().expect("change analysis must be present");
    assert!(!ch.shelves.is_empty());
    let mass: f64 = ch.shelves.iter().map(|s| s.prob).sum();
    close(mass, 1.0);
    assert!(matches!(ch.verdict.as_str(), "lock" | "change"), "verdict {}", ch.verdict);
    close(ch.lock_ev, out.ev);
    assert!(ch.change_ev.is_some());
    assert_eq!(ch.free_left, 2);
    assert_eq!(ch.next_cost, 0);
    for s in &ch.shelves {
        assert_eq!(s.shelf.len(), 3);
        assert!(s.prob > 0.0 && s.prob <= 1.0 + 1e-12);
        assert!(s.lock_ev.is_finite() && (0.0..=1.0).contains(&s.lock_ev));
    }
}

#[test]
fn change_unavailable_without_free_change_or_coins() {
    let out = solve(json!({
        "you": {"alcohol": 19, "max": 23},
        "femme": {"alcohol": 41, "max": 45},
        "shelf": ["hellquila", "hellmouth", "hellmouth"],
        "change": {"free": 0, "paid": 0, "base": 10, "coins": 0, "include": true}
    }));
    assert_valid(&out);
    let ch = out.change.as_ref().expect("change analysis must be present");
    assert!(ch.change_ev.is_none());
    assert_eq!(ch.verdict, "none");
    assert_eq!(ch.next_cost, 10);
    close(ch.lock_ev, out.ev);
}

// ---------------------------------------------------------------------------
// 9. Input validation
// ---------------------------------------------------------------------------

fn base_state() -> Value {
    json!({
        "you": {"alcohol": 10, "max": 20},
        "femme": {"alcohol": 10, "max": 20},
        "shelf": ["hellquila", "hellmouth", "hellmouth"]
    })
}

#[test]
fn rejects_shelf_with_wrong_length() {
    let mut v = base_state();
    v["shelf"] = json!(["hellquila", "hellmouth"]);
    assert!(api::solve(&state(v)).is_err());
}

#[test]
fn rejects_unknown_drink() {
    let mut v = base_state();
    v["shelf"] = json!(["hellquila", "hellmouth", "mystery_juice"]);
    assert!(api::solve(&state(v)).is_err());
}

#[test]
fn rejects_inconsistent_revealed_positions() {
    let mut v = base_state();
    v["revealed"] = json!(["hellquila", "hellquila", null]);
    let err = api::solve(&state(v)).expect_err("two revealed +5 glasses on a shelf with one +5 must fail");
    assert!(err.contains("revealed"), "error text: {err}");

    let mut v = base_state();
    v["revealed"] = json!(["water", null, null]);
    assert!(api::solve(&state(v)).is_err());
}

#[test]
fn revealed_position_changes_the_belief_and_plan() {
    // Same shelf as the worked example, but the Left glass is known to be +1.
    let out = solve(json!({
        "you": {"alcohol": 19, "max": 23},
        "femme": {"alcohol": 41, "max": 45},
        "shelf": ["hellquila", "hellmouth", "hellmouth"],
        "revealed": ["hellmouth", null, null]
    }));
    assert_valid(&out);
    // Picking the known +1 at Left: 20/23, then Femme is 50/50 between +5 (win now) and +1.
    close(out.outcomes.win_now, 0.5);
    close(out.outcomes.bust, 0.0);
    close(out.outcomes.cont, 0.5);
    close(out.outcomes.draw, 0.0);
}
