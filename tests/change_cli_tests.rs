//! Unit tests for the Change DP core and the text formatter / CLI argument handling.

use reflux_solver::change::{change_now_value, dp_value};
use reflux_solver::format::{format_solve, pct};
use reflux_solver::types::{
    ActionOption, ChangeInfo, Outcomes, PlanNode, ShelfOdds, SolveOutput,
};
use std::collections::HashMap;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

/// Two shelves: half the time a great shelf (lock 0.9), half the time a bad shelf (lock 0.1).
const TWO: [(f64, f64); 2] = [(0.5, 0.9), (0.5, 0.1)];

#[test]
fn no_changes_returns_the_average_lock_value() {
    let mut memo = HashMap::new();
    let v = dp_value(&TWO, 0, 0, 10, 1, 0, &mut memo);
    assert!(close(v, 0.5), "expected 0.5, got {v}");

    // Coins below the first paid cost do not help.
    let mut memo = HashMap::new();
    let v = dp_value(&TWO, 0, 0, 10, 1, 9, &mut memo);
    assert!(close(v, 0.5), "expected 0.5, got {v}");
}

#[test]
fn free_change_is_used_only_on_bad_shelves() {
    // One free Change: keep the 0.9 shelf, reroll the 0.1 shelf (whose expected lock is 0.5).
    let mut memo = HashMap::new();
    let v = dp_value(&TWO, 1, 0, 10, 1, 0, &mut memo);
    assert!(close(v, 0.70), "1 free: expected 0.70, got {v}");

    // Two free Changes: the bad shelf can be rerolled twice, so its value is 0.70.
    let mut memo = HashMap::new();
    let v = dp_value(&TWO, 2, 0, 10, 1, 0, &mut memo);
    assert!(close(v, 0.80), "2 free: expected 0.80, got {v}");
}

#[test]
fn paid_changes_escalate_one_x_two_x_three_x_base() {
    // coins = 10 -> only the 1x10 Change is affordable: bad shelf becomes 0.5 -> 0.70.
    let mut memo = HashMap::new();
    let v = dp_value(&TWO, 0, 0, 10, 1, 10, &mut memo);
    assert!(close(v, 0.70), "coins 10: expected 0.70, got {v}");

    // coins = 30 -> 10 then 20: bad shelf: 0.1 -> 0.5 -> 0.70; good shelf keeps 0.9 -> 0.80.
    let mut memo = HashMap::new();
    let v = dp_value(&TWO, 0, 0, 10, 1, 30, &mut memo);
    assert!(close(v, 0.80), "coins 30: expected 0.80, got {v}");

    // coins = 60 -> 10, 20, 30: adds another reroll layer -> 0.85.
    let mut memo = HashMap::new();
    let v = dp_value(&TWO, 0, 0, 10, 1, 60, &mut memo);
    assert!(close(v, 0.85), "coins 60: expected 0.85, got {v}");

    // coins = 59 -> 10, 20 are affordable, then the 30 one is not (only 29 left): same as coins 30.
    let mut memo = HashMap::new();
    let v = dp_value(&TWO, 0, 0, 10, 1, 59, &mut memo);
    assert!(close(v, 0.80), "coins 59: expected 0.80, got {v}");
}

#[test]
fn coin_multiplier_scales_every_paid_change() {
    // Double (x2): first paid Change costs 20.
    let mut memo = HashMap::new();
    let v = dp_value(&TWO, 0, 0, 10, 2, 20, &mut memo);
    assert!(close(v, 0.70), "mult 2, coins 20: expected 0.70, got {v}");

    // 60 coins at x2 buys the 20 and 40 Changes, not the 60 one (0 left).
    let mut memo = HashMap::new();
    let v = dp_value(&TWO, 0, 0, 10, 2, 60, &mut memo);
    assert!(close(v, 0.80), "mult 2, coins 60: expected 0.80, got {v}");

    // Triple (x3): first paid Change costs 30.
    let mut memo = HashMap::new();
    let v = dp_value(&TWO, 0, 0, 10, 3, 29, &mut memo);
    assert!(close(v, 0.5), "mult 3, coins 29: expected 0.5, got {v}");
}

#[test]
fn paid_count_already_bought_shifts_the_next_cost() {
    // paid = 1 at x1: the next Change costs 2 x 10 = 20.
    let mut memo = HashMap::new();
    let v = dp_value(&TWO, 0, 1, 10, 1, 19, &mut memo);
    assert!(close(v, 0.5), "paid 1, coins 19: expected 0.5, got {v}");

    let mut memo = HashMap::new();
    let v = dp_value(&TWO, 0, 1, 10, 1, 20, &mut memo);
    assert!(close(v, 0.70), "paid 1, coins 20: expected 0.70, got {v}");
}

#[test]
fn change_now_value_reports_affordability_and_next_cost() {
    // Free Change left: costs 0, value is "before seeing a fresh shelf with one fewer free Change".
    let mut memo = HashMap::new();
    let (ev, cost) = change_now_value(&TWO, 1, 0, 10, 1, 0, &mut memo);
    assert_eq!(cost, 0);
    assert!(close(ev.unwrap(), 0.5), "free change ev: {ev:?}");

    // Two free Changes: changing now leaves one, so the value is 0.70.
    let mut memo = HashMap::new();
    let (ev, cost) = change_now_value(&TWO, 2, 0, 10, 1, 0, &mut memo);
    assert_eq!(cost, 0);
    assert!(close(ev.unwrap(), 0.70), "2 free change ev: {ev:?}");

    // No free Change, enough coins: pays 1 x base x mult, then is before the new shelf with paid = 1.
    let mut memo = HashMap::new();
    let (ev, cost) = change_now_value(&TWO, 0, 0, 10, 1, 10, &mut memo);
    assert_eq!(cost, 10);
    assert!(close(ev.unwrap(), 0.5), "paid change ev: {ev:?}");

    // Not enough coins: no Change possible; next cost is still reported.
    let mut memo = HashMap::new();
    let (ev, cost) = change_now_value(&TWO, 0, 0, 10, 1, 5, &mut memo);
    assert_eq!(ev, None);
    assert_eq!(cost, 10);

    // Multiplier and paid count apply to the reported cost too.
    let mut memo = HashMap::new();
    let (ev, cost) = change_now_value(&TWO, 0, 1, 10, 2, 39, &mut memo);
    assert_eq!(ev, None);
    assert_eq!(cost, 40);

    let mut memo = HashMap::new();
    let (ev, cost) = change_now_value(&TWO, 0, 1, 10, 2, 45, &mut memo);
    assert_eq!(cost, 40);
    assert!(close(ev.unwrap(), 0.5), "paid 1 x2 ev: {ev:?}");
}

#[test]
fn percent_formatting() {
    assert_eq!(pct(0.0), "0%");
    assert_eq!(pct(1.0 / 3.0), "33.3%");
    assert_eq!(pct(0.5), "50.0%");
    assert_eq!(pct(1.0), "100.0%");
    assert_eq!(pct(0.0001), "<0.1%");
    assert_eq!(pct(f64::NAN), "n/a");
    assert_eq!(pct(-0.0), "0%");
}

fn sample_output() -> SolveOutput {
    SolveOutput {
        ok: true,
        solver: "reflux-solver".to_string(),
        version: "0.1.0".to_string(),
        ev: 0.5,
        outcomes: Outcomes {
            win_now: 0.5,
            overkill: 0.0,
            bust: 0.0,
            draw: 0.0,
            cont: 0.5,
        },
        actions: vec![
            ActionOption {
                label: "Check on Left".to_string(),
                kind: "check".to_string(),
                ev: 0.5,
                detail: None,
            },
            ActionOption {
                label: "Proceed to glass pick".to_string(),
                kind: "proceed".to_string(),
                ev: 0.45,
                detail: Some("pick 1".to_string()),
            },
        ],
        plan: PlanNode {
            label: "Play Check on Left glass".to_string(),
            kind: "action".to_string(),
            prob: 1.0,
            ev: 0.5,
            children: vec![PlanNode {
                label: "Pick Left glass".to_string(),
                kind: "pick".to_string(),
                prob: 0.5,
                ev: 0.6,
                children: vec![],
                outcomes: Some(Outcomes {
                    win_now: 1.0,
                    overkill: 0.0,
                    bust: 0.0,
                    draw: 0.0,
                    cont: 0.0,
                }),
            }],
            outcomes: None,
        },
        change: Some(ChangeInfo {
            lock_ev: 0.5,
            change_ev: Some(0.45),
            verdict: "lock".to_string(),
            free_left: 1,
            next_cost: 0,
            shelves: vec![ShelfOdds {
                shelf: vec!["+1".to_string(), "+1".to_string(), "+5".to_string()],
                prob: 0.45,
                lock_ev: 0.4,
            }],
            note: "model note".to_string(),
        }),
        warnings: vec!["Doping has no effect on this turn".to_string()],
    }
}

#[test]
fn format_solve_contains_the_key_sections() {
    let text = format_solve(&sample_output());
    assert!(text.contains("Round win chance: 50.0%"), "{text}");
    assert!(text.contains("Win now 50.0%"), "{text}");
    assert!(text.contains("1. Check on Left"), "{text}");
    assert!(text.contains("Play Check on Left glass"), "{text}");
    assert!(text.contains("probability 50.0%"), "{text}");
    assert!(text.contains("outcomes: Win now 100.0%"), "{text}");
    assert!(text.contains("verdict: LOCK IN"), "{text}");
    assert!(text.contains("lock in 50.0% vs change 45.0%"), "{text}");
    assert!(text.contains("+1 +1 +5"), "{text}");
    assert!(text.contains("WARNINGS"), "{text}");
    assert!(text.contains("Doping has no effect on this turn"), "{text}");
}

#[test]
fn format_solve_handles_change_verdicts_and_missing_change() {
    let mut out = sample_output();
    out.change = None;
    let text = format_solve(&out);
    assert!(!text.contains("CHANGE (Lock in vs Change)"), "{text}");

    let mut out = sample_output();
    if let Some(c) = out.change.as_mut() {
        c.verdict = "change".to_string();
        c.change_ev = Some(0.6);
    }
    let text = format_solve(&out);
    assert!(text.contains("verdict: CHANGE"), "{text}");

    let mut out = sample_output();
    if let Some(c) = out.change.as_mut() {
        c.verdict = "none".to_string();
        c.change_ev = None;
        c.next_cost = 30;
    }
    let text = format_solve(&out);
    assert!(text.contains("verdict: CANNOT CHANGE"), "{text}");
    assert!(text.contains("change n/a"), "{text}");
}

#[test]
fn example_files_match_the_state_schema() {
    for path in ["examples/turn.json", "examples/turn_open.json"] {
        let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let state: reflux_solver::types::StateInput =
            serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {path}: {e}"));
        assert_eq!(state.shelf.len(), 3, "{path}: shelf needs 3 drinks");
        assert!(state.you.max >= 1 && state.femme.max >= 1, "{path}");
    }
}

#[test]
fn cli_rejects_bad_subcommands_and_options() {
    assert_eq!(reflux_solver::cli::run(&["nope".to_string()]), 2);
    assert_eq!(
        reflux_solver::cli::run(&["solve".to_string(), "--bogus".to_string()]),
        2
    );
    assert_eq!(
        reflux_solver::cli::run(&["live".to_string(), "--pid".to_string(), "abc".to_string()]),
        2
    );
    assert_eq!(
        reflux_solver::cli::run(&["live".to_string(), "--pid".to_string()]),
        2
    );
}
