//! Turn-solver tests. They use a mock continuation value so every expectation is self-contained.

use reflux_solver::data::*;
use reflux_solver::solver::{solve_turn, TurnResult};
use reflux_solver::types::*;

struct Mock {
    w: f64,
}
impl ContinuationLookup for Mock {
    fn w(&self, _pm: i32, _fm: i32, _p: i32, _f: i32) -> f64 {
        self.w
    }
}

struct MockFn<F: Fn(i32, i32, i32, i32) -> f64 + Send + Sync>(F);
impl<F> ContinuationLookup for MockFn<F>
where
    F: Fn(i32, i32, i32, i32) -> f64 + Send + Sync,
{
    fn w(&self, pm: i32, fm: i32, p: i32, f: i32) -> f64 {
        (self.0)(pm, fm, p, f)
    }
}

fn cfg(you: (i32, i32), fem: (i32, i32)) -> TurnConfig {
    TurnConfig {
        p_alc: you.0,
        p_max: you.1,
        f_alc: fem.0,
        f_max: fem.1,
        rules: RuleSet::default(),
        hand: [0; NUM_TRICKS],
        ranks: [0; NUM_TRICKS],
        hand_offset: 0,
        unlocked: Vec::new(),
    }
}

fn g(s: &str) -> GlassKind {
    GlassKind::from_drink_key(s).unwrap()
}

fn run(c: &TurnConfig, shelf: [GlassKind; 3], cont: &dyn ContinuationLookup) -> TurnResult {
    solve_turn(c, shelf, [None, None, None], cont).unwrap()
}

fn run_rev(
    c: &TurnConfig,
    shelf: [GlassKind; 3],
    revealed: [Option<GlassKind>; 3],
    cont: &dyn ContinuationLookup,
) -> TurnResult {
    solve_turn(c, shelf, revealed, cont).unwrap()
}

fn approx(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-6, "expected {b}, got {a}");
}

fn outcome_sum(o: &Outcomes) -> f64 {
    o.win_now + o.bust + o.draw + o.cont
}

fn find_action<'a>(r: &'a TurnResult, kind: &str) -> &'a ActionOption {
    r.actions
        .iter()
        .find(|a| a.kind == kind)
        .unwrap_or_else(|| panic!("no action of kind {kind}; got {:?}", r.actions))
}

#[test]
fn pukeygoddesscalc_example_blind_pick() {
    // Femme 41/45, you 19/23, shelf +5 +1 +1, no cards: pick +5 (1/3) busts; pick +1 (2/3) then
    // Femme takes +5 (win) or +1 (continue) half the time each.
    let c = cfg((19, 23), (41, 45));
    let m = Mock { w: 0.5 };
    let r = run(&c, [g("hellquila"), g("hellmouth"), g("hellmouth")], &m);
    assert_eq!(r.actions.len(), 1);
    assert_eq!(r.actions[0].kind, "proceed");
    approx(r.ev, 0.5);
    approx(r.outcomes.win_now, 1.0 / 3.0);
    approx(r.outcomes.bust, 1.0 / 3.0);
    approx(r.outcomes.cont, 1.0 / 3.0);
    approx(r.outcomes.draw, 0.0);
    approx(outcome_sum(&r.outcomes), 1.0);
}

#[test]
fn pukeygoddesscalc_example_with_check() {
    // The same state with Check Lv.1: the reveal makes the pick safe and leaves Femme a 50/50
    // between the +5 and the +1, so win_now is 1/2 and bust is 0.
    let mut c = cfg((19, 23), (41, 45));
    c.hand[T_CHECK] = 1;
    let m = Mock { w: 0.5 };
    let r = run(&c, [g("hellquila"), g("hellmouth"), g("hellmouth")], &m);
    assert_eq!(r.actions[0].kind, "check");
    approx(r.actions[0].ev, 0.75);
    approx(r.ev, 0.75);
    approx(r.outcomes.win_now, 0.5);
    approx(r.outcomes.bust, 0.0);
    approx(r.outcomes.draw, 0.0);
    approx(r.outcomes.cont, 0.5);
    approx(outcome_sum(&r.outcomes), 1.0);
    // Proceed is still listed and is worse.
    let proceed = find_action(&r, "proceed");
    approx(proceed.ev, 0.5);
    // Plan root is the Check, with reveal branches.
    assert_eq!(r.plan.kind, "action");
    assert!(r.plan.label.contains("Check"));
    assert_eq!(r.plan.children.len(), 2); // +5 (1/3) and +1 (2/3)
    approx(r.plan.ev, 0.75);
}

#[test]
fn both_bust_is_draw() {
    let c = cfg((10, 15), (10, 13));
    let m = Mock { w: 0.5 };
    let r = run(&c, [g("hellquila"), g("hellquila"), g("hellquila")], &m);
    approx(r.outcomes.draw, 1.0);
    approx(r.outcomes.win_now, 0.0);
    approx(r.outcomes.bust, 0.0);
    approx(r.outcomes.cont, 0.0);
    approx(r.ev, 0.5); // draw value from the mock
}

#[test]
fn triple_rule_overkill() {
    let mut c = cfg((0, 40), (8, 12));
    c.rules.triple = true;
    let m = Mock { w: 0.0 };
    let r = run(&c, [g("hellquila"), g("hellquila"), g("hellquila")], &m);
    approx(r.ev, 1.0);
    approx(r.outcomes.win_now, 1.0);
    approx(r.outcomes.overkill, 1.0);
    approx(r.outcomes.bust, 0.0);
    approx(r.outcomes.cont, 0.0);
}

#[test]
fn femmes_blessing_busts_player() {
    let mut c = cfg((5, 15), (0, 30));
    c.rules.femmes_blessing = true;
    let m = Mock { w: 0.5 };
    let r = run(&c, [g("hellmouth"), g("hellmouth"), g("hellmouth")], &m);
    // Both drink +1: delta 1 <= 1, your max drops to 5 and 6 >= 5 busts you.
    approx(r.outcomes.bust, 1.0);
    approx(r.outcomes.win_now, 0.0);
    approx(r.ev, 0.0);
}

#[test]
fn pukey_kiss_moves_gain_and_never_busts_you() {
    let mut c = cfg((11, 15), (0, 20));
    c.hand[T_PUKEY_KISS] = 1;
    let m = Mock { w: 0.5 };
    let r = run(&c, [g("hellquila"), g("hellmouth"), g("hellmouth")], &m);
    // Pukey Kiss Lv.1 needs max - 4 = 11 alcohol: usable at 11.
    assert_eq!(r.actions[0].kind, "pukeyKiss");
    approx(r.actions[0].ev, 0.5);
    approx(r.outcomes.bust, 0.0);
    approx(r.outcomes.win_now, 0.0);
    approx(r.outcomes.draw, 0.0);
    approx(r.outcomes.cont, 1.0);
    // Proceed would risk the +5 and bust.
    let proceed = find_action(&r, "proceed");
    approx(proceed.ev, 1.0 / 3.0);
}

#[test]
fn demons_decree_inverts_femme_delta() {
    let mut c = cfg((0, 30), (3, 20));
    c.rules.demons_decree = true;
    let m = Mock { w: 0.5 };
    let r = run(&c, [g("hellquila"), g("hellmouth"), g("hellmouth")], &m);
    approx(r.outcomes.win_now, 0.0);
    approx(r.outcomes.bust, 0.0);
    approx(r.outcomes.cont, 1.0);
    approx(r.ev, 0.5);
}

#[test]
fn last_call_never_busts_femme() {
    let mut c = cfg((0, 40), (10, 12));
    c.rules.last_call = true;
    let m = Mock { w: 0.5 };
    let r = run(&c, [g("hellquila"), g("hellmouth"), g("hellmouth")], &m);
    // +5 would land 15 in [12, 22): Last Call drops her to 6 instead; +1 lands 11.
    approx(r.outcomes.win_now, 0.0);
    approx(r.outcomes.bust, 0.0);
    approx(r.outcomes.cont, 1.0);
}

#[test]
fn bell_rank0_success_is_50_percent() {
    let mut c = cfg((12, 99), (20, 30));
    c.hand[T_BELL] = 1;
    let m = Mock { w: 0.5 };
    let r = run(&c, [g("hellquila"), g("hellquila"), g("hellquila")], &m);
    assert_eq!(r.actions[0].kind, "bell");
    approx(r.actions[0].ev, 0.75);
    approx(r.ev, 0.75);
    approx(r.outcomes.win_now, 0.5);
    approx(r.outcomes.overkill, 0.0);
    approx(r.outcomes.cont, 0.5);
    approx(r.outcomes.bust, 0.0);
}

#[test]
fn bell_max_drinks_both_remaining() {
    let mut c = cfg((46, 99), (0, 30));
    c.hand[T_BELL] = 1;
    c.ranks[T_BELL] = 3; // Lv.MAX at 46+ alcohol: 100% two glasses
    let m = MockFn(|_pm, _fm, p, f| 0.001 * p as f64 + 0.01 * f as f64);
    let r = run(&c, [g("hellquila"), g("hellmouth"), g("hellmouth")], &m);
    assert_eq!(r.actions[0].kind, "bell");
    // Positions are unknown: 1/3 you get +5 (51) and Femme drinks two +1 (2) -> 0.071;
    // 2/3 you get +1 (47) and Femme drinks +5 +1 (6) -> 0.107. EV = (0.071 + 2 * 0.107) / 3.
    approx(r.ev, 0.095);
    approx(r.outcomes.cont, 1.0);
    approx(r.outcomes.win_now, 0.0);
}

#[test]
fn double_fist_picks_two_glasses() {
    let mut c = cfg((2, 30), (0, 40));
    c.hand[T_DOUBLE_FIST] = 1;
    let m = MockFn(|_pm, _fm, p, f| 0.01 * (p + f) as f64);
    let r = run(&c, [g("hellquila"), g("hellquila"), g("hellmouth")], &m);
    assert_eq!(r.actions[0].kind, "doubleFist");
    // Pick 2 of 3: 2/3 you drink +1 and +5 (you 8, Femme 5 from the other +5) and 1/3 you drink
    // two +5 (you 12, Femme 1 from the +1). You + Femme = 13 either way -> 0.13.
    approx(r.actions[0].ev, 0.13);
    approx(r.ev, 0.13);
    approx(r.outcomes.cont, 1.0);
    approx(r.outcomes.win_now, 0.0);
    approx(r.outcomes.bust, 0.0);
    // Proceed (pick 1): (0.08 + 2 * avg(0.08, 0.12)) / 3 = 0.0933.
    let proceed = find_action(&r, "proceed");
    approx(proceed.ev, 0.0933333333);
}

#[test]
fn heaven_or_hell_rank2_is_deterministic() {
    let mut c = cfg((26, 99), (20, 30));
    c.hand[T_HEAVEN_OR_HELL] = 1;
    c.ranks[T_HEAVEN_OR_HELL] = 2; // Lv.3 at 26+ alcohol: hit chance 100%
    let m = MockFn(|_pm, _fm, p, f| 0.001 * p as f64 + 0.01 * f as f64);
    let r = run(&c, [g("hellquila"), g("hellquila"), g("hellquila")], &m);
    assert_eq!(r.actions[0].kind, "heavenOrHell");
    assert!(r.actions[0].label.contains("Hellspirytus"));
    // Hit is certain: the target becomes +9; best pick is a +5 (31, Femme 25 or 29 -> 0.301).
    // If the coin were a 50/50, the miss branch (Water, best 0.273) would lower this to ~0.287.
    approx(r.actions[0].ev, 0.301);
    approx(r.outcomes.cont, 1.0);
    approx(r.outcomes.win_now, 0.0);
    approx(r.outcomes.bust, 0.0);
}

#[test]
fn cool_off_self_destructs_at_zero_max() {
    let mut c = cfg((10, 2), (0, 50));
    c.hand[T_COOL_OFF] = 1;
    let m = Mock { w: 0.5 };
    let r = run(&c, [g("hellquila"), g("hellquila"), g("hellquila")], &m);
    // p_alc -> 2, p_max -> 0: self-destruct is worth 0. Proceeding busts too, so the EV is 0.
    approx(r.ev, 0.0);
    approx(find_action(&r, "coolOff").ev, 0.0);
}

#[test]
fn cool_off_busts_when_alcohol_reaches_new_max() {
    let mut c = cfg((10, 5), (0, 50));
    c.hand[T_COOL_OFF] = 1;
    let m = Mock { w: 0.5 };
    let r = run(&c, [g("hellmouth"), g("hellmouth"), g("hellmouth")], &m);
    // p_alc -> 2, p_max -> 2: 2 >= 2 busts.
    approx(find_action(&r, "coolOff").ev, 0.0);
    approx(r.ev, 0.0);
}

#[test]
fn cool_off_can_save_the_turn() {
    let mut c = cfg((10, 12), (0, 50));
    c.hand[T_COOL_OFF] = 1;
    let m = Mock { w: 0.5 };
    let r = run(&c, [g("hellquila"), g("hellquila"), g("hellquila")], &m);
    // Proceed busts (10 + 5 >= 12). Cool Off: 2/9, then +5 = 7/9 continues for 0.5.
    assert_eq!(r.actions[0].kind, "coolOff");
    approx(r.ev, 0.5);
    approx(r.outcomes.cont, 1.0);
    approx(r.outcomes.bust, 0.0);
    approx(r.outcomes.win_now, 0.0);
}

#[test]
fn revealed_slot_narrows_the_belief() {
    let c = cfg((19, 23), (41, 45));
    let m = Mock { w: 0.5 };
    let r = run_rev(
        &c,
        [g("hellquila"), g("hellmouth"), g("hellmouth")],
        [Some(g("hellmouth")), None, None],
        &m,
    );
    // Pick the known +1 at Left: 20/23, then Femme is 50/50 between +5 (win now) and +1 (cont).
    approx(r.ev, 0.75);
    approx(r.outcomes.win_now, 0.5);
    approx(r.outcomes.bust, 0.0);
    approx(r.outcomes.cont, 0.5);
}

#[test]
fn astaquila_uses_femme_after_her_drink() {
    let c = cfg((5, 15), (20, 30));
    let m = Mock { w: 0.5 };
    let r = run(&c, [g("astaquila"), g("hellmouth"), g("hellmouth")], &m);
    // 1/3 you pick Astaquila (= Femme 21 after her +1) -> 26 >= 15 bust.
    // 2/3 you pick +1 (6); Femme 1/2 gets Astaquila (20 + 20 = 40 >= 30, Overkill +10) -> win;
    // 1/2 gets +1 (21) -> continue.
    approx(r.outcomes.bust, 1.0 / 3.0);
    approx(r.outcomes.win_now, 1.0 / 3.0);
    approx(r.outcomes.overkill, 1.0 / 3.0);
    approx(r.outcomes.cont, 1.0 / 3.0);
    approx(r.ev, 0.5);
}

#[test]
fn water_ignores_double_rule_multiplier() {
    let mut c = cfg((10, 30), (10, 30));
    c.rules.double = true;
    let m = MockFn(|_pm, _fm, p, f| 0.01 * p as f64 + 0.01 * f as f64);
    let r = run(&c, [g("water"), g("hellmouth"), g("hellmouth")], &m);
    // +1 is doubled to +2; Water stays -3 (not -6).
    // Pick Water (1/3): 7 vs 12 -> 0.19. Pick +1 (2/3): 12; Femme Water (7) -> 0.19, +1 (12) -> 0.24.
    approx(r.ev, 0.2066666667);
    approx(r.outcomes.cont, 1.0);
    approx(r.outcomes.win_now, 0.0);
    approx(r.outcomes.bust, 0.0);
}

#[test]
fn breakthrough_skips_player_drink_and_blessing() {
    let mut c = cfg((5, 6), (5, 20));
    c.rules.femmes_blessing = true;
    c.hand[T_BREAKTHROUGH] = 1;
    let m = Mock { w: 0.5 };
    let r = run(&c, [g("hellmouth"), g("hellmouth"), g("hellmouth")], &m);
    // Breakthrough smashes one glass; you do not drink (so no bust, no Blessing); Femme drinks +1.
    assert_eq!(r.actions[0].kind, "breakthrough");
    approx(r.ev, 0.5);
    approx(r.outcomes.cont, 1.0);
    approx(r.outcomes.bust, 0.0);
    approx(r.outcomes.win_now, 0.0);
}

#[test]
fn check_rank_up_reveals_a_second_glass() {
    let mut c = cfg((13, 15), (0, 50));
    c.hand[T_CHECK] = 1;
    c.ranks[T_CHECK] = 1; // Lv.2: 30% chance to reveal a second glass
    let m = Mock { w: 0.5 };
    let r = run(&c, [g("hellquila"), g("hellmouth"), g("hellmouth")], &m);
    assert_eq!(r.actions[0].kind, "check");
    approx(outcome_sum(&r.outcomes), 1.0);
    // The Check node must show the extra-reveal branches.
    let mut labels = Vec::new();
    for b in &r.plan.children {
        labels.push(b.label.clone());
    }
    assert!(labels.iter().any(|l| l.contains("extra reveal")), "labels: {labels:?}");
    assert!(labels.iter().any(|l| l.contains("no extra reveal")), "labels: {labels:?}");
}

#[test]
fn heavy_hand_and_matrix_stay_in_bounds() {
    let m = Mock { w: 0.5 };
    // A varied matrix: every outcome vector must be a proper distribution and EV in [0, 1].
    let mut c = cfg((3, 17), (4, 21));
    c.hand[T_CHECK] = 2;
    c.hand[T_DOUBLE_FIST] = 1;
    for shelf in [
        [g("hellmouth"), g("hellmouth"), g("hellmouth")],
        [g("hellquila"), g("hellmouth"), g("hellmouth")],
        [g("hellquila"), g("hellquila"), g("hellmouth")],
    ] {
        let r = run(&c, shelf, &m);
        approx(outcome_sum(&r.outcomes), 1.0);
        assert!(r.ev >= -1e-9 && r.ev <= 1.0 + 1e-9, "ev {}", r.ev);
        assert!(r.outcomes.overkill <= r.outcomes.win_now + 1e-9);
    }
    let mut c2 = cfg((50, 99), (20, 60));
    c2.hand[T_CHECK] = 1;
    c2.hand[T_COOL_OFF] = 1;
    c2.hand[T_DEMONS_BLESSING] = 1;
    c2.hand[T_HEAVEN_OR_HELL] = 1;
    c2.hand[T_BELL] = 1;
    c2.hand[T_PUKEY_KISS] = 1;
    c2.ranks = [0, 0, 0, 1, 1, 0, 0, 1, 1, 0];
    let r = run(&c2, [g("hellquila"), g("hellmouth"), g("water")], &m);
    approx(outcome_sum(&r.outcomes), 1.0);
    assert!(r.ev >= 0.0 && r.ev <= 1.0);
    approx(r.actions[0].ev, r.ev);
    approx(r.plan.ev, r.ev);

    // Heaviest realistic hand: 7 cards, upgraded Check (extra reveal) and Heaven or Hell (100%
    // coin) on a shelf with Water, so beliefs, multipliers and card orders all branch.
    let mut c3 = cfg((60, 99), (30, 80));
    c3.hand[T_CHECK] = 2;
    c3.hand[T_COOL_OFF] = 1;
    c3.hand[T_DEMONS_BLESSING] = 2;
    c3.hand[T_HEAVEN_OR_HELL] = 1;
    c3.hand[T_BELL] = 1;
    c3.ranks[T_CHECK] = 1;
    c3.ranks[T_DEMONS_BLESSING] = 2;
    c3.ranks[T_HEAVEN_OR_HELL] = 1;
    let t0 = std::time::Instant::now();
    let r3 = run(&c3, [g("hellquila"), g("hellmouth"), g("water")], &m);
    let elapsed = t0.elapsed();
    eprintln!("heavy 7-card hand solved in {elapsed:?}, ev = {}", r3.ev);
    approx(outcome_sum(&r3.outcomes), 1.0);
    assert!(r3.ev >= 0.0 && r3.ev <= 1.0);
    approx(r3.actions[0].ev, r3.ev);
    approx(r3.plan.ev, r3.ev);
}

#[test]
fn invalid_revealed_set_is_an_error() {
    let c = cfg((19, 23), (41, 45));
    let m = Mock { w: 0.5 };
    let res = solve_turn(
        &c,
        [g("hellquila"), g("hellmouth"), g("hellmouth")],
        [Some(g("hellspirytus")), None, None],
        &m,
    );
    assert!(res.is_err());
}

