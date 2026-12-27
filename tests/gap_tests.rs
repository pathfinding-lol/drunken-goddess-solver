//! Tests for the full-model turn solver: Trick Tax, Doping, Resetting Shot, next-turn card
//! draws, hand-limit discards, the Femme rule gauge and the rich `TurnValue` leaf API.

use reflux_solver::api;
use reflux_solver::change;
use reflux_solver::data::*;
use reflux_solver::solver::{self, Glass, RoundWinValue, TurnResult};
use reflux_solver::types::*;

/// Evaluator for "nobody busts" leaves only (other outcomes are worth 0).
struct ContFn<F: Fn(&LeafState) -> f64 + Send + Sync>(F);
impl<F> TurnValue for ContFn<F>
where
    F: Fn(&LeafState) -> f64 + Send + Sync,
{
    fn value(&self, outcome: LeafOutcome, leaf: &LeafState) -> f64 {
        assert_eq!(leaf.outcome, outcome, "leaf.outcome must match the outcome argument");
        if outcome == LeafOutcome::Continue {
            (self.0)(leaf)
        } else {
            0.0
        }
    }
}

/// Evaluator that sees every outcome.
struct AllFn<F: Fn(LeafOutcome, &LeafState) -> f64 + Send + Sync>(F);
impl<F> TurnValue for AllFn<F>
where
    F: Fn(LeafOutcome, &LeafState) -> f64 + Send + Sync,
{
    fn value(&self, outcome: LeafOutcome, leaf: &LeafState) -> f64 {
        assert_eq!(leaf.outcome, outcome, "leaf.outcome must match the outcome argument");
        (self.0)(outcome, leaf)
    }
}

struct Mock {
    w: f64,
    d: f64,
}
impl ContinuationLookup for Mock {
    fn w(&self, _pm: i32, _fm: i32, _p: i32, _f: i32) -> f64 {
        self.w
    }
    fn draw(&self, _pm: i32, _fm: i32) -> f64 {
        self.d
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

fn glasses(keys: [&str; 3]) -> [Glass; 3] {
    let mut g = [
        Glass::from_key(keys[0]).unwrap(),
        Glass::from_key(keys[1]).unwrap(),
        Glass::from_key(keys[2]).unwrap(),
    ];
    g.sort();
    g
}

fn approx(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-6, "expected {b}, got {a}");
}

fn approx_tol(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "expected {b} +/- {tol}, got {a}");
}

fn find_action<'a>(r: &'a TurnResult, kind: &str) -> Option<&'a ActionOption> {
    r.actions.iter().find(|a| a.kind == kind)
}

fn ring(c: &TurnConfig, shelf: [Glass; 3], o: &TurnOptions) -> Option<String> {
    // Helper for error messages: list the candidate kinds.
    solver::solve_turn_with(c, shelf, [None, None, None], &ContFn(|_| 0.0), o)
        .ok()
        .map(|r| r.actions.iter().map(|a| a.kind.clone()).collect::<Vec<_>>().join(","))
}

// ---------------------------------------------------------------------------
// 1. Backward compatibility
// ---------------------------------------------------------------------------

#[test]
fn legacy_api_worked_example_unchanged() {
    let input: StateInput = serde_json::from_str(include_str!("../examples/turn.json")).unwrap();
    let out = api::solve(&input).expect("legacy solve");
    assert_eq!(out.actions[0].kind, "check");
    approx_tol(out.ev, 0.7026, 2e-3);
    approx(out.outcomes.win_now, 0.5);
    approx(out.outcomes.bust, 0.0);
    approx(out.outcomes.cont, 0.5);
    assert!(out.change.is_some());
}

#[test]
fn round_win_adapter_full_mode_matches_legacy() {
    let mock = Mock { w: 0.37, d: 0.41 };
    let rw = RoundWinValue::new(&mock);
    let cases: Vec<(TurnConfig, [GlassKind; 3], TurnOptions)> = vec![
        (cfg((19, 23), (41, 45)), [GlassKind::Q, GlassKind::M, GlassKind::M], TurnOptions::full()),
        (
            {
                let mut c = cfg((19, 23), (41, 45));
                c.hand[T_CHECK] = 1;
                c
            },
            [GlassKind::Q, GlassKind::M, GlassKind::M],
            TurnOptions::full(),
        ),
        (
            {
                let mut c = cfg((12, 99), (20, 30));
                c.hand[T_BELL] = 1;
                c
            },
            [GlassKind::Q, GlassKind::Q, GlassKind::Q],
            TurnOptions::full(),
        ),
        (
            {
                let mut c = cfg((2, 30), (0, 40));
                c.hand[T_DOUBLE_FIST] = 1;
                c
            },
            [GlassKind::Q, GlassKind::Q, GlassKind::M],
            TurnOptions::full(),
        ),
    ];
    for (c, shelf, opts) in cases {
        let legacy = solver::solve_turn(&c, shelf, [None, None, None], &mock).unwrap();
        let full = solver::solve_turn_with(
            &c,
            shelf.map(Glass::plain),
            [None, None, None],
            &rw,
            &opts,
        )
        .unwrap();
        approx(full.ev, legacy.ev);
        approx(full.outcomes.win_now, legacy.outcomes.win_now);
        approx(full.outcomes.bust, legacy.outcomes.bust);
        approx(full.outcomes.draw, legacy.outcomes.draw);
        approx(full.outcomes.cont, legacy.outcomes.cont);
    }
}

// ---------------------------------------------------------------------------
// 2. Trick Tax
// ---------------------------------------------------------------------------

#[test]
fn trick_tax_blocks_and_charges_cards() {
    let mut base = cfg((13, 40), (0, 100));
    base.rules.trick_tax = true;
    base.hand[T_CHECK] = 1;
    let shelf = glasses(["hellmouth", "hellmouth", "hellmouth"]);
    let value = ContFn(|leaf| leaf.coins as f64);

    // 150 coins: Check costs 100, leaves 50; Proceed keeps 150 and is better.
    let mut o = TurnOptions::full();
    o.coins = 150;
    o.hand_limit = 0;
    let r = solver::solve_turn_with(&base, shelf, [None, None, None], &value, &o).unwrap();
    approx(find_action(&r, "check").expect("Check affordable").ev, 50.0);
    approx(find_action(&r, "proceed").unwrap().ev, 150.0);
    assert_eq!(r.actions[0].kind, "proceed");

    // 50 coins: the 100-coin Check is not legal.
    o.coins = 50;
    let r = solver::solve_turn_with(&base, shelf, [None, None, None], &value, &o).unwrap();
    assert!(find_action(&r, "check").is_none(), "cards: {:?}", r.actions);
    approx(r.ev, 50.0);

    // Double rule: the cost is 200. 150 coins is not enough, 250 leaves 50.
    let mut dbl = base.clone();
    dbl.rules.double = true;
    o.coins = 150;
    let r = solver::solve_turn_with(&dbl, shelf, [None, None, None], &value, &o).unwrap();
    assert!(find_action(&r, "check").is_none());
    o.coins = 250;
    let r = solver::solve_turn_with(&dbl, shelf, [None, None, None], &value, &o).unwrap();
    approx(find_action(&r, "check").expect("Check affordable at 250").ev, 50.0);

    // Forcing cards pay the tax too: Double-Fist at 150 coins leaves 50, at 99 it is illegal.
    let mut df = cfg((2, 40), (0, 200));
    df.rules.trick_tax = true;
    df.hand[T_DOUBLE_FIST] = 1;
    o.coins = 150;
    let r = solver::solve_turn_with(&df, shelf, [None, None, None], &value, &o).unwrap();
    approx(find_action(&r, "doubleFist").expect("Double-Fist affordable").ev, 50.0);
    o.coins = 99;
    let r = solver::solve_turn_with(&df, shelf, [None, None, None], &value, &o).unwrap();
    assert!(find_action(&r, "doubleFist").is_none());
    // Without Trick Tax the same card is free.
    df.rules.trick_tax = false;
    let r = solver::solve_turn_with(&df, shelf, [None, None, None], &value, &o).unwrap();
    approx(find_action(&r, "doubleFist").expect("free Double-Fist").ev, 99.0);
}

#[test]
fn trick_tax_change_uses_shared_coin_pool() {
    let mut c = cfg((0, 99), (0, 200));
    c.rules.trick_tax = true;
    c.hand[T_CHECK] = 1;
    let shelf = glasses(["hellmouth", "hellmouth", "hellmouth"]);
    let value = ContFn(|leaf| leaf.coins as f64);
    let mut o = TurnOptions::full();
    o.coins = 150;
    o.hand_limit = 0;
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    // Best play in any 3x Hellmouth shelf is Proceed (keeps all 150 coins; Check would cost 100).
    approx(r.ev, 150.0);

    let ci = ChangeInput { free: 0, paid: 0, base: 10, coins: 150, include: true };
    let info = change::analyze_with(&c, r.ev, &ci, &value, &o);
    // Paying 10 for the Change leaves 140, so the expected value of choosing Change is 140.
    approx(info.change_ev.expect("can afford a Change"), 140.0);
    approx(info.lock_ev, 150.0);
    assert_eq!(info.verdict, "lock");
    assert_eq!(info.next_cost, 10);

    // With a free Change the value is 150 (same as locking in) -> still "lock".
    let ci_free = ChangeInput { free: 1, ..ci.clone() };
    let info = change::analyze_with(&c, r.ev, &ci_free, &value, &o);
    approx(info.change_ev.expect("free Change"), 150.0);
    assert_eq!(info.verdict, "lock");
    assert_eq!(info.next_cost, 0);
}

// ---------------------------------------------------------------------------
// 3. Doping
// ---------------------------------------------------------------------------

#[test]
fn doping_queues_liver_per_glass_drunk() {
    let mut c = cfg((10, 40), (0, 200));
    c.hand[T_DOPING] = 1;
    let shelf = glasses(["hellmouth", "hellmouth", "hellmouth"]);
    let o = TurnOptions::full();
    let value = ContFn(|leaf| {
        leaf.hand.livers[0] as f64 * 10.0 + leaf.hand.active_count() as f64
    });
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    assert_eq!(r.actions[0].kind, "doping", "actions: {:?}", r.actions);
    // One cast x one glass drunk = one Demon's Liver Lv.1; one random card drawn. Playing
    // Doping leaves 0 active cards + 1 drawn; Proceed keeps the unplayed Doping + 1 drawn.
    approx(find_action(&r, "doping").unwrap().ev, 11.0);
    approx(find_action(&r, "proceed").unwrap().ev, 2.0);

    // Two Doping copies stack: two casts -> two livers.
    c.hand[T_DOPING] = 2;
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    assert_eq!(r.actions[0].kind, "doping");
    approx(find_action(&r, "doping").unwrap().ev, 21.0);

    // Lv.3 Doping (rank 2 needs 25 alcohol) makes Lv.3 livers (-3 each).
    let mut lv3 = cfg((25, 60), (0, 200));
    lv3.hand[T_DOPING] = 1;
    lv3.ranks[T_DOPING] = 2;
    let value3 = ContFn(|leaf| {
        leaf.hand.livers[2] as f64 * 10.0
            + leaf.hand.livers[0] as f64 * 10.0
            + leaf.hand.active_count() as f64
    });
    let r = solver::solve_turn_with(&lv3, shelf, [None, None, None], &value3, &o).unwrap();
    assert_eq!(r.actions[0].kind, "doping");
    approx(find_action(&r, "doping").unwrap().ev, 11.0);
}

#[test]
fn breakthrough_drinks_nothing_so_doping_queues_no_liver() {
    // You 8/12 with a 3x Hellquila shelf: Proceed busts (+5 >= 12). Doping first then
    // Breakthrough is safe, but you drank 0 glasses, so no Demon's Liver is queued.
    let mut c = cfg((8, 12), (0, 200));
    c.hand[T_DOPING] = 1;
    c.hand[T_BREAKTHROUGH] = 1;
    let shelf = glasses(["hellquila", "hellquila", "hellquila"]);
    let value = ContFn(|leaf| 1.0 + 10.0 * leaf.hand.livers[0] as f64);
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &TurnOptions::full()).unwrap();
    // Breakthrough: no player drink, forced to continue (Femme 5/200) -> 1.0, no livers.
    approx(find_action(&r, "breakthrough").expect("breakthrough").ev, 1.0);
    // Doping then the best safe action is Breakthrough; still no livers (would be 11 if the
    // skipped player drink were counted).
    approx(find_action(&r, "doping").expect("doping").ev, 1.0);
}

#[test]
fn pukey_kiss_clears_hand_and_doping_still_queues_liver() {
    // Pukey Kiss Lv.1 at 14/15 (max - 4 = 11): Proceed would bust at 15, so Pukey Kiss is the
    // only safe way to continue.
    let mut c = cfg((14, 15), (0, 200));
    c.hand[T_PUKEY_KISS] = 1;
    c.hand[T_CHECK] = 1;
    let shelf = glasses(["hellmouth", "hellmouth", "hellmouth"]);
    let o = TurnOptions::full();
    let o = TurnOptions { hand_limit: 0, ..o };
    let value = ContFn(|leaf| {
        1.0 + 10.0 * leaf.hand.livers[0] as f64 + leaf.hand.active[T_CHECK] as f64
    });
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    // Pukey Kiss wipes the hand (the kept Check is gone), keeps 0 Checks at Lv.1 and makes no
    // random draws: value 1.0 exactly (not 1 + 1 or 1 + 0.7).
    approx(find_action(&r, "pukeyKiss").expect("pukeyKiss").ev, 1.0);

    // Doping first, then Pukey Kiss: you still drank 1 glass, so one liver is queued. Playing
    // the Check before Doping/Pukey Kiss is harmless (Pukey Kiss wipes it anyway), so any of
    // Check/Doping first reaches the same best value of 11.0.
    c.hand[T_DOPING] = 1;
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    approx(find_action(&r, "pukeyKiss").expect("pukeyKiss").ev, 1.0);
    approx(find_action(&r, "doping").expect("doping").ev, 11.0);
    approx(r.ev, 11.0);
    approx(r.actions[0].ev, 11.0);
}

// ---------------------------------------------------------------------------
// 4. Resetting Shot
// ---------------------------------------------------------------------------

#[test]
fn resetting_shot_distribution_is_exact() {
    let base = vec![T_CHECK, T_DOUBLE_FIST, T_COOL_OFF];

    // One remaining active card, base pool: three equiprobable hands.
    let d1 = solver::resetting_shot_distribution(1, &base, 0);
    assert_eq!(d1.len(), 3);
    let sum: f64 = d1.iter().map(|e| e.1).sum();
    approx(sum, 1.0);
    for (h, p) in &d1 {
        approx(*p, 1.0 / 3.0);
        assert_eq!(h.iter().sum::<u32>(), 1);
    }

    // Two active cards, base pool: multinomial over {C, DF, CO}.
    let d2 = solver::resetting_shot_distribution(2, &base, 0);
    assert_eq!(d2.len(), 6);
    let sum: f64 = d2.iter().map(|e| e.1).sum();
    approx(sum, 1.0);
    let expected = |a: usize, b: usize, c: usize| {
        let fact = |k: usize| (1..=k).product::<usize>().max(1) as f64;
        let n = a + b + c;
        fact(n) / (fact(a) * fact(b) * fact(c)) / 9.0
    };
    let find = |h: &[u32; NUM_TRICKS]| d2.iter().find(|e| e.0 == *h).map(|e| e.1).unwrap_or(-1.0);
    let mut h = [0u32; NUM_TRICKS];
    h[T_CHECK] = 2;
    approx(find(&h), expected(2, 0, 0));
    let mut h = [0u32; NUM_TRICKS];
    h[T_CHECK] = 1;
    h[T_DOUBLE_FIST] = 1;
    approx(find(&h), expected(1, 1, 0));
    let mut h = [0u32; NUM_TRICKS];
    h[T_COOL_OFF] = 2;
    approx(find(&h), expected(0, 0, 2));

    // Unlocked special card joins the pool: Doping is one of four equal outcomes.
    let mut pool4 = base.clone();
    pool4.push(T_DOPING);
    let d4 = solver::resetting_shot_distribution(1, &pool4, 0);
    assert_eq!(d4.len(), 4);
    let mut doping = 0.0;
    for (h, p) in &d4 {
        approx(*p, 0.25);
        doping += h[T_DOPING] as f64 * p;
    }
    approx(doping, 0.25);
    let d42 = solver::resetting_shot_distribution(2, &pool4, 0);
    assert_eq!(d42.len(), 10); // C(4 + 2 - 1, 2)
    approx(d42.iter().map(|e| e.1).sum::<f64>(), 1.0);

    // Rank-based Check draw: 0 / 25 / 50 / 100% for +1 Check (secondary = 1 at ranks 1..3).
    for (rank, pct) in [(0usize, 0.0f64), (1, 0.25), (2, 0.5), (3, 1.0)] {
        let d = solver::resetting_shot_distribution(1, &base, rank);
        approx(d.iter().map(|e| e.1).sum::<f64>(), 1.0);
        let exp_checks: f64 = d.iter().map(|(h, p)| h[T_CHECK] as f64 * p).sum();
        // Base E[#checks from the reroll] = 1/3; the roll adds pct Checks at Lv.(rank+1).
        approx(exp_checks, 1.0 / 3.0 + pct);
    }
}

#[test]
fn resetting_shot_legality_and_value() {
    // Shelf 3x Water: every pick leads to a safe Continue, and draws never add a special card.
    let shelf = glasses(["water", "water", "water"]);
    let mut c = cfg((10, 60), (0, 200));
    let mut o = TurnOptions::full();
    o.hand_limit = 0;
    o.reset_pool = vec![T_CHECK, T_DOUBLE_FIST, T_COOL_OFF, T_DOPING]; // e.g. Beelzebourbon unlocked
    let value = ContFn(|leaf| 1.0 + 100.0 * leaf.hand.active[T_DOPING] as f64);

    // Alone in hand: Resetting Shot needs at least one other Active card -> not legal.
    c.hand[T_RESETTING_SHOT] = 1;
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    assert!(find_action(&r, "resettingShot").is_none(), "actions: {:?}", r.actions);

    // With one Check beside it: after paying the Resetting Shot, one Active card (the Check)
    // is replaced uniformly from the 4-card pool. Doping lands with probability 1/4.
    c.hand[T_CHECK] = 1;
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    let reset = find_action(&r, "resettingShot").expect("resettingShot legal with 2 active cards");
    approx(reset.ev, 1.0 + 100.0 * 0.25);
    assert_eq!(r.actions[0].kind, "resettingShot", "actions: {:?}", r.actions);
    // The decision table is valid: sum of outcome buckets along the line is 1.
    approx(
        r.outcomes.win_now + r.outcomes.bust + r.outcomes.draw + r.outcomes.cont,
        1.0,
    );
}

// ---------------------------------------------------------------------------
// 5. Next-turn card draws
// ---------------------------------------------------------------------------

#[test]
fn next_turn_draw_marginals_follow_70_20_10_with_decay() {
    let shelf = glasses(["hellmouth", "hellmouth", "hellmouth"]);
    let mut o = TurnOptions::full();
    o.hand_limit = 0;
    let value = ContFn(|leaf| leaf.hand.active[T_CHECK] as f64);

    // One glass drunk: Check with probability 70 / (70 + 20 + 10) = 0.7.
    let c = cfg((0, 99), (0, 200));
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    approx(r.ev, 0.7);

    // Two glasses (Double-Fist, Lv.1 has 0% halving): the second draw decays Double-Fist and
    // Cool Off weights by 0.7 per copy already in hand; Check decay is 1.0.
    let mut c2 = cfg((2, 99), (0, 200));
    c2.hand[T_DOUBLE_FIST] = 1;
    let r2 = solver::solve_turn_with(&c2, shelf, [None, None, None], &value, &o).unwrap();
    let df = find_action(&r2, "doubleFist").expect("doubleFist");
    let expected = 0.7 + 0.7 * 0.7 + 0.2 * (70.0 / 94.0) + 0.1 * (70.0 / 97.0);
    approx_tol(df.ev, expected, 1e-9);
}

#[test]
fn special_glass_gives_its_guaranteed_card() {
    let shelf = glasses(["hellmouth", "hellmouth", "lucifabsinthe"]);
    let c = cfg((30, 40), (0, 200));
    let o = TurnOptions::full();
    let value = ContFn(|leaf| leaf.hand.active[T_HEAVEN_OR_HELL] as f64);

    // Left is revealed as Lucifabsinthe: picking it guarantees the Heaven or Hell card.
    let rev = [
        Some(Glass::from_key("lucifabsinthe").unwrap()),
        Some(Glass::from_key("hellmouth").unwrap()),
        Some(Glass::from_key("hellmouth").unwrap()),
    ];
    let r = solver::solve_turn_with(&c, shelf, rev, &value, &o).unwrap();
    approx(r.ev, 1.0);

    // Plain Hellmouth shelf: no special card is ever drawn.
    let plain = glasses(["hellmouth", "hellmouth", "hellmouth"]);
    let r = solver::solve_turn_with(&c, plain, [None, None, None], &value, &o).unwrap();
    approx(r.ev, 0.0);

    // A generic "+1" reveal matches any +1 glass: Left holds Lucifabsinthe with probability 1/3.
    let rev_generic = [Some(Glass::from_key("+1").unwrap()), None, None];
    let r = solver::solve_turn_with(&c, shelf, rev_generic, &value, &o).unwrap();
    approx_tol(r.ev, 1.0 / 3.0, 1e-9);
}

#[test]
fn special_glass_draw_keeps_probability_mass_at_one() {
    // A house-special glass adds its guaranteed card on top of the random draw: the draw
    // distribution must still sum to 1. With a constant leaf value of 1.0 the turn value is
    // exactly 1.0, and with a constant 0.0 it is exactly 0.0.
    let shelf = glasses(["hellmouth", "hellmouth", "lucifabsinthe"]);
    let c = cfg((30, 40), (0, 200));
    let o = TurnOptions::full();
    let rev = [
        Some(Glass::from_key("lucifabsinthe").unwrap()),
        Some(Glass::from_key("hellmouth").unwrap()),
        Some(Glass::from_key("hellmouth").unwrap()),
    ];
    let ones = ContFn(|_| 1.0);
    let r = solver::solve_turn_with(&c, shelf, rev, &ones, &o).unwrap();
    approx_tol(r.ev, 1.0, 1e-9);
    let zeros = ContFn(|_| 0.0);
    let r0 = solver::solve_turn_with(&c, shelf, rev, &zeros, &o).unwrap();
    approx_tol(r0.ev, 0.0, 1e-9);

    // Expected active-card count: one random draw plus the special card = 2.
    let count = ContFn(|leaf| leaf.hand.active_count() as f64);
    let rc = solver::solve_turn_with(&c, shelf, rev, &count, &o).unwrap();
    approx_tol(rc.ev, 2.0, 1e-9);
}

#[test]
fn breakthrough_queues_rank_based_checks() {
    let shelf = glasses(["hellmouth", "hellmouth", "hellmouth"]);
    let o = TurnOptions::full();
    let value = ContFn(|leaf| leaf.hand.active[T_CHECK] as f64);

    // Lv.1: 0% / 0 Checks queued.
    let mut c = cfg((14, 99), (0, 200));
    c.hand[T_BREAKTHROUGH] = 1;
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    approx(find_action(&r, "breakthrough").unwrap().ev, 0.0);

    // Lv.2 (needs 14): 50% chance of +1 Check. No random draw (you drank nothing).
    c.ranks[T_BREAKTHROUGH] = 1;
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    approx(find_action(&r, "breakthrough").unwrap().ev, 0.5);

    // Lv.3 (needs 26): 100% chance of +1 Check.
    let mut c3 = cfg((26, 99), (0, 200));
    c3.hand[T_BREAKTHROUGH] = 1;
    c3.ranks[T_BREAKTHROUGH] = 2;
    let r = solver::solve_turn_with(&c3, shelf, [None, None, None], &value, &o).unwrap();
    approx(find_action(&r, "breakthrough").unwrap().ev, 1.0);
}

#[test]
fn pukey_kiss_keeps_rank_based_checks_only() {
    let shelf = glasses(["hellmouth", "hellmouth", "hellmouth"]);
    let mut o = TurnOptions::full();
    o.hand_limit = 0;
    let value = ContFn(|leaf| 10.0 * leaf.hand.active[T_CHECK] as f64);

    // Lv.3 (needs max - 2): keeps 2 Checks, wipes the rest, no random draws.
    let mut c = cfg((58, 60), (0, 200));
    c.hand[T_PUKEY_KISS] = 1;
    c.hand[T_CHECK] = 1;
    c.ranks[T_PUKEY_KISS] = 2;
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    approx(find_action(&r, "pukeyKiss").expect("pukeyKiss").ev, 20.0);

    // Lv.1: keeps 0 Checks.
    let mut c1 = cfg((11, 15), (0, 200));
    c1.hand[T_PUKEY_KISS] = 1;
    c1.hand[T_CHECK] = 1;
    let r = solver::solve_turn_with(&c1, shelf, [None, None, None], &value, &o).unwrap();
    approx(find_action(&r, "pukeyKiss").expect("pukeyKiss").ev, 0.0);
}

#[test]
fn forcing_card_is_consumed_before_the_next_hand() {
    let shelf = glasses(["hellmouth", "hellmouth", "hellmouth"]);
    let o = TurnOptions::full();
    let value = ContFn(|leaf| leaf.hand.active_count() as f64);
    let mut c = cfg((12, 99), (0, 200));
    c.hand[T_BELL] = 1;
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    // Proceed keeps Bell in hand (+1 card) plus 1 drawn card = 2 active cards.
    approx(find_action(&r, "proceed").unwrap().ev, 2.0);
    // Bell is played and consumed: only the 1 drawn card remains.
    approx(find_action(&r, "bell").unwrap().ev, 1.0);
}

// ---------------------------------------------------------------------------
// 6. Femme rule gauge in the leaf
// ---------------------------------------------------------------------------

#[test]
fn gauge_increments_with_her_drinks_and_rule_multiplier() {
    let shelf = glasses(["hellmouth", "hellmouth", "hellmouth"]);
    let o = TurnOptions { gauge: 2, hand_limit: 0, ..TurnOptions::full() };
    let value = AllFn(|_out, leaf| leaf.gauge as f64);

    // Base: gauge 2 + 1 glass = 3.
    let c = cfg((0, 99), (0, 200));
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    approx(r.ev, 3.0);

    // Double: gauge 2 + 1 glass x 2 = 4.
    let mut cd = cfg((0, 99), (0, 200));
    cd.rules.double = true;
    let r = solver::solve_turn_with(&cd, shelf, [None, None, None], &value, &o).unwrap();
    approx(r.ev, 4.0);

    // Triple: gauge 2 + 1 glass x 3 = 5.
    let mut ct = cfg((0, 99), (0, 200));
    ct.rules.triple = true;
    let r = solver::solve_turn_with(&ct, shelf, [None, None, None], &value, &o).unwrap();
    approx(r.ev, 5.0);

    // Bell of Confusion Lv.MAX under Double: Femme drinks both remaining glasses -> 2 + 2x2 = 6.
    let mut cb = cfg((46, 99), (0, 200));
    cb.rules.double = true;
    cb.hand[T_BELL] = 1;
    cb.ranks[T_BELL] = 3;
    let r = solver::solve_turn_with(&cb, shelf, [None, None, None], &value, &o).unwrap();
    approx(find_action(&r, "bell").expect("bell").ev, 6.0);

    // Round-ending leaves reset the gauge to 0 (Femme starts at 99/100 and busts -> WinNow).
    let win = cfg((0, 99), (99, 100));
    let shelf_q = glasses(["hellquila", "hellquila", "hellquila"]);
    let r = solver::solve_turn_with(&win, shelf_q, [None, None, None], &value, &o).unwrap();
    approx(r.ev, 0.0);
    assert_eq!(r.outcomes.win_now, 1.0);
}

// ---------------------------------------------------------------------------
// 7. Hand limit and discard refunds
// ---------------------------------------------------------------------------

#[test]
fn hand_limit_discards_refund_coins() {
    let shelf = glasses(["hellmouth", "hellmouth", "hellmouth"]);
    let mut o = TurnOptions::full();
    o.hand_limit = 1;
    o.discard_coin_per_card = 20;
    let value = ContFn(|leaf| leaf.coins as f64);

    // One kept Check + one drawn card = 2 cards > limit 1 -> one discard refunds 20 coins.
    let mut c = cfg((0, 99), (0, 200));
    c.hand[T_CHECK] = 1;
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    approx(r.ev, 20.0);

    // Double rule: the refund is scaled by the coin multiplier (20 x 2 = 40).
    c.rules.double = true;
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    approx(r.ev, 40.0);
}

#[test]
fn hand_limit_discard_choice_is_optimal() {
    let shelf = glasses(["hellmouth", "hellmouth", "hellmouth"]);
    let mut o = TurnOptions::full();
    o.hand_limit = 1;
    o.discard_coin_per_card = 20;
    let value = ContFn(|leaf| 10.0 * leaf.hand.active[T_CHECK] as f64 + leaf.coins as f64);
    let mut c = cfg((0, 99), (0, 200));
    c.hand[T_CHECK] = 1;
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    // Hand after draw: kept Check + 1 draw. Discarding the non-Check (when drawn) keeps the
    // Check and the 20-coin refund -> 10 + 20 = 30 in every branch.
    approx(r.ev, 30.0);

    // With limit 2 nothing is discarded: 10 x (1 + 0.7) = 17.
    o.hand_limit = 2;
    let r = solver::solve_turn_with(&c, shelf, [None, None, None], &value, &o).unwrap();
    approx(r.ev, 17.0);

    // Demon's Livers count toward the hand limit too. At limit 1 with a Doping in hand:
    // Proceed keeps Doping + 1 drawn card -> discard 1 -> 20 coins, no liver. Doping first
    // leaves 1 drawn card + 1 liver -> discard the drawn card (keep the liver) -> 20 coins
    // + 10 for the liver = 30.
    let mut cd = cfg((10, 40), (0, 200));
    cd.hand[T_DOPING] = 1;
    let o1 = TurnOptions { hand_limit: 1, ..TurnOptions::full() };
    let liver_value = ContFn(|leaf| leaf.coins as f64 + 10.0 * leaf.hand.livers[0] as f64);
    let r = solver::solve_turn_with(&cd, shelf, [None, None, None], &liver_value, &o1).unwrap();
    assert_eq!(r.actions[0].kind, "doping", "actions: {:?}", r.actions);
    approx(find_action(&r, "proceed").unwrap().ev, 20.0);
    approx(find_action(&r, "doping").unwrap().ev, 30.0);
}

// ---------------------------------------------------------------------------
// 8. API integration: run context, special reveals, warnings
// ---------------------------------------------------------------------------

#[test]
fn api_special_shelf_and_revealed_identity() {
    use serde_json::json;
    let mk = |revealed: serde_json::Value| {
        serde_json::from_value::<StateInput>(json!({
            "you": {"alcohol": 30, "max": 40},
            "femme": {"alcohol": 0, "max": 200},
            "shelf": ["lucifabsinthe", "hellmouth", "hellmouth"],
            "revealed": revealed
        }))
        .unwrap()
    };
    // Exact special reveal on the shelf: valid.
    assert!(api::solve(&mk(json!(["lucifabsinthe", null, null]))).is_ok());
    // Another special of the same class that is not on the shelf: rejected.
    let err = api::solve(&mk(json!(["belphemead", null, null])));
    assert!(err.is_err(), "Belphemead is not on this shelf: {err:?}");
    // Generic "+1" reveal: valid (matches either +1 glass).
    assert!(api::solve(&mk(json!(["+1", null, null]))).is_ok());
    // Legacy solve accepts a house-special name in the shelf.
    let out = api::solve(&mk(json!([null, null, null]))).unwrap();
    assert!(out.ok);
}

#[test]
fn api_run_context_switches_to_full_model() {
    use serde_json::json;

    let legacy: StateInput = serde_json::from_value(json!({
        "you": {"alcohol": 10, "max": 40},
        "femme": {"alcohol": 0, "max": 200},
        "shelf": ["hellmouth", "hellmouth", "hellmouth"],
        "hand": {"doping": 1, "resettingShot": 1},
        "rules": {"trickTax": true}
    }))
    .unwrap();
    let out = api::solve(&legacy).unwrap();
    assert!(out.warnings.iter().any(|w| w.contains("Doping")), "warnings: {:?}", out.warnings);
    assert!(
        out.warnings.iter().any(|w| w.contains("Resetting Shot")),
        "warnings: {:?}",
        out.warnings
    );

    // With a run context, api::solve uses the full model: no "not valued" warnings.
    let full: StateInput = serde_json::from_value(json!({
        "you": {"alcohol": 10, "max": 40},
        "femme": {"alcohol": 0, "max": 200},
        "shelf": ["hellmouth", "hellmouth", "hellmouth"],
        "hand": {"doping": 1, "resettingShot": 1},
        "rules": {"trickTax": true},
        "run": {"coins": 150, "gauge": 1, "handLimit": 7, "discardCoinPerCard": 20}
    }))
    .unwrap();
    let out = api::solve(&full).unwrap();
    assert!(out.warnings.is_empty(), "warnings: {:?}", out.warnings);
    let kinds: Vec<&str> = out.actions.iter().map(|a| a.kind.as_str()).collect();
    assert!(kinds.contains(&"doping"), "kinds: {kinds:?}");
    assert!(kinds.contains(&"resettingShot"), "kinds: {kinds:?}");
    assert!(kinds.contains(&"proceed"), "kinds: {kinds:?}");
    // Trick Tax at 150 coins: every card costs 100 -> the best action is to keep the coins.
    assert_eq!(out.actions[0].kind, "proceed");

    // Validation of run fields.
    let bad = serde_json::from_value::<StateInput>(json!({
        "you": {"alcohol": 10, "max": 40},
        "femme": {"alcohol": 0, "max": 200},
        "shelf": ["hellmouth", "hellmouth", "hellmouth"],
        "run": {"coins": 0, "gauge": 0, "handLimit": 0, "discardCoinPerCard": 20}
    }))
    .unwrap();
    assert!(api::solve(&bad).is_err());
}

#[test]
fn api_solve_with_value_uses_rest_of_run_value() {
    use serde_json::json;

    // Doping with a value that pays 10 per Demon's Liver and 1 per active card in hand.
    let state: StateInput = serde_json::from_value(json!({
        "you": {"alcohol": 10, "max": 40},
        "femme": {"alcohol": 0, "max": 200},
        "shelf": ["hellmouth", "hellmouth", "hellmouth"],
        "hand": {"doping": 1},
        "run": {"coins": 0, "gauge": 0, "handLimit": 7, "discardCoinPerCard": 20}
    }))
    .unwrap();
    let value = ContFn(|leaf| {
        10.0 * leaf.hand.livers[0] as f64 + leaf.hand.active_count() as f64
    });
    let out = api::solve_with_value(&state, &value).unwrap();
    assert_eq!(out.actions[0].kind, "doping", "actions: {:?}", out.actions);
    approx(out.ev, 11.0);
    assert!(out.warnings.is_empty());

    // A special glass keeps its identity through the API: Lucifabsinthe on the shelf gives the
    // guaranteed Heaven or Hell card when drunk.
    let special: StateInput = serde_json::from_value(json!({
        "you": {"alcohol": 30, "max": 40},
        "femme": {"alcohol": 0, "max": 200},
        "shelf": ["lucifabsinthe", "hellmouth", "hellmouth"],
        "revealed": ["lucifabsinthe", "hellmouth", "hellmouth"],
        "run": {"coins": 0, "gauge": 0, "handLimit": 7, "discardCoinPerCard": 20}
    }))
    .unwrap();
    let hoh_value = ContFn(|leaf| leaf.hand.active[T_HEAVEN_OR_HELL] as f64);
    let out = api::solve_with_value(&special, &hoh_value).unwrap();
    approx(out.ev, 1.0);
}

#[test]
fn resetting_shot_candidate_ring_is_stable() {
    // Guard against accidental removal of the new candidate kinds from the full model.
    let mut c = cfg((10, 40), (0, 200));
    c.hand[T_DOPING] = 1;
    c.hand[T_RESETTING_SHOT] = 1;
    c.hand[T_CHECK] = 1;
    let o = TurnOptions::full();
    let kinds = ring(&c, glasses(["hellmouth", "hellmouth", "hellmouth"]), &o).unwrap();
    assert!(kinds.contains("doping"), "{kinds}");
    assert!(kinds.contains("resettingShot"), "{kinds}");
}
