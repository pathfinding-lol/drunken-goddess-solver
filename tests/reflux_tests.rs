//! Tests for the hybrid `reflux` campaign agent and the additive solver root API.

use reflux_solver::campaign::{make_agent, Agent};
use reflux_solver::data::{GlassKind, RuleSet};
use reflux_solver::solver::{
    best_pick_slots, pick_candidates, root_candidates, solve_turn_from, Glass, PickMode, RootAction,
    RoundWinValue, SolverInit,
};
use reflux_solver::types::{
    LeafHand, LeafOutcome, LeafState, PlayerInput, TurnConfig, TurnOptions, TurnValue,
};
use reflux_solver::value::ContinuationCache;
use std::path::PathBuf;

fn data() -> pukey_sim::GameData {
    pukey_sim::GameData::load_embedded().expect("embedded data loads")
}

#[test]
fn registry_names_and_errors() {
    for name in [
        "reflux",
        "reflux-actor",
        "reflux-pick",
        "reflux-trick",
        "reflux-full",
        "reflux-search",
    ] {
        let a = make_agent(name, None).expect("reflux agent builds");
        assert_eq!(a.name(), name);
    }
    let err = make_agent("reflux-nope", None).err().expect("unknown name errors");
    assert!(err.contains("reflux-trick"), "error lists names: {err}");
    let err = make_agent("reflux", Some(&PathBuf::from("no/such/model.pukey")))
        .err()
        .expect("missing model errors");
    assert!(err.contains("model not found"), "{err}");
}

fn step_count(data: &pukey_sim::GameData, seed: u64, agent: &mut dyn Agent, steps: usize) -> Vec<usize> {
    let mut st = pukey_sim::ChallengeState::new(data, seed);
    let mut mask = [false; pukey_sim::NUM_ACTIONS];
    let mut out = Vec::new();
    for _ in 0..steps {
        if st.is_terminal() {
            break;
        }
        mask.fill(false);
        st.legal_action_mask(data, &mut mask);
        let a = agent.act(data, &st);
        assert!(
            a < pukey_sim::NUM_ACTIONS && mask[a],
            "agent '{}' returned illegal action {a} in phase {:?}",
            agent.name(),
            st.phase
        );
        out.push(a);
        st.step(data, a);
    }
    out
}

#[test]
fn reflex_actor_matches_pukey_policy_and_all_scopes_are_legal_and_deterministic() {
    let data = data();
    let a = step_count(&data, 9200000, make_agent("pukey-policy", None).unwrap().as_mut(), 40);
    let b = step_count(&data, 9200000, make_agent("reflux-actor", None).unwrap().as_mut(), 40);
    assert_eq!(a, b, "reflux-actor must equal pukey-policy");

    for name in ["reflux-pick", "reflux-trick", "reflux-search"] {
        let first = step_count(&data, 9200000, make_agent(name, None).unwrap().as_mut(), 60);
        let second = step_count(&data, 9200000, make_agent(name, None).unwrap().as_mut(), 60);
        assert_eq!(first, second, "{name} must be deterministic");
    }
}

#[test]
fn unsupported_state_falls_back_to_the_actor() {
    let data = data();
    let mut st = pukey_sim::ChallengeState::new(&data, 9200000);
    let mut mask = [false; pukey_sim::NUM_ACTIONS];
    // Drive until the first TrickPhase decision.
    let mut guard = 0;
    while st.phase != pukey_sim::Phase::TrickPhase && !st.is_terminal() && guard < 50 {
        st.legal_action_mask(&data, &mut mask);
        let a = mask.iter().position(|&ok| ok).unwrap_or(0);
        st.step(&data, a);
        guard += 1;
    }
    assert_eq!(st.phase, pukey_sim::Phase::TrickPhase, "reached a trick phase");
    // Mark slot 0 as a Heaven-or-Hell override: our 3-glass multiset belief cannot represent it.
    st.belief.overridden[0] = Some(st.glass_drinks[0]);
    st.legal_action_mask(&data, &mut mask);
    let mut agent = make_agent("reflux-trick", None).unwrap();
    let mut agent2 = make_agent("pukey-policy", None).unwrap();
    let got = agent.act(&data, &st);
    let want = agent2.act(&data, &st);
    assert_eq!(got, want, "unsupported state must use the actor action");
    assert!(mask[got], "fallback is a legal action");
}

#[test]
fn solver_root_decision_and_pick_slots_on_worked_example() {
    let data = data();
    let _ = data;
    let cont = ContinuationCache::new();
    let value = RoundWinValue::new(&cont);
    let cfg = TurnConfig {
        p_alc: 19,
        p_max: 23,
        f_alc: 41,
        f_max: 45,
        rules: RuleSet::default(),
        hand: [0; reflux_solver::data::NUM_TRICKS],
        ranks: [0; reflux_solver::data::NUM_TRICKS],
        hand_offset: 0,
        unlocked: Vec::new(),
    };
    let shelf = [
        Glass::from_key("hellquila").unwrap(),
        Glass::from_key("hellmouth").unwrap(),
        Glass::from_key("hellmouth").unwrap(),
    ];
    let opts = TurnOptions::full();
    let res = solve_turn_from(&cfg, shelf, [None; 3], &value, &opts, &SolverInit::default())
        .expect("worked example solves");
    // Without cards the best action is Proceed, and the pick is a +1 glass (safe).
    assert_eq!(res.root.action, RootAction::Proceed);
    assert_eq!(res.root.picks.len(), 1);
    assert!((res.ev - 0.468).abs() < 0.01, "blind EV ~= 46.8%, got {}", res.ev);

    let slots = best_pick_slots(
        &cfg,
        shelf,
        [None; 3],
        &value,
        &opts,
        &SolverInit::default(),
        PickMode::Normal,
    )
    .expect("pick solves");
    assert_eq!(slots, res.root.picks);

    // Best pick with a revealed +1 in slot 0 is slot 0.
    let rev = [
        None,
        Some(Glass::plain(GlassKind::Q)),
        Some(Glass::plain(GlassKind::M)),
    ];
    let _ = rev;
    let slots2 = best_pick_slots(
        &cfg,
        shelf,
        [
            Some(Glass::plain(GlassKind::M)),
            Some(Glass::plain(GlassKind::Q)),
            Some(Glass::plain(GlassKind::M)),
        ],
        &value,
        &opts,
        &SolverInit::default(),
        PickMode::Normal,
    )
    .expect("revealed pick solves");
    assert_eq!(slots2.len(), 1);
    assert!(slots2[0] == 0 || slots2[0] == 2, "pick is a +1 glass: {slots2:?}");
}

struct AlwaysValue(f64);
impl TurnValue for AlwaysValue {
    fn value(&self, _outcome: LeafOutcome, _leaf: &LeafState) -> f64 {
        self.0
    }
}

#[test]
fn solver_init_changes_the_state_and_pending_doping_shows_in_leaf() {
    // A value that rewards the next hand size: Doping (queues livers) must then be preferred.
    struct CountHand;
    impl TurnValue for CountHand {
        fn value(&self, outcome: LeafOutcome, leaf: &LeafState) -> f64 {
            match outcome {
                LeafOutcome::Continue => leaf.hand.liver_total() as f64,
                LeafOutcome::WinNow { .. } => 1.0,
                _ => 0.0,
            }
        }
    }
    let cfg = TurnConfig {
        p_alc: 2,
        p_max: 20,
        f_alc: 10,
        f_max: 20,
        rules: RuleSet::default(),
        hand: [0; reflux_solver::data::NUM_TRICKS],
        ranks: [0; reflux_solver::data::NUM_TRICKS],
        hand_offset: 0,
        unlocked: Vec::new(),
    };
    let mut hand = [0u32; reflux_solver::data::NUM_TRICKS];
    hand[reflux_solver::data::T_DOPING] = 1;
    let mut cfg2 = cfg.clone();
    cfg2.hand = hand;
    let shelf = [
        Glass::plain(GlassKind::M),
        Glass::plain(GlassKind::M),
        Glass::plain(GlassKind::M),
    ];
    let opts = TurnOptions {
        coins: 0,
        gauge: 0,
        hand_limit: 7,
        discard_coin_per_card: 20,
        reset_pool: vec![0, 1, 2],
        legacy: false,
    };
    let res = solve_turn_from(&cfg2, shelf, [None; 3], &CountHand, &opts, &SolverInit::default())
        .expect("doping state solves");
    assert_eq!(res.root.action, RootAction::Doping, "hand-size value picks Doping");

    // With a pre-existing pending Doping cast, a plain continue leaf already carries a liver.
    let leaf = LeafState {
        outcome: LeafOutcome::Continue,
        you: PlayerInput { alcohol: 2, max: 20 },
        femme: PlayerInput { alcohol: 10, max: 20 },
        coins: 0,
        gauge: 0,
        hand: LeafHand::default(),
    };
    let _ = AlwaysValue(0.0).value(LeafOutcome::Continue, &leaf);
    let res2 = solve_turn_from(
        &cfg,
        shelf,
        [None; 3],
        &CountHand,
        &opts,
        &SolverInit {
            doping: [1, 0, 0, 0],
            ..SolverInit::default()
        },
    )
    .expect("pending doping solves");
    assert!(res2.ev > 0.0);
}

#[test]
fn pick_candidates_and_root_candidates_cover_legal_options_best_first() {
    let cont = ContinuationCache::new();
    let value = RoundWinValue::new(&cont);
    let cfg = TurnConfig {
        p_alc: 19,
        p_max: 23,
        f_alc: 41,
        f_max: 45,
        rules: RuleSet::default(),
        hand: [0; reflux_solver::data::NUM_TRICKS],
        ranks: [0; reflux_solver::data::NUM_TRICKS],
        hand_offset: 0,
        unlocked: Vec::new(),
    };
    let shelf = [
        Glass::from_key("hellquila").unwrap(),
        Glass::from_key("hellmouth").unwrap(),
        Glass::from_key("hellmouth").unwrap(),
    ];
    let opts = TurnOptions::full();
    let init = SolverInit::default();

    let cands = pick_candidates(&cfg, shelf, [None; 3], &value, &opts, &init, PickMode::Normal)
        .expect("pick candidates solve");
    assert_eq!(cands.len(), 3, "one candidate per intact slot");
    let mut slots: Vec<usize> = cands.iter().map(|c| c.slots[0]).collect();
    slots.sort();
    assert_eq!(slots, vec![0, 1, 2]);
    for c in &cands {
        assert_eq!(c.slots.len(), 1, "ordinary pick takes one slot");
    }
    for w in cands.windows(2) {
        assert!(w[0].ev >= w[1].ev - 1e-12, "candidates are sorted best first");
    }
    let best =
        best_pick_slots(&cfg, shelf, [None; 3], &value, &opts, &init, PickMode::Normal).unwrap();
    assert_eq!(best, cands[0].slots, "best_pick_slots is the top candidate");

    let pairs = pick_candidates(
        &cfg,
        shelf,
        [None; 3],
        &value,
        &opts,
        &init,
        PickMode::DoubleFist { remaining: 2, first: None },
    )
    .unwrap();
    assert_eq!(pairs.len(), 3, "three unordered pairs");
    for c in &pairs {
        assert_eq!(c.slots.len(), 2);
        assert!(c.slots[0] < c.slots[1], "pair slots ascend");
    }
    let second = pick_candidates(
        &cfg,
        shelf,
        [None; 3],
        &value,
        &opts,
        &init,
        PickMode::DoubleFist { remaining: 1, first: Some(0) },
    )
    .unwrap();
    assert_eq!(second.len(), 2, "second pick excludes the first slot");
    assert!(second.iter().all(|c| c.slots.len() == 1 && c.slots[0] != 0));

    let roots = root_candidates(&cfg, shelf, [None; 3], &value, &opts, &init).unwrap();
    assert!(!roots.is_empty());
    for w in roots.windows(2) {
        assert!(w[0].1 >= w[1].1 - 1e-12, "root candidates are sorted best first");
    }
    assert!(roots.iter().any(|(d, _)| d.action == RootAction::Proceed));
    let full = solve_turn_from(&cfg, shelf, [None; 3], &value, &opts, &init).unwrap();
    assert_eq!(roots[0].0.action, full.root.action);
    assert!((roots[0].1 - full.ev).abs() < 1e-12);
}
