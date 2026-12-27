//! Tests for the 99-round campaign layer (seeded parallel evaluation on the vendored simulator).

use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS};
use reflux_solver::campaign::{
    format_episode, format_summary, make_agent, parse_seeds, run_campaign, run_campaign_named,
    run_episode, Agent, CampaignSummary, EpisodeResult, HeuristicAgent, RandomAgent,
};
use reflux_solver::cli;

fn data() -> GameData {
    GameData::load_embedded().expect("embedded pukey-ai data must load")
}

fn synthetic(seed: u64, cleared: bool, round: usize, lp: i32, busts: u16, turns: usize, dec: usize) -> EpisodeResult {
    EpisodeResult {
        seed,
        cleared,
        zero_death: cleared && busts == 0,
        round_reached: round,
        lp,
        max_lp: 3,
        total_busts: busts,
        turns,
        decisions: dec,
        wall_ms: 1.0,
    }
}

#[test]
fn data_loads_and_initial_state_is_sane() {
    let data = data();
    assert!(data.drinks.iter().any(|d| d.is_enabled));
    assert!(!data.souls.is_empty());
    let st = ChallengeState::new(&data, 9_200_000);
    assert!(!st.is_terminal());
    assert_eq!(st.round, 1);
    assert!(st.max_lp >= 0);
    assert!(st.lp <= st.max_lp);
    assert!(st.hand_limit >= 2);
    // Initial phase must offer the board decision.
    let mut mask = [false; NUM_ACTIONS];
    st.legal_action_mask(&data, &mut mask);
    assert!(mask.iter().any(|&b| b));
}

#[test]
fn same_seed_and_actions_give_identical_states() {
    let data = data();
    let mut a = ChallengeState::new(&data, 4242);
    let mut b = ChallengeState::new(&data, 4242);
    let mut agent_a = RandomAgent::with_seed(7);
    let mut agent_b = RandomAgent::with_seed(7);
    let mut mask = [false; NUM_ACTIONS];
    let mut steps = 0usize;
    while !a.is_terminal() && steps < 60_000 {
        a.legal_action_mask(&data, &mut mask);
        let legal: Vec<usize> = mask.iter().enumerate().filter_map(|(i, &ok)| ok.then_some(i)).collect();
        assert!(!legal.is_empty());
        let aa = if legal.len() == 1 { legal[0] } else { agent_a.act(&data, &a) };
        let bb = if legal.len() == 1 { legal[0] } else { agent_b.act(&data, &b) };
        assert_eq!(aa, bb, "same RNG seed must pick the same action at step {steps}");
        assert!(mask[aa], "agent returned illegal action {aa}");
        a.step(&data, aa);
        b.step(&data, bb);
        steps += 1;
        assert_eq!(a.phase, b.phase, "phase diverged at step {steps}");
        assert_eq!(a.round, b.round);
        assert_eq!(a.player_alcohol, b.player_alcohol);
        assert_eq!(a.fam_alcohol, b.fam_alcohol);
        assert_eq!(a.coins, b.coins);
        assert_eq!(a.lp, b.lp);
        assert_eq!(a.total_busts, b.total_busts);
    }
    assert!(a.is_terminal(), "random episode did not terminate in {steps} steps");
    assert_eq!(a.is_terminal(), b.is_terminal());
    assert_eq!(a.round, b.round);
    assert_eq!(a.lp, b.lp);
}

#[test]
fn heuristic_agents_return_legal_actions() {
    let data = data();
    let mut st = ChallengeState::new(&data, 20_000);
    let mut agent = HeuristicAgent;
    let mut mask = [false; NUM_ACTIONS];
    let mut steps = 0usize;
    let mut non_forced = 0usize;
    while !st.is_terminal() && steps < 40_000 {
        st.legal_action_mask(&data, &mut mask);
        let legal: Vec<usize> = mask.iter().enumerate().filter_map(|(i, &ok)| ok.then_some(i)).collect();
        assert!(!legal.is_empty());
        if legal.len() == 1 {
            st.step(&data, legal[0]);
        } else {
            let a = agent.act(&data, &st);
            assert!(a < NUM_ACTIONS && mask[a], "heuristic returned illegal action {a} in {:?}", st.phase);
            st.step(&data, a);
            non_forced += 1;
        }
        steps += 1;
    }
    assert!(st.is_terminal(), "heuristic episode did not terminate in {steps} steps");
    assert!(non_forced > 0);
}

#[test]
fn run_episode_heuristic_is_deterministic_and_sane() {
    let data = data();
    let mut a1 = HeuristicAgent;
    let mut a2 = HeuristicAgent;
    let r1 = run_episode(&data, 9_200_005, &mut a1);
    let r2 = run_episode(&data, 9_200_005, &mut a2);
    assert_eq!(r1.seed, 9_200_005);
    assert!(r1.decisions > 0);
    assert!(r1.turns > 0);
    assert!((1..=99).contains(&r1.round_reached));
    assert!(r1.lp <= r1.max_lp);
    assert!(!r1.zero_death || r1.cleared);
    assert!(r1.wall_ms.is_finite() && r1.wall_ms >= 0.0);
    assert_eq!(r1.cleared, r2.cleared);
    assert_eq!(r1.zero_death, r2.zero_death);
    assert_eq!(r1.round_reached, r2.round_reached);
    assert_eq!(r1.lp, r2.lp);
    assert_eq!(r1.max_lp, r2.max_lp);
    assert_eq!(r1.total_busts, r2.total_busts);
    assert_eq!(r1.turns, r2.turns);
    assert_eq!(r1.decisions, r2.decisions);
    // The runner's per-episode result must match a plain manual loop with the same agent.
    let mut st = ChallengeState::new(&data, 9_200_005);
    let mut agent = HeuristicAgent;
    let mut mask = [false; NUM_ACTIONS];
    let mut decisions = 0usize;
    let mut turns = 0usize;
    while !st.is_terminal() {
        st.legal_action_mask(&data, &mut mask);
        let legal: Vec<usize> = mask.iter().enumerate().filter_map(|(i, &ok)| ok.then_some(i)).collect();
        let action = if legal.len() == 1 { legal[0] } else { agent.act(&data, &st) };
        let is_turn = matches!(
            (st.phase, pukey_sim::Action::from_index(action)),
            (pukey_sim::Phase::TrickPhase, Some(pukey_sim::Action::UseBreakthrough(_)))
        ) || matches!(
            (st.phase, pukey_sim::Action::from_index(action)),
            (pukey_sim::Phase::SelectGlass, Some(pukey_sim::Action::SelectGlass(_)))
        ) && st.double_fist_remaining != 2;
        turns += usize::from(is_turn);
        st.step(&data, action);
        decisions += 1;
    }
    assert_eq!(r1.decisions, decisions);
    assert_eq!(r1.turns, turns);
    assert_eq!(r1.round_reached, st.round);
    assert_eq!(r1.lp, st.lp);
}

#[test]
fn parallel_run_equals_sequential_run() {
    let data = data();
    let seq = run_campaign(&data, 20_000, 2, || Box::new(HeuristicAgent), 1);
    let par = run_campaign(&data, 20_000, 2, || Box::new(HeuristicAgent), 2);
    assert_eq!(seq.episodes, 2);
    assert_eq!(par.episodes, 2);
    assert_eq!(seq.clears, par.clears);
    assert_eq!(seq.zero_deaths, par.zero_deaths);
    assert_eq!(seq.total_turns, par.total_turns);
    assert_eq!(seq.total_decisions, par.total_decisions);
    assert_eq!(seq.mean_round, par.mean_round);
    for (a, b) in seq.episodes_detail.iter().zip(par.episodes_detail.iter()) {
        assert_eq!(a.seed, b.seed);
        assert_eq!(a.cleared, b.cleared);
        assert_eq!(a.round_reached, b.round_reached);
        assert_eq!(a.lp, b.lp);
        assert_eq!(a.turns, b.turns);
        assert_eq!(a.decisions, b.decisions);
    }
    assert_eq!(seq.episodes_detail[0].seed, 20_000);
    assert_eq!(seq.episodes_detail[1].seed, 20_001);
}

#[test]
fn summary_metrics_match_pukey_ai_formulas() {
    let eps = vec![
        synthetic(102, true, 99, 2, 0, 1300, 9000),
        synthetic(100, false, 50, 0, 3, 600, 4200),
        synthetic(101, true, 99, 1, 1, 1400, 9500),
    ];
    let s = CampaignSummary::from_episodes("synthetic", 100, 12.5, eps);
    assert_eq!(s.agent, "synthetic");
    assert_eq!(s.seeds_start, 100);
    assert_eq!(s.episodes, 3);
    assert_eq!(s.clears, 2);
    assert!((s.clear_rate - 2.0 / 3.0).abs() < 1e-12);
    // 102 is cleared with 1 bust: not a zero-death run.
    assert_eq!(s.zero_deaths, 1);
    assert!((s.zero_death_rate - 1.0 / 3.0).abs() < 1e-12);
    assert!((s.mean_round - (99.0 + 50.0 + 99.0) / 3.0).abs() < 1e-12);
    assert!((s.mean_lp - 1.0).abs() < 1e-12);
    assert_eq!(s.total_turns, 3300);
    assert_eq!(s.total_decisions, 22_700);
    // turns/round = total_turns / sum(round_reached), as in pukey-ai's summarize().
    assert!((s.turns_per_round - 3300.0 / 248.0).abs() < 1e-12);
    assert!((s.mean_decisions - 22_700.0 / 3.0).abs() < 1e-12);
    assert_eq!(s.wall_s, 12.5);
    // Episodes are sorted by seed.
    assert_eq!(s.episodes_detail.iter().map(|e| e.seed).collect::<Vec<_>>(), vec![100, 101, 102]);

    let line = format_summary(&s);
    assert!(line.starts_with("SUMMARY agent=synthetic seeds=100:3 episodes=3 clears=2/3 (66.67%)"));
    assert!(line.contains("zero_death=1/3 (33.33%)"));
    assert!(line.contains("turns/round=13.31"));
    let ep_line = format_episode(&s.episodes_detail[0]);
    assert!(ep_line.contains("seed=100"));
    assert!(ep_line.contains("cleared=false"));
}

#[test]
fn summary_json_round_trips() {
    let eps = vec![synthetic(5, true, 99, 3, 0, 1200, 8500), synthetic(6, false, 12, 0, 1, 200, 1500)];
    let s = CampaignSummary::from_episodes("heuristic", 5, 1.25, eps);
    let json = s.to_json().expect("summary must serialize");
    let back: CampaignSummary = serde_json::from_str(&json).expect("summary JSON must parse");
    assert_eq!(back.agent, s.agent);
    assert_eq!(back.episodes, s.episodes);
    assert_eq!(back.clears, s.clears);
    assert_eq!(back.zero_deaths, s.zero_deaths);
    assert_eq!(back.total_turns, s.total_turns);
    assert_eq!(back.total_decisions, s.total_decisions);
    assert_eq!(back.episodes_detail.len(), 2);
    assert_eq!(back.episodes_detail[1].round_reached, 12);
}

#[test]
fn seed_spec_parsing() {
    assert_eq!(parse_seeds("9200000:64").unwrap(), (9_200_000, 64));
    assert_eq!(parse_seeds(" 20000 : 1 ").unwrap(), (20_000, 1));
    assert!(parse_seeds("9200000").is_err());
    assert!(parse_seeds("a:2").is_err());
    assert!(parse_seeds("1:b").is_err());
    assert!(parse_seeds("1:0").is_err());
    assert!(parse_seeds("1:2:3").is_err());
    assert!(parse_seeds("18446744073709551615:2").is_err());
    assert_eq!(parse_seeds("18446744073709551615:1").unwrap().1, 1);
}

#[test]
fn agent_registry_and_errors() {
    let h = make_agent("heuristic", None).expect("heuristic exists");
    assert_eq!(h.name(), "heuristic");
    let r = make_agent("random", None).expect("random exists");
    assert_eq!(r.name(), "random");
    let err = match make_agent("does-not-exist", None) {
        Err(e) => e,
        Ok(_) => panic!("unknown agent name must fail"),
    };
    assert!(err.contains("unknown campaign agent 'does-not-exist'"), "{err}");
    assert!(err.contains("heuristic") && err.contains("random"), "{err}");

    let data = data();
    let err = run_campaign_named(&data, 1, 1, "nope", None, 1).unwrap_err();
    assert!(err.contains("unknown campaign agent"));
}

#[test]
fn campaign_cli_handles_bad_arguments() {
    let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert_eq!(cli::run(&a(&["campaign"])), 2);
    assert_eq!(cli::run(&a(&["campaign", "--seeds"])), 2);
    assert_eq!(cli::run(&a(&["campaign", "--seeds", "nonsense"])), 2);
    assert_eq!(cli::run(&a(&["campaign", "--seeds", "1:0"])), 2);
    assert_eq!(cli::run(&a(&["campaign", "--seeds", "1:1", "--jobs", "x"])), 2);
    assert_eq!(cli::run(&a(&["campaign", "--seeds", "1:1", "--agent", "nope"])), 2);
    assert_eq!(cli::run(&a(&["campaign", "--seeds", "1:1", "--bogus"])), 2);
    assert_eq!(cli::run(&a(&["campaign", "--help"])), 0);
    assert_eq!(cli::run(&a(&["campaign", "--seeds", "1:1", "--agent"])), 2);
    assert_eq!(cli::run(&a(&["campaign", "--seeds", "1:1", "--json"])), 2);
    assert_eq!(cli::run(&a(&["campaign", "--seeds", "1:1", "--model"])), 2);
}

#[test]
fn campaign_cli_runs_one_episode() {
    let args: Vec<String> = ["campaign", "--seeds", "20000:1", "--agent", "heuristic", "--jobs", "1"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(cli::run(&args), 0);
}
