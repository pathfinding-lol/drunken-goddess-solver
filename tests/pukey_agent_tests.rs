//! Tests for the pukey-ai engine-backed campaign agents (`pukey-policy`, `pukey-search`).
//!
//! These tests use the vendored pukey-ai main-branch engine. The official v9-student weights are
//! in `reference/pukey-ai/release-v9/model.pukey` (`MODEL`), which is also the shipped default
//! actor again since the sixth-phase candidate default was reverted (2026-12-24; see
//! `docs/BENCHMARKS.md`). They keep runtime short: the default tests only play the first
//! decisions of an episode; a full 99-round episode is `#[ignore]`d.

use reflux_solver::campaign::{make_agent, Agent, run_episode};
use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS};
use std::path::Path;

const MODEL: &str = "reference/pukey-ai/release-v9/model.pukey";

fn data() -> GameData {
    GameData::load_embedded().expect("embedded simulator data loads")
}

/// Play up to `max_decisions` steps with `agent`, mirroring the campaign runner (forced
/// single-action states are stepped without calling the agent). Returns the action indices taken.
fn play_actions(agent: &mut dyn Agent, data: &GameData, seed: u64, max_decisions: usize) -> Vec<usize> {
    let mut st = ChallengeState::new(data, seed);
    let mut mask = [false; NUM_ACTIONS];
    let mut actions = Vec::with_capacity(max_decisions);
    for _ in 0..max_decisions {
        if st.is_terminal() {
            break;
        }
        st.legal_action_mask(data, &mut mask);
        let legal: Vec<usize> = mask.iter().enumerate().filter_map(|(i, &ok)| ok.then_some(i)).collect();
        assert!(!legal.is_empty(), "every non-terminal state has a legal action");
        let action = if legal.len() == 1 {
            legal[0]
        } else {
            let a = agent.act(data, &st);
            assert!(
                a < NUM_ACTIONS && mask[a],
                "agent '{}' returned illegal action {a} in phase {:?}",
                agent.name(),
                st.phase
            );
            a
        };
        actions.push(action);
        st.step(data, action);
    }
    actions
}

#[test]
fn policy_returns_legal_deterministic_actions() {
    let data = data();
    let mut a1 = make_agent("pukey-policy", None).expect("pukey-policy loads with the default model");
    let mut a2 = make_agent("pukey-policy", Some(Path::new(MODEL)))
        .expect("explicit model path works");
    assert_eq!(a1.name(), "pukey-policy");
    assert_eq!(a2.name(), "pukey-policy");

    let first = play_actions(a1.as_mut(), &data, 9_200_000, 40);
    let second = play_actions(a2.as_mut(), &data, 9_200_000, 40);
    assert_eq!(first.len(), 40, "seed 9200000 is not terminal within 40 decisions");
    assert_eq!(first, second, "policy actions must be deterministic");
}

#[test]
fn policy_model_errors_are_clear() {
    let err = make_agent("pukey-policy", Some(Path::new("no/such/model.pukey")))
        .err()
        .expect("missing model must be an error");
    assert!(err.contains("pukey model not found"), "unexpected error: {err}");
    assert!(err.contains("--model"), "error should hint at --model: {err}");

    let err = make_agent("not-a-pukey-agent", None)
        .err()
        .expect("unknown agent name must be an error");
    assert!(err.contains("unknown campaign agent"), "unexpected error: {err}");
    assert!(err.contains("pukey-policy"), "error should list the agents: {err}");
}

#[test]
fn search_returns_a_legal_action_at_turn_start() {
    let data = data();
    let mut agent = make_agent("pukey-search", None).expect("pukey-search loads with the default v9 model");
    assert_eq!(agent.name(), "pukey-search");
    let st = ChallengeState::new(&data, 9_200_000);
    let mut mask = [false; NUM_ACTIONS];
    st.legal_action_mask(&data, &mut mask);
    let legal_count = mask.iter().filter(|&&ok| ok).count();
    assert!(legal_count > 1, "the opening board decision has at least two legal actions");
    let action = agent.act(&data, &st);
    assert!(action < NUM_ACTIONS && mask[action], "search returned illegal action {action}");
}

#[test]
#[ignore = "slow: plays a full 99-round CPU episode (about 15-30 s in release, much longer in debug)"]
fn policy_clears_known_seed_9200000() {
    let data = data();
    let mut agent = make_agent("pukey-policy", None).unwrap();
    let result = run_episode(&data, 9_200_000, agent.as_mut());
    assert!(result.cleared, "v9 policy clears seed 9200000 at 99 rounds");
}
