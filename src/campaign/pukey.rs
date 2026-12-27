//! pukey-ai engine-backed campaign agents.
//!
//! These agents reuse the released pukey-ai weights and its LibTorch-free pure-Rust CPU
//! inference/search code (vendored in `vendor/pukey-engine`, `vendor/pukey-sim`; MIT OR
//! Apache-2.0, see `NOTICE` and `vendor/README.md`) to run on the 99-round campaign simulator
//! in [`super`]:
//!
//! - `pukey-policy`: greedy actor. One forward pass per decision (`write_obs` ->
//!   `legal_action_mask` -> `infer_actor_one_tls` -> `select_greedy_action`), the same loop as
//!   pukey-ai's `eval_greedy_policy`.
//! - `pukey-search`: oracle Belief Expectimax Search (`select_action_for_distill_cached` with a
//!   per-episode `LeafCache`), the same call as pukey-ai's `pukey-helper-sim`. Very slow on CPU
//!   (minutes per 99-round episode), so it is kept for small runs and parity checks.
//!
//! Model compatibility: the vendored simulator is pukey-ai `main` (fixed Ver.1.0.2 rules, commit
//! `3c5293d`). Its observation encoder changed after v8, so the **v9-student** weights
//! (`reference/pukey-ai/release-v9/model.pukey`) are the default actor. The soft-target
//! fine-tune `models/policy_s11.pukey` (initialized from v9-student) was the sixth-phase
//! candidate default (2026-12-24 morning) and was reverted after the fresh-seed check (see
//! `docs/BENCHMARKS.md`, sixth phase); pass `--model models/policy_s11.pukey` to use it. The v8
//! weights only work with the v8-tag simulator
//! (`tools/pukey-ref --engine v8`).
//!
//! The loaded network is immutable (all inference uses thread-local scratch), so one `Arc<CpuNet>`
//! is cached per model path and shared by every episode agent in the process. Agents themselves
//! only carry per-episode state (the search cache); each episode gets a fresh agent from
//! [`make`], so results do not depend on the number of jobs.

use super::Agent;
use pukey_engine::cpu_infer::CpuNet;
use pukey_engine::search::{LeafCache, select_action_for_distill_cached};
use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS, OBS_DIM};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// Default actor weights for the fixed-rule (vendored main) simulator: the upstream
/// v9-student weights (`reference/pukey-ai/release-v9/model.pukey`). The sixth-phase candidate
/// `models/policy_s11.pukey` (promoted 07:52, reverted 09:22 after the fresh-seed check) is
/// selected with `--model models/policy_s11.pukey`.
pub const DEFAULT_MODEL_PATH: &str = "reference/pukey-ai/release-v9/model.pukey";

fn net_cache() -> &'static Mutex<HashMap<PathBuf, Arc<CpuNet>>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<CpuNet>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Load (or reuse) the network for `path`. The key is the canonical path when the file exists.
pub(crate) fn load_net(path: &Path) -> Result<Arc<CpuNet>, String> {
    let key = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    {
        let cache = net_cache()
            .lock()
            .map_err(|_| "pukey model cache lock was poisoned".to_string())?;
        if let Some(net) = cache.get(&key) {
            return Ok(Arc::clone(net));
        }
    }
    // Load outside the lock so a slow disk read never blocks other model lookups.
    let net = CpuNet::load_pukey(&key)
        .map_err(|e| format!("cannot load pukey model '{}': {e}", path.display()))?;
    let net = Arc::new(net);
    let mut cache = net_cache()
        .lock()
        .map_err(|_| "pukey model cache lock was poisoned".to_string())?;
    Ok(Arc::clone(cache.entry(key).or_insert(net)))
}

/// First legal action index in `mask` (used only as a defensive fallback; a legal action always
/// exists when the campaign runner calls an agent).
fn first_legal(mask: &[bool; NUM_ACTIONS]) -> usize {
    mask.iter().position(|&ok| ok).unwrap_or(0)
}

/// Build the named pukey-ai agent.
///
/// `model`: explicit `.pukey` path; `None` uses [`DEFAULT_MODEL_PATH`].
pub fn make(name: &str, model: Option<&Path>) -> Result<Box<dyn Agent>, String> {
    let path = model
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_MODEL_PATH));
    if !path.is_file() {
        return Err(format!(
            "pukey model not found at '{}' (pass --model; use {DEFAULT_MODEL_PATH} with the \
             fixed-rule simulator; the v8 weights only work with the v8 simulator in tools/pukey-ref)",
            path.display()
        ));
    }
    let net = load_net(&path)?;
    match name {
        "pukey-policy" => Ok(Box::new(PukeyPolicyAgent { net })),
        "pukey-search" => Ok(Box::new(PukeySearchAgent {
            net,
            cache: LeafCache::new(),
        })),
        other => Err(format!(
            "pukey::make called with non-pukey agent name '{other}' (expected pukey-policy or pukey-search)"
        )),
    }
}

/// One greedy actor step: `write_obs` -> `legal_action_mask` -> `infer_actor_one_tls` ->
/// `select_greedy_action`, with a defensive legal-action fallback. Shared with the `reflux` agent.
pub(crate) fn greedy_action(net: &CpuNet, data: &GameData, st: &ChallengeState) -> usize {
    let mut mask = [false; NUM_ACTIONS];
    st.legal_action_mask(data, &mut mask);
    greedy_action_masked(net, data, st, &mask)
}

/// Like [`greedy_action`], but with a precomputed legal mask (`write_obs` still runs; the
/// caller's mask must come from the same state). Used by the `reflux` agent so the mask from
/// `act` is reused and no second actor forward is spent on the fallback path (speed edit S1).
pub(crate) fn greedy_action_masked(
    net: &CpuNet,
    data: &GameData,
    st: &ChallengeState,
    mask: &[bool; NUM_ACTIONS],
) -> usize {
    let mut obs = [0.0f32; OBS_DIM];
    let mut lp = [0.0f32; NUM_ACTIONS];
    #[cfg(feature = "speed-profile")]
    let t_obs = std::time::Instant::now();
    st.write_obs(data, &mut obs);
    #[cfg(feature = "speed-profile")]
    crate::campaign::profile::prof::add_obs(t_obs.elapsed().as_nanos() as u64);
    #[cfg(feature = "speed-profile")]
    let t_fwd = std::time::Instant::now();
    net.infer_actor_one_tls(&obs, mask, &mut lp);
    let action = pukey_engine::select_greedy_action(&lp, mask);
    #[cfg(feature = "speed-profile")]
    crate::campaign::profile::prof::add_actor_fwd(t_fwd.elapsed().as_nanos() as u64);
    if action < NUM_ACTIONS && mask[action] {
        action
    } else {
        first_legal(mask)
    }
}

/// Like [`greedy_action`], but also returns the masked actor log-probs in `lp` (used by the
/// actor-prior ratio gate, `REFLUX_PRIOR_K`).
pub(crate) fn greedy_action_logprobs(
    net: &CpuNet,
    data: &GameData,
    st: &ChallengeState,
    lp: &mut [f32; NUM_ACTIONS],
) -> usize {
    let mut obs = [0.0f32; OBS_DIM];
    let mut mask = [false; NUM_ACTIONS];
    st.write_obs(data, &mut obs);
    st.legal_action_mask(data, &mut mask);
    net.infer_actor_one_tls(&obs, &mask, lp);
    let action = pukey_engine::select_greedy_action(lp, &mask);
    if action < NUM_ACTIONS && mask[action] {
        action
    } else {
        first_legal(&mask)
    }
}

/// Greedy actor agent (`pukey-policy`).
struct PukeyPolicyAgent {
    net: Arc<CpuNet>,
}

impl Agent for PukeyPolicyAgent {
    fn name(&self) -> &str {
        "pukey-policy"
    }

    fn act(&mut self, data: &GameData, st: &ChallengeState) -> usize {
        let mut obs = [0.0f32; OBS_DIM];
        let mut mask = [false; NUM_ACTIONS];
        let mut lp = [0.0f32; NUM_ACTIONS];
        #[cfg(feature = "speed-profile")]
        let t_obs = std::time::Instant::now();
        st.write_obs(data, &mut obs);
        st.legal_action_mask(data, &mut mask);
        #[cfg(feature = "speed-profile")]
        crate::campaign::profile::prof::add_obs(t_obs.elapsed().as_nanos() as u64);
        #[cfg(feature = "speed-profile")]
        let t_fwd = std::time::Instant::now();
        self.net.infer_actor_one_tls(&obs, &mask, &mut lp);
        let action = pukey_engine::select_greedy_action(&lp, &mask);
        #[cfg(feature = "speed-profile")]
        crate::campaign::profile::prof::add_actor_fwd(t_fwd.elapsed().as_nanos() as u64);
        if action < NUM_ACTIONS && mask[action] {
            action
        } else {
            first_legal(&mask)
        }
    }
}

/// Belief Expectimax Search agent (`pukey-search`), oracle path (`select_action_for_distill_cached`).
struct PukeySearchAgent {
    net: Arc<CpuNet>,
    cache: LeafCache,
}

impl Agent for PukeySearchAgent {
    fn name(&self) -> &str {
        "pukey-search"
    }

    fn act(&mut self, data: &GameData, st: &ChallengeState) -> usize {
        let decision = select_action_for_distill_cached(data, self.net.as_ref(), st, &mut self.cache);
        let action = decision.action;
        if action < NUM_ACTIONS {
            let mut mask = [false; NUM_ACTIONS];
            st.legal_action_mask(data, &mut mask);
            if mask[action] {
                return action;
            }
            return first_legal(&mask);
        }
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(data, &mut mask);
        first_legal(&mask)
    }
}
