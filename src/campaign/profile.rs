//! Compile-time opt-in speed profile counters and action-stream dump.
//!
//! The default build (`cargo build --release`) enables neither feature and compiles none of
//! this code, so the default path pays no cost.
//!
//! - `speed-profile`: `campaign` accumulates nanosecond timers and counts in process-wide
//!   atomics. With `REFLUX_PROFILE_OUT=<path>` it writes one JSON object to that file; with
//!   `REFLUX_PROFILE=1` it prints one `PROFILE {...}` JSON line to stdout.
//! - `action-dump`: `run_episode` writes one byte per simulator step (the action index,
//!   including forced single-action steps) to `<REFLUX_ACTION_DUMP>/<seed>.bin`.

#[cfg(feature = "action-dump")]
pub mod dump {
    use std::fs::File;
    use std::io::{BufWriter, Write};
    use std::path::PathBuf;
    use std::sync::OnceLock;

    fn dump_dir() -> Option<&'static PathBuf> {
        static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
        DIR.get_or_init(|| {
            std::env::var("REFLUX_ACTION_DUMP")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        })
        .as_ref()
    }

    pub struct ActionDump {
        w: BufWriter<File>,
    }

    pub fn open(seed: u64) -> Option<ActionDump> {
        let dir = dump_dir()?;
        std::fs::create_dir_all(dir).expect("REFLUX_ACTION_DUMP dir");
        let path = dir.join(format!("{seed}.bin"));
        let f = File::create(&path)
            .unwrap_or_else(|e| panic!("cannot create {}: {e}", path.display()));
        Some(ActionDump {
            w: BufWriter::with_capacity(1 << 12, f),
        })
    }

    impl ActionDump {
        #[inline]
        pub fn push(&mut self, action: usize) {
            self.w
                .write_all(&[action as u8])
                .expect("action dump write");
        }

        pub fn finish(mut self) {
            self.w.flush().expect("action dump flush");
        }
    }
}

#[cfg(feature = "speed-profile")]
pub mod prof {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    macro_rules! prof_counters {
        ($($name:ident),* $(,)?) => {
            pub struct Prof { $(pub $name: AtomicU64,)* }
            pub static PROF: Prof = Prof { $($name: AtomicU64::new(0),)* };
        };
    }

    prof_counters!(
        obs_decision_ns,
        obs_decision_n,
        build_turn_ns,
        build_turn_n,
        slot_sig_ns,
        slot_sig_n,
        actor_fwd_ns,
        actor_fwd_n,
        pick_solver_ns,
        pick_solver_n,
        pick_value_ns,
        pick_value_n,
        pick_prep_ns,
        pick_prep_n,
        pick_net_ns,
        pick_net_n,
        table_compute_ns,
        table_compute_n,
        pick_rerun_ns,
        pick_rerun_n,
        t1_compare_ns,
        t1_compare_n,
        t1_critic_ns,
        t1_critic_n,
        t1_critic_fwd_ns,
        t1_critic_fwd_n,
        t1_leg_obs_ns,
        t1_leg_obs_n,
        t1_leg_actor_ns,
        t1_leg_actor_n,
        t1_stats_evals,
        t1_stats_compares,
        t1_stats_steps,
        t1_stats_eval_hits,
        t1_stats_step_hits,
        episode_wall_ns,
        episode_n,
        decisions_n,
        act_calls_n,
        agent_act_ns,
        agent_act_n,
        sim_step_ns,
        sim_step_n,
        runner_mask_ns,
        runner_mask_n,
        phase_board_steps,
        phase_board_agent,
        phase_board_accept,
        phase_board_reroll,
        phase_select_steps,
        phase_select_agent,
        phase_select_single,
        phase_select_double_first,
        phase_trick_steps,
        phase_trick_agent,
        phase_trick_end,
        phase_trick_item,
        phase_discard_steps,
        phase_discard_agent,
        phase_fam_steps,
        phase_fam_agent,
        phase_shop_steps,
        phase_shop_agent,
        phase_terminal_steps,
        forced_steps,
        late90_steps,
        round99_steps,
    );

    #[inline]
    fn add_pair(ns: &AtomicU64, n: &AtomicU64, dt: u64) {
        ns.fetch_add(dt, Relaxed);
        n.fetch_add(1, Relaxed);
    }

    thread_local! {
        static T1_DEPTH: Cell<u32> = const { Cell::new(0) };
    }

    /// True while the current thread is inside a T1 gate compare (CRN legs).
    #[inline]
    pub fn in_t1() -> bool {
        T1_DEPTH.with(|c| c.get() > 0)
    }

    #[inline]
    pub fn enter_t1() {
        T1_DEPTH.with(|c| c.set(c.get() + 1));
    }

    #[inline]
    pub fn leave_t1() {
        T1_DEPTH.with(|c| c.set(c.get().saturating_sub(1)));
    }

    /// Actor policy `write_obs`: decision observation, or T1 leg observation inside a compare.
    #[inline]
    pub fn add_obs(dt: u64) {
        if in_t1() {
            add_pair(&PROF.t1_leg_obs_ns, &PROF.t1_leg_obs_n, dt);
        } else {
            add_pair(&PROF.obs_decision_ns, &PROF.obs_decision_n, dt);
        }
    }

    /// Actor forward + greedy select: decision policy cost, or leg actor step inside a compare.
    #[inline]
    pub fn add_actor_fwd(dt: u64) {
        if in_t1() {
            add_pair(&PROF.t1_leg_actor_ns, &PROF.t1_leg_actor_n, dt);
        } else {
            add_pair(&PROF.actor_fwd_ns, &PROF.actor_fwd_n, dt);
        }
    }

    #[inline]
    pub fn add_build_turn(dt: u64) {
        add_pair(&PROF.build_turn_ns, &PROF.build_turn_n, dt);
    }

    #[inline]
    pub fn add_slot_sig(dt: u64) {
        add_pair(&PROF.slot_sig_ns, &PROF.slot_sig_n, dt);
    }

    #[inline]
    pub fn add_pick_solver(dt: u64) {
        add_pair(&PROF.pick_solver_ns, &PROF.pick_solver_n, dt);
    }

    /// Pick leaf setup inside `pick_solver_ns`: `CampaignTurnValue::new` (ValueNet leaf table).
    #[inline]
    pub fn add_pick_value(dt: u64) {
        add_pair(&PROF.pick_value_ns, &PROF.pick_value_n, dt);
    }

    #[inline]
    pub fn add_pick_prep(dt: u64) {
        add_pair(&PROF.pick_prep_ns, &PROF.pick_prep_n, dt);
    }

    #[inline]
    pub fn add_pick_net(dt: u64) {
        add_pair(&PROF.pick_net_ns, &PROF.pick_net_n, dt);
    }

    #[inline]
    pub fn add_table_compute(dt: u64) {
        add_pair(&PROF.table_compute_ns, &PROF.table_compute_n, dt);
    }

    #[inline]
    pub fn add_pick_rerun(dt: u64) {
        add_pair(&PROF.pick_rerun_ns, &PROF.pick_rerun_n, dt);
    }

    #[inline]
    pub fn add_t1_compare(dt: u64) {
        add_pair(&PROF.t1_compare_ns, &PROF.t1_compare_n, dt);
    }

    /// Whole `T1Gate::critic_utility` call (observation + cache lookup + forward on miss).
    #[inline]
    pub fn add_t1_critic(dt: u64) {
        add_pair(&PROF.t1_critic_ns, &PROF.t1_critic_n, dt);
    }

    /// Raw `infer_critic_one` forward on a T1 critic-cache miss.
    #[inline]
    pub fn add_t1_critic_fwd(dt: u64) {
        add_pair(&PROF.t1_critic_fwd_ns, &PROF.t1_critic_fwd_n, dt);
    }

    /// Accumulate one `T1Gate::stats()` snapshot `(evals, compares, steps, eval_hits, step_hits)`.
    pub fn note_t1_stats(evals: u64, compares: u64, steps: u64, eval_hits: u64, step_hits: u64) {
        PROF.t1_stats_evals.fetch_add(evals, Relaxed);
        PROF.t1_stats_compares.fetch_add(compares, Relaxed);
        PROF.t1_stats_steps.fetch_add(steps, Relaxed);
        PROF.t1_stats_eval_hits.fetch_add(eval_hits, Relaxed);
        PROF.t1_stats_step_hits.fetch_add(step_hits, Relaxed);
    }

    #[inline]
    pub fn add_episode_wall(dt: u64) {
        add_pair(&PROF.episode_wall_ns, &PROF.episode_n, dt);
    }

    #[inline]
    pub fn note_decisions(n: u64) {
        PROF.decisions_n.fetch_add(n, Relaxed);
    }

    /// Whole `Agent::act` call (all non-forced decisions), including obs, actor forward,
    /// pick setup, pick solver and T1 gate. The untimed remainder is chooser bookkeeping.
    #[inline]
    pub fn add_agent_act(dt: u64) {
        add_pair(&PROF.agent_act_ns, &PROF.agent_act_n, dt);
    }

    #[inline]
    pub fn note_act_call() {
        PROF.act_calls_n.fetch_add(1, Relaxed);
    }

    #[inline]
    pub fn add_sim_step(dt: u64) {
        add_pair(&PROF.sim_step_ns, &PROF.sim_step_n, dt);
    }

    #[inline]
    pub fn add_runner_mask(dt: u64) {
        add_pair(&PROF.runner_mask_ns, &PROF.runner_mask_n, dt);
    }

    /// Count one simulator decision step by phase, forced/agent, and action kind.
    #[inline]
    pub fn note_decision_phase(st: &pukey_sim::ChallengeState, forced: bool, action: usize) {
        use pukey_sim::Phase;
        if forced {
            PROF.forced_steps.fetch_add(1, Relaxed);
        }
        if st.round >= 90 {
            PROF.late90_steps.fetch_add(1, Relaxed);
        }
        if st.round >= 99 {
            PROF.round99_steps.fetch_add(1, Relaxed);
        }
        match st.phase {
            Phase::BoardReroll => {
                PROF.phase_board_steps.fetch_add(1, Relaxed);
                if !forced {
                    PROF.phase_board_agent.fetch_add(1, Relaxed);
                }
                if action == 0 {
                    PROF.phase_board_accept.fetch_add(1, Relaxed);
                } else if action == 1 {
                    PROF.phase_board_reroll.fetch_add(1, Relaxed);
                }
            }
            Phase::SelectGlass => {
                PROF.phase_select_steps.fetch_add(1, Relaxed);
                if !forced {
                    PROF.phase_select_agent.fetch_add(1, Relaxed);
                }
                if st.double_fist_remaining > 0 && st.first_player_pick.is_none() {
                    PROF.phase_select_double_first.fetch_add(1, Relaxed);
                } else {
                    PROF.phase_select_single.fetch_add(1, Relaxed);
                }
            }
            Phase::TrickPhase => {
                PROF.phase_trick_steps.fetch_add(1, Relaxed);
                if !forced {
                    PROF.phase_trick_agent.fetch_add(1, Relaxed);
                }
                if action == 2 {
                    PROF.phase_trick_end.fetch_add(1, Relaxed);
                } else {
                    PROF.phase_trick_item.fetch_add(1, Relaxed);
                }
            }
            Phase::DiscardExcess => {
                PROF.phase_discard_steps.fetch_add(1, Relaxed);
                if !forced {
                    PROF.phase_discard_agent.fetch_add(1, Relaxed);
                }
            }
            Phase::FamRuleSuggest => {
                PROF.phase_fam_steps.fetch_add(1, Relaxed);
                if !forced {
                    PROF.phase_fam_agent.fetch_add(1, Relaxed);
                }
            }
            Phase::SoulShop => {
                PROF.phase_shop_steps.fetch_add(1, Relaxed);
                if !forced {
                    PROF.phase_shop_agent.fetch_add(1, Relaxed);
                }
            }
            Phase::Terminal { .. } => {
                PROF.phase_terminal_steps.fetch_add(1, Relaxed);
            }
        }
    }

    fn snapshot() -> Vec<(&'static str, u64)> {
        vec![
            ("obs_decision_ns", PROF.obs_decision_ns.load(Relaxed)),
            ("obs_decision_n", PROF.obs_decision_n.load(Relaxed)),
            ("build_turn_ns", PROF.build_turn_ns.load(Relaxed)),
            ("build_turn_n", PROF.build_turn_n.load(Relaxed)),
            ("slot_sig_ns", PROF.slot_sig_ns.load(Relaxed)),
            ("slot_sig_n", PROF.slot_sig_n.load(Relaxed)),
            ("actor_fwd_ns", PROF.actor_fwd_ns.load(Relaxed)),
            ("actor_fwd_n", PROF.actor_fwd_n.load(Relaxed)),
            ("pick_solver_ns", PROF.pick_solver_ns.load(Relaxed)),
            ("pick_solver_n", PROF.pick_solver_n.load(Relaxed)),
            ("pick_value_ns", PROF.pick_value_ns.load(Relaxed)),
            ("pick_value_n", PROF.pick_value_n.load(Relaxed)),
            ("pick_prep_ns", PROF.pick_prep_ns.load(Relaxed)),
            ("pick_prep_n", PROF.pick_prep_n.load(Relaxed)),
            ("pick_net_ns", PROF.pick_net_ns.load(Relaxed)),
            ("pick_net_n", PROF.pick_net_n.load(Relaxed)),
            ("table_compute_ns", PROF.table_compute_ns.load(Relaxed)),
            ("table_compute_n", PROF.table_compute_n.load(Relaxed)),
            ("pick_rerun_ns", PROF.pick_rerun_ns.load(Relaxed)),
            ("pick_rerun_n", PROF.pick_rerun_n.load(Relaxed)),
            ("t1_compare_ns", PROF.t1_compare_ns.load(Relaxed)),
            ("t1_compare_n", PROF.t1_compare_n.load(Relaxed)),
            ("t1_critic_ns", PROF.t1_critic_ns.load(Relaxed)),
            ("t1_critic_n", PROF.t1_critic_n.load(Relaxed)),
            ("t1_critic_fwd_ns", PROF.t1_critic_fwd_ns.load(Relaxed)),
            ("t1_critic_fwd_n", PROF.t1_critic_fwd_n.load(Relaxed)),
            ("t1_leg_obs_ns", PROF.t1_leg_obs_ns.load(Relaxed)),
            ("t1_leg_obs_n", PROF.t1_leg_obs_n.load(Relaxed)),
            ("t1_leg_actor_ns", PROF.t1_leg_actor_ns.load(Relaxed)),
            ("t1_leg_actor_n", PROF.t1_leg_actor_n.load(Relaxed)),
            ("t1_stats_evals", PROF.t1_stats_evals.load(Relaxed)),
            ("t1_stats_compares", PROF.t1_stats_compares.load(Relaxed)),
            ("t1_stats_steps", PROF.t1_stats_steps.load(Relaxed)),
            ("t1_stats_eval_hits", PROF.t1_stats_eval_hits.load(Relaxed)),
            ("t1_stats_step_hits", PROF.t1_stats_step_hits.load(Relaxed)),
            ("episode_wall_ns", PROF.episode_wall_ns.load(Relaxed)),
            ("episode_n", PROF.episode_n.load(Relaxed)),
            ("decisions_n", PROF.decisions_n.load(Relaxed)),
            ("act_calls_n", PROF.act_calls_n.load(Relaxed)),
            ("agent_act_ns", PROF.agent_act_ns.load(Relaxed)),
            ("agent_act_n", PROF.agent_act_n.load(Relaxed)),
            ("sim_step_ns", PROF.sim_step_ns.load(Relaxed)),
            ("sim_step_n", PROF.sim_step_n.load(Relaxed)),
            ("runner_mask_ns", PROF.runner_mask_ns.load(Relaxed)),
            ("runner_mask_n", PROF.runner_mask_n.load(Relaxed)),
            ("phase_board_steps", PROF.phase_board_steps.load(Relaxed)),
            ("phase_board_agent", PROF.phase_board_agent.load(Relaxed)),
            ("phase_board_accept", PROF.phase_board_accept.load(Relaxed)),
            ("phase_board_reroll", PROF.phase_board_reroll.load(Relaxed)),
            ("phase_select_steps", PROF.phase_select_steps.load(Relaxed)),
            ("phase_select_agent", PROF.phase_select_agent.load(Relaxed)),
            ("phase_select_single", PROF.phase_select_single.load(Relaxed)),
            ("phase_select_double_first", PROF.phase_select_double_first.load(Relaxed)),
            ("phase_trick_steps", PROF.phase_trick_steps.load(Relaxed)),
            ("phase_trick_agent", PROF.phase_trick_agent.load(Relaxed)),
            ("phase_trick_end", PROF.phase_trick_end.load(Relaxed)),
            ("phase_trick_item", PROF.phase_trick_item.load(Relaxed)),
            ("phase_discard_steps", PROF.phase_discard_steps.load(Relaxed)),
            ("phase_discard_agent", PROF.phase_discard_agent.load(Relaxed)),
            ("phase_fam_steps", PROF.phase_fam_steps.load(Relaxed)),
            ("phase_fam_agent", PROF.phase_fam_agent.load(Relaxed)),
            ("phase_shop_steps", PROF.phase_shop_steps.load(Relaxed)),
            ("phase_shop_agent", PROF.phase_shop_agent.load(Relaxed)),
            ("phase_terminal_steps", PROF.phase_terminal_steps.load(Relaxed)),
            ("forced_steps", PROF.forced_steps.load(Relaxed)),
            ("late90_steps", PROF.late90_steps.load(Relaxed)),
            ("round99_steps", PROF.round99_steps.load(Relaxed)),
        ]
    }

    /// Write the counters as JSON to `REFLUX_PROFILE_OUT`, or print one `PROFILE {...}` line
    /// when `REFLUX_PROFILE` is set.
    pub fn emit(episodes: u64, total_decisions: u64, mean_decisions: f64, wall_s: f64) {
        let mut obj = serde_json::Map::new();
        obj.insert("episodes".to_string(), serde_json::json!(episodes));
        obj.insert(
            "total_decisions".to_string(),
            serde_json::json!(total_decisions),
        );
        obj.insert(
            "mean_decisions".to_string(),
            serde_json::json!(mean_decisions),
        );
        obj.insert("wall_s".to_string(), serde_json::json!(wall_s));
        for (k, v) in snapshot() {
            obj.insert(k.to_string(), serde_json::json!(v));
        }
        let text =
            serde_json::to_string_pretty(&serde_json::Value::Object(obj)).unwrap_or_default();
        if let Ok(path) = std::env::var("REFLUX_PROFILE_OUT") {
            let path = path.trim();
            if !path.is_empty() {
                if let Some(parent) = std::path::Path::new(path).parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                std::fs::write(path, &text).expect("REFLUX_PROFILE_OUT write");
                return;
            }
        }
        if std::env::var_os("REFLUX_PROFILE").is_some() {
            println!("PROFILE {text}");
        }
    }
}
