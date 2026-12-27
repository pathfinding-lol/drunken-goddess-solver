//! CLI subcommands: `solve`, `live`, `selftest`, `campaign`.
//!
//! `main.rs` dispatches `serve`, help and version; `cli::run` receives the full argument vector
//! for the subcommands below (so `args[0]` is the subcommand name).

use crate::types::{SolveOutput, StateInput};
use crate::{api, campaign, format, live};
use serde_json::{json, Value};
use std::io::Read;
use std::path::PathBuf;

pub fn run(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("solve") => cmd_solve(&args[1..]),
        Some("live") => cmd_live(&args[1..]),
        Some("selftest") => cmd_selftest(),
        Some("campaign") => cmd_campaign(&args[1..]),
        other => {
            eprintln!(
                "unknown subcommand: {}\nusage: reflux-solver <solve|live|selftest|campaign> ...",
                other.unwrap_or("(none)")
            );
            2
        }
    }
}

fn read_stdin() -> Result<String, String> {
    let mut s = String::new();
    std::io::stdin()
        .read_to_string(&mut s)
        .map_err(|e| format!("cannot read stdin: {e}"))?;
    Ok(s)
}

fn read_state_source(path: Option<&str>) -> Result<String, String> {
    let raw = match path {
        None | Some("-") => read_stdin()?,
        Some(p) => std::fs::read_to_string(p).map_err(|e| format!("cannot read {p}: {e}"))?,
    };
    Ok(raw.trim_start_matches('\u{feff}').to_string())
}

fn parse_state(raw: &str) -> Result<StateInput, String> {
    serde_json::from_str::<StateInput>(raw).map_err(|e| format!("invalid state JSON: {e}"))
}

fn cmd_solve(args: &[String]) -> i32 {
    let mut want_text = false;
    let mut path: Option<String> = None;

    for a in args {
        match a.as_str() {
            "--text" | "-t" => want_text = true,
            "--json" => want_text = false,
            "--help" | "-h" => {
                println!(
                    "usage: reflux-solver solve [state.json|-] [--text|--json]\n\
                     \n\
                     Reads a StateInput JSON (file, or stdin when no path or `-` is given) and prints the\n\
                     SolveOutput JSON by default. Add --text for a readable report."
                );
                return 0;
            }
            other if other.starts_with('-') && other != "-" => {
                eprintln!("unknown option for solve: {other}");
                return 2;
            }
            other => path = Some(other.to_string()),
        }
    }

    let raw = match read_state_source(path.as_deref()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let input = match parse_state(&raw) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    match api::solve(&input) {
        Ok(out) => {
            if want_text {
                let text = format::format_solve(&out);
                print!("{text}");
                if !text.ends_with('\n') {
                    println!();
                }
            } else {
                match serde_json::to_string_pretty(&out) {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("cannot encode output: {e}");
                        return 1;
                    }
                }
            }
            0
        }
        Err(e) => {
            eprintln!("solve error: {e}");
            1
        }
    }
}

fn print_live_summary(snap: &live::LiveSnapshot) {
    if snap.attached {
        println!(
            "attached: yes (pid {}) | phase: {}",
            snap.pid
                .map(|p| p.to_string())
                .unwrap_or_else(|| "?".to_string()),
            snap.phase.as_deref().unwrap_or("unknown")
        );
    } else {
        println!("attached: no (is Drunken Goddess Reflux running?)");
    }

    match &snap.state {
        Some(st) => {
            println!("  You {}/{} | Femme {}/{}", st.you.alcohol, st.you.max, st.femme.alcohol, st.femme.max);
            println!("  shelf: {}", st.shelf.join(" "));
            let mut revealed = Vec::new();
            for (i, slot) in ["Left", "Center", "Right"].iter().enumerate() {
                if let Some(r) = &st.revealed[i] {
                    revealed.push(format!("{slot}={r}"));
                }
            }
            if !revealed.is_empty() {
                println!("  revealed: {}", revealed.join(" "));
            }
            if !st.hand.is_empty() {
                let hand: Vec<String> = st.hand.iter().map(|(k, c)| format!("{k} x{c}")).collect();
                println!("  hand: {}", hand.join(", "));
            }
            let active: Vec<&str> = enabled_rules(&st.rules);
            if !active.is_empty() {
                println!("  rules: {}", active.join(", "));
            }
            if let Some(ch) = &st.change {
                println!(
                    "  change: free {} | paid {} | coins {} | base {}",
                    ch.free, ch.paid, ch.coins, ch.base
                );
            }
        }
        None => println!("  state: not available"),
    }

    for n in &snap.notes {
        println!("  note: {n}");
    }
}

fn enabled_rules(r: &crate::types::RulesInput) -> Vec<&'static str> {
    let mut v = Vec::new();
    if r.double {
        v.push("Double");
    }
    if r.triple {
        v.push("Triple");
    }
    if r.demons_decree {
        v.push("Demon's Decree");
    }
    if r.last_call {
        v.push("Last Call");
    }
    if r.femmes_blessing {
        v.push("Femme's Blessing");
    }
    if r.brain_fog {
        v.push("Brain Fog");
    }
    if r.trick_tax {
        v.push("Trick Tax");
    }
    if r.water_chaser {
        v.push("Water Chaser");
    }
    if r.hellspirytus {
        v.push("Hellspirytus");
    }
    if r.astaquila {
        v.push("Astaquila");
    }
    if r.sudden_death {
        v.push("Sudden Death");
    }
    if r.armageddon {
        v.push("Armageddon");
    }
    v
}

fn cmd_live(args: &[String]) -> i32 {
    let mut pid: Option<u32> = None;
    let mut as_json = false;
    let mut do_solve = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--pid" => {
                if let Some(v) = args.get(i + 1) {
                    match v.parse::<u32>() {
                        Ok(p) => pid = Some(p),
                        Err(_) => {
                            eprintln!("--pid needs a process id number, got '{v}'");
                            return 2;
                        }
                    }
                    i += 2;
                } else {
                    eprintln!("--pid needs a value");
                    return 2;
                }
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            "--solve" => {
                do_solve = true;
                i += 1;
            }
            "--help" | "-h" => {
                println!(
                    "usage: reflux-solver live [--pid N] [--json] [--solve]\n\
                     \n\
                     Reads the live match state from the running game with read-only process access.\n\
                     --json prints the LiveSnapshot JSON. --solve also solves the state (with --json\n\
                     both are printed as one object: {{\"live\": ..., \"solve\": ...}}).\n\
                     Exit code 0 when attached, 1 when the game is not attached or not readable."
                );
                return 0;
            }
            other => {
                eprintln!("unknown option for live: {other}");
                return 2;
            }
        }
    }

    let snap = live::read_snapshot(pid);

    if as_json {
        if do_solve {
            if let Some(st) = &snap.state {
                match api::solve(st) {
                    Ok(out) => {
                        let v = json!({ "live": &snap, "solve": out });
                        println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
                        return if snap.attached { 0 } else { 1 };
                    }
                    Err(e) => {
                        let v = json!({ "live": &snap, "solve": Value::Null, "error": e });
                        println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
                        return 1;
                    }
                }
            }
        }
        println!("{}", serde_json::to_string_pretty(&snap).unwrap_or_default());
        return if snap.attached { 0 } else { 1 };
    }

    print_live_summary(&snap);
    if do_solve {
        if let Some(st) = &snap.state {
            match api::solve(st) {
                Ok(out) => {
                    println!();
                    print!("{}", format::format_solve(&out));
                    return 0;
                }
                Err(e) => {
                    eprintln!("solve error: {e}");
                    return 1;
                }
            }
        } else {
            eprintln!("no live state to solve");
            return 1;
        }
    }
    if snap.attached {
        0
    } else {
        1
    }
}

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6
}

struct SelfCase {
    name: &'static str,
    state: Value,
    win_now: Option<f64>,
    overkill: Option<f64>,
    bust: Option<f64>,
    draw: Option<f64>,
    require_change: bool,
}

fn cmd_selftest() -> i32 {
    let cases = vec![
        SelfCase {
            name: "blind pick 5-1-1 (no cards): win 33.3%, bust 33.3%",
            state: json!({
                "you": {"alcohol": 19, "max": 23},
                "femme": {"alcohol": 41, "max": 45},
                "shelf": ["hellquila", "hellmouth", "hellmouth"],
                "change": {"free": 1, "paid": 0, "base": 10, "coins": 100}
            }),
            win_now: Some(1.0 / 3.0),
            overkill: Some(0.0),
            bust: Some(1.0 / 3.0),
            draw: Some(0.0),
            require_change: true,
        },
        SelfCase {
            name: "Check turns the blind pick into win 50%, bust 0%",
            state: json!({
                "you": {"alcohol": 19, "max": 23},
                "femme": {"alcohol": 41, "max": 45},
                "shelf": ["hellquila", "hellmouth", "hellmouth"],
                "hand": {"check": 1}
            }),
            win_now: Some(0.5),
            overkill: Some(0.0),
            bust: Some(0.0),
            draw: Some(0.0),
            require_change: false,
        },
        SelfCase {
            name: "Triple + 5-5-5: overkill win (Femme 23 vs max 12)",
            state: json!({
                "you": {"alcohol": 0, "max": 40},
                "femme": {"alcohol": 8, "max": 12},
                "shelf": ["hellquila", "hellquila", "hellquila"],
                "rules": {"triple": true}
            }),
            win_now: Some(1.0),
            overkill: Some(1.0),
            bust: Some(0.0),
            draw: Some(0.0),
            require_change: false,
        },
        SelfCase {
            name: "Femme's Blessing: equal turn delta drops your max and busts you",
            state: json!({
                "you": {"alcohol": 5, "max": 15},
                "femme": {"alcohol": 0, "max": 30},
                "shelf": ["hellmouth", "hellmouth", "hellmouth"],
                "rules": {"femmesBlessing": true}
            }),
            win_now: Some(0.0),
            overkill: Some(0.0),
            bust: Some(1.0),
            draw: Some(0.0),
            require_change: false,
        },
        SelfCase {
            name: "Pukey Kiss: you never drink, so you never bust",
            state: json!({
                "you": {"alcohol": 11, "max": 15},
                "femme": {"alcohol": 0, "max": 20},
                "shelf": ["hellquila", "hellmouth", "hellmouth"],
                "hand": {"pukeyKiss": 1}
            }),
            win_now: Some(0.0),
            overkill: Some(0.0),
            bust: Some(0.0),
            draw: Some(0.0),
            require_change: false,
        },
    ];

    println!("reflux-solver {} selftest", env!("CARGO_PKG_VERSION"));
    let mut failures = 0usize;

    for case in cases {
        let input: StateInput = match serde_json::from_value(case.state) {
            Ok(v) => v,
            Err(e) => {
                println!("FAIL  {}: bad test state: {e}", case.name);
                failures += 1;
                continue;
            }
        };
        let out: SolveOutput = match api::solve(&input) {
            Ok(o) => o,
            Err(e) => {
                println!("FAIL  {}: solve error: {e}", case.name);
                failures += 1;
                continue;
            }
        };
        let mut problems: Vec<String> = Vec::new();
        if !out.ev.is_finite() || !(0.0..=1.0).contains(&out.ev) {
            problems.push(format!("EV is not in [0,1]: {}", out.ev));
        }
        let sum = out.outcomes.win_now + out.outcomes.bust + out.outcomes.draw + out.outcomes.cont;
        if !approx(sum, 1.0) {
            problems.push(format!("outcomes sum to {sum:.6}, not 1"));
        }
        if let Some(v) = case.win_now {
            if !approx(out.outcomes.win_now, v) {
                problems.push(format!("win_now {:.6} != {v:.6}", out.outcomes.win_now));
            }
        }
        if let Some(v) = case.overkill {
            if !approx(out.outcomes.overkill, v) {
                problems.push(format!("overkill {:.6} != {v:.6}", out.outcomes.overkill));
            }
        }
        if let Some(v) = case.bust {
            if !approx(out.outcomes.bust, v) {
                problems.push(format!("bust {:.6} != {v:.6}", out.outcomes.bust));
            }
        }
        if let Some(v) = case.draw {
            if !approx(out.outcomes.draw, v) {
                problems.push(format!("draw {:.6} != {v:.6}", out.outcomes.draw));
            }
        }
        if case.require_change {
            match &out.change {
                Some(c) => {
                    if !approx(c.lock_ev, out.ev) {
                        problems.push(format!("change.lock_ev {:.6} != ev {:.6}", c.lock_ev, out.ev));
                    }
                    let p: f64 = c.shelves.iter().map(|s| s.prob).sum();
                    if (p - 1.0).abs() > 0.02 {
                        problems.push(format!("change shelf odds sum to {p:.4}, not 1"));
                    }
                    if c.change_ev.is_none() && c.verdict != "none" {
                        problems.push("change_ev is None but verdict is not 'none'".to_string());
                    }
                }
                None => problems.push("change analysis missing".to_string()),
            }
        }
        if problems.is_empty() {
            println!(
                "PASS  {}  [EV {} | win now {} | bust {}]",
                case.name,
                format::pct(out.ev),
                format::pct(out.outcomes.win_now),
                format::pct(out.outcomes.bust)
            );
        } else {
            failures += 1;
            println!("FAIL  {}: {}", case.name, problems.join("; "));
        }
    }

    // Extra invariant checks on the example state with Check.
    let check_example: StateInput = serde_json::from_value(json!({
        "you": {"alcohol": 19, "max": 23},
        "femme": {"alcohol": 41, "max": 45},
        "shelf": ["hellquila", "hellmouth", "hellmouth"],
        "hand": {"check": 1}
    }))
    .unwrap();
    match api::solve(&check_example) {
        Ok(out) => {
            if out.actions.first().map(|a| a.kind.as_str()) != Some("check") {
                failures += 1;
                println!(
                    "FAIL  Check example: best first action is {:?}, expected check",
                    out.actions.first().map(|a| a.kind.as_str())
                );
            } else {
                println!("PASS  Check example: best first action is Check");
            }
        }
        Err(e) => {
            failures += 1;
            println!("FAIL  Check example: solve error: {e}");
        }
    }

    if failures == 0 {
        println!("selftest OK");
        0
    } else {
        println!("selftest FAILED ({failures} problem(s))");
        1
    }
}

fn campaign_help() {
    println!(
        "usage: reflux-solver campaign --seeds <start>:<count> [--agent <name>] [--jobs <n>]\n\
         \x20                              [--json <path|->] [--verbose] [--model <path>]\n\
         \n\
         Runs seeded 99-round Challenge campaigns on the vendored pukey-ai simulator and prints\n\
         clear rate, zero-death rate, mean round, mean LP, turns/round and decisions/episode.\n\
         Episode e uses seed start + e. When only one action is legal, the runner applies it\n\
         without asking the agent, as pukey-ai's evaluator does.\n\
         \n\
         --seeds <start>:<count>  first seed and number of episodes (for example 9200000:64)\n\
         --agent <name>           heuristic (default), random, pukey-policy, pukey-search, reflux,
         \x20                       reflux-actor, reflux-pick, reflux-trick, reflux-full,
         \x20                       reflux-search\n\
         --jobs <n>               worker threads (0 or omitted = all cores)\n\
         --json <path|->          write the full summary + per-episode results as JSON ('-' = stdout)\n\
         --verbose                print one line per episode\n\
         --model <path>           weights file for agents that use one (ignored by heuristic/random)"
    );
}

fn cmd_campaign(args: &[String]) -> i32 {
    let mut seeds_spec: Option<String> = None;
    let mut agent = "heuristic".to_string();
    let mut jobs = 0usize;
    let mut json_path: Option<String> = None;
    let mut verbose = false;
    let mut model: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let need_value = |i: usize, flag: &str| -> Option<String> {
            match args.get(i + 1) {
                Some(v) => Some(v.clone()),
                None => {
                    eprintln!("{flag} needs a value");
                    None
                }
            }
        };
        match args[i].as_str() {
            "--seeds" => match need_value(i, "--seeds") {
                Some(v) => {
                    seeds_spec = Some(v);
                    i += 2;
                }
                None => return 2,
            },
            "--agent" => match need_value(i, "--agent") {
                Some(v) => {
                    agent = v;
                    i += 2;
                }
                None => return 2,
            },
            "--jobs" => match need_value(i, "--jobs") {
                Some(v) => match v.parse::<usize>() {
                    Ok(n) => {
                        jobs = n;
                        i += 2;
                    }
                    Err(_) => {
                        eprintln!("--jobs needs a non-negative integer, got '{v}'");
                        return 2;
                    }
                },
                None => return 2,
            },
            "--json" => match need_value(i, "--json") {
                Some(v) => {
                    json_path = Some(v);
                    i += 2;
                }
                None => return 2,
            },
            "--model" => match need_value(i, "--model") {
                Some(v) => {
                    model = Some(PathBuf::from(v));
                    i += 2;
                }
                None => return 2,
            },
            "--verbose" | "-v" => {
                verbose = true;
                i += 1;
            }
            "--help" | "-h" => {
                campaign_help();
                return 0;
            }
            other => {
                eprintln!("unknown option for campaign: {other}");
                return 2;
            }
        }
    }

    let seeds = match seeds_spec {
        Some(s) => s,
        None => {
            eprintln!("campaign needs --seeds <start>:<count> (for example --seeds 9200000:64)");
            return 2;
        }
    };
    let (start, count) = match campaign::parse_seeds(&seeds) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };

    let data = match pukey_sim::GameData::load_default() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("cannot load game data: {e}");
            return 1;
        }
    };

    let summary = match campaign::run_campaign_named(
        &data,
        start,
        count,
        &agent,
        model.as_deref(),
        jobs,
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("campaign error: {e}");
            return 2;
        }
    };

    #[cfg(feature = "speed-profile")]
    campaign::profile::prof::emit(
        summary.episodes,
        summary.total_decisions,
        summary.mean_decisions,
        summary.wall_s,
    );

    if verbose {
        for ep in &summary.episodes_detail {
            println!("{}", campaign::format_episode(ep));
        }
    }

    match json_path.as_deref() {
        Some("-") => match summary.to_json() {
            Ok(s) => {
                println!("{s}");
                0
            }
            Err(e) => {
                eprintln!("{e}");
                1
            }
        },
        Some(path) => {
            let write_res = (|| -> Result<(), String> {
                let p = std::path::Path::new(path);
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)
                            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
                    }
                }
                std::fs::write(p, summary.to_json()?)
                    .map_err(|e| format!("cannot write {path}: {e}"))
            })();
            if let Err(e) = write_res {
                eprintln!("{e}");
                return 1;
            }
            println!("{}", campaign::format_summary(&summary));
            0
        }
        None => {
            println!("{}", campaign::format_summary(&summary));
            0
        }
    }
}
