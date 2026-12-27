use std::process::ExitCode;

fn print_help() {
    println!(
        "reflux-solver {} - exact turn solver and live advisor for Drunken Goddess Reflux (PUKEY GODDESS SHOT TRICK)\n\
\n\
USAGE:\n\
  reflux-solver [serve] [--port N]        Start the local web UI + API on 127.0.0.1:N (default 8787)\n\
  reflux-solver solve <state.json|->     Solve a state from a JSON file or stdin (add --text for a readable report)\n\
  reflux-solver live [--pid N] [--json]  Read the live game state from the running game (read-only)\n\
  reflux-solver selftest                 Run a quick built-in sanity check\n\
  reflux-solver campaign --seeds N:M     Run seeded 99-round Challenge campaigns on the vendored simulator\n\
                                         (options: --agent heuristic|random|pukey-policy|pukey-search|reflux\n\
                                         --jobs N --json path|- --verbose --model path)\n\
  reflux-solver help | --help | -h       Show this help\n\
  reflux-solver version | --version      Show the version\n\
\n\
EXAMPLES:\n\
  reflux-solver serve\n\
  reflux-solver solve examples/turn.json --text\n\
  reflux-solver live --json\n\
  reflux-solver campaign --seeds 9200000:64 --agent heuristic --jobs 8\n",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code: i32 = match args.first().map(String::as_str) {
        None | Some("serve") => {
            let mut port: u16 = 8787;
            let mut i = 1;
            while i < args.len() {
                if args[i] == "--port" && i + 1 < args.len() {
                    port = args[i + 1].parse().unwrap_or(8787);
                    i += 2;
                } else if let Ok(p) = args[i].parse::<u16>() {
                    port = p;
                    i += 1;
                } else {
                    i += 1;
                }
            }
            match reflux_solver::server::run(port) {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("server error: {e}");
                    1
                }
            }
        }
        Some("help") | Some("--help") | Some("-h") => {
            print_help();
            0
        }
        Some("version") | Some("--version") | Some("-V") => {
            println!("reflux-solver {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Some("solve") | Some("live") | Some("selftest") | Some("campaign") => {
            reflux_solver::cli::run(&args)
        }
        Some(other) => {
            eprintln!("unknown command: {other}\n");
            print_help();
            2
        }
    };
    ExitCode::from(code as u8)
}
