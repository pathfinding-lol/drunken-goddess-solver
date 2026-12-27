# Drunken Goddess Reflux Solver

Turn solver for **Drunken Goddess Reflux** (also known as **Pukey Goddess Shot Trick**), following the Ver.1.0.2 rules (build 27430232).

![Reflux Solver web UI showing the worked example](docs/ui-screenshot.png)

## Features

- Exact turn odds, ranked moves and the best move for the state you enter, including Lock in vs Change odds.
- Runs locally and offline: no account, no network, no telemetry.
- Web UI and CLI in one binary.
- On Windows, it can also read the running game (optional, read-only).

## Quick start

### Prebuilt exe for Windows

On 64-bit Windows you can run the prebuilt exe instead of building. Download
[`reflux-solver-windows-x64.exe`](https://github.com/pathfinding-lol/drunken-goddess-solver/releases/tag/v0.1.0)
from the v0.1.0 release, rename it to `reflux-solver.exe` if you like, then run it.

It needs no files beside it: the solver models, game data and web UI are built into the exe.
Run `reflux-solver.exe` with no arguments to start the web UI at http://127.0.0.1:8787.
The release also has a `sha256.txt` checksum file.

### Build from source

To build it yourself, you need Rust (stable). Install it from <https://rustup.rs>, or run
`winget install Rustlang.Rustup`.

```powershell
cargo build --release
.\target\release\reflux-solver.exe
```

On macOS and Linux, use `./target/release/reflux-solver`. Linux needs OpenBLAS, for example
`libopenblas-dev`; macOS uses Accelerate.

Then open http://127.0.0.1:8787. The page starts with a worked example. Change the numbers,
your hand and the shelf, then press **Solve turn**. If the game is running on Windows, press
**Read from game**. On Windows, `scripts\build.ps1` and `scripts\run.ps1` do the same build
and start.

## Command line

The build puts the binary at `.\target\release\reflux-solver.exe` on Windows and
`./target/release/reflux-solver` on macOS and Linux. The commands below use the short name
`reflux-solver`. On macOS and Linux, replace it with `./target/release/reflux-solver`, for
example `./target/release/reflux-solver serve`.

```powershell
reflux-solver solve examples\turn.json --text
reflux-solver serve
reflux-solver live --json
reflux-solver live --solve
reflux-solver selftest
reflux-solver --help
```

The live reader has not been checked against a running game yet; if a value looks wrong, type
the state in by hand.

A state is a JSON object. Only `you`, `femme` and `shelf` are required:

```json
{
  "you":   { "alcohol": 19, "max": 23 },
  "femme": { "alcohol": 41, "max": 45 },
  "shelf": ["hellquila", "hellmouth", "hellmouth"],
  "hand": { "check": 1 }
}
```

Optional fields are listed in [`docs/API.md`](docs/API.md).

## Example output

```text
reflux-solver 0.1.0 - turn analysis
Round win chance: 70.3%
TOP ACTIONS
  1. Check on Left    70.3%  (Lv.1: reveals one glass)
  2. Check on Center  70.3%  (Lv.1: reveals one glass)
  3. Check on Right   70.3%  (Lv.1: reveals one glass)
  4. Proceed: pick 1 glass  46.8%
CHANGE (Lock in vs Change)
  verdict: LOCK IN  (lock in 70.3% vs change 69.9%)
```

Docs: [Rules](docs/RULES.md), [API](docs/API.md) and [Live reader](docs/LIVE_READING.md).

## Credits

- **[AcrylicShrimp/pukey-ai](https://github.com/AcrylicShrimp/pukey-ai)** (MIT OR Apache-2.0):
  decoded rules, data tables and the simulator crates in `vendor/`.
- **[Inter](https://github.com/rsms/inter)** (SIL Open Font License 1.1): the bundled UI font
  (`ui/fonts/inter-variable.woff2`); licence text in
  [`licences/OFL-1.1.txt`](licences/OFL-1.1.txt).
- **Drunken Goddess Reflux / PUKEY GODDESS SHOT TRICK** © Alliance Arts / WHO YOU. This is an
  unofficial fan-made tool.

## License

MIT, see [LICENSE](LICENSE).
