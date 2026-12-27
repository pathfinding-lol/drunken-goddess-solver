# Provenance: vendored `pukey-sim`

- **Upstream:** [AcrylicShrimp/pukey-ai](https://github.com/AcrylicShrimp/pukey-ai),
  `crates/pukey-sim/` from the `main` branch at commit
  `3c5293d` ("Fix 6 Ver.1.0.2 simulator discrepancies from Issue #1", 2026-12-23).
- **License:** MIT OR Apache-2.0, as declared in the upstream `README.md` and `Cargo.toml`
  (the upstream repository declares the dual license but does not commit a `LICENSE` file).
  Used here under those terms, with credit. See the top-level `NOTICE`.
- **What it is:** the pure-Rust 99-round Challenge Mode simulator, exact analytical belief tracker
  (`BoardBelief`), observation encoder (`OBS_DIM = 398`), action space (`NUM_ACTIONS = 48`),
  deterministic RNG and loader for the clean numeric tables in `data/*.json`.
- **Local changes:** `Cargo.toml` only (standalone package metadata and explicit dependency
  versions instead of workspace inheritance). The source files under `src/` are unchanged.
- **Data tables:** `GameData::load_default()` reads `data/*.json` from the current directory, then
  from this project's `data/` directory; `load_embedded()` compiles the same six files in from
  this project's `data/` directory (`include_str!("../../../data/*.json")`). The files are
  content-identical to pukey-ai's `main` branch tables (whitespace differs).
- **Not vendored here:** pukey-ai's neural training code (`pukey-ai` crate, `tch-rs`/LibTorch,
  CUDA kernels). Only the pure-Rust simulator and the LibTorch-free CPU engine are reused.
