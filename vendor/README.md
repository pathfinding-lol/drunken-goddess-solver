# Vendored pukey-ai crates

This folder holds copies of three pure-Rust crates from
**[AcrylicShrimp/pukey-ai](https://github.com/AcrylicShrimp/pukey-ai)**, used with credit under the
upstream license (**MIT OR Apache-2.0**, declared in the upstream README and `Cargo.toml`; the
upstream repository ships no separate license file). See [`../NOTICE`](../NOTICE) for attribution.

Source: `main` branch, commit `3c5293d` ("Fix 6 Ver.1.0.2 simulator discrepancies from Issue #1",
2026-12-23). Upstream reference clones and the official release weights (`model.pukey`, from the
`v8-champion` and `v9-student` GitHub releases) are not included in this repository; local copies
under `reference/pukey-ai/` are ignored by git and used for offline comparison.

| Crate | Upstream path | What it does here |
|---|---|---|
| `pukey-sim` | `crates/pukey-sim` | Pure-Rust 99-round Challenge simulator (`ChallengeState`), exact glass-belief tracker, observation encoder (398 floats), action space (48 actions), data loader and deterministic RNG. Used by `reflux-solver`'s campaign layer and by the baseline harness. |
| `pukey-engine` | `crates/pukey-engine` | LibTorch-free pure-Rust CPU inference for the `.pukey` weight format, the 4-head critic / actor forward passes, and Belief Expectimax Search (`search.rs`) plus the advisor session. Used by the baseline harness and for critic/actor values. |
| `pukey-blas` | `crates/pukey-blas` | Small BLAS shim: CBLAS on macOS (Accelerate) / Linux (OpenBLAS), pure-Rust tiled FMA fallback on Windows. |

## Local changes

- **`pukey-sim`, `pukey-blas` code**: unchanged from upstream commit `3c5293d`.
- **`pukey-engine/src/cpu_infer.rs`**: modified by this project (bruhger12 / reflux-solver):
  added exact hardware-FMA matvec helpers and split (high/low) weight packing, the batched
  same-order critic forward (`infer_critic_batch_same_order`), AVX2/FMA input split and vector
  SiLU, and exactness tests. All other `pukey-engine` source files are unchanged.
- **`Cargo.toml`**: each crate has a standalone manifest (explicit edition 2024, license,
  dependency versions and path dependencies) instead of `workspace = true` inheritance, so the
  crates build inside this project without pulling in upstream's LibTorch/CUDA crates.
- `pukey-sim`'s `GameData::load_embedded()` reads `data/*.json` from this project's `data/`
  folder through its existing relative `include_str!` paths; the JSON content matches upstream.

## Not vendored

- `pukey-ai` (training: PPO/PVI, `tch-rs`/LibTorch, CUDA kernels) — training code needs LibTorch
  and a CUDA toolkit; it is not needed to run the released v8 weights.
- `pukey-extract`, `pukey-helper` — game-file extraction and the in-game UE4SS mod hook. This
  project never modifies or injects into the game.

## Baseline copies of the v8 tag

To reproduce the published v8 numbers locally, `tools/pukey-ref/engines/` holds copies of the
same three crates taken from the `v8-champion` tag (`pukey-sim-v8`, `pukey-engine-v8`,
`pukey-blas-v8`). They differ from the vendored main crates only in the manifest version suffix
(`0.1.0-v8`), so one harness binary can link both engines without a lockfile name collision.
