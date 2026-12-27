# Rest-of-run value model — data, training and tuning kit

This folder trains the **rest-of-run value network** used by `reflux-solver` to price the future
beyond the current turn. The network predicts **P(clear the 99-round Challenge run)** from a
campaign state. The Rust runtime lives in `src/value_model.rs`; the shipped weights are
`models/value_v2.rvw` (embedded in the binary as the default model), trained on **fixed-rule
simulator** rollouts of the pukey-ai **v9-student** actor. `models/value_v1.rvw` (v8-simulator
data) is kept as history.

No TPU / XLA code is used anywhere. Training targets CUDA: a single **RTX 4070** or **Kaggle
GPU T4 x2** (DDP).

## Files

| File | Purpose |
|---|---|
| `../../src/value_model.rs` | Feature extraction (`ValueFeatures`, 72 features), MLP forward pass (`ValueNet`), `.rvw` JSON codec + checksum, embedded default loader |
| `rvw_format.py` | Python writer/reader of the `.rvw` format (exact FNV-1a 64 checksum over f32 LE weights) |
| `gen_value_data/` | Rust crate: dataset generator for the fixed-rule simulator (`vendor/pukey-sim` + `vendor/pukey-engine`), plus `check_value_model` verification binary |
| `gen_value_data_v8/` | Same generator source built against pukey-ai's v8-champion simulator/engine (used for the historical v1 dataset) |
| `train_value.py` | PyTorch CUDA trainer (presets `rtx4070`, `t4x2`, `auto`), early stopping on val Brier, exports `.rvw` |
| `parity_check.py` | numpy forward pass of a `.rvw` model for dataset rows (Rust↔Python parity helper) |
| `ddp_selftest.py` | Two-process DDP smoke test (gloo + file store, works on one machine) |
| `kaggle_dual_t4.ipynb` | Kaggle notebook for 2× T4 (`torchrun --nproc_per_node=2`, fp16 DDP) |
| `data/value_v2.meta.json` | Metadata of the shipped dataset (fixed-rule sim, v9-student actor, seeds 9700000+, 160 eps); raw rows deleted — regenerate with the command below |
| `data/gen_value_v2.log`, `data/train_value_v2.log` | Generator and trainer output for the shipped model |
| `data/value_v1.meta.json`, `data/gen_value_v1.log` | Metadata and log of the historical v1 dataset (v8 simulator, 128 eps) |

## Model

`72 -> 64 (SiLU) -> 64 (SiLU) -> 1 (sigmoid)`, **8,897 parameters** (72·64+64 + 64·64+64 + 64+1).
Output: `P(clear the remaining rounds)`. Pure-Rust inference is ~1–2 µs per state.

### Features (`reflux-v1`, `VALUE_FEATURE_DIM = 72`)

All features are normalized floats; the exact formulas are in `src/value_model.rs`
(`ValueFeatures::from_state`) with names in `VALUE_FEATURE_NAMES`.

| # | Group | Features |
|---|---|---|
| 0–19 | Run context | round/99, rounds left/99, lp/max_lp, max_lp/3, `lp==0` flag, level/20, XP progress in level, total XP/1934, coins/999, sqrt(coins/999), player max/34, base max/34, hand_limit/7, owned unique souls/41, unlocked specials/8, mean skill rank/3, sum skill ranks/30, persistent max bonus/34, alcohol consumed/1000, busts/12 |
| 20–35 | Turn & board | player alcohol ratio, player margin, Femme alcohol ratio, Femme max/258, Femme margin, gauge/3, free changes/3, turn/30, hand size/limit, Demon's Liver total/8, Bad Buzz/4, special glasses on shelf/3, intact/3, opened/3, max glass multiplier, passive free change/2 |
| 36–61 | Rules, round buffs, phase | Double, Triple, Demon's Decree, Last Call, Femme's Blessing, Trick Tax, Limit, active-rule count/4, glass ABV mult/3, round coin mult/3, round free change/3, round requirement offset/20, Fam table level/4, milestone-round flag, 6 phase one-hots (BoardReroll, TrickPhase, SelectGlass, DiscardExcess, FamRuleSuggest, SoulShop), lose-shop flag, shop offers/3, next-round alcohol bonus/20, next-round coin mult/3, next-round free change/3, round Femme penalty/20 |
| 62–71 | Active cards in hand | Check, Double-Fist, Cool Off, Demon's Blessing, Bell of Confusion, Breakthrough, Doping, Heaven or Hell, Pukey Kiss, Resetting Shot (each count/3) |

Features are computed only from `pukey_sim::ChallengeState` public fields, so the same extractor
works with the v8-champion simulator and the fixed-rule main simulator.

## Dataset

`gen_value_data` plays seeded 99-round episodes with pukey-ai's v8 actor policy (greedy, with
`--epsilon` probability of a uniform random legal action for exploration), records
`ValueFeatures` once at the start of every turn, and labels each row:

- `clear`: 1 if the episode cleared all 99 rounds, else 0
- `round_win`: 1 if the player won the round the row belongs to, else 0
- `episode`: episode index (grouped train/val split; no run appears in both sets)

Output: `<prefix>.f32` (rows × 72 f32 LE), `<prefix>.labels` (rows × 4 bytes:
`[clear u8, round_win u8, episode u16 LE]`), `<prefix>.meta.json`.

**Shipped dataset** (`data/value_v2`, generated with `gen_value_data` on the fixed-rule
simulator, log in `data/gen_value_v2.log`):

- seeds `9700000..9700159` (160 episodes), fixed-rule main simulator + **pukey-ai v9-student**
  greedy actor with `--epsilon 0.01`, 9 jobs, 277.8 s wall
- 88/160 episodes cleared (55.0%); **141,441 rows**; clear-label mean 0.744; 974,112 decisions
- Train/val split by episode: 138 train episodes (123,881 rows) / 22 val episodes (17,560 rows;
  val clear rate 0.730)

Why the v9-student actor: on the fixed-rule simulator the old v8 weights are incompatible (the
observation layout changed after v8; `tools/pukey-ref` measured 0/64 clears with v8 weights on
the main simulator). The released v9-student weights are the ones trained for the fixed-rule
rules (greedy clears ~87–94% on benchmark seeds), so the data policy is the same strong policy
our campaign agents are measured against. Probe note: v9 greedy with `--epsilon 0.05`–`0.10`
collapsed to 0/8 clears on an 8-seed probe, so v2 uses `--epsilon 0.01` (88/160 clears).

Regenerate (fixed-rule simulator; needs `reference/pukey-ai/release-v9/model.pukey`):

```powershell
cargo run --release --manifest-path tools/tune/gen_value_data/Cargo.toml -- `
  --out tools/tune/data --name value_v2 --episodes 160 --seed 9700000 --jobs 9 `
  --epsilon 0.01 --model reference/pukey-ai/release-v9/model.pukey
```

**Historical v1 dataset** (`data/value_v1`, generated with `gen_value_data_v8`, log in
`data/gen_value_v1.log`): seeds `9600000..9600127` (128 episodes), v8-champion simulator + v8
greedy actor with `--epsilon 0.05`, 48/128 cleared (37.5%), 151,652 rows, clear-label mean 0.478.
It was replaced because it did not match the fixed-rule simulator our campaign layer runs on
(the 72-feature layout is identical on both simulators).

## Training

Venv used on this machine: `tools/tune/.venv` (Python 3.14, `torch 2.11.0+cu128`, numpy 2.5.5;
see `.venv` size note below). Recreate with:

```powershell
# use your Python 3.14 install
py -3.14 -m venv tools/tune/.venv
tools/tune/.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
tools/tune/.venv/Scripts/python.exe -m pip install numpy
```

### RTX 4070 (what produced `models/value_v2.rvw`, the shipped default)

```powershell
tools/tune/.venv/Scripts/python.exe tools/tune/train_value.py `
  --data tools/tune/data/value_v2 --out models/value_v2.rvw --preset rtx4070
```

Preset `rtx4070`: CUDA, **bf16 autocast**, batch 8192, AdamW lr 3e-3, cosine schedule, weight
decay 1e-4, 24 epochs, early stopping on val Brier (patience 6), seed 1234. Whole run: **~1 s**
(24 epochs) on the RTX 4070; log in `data/train_value_v2.log`.

Result (best epoch 23 of 24, fixed-rule data):

| Metric | v2 (shipped, fixed-rule data) | v1 (history, v8-sim data) | Baseline (v2 constant clear rate) |
|---|---|---|---|
| val BCE | **0.4981** | 0.5601 | 0.5836 |
| val Brier | **0.1652** | 0.1806 | 0.1973 |
| val accuracy | **0.760** | 0.722 | — |
| val AUC | **0.754** | 0.819 | — |
| val base rate | 0.730 | 0.344 | — |

The two columns are not directly comparable: v1 was scored on v8-simulator data (base rate
0.344) and v2 on fixed-rule data (base rate 0.730). v2 is the better model for the fixed-rule
campaign our agents run on, and it beats the constant-rate baseline on Brier and BCE. Training
histories: `models/value_v2.rvw.history.json` and `models/value_v1.rvw.history.json`; metrics
are also embedded in the `metrics` block of each `.rvw` (informational; the checksum covers the
weights only).

### Kaggle dual T4

Open `kaggle_dual_t4.ipynb` in a notebook with **Accelerator = GPU T4 x2** and run the cells.
It checks `torch.cuda.device_count() == 2`, locates the repo, and runs:

```bash
torchrun --standalone --nproc_per_node=2 tools/tune/train_value.py \
    --data /kaggle/working/dgr/tools/tune/data/value_v2 \
    --out /kaggle/working/value_v2.rvw --preset t4x2
```

Preset `t4x2`: NCCL DDP, one process per T4, **fp16 autocast + GradScaler** (Turing T4 has no
bf16), batch 4096 per rank, lr 3e-3, 24 epochs, early stopping broadcast from rank 0, only rank
0 evaluates and writes the `.rvw`.

DDP code path smoke test (ran on this machine, CPU + gloo + file store, 2 processes, 3 epochs):
val Brier fell 0.2234 → 0.2015 and the checkpoint loaded in Rust with a valid checksum:

```powershell
tools/tune/.venv/Scripts/python.exe tools/tune/ddp_selftest.py `
  --data tools/tune/data/value_v1 --out tools/tune/data/ddp_selftest.rvw `
  --preset auto --device cpu --epochs 3 --batch 4096
```

The fp16 single-device path of `t4x2` was also run on the RTX 4070 (2 epochs, output loads in
Rust). A true 2-GPU run was not possible on this one-GPU machine; on Windows `torchrun` could not
open its TCPStore (PyTorch wheel without libuv), which is why `ddp_selftest.py` uses a file store.
Kaggle Linux wheels include libuv, so the notebook uses plain `torchrun`.

## Verifying a model in Rust

```powershell
cargo run --release --manifest-path tools/tune/gen_value_data/Cargo.toml --bin check_value_model -- models/value_v2.rvw
cargo test --test value_model_tests
```

`check_value_model` loads the `.rvw` through `ValueNet::load` (format + feature-spec + checksum
checks), prints `P(clear)` for four synthetic states, and can score a raw dataset row
(`--row <features.f32> <index>`). On the shipped v2 model:

| Synthetic state | P(clear) v2 | P(clear) v1 (history) |
|---|---|---|
| fresh run (round 1, lp 0, level 1) | 0.599 | 0.336 |
| mid run (round 50, lp 2/2, level 12) | 0.800 | 0.831 |
| late run (round 98, lp 3/3, full build) | 0.851 | 0.981 |
| late run (round 98, lp 0/3, fragile max, 40 coins) | 0.541 | 0.739 |

Row 12345 parity (v2): Rust logit `1.840866` / predict `0.863051` = Python (`parity_check.py`)
exactly (6 decimals); row 0: `0.401103` / `0.598953` on both sides. The loader recomputes the
FNV-1a 64 checksum over the f32 LE weights; wrong format, feature spec, version, sizes,
checksum, or non-finite weights are rejected.

`ValueNet::load_default()` uses `REFLUX_VALUE_MODEL` if set (a `.rvw` path), otherwise the model
embedded at build time from `models/value_v2.rvw`. Rebuild the crate after replacing that file.

## `.rvw` format

JSON: `format="reflux-value-net"`, `version=1`, `feature_spec="reflux-v1"`, `activation="silu"`,
`hidden1`, `hidden2`, `w1` (`[h1][72]` row-major), `b1`, `w2` (`[h2][h1]`), `b2`, `w3` (`[h2]`),
`b3`, `checksum` = FNV-1a 64 over the raw little-endian f32 bytes of `w1,b1,w2,b2,w3,b3` in that
order, optional `metrics`.

## Honest limitations

- **Off-policy, mixed-policy labels.** Rows come from fixed-rule simulator rollouts of the
  v9-student actor with ε = 0.010 random legal actions; `clear` is whether that episode cleared.
  A state's label therefore reflects the mixed policy that played it, not optimal play. The
  value is a Monte-Carlo state-value estimate, not an exact rest-of-run probability.
- **Noisy, correlated targets.** The validation split has only 22 episodes (17,560 rows) and
  clear rate 0.730; rows within an episode share the same `clear` label, so the effective sample
  size is the episode count, not the row count. Val AUC 0.754, Brier 0.165 (vs 0.197 base) is a
  modest signal, weaker than v1's 0.819 AUC on its easier, lower-base-rate split. Do not treat
  small prediction differences (a few hundredths) as reliable; the turn solver uses the value
  only where the exact turn probabilities dominate.
- **Mostly winning positions.** At a 73% base clear rate, failed runs are rare and the model sees
  fewer examples of desperate states (low LP, thin max). Predictions for very bad states are
  therefore less trustworthy.
- **Round-win label unused.** `round_win` is 0.994 on the shipped data (rounds are almost never
  lost even in failed runs), so training uses only `clear`.
- **Embedded default.** `load_default()` requires rebuilding to pick up a new
  `models/value_v2.rvw`; runtime override via `REFLUX_VALUE_MODEL` avoids that.
- **`tools/tune/.venv`** is a local ~4.4 GB folder used for training; it is not needed at
  runtime and is not kept in the repository (recreate it from the commands above).
