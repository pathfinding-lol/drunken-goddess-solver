# tools/policy — actor policy fine-tuning (isolated from the solver crate)

Fine-tunes the pukey v9 actor (`reference/pukey-ai/release-v9/model.pukey`) on the vendored
fast simulator and judges every checkpoint with the paired 256-seed protocol against
`pukey-policy`. Design, timing and rules: [`docs/POLICY_TRAINING.md`](../../docs/POLICY_TRAINING.md).
Nothing here is imported by `src/`; the binary only sees a checkpoint through
`--agent pukey-policy --model <path.pukey>` (or any other agent that loads `.pukey` weights).

## Files

| Path | What it is |
|---|---|
| `.venv/` | Python 3.12.10 venv with `torch 2.14.1+cu130` and NumPy 2.5.5 (~3.1 GB) |
| `requirements.txt` | exact versions + the PyTorch CUDA 13.0 wheel index |
| `gpu_env.md` | install steps, versions, RTX 4070 benchmark of the policy MLP |
| `bench_gpu.py` | GPU micro-benchmark (forward + backward + AdamW step, batch 256/1024/4096) |
| `pukey_io.py` | `.pukey` reader/writer (byte-identical round trip), `replace_actor`, numpy `forward_actor` |
| `test_pukey_io.py` | round-trip + golden-state + campaign-identity tests for `pukey_io.py` |
| `PUKEY_FORMAT.md` | byte layout, header, tensor order, forward pass of the `.pukey` format |
| `gen/` | standalone Rust crate `policy_gen`: plays seeds on the simulator and writes teacher shards |
| `data/` | generated shards (`smoke/`, `smoke4/`, ...), each `obs.f16 mask.u64 act.u8 w.f32 meta.txt` |
| `policy_model.py` | PyTorch `ActorNet`, same forward pass as the Rust actor |
| `train_policy.py` | fine-tuning loop (GPU), saves a `.pukey` with only the actor tensors replaced |
| `eval_harness.py` | paired eval of any checkpoint vs `pukey-policy` on 20000 and 9200000 (exact McNemar) |
| `runs/` | trainer reports (`<tag>.json`) and eval outputs (`<tag>-<col>-<n>.json`) |
| `tmp/` | scratch directory (empty when idle) |

Checkpoints live in `models/`: `models/policy_<tag>.pukey` (base is never overwritten;
`models/policy_smoke.pukey` is the smoke-run checkpoint).

## Commands

```bash
export PATH="$HOME/.cargo/bin:$PATH"
PY=tools/policy/.venv/Scripts/python.exe

# 1. environment (once; see gpu_env.md for reinstall)
$PY tools/policy/bench_gpu.py
py -3 tools/policy/test_pukey_io.py

# 2. data: build the generator once, then write a shard
cargo build --release --manifest-path tools/policy/gen/Cargo.toml
./tools/policy/gen/target/release/policy_gen.exe --seeds 20000:4 --out tools/policy/data/smoke4 --jobs 4 --override-weight 2.0

# 3. train a tiny smoke checkpoint on the RTX 4070
$PY tools/policy/train_policy.py --data tools/policy/data/smoke4 --init reference/pukey-ai/release-v9/model.pukey \
    --out models/policy_smoke.pukey --steps 80 --batch 512 --lr 1e-4 --anchor-kl 0.05 --seed 0 \
    --report tools/policy/runs/smoke_report.json

# 4. eval a checkpoint (reuses existing run JSONs; 64 = screen, 256 = promotion)
py -3 tools/policy/eval_harness.py --ckpt models/policy_smoke.pukey --tag smoke --n 16 --jobs 6
py -3 tools/policy/eval_harness.py --ckpt models/policy_r1.pukey --tag r1 --n 256 --jobs 15
```

Acceptance rule: a checkpoint replaces the default only if it beats `pukey-policy` on **both**
columns on 256 paired seeds (64-seed screen for iterations). See
[`docs/POLICY_TRAINING.md`](../../docs/POLICY_TRAINING.md) section 4 and 8.
