# GPU Python environment for policy training

Created 2026-12-23.

## What is installed

| Item | Value |
|---|---|
| Venv | `tools/policy/.venv` (Python 3.12.10, Windows x86_64, ~3.1 GB) |
| PyTorch | `2.14.1+cu130` (wheel index `https://download.pytorch.org/whl/cu130`) |
| CUDA runtime in torch | 13.0 (driver CUDA UMD 13.4, no `nvcc` needed) |
| NumPy | 2.5.5 |
| GPU | NVIDIA GeForce RTX 4070, 12282 MiB total (about 11 GB free when measured) |

`torch.cuda.is_available()` is `True`; a GPU matmul + backward was run to confirm CUDA works.

## How to run

```bash
tools/policy/.venv/Scripts/python.exe tools/policy/bench_gpu.py
tools/policy/.venv/Scripts/python.exe tools/policy/train_policy.py ...
```

Reinstall from scratch:

```bash
py -3.12 -m venv tools/policy/.venv
tools/policy/.venv/Scripts/python.exe -m pip install -r tools/policy/requirements.txt
```

## Benchmark: policy MLP 398 -> 256 -> 128 -> 48 (SiLU, float32)

`tools/policy/bench_gpu.py`, 100 steps per batch size, warmup 20, AdamW + masked
cross-entropy on a random 48-way target, forward + backward + step:

| Batch | ms/step | samples/s | Peak allocated |
|---:|---:|---:|---:|
| 256 | 1.12 | 229,040 | 19.7 MiB |
| 1024 | 1.09 | 942,734 | 24.3 MiB |
| 4096 | 1.13 | 3,617,387 | 43.2 MiB |

Forward only (eval, no grad):

| Batch | ms | samples/s |
|---:|---:|---:|
| 1 | 0.092 | 10,924 |
| 4096 | 0.195 | 20,960,252 |

Reading: the GPU is far from the limit at this model size. At batch 1024-4096 a
train step is ~1.1 ms, so one pass over 1,000,000 decisions (244 steps at batch
4096) is about 0.3 s of GPU time; the wall time of a real run will be set by
data generation (CPU simulation), not by the optimizer step. Batch 1 forward is
0.1 ms, but the CPU simulator remains the source of training data.
