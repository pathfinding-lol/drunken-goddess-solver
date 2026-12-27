"""Benchmark the policy MLP shape (398 -> 256 -> 128 -> 48, SiLU) on the GPU.

Run: tools/policy/.venv/Scripts/python.exe tools/policy/bench_gpu.py
"""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_DIM = 398
NUM_ACTIONS = 48
HIDDEN = (256, 128)


def make_model():
    return nn.Sequential(
        nn.Linear(OBS_DIM, HIDDEN[0]),
        nn.SiLU(),
        nn.Linear(HIDDEN[0], HIDDEN[1]),
        nn.SiLU(),
        nn.Linear(HIDDEN[1], NUM_ACTIONS),
    )


def sync():
    torch.cuda.synchronize()


def train_step_bench(batch, steps=100, warmup=20):
    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = make_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(batch, OBS_DIM, device=dev)
    y = torch.randint(0, NUM_ACTIONS, (batch,), device=dev)
    mask = torch.ones(batch, NUM_ACTIONS, dtype=torch.bool, device=dev)

    def step():
        logits = model(x)
        logits = logits.masked_fill(~mask, float("-inf"))
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for _ in range(warmup):
        step()
    sync()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    sync()
    dt = (time.perf_counter() - t0) / steps
    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return dt * 1000.0, batch / dt, peak_mb


def forward_bench(batch, steps=200, warmup=20):
    dev = torch.device("cuda")
    model = make_model().to(dev).eval()
    x = torch.randn(batch, OBS_DIM, device=dev)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        sync()
        t0 = time.perf_counter()
        for _ in range(steps):
            model(x)
        sync()
        dt = (time.perf_counter() - t0) / steps
    return dt * 1000.0, batch / dt


def batch1_latency(steps=500):
    dev = torch.device("cuda")
    model = make_model().to(dev).eval()
    x = torch.randn(1, OBS_DIM, device=dev)
    with torch.no_grad():
        for _ in range(50):
            model(x)
        sync()
        t0 = time.perf_counter()
        for _ in range(steps):
            model(x)
        sync()
        dt = (time.perf_counter() - t0) / steps
    return dt * 1000.0


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    free, total = torch.cuda.mem_get_info()
    print(f"torch {torch.__version__}  cuda {torch.version.cuda}  gpu {torch.cuda.get_device_name(0)}")
    print(f"VRAM free {free / 2**20:.0f} MiB of {total / 2**20:.0f} MiB")
    print(f"model params: {sum(p.numel() for p in make_model().parameters()):,}")
    print()
    print("train step (AdamW + masked cross-entropy, float32):")
    print(f"{'batch':>6} {'ms/step':>9} {'samples/s':>12} {'peak MiB':>9}")
    for b in (256, 1024, 4096):
        ms, sps, peak = train_step_bench(b)
        print(f"{b:>6} {ms:>9.3f} {sps:>12,.0f} {peak:>9.1f}")
    print()
    print("forward only (eval, no grad):")
    for b in (1, 4096):
        ms, sps = forward_bench(b)
        print(f"  batch {b:>5}: {ms:>8.4f} ms  {sps:>12,.0f} samples/s")
    ms1 = batch1_latency()
    print(f"  batch     1 latency (single stream): {ms1:.3f} ms")


if __name__ == "__main__":
    main()
