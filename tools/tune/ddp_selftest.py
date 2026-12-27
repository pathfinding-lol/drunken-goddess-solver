#!/usr/bin/env python3
"""Two-process DDP smoke test for train_value.py that runs on a single machine.

Uses torch.multiprocessing.spawn + gloo + a file-store rendezvous (no NCCL, no TCPStore/libuv),
so it works on Windows CPU as well as Linux. It exercises the exact same DDP code path as the
Kaggle dual-T4 preset (DDP wrap, gradient averaging, rank-0 evaluation, early-stop broadcast,
rank-0 checkpoint write).

Example:
  tools/tune/.venv/Scripts/python.exe tools/tune/ddp_selftest.py \
      --data tools/tune/data/value_v1 --out tools/tune/data/ddp_selftest.rvw \
      --preset auto --device cpu --epochs 2 --batch 4096
"""
import os
import sys
import tempfile

import torch.multiprocessing as mp


def worker(rank: int, world: int, argv: list, init_file: str) -> None:
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["REFLUX_DDP_INIT_FILE"] = init_file
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.argv = [sys.argv[0]] + argv
    import train_value
    train_value.main()


def main() -> int:
    argv = sys.argv[1:]
    world = 2
    init_file = os.path.join(tempfile.gettempdir(), f"reflux_ddp_selftest_{os.getpid()}")
    if os.path.exists(init_file):
        os.remove(init_file)
    try:
        mp.spawn(worker, args=(world, argv, init_file), nprocs=world, join=True)
    finally:
        for suffix in ("", ".lock"):
            try:
                os.remove(init_file + suffix)
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
