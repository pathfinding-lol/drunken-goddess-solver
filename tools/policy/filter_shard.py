"""Build an override-heavy training shard from policy_gen shards (keeps the shard format).

Rows with w > 1.0 (teacher override rows) are repeated --override-mult times; the other rows
are kept with probability --other-frac. Output dir: obs.f16, mask.u64, act.u8, w.f32, meta.txt
(loadable by tools/policy/train_policy.py --data).

Usage:
  py -3 tools/policy/filter_shard.py --data tools/policy/data/heldout_a1 tools/policy/data/heldout_a2 \
      --out tools/policy/data/ovmix_a --override-mult 4 --other-frac 0.15 --seed 0
"""
import argparse
import os
import sys

import numpy as np


def load_meta(d):
    meta = {}
    with open(os.path.join(d, "meta.txt")) as f:
        for line in f:
            if "=" in line:
                k, v = line.strip().split("=", 1)
                meta[k] = v
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="input shard dirs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--override-mult", type=int, default=4)
    ap.add_argument("--other-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    idx_parts = []
    n_in = 0
    n_ov = 0
    for d in args.data:
        meta = load_meta(d)
        n = int(meta["n"])
        obs_dim = int(meta.get("obs_dim", 398))
        w = np.fromfile(os.path.join(d, "w.f32"), dtype="<f4")
        if w.shape[0] != n:
            raise SystemExit(f"{d}: w.f32 has {w.shape[0]} rows, meta says {n}")
        ov = np.nonzero(w > 1.0)[0]
        other = np.nonzero(w <= 1.0)[0]
        keep_other = other[rng.random(other.shape[0]) < args.other_frac]
        parts = [np.tile(ov, args.override_mult), keep_other]
        idx_parts.append((d, np.concatenate(parts), obs_dim))
        n_in += n
        n_ov += ov.shape[0]
    os.makedirs(args.out, exist_ok=True)
    # stream the selected rows shard by shard
    obs_f = open(os.path.join(args.out, "obs.f16"), "wb")
    mask_f = open(os.path.join(args.out, "mask.u64"), "wb")
    act_f = open(os.path.join(args.out, "act.u8"), "wb")
    w_f = open(os.path.join(args.out, "w.f32"), "wb")
    n_out = 0
    n_ov_out = 0
    for d, idx, obs_dim in idx_parts:
        # shuffle within the shard, deterministically
        rng.shuffle(idx)
        obs = np.memmap(os.path.join(d, "obs.f16"), dtype="<f2", mode="r").reshape(-1, obs_dim)
        mask = np.fromfile(os.path.join(d, "mask.u64"), dtype="<u8")
        act = np.fromfile(os.path.join(d, "act.u8"), dtype=np.uint8)
        w = np.fromfile(os.path.join(d, "w.f32"), dtype="<f4")
        sel = np.sort(idx)
        obs[sel].tofile(obs_f)
        mask[sel].tofile(mask_f)
        act[sel].tofile(act_f)
        w[sel].tofile(w_f)
        n_out += int(sel.shape[0])
        n_ov_out += int((w[sel] > 1.0).sum())
    for f in (obs_f, mask_f, act_f, w_f):
        f.close()
    w_max = float(np.max(np.fromfile(os.path.join(args.data[0], "w.f32"), dtype="<f4")))
    with open(os.path.join(args.out, "meta.txt"), "w") as f:
        f.write(f"version=1\nn={n_out}\nepisodes=0\nsource={','.join(args.data)}\nobs_dim=398\nnum_actions=48\n")
        f.write(f"overrides={n_ov_out}\noverride_weight={w_max:g}\noverride_mult={args.override_mult}\nother_frac={args.other_frac}\nseed={args.seed}\n")
        f.write(f"input_rows={n_in}\ninput_overrides={n_ov}\n")
    print(f"FILTER out={args.out} rows={n_out} overrides={n_ov_out} ({100.0 * n_ov_out / max(n_out, 1):.1f}%) input_rows={n_in} input_overrides={n_ov}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
