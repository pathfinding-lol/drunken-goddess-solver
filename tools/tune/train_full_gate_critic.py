"""Train the full-size gate critic (`REFLUX_GATE_CRITIC=2`).

Data: `REFLUX_GATE_ROOT_DUMP=<prefix>` full-critic pick-gate run, one fixed record per exact
compare in `<prefix>.root.bin`: root obs f32[398], slot_a u32, slot_b u32, k u32, exact diff
f64 (mean U(slot A) - U(slot B)), result u8 (exact diff >= 0), episode u32.

Model: action-conditioned MLP `401 -> 256 -> 256 -> 256 -> 256 -> 1` (width 256, four hidden
layers), input = root obs + slot one-hot (0..2). Input standardization is folded into the
first layer on export. Loss = MSE on the exact U margin + ranking (softplus) loss on the
exact compare result for non-ties. Episode split ep % 6 == 5 is validation.
"""
from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_DIM = 398
IN_DIM = OBS_DIM + 3
REC_BYTES = OBS_DIM * 4 + 4 + 4 + 4 + 8 + 1 + 4  # 1617


def load_data(prefix: str):
    p = Path(prefix)
    raw = np.fromfile(str(p) + ".root.bin", dtype=np.uint8)
    if raw.size == 0 or raw.size % REC_BYTES != 0:
        raise SystemExit(f"{p}.root.bin: size {raw.size} not multiple of {REC_BYTES}")
    n = raw.size // REC_BYTES
    raw = raw.reshape(n, REC_BYTES)
    obs = np.ascontiguousarray(raw[:, : OBS_DIM * 4]).view("<f4").reshape(n, OBS_DIM).copy()
    off = OBS_DIM * 4
    sa = np.ascontiguousarray(raw[:, off : off + 4]).view("<u4").reshape(n).astype(np.int64) + 0
    sb = np.ascontiguousarray(raw[:, off + 4 : off + 8]).view("<u4").reshape(n).astype(np.int64)
    k = np.ascontiguousarray(raw[:, off + 8 : off + 12]).view("<u4").reshape(n).astype(np.int64)
    diff = np.ascontiguousarray(raw[:, off + 12 : off + 20]).view("<f8").reshape(n).astype(np.float64)
    result = raw[:, off + 20].astype(np.int64)
    ep = np.ascontiguousarray(raw[:, off + 21 : off + 25]).view("<u4").reshape(n).astype(np.int64)
    off2 = off + 25
    del k, off2
    return obs, sa, sb, diff, result, ep


def make_x(obs, slots, mean_x, std_x, means, stds):
    """Action-conditioned observation: global | selected slot | other 2 slots | offers | action one-hot."""
    n = obs.shape[0]
    x = np.zeros((n, IN_DIM), dtype=np.float64)
    x[:, :182] = obs[:, :182]
    slots = slots.astype(np.int64)
    rows = np.arange(n)
    for i in range(24):
        x[rows, 182 + i] = obs[rows, 182 + 24 * slots + i]
    other = np.stack([(slots + 1) % 3, (slots + 2) % 3], axis=1)
    for oi in range(2):
        for i in range(24):
            x[rows, 206 + 24 * oi + i] = obs[rows, 182 + 24 * other[:, oi] + i]
    x[:, 254:398] = obs[:, 254:398]
    x[:, :OBS_DIM] = (x[:, :OBS_DIM] - mean_x[:, :OBS_DIM]) / std_x[:, :OBS_DIM]
    x[rows, OBS_DIM + slots] = 1.0
    return x.astype(np.float32)


def write_fgc(path: str, dims: list[int], layers: list[np.ndarray]):
    payload = bytearray(b"FGC1" + struct.pack("<I", len(dims) - 1))
    for d in dims:
        payload += struct.pack("<I", d)
    for arr in layers:
        payload += np.ascontiguousarray(arr, dtype="<f4").tobytes()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="models/full_gate_critic.fgc")
    ap.add_argument("--metrics", default="tools/policy/runs/t1cost/full_gate_train_metrics.json")
    ap.add_argument("--epochs", type=int, default=900)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--rank-weight", type=float, default=1.0)
    ap.add_argument("--rank-temp", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--val-mod", type=int, default=6)
    ap.add_argument("--val-rem", type=int, default=5)
    ap.add_argument("--patience", type=int, default=350)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()
    parts = [load_data(p.strip()) for p in args.data.split(",") if p.strip()]
    if len(parts) == 1:
        obs, sa, sb, diff, result, ep = parts[0]
    else:
        obs = np.concatenate([x[0] for x in parts])
        sa = np.concatenate([x[1] for x in parts])
        sb = np.concatenate([x[2] for x in parts])
        diff = np.concatenate([x[3] for x in parts])
        result = np.concatenate([x[4] for x in parts])
        ep = np.concatenate([x[5] + 100000 * i for i, x in enumerate(parts)])
    eps = np.unique(ep)
    val_eps = eps[(eps % args.val_mod) == args.val_rem]
    val_mask = np.isin(ep, val_eps)
    tr = np.flatnonzero(~val_mask)
    va = np.flatnonzero(val_mask)
    if len(tr) < 100 or len(va) < 50:
        raise SystemExit(f"bad split train={len(tr)} val={len(va)}")
    mean_obs = obs[tr].mean(axis=0, keepdims=True)
    std_obs = np.maximum(obs[tr].std(axis=0, keepdims=True), 1e-6)
    mean_act = np.zeros((1, 3), dtype=np.float64)
    std_act = np.ones((1, 3), dtype=np.float64)
    mean_x = np.concatenate([mean_obs, mean_act], axis=1)
    std_x = np.concatenate([std_obs, std_act], axis=1)

    dev = torch.device(args.device)
    Xa = torch.from_numpy(make_x(obs[tr], sa[tr], mean_obs, std_obs, None, None)).to(dev)
    Xb = torch.from_numpy(make_x(obs[tr], sb[tr], mean_obs, std_obs, None, None)).to(dev)
    Ya = torch.from_numpy(diff[tr].astype(np.float32)).to(dev)
    Ra = torch.from_numpy(result[tr].astype(np.float32)).to(dev)
    nontie = torch.from_numpy((np.abs(diff[tr]) > 1e-12).astype(np.float32)).to(dev)
    Xva = torch.from_numpy(make_x(obs[va], sa[va], mean_obs, std_obs, None, None)).to(dev)
    Xvb = torch.from_numpy(make_x(obs[va], sb[va], mean_obs, std_obs, None, None)).to(dev)
    Yva = diff[va].astype(np.float64)
    Rva = result[va].astype(np.int64)
    nval = len(va)

    hidden = 256
    dims = [IN_DIM, hidden, hidden, hidden, hidden, 1]
    mods = []
    for li in range(5):
        if li > 0:
            mods.append(nn.Dropout(args.dropout))
        mods.append(nn.Linear(IN_DIM if li == 0 else hidden, 1 if li == 4 else hidden))
        if li < 4:
            mods.append(nn.SiLU())
    model = nn.Sequential(*mods).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = {"mse": 1e30, "agree": -1.0, "epoch": -1, "state": None}
    history = []
    t1 = time.time()

    def evaluate():
        model.eval()
        with torch.no_grad():
            pa = model(Xva).reshape(-1)
            pb = model(Xvb).reshape(-1)
            pred = (pa - pb).cpu().numpy().astype(np.float64)
        mse = float(np.mean((pred - Yva) ** 2))
        agree = float(np.mean((pred >= 0.0) == (Rva == 1)))
        return pred, mse, agree

    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        pred_tr = (model(Xa) - model(Xb)).reshape(-1)
        mse = F.mse_loss(pred_tr, Ya)
        sign = torch.where(Ra > 0.5, 1.0, -1.0)
        rank = F.softplus(-sign * pred_tr / args.rank_temp).mean() * args.rank_temp
        loss = mse + args.rank_weight * (rank * nontie).sum() / nontie.sum().clamp(min=1.0)
        loss.backward()
        opt.step()
        sched.step()
        if epoch % 10 == 0 or epoch == args.epochs:
            pred, vmse, vagree = evaluate()
            history.append({"epoch": epoch, "val_mse": vmse, "val_agree": vagree,
                            "train_mse": float(mse.item())})
            if vmse < best["mse"] - 1e-7:
                best = {"mse": vmse, "agree": vagree, "epoch": epoch,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            if epoch - best["epoch"] > args.patience:
                break

    model.load_state_dict(best["state"])
    pred_va, vmse, vagree = evaluate()
    # Confidence-margin table on held-out episodes: agreement when |pred| >= threshold.
    thresholds = [0.0, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0]
    conf = []
    for th in thresholds:
        sel = np.abs(pred_va) >= th
        if sel.sum() == 0:
            conf.append({"thresh": th, "coverage": 0.0, "agree": None, "n": 0})
        else:
            conf.append({"thresh": th, "coverage": float(sel.mean()),
                         "agree": float(np.mean((pred_va[sel] >= 0.0) == (Rva[sel] == 1))),
                         "n": int(sel.sum())})

    # Export with standardization folded into the first layer.
    layers_t = [m for m in model if isinstance(m, nn.Linear)]
    sx = std_x.reshape(-1).astype(np.float64)
    mx = mean_x.reshape(-1).astype(np.float64)
    l1, l3, l5, l7, l9 = layers_t
    w1_eff = l1.weight.detach().cpu().numpy().astype(np.float64) / sx[None, :]
    b1_eff = l1.bias.detach().cpu().numpy().astype(np.float64) - w1_eff @ mx
    export = [
        w1_eff.astype(np.float32), b1_eff.astype(np.float32),
        l3.weight.detach().cpu().numpy().astype(np.float32),
        l3.bias.detach().cpu().numpy().astype(np.float32),
        l5.weight.detach().cpu().numpy().astype(np.float32),
        l5.bias.detach().cpu().numpy().astype(np.float32),
        l7.weight.detach().cpu().numpy().astype(np.float32),
        l7.bias.detach().cpu().numpy().astype(np.float32),
        l9.weight.detach().cpu().numpy().astype(np.float32),
        l9.bias.detach().cpu().numpy().astype(np.float32),
    ]
    write_fgc(args.out, dims, export)
    metrics = {
        "data": str(args.data), "out": args.out, "param_count": int(n_params),
        "full_critic_params": 782733,
        "param_percent_of_full_critic": round(100.0 * n_params / 782733, 3),
        "dims": dims, "rows": int(len(diff)), "episodes": int(len(eps)),
        "split": {"val_episodes": int(len(val_eps)), "train_compares": int(len(tr)),
                  "val_compares": int(len(va))},
        "best_epoch": int(best["epoch"]), "val_mse": vmse, "val_agree": vagree,
        "val_exact_tie_frac": float(np.mean(np.abs(Yva) <= 1e-12)),
        "confidence_val": conf,
        "train_seconds": round(time.time() - t1, 2),
        "config": {"epochs": args.epochs, "lr": args.lr, "wd": args.weight_decay,
                   "rank_weight": args.rank_weight, "rank_temp": args.rank_temp,
                   "seed": args.seed},
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, indent=2) + "\n")
    Path(str(Path(args.metrics).with_suffix(".history.json"))).write_text(json.dumps(history, indent=1) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"total seconds {time.time() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
