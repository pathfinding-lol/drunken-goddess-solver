"""Train the compact critic used only by the pick gate (`REFLUX_GATE_CRITIC`).

Data comes from a `REFLUX_GATE_DUMP=<prefix>` run on 500000:256 (K=4 pick gate):
- `<prefix>.bin`: fixed-width rows, one per full-critic gate evaluation:
  obs f32[398], full heads f32[4] (v_rounds, v_round, p_clear, p_nd), p_nd flag u8, episode u32
  (row bytes = 398*4 + 4*4 + 1 + 4 = 1613).
- `<prefix>.cmps.jsonl`: one JSON line per pick compare: `{"ep", "k", "a", "b", "seed",
  "legs": [[pair, side, row, constant], ...]}` where `row = 4294967295` means a terminal leg
  whose score is just `constant`; otherwise leg score = compact utility(row) + constant.

Model: MLP 398 -> h1 (SiLU) -> h2 (SiLU) -> 2, outputs are the full-critic utility without and
with the `6 * p_nd` term:
  U0 = 5*v_round + 0.5*v_rounds + 25*p_clear
  U1 = U0 + 6*p_nd
Loss = MSE on U0/U1 plus MSE on the per-compare CRN mean difference (replayed from the dumped
legs). Split by episode (episode % 6 == 5 is validation). Early stop on validation top-1 pick
agreement, then lower validation compare-diff MSE. Exports the compact `.gcm` binary
(`GCM1`, little-endian f32, row-major linear weights) used by `src/campaign/gate_critic.rs`.

Usage:
  tools/policy/.venv/Scripts/python.exe tools/tune/train_gate_critic.py \
      --data tools/policy/data/gatecritic-500000-256 \
      --out models/gate_critic.gcm \
      --metrics tools/policy/runs/gatecritic/train-metrics.json \
      --h1 152 --h2 108 --epochs 1500 --lr 2e-3 --patience 500 \
      --compare-weight 0.5 --rank-weight 1.0 --rank-temp 0.02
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

OBS_DIM = 398
ROW_BYTES = OBS_DIM * 4 + 16 + 1 + 4
W_ROUND = 5.0
W_ROUNDS = 0.5
W_CLEAR = 25.0
W_ND = 6.0
TERMINAL_ROW = 0xFFFFFFFF
FULL_CRITIC_PARAMS = 782_733


def load_dump(prefix: str):
    p = Path(prefix)
    raw = np.fromfile(str(p) + ".bin", dtype=np.uint8)
    if raw.size % ROW_BYTES != 0:
        raise SystemExit(f"{p}.bin: size {raw.size} not a multiple of {ROW_BYTES}")
    n = raw.size // ROW_BYTES
    raw = raw.reshape(n, ROW_BYTES)
    obs = np.ascontiguousarray(raw[:, : OBS_DIM * 4]).view("<f4").reshape(n, OBS_DIM).copy()
    heads = (
        np.ascontiguousarray(raw[:, OBS_DIM * 4 : OBS_DIM * 4 + 16])
        .view("<f4")
        .reshape(n, 4)
        .copy()
    )
    pnd = raw[:, OBS_DIM * 4 + 16].astype(np.float32).copy()
    ep = (
        np.ascontiguousarray(raw[:, OBS_DIM * 4 + 17 : ROW_BYTES])
        .view("<u4")
        .reshape(n)
        .astype(np.int64)
        .copy()
    )
    vrds = heads[:, 0].astype(np.float64)
    vr = heads[:, 1].astype(np.float64)
    pc = heads[:, 2].astype(np.float64)
    pn = heads[:, 3].astype(np.float64)
    base = W_ROUND * vr + W_ROUNDS * vrds + W_CLEAR * pc
    u0 = base.astype(np.float32)
    u1 = (base + W_ND * pn).astype(np.float32)

    cmps = []
    with open(str(p) + ".cmps.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            legs = sorted(d["legs"], key=lambda x: (x[0], x[1]))
            k = int(d["k"])
            if len(legs) != 2 * k:
                raise SystemExit(f"compare with len(legs)={len(legs)} != 2*k={2 * k}")
            rows = np.full((k, 2), -1, dtype=np.int64)
            cons = np.zeros((k, 2), dtype=np.float32)
            for pair, side, row, const in legs:
                pair = int(pair)
                side = int(side)
                row = int(row)
                rows[pair, side] = -1 if row == TERMINAL_ROW else row
                cons[pair, side] = float(const)
            full_score = np.zeros((k, 2), dtype=np.float64)
            for side in (0, 1):
                r = rows[:, side]
                critic = np.zeros(k, dtype=np.float64)
                valid = r >= 0
                if np.any(valid):
                    rr = r[valid]
                    critic[valid] = base[rr] + W_ND * pn[rr] * pnd[rr]
                full_score[:, side] = critic + cons[:, side].astype(np.float64)
            full_diff = float(np.mean(full_score[:, 0] - full_score[:, 1]))
            cmps.append(
                {
                    "ep": int(d["ep"]),
                    "k": k,
                    "full_diff": full_diff,
                    "rows": rows,
                    "cons": cons,
                }
            )
    if not cmps:
        raise SystemExit("no compares in dump")
    kset = {c["k"] for c in cmps}
    if kset != {4}:
        raise SystemExit(f"expected K=4 compares, got {sorted(kset)}")
    return obs, u0, u1, pnd, ep, cmps


def build_arrays(obs, u0, u1, pnd, ep, cmps, val_mod: int, val_rem: int):
    eps = np.unique(ep)
    val_eps = eps[(eps % val_mod) == val_rem]
    val_row_mask = np.isin(ep, val_eps)
    cmp_ep = np.array([c["ep"] for c in cmps], dtype=np.int64)
    cmp_val = np.isin(cmp_ep, val_eps)
    for c, is_val in zip(cmps, cmp_val):
        rows = c["rows"]
        valid = rows >= 0
        if np.any(valid) and not np.all(val_row_mask[rows[valid]] == is_val):
            raise SystemExit("compare mixes train and val rows")
    return val_eps, val_row_mask, cmp_val


def numpy_agreement(pred_mode: np.ndarray, full_diff: np.ndarray, cmps, indices, row_map):
    scores = np.zeros((len(indices), 4, 2), dtype=np.float64)
    for ci, idx in enumerate(indices):
        rows = cmps[idx]["rows"]
        cons = cmps[idx]["cons"]
        valid = rows >= 0
        leg = cons.astype(np.float64).copy()
        if np.any(valid):
            leg[valid] += pred_mode[row_map[rows[valid]]]
        scores[ci] = leg
    comp_diff = np.mean(scores[:, :, 0] - scores[:, :, 1], axis=1)
    fd = np.asarray(full_diff)[indices]
    full_pick = fd >= 0.0
    comp_pick = comp_diff >= 0.0
    agree = full_pick == comp_pick
    return agree, comp_diff


def write_gcm(path: str, h1: int, h2: int, layers: list[np.ndarray]):
    payload = bytearray(b"GCM1" + struct.pack("<4I", OBS_DIM, h1, h2, 2))
    for arr in layers:
        payload += np.ascontiguousarray(arr, dtype="<f4").tobytes()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="models/gate_critic.gcm")
    ap.add_argument("--metrics", default="tools/policy/runs/gatecritic/train-metrics.json")
    ap.add_argument("--h1", type=int, default=152)
    ap.add_argument("--h2", type=int, default=108)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--compare-weight", type=float, default=0.5)
    ap.add_argument("--rank-weight", type=float, default=1.0)
    ap.add_argument("--rank-temp", type=float, default=0.02)
    ap.add_argument("--val-mod", type=int, default=6)
    ap.add_argument("--val-rem", type=int, default=5)
    ap.add_argument("--patience", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if not torch.cuda.is_available() and args.device == "cuda":
        raise SystemExit("CUDA is not available")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t_start = time.time()

    obs, u0, u1, pnd, ep, cmps = load_dump(args.data)
    n_rows = obs.shape[0]
    val_eps, val_row_mask, cmp_val = build_arrays(
        obs, u0, u1, pnd, ep, cmps, args.val_mod, args.val_rem
    )
    train_row_mask = ~val_row_mask
    train_rows = np.flatnonzero(train_row_mask)
    val_rows = np.flatnonzero(val_row_mask)
    row_map = np.full(n_rows, -1, dtype=np.int64)
    row_map[train_rows] = np.arange(len(train_rows), dtype=np.int64)
    train_cmp_idx = [i for i, v in enumerate(cmp_val) if not v]
    val_cmp_idx = [i for i, v in enumerate(cmp_val) if v]
    full_diff = np.array([c["full_diff"] for c in cmps], dtype=np.float64)
    if not train_rows.size or not val_rows.size or not train_cmp_idx or not val_cmp_idx:
        raise SystemExit("empty train/val split")

    dev = torch.device(args.device)
    mean_x = obs[train_rows].mean(axis=0, keepdims=True)
    std_x = np.maximum(obs[train_rows].std(axis=0, keepdims=True), 1e-6)
    X = torch.from_numpy((obs[train_rows] - mean_x) / std_x).to(dev)
    Y = torch.from_numpy(np.stack([u0[train_rows], u1[train_rows]], axis=1)).to(dev)
    mean = Y.mean(dim=0, keepdim=True)
    std = Y.std(dim=0, keepdim=True).clamp(min=1e-6)
    Yz = (Y - mean) / std
    train_pnd_idx = torch.from_numpy(pnd[train_rows].astype(np.int64)).to(dev)
    train_rows_np = np.stack([cmps[i]["rows"] for i in train_cmp_idx])
    valid_np = train_rows_np >= 0
    mapped_np = np.full_like(train_rows_np, -1)
    mapped_np[valid_np] = row_map[train_rows_np[valid_np]]
    train_cons_t = torch.from_numpy(
        np.stack([cmps[i]["cons"] for i in train_cmp_idx])
    ).to(dev)
    full_train_t = torch.from_numpy(full_diff[train_cmp_idx]).to(dev)
    valid_t = torch.from_numpy(valid_np).to(dev)
    mapped_t = torch.from_numpy(mapped_np).to(dev).clamp(min=0)

    model = nn.Sequential(
        nn.Linear(OBS_DIM, args.h1),
        nn.SiLU(),
        nn.Linear(args.h1, args.h2),
        nn.SiLU(),
        nn.Linear(args.h2, 2),
    ).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params * 10 >= FULL_CRITIC_PARAMS:
        raise SystemExit(
            f"model has {n_params} params, not under 10% of {FULL_CRITIC_PARAMS}"
        )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    val_obs_std = ((obs[val_rows] - mean_x) / std_x).astype(np.float32)
    val_X = torch.from_numpy(val_obs_std).to(dev)
    train_obs_std = ((obs[train_rows] - mean_x) / std_x).astype(np.float32)
    val_row_map_np = np.full(n_rows, -1, dtype=np.int64)
    val_row_map_np[val_rows] = np.arange(len(val_rows), dtype=np.int64)
    val_pnd_idx = pnd[val_rows].astype(np.int64)

    def predict_val_np():
        model.eval()
        chunks = []
        with torch.no_grad():
            for s in range(0, len(val_rows), 16384):
                p = model(val_X[s : s + 16384]).cpu().numpy()
                p = p * std.cpu().numpy() + mean.cpu().numpy()
                chunks.append(p)
        pv = np.concatenate(chunks, axis=0)
        return pv

    best = {"agree": -1.0, "diff_mse": 1e30, "epoch": -1, "state": None}
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(X)
        row_loss = nn.functional.mse_loss(out, Yz)
        # Undo standardization per output mode, then replay the compare CRN mean difference.
        scale = std.reshape(2)
        mean_v = mean.reshape(2)
        raw_pred = out * scale + mean_v
        raw_mode = torch.where(
            train_pnd_idx == 1, raw_pred[:, 1], raw_pred[:, 0]
        )
        pred_leg = (
            torch.where(valid_t, raw_mode[mapped_t], torch.zeros((), device=dev))
            + train_cons_t
        )
        comp_diff_raw = (pred_leg[:, :, 0] - pred_leg[:, :, 1]).mean(dim=1)
        diff_loss = nn.functional.mse_loss(comp_diff_raw, full_train_t)
        sgn = torch.where(full_train_t >= 0, 1.0, -1.0)
        rank_loss = (
            nn.functional.softplus(-sgn * comp_diff_raw / args.rank_temp).mean()
            * args.rank_temp
        )
        loss = row_loss + args.compare_weight * diff_loss + args.rank_weight * rank_loss
        loss.backward()
        opt.step()
        sched.step()

        pv = predict_val_np()
        pv_mode = np.where(
            val_pnd_idx[:, None] == 1, pv[:, 1:2], pv[:, 0:1]
        ).reshape(-1)
        y_val = np.stack([u0[val_rows], u1[val_rows]], axis=1)
        val_row_mse = float(np.mean((pv - y_val) ** 2))
        agree, comp_diff_val = numpy_agreement(
            pv_mode, full_diff, cmps, val_cmp_idx, val_row_map_np
        )
        val_agree = float(np.mean(agree))
        val_diff_mse = float(
            np.mean((comp_diff_val - full_diff[val_cmp_idx]) ** 2)
        )
        if epoch == 1 or epoch % 20 == 0:
            print(
                f"epoch {epoch:3d} loss={loss.item():.5f} row={row_loss.item():.5f} "
                f"diff={diff_loss.item():.5f} rank={rank_loss.item():.5f} "
                f"val_row_mse={val_row_mse:.5f} "
                f"val_agree={val_agree:.5f} ({int(agree.sum())}/{len(agree)}) "
                f"val_diff_mse={val_diff_mse:.5f}",
                flush=True,
            )
        history.append(
            {"epoch": epoch, "loss": float(loss.item()), "val_agree": val_agree,
             "val_diff_mse": val_diff_mse}
        )
        better = val_agree > best["agree"] + 1e-9 or (
            abs(val_agree - best["agree"]) <= 1e-9 and val_diff_mse < best["diff_mse"]
        )
        if better:
            best = {
                "agree": val_agree,
                "diff_mse": val_diff_mse,
                "epoch": epoch,
                "state": {k_: v.detach().cpu().clone() for k_, v in model.state_dict().items()},
            }
        if epoch - best["epoch"] >= args.patience:
            print(f"early stop at epoch {epoch} (best {best['epoch']})", flush=True)
            break

    model.load_state_dict(best["state"])
    model.eval()
    # Final predictions on every row for agreement / metrics.
    obs_std_all = ((obs - mean_x) / std_x).astype(np.float32)
    preds = np.zeros((n_rows, 2), dtype=np.float64)
    with torch.no_grad():
        for s in range(0, n_rows, 16384):
            xb = torch.from_numpy(obs_std_all[s : s + 16384]).to(dev)
            p = model(xb).cpu().numpy()
            preds[s : s + 16384] = p * std.cpu().numpy() + mean.cpu().numpy()
    mode_pred = np.where(pnd[:, None] > 0.5, preds[:, 1:2], preds[:, 0:1]).reshape(-1)
    all_idx = list(range(len(cmps)))
    all_map = np.arange(n_rows, dtype=np.int64)
    agree_all, comp_all = numpy_agreement(mode_pred, full_diff, cmps, all_idx, all_map)
    agree_tr, comp_tr = numpy_agreement(
        mode_pred, full_diff, cmps, train_cmp_idx, all_map
    )
    agree_va, comp_va = numpy_agreement(mode_pred, full_diff, cmps, val_cmp_idx, all_map)
    row_mse_all = float(
        np.mean(
            np.stack(
                [np.mean((preds[:, 0] - u0) ** 2), np.mean((preds[:, 1] - u1) ** 2)]
            )
        )
    )

    # Undo standardization into the exportable raw-utility model.
    l1, l3, l5 = model[0], model[2], model[4]
    scale = std.cpu().numpy().reshape(2)
    mean_np = mean.cpu().numpy().reshape(2)
    w3 = l5.weight.detach().cpu().numpy() * scale[:, None]
    b3 = l5.bias.detach().cpu().numpy() * scale + mean_np
    # Fold input standardization into the first layer for the Rust forward pass.
    sx = std_x.reshape(-1).astype(np.float64)
    mx = mean_x.reshape(-1).astype(np.float64)
    w1_eff = l1.weight.detach().cpu().numpy().astype(np.float64) / sx[None, :]
    b1_eff = l1.bias.detach().cpu().numpy().astype(np.float64) - w1_eff @ mx
    write_gcm(
        args.out,
        args.h1,
        args.h2,
        [
            w1_eff.astype(np.float32),
            b1_eff.astype(np.float32),
            l3.weight.detach().cpu().numpy(),
            l3.bias.detach().cpu().numpy(),
            w3.astype(np.float32),
            b3.astype(np.float32),
        ],
    )
    metrics = {
        "data": str(args.data),
        "out": str(args.out),
        "param_count": int(n_params),
        "full_critic_params": FULL_CRITIC_PARAMS,
        "param_percent_of_full_critic": round(100.0 * n_params / FULL_CRITIC_PARAMS, 3),
        "h1": args.h1,
        "h2": args.h2,
        "rows": int(n_rows),
        "episodes": int(len(np.unique(ep))),
        "split": {"val_mod": args.val_mod, "val_rem": args.val_rem,
                  "val_episodes": int(len(val_eps)),
                  "train_rows": int(len(train_rows)), "val_rows": int(len(val_rows)),
                  "train_compares": int(len(train_cmp_idx)),
                  "val_compares": int(len(val_cmp_idx))},
        "best_epoch": int(best["epoch"]),
        "compare_threshold": 0.0,
        "agreement_all_compares": round(float(np.mean(agree_all)), 6),
        "agreement_val_compares": round(float(np.mean(agree_va)), 6),
        "agreement_train_compares": round(float(np.mean(agree_tr)), 6),
        "counts_all": {"agree": int(agree_all.sum()), "total": int(len(agree_all)),
                       "full_pick_a": int(np.sum(full_diff >= 0.0)),
                       "compact_pick_a": int(np.sum(comp_all >= 0.0))},
        "counts_val": {"agree": int(agree_va.sum()), "total": int(len(agree_va))},
        "counts_train": {"agree": int(agree_tr.sum()), "total": int(len(agree_tr))},
        "row_mse_all": row_mse_all,
        "val_diff_mse_best": float(best["diff_mse"]),
        "val_agree_best": float(best["agree"]),
        "loss_config": {"lr": args.lr, "weight_decay": args.weight_decay,
                        "epochs": args.epochs, "compare_weight": args.compare_weight,
                        "rank_weight": args.rank_weight, "rank_temp": args.rank_temp,
                        "input_standardized": True,
                        "seed": args.seed, "device": args.device,
                        "seconds": round(time.time() - t0, 2)},
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    hist_path = str(Path(args.metrics).with_suffix(".history.json"))
    Path(hist_path).write_text(json.dumps(history, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"total seconds {time.time() - t_start:.1f}", flush=True)


if __name__ == "__main__":
    main()
