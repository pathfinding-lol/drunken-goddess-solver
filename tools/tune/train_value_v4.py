"""Train and score the repaired two-head value model (p_clear + per-row p_nd).

Design: docs/IDEAS_PUKEY_STRATEGY_V3.md lines 1713-1874 (Section "Fixing the p_nd head").
- Train prefix only (`value_v4_greedy`, greedy v9 actor, per-row p_nd labels).
- Exact 72-float hash grouping of duplicate train rows -> one fractional target + one weight.
- Round-uniform weights; then max_lp == 0 rows x3, class-balance p_nd inside that bucket,
  then renormalize each round bucket back to its prior total mass.
- Internal episode split (episode % val_mod == val_rem) used only for early stopping.
- Dedicated val prefix: rows whose exact hash is in train are dropped; unweighted Platt/bias
  calibration is fit per head on val and folded into the final layer.
- Dedicated test prefix: rows whose hash is in train are dropped; scored once at the end.

Exports a `.rvw` v2 file with the calibrated heads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "tune"))
import rvw_format  # noqa: E402

FEATURE_DIM = rvw_format.FEATURE_DIM
ROUND_EDGES = (9, 25, 55)


def load_split(prefix: str):
    meta = json.loads(Path(prefix + ".meta.json").read_text(encoding="utf-8"))
    if meta.get("feature_spec") != rvw_format.FEATURE_SPEC:
        raise SystemExit(f"{prefix}: feature spec mismatch: {meta.get('feature_spec')}")
    if int(meta["feature_dim"]) != FEATURE_DIM:
        raise SystemExit(f"{prefix}: feature dim != {FEATURE_DIM}")
    f = np.fromfile(prefix + ".f32", dtype="<f4").reshape(-1, FEATURE_DIM)
    lab = np.fromfile(prefix + ".labels", dtype=np.uint8).reshape(-1, 4)
    p = np.fromfile(prefix + ".pnd", dtype=np.uint8)
    if not (f.shape[0] == lab.shape[0] == p.shape[0]):
        raise SystemExit(f"{prefix}: row mismatch")
    ep = lab[:, 2].astype(np.int64) | (lab[:, 3].astype(np.int64) << 8)
    return {
        "feat": f,
        "clear": lab[:, 0].astype(np.float32),
        "rwin": lab[:, 1].astype(np.float32),
        "pnd": p.astype(np.float32),
        "ep": ep,
        "meta": meta,
    }


_MIX1 = np.uint64(0x9E3779B97F4A7C15)
_MIX2 = np.uint64(0xC2B2AE3D27D4EB4F)
_SEED1 = np.uint64(0x243F6A8885A308D3)
_SEED2 = np.uint64(0x13198A2E03707344)
_C1 = np.uint64(0x100000001B3)
_C2 = np.uint64(0x5BD1E995)


def _row_hash128(f: np.ndarray):
    """Vectorized 128-bit content hash of exact float32 row bytes (two 64-bit lanes)."""
    fa = np.ascontiguousarray(f, dtype="<f4")
    n = fa.shape[0]
    u = fa.view(np.uint32)
    h1 = np.full(n, _SEED1, dtype=np.uint64)
    h2 = np.full(n, _SEED2, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(u.shape[1]):
            v = u[:, j].astype(np.uint64)
            h1 = (h1 ^ v) * _C1 + _MIX1
            h2 = (h2 ^ (v + np.uint64(j))) * _MIX2 + _C2
    return h1, h2


def row_hashes(f: np.ndarray) -> np.ndarray:
    return _row_hash128(f)[0]


def group_duplicates(f, clear, pnd):
    """Group exact duplicate rows (128-bit content hash): unique feats, mean targets, counts."""
    fa = np.ascontiguousarray(f, dtype="<f4")
    n = fa.shape[0]
    h1, h2 = _row_hash128(fa)
    comb = np.empty(n, dtype=np.dtype([("a", "<u8"), ("b", "<u8")]))
    comb["a"] = h1
    comb["b"] = h2
    _, first_idx, inv = np.unique(comb, return_index=True, return_inverse=True)
    g = len(first_idx)
    cnt_a = np.bincount(inv, minlength=g).astype(np.float64)
    yc = (np.bincount(inv, weights=clear, minlength=g) / cnt_a).astype(np.float32)
    yn = (np.bincount(inv, weights=pnd, minlength=g) / cnt_a).astype(np.float32)
    uf = fa[first_idx]
    return uf, yc, yn, cnt_a, h1[first_idx]


def round_bucket(feats: np.ndarray) -> np.ndarray:
    r = np.clip(np.rint(feats[:, 0] * 99.0), 1, 99).astype(np.int64)
    b = np.zeros(r.shape[0], dtype=np.int64)
    b[r > ROUND_EDGES[0]] = 1
    b[r > ROUND_EDGES[1]] = 2
    b[r > ROUND_EDGES[2]] = 3
    return b


def dec_lp(feats: np.ndarray):
    f2 = feats[:, 2].astype(np.float64)
    f3 = feats[:, 3].astype(np.float64)
    max_lp = np.rint(np.clip(f3, 0.0, 1.0) * 3.0).astype(np.int64)
    lp = np.rint(f2 * np.maximum(max_lp, 1)).astype(np.int64)
    lp = np.where(feats[:, 4] > 0.5, 0, lp)
    lp = np.where(max_lp < 1, 0, lp)
    return lp, max_lp


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = y_true.astype(np.float64)
    s = scores.astype(np.float64)
    n = len(s)
    n_pos = y.sum()
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s = s[order]
    y = y[order]
    _, idx, inv = np.unique(s, return_index=True, return_inverse=True)
    counts = np.diff(np.append(idx, n))
    avg_rank = idx + (counts + 1) / 2.0
    rank_per = avg_rank[inv]
    return float((rank_per[y > 0.5].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auc_ci(y: np.ndarray, s: np.ndarray, nboot: int = 1000, seed: int = 77):
    base = roc_auc(y, s)
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(nboot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        vals.append(roc_auc(yy, s[idx]))
    lo = float(np.percentile(vals, 2.5)) if vals else float("nan")
    return base, lo


def ece(y: np.ndarray, p: np.ndarray, nbins: int = 10) -> float:
    y = y.astype(np.float64)
    p = np.clip(p.astype(np.float64), 0.0, 1.0)
    idx = np.clip((p * nbins).astype(np.int64), 0, nbins - 1)
    total = 0.0
    for b in range(nbins):
        m = idx == b
        if m.any():
            total += abs(float(y[m].sum()) - float(p[m].sum()))
    return float(total / len(y))


def head_metrics(y: np.ndarray, p: np.ndarray, ci: bool = False) -> dict:
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    y = y.astype(np.float64)
    base = float(y.mean())
    out = {
        "n": int(len(y)),
        "base_rate": base,
        "pred_mean": float(p.mean()),
        "auc": roc_auc(y, p),
        "bce": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "brier": float(np.mean((p - y) ** 2)),
        "base_brier": float(base * (1 - base)),
        "ece": ece(y, p),
        "gap": float(p[y > 0.5].mean() - p[y <= 0.5].mean()) if (y > 0.5).any() and (y <= 0.5).any() else float("nan"),
    }
    if ci:
        out["auc_ci_low"] = auc_ci(y, p)[1]
    return out


class PairNet(nn.Module):
    def __init__(self, in_dim: int, h1: int, h2: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.fc3(self.act(self.fc2(self.act(self.fc1(x)))))


@torch.no_grad()
def predict_logits(model: nn.Module, x: np.ndarray, dev) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, x.shape[0], 65536):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + 65536])).to(dev)
            out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float64)


def v1_predict(payload: dict, feats: np.ndarray) -> np.ndarray:
    def layer(x, w, b, shape):
        w = np.asarray(w, dtype=np.float64).reshape(shape)
        b = np.asarray(b, dtype=np.float64)
        return x @ w.T + b

    x = feats.astype(np.float64)
    h1 = layer(x, payload["w1"], payload["b1"], (payload["hidden1"], FEATURE_DIM))
    h1 = h1 / (1.0 + np.exp(-h1))
    h2 = layer(h1, payload["w2"], payload["b2"], (payload["hidden2"], payload["hidden1"]))
    h2 = h2 / (1.0 + np.exp(-h2))
    z = h2 @ np.asarray(payload["w3"], dtype=np.float64) + float(payload["b3"])
    return 1.0 / (1.0 + np.exp(-z))


def fit_platt(logits: np.ndarray, y: np.ndarray, iters: int = 100):
    z = logits.astype(np.float64)
    yy = y.astype(np.float64)
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(a * z + b, -40, 40)))
        g = np.array([np.sum((p - yy) * z), np.sum(p - yy)])
        w = p * (1.0 - p) + 1e-9
        H = np.array([[np.sum(w * z * z), np.sum(w * z)], [np.sum(w * z), np.sum(w)]])
        try:
            step = np.linalg.solve(H + 1e-9 * np.eye(2), g)
        except np.linalg.LinAlgError:
            break
        a -= float(step[0])
        b -= float(step[1])
        if max(abs(step[0]), abs(step[1])) < 1e-11:
            break
    if not np.isfinite(a) or a <= 0.0:
        return 1.0, 0.0
    return float(a), float(b)


def check_bars(m: dict) -> dict:
    e = m["early_one_life"]
    o = m["overall"]
    ep = e["p_nd"]
    ec = e["p_clear"]
    op = o["p_nd"]
    bars = {
        "early_pnd_auc_ge_0.60": bool(ep and ep["auc"] >= 0.60),
        "early_pnd_auc_ge_0.65": bool(ep and ep["auc"] >= 0.65),
        "early_pnd_ci_low_gt_0.55": bool(ep and ep["auc_ci_low"] > 0.55),
        "early_pnd_ece_lt_0.05": bool(ep and ep["ece"] < 0.05),
        "early_pnd_brier_lt_base_brier": bool(ep and ep["brier"] < ep["base_brier"]),
        "early_pnd_gap_ge_0.20": bool(ep and ep["gap"] >= 0.20),
        "early_pclear_auc_ge_0.60": bool(ec and ec["auc"] >= 0.60),
        "overall_pnd_auc_ge_0.85": bool(op["auc"] >= 0.85),
        "overall_pnd_ece_lt_0.05": bool(op["ece"] < 0.05),
    }
    bars["all_bars_pass"] = all(bars.values())
    bars["min_wire_in_auc_pass"] = bars["early_pnd_auc_ge_0.60"] and bars["overall_pnd_auc_ge_0.85"]
    return bars


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="train prefix (without extension)")
    ap.add_argument("--val-data", required=True, help="dedicated val prefix")
    ap.add_argument("--test-data", required=True, help="dedicated test prefix (scored once)")
    ap.add_argument("--out", default="models/value_v4.rvw")
    ap.add_argument("--history", default=None)
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, nargs=2, default=(64, 64))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--val-mod", type=int, default=7)
    ap.add_argument("--val-rem", type=int, default=6)
    ap.add_argument("--round-uniform", type=int, default=1)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--compare-v2", default="models/value_v2.rvw")
    ap.add_argument("--calibrate", type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    t0 = time.time()

    tr_all = load_split(args.data)
    f_all, c_all, n_all, ep_all = tr_all["feat"], tr_all["clear"], tr_all["pnd"], tr_all["ep"]
    print(f"loaded train {args.data}: rows={len(f_all)} episodes={int(ep_all.max()) + 1} "
          f"clear={c_all.mean():.3f} pnd={n_all.mean():.3f}", flush=True)

    # Hashes of every train row for val/test collision filtering.
    tr_hash_arr = row_hashes(f_all)
    tr_hash_set = np.unique(tr_hash_arr)
    print(f"train unique hashes={len(tr_hash_set)} of {len(tr_hash_arr)} [{time.time() - t0:.1f}s]", flush=True)

    # Internal episode split: early stopping only.
    va_mask = (ep_all % args.val_mod) == args.val_rem
    tr_mask = ~va_mask
    if args.val_mod <= 1 or va_mask.sum() == 0 or tr_mask.sum() == 0:
        eps = np.unique(ep_all)
        val_eps = set(eps[int(len(eps) * 0.85):].tolist())
        va_mask = np.isin(ep_all, list(val_eps))
        tr_mask = ~va_mask

    # Dedup train rows (internal-train part only) -> one fractional target + one weight.
    uf, yc, yn, cnt, _ = group_duplicates(f_all[tr_mask], c_all[tr_mask], n_all[tr_mask])
    n_tr = uf.shape[0]
    print(f"internal split: train raw={int(tr_mask.sum())} -> unique={n_tr} "
          f"(dups={int(tr_mask.sum()) - n_tr}); early-stop val raw={int(va_mask.sum())} "
          f"[{time.time() - t0:.1f}s]", flush=True)

    # Weights: round-uniform, then max_lp==0 x3 + p_nd class-balance, then bucket renormalize.
    b = round_bucket(uf)
    counts = np.array([int((b == k).sum()) for k in range(4)], dtype=np.float64)
    w = np.ones(n_tr, dtype=np.float64)
    if args.round_uniform and counts.min() > 0:
        w = n_tr / (4.0 * counts[b])
    prior_mass = np.array([w[b == k].sum() for k in range(4)], dtype=np.float64)
    _, max_lp = dec_lp(uf)
    low = max_lp == 0
    w[low] *= 3.0
    pos = low & (yn >= 0.5)
    if args.round_uniform and pos.any():
        for _ in range(3):
            pos_mass = float((w[pos] * yn[pos]).sum())
            neg_mass = float((w[low] * (1.0 - yn[low])).sum())
            if pos_mass > 0 and neg_mass > 0:
                w[pos] *= neg_mass / pos_mass
    for k in range(4):
        mk = float(w[b == k].sum())
        if mk > 0 and prior_mass[k] > 0:
            w[b == k] *= prior_mass[k] / mk
    print("round buckets train unique counts: " + ", ".join(str(int((b == k).sum())) for k in range(4))
          + f"; weight sum={w.sum():.1f} mean={w.mean():.3f} max={w.max():.2f}", flush=True)
    print(f"max_lp==0 unique={int(low.sum())} weight mass after oversample="
          f"{w[low].sum():.1f} (prior {prior_mass.sum() / 4:.1f} per bucket)", flush=True)

    x_tr = torch.from_numpy(uf.astype(np.float32)).to(dev)
    y_tr = torch.from_numpy(np.stack([yc, yn], axis=1).astype(np.float32)).to(dev)
    w_tr = torch.from_numpy(w.astype(np.float32)).to(dev)

    x_va = torch.from_numpy(np.ascontiguousarray(f_all[va_mask])).to(dev)
    y_va = torch.from_numpy(np.stack([c_all[va_mask], n_all[va_mask]], axis=1).astype(np.float32)).to(dev)

    h1, h2 = args.hidden
    model = PairNet(FEATURE_DIM, h1, h2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    steps = max(1, (n_tr + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps * args.epochs)

    best = None
    best_epoch = -1
    best_state = None
    hist = []
    print(f"train unique={n_tr} stop-val={int(va_mask.sum())} device={dev} hidden={h1}/{h2}", flush=True)

    def eval_stop_val(m):
        z = predict_logits(m, f_all[va_mask], dev)
        yv = y_va.cpu().numpy().astype(np.float64)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        bce = -np.mean(yv * np.log(p) + (1 - yv) * np.log(1 - p), axis=0)
        return float(0.5 * (bce[0] + bce[1])), float(bce[0]), float(bce[1])

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=dev)
        run_loss = 0.0
        for s in range(steps):
            idx = perm[s * args.batch:(s + 1) * args.batch]
            opt.zero_grad(set_to_none=True)
            logits = model(x_tr[idx])
            l = loss_fn(logits, y_tr[idx])
            l = (l.mean(dim=1) * w_tr[idx]).mean()
            l.backward()
            opt.step()
            sched.step()
            run_loss += float(l.item())
        stop_bce, stop_c, stop_n = eval_stop_val(model)
        rec = {"epoch": epoch, "train_loss": run_loss / steps,
               "stop_val_bce": stop_bce, "stop_val_bce_clear": stop_c, "stop_val_bce_pnd": stop_n,
               "lr": float(opt.param_groups[0]["lr"]), "sec": time.time() - t0}
        hist.append(rec)
        if epoch == 1 or epoch % args.log_every == 0:
            print(f"epoch {epoch:2d}/{args.epochs} loss {rec['train_loss']:.4f} "
                  f"stop-val bce clear {stop_c:.4f} pnd {stop_n:.4f} mean {stop_bce:.4f} "
                  f"[{rec['sec']:.1f}s]", flush=True)
        if best is None or stop_bce < best - 1e-6:
            best = stop_bce
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= args.patience:
            print(f"early stop at epoch {epoch} (best epoch {best_epoch})", flush=True)
            break

    model.load_state_dict(best_state)
    model.to(dev)
    model.eval()
    print(f"best epoch {best_epoch} stop-val bce {best:.4f} [{time.time() - t0:.1f}s]", flush=True)

    # Dedicated val: drop rows whose exact hash is in train.
    val = load_split(args.val_data)
    vh = row_hashes(val["feat"])
    vkeep = ~np.isin(vh, tr_hash_set)
    print(f"val {args.val_data}: rows={len(vh)} kept={int(vkeep.sum())} "
          f"dropped_train_hash={int((~vkeep).sum())}", flush=True)
    test = load_split(args.test_data)
    th = row_hashes(test["feat"])
    tkeep = ~np.isin(th, tr_hash_set)
    print(f"test {args.test_data}: rows={len(th)} kept={int(tkeep.sum())} "
          f"dropped_train_hash={int((~tkeep).sum())}", flush=True)

    vf = val["feat"][vkeep]
    vs = {k: val[k][vkeep] for k in ("clear", "pnd", "rwin", "ep")}
    tf = test["feat"][tkeep]
    ts = {k: test[k][tkeep] for k in ("clear", "pnd", "rwin", "ep")}

    z_val = predict_logits(model, vf, dev)
    z_test = predict_logits(model, tf, dev)
    p_val_raw = 1.0 / (1.0 + np.exp(-np.clip(z_val, -40, 40)))
    p_test_raw = 1.0 / (1.0 + np.exp(-np.clip(z_test, -40, 40)))

    cal = {"p_clear": {"a": 1.0, "b": 0.0}, "p_nd": {"a": 1.0, "b": 0.0}}
    if args.calibrate:
        a0, b0 = fit_platt(z_val[:, 0], vs["clear"])
        a1, b1 = fit_platt(z_val[:, 1], vs["pnd"])
        cal = {"p_clear": {"a": a0, "b": b0}, "p_nd": {"a": a1, "b": b1}}
        print(f"Platt calibration on val (unweighted): p_clear a={a0:.4f} b={b0:+.4f}; "
              f"p_nd a={a1:.4f} b={b1:+.4f}", flush=True)

    vals = {
        "overall": {
            "p_clear": head_metrics(vs["clear"], p_val_raw[:, 0]),
            "p_nd": head_metrics(vs["pnd"], p_val_raw[:, 1]),
        },
        "early_one_life": {},
    }
    tests = {
        "overall": {
            "p_clear": head_metrics(ts["clear"], p_test_raw[:, 0]),
            "p_nd": head_metrics(ts["pnd"], p_test_raw[:, 1]),
        },
        "early_one_life": {},
    }
    # Pre-calibration AUCs (raw)
    lp_v, mlp_v = dec_lp(vf)
    rnd_v = np.clip(np.rint(vf[:, 0] * 99.0), 1, 99).astype(np.int64)
    ev = (rnd_v >= 1) & (rnd_v <= 18) & (lp_v == 0) & (mlp_v == 0)
    lp_t, mlp_t = dec_lp(tf)
    rnd_t = np.clip(np.rint(tf[:, 0] * 99.0), 1, 99).astype(np.int64)
    et = (rnd_t >= 1) & (rnd_t <= 18) & (lp_t == 0) & (mlp_t == 0)
    raw_val_early = (head_metrics(vs["clear"][ev], p_val_raw[ev, 0]) if ev.any() else None,
                     head_metrics(vs["pnd"][ev], p_val_raw[ev, 1]) if ev.any() else None)
    raw_test_early = (head_metrics(ts["clear"][et], p_test_raw[et, 0]) if et.any() else None,
                      head_metrics(ts["pnd"][et], p_test_raw[et, 1]) if et.any() else None)

    # Fold Platt calibration into final layer weights: a*(W h + b) + b0.
    with torch.no_grad():
        a0, b0 = cal["p_clear"]["a"], cal["p_clear"]["b"]
        a1, b1 = cal["p_nd"]["a"], cal["p_nd"]["b"]
        model.fc3.weight[0] *= a0
        model.fc3.bias[0] = model.fc3.bias[0] * a0 + b0
        model.fc3.weight[1] *= a1
        model.fc3.bias[1] = model.fc3.bias[1] * a1 + b1
    z_val_cal = predict_logits(model, vf, dev)
    z_test_cal = predict_logits(model, tf, dev)
    p_val = 1.0 / (1.0 + np.exp(-np.clip(z_val_cal, -40, 40)))
    p_test = 1.0 / (1.0 + np.exp(-np.clip(z_test_cal, -40, 40)))

    def full_scores(f, clear, pnd, pc, pn, early_mask, raw_early):
        return {
            "rows": int(len(f)),
            "overall": {
                "p_clear": head_metrics(clear, pc),
                "p_nd": head_metrics(pnd, pn),
            },
            "early_one_life": {
                "n": int(early_mask.sum()),
                "positives": int(pnd[early_mask].sum()),
                "p_clear": head_metrics(clear[early_mask], pc[early_mask]) if early_mask.any() else None,
                "p_nd": head_metrics(pnd[early_mask], pn[early_mask], ci=True) if early_mask.any() else None,
                "pre_calibration": {
                    "p_clear": raw_early[0], "p_nd": raw_early[1],
                },
            },
        }

    vals = full_scores(vf, vs["clear"], vs["pnd"], p_val[:, 0], p_val[:, 1], ev, raw_val_early)
    tests = full_scores(tf, ts["clear"], ts["pnd"], p_test[:, 0], p_test[:, 1], et, raw_test_early)

    bars_val = check_bars(vals)
    bars_test = check_bars(tests)
    print("VAL scores: " + json.dumps({
        "overall": {"p_nd": {k: round(v, 4) for k, v in vals["overall"]["p_nd"].items()},
                    "p_clear": {k: round(v, 4) for k, v in vals["overall"]["p_clear"].items()}},
        "early_one_life": {
            "n": vals["early_one_life"]["n"],
            "p_nd": {k: round(v, 4) for k, v in vals["early_one_life"]["p_nd"].items()},
            "p_clear": {k: round(v, 4) for k, v in vals["early_one_life"]["p_clear"].items()},
        },
        "bars": bars_val,
    }), flush=True)
    print("TEST scores: " + json.dumps({
        "overall": {"p_nd": {k: round(v, 4) for k, v in tests["overall"]["p_nd"].items()},
                    "p_clear": {k: round(v, 4) for k, v in tests["overall"]["p_clear"].items()}},
        "early_one_life": {
            "n": tests["early_one_life"]["n"],
            "p_nd": {k: round(v, 4) for k, v in tests["early_one_life"]["p_nd"].items()},
            "p_clear": {k: round(v, 4) for k, v in tests["early_one_life"]["p_clear"].items()},
        },
        "bars": bars_test,
    }), flush=True)

    v2_metrics = None
    if args.compare_v2 and Path(args.compare_v2).is_file():
        v2_payload = rvw_format.read_rvw(args.compare_v2)
        pc_v2 = v1_predict(v2_payload, vf)
        v2_metrics = head_metrics(vs["clear"], pc_v2)
        print(f"value_v2 p_clear on same val: {json.dumps({k: round(v, 4) for k, v in v2_metrics.items()})}", flush=True)

    w1 = model.fc1.weight.detach().cpu().numpy().astype(np.float32)
    b1 = model.fc1.bias.detach().cpu().numpy().astype(np.float32)
    w2 = model.fc2.weight.detach().cpu().numpy().astype(np.float32)
    b2 = model.fc2.bias.detach().cpu().numpy().astype(np.float32)
    w3 = model.fc3.weight.detach().cpu().numpy().astype(np.float32)
    b3 = model.fc3.bias.detach().cpu().numpy().astype(np.float32)

    metrics = {
        "design": "docs/IDEAS_PUKEY_STRATEGY_V3.md p_nd head repair",
        "data": {"train": args.data, "val": args.val_data, "test": args.test_data},
        "train": {"raw_rows": int(len(f_all)), "unique_train_rows": n_tr,
                  "internal_val_rows": int(va_mask.sum()), "episodes": int(ep_all.max()) + 1,
                  "round_bucket_counts": [int((b == k).sum()) for k in range(4)],
                  "max_lp0_unique_rows": int(low.sum()),
                  "clear_mean": float(c_all.mean()), "pnd_mean": float(n_all.mean())},
        "val_rows_kept": int(vkeep.sum()), "val_rows_dropped_train_hash": int((~vkeep).sum()),
        "test_rows_kept": int(tkeep.sum()), "test_rows_dropped_train_hash": int((~tkeep).sum()),
        "best_epoch": best_epoch, "epochs_run": len(hist), "device": str(dev),
        "seed": args.seed, "batch": args.batch, "lr": args.lr, "hidden": [h1, h2],
        "calibration": cal,
        "val": vals, "test": tests,
        "bars_val": bars_val, "bars_test": bars_test,
        "compare_value_v2_p_clear_val": v2_metrics,
        "train_meta": {k: tr_all["meta"].get(k) for k in ("name", "episodes", "rows", "clears", "zero_deaths", "label_pnd_mean", "epsilon", "policy")},
        "val_meta": {k: val["meta"].get(k) for k in ("name", "episodes", "rows", "clears", "zero_deaths", "label_pnd_mean", "epsilon", "policy")},
        "test_meta": {k: test["meta"].get(k) for k in ("name", "episodes", "rows", "clears", "zero_deaths", "label_pnd_mean", "epsilon", "policy")},
    }
    payload = rvw_format.write_rvw_v2(
        args.out, w1, b1, w2, b2, w3[0], float(b3[0]), w3[1], float(b3[1]), h1, h2, metrics=metrics)
    hist_path = args.history or (args.out + ".history.json")
    Path(hist_path).write_text(json.dumps({"metrics": metrics, "history": hist}, indent=1), encoding="utf-8")
    met_path = args.metrics or (args.out + ".metrics.json")
    Path(met_path).write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print(f"wrote {args.out} ({Path(args.out).stat().st_size} bytes, checksum {payload['checksum']})", flush=True)
    print(f"history: {hist_path}; metrics: {met_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
