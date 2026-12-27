"""Train the two-head rest-of-run value model: p_clear and p_nd (zero-bust clear).

Data: one or more `gen_value_pnd` datasets (`<prefix>.f32`, `<prefix>.labels` (4 bytes:
clear, round_win, episode u16 LE), `<prefix>.pnd` (1 byte: p_nd), `<prefix>.meta.json`).

Model: 72 -> hidden1 -> hidden2 (SiLU) -> 2 (sigmoid): head 0 = p_clear = P(clear the run),
head 1 = p_nd = P(clear the run with total_busts == 0). BCE on both heads with round-uniform
bucket weights (round = feature 0 * 99: R1-9, R10-25, R26-55, R56-99; each bucket gets equal
loss mass), episode-grouped train/val split (episode % val_mod == val_rem, as train_value.py),
early stop on the mean val BCE of the two heads. Exports a `.rvw` version 2 file.

Usage:
  tools/policy/.venv/Scripts/python.exe tools/tune/train_value_pnd.py \
      --data tools/tune/data/value_v3_a tools/tune/data/value_v3_b \
      --out models/value_v3.rvw --epochs 40 --batch 1024 --lr 1e-3
"""
from __future__ import annotations

import argparse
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
# Round buckets R1-9, R10-25, R26-55, R56-99 (idea T3 of docs/IDEAS_PUKEY_STRATEGY_V3.md).
ROUND_EDGES = (9, 25, 55)


def load_dataset(prefixes: list[str]):
    feats, clear, rwin, pnd, episode, metas = [], [], [], [], [], []
    ep_off = 0
    for pre in prefixes:
        meta = json.loads(Path(pre + ".meta.json").read_text(encoding="utf-8"))
        if meta.get("feature_spec") != rvw_format.FEATURE_SPEC:
            raise SystemExit(f"{pre}: feature spec mismatch: {meta.get('feature_spec')}")
        dim = int(meta["feature_dim"])
        if dim != FEATURE_DIM:
            raise SystemExit(f"{pre}: feature dim {dim} != {FEATURE_DIM}")
        f = np.fromfile(pre + ".f32", dtype="<f4").reshape(-1, dim)
        lab = np.fromfile(pre + ".labels", dtype=np.uint8).reshape(-1, 4)
        p = np.fromfile(pre + ".pnd", dtype=np.uint8)
        if not (f.shape[0] == lab.shape[0] == p.shape[0]):
            raise SystemExit(f"{pre}: row mismatch f32={f.shape[0]} labels={lab.shape[0]} pnd={p.shape[0]}")
        ep = lab[:, 2].astype(np.int64) | (lab[:, 3].astype(np.int64) << 8)
        feats.append(f)
        clear.append(lab[:, 0].astype(np.float32))
        rwin.append(lab[:, 1].astype(np.float32))
        pnd.append(p.astype(np.float32))
        episode.append(ep + ep_off)
        ep_off += int(ep.max()) + 1 if ep.size else 0
        metas.append({"prefix": pre, "episodes": meta.get("episodes"), "rows": int(f.shape[0]),
                      "clears": meta.get("clears"), "zero_deaths": meta.get("zero_deaths"),
                      "label_clear_mean": meta.get("label_clear_mean"),
                      "label_pnd_mean": meta.get("label_pnd_mean"), "epsilon": meta.get("epsilon")})
    return (np.concatenate(feats), np.concatenate(clear), np.concatenate(rwin),
            np.concatenate(pnd), np.concatenate(episode), metas)


def round_bucket(feats: np.ndarray) -> np.ndarray:
    r = np.clip(np.rint(feats[:, 0] * 99.0), 1, 99).astype(np.int64)
    b = np.zeros(r.shape[0], dtype=np.int64)
    b[r > ROUND_EDGES[0]] = 1
    b[r > ROUND_EDGES[1]] = 2
    b[r > ROUND_EDGES[2]] = 3
    return b


def split_episodes(episode: np.ndarray, val_mod: int, val_rem: int):
    val_mask = (episode % val_mod) == val_rem
    if val_mask.sum() == 0 or (~val_mask).sum() == 0:
        eps = np.unique(episode)
        val_eps = set(eps[int(len(eps) * 0.85):].tolist())
        val_mask = np.isin(episode, list(val_eps))
    return ~val_mask, val_mask


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = y_true.astype(np.float64)
    s = scores.astype(np.float64)
    order = np.argsort(s, kind="mergesort")
    y = y[order]
    s = s[order]
    # average ranks for ties (Mann-Whitney U with tie correction)
    n = len(s)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    n_pos = y.sum()
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y > 0.5].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def head_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    y = y.astype(np.float64)
    bce = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    brier = float(np.mean((p - y) ** 2))
    base = float(y.mean())
    acc = float(np.mean((p >= 0.5) == (y >= 0.5)))
    return {"val_bce": bce, "val_brier": brier, "base_brier": float(base * (1 - base)),
            "val_acc": acc, "val_auc": roc_auc(y, p), "base_rate": base, "pred_mean": float(p.mean())}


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
def predict(model: nn.Module, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, x.shape[0], 65536):
        xb = x[i:i + 65536].to(dev)
        out.append(torch.sigmoid(model(xb).float()).cpu().numpy().astype(np.float64))
    o = np.concatenate(out, axis=0)
    return o[:, 0], o[:, 1]


def v2_predict(payload: dict, feats: np.ndarray) -> np.ndarray:
    """p_clear of a version-1 `.rvw` file on numpy features (float64 math)."""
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


def dec_lp(feats: np.ndarray):
    f2 = feats[:, 2].astype(np.float64)
    f3 = feats[:, 3].astype(np.float64)
    max_lp = np.rint(np.clip(f3, 0.0, 1.0) * 3.0).astype(np.int64)
    lp = np.rint(f2 * np.maximum(max_lp, 1)).astype(np.int64)
    lp = np.where(feats[:, 4] > 0.5, 0, lp)
    lp = np.where(max_lp < 1, 0, lp)
    return lp, max_lp


def set_lp(feats: np.ndarray, max_lp: np.ndarray, new_lp: np.ndarray) -> np.ndarray:
    out = feats.copy()
    m = np.maximum(max_lp, 1).astype(np.float32)
    out[:, 2] = np.clip(new_lp.astype(np.float32) / m, 0.0, 1.0)
    out[:, 4] = (new_lp <= 0).astype(np.float32)
    return out


def life_gradient(name: str, pred_clear, pred_pnd, feats: np.ndarray, label: str) -> list[str]:
    """Counterfactual life-gradient check on the feature rows: lower lp must lower the value."""
    lines = []
    lp, max_lp = dec_lp(feats)
    for lo, hi in ((3, 2), (2, 1), (1, 0)):
        sel = (max_lp >= lo) & (lp == lo) & (max_lp == 3)
        if sel.sum() == 0:
            continue
        cf = set_lp(feats[sel], max_lp[sel], np.full(int(sel.sum()), hi, dtype=np.int64))
        if name == "v2":
            pc = v2_predict(PRECOMP["v2"], cf)
            d = pc - pred_clear[sel]
            lines.append(f"  {label}: lp {lo}->{hi} (max_lp 3, n={int(sel.sum())}): d_p_clear {d.mean():+.4f}")
        else:
            pc, pn = PRECOMP["model"](cf)
            d_c = pc - pred_clear[sel]
            d_n = pn - pred_pnd[sel]
            lines.append(f"  {label}: lp {lo}->{hi} (max_lp 3, n={int(sel.sum())}): "
                         f"d_p_clear {d_c.mean():+.4f}  d_p_nd {d_n.mean():+.4f}")
    return lines


PRECOMP: dict = {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="dataset prefixes (without extension)")
    ap.add_argument("--out", default="models/value_v3.rvw")
    ap.add_argument("--history", default=None, help="history JSON path (default <out>.history.json)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, nargs=2, default=(64, 64))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--val-mod", type=int, default=7)
    ap.add_argument("--val-rem", type=int, default=6)
    ap.add_argument("--round-uniform", type=int, default=1, help="1 = equal loss mass per round bucket")
    ap.add_argument("--mono-weight", type=float, default=0.0,
                    help="weight of the life-gradient hinge penalty: P(lp-1) must be <= P(lp) - mono-margin")
    ap.add_argument("--mono-margin", type=float, default=0.005)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--compare-v2", default="models/value_v2.rvw")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    feats, clear, rwin, pnd, episode, metas = load_dataset(args.data)
    n = feats.shape[0]
    tr, va = split_episodes(episode, args.val_mod, args.val_rem)
    x = torch.from_numpy(feats.astype(np.float32))
    y = torch.from_numpy(np.stack([clear, pnd], axis=1).astype(np.float32))
    x_tr, y_tr = x[tr].to(dev), y[tr].to(dev)
    x_va, y_va = x[va].to(dev), y[va].to(dev)

    b = round_bucket(feats)
    cnt = np.array([int((b[tr] == k).sum()) for k in range(4)], dtype=np.float64)
    w_np = np.ones(n, dtype=np.float32)
    if args.round_uniform and cnt.min() > 0:
        w_bucket = n / (4.0 * np.maximum(cnt, 1.0))  # bucket k rows get weight w_bucket[k], mean 1
        for k in range(4):
            w_np[tr & (b == k)] = w_bucket[k]
    w = torch.from_numpy(w_np)
    w_tr = w[tr].to(dev)

    h1, h2 = args.hidden
    model = PairNet(FEATURE_DIM, h1, h2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    n_tr = int(tr.sum())
    steps = max(1, (n_tr + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps * args.epochs)

    print(f"rows={n} train={n_tr} val={int(va.sum())} episodes={int(episode.max()) + 1} device={dev} hidden={h1}/{h2}", flush=True)
    print("round buckets (R1-9, R10-25, R26-55, R56-99): train counts "
          + ", ".join(str(int((b[tr] == k).sum())) for k in range(4))
          + f" | loss weight per bucket: {np.round(w_bucket, 3).tolist() if args.round_uniform else 'uniform'}", flush=True)
    print("base rates: train p_clear {:.3f} p_nd {:.3f} | val p_clear {:.3f} p_nd {:.3f}".format(
        float(clear[tr].mean()), float(pnd[tr].mean()), float(clear[va].mean()), float(pnd[va].mean())), flush=True)

    best = None
    best_epoch = -1
    best_state = None
    hist = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=dev)
        run_loss = 0.0
        for s in range(steps):
            idx = perm[s * args.batch:(s + 1) * args.batch]
            opt.zero_grad(set_to_none=True)
            xb = x_tr[idx]
            logits = model(xb)
            l = loss_fn(logits, y_tr[idx])
            l = (l.mean(dim=1) * w_tr[idx]).mean()
            if args.mono_weight > 0.0:
                # Life-gradient hinge: compare each row with lp >= 1 (max_lp 2 or 3) against
                # its lp - 1 counterfactual (features 2 = lp/max_lp, 3 = max_lp/3, 4 = lp_zero).
                maxlp = torch.round(xb[:, 3].clamp(0.0, 1.0) * 3.0).clamp(1.0, 3.0)
                lp = torch.round(xb[:, 2].clamp(0.0, 1.0) * maxlp).clamp(0.0, 3.0)
                sel = (xb[:, 4] < 0.5) & (lp >= 1.0) & (maxlp >= 2.0)
                if bool(sel.any()):
                    cf = xb[sel].clone()
                    cf[:, 2] = (lp[sel] - 1.0) / maxlp[sel]
                    cf[:, 4] = ((lp[sel] - 1.0) <= 0.0).float()
                    p_cur = torch.sigmoid(logits[sel])
                    p_cf = torch.sigmoid(model(cf))
                    pen = torch.relu(p_cf - (p_cur - args.mono_margin)).mean()
                    l = l + args.mono_weight * pen
            l.backward()
            opt.step()
            sched.step()
            run_loss += float(l.item())
        model.eval()
        with torch.no_grad():
            pc_va, pn_va = predict(model, x_va)
        m_c = head_metrics(pc_va, y_va[:, 0].cpu().numpy())
        m_n = head_metrics(pn_va, y_va[:, 1].cpu().numpy())
        val_bce = 0.5 * (m_c["val_bce"] + m_n["val_bce"])
        rec = {"epoch": epoch, "train_loss": run_loss / steps, "val_bce_clear": m_c["val_bce"],
               "val_bce_pnd": m_n["val_bce"], "val_bce_mean": val_bce, "val_brier_clear": m_c["val_brier"],
               "val_brier_pnd": m_n["val_brier"], "val_auc_clear": m_c["val_auc"], "val_auc_pnd": m_n["val_auc"],
               "val_acc_clear": m_c["val_acc"], "val_acc_pnd": m_n["val_acc"],
               "pred_mean_clear": m_c["pred_mean"], "pred_mean_pnd": m_n["pred_mean"],
               "lr": float(opt.param_groups[0]["lr"])}
        hist.append(rec)
        if epoch == 1 or epoch % args.log_every == 0:
            print("epoch {epoch:2d}/{E} loss {loss:.4f} | p_clear val bce {vc:.4f} brier {bc:.4f} auc {ac:.4f} | "
                  "p_nd val bce {vn:.4f} brier {bn:.4f} auc {an:.4f} | mean bce {vm:.4f} [{sec:.1f}s]".format(
                      epoch=epoch, E=args.epochs, loss=rec["train_loss"], vc=m_c["val_bce"], bc=m_c["val_brier"],
                      ac=m_c["val_auc"], vn=m_n["val_bce"], bn=m_n["val_brier"], an=m_n["val_auc"], vm=val_bce,
                      sec=time.time() - t0), flush=True)
        if best is None or val_bce < best - 1e-6:
            best = val_bce
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= args.patience:
            print(f"early stop at epoch {epoch} (best epoch {best_epoch})", flush=True)
            break

    model.load_state_dict(best_state)
    model.to(dev)
    model.eval()
    pc_va, pn_va = predict(model, x_va)
    m_c = head_metrics(pc_va, y_va[:, 0].cpu().numpy())
    m_n = head_metrics(pn_va, y_va[:, 1].cpu().numpy())
    print(f"best epoch {best_epoch}: p_clear {json.dumps({k: round(v, 4) for k, v in m_c.items()})}")
    print(f"best epoch {best_epoch}: p_nd    {json.dumps({k: round(v, 4) for k, v in m_n.items()})}")

    v2_metrics = None
    v2_payload = None
    if args.compare_v2 and Path(args.compare_v2).is_file():
        v2_payload = rvw_format.read_rvw(args.compare_v2)
        PRECOMP["v2"] = v2_payload
        pc_v2_va = v2_predict(v2_payload, feats[va])
        v2_metrics = head_metrics(pc_v2_va, y_va[:, 0].cpu().numpy())
        print(f"value_v2 p_clear on same val: {json.dumps({k: round(v, 4) for k, v in v2_metrics.items()})}")
        print(f"  val p_clear bce: v3 {m_c['val_bce']:.4f} vs v2 {v2_metrics['val_bce']:.4f}; "
              f"val p_nd bce: v3 {m_n['val_bce']:.4f} (v2 has no p_nd head)")

    # Life gradient: counterfactual lp -> lp-1 on val features (lower lp must lower the value).
    print("life gradient (counterfactual lp -> lp-1, max_lp 3):")
    lg = []
    if v2_payload is not None:
        pc_v2_all = v2_predict(v2_payload, feats)
        lg += life_gradient("v2", pc_v2_all, None, feats, "value_v2 p_clear")
    # v3 counterfactual: predict on all rows, then compare each row with its lp-1 variant.
    PRECOMP["model"] = lambda cf: predict(model, torch.from_numpy(cf.astype(np.float32)).to(dev))
    pc_all, pn_all = predict(model, x)
    lg += life_gradient("v3", pc_all, pn_all, feats, "value_v3 p_clear+p_nd")
    for line in lg:
        print(line)

    w1 = model.fc1.weight.detach().cpu().numpy().astype(np.float32)
    b1 = model.fc1.bias.detach().cpu().numpy().astype(np.float32)
    w2 = model.fc2.weight.detach().cpu().numpy().astype(np.float32)
    b2 = model.fc2.bias.detach().cpu().numpy().astype(np.float32)
    w3 = model.fc3.weight.detach().cpu().numpy().astype(np.float32)
    b3 = model.fc3.bias.detach().cpu().numpy().astype(np.float32)
    metrics = {
        "val_bce": m_c["val_bce"], "val_brier": m_c["val_brier"], "val_acc": m_c["val_acc"],
        "base_rate": m_c["base_rate"], "train_rows": n_tr, "val_rows": int(va.sum()),
        "epochs": best_epoch,
        "device": str(dev),
        "heads": {
            "p_clear": m_c,
            "p_nd": m_n,
        },
        "compare_value_v2_p_clear": v2_metrics,
        "round_buckets": {"edges": [1, 9, 25, 55, 99],
                          "train_counts": [int((b[tr] == k).sum()) for k in range(4)],
                          "round_uniform": bool(args.round_uniform)},
        "data": metas,
        "seed": args.seed, "batch": args.batch, "lr": args.lr, "hidden": [h1, h2],
    }
    payload = rvw_format.write_rvw_v2(
        args.out, w1, b1, w2, b2, w3[0], float(b3[0]), w3[1], float(b3[1]), h1, h2, metrics=metrics)
    hist_path = args.history or (args.out + ".history.json")
    Path(hist_path).write_text(json.dumps({"metrics": metrics, "history": hist}, indent=1), encoding="utf-8")
    print(f"wrote {args.out} ({Path(args.out).stat().st_size} bytes, checksum {payload['checksum']})")
    print(f"history: {hist_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
