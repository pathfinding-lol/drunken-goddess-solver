#!/usr/bin/env python3
"""Fit the learned hand-card logit correction for the exact W leaf.

Data: tools/tune/data/<name>.{f32,labels,w} written by `src/bin/hand_data.rs`
(default dataset: `handrows_noise`, greedy actor with 25% random legal picks).
Model: logit P(round_won) = logit(clamp(W, 1e-3, 1-1e-3)) + sum_j w_j * phi_j   (no intercept)
Fit:   L2-regularized logistic regression by damped Newton; folds split by episode.
Output: models/hand_values.json (feature names + weights matching campaign::hand_leaf).

Usage: py -3 tools/tune/fit_hand_values.py [--data handrows_noise] [--no-write]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

DATA = Path("tools/tune/data")
OUT = Path("models/hand_values.json")

BASE = [
    "check", "double_fist", "cool_off", "demons_blessing", "bell", "breakthrough", "doping",
    "heaven_or_hell", "pukey_kiss", "resetting_shot", "liver1", "liver2", "liver3", "liver4",
    "buzz",
]
GROUPS = [
    "check", "double_fist", "cool_off", "demons_blessing", "bell", "breakthrough", "doping",
    "heaven_or_hell", "pukey_kiss", "resetting_shot", "liver_total", "buzz",
]
FEATURES = BASE + [f"{g}_x_{s}" for g in GROUPS for s in ("ph", "fh")]
assert len(FEATURES) == 39
EPS = 1e-3
LAMBDAS = [1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
# Rows with a predicted probability above this are effectively saturated for a leaf value
# (span * (1 - P) is below the solver's tie epsilon), so the fit should not leave most rows there.
SAT_CAP = 0.45
SAT_PROB = 0.99


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def logit(p):
    p = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def nll(eta, y):
    return float(np.mean(np.logaddexp(0.0, eta) - y * eta))


def fit_newton(X, y, off, lam, iters=60, verbose=False):
    """Damped Newton for mean NLL + lam*||w||^2 (no intercept)."""
    n, d = X.shape
    w = np.zeros(d)

    def loss(w):
        eta = off + X @ w
        return nll(eta, y) + lam * float(w @ w)

    cur = loss(w)
    for it in range(iters):
        p = sigmoid(off + X @ w)
        g = X.T @ (p - y) / n + 2.0 * lam * w
        H = (X.T * (p * (1.0 - p))) @ X / n + 2.0 * lam * np.eye(d)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        t = 1.0
        ok = False
        for _ in range(30):
            w_new = w - t * step
            new = loss(w_new)
            if new <= cur + 1e-14:
                ok = True
                break
            t *= 0.5
        if not ok:
            break
        dec = cur - new
        w, cur = w_new, new
        if verbose:
            print(f"  it {it:2d}: loss {cur:.6f} dec {dec:.2e} |w| {np.linalg.norm(w):.3f}")
        if dec < 1e-12:
            break
    return w


def metrics(eta, y):
    p = sigmoid(eta)
    return nll(eta, y), float(np.mean((p - y) ** 2)), float(np.mean((p > 0.5) == (y > 0.5)))


def feature_vec(active=None, liver_lv=None, liver_n=0, ph=0.5, fh=0.5):
    act = {k: 0 for k in BASE[:10]}
    for k, n in (active or {}).items():
        act[k] = n
    lv = [0, 0, 0, 0]
    if liver_lv:
        lv[liver_lv - 1] = liver_n or 1
    counts = [act[k] for k in BASE[:10]] + [sum(lv), 0]
    v = [act[k] for k in BASE[:10]] + [float(x) for x in lv] + [0.0]
    for c in counts:
        v += [c * ph, c * fh]
    return np.array(v, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="handrows_noise")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    name = args.data
    X = np.fromfile(DATA / f"{name}.f32", dtype="<f4").reshape(-1, len(FEATURES)).astype(np.float64)
    L = np.fromfile(DATA / f"{name}.labels", dtype=np.uint8).reshape(-1, 8)
    y = L[:, 0].astype(np.float64)
    ep = np.frombuffer(L[:, 2:4].tobytes(), dtype="<u2").astype(np.int64)
    rnd = np.frombuffer(L[:, 4:6].tobytes(), dtype="<u2").astype(np.int64)
    W = np.fromfile(DATA / f"{name}.w", dtype="<f4").astype(np.float64)
    assert len(X) == len(y) == len(W), (len(X), len(y), len(W))
    off = logit(W)
    n = len(y)
    n_ep = int(ep.max()) + 1
    print(f"dataset {name}: rows {n}  episodes {n_ep}  negatives {int((y == 0).sum())} ({1 - y.mean():.4f})")
    print(f"  rounds {int(rnd.min())}..{int(rnd.max())}  W mean {W.mean():.4f} (p05 {np.percentile(W, 5):.3f}, "
          f"median {np.median(W):.3f}, p95 {np.percentile(W, 95):.3f})")
    print(f"  mean active cards/row {X[:, :10].sum(1).mean():.3f}  rows with active cards {(X[:, :10].sum(1) > 0).mean():.3f}  "
          f"rows with livers {(X[:, 10:14].sum(1) > 0).mean():.4f}  rows with buzz {(X[:, 14] > 0).mean():.4f}")
    print("  feature column sums:", " ".join(f"{nm}={X[:, i].sum():.0f}" for i, nm in enumerate(FEATURES) if X[:, i].sum() > 0))

    fold = ep % 5
    base_nll = [nll(off[fold == k], y[fold == k]) for k in range(5)]
    base_brier = [float(np.mean((sigmoid(off[fold == k]) - y[fold == k]) ** 2)) for k in range(5)]
    base_acc = [float(np.mean((sigmoid(off[fold == k]) > 0.5) == (y[fold == k] > 0.5))) for k in range(5)]
    print(f"\nW only (5-fold CV by episode): NLL {np.mean(base_nll):.6f}  Brier {np.mean(base_brier):.6f}  acc {np.mean(base_acc):.4f}")
    print("\nlambda     CV-NLL     CV-Brier   CV-acc    sat>0.99")
    rows = []
    for lam in LAMBDAS:
        ns, bs, accs, sats = [], [], [], []
        for k in range(5):
            tr = fold != k
            va = ~tr
            w = fit_newton(X[tr], y[tr], off[tr], lam)
            eta = off[va] + X[va] @ w
            nn, bb, aa = metrics(eta, y[va])
            ns.append(nn)
            bs.append(bb)
            accs.append(aa)
            sats.append(float(np.mean(sigmoid(eta) > SAT_PROB)))
        rows.append((lam, float(np.mean(ns)), float(np.mean(bs)), float(np.mean(accs)), float(np.mean(sats))))
        print(f"{lam:8.1e}  {rows[-1][1]:.6f}  {rows[-1][2]:.6f}  {rows[-1][3]:.5f}  {rows[-1][4]:.3f}")
    best_nll = min(rows, key=lambda r: r[1])
    ok = [r for r in rows if r[4] <= SAT_CAP]
    chosen = min(ok, key=lambda r: r[1]) if ok else best_nll
    lam = chosen[0]
    print(f"\nbest CV-NLL lambda {best_nll[0]:.1e} (NLL {best_nll[1]:.6f}, sat {best_nll[4]:.2f})")
    print(f"chosen lambda {lam:.1e}: CV NLL {chosen[1]:.6f}  Brier {chosen[2]:.6f}  acc {chosen[3]:.5f}  sat {chosen[4]:.3f}"
          f"  (rule: lowest CV NLL with sat <= {SAT_CAP})")

    # Holdout-fold report: fit on folds 1..4, evaluate on fold 0.
    va = fold == 0
    w_tr = fit_newton(X[~va], y[~va], off[~va], lam)
    base_va = metrics(off[va], y[va])
    hand_va = metrics(off[va] + X[va] @ w_tr, y[va])
    print("\nholdout fold (episodes % 5 == 0):")
    print(f"  rows {int(va.sum())}  W only: NLL {base_va[0]:.6f}  Brier {base_va[1]:.4f}  acc {base_va[2]:.4f}")
    print(f"  W+hand:         NLL {hand_va[0]:.6f}  Brier {hand_va[1]:.4f}  acc {hand_va[2]:.4f}")
    print(f"  delta:          NLL {hand_va[0] - base_va[0]:+.6f}  Brier {hand_va[1] - base_va[1]:+.6f}")

    # Final fit on all rows.
    print("\nfinal fit on all rows:")
    w_all = fit_newton(X, y, off, lam, verbose=True)
    print("\nweights (canonical order):")
    for nm, val in zip(FEATURES, w_all):
        print(f"  {nm:22s} {val:+.5f}")

    print("\nreference one-card logit deltas (ph/fh = remaining headroom fractions):")
    refs = [
        ("Check", dict(active={"check": 1})),
        ("Double-Fist", dict(active={"double_fist": 1})),
        ("Cool Off", dict(active={"cool_off": 1})),
        ("Doping", dict(active={"doping": 1})),
        ("LiverLv2", dict(liver_lv=2)),
    ]
    for ph, fh in [(0.5, 0.5), (0.1, 0.5), (0.5, 0.1)]:
        parts = [f"{label} {float(w_all @ feature_vec(ph=ph, fh=fh, **kw)):+.3f}" for label, kw in refs]
        print(f"  ph={ph:.1f} fh={fh:.1f}: " + "  ".join(parts))
    print("\nP(win round) by hand at ph=fh=0.5 (rows: hand; columns W=0.10 0.25 0.50 0.80):")
    hands = [
        ("empty", {}),
        ("1 Check", {"check": 1}),
        ("1 Double-Fist", {"double_fist": 1}),
        ("1 Cool Off", {"cool_off": 1}),
        ("2 Check", {"check": 2}),
        ("Check+DF", {"check": 1, "double_fist": 1}),
        ("3Chk+DF+CO", {"check": 3, "double_fist": 1, "cool_off": 1}),
    ]
    for nm, act in hands:
        v = feature_vec(active=act)
        pv = " ".join(f"{float(sigmoid(np.log(wv / (1 - wv)) + v @ w_all)):.3f}" for wv in (0.10, 0.25, 0.50, 0.80))
        print(f"  {nm:14s} {pv}")

    if not args.no_write:
        doc = {
            "version": 1,
            "spec": "logit P(win round) = logit(clamp(W(p_max,f_max,p_alc,f_alc), 1e-3, 1-1e-3)) + sum_j weights[j] * features[j]",
            "features": FEATURES,
            "weights": [float(v) for v in w_all],
            "val": {
                "dataset": name,
                "rows": int(n),
                "episodes": n_ep,
                "label_rate": round(float(y.mean()), 6),
                "lambda": lam,
                "cv_nll_w": round(float(np.mean(base_nll)), 6),
                "cv_nll_hand": round(chosen[1], 6),
                "cv_brier_w": round(float(np.mean(base_brier)), 6),
                "cv_brier_hand": round(chosen[2], 6),
                "holdout_nll_w": round(base_va[0], 6),
                "holdout_nll_hand": round(hand_va[0], 6),
                "holdout_brier_w": round(base_va[1], 6),
                "holdout_brier_hand": round(hand_va[1], 6),
                "saturation_frac": round(chosen[4], 3),
                "folds": "episode % 5",
            },
            "note": "fitted by tools/tune/fit_hand_values.py on tools/tune/data/handrows_noise.* (greedy actor, 25% random legal SelectGlass picks; see benchmarks/diag/hand_values_report.md)",
        }
        OUT.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
