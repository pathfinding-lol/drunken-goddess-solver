"""Soft-target fine-tune of the pukey v9 actor (ideas T2/T3 in docs/IDEAS_PUKEY_STRATEGY_V3.md).

Shard format v2 (written by `tools/policy/gen`): the v1 files (`obs.f16`, `mask.u64`, `act.u8`,
`w.f32`) plus per-row metadata `round.u8`, `lp.u8`, `busts.u8`, `phase.u8` (0 pick, 1 trick,
2 discard, 3 fam, 4 macro, 5 other), `soft_n.u8` (0 = row not labeled), `soft_idx.u8` (N x K
candidate action ids, 255 = pad) and `soft_u.f16` (N x K rollout utilities U(a), 0 = pad).

For a labeled row the target is the pukey-style soft policy over the stored candidates:

    pi*(a) proportional to pi_0(a) * exp(U(a) / tau)

with tau = `--tau-combat` for combat rows (phase 0 pick, 1 trick) and `--tau-macro` otherwise,
where pi_0 is the frozen base actor. The loss on a batch is

    soft_weight * mean_labeled CE(pi* || pi_model)
  + ce_weight   * mean_unlabeled CE(act, pi_model)      (default off)
  + anchor_kl   * mean KL(pi_0 || pi_model)             (all batch rows, masked)

Batches are round-uniform (4 round buckets 0-8, 9-24, 25-54, 55+; `--round-uniform 0` turns
this off) and crisis rows (`lp == 0`) get `--crisis-boost` times the sampling weight. The
holdout split is the last `--holdout-frac` of rows (plain slice, not sampled).

A v1 shard (no soft files) loads with every row unlabeled: then only the anchor term acts.
The checkpoint is a standard `.pukey` file: only actor tensors change (same save/reload path
as `train_policy.py`), so `reflux-solver campaign --agent pukey-policy --model <ckpt>` loads it.

Examples
--------
    tools/policy/.venv/Scripts/python.exe tools/policy/train_soft.py \
        --data tools/policy/data/soft_r1 --steps 1200 --batch 512 --lr 5e-5 --anchor-kl 0.05 \
        --out models/policy_soft_r1.pukey --report tools/policy/runs/soft_r1_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import pukey_io  # noqa: E402
import train_policy  # noqa: E402
from policy_model import ActorNet, DEFAULT_INIT, load_shard_arrays, select_greedy_batched  # noqa: E402

NEG = -1e9


# ------------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------------
def _parse_meta(shard_dir: str) -> dict:
    meta: dict[str, str] = {}
    with open(os.path.join(shard_dir, "meta.txt"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
    return meta


def _opt_u8(shard_dir: str, name: str, n: int, default: int = 0) -> np.ndarray:
    p = os.path.join(shard_dir, name)
    if os.path.isfile(p) and os.path.getsize(p) >= n:
        return np.fromfile(p, dtype=np.uint8, count=n)
    return np.full(n, default, dtype=np.uint8)


def load_one_shard(shard_dir: str) -> dict:
    """Load one v1 or v2 shard. obs stays float16 in RAM (cast per batch)."""
    meta = _parse_meta(shard_dir)
    n = int(meta["n"])
    obs_dim = int(meta.get("obs_dim", 398))
    k_actions = int(meta.get("num_actions", 48))
    with open(os.path.join(shard_dir, "obs.f16"), "rb") as f:
        obs = np.fromfile(f, dtype="<f2", count=n * obs_dim).reshape(n, obs_dim)
    with open(os.path.join(shard_dir, "mask.u64"), "rb") as f:
        bits = np.fromfile(f, dtype="<u8", count=n)
    ok = ((bits[:, None] >> np.arange(k_actions, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(bool)
    with open(os.path.join(shard_dir, "act.u8"), "rb") as f:
        act = np.fromfile(f, dtype=np.uint8, count=n).astype(np.int64)
    with open(os.path.join(shard_dir, "w.f32"), "rb") as f:
        w = np.fromfile(f, dtype="<f4", count=n).astype(np.float32)
    if not ok.any(axis=1).all():
        raise ValueError(f"{shard_dir}: a row has no legal action")
    if not ok[np.arange(n), act].all():
        raise ValueError(f"{shard_dir}: a target action is not legal")
    rnd = _opt_u8(shard_dir, "round.u8", n)
    lp = _opt_u8(shard_dir, "lp.u8", n)
    busts = _opt_u8(shard_dir, "busts.u8", n)
    phase = _opt_u8(shard_dir, "phase.u8", n, 5)
    soft_n = _opt_u8(shard_dir, "soft_n.u8", n)
    cls = _opt_u8(shard_dir, "class.u8", n)
    p_idx = os.path.join(shard_dir, "soft_idx.u8")
    p_u = os.path.join(shard_dir, "soft_u.f16")
    has_soft = os.path.isfile(p_idx) and os.path.isfile(p_u) and os.path.getsize(p_u) > 0
    if has_soft and n > 0:
        k = int(meta.get("cand_k", 3))
        if os.path.getsize(p_u) != n * k * 2:
            k = max(1, os.path.getsize(p_u) // (2 * n))
        soft_idx = np.fromfile(p_idx, dtype=np.uint8, count=n * k).reshape(n, k).astype(np.int64)
        soft_u = np.fromfile(p_u, dtype="<f2", count=n * k).reshape(n, k).astype(np.float32)
        soft_n = np.minimum(soft_n, np.uint8(k))
    else:
        k = 3
        soft_idx = np.zeros((n, k), dtype=np.int64)
        soft_u = np.zeros((n, k), dtype=np.float32)
        soft_n = np.zeros(n, dtype=np.uint8)
    if not np.isfinite(soft_u).all():
        raise ValueError(f"{shard_dir}: non-finite soft utilities")
    return {
        "meta": meta, "n": n, "episodes": int(meta.get("episodes", 0)),
        "obs": obs, "ok": ok, "act": act, "w": w,
        "round": rnd, "lp": lp, "busts": busts, "phase": phase,
        "class": cls,
        "soft_n": soft_n, "soft_idx": soft_idx, "soft_u": soft_u,
    }


def load_data(shard_dirs: list[str], holdout_frac: float) -> dict:
    parts = [load_one_shard(d) for d in shard_dirs]
    k = parts[0]["soft_idx"].shape[1]
    for p in parts[1:]:
        if p["soft_idx"].shape[1] != k:
            raise ValueError(f"shards disagree on candidate count: {k} vs {p['soft_idx'].shape[1]}")
    cat = lambda key, dt=None: np.concatenate([p[key] for p in parts], axis=0)
    n = int(sum(p["n"] for p in parts))
    n_hold = int(round(n * holdout_frac)) if holdout_frac > 0 else 0
    n_train = n - n_hold
    if n_hold > 0 and n_train < 512:
        raise ValueError(f"holdout split leaves only {n_train} training rows; lower --holdout-frac")
    obs = np.ascontiguousarray(cat("obs"))
    data = {
        "shards": list(shard_dirs),
        "meta": parts[0]["meta"],
        "n": n, "n_train": n_train, "n_hold": n_hold, "k": k,
        "obs": torch.from_numpy(obs),  # float16
        "ok": torch.from_numpy(np.ascontiguousarray(cat("ok"))),
        "act": torch.from_numpy(np.ascontiguousarray(cat("act"))),
        "w": torch.from_numpy(np.ascontiguousarray(cat("w"))),
        "round": np.ascontiguousarray(cat("round")),
        "lp": np.ascontiguousarray(cat("lp")),
        "busts": np.ascontiguousarray(cat("busts")),
        "phase": torch.from_numpy(np.ascontiguousarray(cat("phase")).astype(np.int64)),
        "class": np.ascontiguousarray(cat("class")),
        "soft_n": torch.from_numpy(np.ascontiguousarray(cat("soft_n"))),
        "soft_idx": torch.from_numpy(np.ascontiguousarray(cat("soft_idx"))),
        "soft_u": torch.from_numpy(np.ascontiguousarray(cat("soft_u"))),
    }
    data["n_labeled"] = int((data["soft_n"] > 0).sum())
    data["n_labeled_train"] = int((data["soft_n"][:n_train] > 0).sum())
    data["n_labeled_hold"] = int((data["soft_n"][n_train:] > 0).sum())
    data["labeled_frac"] = data["n_labeled"] / max(n, 1)
    data["episodes"] = int(sum(p["episodes"] for p in parts))
    cls_tr = data["class"][:n_train]
    data["class_counts_train"] = {int(c): int((cls_tr == c).sum()) for c in range(4)}
    # crisis rows (lp == 0) and round buckets over the training split
    lp_tr = data["lp"][:n_train]
    data["crisis_frac_train"] = float((lp_tr == 0).mean()) if n_train else 0.0
    return data


def subset_labeled(data: dict, holdout_frac: float) -> dict:
    """Keep only rows that have a soft target (`soft_n > 0`), in original order.

    The holdout is the last `holdout_frac` of the labeled rows. The round/lp arrays are
    rebuilt too, so the sampler and the crisis boost act on labeled rows only.
    """
    idx = np.nonzero((data["soft_n"] > 0).numpy())[0]
    n = int(idx.size)
    n_hold = int(round(n * holdout_frac)) if holdout_frac > 0 else 0
    n_train = n - n_hold
    it = torch.from_numpy(idx.astype(np.int64))
    out = dict(data)
    out["obs"] = data["obs"][it]
    out["ok"] = data["ok"][it]
    out["act"] = data["act"][it]
    out["w"] = data["w"][it]
    out["round"] = data["round"][idx]
    out["lp"] = data["lp"][idx]
    out["busts"] = data["busts"][idx]
    out["phase"] = data["phase"][it]
    out["class"] = data["class"][idx]
    out["soft_n"] = data["soft_n"][it]
    out["soft_idx"] = data["soft_idx"][it]
    out["soft_u"] = data["soft_u"][it]
    out["n"] = n
    out["n_train"] = n_train
    out["n_hold"] = n_hold
    out["n_labeled"] = n
    out["n_labeled_train"] = n_train
    out["n_labeled_hold"] = n_hold
    out["labeled_frac"] = 1.0 if n else 0.0
    lp_tr = out["lp"][:n_train]
    out["crisis_frac_train"] = float((lp_tr == 0).mean()) if n_train else 0.0
    return out


class RoundSampler:
    """Round-uniform buckets with a crisis boost for rows on the last life (`lp == 0`)."""

    def __init__(self, data: dict, n: int, seed: int, round_uniform: bool, crisis_boost: float,
                 class_weights=None, class_cap: float = 0.0):
        self.rng = np.random.default_rng(seed)
        self.class_of = data["class"][:n].astype(np.int64) if "class" in data else None
        self.class_cap = float(class_cap or 0.0)
        r = data["round"][:n].astype(np.int64)
        w = np.where(data["lp"][:n] == 0, float(max(crisis_boost, 0.0)), 1.0)
        if class_weights is not None and len(class_weights) > 0 and "class" in data:
            cw = np.asarray(class_weights, dtype=np.float64)
            cls = data["class"][:n].astype(np.int64)
            cls = np.clip(cls, 0, cw.size - 1)
            w = w * cw[cls]
        if w.sum() <= 0:
            w = np.ones(n)
        parts = []
        if round_uniform:
            b = np.where(r <= 8, 0, np.where(r <= 24, 1, np.where(r <= 54, 2, 3)))
            for k in range(4):
                idx = np.nonzero(b == k)[0]
                if idx.size == 0:
                    continue
                # every non-empty bucket gets the same batch share (equal mass per bucket)
                parts.append([idx, w[idx] / w[idx].sum(), 1.0])
        if not parts:
            idx = np.arange(n)
            parts = [[idx, w / w.sum(), 1.0]]
        s = sum(p[2] for p in parts)
        self.parts = [(idx, prob, share / s) for idx, prob, share in parts]

    def _draw(self, batch: int) -> np.ndarray:
        shares = np.array([sh for _, _, sh in self.parts])
        raw = shares * batch
        cnt = np.floor(raw).astype(int)
        rem = batch - int(cnt.sum())
        if rem > 0:
            order = np.argsort(-(raw - cnt), kind="stable")
            for j in range(rem):
                cnt[order[j % len(order)]] += 1
        out = np.empty(batch, dtype=np.int64)
        pos = 0
        for (idx, prob, _), c in zip(self.parts, cnt):
            if c <= 0:
                continue
            out[pos:pos + c] = self.rng.choice(idx, size=int(c), replace=True, p=prob)
            pos += int(c)
        return out

    def sample(self, batch: int) -> np.ndarray:
        out = self._draw(batch)
        if self.class_of is None or self.class_cap <= 0.0 or batch <= 0:
            return out
        # Cap the sampled share of each class tag (1, 2, 3) at class_cap * batch.
        cap = int(np.floor(self.class_cap * batch + 1e-9))
        if cap < 1:
            return out
        cls = self.class_of[out]
        for _ in range(8):
            over = [(t, int((cls == t).sum()) - cap) for t in (1, 2, 3) if int((cls == t).sum()) > cap]
            if not over:
                break
            need = sum(x for _, x in over)
            keep = np.ones(batch, dtype=bool)
            counts = {t: int((cls == t).sum()) for t in (1, 2, 3)}
            for t, x in over:
                pos = np.nonzero(cls == t)[0]
                drop = self.rng.choice(pos, size=x, replace=False)
                keep[drop] = False
                counts[t] -= x
            blocked = [t for t in (1, 2, 3) if counts[t] >= cap]
            fill = []
            filled = 0
            tries = 0
            while filled < need and tries < 2000:
                tries += 1
                cand = self._draw(max(need * 2, 64))
                ccls = self.class_of[cand]
                ok = np.ones(cand.size, dtype=bool)
                for t in blocked:
                    ok &= (ccls != t)
                cand = cand[ok]
                if cand.size == 0:
                    continue
                take = int(min(need - filled, cand.size))
                fill.append(cand[:take])
                filled += take
            if filled < need:
                break
            out[~keep] = np.concatenate(fill)
            cls = self.class_of[out]
        return out


# ------------------------------------------------------------------------------------------------
# Soft-target terms
# ------------------------------------------------------------------------------------------------
def soft_terms(lp_m, blp, ok, s_n, s_idx, s_u, phase, tau_combat, tau_macro):
    """Per-row soft-target CE (nats), top-1 match and validity over stored candidates.

    lp_m, blp: (B, A) masked log-probs of model and base; ok: (B, A) bool.
    Returns (ce_rows [B] float, top1_rows [B] bool, labeled [B] bool, valid_cnt [B] int).
    Rows with s_n == 0 are unlabeled (ce 0, top1 False).
    """
    b, a = lp_m.shape
    k = s_idx.shape[1]
    ar = torch.arange(k, device=lp_m.device)[None, :]
    safe = s_idx.clamp(0, a - 1)
    ok_c = ok.gather(1, safe) & (ar < s_n[:, None].long())
    labeled = (s_n > 0) & ok_c.any(dim=1)
    logp0 = blp.gather(1, safe)
    logpm = lp_m.gather(1, safe).masked_fill(~ok_c, 0.0)
    is_combat = (phase == 0) | (phase == 1)
    tau = torch.where(is_combat, torch.full_like(phase, 0.0, dtype=torch.float32) + tau_combat,
                      torch.full_like(phase, 0.0, dtype=torch.float32) + tau_macro)[:, None]
    logits = torch.where(ok_c, logp0 + s_u / tau, torch.full_like(s_u, NEG))
    logpt = torch.log_softmax(logits, dim=-1)
    pt = torch.exp(logpt)
    ce_rows = -(pt * logpm).sum(dim=-1)
    ce_rows = torch.where(labeled, ce_rows, torch.zeros_like(ce_rows))
    top1_rows = (logits.argmax(dim=-1) == logpm.masked_fill(~ok_c, NEG).argmax(dim=-1)) & labeled
    return ce_rows, top1_rows, labeled, ok_c.sum(dim=-1)


def anchor_kl_rows(blp, lp_m, ok):
    pb = torch.exp(blp) * ok.to(blp.dtype)
    return (pb * torch.where(ok, blp - lp_m, torch.zeros_like(lp_m))).sum(dim=-1)


# ------------------------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, base, data: dict, sl: slice, dev, tau_combat, tau_macro, chunk: int = 4096) -> dict:
    model.eval()
    base.eval()
    start = sl.start or 0
    stop = sl.stop if sl.stop is not None else data["n"]
    n = max(stop - start, 0)
    s_ce_m = s_ce_b = 0.0
    s_top_m = s_top_b = 0
    n_lab = 0
    agree = 0
    kl_sum = 0.0
    ce_un_m = 0.0
    n_un = 0
    for i in range(start, stop, chunk):
        j = min(i + chunk, stop)
        obs = data["obs"][i:j].float().to(dev)
        ok = data["ok"][i:j].to(dev)
        act = data["act"][i:j].to(dev)
        s_n = data["soft_n"][i:j].to(dev)
        s_idx = data["soft_idx"][i:j].to(dev)
        s_u = data["soft_u"][i:j].to(dev)
        ph = data["phase"][i:j].to(dev)
        lp_m = model(obs, ok)
        blp = base(obs, ok)
        kl_sum += float(anchor_kl_rows(blp, lp_m, ok).sum())
        agree += int((select_greedy_batched(lp_m, ok) == select_greedy_batched(blp, ok)).sum())
        ce_m, top_m, labeled, _ = soft_terms(lp_m, blp, ok, s_n, s_idx, s_u, ph, tau_combat, tau_macro)
        ce_b, top_b, _, _ = soft_terms(blp, blp, ok, s_n, s_idx, s_u, ph, tau_combat, tau_macro)
        nl = int(labeled.sum())
        n_lab += nl
        s_ce_m += float(ce_m[labeled].sum())
        s_ce_b += float(ce_b[labeled].sum())
        s_top_m += int(top_m[labeled].sum())
        s_top_b += int(top_b[labeled].sum())
        un = ~labeled
        nu = int(un.sum())
        if nu:
            ce_un_m += float((-lp_m[un].gather(1, act[un][:, None]).squeeze(1)).sum())
            n_un += nu
    if model.training:
        model.train()
    return {
        "n": int(n),
        "n_labeled": int(n_lab),
        "labeled_frac": n_lab / max(n, 1),
        "soft_ce": (s_ce_m / n_lab) if n_lab else None,
        "soft_top1": (s_top_m / n_lab) if n_lab else None,
        "base_soft_ce": (s_ce_b / n_lab) if n_lab else None,
        "base_soft_top1": (s_top_b / n_lab) if n_lab else None,
        "agree_base_greedy": agree / max(n, 1),
        "anchor_kl": kl_sum / max(n, 1),
        "ce_unlabeled": (ce_un_m / n_un) if n_un else None,
    }


# ------------------------------------------------------------------------------------------------
# Train
# ------------------------------------------------------------------------------------------------
def train(args) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    t_start = time.time()
    data = load_data(args.data, args.holdout_frac)
    if getattr(args, "labeled_only", 0):
        data = subset_labeled(data, args.holdout_frac)
    base_state = pukey_io.load_pukey(args.init)
    pukey_io.validate_state(base_state)
    meta = base_state["meta"]

    base = ActorNet(meta).to(dev)
    base.load_actor_weights(base_state["weights"])
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    model = ActorNet(meta).to(dev)
    model.load_actor_weights(base_state["weights"])
    model.train()

    n_train = data["n_train"]
    hold_sl = slice(n_train, data["n"])

    hold_before = evaluate(model, base, data, hold_sl, dev, args.tau_combat, args.tau_macro) if data["n_hold"] else None
    base_hold = evaluate(base, base, data, hold_sl, dev, args.tau_combat, args.tau_macro) if data["n_hold"] else None

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sampler = RoundSampler(data, n_train, args.seed, bool(args.round_uniform), args.crisis_boost,
                           getattr(args, "class_weights", None), getattr(args, "class_cap", 0.0))

    log = []
    t0 = time.time()
    samples = 0
    for step in range(1, args.steps + 1):
        ids = torch.from_numpy(sampler.sample(args.batch))
        obs = data["obs"][ids].float().to(dev)
        ok = data["ok"][ids].to(dev)
        act = data["act"][ids].to(dev)
        s_n = data["soft_n"][ids].to(dev)
        s_idx = data["soft_idx"][ids].to(dev)
        s_u = data["soft_u"][ids].to(dev)
        ph = data["phase"][ids].to(dev)

        lp = model(obs, ok)
        with torch.no_grad():
            blp = base(obs, ok)
        kl = anchor_kl_rows(blp, lp, ok).mean()

        ce_rows, top1_rows, labeled, _ = soft_terms(lp, blp, ok, s_n, s_idx, s_u, ph, args.tau_combat, args.tau_macro)
        n_lab = int(labeled.sum())
        if n_lab:
            soft_loss = ce_rows[labeled].mean()
        else:
            soft_loss = lp.new_zeros(())
        un = ~labeled
        n_un = int(un.sum())
        if n_un and args.ce_weight > 0:
            ce_loss = (-lp[un].gather(1, act[un][:, None]).squeeze(1)).mean()
        else:
            ce_loss = lp.new_zeros(())
        loss = args.soft_weight * soft_loss + args.ce_weight * ce_loss + args.anchor_kl * kl

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        samples += int(args.batch)

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            with torch.no_grad():
                agree = float((select_greedy_batched(lp, ok) == select_greedy_batched(blp, ok)).float().mean())
                top1 = float(top1_rows[labeled].float().mean()) if n_lab else float("nan")
            rec = {
                "step": step, "loss": float(loss.detach()), "soft_ce": float(soft_loss.detach()),
                "ce": float(ce_loss.detach()), "kl": float(kl.detach()), "labeled": n_lab,
                "top1_pi": top1, "agree_base": agree,
                "samples_per_s": samples / max(time.time() - t0, 1e-9), "elapsed_s": time.time() - t0,
            }
            log.append(rec)
            print(
                f"step {step:5d} loss {rec['loss']:.4f} soft {rec['soft_ce']:.4f} ce {rec['ce']:.4f} kl {rec['kl']:.5f} "
                f"top1_pi {rec['top1_pi']:.3f} agree {rec['agree_base']:.4f} lab {n_lab}/{args.batch} "
                f"samples/s {rec['samples_per_s']:.0f} t {rec['elapsed_s']:.1f}s",
                flush=True,
            )

    train_seconds = time.time() - t0
    hold_after = evaluate(model, base, data, hold_sl, dev, args.tau_combat, args.tau_macro) if data["n_hold"] else None

    ckpt = train_policy.save_checkpoint(base_state, model, args.out) if args.out else None
    recheck = None
    if args.out:
        small = {"obs": data["obs"][:16].float(), "ok": data["ok"][:16]}
        recheck = train_policy.reload_check(meta, args.out, small, dev)
    peak_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if dev.type == "cuda" else 0.0
    samples_per_s = samples / max(train_seconds, 1e-9)
    summary = {
        "steps": args.steps, "batch": args.batch, "train_seconds": train_seconds,
        "total_seconds": time.time() - t_start, "samples": samples, "samples_per_s": samples_per_s,
        "device": str(dev), "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None, "peak_gpu_mb": peak_mb,
        "params_actor": int(sum(p.numel() for p in model.parameters())),
    }
    return {
        "config": {k: v for k, v in vars(args).items()},
        "data": {
            "shards": data["shards"], "n": data["n"], "n_train": n_train, "n_hold": data["n_hold"],
            "episodes": data["episodes"], "cand_k": data["k"], "n_labeled": data["n_labeled"],
            "n_labeled_train": data["n_labeled_train"], "n_labeled_hold": data["n_labeled_hold"],
            "labeled_frac": data["labeled_frac"], "crisis_frac_train": data["crisis_frac_train"],
            "meta": data["meta"],
        },
        "holdout_before": hold_before, "base_holdout": base_hold, "holdout_after": hold_after,
        "log": log, "summary": summary, "checkpoint": ckpt, "reload_check": recheck,
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Soft-target (pi_0 * exp(U/tau)) fine-tune of the pukey v9 actor.")
    ap.add_argument("--data", nargs="+", default=["tools/policy/data/smoke4"], help="shard directories (v1 or v2)")
    ap.add_argument("--init", default=DEFAULT_INIT, help="init checkpoint (.pukey)")
    ap.add_argument("--out", default=None, help="output checkpoint (.pukey)")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--anchor-kl", type=float, default=0.05, help="weight of mean KL(base || model)")
    ap.add_argument("--soft-weight", type=float, default=1.0, help="weight of the soft-target CE")
    ap.add_argument("--ce-weight", type=float, default=0.0, help="weight of CE(act) on unlabeled rows (default off)")
    ap.add_argument("--labeled-only", type=int, default=0, help="1 = train only on rows with a soft target (labels up-weight x100)")
    ap.add_argument("--round-uniform", type=int, default=1, help="1 = round-uniform buckets, 0 = plain uniform")
    ap.add_argument("--crisis-boost", type=float, default=2.0, help="sampling weight multiplier for rows with lp == 0")
    ap.add_argument("--class-weights", default="", help="comma list of sampling weights for class.u8 0,1,2,3 (empty = off)")
    ap.add_argument("--class-cap", type=float, default=0.0, help="max sampled share of each class tag 1,2,3 per batch (0 = off; e.g. 0.4)")
    ap.add_argument("--tau-combat", type=float, default=2.0)
    ap.add_argument("--tau-macro", type=float, default=3.0)
    ap.add_argument("--grad-clip", type=float, default=1.0, help="max grad norm (0 = off)")
    ap.add_argument("--holdout-frac", type=float, default=0.05, help="last fraction of rows held out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--report", default=None, help="write the full JSON report here")
    return ap.parse_args(argv)


def _fmt(x, spec=".4f"):
    return "n/a" if x is None else format(x, spec)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.class_weights:
        args.class_weights = [float(x) for x in args.class_weights.split(",")]
    else:
        args.class_weights = None
    report = train(args)
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print("REPORT", args.report)
    s = report["summary"]
    hb, ha, bh = report.get("holdout_before"), report.get("holdout_after"), report.get("base_holdout")
    rc = report.get("reload_check") or {}
    ck = report.get("checkpoint") or {}
    d = report["data"]
    print(
        "SUMMARY steps={st} seconds={sec:.2f} samples/s={sps:.0f} device={dev} peak_gpu_mb={mb:.1f} "
        "n={n} labeled={nl} ({lf:.3f})".format(
            st=s["steps"], sec=s["train_seconds"], sps=s["samples_per_s"], dev=s["device"],
            mb=s["peak_gpu_mb"], n=d["n"], nl=d["n_labeled"], lf=d["labeled_frac"],
        )
    )
    if hb and ha:
        print(
            "HOLDOUT n={n} labeled={nl} soft_ce={c0}->{c1} (base {cb}) top1_pi={t0}->{t1} (base {tb}) "
            "base_agree={a0}->{a1} kl={k0}->{k1}".format(
                n=ha["n"], nl=ha["n_labeled"], c0=_fmt(hb["soft_ce"]), c1=_fmt(ha["soft_ce"]),
                cb=_fmt(bh["soft_ce"] if bh else None), t0=_fmt(hb["soft_top1"], ".4f"),
                t1=_fmt(ha["soft_top1"], ".4f"), tb=_fmt(bh["soft_top1"] if bh else None, ".4f"),
                a0=_fmt(hb["agree_base_greedy"]), a1=_fmt(ha["agree_base_greedy"]),
                k0=_fmt(hb["anchor_kl"], ".5f"), k1=_fmt(ha["anchor_kl"], ".5f"),
            )
        )
    if ck:
        print(
            "CKPT {path} bytes={bytes} actor_tensors={at} reload_diff={d:.2e} reload_greedy={g}/{r}".format(
                path=ck["path"], bytes=ck["bytes"], at=ck["actor_tensors"],
                d=rc.get("reload_max_abs_diff_logprobs", float("nan")), g=rc.get("reload_greedy_agree", -1),
                r=rc.get("reload_rows", -1),
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
