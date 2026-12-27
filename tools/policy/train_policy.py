"""Fine-tune the pukey v9 actor on policy_gen shards (GPU: RTX 4070, torch CUDA).

Loss = weighted masked cross-entropy to the shard target action (the exact-plus-critic `reflux`
teacher; weight 1.0 where it agrees with the plain actor, `--override-weight` where it overrides)
+ `--anchor-kl` * mean KL(base actor || model) to limit drift away from the v9 actor.

The checkpoint is a standard `.pukey` file: only `actor.*` tensors change; critic tensors and
`bin_centers` are copied from the init file, so `reflux-solver campaign --agent pukey-policy
--model <ckpt>` loads it directly.

Examples
--------
    # tiny smoke run (about 10 s on the GPU)
    tools/policy/.venv/Scripts/python.exe tools/policy/train_policy.py \
        --data tools/policy/data/smoke4 --steps 80 --batch 512 --lr 1e-4 --anchor-kl 0.05 \
        --out models/policy_smoke.pukey --report tools/policy/runs/smoke_report.json

    # evaluate an existing checkpoint on a shard's holdout split
    tools/policy/.venv/Scripts/python.exe tools/policy/train_policy.py \
        --eval-only --init models/policy_smoke.pukey --data tools/policy/data/smoke4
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

import policy_model  # noqa: E402
import pukey_io  # noqa: E402
from policy_model import ActorNet, DEFAULT_INIT, load_shard_arrays, select_greedy_batched  # noqa: E402


# ------------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------------
def load_data(shard_dirs: list[str], holdout_frac: float) -> dict:
    obs_l, ok_l, act_l, w_l = [], [], [], []
    metas = []
    for d in shard_dirs:
        sh = load_shard_arrays(d)
        metas.append(sh["meta"])
        obs_l.append(sh["obs"])
        ok_l.append(sh["ok"])
        act_l.append(sh["act"])
        w_l.append(sh["w"])
    obs = np.concatenate(obs_l, axis=0)
    ok = np.concatenate(ok_l, axis=0)
    act = np.concatenate(act_l, axis=0)
    w = np.concatenate(w_l, axis=0)
    n = obs.shape[0]
    n_hold = int(round(n * holdout_frac)) if holdout_frac > 0 else 0
    n_train = n - n_hold
    if n_hold > 0 and n_train < 1000:
        raise ValueError(f"holdout split leaves only {n_train} training rows; lower --holdout-frac")
    return {
        "shards": list(shard_dirs),
        "meta": metas[0],
        "n": n,
        "n_train": n_train,
        "n_hold": n_hold,
        "obs": torch.from_numpy(obs),
        "ok": torch.from_numpy(ok),
        "act": torch.from_numpy(act),
        "w": torch.from_numpy(w),
        "override_weight": float(np.max(w)) if n else 1.0,
    }


def _slice(data: dict, sl: slice, dev: torch.device) -> tuple[torch.Tensor, ...]:
    return (
        data["obs"][sl].to(dev, non_blocking=True),
        data["ok"][sl].to(dev, non_blocking=True),
        data["act"][sl].to(dev, non_blocking=True),
        data["w"][sl].to(dev, non_blocking=True),
    )


# ------------------------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model: ActorNet, base: ActorNet, data: dict, sl: slice, dev: torch.device, chunk: int = 4096) -> dict:
    """Metrics on rows[sl]: CE, base-greedy agreement, target accuracy on override / plain rows."""
    was_training = model.training
    model.eval()
    base.eval()
    n_rows = len(data["act"][sl])
    ce_sum = wce_sum = w_sum = 0.0
    agree = 0
    ov_ok = ov_n = 0
    non_ok = non_n = 0
    start = sl.start or 0
    stop = sl.stop if sl.stop is not None else data["n"]
    for i in range(start, stop, chunk):
        j = min(i + chunk, stop)
        obs = data["obs"][i:j].to(dev)
        ok = data["ok"][i:j].to(dev)
        act = data["act"][i:j].to(dev)
        w = data["w"][i:j].to(dev)
        lp = model(obs, ok)
        blp = base(obs, ok)
        ce = -lp.gather(1, act[:, None]).squeeze(1)
        g = select_greedy_batched(lp, ok)
        gb = select_greedy_batched(blp, ok)
        agree += int((g == gb).sum())
        ov = w > 1.0
        ov_ok += int(((g == act) & ov).sum())
        ov_n += int(ov.sum())
        non_ok += int(((g == act) & ~ov).sum())
        non_n += int((~ov).sum())
        ce_sum += float(ce.sum())
        wce_sum += float((w * ce).sum())
        w_sum += float(w.sum())
    if was_training:
        model.train()
    return {
        "n": int(n_rows),
        "ce_to_target": ce_sum / max(n_rows, 1),
        "weighted_ce_to_target": wce_sum / max(w_sum, 1.0),
        "target_acc": (ov_ok + non_ok) / max(n_rows, 1),
        "agree_base_greedy": agree / max(n_rows, 1),
        "override_acc": ov_ok / max(ov_n, 1),
        "override_n": int(ov_n),
        "non_override_acc": non_ok / max(non_n, 1),
        "non_override_n": int(non_n),
    }


@torch.no_grad()
def batch_metrics(model: ActorNet, base: ActorNet, obs, ok, act, w) -> dict:
    lp = model(obs, ok)
    blp = base(obs, ok)
    ce = -lp.gather(1, act[:, None]).squeeze(1)
    loss_ce = (w * ce).sum() / w.sum()
    pb = torch.exp(blp) * ok.to(blp.dtype)
    kl_rows = (pb * torch.where(ok, blp - lp, torch.zeros_like(lp))).sum(dim=-1)
    kl = kl_rows.mean()
    g = select_greedy_batched(lp, ok)
    gb = select_greedy_batched(blp, ok)
    ov = w > 1.0
    ov_n = int(ov.sum())
    return {
        "ce": float(loss_ce),
        "kl": float(kl),
        "agree_base": float((g == gb).float().mean()),
        "override_acc": float((g[ov] == act[ov]).float().mean()) if ov_n else None,
        "override_n": ov_n,
    }


# ------------------------------------------------------------------------------------------------
# Checkpoint helpers
# ------------------------------------------------------------------------------------------------
def save_checkpoint(base_state: dict, model: ActorNet, out_path: str) -> dict:
    new_actor = model.export_actor_weights()
    missing = sorted(set(pukey_io.ACTOR_WEIGHT_KEYS) - set(new_actor))
    if missing:
        raise RuntimeError(f"exported actor is missing tensors: {missing[:4]}")
    state = pukey_io.replace_actor(base_state, new_actor)
    csum, nbytes = pukey_io.save_pukey(out_path, state)
    return {"path": out_path, "bytes": int(nbytes), "checksum": int(csum), "actor_tensors": len(new_actor)}


def reload_check(base_state_meta: dict, out_path: str, data: dict, dev: torch.device, rows: int = 16) -> dict:
    """Reload the saved file, validate it, and compare torch vs numpy forward on a few rows."""
    st = pukey_io.load_pukey(out_path)
    pukey_io.validate_state(st)
    net = ActorNet(st["meta"])
    net.load_actor_weights(st["weights"])
    net.eval()
    with torch.no_grad():
        lp_t = net(data["obs"][:rows], data["ok"][:rows]).cpu().numpy()
    obs_np = data["obs"][:rows].numpy()
    ok_np = data["ok"][:rows].numpy()
    lp_n = np.stack([pukey_io.forward_actor(st, obs_np[i], ok_np[i]) for i in range(rows)])
    g_t = select_greedy_batched(torch.from_numpy(lp_t), torch.from_numpy(ok_np)).numpy()
    g_n = np.array([pukey_io.select_greedy_action(lp_n[i], ok_np[i]) for i in range(rows)])
    return {
        "loads": True,
        "meta_matches_init": all(st["meta"].get(k) == base_state_meta.get(k) for k in base_state_meta),
        "file_bytes": int(os.path.getsize(out_path)),
        "reload_max_abs_diff_logprobs": float(np.abs(lp_t[ok_np] - lp_n[ok_np]).max()),
        "reload_greedy_agree": int((g_t == g_n).sum()),
        "reload_rows": int(rows),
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

    train_sl = slice(0, data["n_train"])
    hold_sl = slice(data["n_train"], data["n"])

    holdout_before = evaluate(base, base, data, hold_sl, dev) if data["n_hold"] else None

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    gen = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(data["n_train"], generator=gen)
    cursor = 0

    log = []
    t0 = time.time()
    samples = 0
    last = {}
    for step in range(1, args.steps + 1):
        if cursor + args.batch > order.numel():
            order = torch.randperm(data["n_train"], generator=gen)
            cursor = 0
        idx = order[cursor : cursor + args.batch]
        cursor += args.batch
        obs = data["obs"][idx].to(dev, non_blocking=True)
        ok = data["ok"][idx].to(dev, non_blocking=True)
        act = data["act"][idx].to(dev, non_blocking=True)
        w = data["w"][idx].to(dev, non_blocking=True)

        lp = model(obs, ok)
        ce_rows = -lp.gather(1, act[:, None]).squeeze(1)
        ce = (w * ce_rows).sum() / w.sum()
        with torch.no_grad():
            blp = base(obs, ok)
        pb = torch.exp(blp) * ok.to(blp.dtype)
        kl_rows = (pb * torch.where(ok, blp - lp, torch.zeros_like(lp))).sum(dim=-1)
        kl = kl_rows.mean()
        loss = ce + args.anchor_kl * kl

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        samples += int(idx.numel())

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            with torch.no_grad():
                m = batch_metrics(model, base, obs, ok, act, w)
            last = {"step": step, "loss": float(loss.detach()), **m}
            last["samples_per_s"] = samples / max(time.time() - t0, 1e-9)
            last["elapsed_s"] = time.time() - t0
            log.append(last)
            ov = last["override_acc"]
            print(
                f"step {step:4d} loss {last['loss']:.4f} ce {m['ce']:.4f} kl {m['kl']:.5f} "
                f"agree {m['agree_base']:.4f} ov_acc {'-' if ov is None else f'{ov:.3f}'} (n={m['override_n']}) "
                f"samples/s {last['samples_per_s']:.0f} t {last['elapsed_s']:.1f}s",
                flush=True,
            )

    train_seconds = time.time() - t0
    holdout_after = evaluate(model, base, data, hold_sl, dev) if data["n_hold"] else None

    ckpt = save_checkpoint(base_state, model, args.out) if args.out else None
    recheck = reload_check(meta, args.out, data, dev) if args.out else None
    peak_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if dev.type == "cuda" else 0.0

    samples_per_s = samples / max(train_seconds, 1e-9)
    summary = {
        "steps": args.steps,
        "batch": args.batch,
        "train_seconds": train_seconds,
        "total_seconds": time.time() - t_start,
        "samples": samples,
        "samples_per_s": samples_per_s,
        "device": str(dev),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "peak_gpu_mb": peak_mb,
        "params_actor": int(sum(p.numel() for p in model.parameters())),
    }
    report = {
        "config": {k: v for k, v in vars(args).items()},
        "data": {
            "shards": data["shards"],
            "n": data["n"],
            "n_train": data["n_train"],
            "n_hold": data["n_hold"],
            "override_rows": int((data["w"] > 1.0).sum()),
            "override_weight": data["override_weight"],
        },
        "holdout_before": holdout_before,
        "holdout_after": holdout_after,
        "log": log,
        "summary": summary,
        "checkpoint": ckpt,
        "reload_check": recheck,
    }
    return report


def eval_only(args) -> dict:
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    data = load_data(args.data, args.holdout_frac)
    base_state = pukey_io.load_pukey(args.init_base)
    base = ActorNet(base_state["meta"]).to(dev)
    base.load_actor_weights(base_state["weights"])
    base.eval()
    ck_state = pukey_io.load_pukey(args.init)
    pukey_io.validate_state(ck_state)
    model = ActorNet(ck_state["meta"]).to(dev)
    model.load_actor_weights(ck_state["weights"])
    model.eval()
    sl = slice(data["n_train"], data["n"]) if data["n_hold"] else slice(0, data["n"])
    return {
        "checkpoint": args.init,
        "base": args.init_base,
        "data": {"shards": data["shards"], "n": data["n"], "n_train": data["n_train"], "n_hold": data["n_hold"]},
        "metrics": evaluate(model, base, data, sl, dev),
        "base_metrics": evaluate(base, base, data, sl, dev),
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Fine-tune the pukey v9 actor on policy_gen shards (GPU).")
    ap.add_argument("--data", nargs="+", default=["tools/policy/data/smoke4"], help="shard directories")
    ap.add_argument("--init", default=DEFAULT_INIT, help="init checkpoint (.pukey)")
    ap.add_argument("--init-base", default=DEFAULT_INIT, help="base actor for the anchor KL and agreement (eval-only)")
    ap.add_argument("--out", default=None, help="output checkpoint (.pukey)")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--anchor-kl", type=float, default=0.05, help="weight of mean KL(base || model)")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="max grad norm (0 = off)")
    ap.add_argument("--holdout-frac", type=float, default=0.05, help="last fraction of rows held out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--report", default=None, help="write the full JSON report here")
    ap.add_argument("--eval-only", action="store_true", help="evaluate --init on the holdout split, no training")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    report = eval_only(args) if args.eval_only else train(args)
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print("REPORT", args.report)
    s = report.get("summary")
    if s:
        hb, ha = report.get("holdout_before"), report.get("holdout_after")
        rc = report.get("reload_check") or {}
        ck = report.get("checkpoint") or {}
        print(
            "SUMMARY steps={steps} seconds={sec:.2f} samples/s={sps:.0f} device={dev} peak_gpu_mb={mb:.1f}".format(
                steps=s["steps"], sec=s["train_seconds"], sps=s["samples_per_s"], dev=s["device"], mb=s["peak_gpu_mb"]
            )
        )
        if hb and ha:
            print(
                "HOLDOUT n={n} base_agree={a0:.4f}->{a1:.4f} override_acc={o0:.4f}->{o1:.4f} (n={on}) "
                "non_override_acc={n0:.4f}->{n1:.4f} ce={c0:.4f}->{c1:.4f}".format(
                    n=ha["n"], a0=hb["agree_base_greedy"], a1=ha["agree_base_greedy"],
                    o0=hb["override_acc"], o1=ha["override_acc"], on=ha["override_n"],
                    n0=hb["non_override_acc"], n1=ha["non_override_acc"],
                    c0=hb["ce_to_target"], c1=ha["ce_to_target"],
                )
            )
        if ck:
            print(
                "CKPT {path} bytes={bytes} actor_tensors={actor_tensors} reload_diff={d:.2e} reload_greedy={g}/{r}".format(
                    path=ck["path"], bytes=ck["bytes"], actor_tensors=ck["actor_tensors"],
                    d=rc.get("reload_max_abs_diff_logprobs", float("nan")), g=rc.get("reload_greedy_agree", -1),
                    r=rc.get("reload_rows", -1),
                )
            )
    else:
        m = report["metrics"]
        b = report["base_metrics"]
        print(
            "EVAL n={n} ckpt_agree_base={a:.4f} override_acc={o:.4f} (n={on}) non_override_acc={n0:.4f} ce={c:.4f} | "
            "base: target_acc={bt:.4f} override_acc={bo:.4f} ce={bc:.4f}".format(
                n=m["n"], a=m["agree_base_greedy"], o=m["override_acc"], on=m["override_n"],
                n0=m["non_override_acc"], c=m["ce_to_target"],
                bt=b["target_acc"], bo=b["override_acc"], bc=b["ce_to_target"],
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
