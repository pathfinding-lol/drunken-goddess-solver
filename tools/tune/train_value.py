#!/usr/bin/env python3
"""Train the rest-of-run value network (P(clear the 99-round run)) and export `.rvw` weights.

The model matches `src/value_model.rs` exactly: 72 features -> Linear(72, H1) -> SiLU ->
Linear(H1, H2) -> SiLU -> Linear(H2, 1) -> sigmoid, stored row-major in `.rvw` JSON.

Hardware presets (CUDA only; there is no TPU/XLA code in this repository):
  rtx4070  Single NVIDIA RTX 4070 (12 GB): bf16 autocast, batch 8192.
  t4x2     Kaggle "GPU T4 x2": fp16 autocast, launch with
           `torchrun --nproc_per_node=2 tools/tune/train_value.py --preset t4x2 ...`.
  auto     Single CUDA device if present, else CPU (smoke tests).

Data: `--data <prefix>` expects `<prefix>.f32` (rows x 72 float32 LE),
`<prefix>.labels` (rows x 4 uint8: clear, round_win, episode u16 LE) and `<prefix>.meta.json`,
as written by `tools/tune/gen_value_data`.

Example (RTX 4070):
  tools/tune/.venv/Scripts/python.exe tools/tune/train_value.py \
      --data tools/tune/data/value_v1 --out models/value_v1.rvw --preset rtx4070

Example (Kaggle dual T4):
  torchrun --nproc_per_node=2 tools/tune/train_value.py \
      --data /kaggle/working/data/value_v1 --out /kaggle/working/value_v1.rvw --preset t4x2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rvw_format  # noqa: E402

FEATURE_DIM = rvw_format.FEATURE_DIM

PRESETS = {
    "rtx4070": dict(amp="bf16", batch_size=8192, lr=3e-3, epochs=24, hidden=(64, 64),
                    patience=6, weight_decay=1e-4),
    "t4x2": dict(amp="fp16", batch_size=4096, lr=3e-3, epochs=24, hidden=(64, 64),
                 patience=6, weight_decay=1e-4),
    "auto": dict(amp="none", batch_size=2048, lr=3e-3, epochs=12, hidden=(64, 64),
                 patience=5, weight_decay=1e-4),
}


class ValueMLP(nn.Module):
    def __init__(self, in_dim: int, h1: int, h2: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 1)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        return self.fc3(x).squeeze(-1)


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUC without sklearn (ties get average ranks)."""
    y = y_true.astype(np.float64)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    # average ranks for ties
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            avg = (i + 1 + j + 1) / 2.0
            ranks[order[i:j + 1]] = avg
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_dataset(prefix: Path):
    meta_path = Path(str(prefix) + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("feature_spec") != rvw_format.FEATURE_SPEC:
        raise SystemExit(f"feature spec mismatch: data has {meta.get('feature_spec')}, "
                         f"expected {rvw_format.FEATURE_SPEC}")
    dim = int(meta["feature_dim"])
    if dim != FEATURE_DIM:
        raise SystemExit(f"feature dim mismatch: data has {dim}, expected {FEATURE_DIM}")
    feats = np.fromfile(str(prefix) + ".f32", dtype="<f4").reshape(-1, dim)
    labels = np.fromfile(str(prefix) + ".labels", dtype=np.uint8).reshape(-1, 4)
    if feats.shape[0] != labels.shape[0]:
        raise SystemExit(f"row mismatch: {feats.shape[0]} feature rows vs {labels.shape[0]} label rows")
    clear = labels[:, 0].astype(np.float32)
    round_win = labels[:, 1].astype(np.float32)
    episode = labels[:, 2].astype(np.int64) | (labels[:, 3].astype(np.int64) << 8)
    return feats, clear, round_win, episode, meta


def split_episodes(episode: np.ndarray, val_mod: int = 7, val_rem: int = 6):
    """Grouped split by episode so rows of one run never appear in both sets."""
    val_mask = (episode % val_mod) == val_rem
    if val_mask.sum() == 0 or (~val_mask).sum() == 0:
        # fallback: last 15% of episodes
        eps = np.unique(episode)
        val_eps = set(eps[int(len(eps) * 0.85):].tolist())
        val_mask = np.isin(episode, list(val_eps))
    return ~val_mask, val_mask


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> dict:
    model.eval()
    logits = model(x).float()
    p = torch.sigmoid(logits)
    bce = float(nn.functional.binary_cross_entropy_with_logits(logits, y).item())
    p_np = p.cpu().numpy().astype(np.float64)
    y_np = y.cpu().numpy().astype(np.float64)
    brier = float(np.mean((p_np - y_np) ** 2))
    base = float(y_np.mean())
    base_brier = float(base * (1.0 - base))
    acc = float(np.mean((p_np >= 0.5) == (y_np >= 0.5)))
    auc = roc_auc(y_np, p_np)
    return dict(val_bce=bce, val_brier=brier, base_brier=base_brier, val_acc=acc, val_auc=auc,
                base_rate=base, pred_mean=float(p_np.mean()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset prefix (without .f32/.labels/.meta.json)")
    ap.add_argument("--out", default="models/value_v1.rvw", help="output .rvw path")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="auto")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None, help="per-rank batch size")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--hidden", type=int, nargs=2, default=None, metavar=("H1", "H2"))
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default=None, help="override device (cuda, cuda:0, cpu)")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    preset = dict(PRESETS[args.preset])
    if args.epochs is not None:
        preset["epochs"] = args.epochs
    if args.batch is not None:
        preset["batch_size"] = args.batch
    if args.lr is not None:
        preset["lr"] = args.lr
    if args.hidden is not None:
        preset["hidden"] = tuple(args.hidden)
    if args.weight_decay is not None:
        preset["weight_decay"] = args.weight_decay
    if args.patience is not None:
        preset["patience"] = args.patience
    h1, h2 = preset["hidden"]

    # ----- distributed / device setup -------------------------------------------------------
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world_size > 1
    force_cpu = args.device == "cpu"
    if ddp:
        # The t4x2 preset runs NCCL on 2 GPUs; `--device cpu` selects gloo so the same DDP
        # code path can be smoke-tested on a single machine without two GPUs.
        backend = "gloo" if force_cpu else "nccl"
        init_file = os.environ.get("REFLUX_DDP_INIT_FILE")
        if init_file:
            # File-store rendezvous (used by ddp_selftest.py on single-machine smoke tests;
            # avoids TCPStore/libuv on Windows). torchrun on Kaggle uses the default store.
            dist.init_process_group(backend=backend, init_method="file://" + init_file,
                                    rank=rank, world_size=world_size)
        else:
            dist.init_process_group(backend=backend)
        if force_cpu:
            device = torch.device("cpu")
        else:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
    elif args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    is_rank0 = rank == 0
    if args.preset == "t4x2" and is_rank0 and not ddp:
        print("[warn] preset t4x2 normally runs under `torchrun --nproc_per_node=2`; "
              "continuing on a single device.", flush=True)

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False

    # ----- data -----------------------------------------------------------------------------
    feats, clear, round_win, episode, meta = load_dataset(Path(args.data))
    train_mask, val_mask = split_episodes(episode)
    x_train = torch.from_numpy(feats[train_mask]).to(device)
    y_train = torch.from_numpy(clear[train_mask]).to(device)
    x_val = torch.from_numpy(feats[val_mask]).to(device)
    y_val = torch.from_numpy(clear[val_mask]).to(device)
    train_eps = np.unique(episode[train_mask])
    val_eps = np.unique(episode[val_mask])
    if is_rank0:
        print(f"data: {args.data}  rows={len(clear)}  train_rows={int(train_mask.sum())} "
              f"({len(train_eps)} eps)  val_rows={int(val_mask.sum())} ({len(val_eps)} eps)  "
              f"clear_mean={clear.mean():.4f}  round_win_mean={round_win.mean():.4f}", flush=True)
        print(f"device: {device}  world_size={world_size}  preset={args.preset}  "
              f"hidden={h1}/{h2}  batch={preset['batch_size']}  lr={preset['lr']}  "
              f"epochs={preset['epochs']}  amp={preset['amp']}", flush=True)
        if torch.cuda.is_available():
            nm = torch.cuda.get_device_name(local_rank if ddp else 0)
            print(f"gpu: {nm}  torch={torch.__version__}  cuda={torch.version.cuda}", flush=True)

    # ----- model / amp ----------------------------------------------------------------------
    model = ValueMLP(FEATURE_DIM, h1, h2).to(device)
    if ddp:
        model = DDP(model, device_ids=None if device.type == "cpu" else [local_rank])
    base_model = model.module if ddp else model
    amp_mode = "none" if args.no_amp else preset["amp"]
    if amp_mode != "none" and device.type != "cuda":
        amp_mode = "none"
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp_mode)
    use_scaler = amp_mode == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    opt = torch.optim.AdamW(model.parameters(), lr=preset["lr"], weight_decay=preset["weight_decay"])
    steps_per_epoch = max(1, (len(x_train) + preset["batch_size"] - 1) // preset["batch_size"])
    total_steps = steps_per_epoch * preset["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps))
    loss_fn = nn.BCEWithLogitsLoss()

    best_brier = float("inf")
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0
    history = []
    t0 = time.time()
    n_train = len(x_train)

    for epoch in range(1, preset["epochs"] + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        running = 0.0
        seen = 0
        for start in range(0, n_train, preset["batch_size"]):
            idx = perm[start:start + preset["batch_size"]]
            if len(idx) == 0:
                continue
            xb = x_train[idx]
            yb = y_train[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(xb)
                loss = loss_fn(logits.float(), yb)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            sched.step()
            running += float(loss.item()) * len(idx)
            seen += len(idx)
        train_loss = running / max(1, seen)

        # Validation (rank 0, full-batch forward in chunks to keep memory modest).
        metrics = None
        if is_rank0:
            model.eval()
            with torch.no_grad():
                logits_val = []
                for start in range(0, len(x_val), 65536):
                    xb = x_val[start:start + 65536]
                    with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                        enabled=amp_dtype is not None):
                        logits_val.append(model(xb).float())
                logits_val = torch.cat(logits_val) if logits_val else torch.zeros(0, device=device)
            p = torch.sigmoid(logits_val)
            bce = float(loss_fn(logits_val, y_val).item())
            p_np = p.cpu().numpy().astype(np.float64)
            y_np = y_val.cpu().numpy().astype(np.float64)
            brier = float(np.mean((p_np - y_np) ** 2))
            base = float(y_np.mean())
            metrics = dict(val_bce=bce, val_brier=brier, base_brier=base * (1 - base),
                           val_acc=float(np.mean((p_np >= 0.5) == (y_np >= 0.5))),
                           val_auc=roc_auc(y_np, p_np), base_rate=base,
                           pred_mean=float(p_np.mean()))
            improved = metrics["val_brier"] < best_brier - 1e-6
            if improved:
                best_brier = metrics["val_brier"]
                best_state = {k: v.detach().float().cpu().clone() for k, v in base_model.state_dict().items()}
                best_epoch = epoch
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
            auc_val = metrics["val_auc"]
            row = dict(epoch=epoch, train_bce=train_loss, val_bce=metrics["val_bce"],
                       val_brier=metrics["val_brier"], base_brier=metrics["base_brier"],
                       val_acc=metrics["val_acc"],
                       val_auc=None if auc_val != auc_val else round(auc_val, 6),
                       base_rate=metrics["base_rate"], pred_mean=metrics["pred_mean"],
                       lr=sched.get_last_lr()[0])
            history.append(row)
            print(f"epoch {epoch:2d}/{preset['epochs']}  train_bce={train_loss:.5f}  "
                  f"val_bce={bce:.5f}  val_brier={brier:.5f} (base {metrics['base_brier']:.5f})  "
                  f"val_acc={metrics['val_acc']:.4f}  val_auc={metrics['val_auc']:.4f}  "
                  f"pred_mean={metrics['pred_mean']:.4f}  {time.time() - t0:.1f}s", flush=True)
        if hasattr(model, "module"):
            # keep DDP parameters in sync; evaluation above used the same weights on every rank
            pass
        if ddp:
            stop_t = torch.tensor([1 if epochs_no_improve >= preset["patience"] else 0],
                                  device=device, dtype=torch.int32)
            dist.broadcast(stop_t, src=0)
            if int(stop_t.item()) == 1 and epoch >= 3:
                if is_rank0:
                    print(f"early stop at epoch {epoch} (best epoch {best_epoch})", flush=True)
                break

    if is_rank0:
        if best_state is None:
            best_state = {k: v.detach().float().cpu().clone() for k, v in base_model.state_dict().items()}
            best_epoch = history[-1]["epoch"] if history else 0
        sd = best_state
        w1 = sd["fc1.weight"].numpy()
        b1 = sd["fc1.bias"].numpy()
        w2 = sd["fc2.weight"].numpy()
        b2 = sd["fc2.bias"].numpy()
        w3 = sd["fc3.weight"].numpy().reshape(-1)
        b3 = float(sd["fc3.bias"].numpy().reshape(-1)[0])

        # Sanity: reload the best state into a fresh model and evaluate (same numbers as best epoch).
        check = ValueMLP(FEATURE_DIM, h1, h2)
        check.load_state_dict(best_state)
        check.eval()
        final_metrics = evaluate(check, x_val.cpu(), y_val.cpu())

        best_row = next((r for r in history if r["epoch"] == best_epoch), None)
        metrics_payload = {
            "val_bce": round(final_metrics["val_bce"], 6),
            "val_brier": round(final_metrics["val_brier"], 6),
            "val_acc": round(final_metrics["val_acc"], 6),
            "val_auc": round(final_metrics["val_auc"], 6) if final_metrics["val_auc"] == final_metrics["val_auc"] else None,
            "base_rate": round(final_metrics["base_rate"], 6),
            "base_brier": round(final_metrics["base_brier"], 6),
            "train_rows": int(train_mask.sum()),
            "val_rows": int(val_mask.sum()),
            "epochs": int(best_epoch),
            "device": str(device),
            "preset": args.preset,
            "world_size": int(world_size),
            "train_seconds": round(time.time() - t0, 2),
            "data_meta": {k: meta.get(k) for k in
                          ("name", "policy", "model", "seed_start", "episodes", "rows", "clears",
                           "clear_rate", "epsilon", "label_clear_mean", "label_round_win_mean")},
        }
        # Drop None metrics values (serde optional fields).
        metrics_payload = {k: v for k, v in metrics_payload.items() if v is not None}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        payload = rvw_format.write_rvw(args.out, w1, b1, w2, b2, w3, b3, h1, h2, metrics=metrics_payload)
        hist_path = Path(str(args.out) + ".history.json")
        hist_path.write_text(json.dumps({"metrics": metrics_payload, "history": history}, indent=1),
                             encoding="utf-8")
        print(f"best epoch: {best_epoch}  val_bce={final_metrics['val_bce']:.5f}  "
              f"val_brier={final_metrics['val_brier']:.5f} (base {final_metrics['base_brier']:.5f})  "
              f"val_acc={final_metrics['val_acc']:.4f}  val_auc={final_metrics['val_auc']:.4f}", flush=True)
        print(f"wrote {args.out} ({Path(args.out).stat().st_size} bytes, checksum {payload['checksum']})", flush=True)
        print(f"history: {hist_path}", flush=True)
        if best_row is not None:
            print(f"best epoch row: {json.dumps(best_row)}", flush=True)

    if ddp:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
