"""PyTorch reimplementation of the pukey actor forward path (for fine-tuning the v9 actor).

Mirrors ``tools/policy/pukey_io.py::forward_actor`` (numpy, verified against the Rust CPU path)
and ``vendor/pukey-engine/src/cpu_infer.rs`` (``infer_actor_one``):

    obs[398] = global[182] | 3 slot tokens[24] | 3 offer tokens[48]
    tokens (7 x 64): global_enc(global); slot_enc(slot) if intact flag > 0.5; offer_enc(offer) if present flag > 0.5
    one transformer block over the active tokens only (LN -> qkv -> 4-head attention -> out; LN -> ffn1 -> silu -> ffn2)
    cat = [global | tok0 | mean&max(present slot tokens) | mean&max(present offer tokens)]  (502)
    h = in_proj(cat); MoE1; MoE2; final_ln   (256)
    heads -> masked marginal log-probabilities over the 48 actions (-1e9 on illegal actions)

Usage
-----
    from policy_model import ActorNet, select_greedy_batched
    net = ActorNet(meta); net.load_actor_weights(state["weights"])
    log_probs = net(obs_f32_Bx398, mask_bool_Bx48)      # (B, 48) float32
    weights = net.export_actor_weights()                 # name -> np.float32 (actor keys only)

``python tools/policy/policy_model.py [--rows 256]`` runs the parity self-check against
``pukey_io.forward_actor`` on a shard (default ``tools/policy/data/smoke4``).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import pukey_io  # noqa: E402

LN_EPS = 1.0e-5
NEG_MASK = -1.0e9
SLOT_INTACT_OFFSET = 12
OFFER_PRESENT_OFFSET = 0
DEFAULT_INIT = "reference/pukey-ai/release-v9/model.pukey"

_DEFAULT_META = {
    "version": 1,
    "obs_dim": 398,
    "global_dim": 182,
    "slot_dim": 24,
    "offer_dim": 48,
    "num_actions": 48,
    "hidden_dim": 256,
    "entity_dim": 64,
    "attn_heads": 4,
    "token_ffn_dim": 128,
    "entity_head_hidden": 64,
    "critic_head_hidden": 128,
    "moe_experts": 4,
    "moe_expert_dim": 64,
    "num_value_bins": 65,
}

# Action groups in the same order as pukey_io.select_greedy_action / pukey_engine::select_greedy_action:
# singles [0..8], 5 trick-slot triples [9..23], singles [24..43], offers [44..46], leave [47].
_GROUPS: tuple[tuple[int, int], ...] = (
    tuple((i, 1) for i in range(9))
    + tuple((9 + 3 * f, 3) for f in range(5))
    + tuple((i, 1) for i in range(24, 44))
    + ((44, 3), (47, 1))
)


def _pkey(name: str) -> str:
    """ParameterDict key for a pukey weight name (dots are not allowed in ParameterDict keys)."""
    return name.replace(".", "__")


def _mls(logits: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """Masked log-softmax: legal entries are log-softmax over the legal entries, illegal are -1e9."""
    m = logits.masked_fill(~ok, NEG_MASK)
    lp = torch.log_softmax(m, dim=-1)
    return lp.masked_fill(~ok, NEG_MASK)


def _actor_shapes(meta: dict) -> dict[str, tuple[int, ...]]:
    shapes = pukey_io._expected_shapes(meta)
    return {k: tuple(v) for k, v in shapes.items() if k.startswith("actor.")}


class ActorNet(nn.Module):
    """The pukey actor network (trunk + 9 heads) as a trainable torch module."""

    def __init__(self, meta: dict | None = None):
        super().__init__()
        self.meta = dict(_DEFAULT_META if meta is None else meta)
        m = self.meta
        self.obs_dim = int(m["obs_dim"])
        self.global_dim = int(m["global_dim"])
        self.slot_dim = int(m["slot_dim"])
        self.offer_dim = int(m["offer_dim"])
        self.num_actions = int(m["num_actions"])
        self.hidden_dim = int(m["hidden_dim"])
        self.entity_dim = int(m["entity_dim"])
        self.attn_heads = int(m["attn_heads"])
        self.token_ffn_dim = int(m["token_ffn_dim"])
        self.entity_head_hidden = int(m["entity_head_hidden"])
        self.moe_experts = int(m["moe_experts"])
        self.moe_expert_dim = int(m["moe_expert_dim"])
        self._names: dict[str, str] = {}
        self.params = nn.ParameterDict()
        for name, shape in _actor_shapes(self.meta).items():
            key = _pkey(name)
            self._names[key] = name
            self.params[key] = nn.Parameter(torch.zeros(shape, dtype=torch.float32))

    # ------------------------------------------------------------------ weights
    def load_actor_weights(self, weights: dict) -> None:
        """Copy actor tensors (name -> array, pukey names such as ``actor.trunk.in_proj.w``)."""
        with torch.no_grad():
            for key, p in self.params.items():
                name = self._names[key]
                if name not in weights:
                    raise KeyError(f"missing actor tensor '{name}'")
                arr = np.asarray(weights[name], dtype=np.float32)
                if tuple(arr.shape) != tuple(p.shape):
                    raise ValueError(f"'{name}': shape {arr.shape} != expected {tuple(p.shape)}")
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"'{name}': non-finite values")
                p.copy_(torch.from_numpy(np.ascontiguousarray(arr)))

    def export_actor_weights(self) -> dict[str, np.ndarray]:
        """Actor tensors as name -> float32 numpy array (all 56 ``actor.*`` keys)."""
        out: dict[str, np.ndarray] = {}
        for key, p in self.params.items():
            out[self._names[key]] = p.detach().to("cpu", torch.float32).contiguous().numpy().copy()
        return out

    # ------------------------------------------------------------------ layers
    def _lin(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.params[_pkey(name + ".w")], self.params[_pkey(name + ".b")])

    def _ln(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (x.shape[-1],), self.params[_pkey(name + ".w")], self.params[_pkey(name + ".b")], LN_EPS)

    def _pool(self, toks: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Mean and max over the valid tokens of a (B, 3, ED) group; zeros when none is valid."""
        v = valid.unsqueeze(-1)
        cnt = v.sum(dim=1).to(toks.dtype)  # (B, 1)
        mean = (toks * v).sum(dim=1) / cnt.clamp(min=1.0)
        mx = toks.masked_fill(~v, float("-inf")).max(dim=1).values
        mx = torch.where(cnt > 0, mx, torch.zeros_like(mx))
        return torch.cat([mean, mx], dim=-1)

    def _moe(self, h: torch.Tensor, name: str) -> torch.Tensor:
        x = self._ln(name + ".ln", h)
        probs = torch.softmax(self._lin(name + ".router", x), dim=-1)
        gates = probs / torch.sqrt((probs * probs).sum(dim=-1, keepdim=True))
        hh = F.silu(self._lin(name + ".fc1", x))
        b = h.shape[0]
        ones = torch.ones((b, self.hidden_dim), dtype=hh.dtype, device=hh.device)
        exp = gates.unsqueeze(-1).expand(b, self.moe_experts, self.moe_expert_dim).reshape(b, self.moe_experts * self.moe_expert_dim)
        return h + self._lin(name + ".fc2", hh * torch.cat([ones, exp], dim=-1))

    def _trunk(self, obs: torch.Tensor):
        b = obs.shape[0]
        dev = obs.device
        g_dim, s_dim, o_dim, ed = self.global_dim, self.slot_dim, self.offer_dim, self.entity_dim
        nh = self.attn_heads
        hd = ed // nh
        g = obs[:, :g_dim]
        slots = obs[:, g_dim : g_dim + 3 * s_dim].reshape(b, 3, s_dim)
        offers = obs[:, g_dim + 3 * s_dim : g_dim + 3 * s_dim + 3 * o_dim].reshape(b, 3, o_dim)
        sv = slots[:, :, SLOT_INTACT_OFFSET] > 0.5
        ov = offers[:, :, OFFER_PRESENT_OFFSET] > 0.5

        tok = obs.new_zeros((b, 7, ed))
        tok[:, 0] = self._lin("actor.trunk.global_enc", g)
        tok[:, 1:4] = self._lin("actor.trunk.slot_enc", slots) * sv.unsqueeze(-1).to(tok.dtype)
        tok[:, 4:7] = self._lin("actor.trunk.offer_enc", offers) * ov.unsqueeze(-1).to(tok.dtype)
        active = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=dev), sv, ov], dim=1)  # (b, 7)

        xln = self._ln("actor.trunk.attn_ln", tok)
        qkv = self._lin("actor.trunk.attn_qkv", xln).view(b, 7, 3, ed)
        q = qkv[:, :, 0].view(b, 7, nh, hd).transpose(1, 2)  # (b, nh, 7, hd)
        k = qkv[:, :, 1].view(b, 7, nh, hd).transpose(1, 2)
        v = qkv[:, :, 2].view(b, 7, nh, hd).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / (hd ** 0.5))
        key_ok = active[:, None, None, :].expand(b, nh, 7, 7)
        scores = scores.masked_fill(~key_ok, NEG_MASK)
        att = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(att, v).transpose(1, 2).reshape(b, 7, ed)
        x = tok + self._lin("actor.trunk.attn_out", ctx)
        x = x + self._lin(
            "actor.trunk.tok_ffn2",
            F.silu(self._lin("actor.trunk.tok_ffn1", self._ln("actor.trunk.tok_ffn_ln", x))),
        )
        slot_toks = x[:, 1:4]
        offer_toks = x[:, 4:7]
        cat = torch.cat([g, x[:, 0], self._pool(slot_toks, sv), self._pool(offer_toks, ov)], dim=-1)
        h = self._lin("actor.trunk.in_proj", cat)
        h = self._moe(h, "actor.trunk.moe1")
        h = self._moe(h, "actor.trunk.moe2")
        h = self._ln("actor.trunk.final_ln", h)
        return h, slot_toks, offer_toks

    # ------------------------------------------------------------------ forward
    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Masked marginal log-probabilities over the 48 actions: obs (B, 398) f32, mask (B, 48) bool."""
        obs = obs.to(torch.float32)
        ok = mask.to(torch.bool)
        b = obs.shape[0]
        dev = obs.device
        h, slot_toks, offer_toks = self._trunk(obs)
        out = torch.full((b, self.num_actions), NEG_MASK, dtype=torch.float32, device=dev)

        # board [0, 1]
        out[:, 0:2] = _mls(self._lin("actor.board", h), ok[:, 0:2])

        # slot entity heads: slot_scores[s][f], f = 0..4 trick family, 5 = SelectGlass
        slot_scores = []
        for s in range(3):
            ent = torch.cat([h, slot_toks[:, s]], dim=-1)
            hid = F.silu(self._lin("actor.slot_fc1", ent))
            slot_scores.append(self._lin("actor.slot_fc2", hid))
        slot_scores = torch.stack(slot_scores, dim=1)  # (b, 3, 6)

        # trick phase: 7 standalone actions [2..8] + 5 slot families [9..23]
        fam_logits = self._lin("actor.trick_family", h)  # (b, 12)
        slot_fam = torch.stack(
            [(ok[:, 9 + 3 * f] | ok[:, 10 + 3 * f] | ok[:, 11 + 3 * f]) for f in range(5)], dim=1
        )  # (b, 5)
        fam_mask = torch.cat([ok[:, 2:9], slot_fam], dim=1)  # (b, 12)
        fam_lp = _mls(fam_logits, fam_mask)
        out[:, 2:9] = fam_lp[:, :7]
        for f in range(5):
            within = _mls(slot_scores[:, :, f], ok[:, 9 + 3 * f : 12 + 3 * f])  # (b, 3)
            out[:, 9 + 3 * f : 12 + 3 * f] = fam_lp[:, 7 + f : 8 + f] + within

        # SelectGlass [24..26]
        out[:, 24:27] = _mls(slot_scores[:, :, 5], ok[:, 24:27])
        # discard [27..41], fam rule [42, 43]
        out[:, 27:42] = _mls(self._lin("actor.discard", h), ok[:, 27:42])
        out[:, 42:44] = _mls(self._lin("actor.fam_rule", h), ok[:, 42:44])

        # shop [44..47]: any-buy vs leave, then offer scores
        offer_logits = []
        for k in range(3):
            ent = torch.cat([h, offer_toks[:, k]], dim=-1)
            hid = F.silu(self._lin("actor.offer_fc1", ent))
            offer_logits.append(self._lin("actor.offer_fc2", hid).squeeze(-1))
        offer_logits = torch.stack(offer_logits, dim=1)  # (b, 3)
        any_buy = ok[:, 44:47].any(dim=1)
        leave_ok = ok[:, 47]
        shop_dec_mask = torch.stack([any_buy, leave_ok], dim=1)
        shop_dec_lp = _mls(self._lin("actor.shop_decision", h), shop_dec_mask)
        offer_lp = _mls(offer_logits, ok[:, 44:47])
        out[:, 44:47] = shop_dec_lp[:, 0:1] + offer_lp
        out[:, 47] = shop_dec_lp[:, 1]
        return out.masked_fill(~ok, NEG_MASK)


def select_greedy_batched(log_probs: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """Torch mirror of ``pukey_io.select_greedy_action`` for a batch: returns LongTensor (B,).

    Groups are visited in the Rust order (singles 0..8, 5 trick-slot triples, singles 24..43, offers
    44..46, leave 47).  A group replaces the current best only when its summed legal probability is
    strictly larger; inside a group the first legal action with the largest log-prob wins.
    """
    lp = log_probs.detach().float()
    okb = ok.detach().bool()
    b = lp.shape[0]
    dev = lp.device
    probs = torch.exp(lp) * okb.to(lp.dtype)
    best_prob = torch.full((b,), -1.0, dtype=torch.float32, device=dev)
    best_act = torch.zeros((b,), dtype=torch.long, device=dev)
    for start, length in _GROUPS:
        sl = slice(start, start + length)
        gp = probs[:, sl].sum(dim=-1)
        gl = lp[:, sl].masked_fill(~okb[:, sl], float("-inf"))
        gb = gl.argmax(dim=-1) + start
        has = okb[:, sl].any(dim=-1)
        upd = has & (gp > best_prob)
        best_prob = torch.where(upd, gp, best_prob)
        best_act = torch.where(upd, gb, best_act)
    return best_act


def load_shard_arrays(shard_dir: str) -> dict:
    """Load one generator shard (see tools/policy/gen/README.md) into numpy arrays."""
    meta: dict[str, str] = {}
    with open(os.path.join(shard_dir, "meta.txt"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
    n = int(meta["n"])
    obs_dim = int(meta["obs_dim"])
    k_actions = int(meta["num_actions"])
    with open(os.path.join(shard_dir, "obs.f16"), "rb") as f:
        obs = np.fromfile(f, dtype="<f2", count=n * obs_dim).reshape(n, obs_dim).astype(np.float32)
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
    return {"meta": meta, "obs": obs, "ok": ok, "act": act, "w": w}


def self_check(shard_dir: str = "tools/policy/data/smoke4", rows: int = 256, init: str = DEFAULT_INIT) -> dict:
    """Compare the torch forward with the numpy reference (pukey_io.forward_actor) on random rows."""
    state = pukey_io.load_pukey(init)
    net = ActorNet(state["meta"])
    net.load_actor_weights(state["weights"])
    net.eval()
    sh = load_shard_arrays(shard_dir)
    rng = np.random.default_rng(0)
    idx = rng.choice(sh["obs"].shape[0], size=min(rows, sh["obs"].shape[0]), replace=False)
    obs = sh["obs"][idx]
    ok = sh["ok"][idx]
    with torch.no_grad():
        lp_t = net(torch.from_numpy(obs), torch.from_numpy(ok)).numpy()
    t0 = time.time()
    lp_n = np.stack([pukey_io.forward_actor(state, obs[i], ok[i]) for i in range(obs.shape[0])])
    np_sec = time.time() - t0
    legal = ok
    diff_legal = np.abs(lp_t[legal] - lp_n[legal])
    max_diff = float(diff_legal.max())
    masked_match = bool(np.all(lp_t[~ok] == NEG_MASK) and np.all(lp_n[~ok] == NEG_MASK))
    with torch.no_grad():
        g_t = select_greedy_batched(torch.from_numpy(lp_t), torch.from_numpy(ok)).numpy()
        g_n = select_greedy_batched(torch.from_numpy(lp_n), torch.from_numpy(ok)).numpy()
    greedy_torch_vs_numpygreedy = int((g_t == g_n).sum())
    g_ref = np.array([pukey_io.select_greedy_action(lp_n[i], ok[i]) for i in range(obs.shape[0])])
    return {
        "rows": int(obs.shape[0]),
        "max_abs_diff_legal_logprobs": max_diff,
        "mean_abs_diff_legal_logprobs": float(diff_legal.mean()),
        "illegal_entries_exact_neg1e9": masked_match,
        "batched_greedy_vs_numpy_greedy_agree": greedy_torch_vs_numpygreedy,
        "batched_greedy_vs_select_greedy_agree": int((g_t == g_ref).sum()),
        "numpy_forward_seconds": np_sec,
    }


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Parity self-check: torch ActorNet vs pukey_io.forward_actor")
    ap.add_argument("--data", default="tools/policy/data/smoke4")
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--init", default=DEFAULT_INIT)
    args = ap.parse_args()
    res = self_check(args.data, args.rows, args.init)
    print(json.dumps(res, indent=2))
    ok = res["max_abs_diff_legal_logprobs"] < 1e-4 and res["illegal_entries_exact_neg1e9"]
    print("SELF-CHECK", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
