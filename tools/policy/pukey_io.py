"""Reader/writer and numpy reference forward pass for the pukey ``.pukey`` weight file (PUKEYWT1).

Pure numpy + struct; no torch.  The byte layout is documented in ``tools/policy/PUKEY_FORMAT.md``
and mirrors the Rust loader in ``vendor/pukey-engine/src/cpu_infer.rs`` (``load_pukey`` /
``save_pukey``) and the arch sizes in ``vendor/pukey-engine/src/lib.rs``.

Public API
----------
load_pukey(path)                     -> state dict (see below)
save_pukey(path, state)              -> (checksum, n_bytes)
validate_state(state)                -> None (raises ValueError on any missing/wrong array)
make_state(weights, meta=None)       -> state dict with a default STUDENT_256 arch
replace_actor(state, new_actor)      -> copy of ``state`` with the actor tensors replaced
forward_actor(state_or_weights, obs, mask=None) -> np.float32[48] masked log-probs
select_greedy_action(log_probs, mask) -> int (mirror of ``pukey_engine::select_greedy_action``)
mask_from_bits(bits) / bits_from_mask(mask)    -> helpers for the u64 action mask
fnv1a64(data)                        -> int

State dict
----------
``state['meta']``    : dict with the 14 header fields (see HEADER_FIELDS) plus 'version'.
``state['weights']`` : dict name -> np.float32 array.  Linear layers are stored as
                       ``<name>.w`` with shape ``(out_dim, in_dim)`` (row-major, as in the file)
                       and ``<name>.b`` with shape ``(out_dim,)``.  LayerNorm layers are
                       ``<name>.w`` / ``<name>.b`` with shape ``(dim,)``.  ``bin_centers`` is
                       ``(num_value_bins,)``.  Names: ``actor.trunk.*``, ``actor.<head>``,
                       ``critic.trunk.*``, ``critic.<head>`` (see ACTOR_HEADS / CRITIC_HEADS).
``state['header']``  : the raw first 68 bytes of the file.
``state['checksum']``: int FNV-1a 64 checksum stored in the trailing 8 bytes.
"""
from __future__ import annotations

import os
import struct

import numpy as np

MAGIC = b"PUKEYWT1"
VERSION = 1
HEADER_FIELDS = (
    "obs_dim",
    "global_dim",
    "slot_dim",
    "offer_dim",
    "num_actions",
    "hidden_dim",
    "entity_dim",
    "attn_heads",
    "token_ffn_dim",
    "entity_head_hidden",
    "critic_head_hidden",
    "moe_experts",
    "moe_expert_dim",
    "num_value_bins",
)
HEADER_BYTES = 8 + 4 + 14 * 4  # 68
TRAILER_BYTES = 8
NEG_MASK_F32 = np.float32(-1.0e9)
SLOT_INTACT_OFFSET = 12
OFFER_PRESENT_OFFSET = 0
LN_EPS = np.float32(1.0e-5)

# Trunk sub-layers in file order: ("lin", name) / ("ln", name) / ("moe", name).
_TRUNK_ORDER = (
    ("lin", "global_enc"),
    ("lin", "slot_enc"),
    ("lin", "offer_enc"),
    ("ln", "attn_ln"),
    ("lin", "attn_qkv"),
    ("lin", "attn_out"),
    ("ln", "tok_ffn_ln"),
    ("lin", "tok_ffn1"),
    ("lin", "tok_ffn2"),
    ("lin", "in_proj"),
    ("moe", "moe1"),
    ("moe", "moe2"),
    ("ln", "final_ln"),
)
_MOE_ORDER = (("ln", "ln"), ("lin", "router"), ("lin", "fc1"), ("lin", "fc2"))
ACTOR_HEADS = (
    "board",
    "trick_family",
    "slot_fc1",
    "slot_fc2",
    "discard",
    "fam_rule",
    "shop_decision",
    "offer_fc1",
    "offer_fc2",
)
CRITIC_HEADS = ("value_fc1", "value_fc2", "survival_fc1", "survival_fc2")

ACTOR_PREFIXES = ("actor.trunk.", "actor.")


def _weight_keys(meta: dict) -> list[tuple[str, str]]:
    """All weight keys in canonical file order as (kind, key_prefix)."""
    out: list[tuple[str, str]] = []

    def trunk(prefix: str) -> None:
        for kind, name in _TRUNK_ORDER:
            if kind == "moe":
                for mkind, mname in _MOE_ORDER:
                    out.append((mkind, f"{prefix}{name}.{mname}"))
            else:
                out.append((kind, f"{prefix}{name}"))

    trunk("actor.trunk.")
    for h in ACTOR_HEADS:
        out.append(("lin", f"actor.{h}"))
    trunk("critic.trunk.")
    for h in CRITIC_HEADS:
        out.append(("lin", f"critic.{h}"))
    out.append(("f32s", "bin_centers"))
    return out


def fnv1a64(data: bytes) -> int:
    """FNV-1a 64-bit hash (same constants as ``fnv1a64`` in cpu_infer.rs)."""
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def mask_from_bits(bits: int) -> np.ndarray:
    return np.array([(bits >> i) & 1 for i in range(48)], dtype=bool)


def bits_from_mask(mask) -> int:
    bits = 0
    for i, ok in enumerate(mask):
        if ok:
            bits |= 1 << i
    return bits


# ----------------------------------------------------------------------------------------------
# Parsing / writing
# ----------------------------------------------------------------------------------------------
def _parse_weights(payload: bytes, off: int, meta: dict) -> tuple[dict[str, np.ndarray], int]:
    weights: dict[str, np.ndarray] = {}
    n = len(payload)

    def take(count: int) -> bytes:
        nonlocal off
        end = off + count
        if end > n:
            raise ValueError(f"unexpected EOF in .pukey payload (need {count} bytes at {off}, have {n})")
        b = payload[off:end]
        off = end
        return b

    def u32() -> int:
        return struct.unpack("<I", take(4))[0]

    def f32(count: int) -> np.ndarray:
        return np.frombuffer(take(4 * count), dtype="<f4").astype(np.float32, copy=True)

    def lin(prefix: str) -> None:
        in_dim = u32()
        out_dim = u32()
        weights[prefix + ".w"] = f32(out_dim * in_dim).reshape(out_dim, in_dim)
        weights[prefix + ".b"] = f32(out_dim)

    def ln(prefix: str) -> None:
        dim = u32()
        weights[prefix + ".w"] = f32(dim)
        weights[prefix + ".b"] = f32(dim)

    def trunk(prefix: str) -> None:
        for kind, name in _TRUNK_ORDER:
            if kind == "moe":
                for mkind, mname in _MOE_ORDER:
                    (ln if mkind == "ln" else lin)(f"{prefix}{name}.{mname}")
            else:
                (ln if kind == "ln" else lin)(f"{prefix}{name}")

    trunk("actor.trunk.")
    for h in ACTOR_HEADS:
        lin(f"actor.{h}")
    trunk("critic.trunk.")
    for h in CRITIC_HEADS:
        lin(f"critic.{h}")
    weights["bin_centers"] = f32(int(meta["num_value_bins"]))
    return weights, off


def load_pukey(path: str | os.PathLike) -> dict:
    """Load a ``.pukey`` file into a state dict (checks magic, version, size and checksum)."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < HEADER_BYTES + TRAILER_BYTES:
        raise ValueError(f"{path}: too small for a .pukey file ({len(data)} bytes)")
    if data[:8] != MAGIC:
        raise ValueError(f"{path}: bad magic {data[:8]!r} (expected {MAGIC!r})")
    (version,) = struct.unpack_from("<I", data, 8)
    if version != VERSION:
        raise ValueError(f"{path}: unsupported .pukey version {version} (expected {VERSION})")
    fields = struct.unpack_from("<14I", data, 12)
    meta: dict = {"version": version}
    for name, value in zip(HEADER_FIELDS, fields):
        meta[name] = int(value)
    payload, trailer = data[:-TRAILER_BYTES], data[-TRAILER_BYTES:]
    (stored_csum,) = struct.unpack("<Q", trailer)
    actual_csum = fnv1a64(payload)
    if actual_csum != stored_csum:
        raise ValueError(
            f"{path}: checksum mismatch (stored {stored_csum:#018x}, computed {actual_csum:#018x})"
        )
    weights, off = _parse_weights(payload, HEADER_BYTES, meta)
    if off != len(payload):
        raise ValueError(f"{path}: {len(payload) - off} trailing unparsed bytes in payload")
    return {
        "meta": meta,
        "weights": weights,
        "header": data[:HEADER_BYTES],
        "checksum": int(stored_csum),
    }


def _put_f32(parts: list[bytes], arr: np.ndarray) -> None:
    a = np.ascontiguousarray(arr, dtype="<f4")
    parts.append(a.tobytes())


def save_pukey(path: str | os.PathLike, state: dict) -> tuple[int, int]:
    """Write ``state`` (``meta`` + ``weights``) to ``path``.  Returns (checksum, bytes written)."""
    meta = state["meta"]
    weights = state["weights"]
    validate_state(state)
    parts: list[bytes] = [MAGIC, struct.pack("<I", int(meta.get("version", VERSION)))]
    parts.append(struct.pack("<14I", *[int(meta[k]) for k in HEADER_FIELDS]))

    def lin(prefix: str) -> None:
        w = weights[prefix + ".w"]
        out_dim, in_dim = w.shape
        parts.append(struct.pack("<II", int(in_dim), int(out_dim)))
        _put_f32(parts, w)
        _put_f32(parts, weights[prefix + ".b"])

    def ln(prefix: str) -> None:
        w = weights[prefix + ".w"]
        parts.append(struct.pack("<I", int(w.shape[0])))
        _put_f32(parts, w)
        _put_f32(parts, weights[prefix + ".b"])

    def trunk(prefix: str) -> None:
        for kind, name in _TRUNK_ORDER:
            if kind == "moe":
                for mkind, mname in _MOE_ORDER:
                    (ln if mkind == "ln" else lin)(f"{prefix}{name}.{mname}")
            else:
                (ln if kind == "ln" else lin)(f"{prefix}{name}")

    trunk("actor.trunk.")
    for h in ACTOR_HEADS:
        lin(f"actor.{h}")
    trunk("critic.trunk.")
    for h in CRITIC_HEADS:
        lin(f"critic.{h}")
    _put_f32(parts, weights["bin_centers"])
    payload = b"".join(parts)
    csum = fnv1a64(payload)
    blob = payload + struct.pack("<Q", csum)
    parent = os.path.dirname(os.path.abspath(str(path)))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as f:
        f.write(blob)
    state["checksum"] = csum
    return csum, len(blob)


def _expected_shapes(meta: dict) -> dict[str, tuple[int, ...]]:
    hd = int(meta["hidden_dim"])
    ed = int(meta["entity_dim"])
    ffn = int(meta["token_ffn_dim"])
    eh = int(meta["entity_head_hidden"])
    ch = int(meta["critic_head_hidden"])
    n_exp = int(meta["moe_experts"])
    exp_d = int(meta["moe_expert_dim"])
    moe_d = hd + n_exp * exp_d
    g = int(meta["global_dim"])
    s = int(meta["slot_dim"])
    o = int(meta["offer_dim"])
    cat_d = g + 5 * ed
    ent_in = hd + ed
    nb = int(meta["num_value_bins"])
    shapes: dict[str, tuple[int, ...]] = {}

    def trunk(prefix: str) -> None:
        shapes[f"{prefix}global_enc.w"] = (ed, g)
        shapes[f"{prefix}global_enc.b"] = (ed,)
        shapes[f"{prefix}slot_enc.w"] = (ed, s)
        shapes[f"{prefix}slot_enc.b"] = (ed,)
        shapes[f"{prefix}offer_enc.w"] = (ed, o)
        shapes[f"{prefix}offer_enc.b"] = (ed,)
        shapes[f"{prefix}attn_ln.w"] = (ed,)
        shapes[f"{prefix}attn_ln.b"] = (ed,)
        shapes[f"{prefix}attn_qkv.w"] = (3 * ed, ed)
        shapes[f"{prefix}attn_qkv.b"] = (3 * ed,)
        shapes[f"{prefix}attn_out.w"] = (ed, ed)
        shapes[f"{prefix}attn_out.b"] = (ed,)
        shapes[f"{prefix}tok_ffn_ln.w"] = (ed,)
        shapes[f"{prefix}tok_ffn_ln.b"] = (ed,)
        shapes[f"{prefix}tok_ffn1.w"] = (ffn, ed)
        shapes[f"{prefix}tok_ffn1.b"] = (ffn,)
        shapes[f"{prefix}tok_ffn2.w"] = (ed, ffn)
        shapes[f"{prefix}tok_ffn2.b"] = (ed,)
        shapes[f"{prefix}in_proj.w"] = (hd, cat_d)
        shapes[f"{prefix}in_proj.b"] = (hd,)
        for m in ("moe1", "moe2"):
            shapes[f"{prefix}{m}.ln.w"] = (hd,)
            shapes[f"{prefix}{m}.ln.b"] = (hd,)
            shapes[f"{prefix}{m}.router.w"] = (n_exp, hd)
            shapes[f"{prefix}{m}.router.b"] = (n_exp,)
            shapes[f"{prefix}{m}.fc1.w"] = (moe_d, hd)
            shapes[f"{prefix}{m}.fc1.b"] = (moe_d,)
            shapes[f"{prefix}{m}.fc2.w"] = (hd, moe_d)
            shapes[f"{prefix}{m}.fc2.b"] = (hd,)
        shapes[f"{prefix}final_ln.w"] = (hd,)
        shapes[f"{prefix}final_ln.b"] = (hd,)

    trunk("actor.trunk.")
    shapes["actor.board.w"] = (2, hd)
    shapes["actor.board.b"] = (2,)
    shapes["actor.trick_family.w"] = (12, hd)
    shapes["actor.trick_family.b"] = (12,)
    shapes["actor.slot_fc1.w"] = (eh, ent_in)
    shapes["actor.slot_fc1.b"] = (eh,)
    shapes["actor.slot_fc2.w"] = (6, eh)
    shapes["actor.slot_fc2.b"] = (6,)
    shapes["actor.discard.w"] = (15, hd)
    shapes["actor.discard.b"] = (15,)
    shapes["actor.fam_rule.w"] = (2, hd)
    shapes["actor.fam_rule.b"] = (2,)
    shapes["actor.shop_decision.w"] = (2, hd)
    shapes["actor.shop_decision.b"] = (2,)
    shapes["actor.offer_fc1.w"] = (eh, ent_in)
    shapes["actor.offer_fc1.b"] = (eh,)
    shapes["actor.offer_fc2.w"] = (1, eh)
    shapes["actor.offer_fc2.b"] = (1,)
    trunk("critic.trunk.")
    shapes["critic.value_fc1.w"] = (ch, hd)
    shapes["critic.value_fc1.b"] = (ch,)
    shapes["critic.value_fc2.w"] = (nb, ch)
    shapes["critic.value_fc2.b"] = (nb,)
    shapes["critic.survival_fc1.w"] = (ch, hd)
    shapes["critic.survival_fc1.b"] = (ch,)
    shapes["critic.survival_fc2.w"] = (3, ch)
    shapes["critic.survival_fc2.b"] = (3,)
    shapes["bin_centers"] = (nb,)
    return shapes


def validate_state(state: dict) -> None:
    """Raise ValueError if any tensor is missing, has the wrong shape/dtype, or is not finite."""
    meta = state["meta"]
    weights = state["weights"]
    expected = _expected_shapes(meta)
    for key, shape in expected.items():
        if key not in weights:
            raise ValueError(f"missing weight '{key}'")
        arr = np.asarray(weights[key])
        if tuple(arr.shape) != shape:
            raise ValueError(f"weight '{key}' has shape {tuple(arr.shape)}, expected {shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"weight '{key}' has non-finite values")
    extra = set(weights) - set(expected)
    if extra:
        raise ValueError(f"unexpected weight keys: {sorted(extra)}")


def make_state(weights: dict, meta: dict | None = None) -> dict:
    """Build a state dict from a plain weights dict, defaulting to the STUDENT_256 arch."""
    if meta is None:
        meta = {
            "version": VERSION,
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
    state = {"meta": dict(meta), "weights": {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}}
    validate_state(state)
    return state


def replace_actor(state: dict, new_actor: dict) -> dict:
    """Return a copy of ``state`` with every ``actor.*`` tensor replaced from ``new_actor``.

    ``new_actor`` may hold only actor keys (``actor.trunk.*``, ``actor.<head>``); critic tensors,
    ``bin_centers`` and meta are kept from ``state``.  The result is validated.
    """
    weights = {k: np.array(v, dtype=np.float32, copy=True) for k, v in state["weights"].items()}
    replaced = 0
    for key, value in new_actor.items():
        if not key.startswith("actor."):
            raise ValueError(f"replace_actor: '{key}' is not an actor tensor")
        if key not in weights:
            raise ValueError(f"replace_actor: unknown actor tensor '{key}'")
        weights[key] = np.array(value, dtype=np.float32, copy=True)
        replaced += 1
    if replaced != len(ACTOR_WEIGHT_KEYS):
        missing = sorted(set(ACTOR_WEIGHT_KEYS) - set(new_actor))
        raise ValueError(f"replace_actor: {len(missing)} actor tensors missing, e.g. {missing[:4]}")
    out = {"meta": dict(state["meta"]), "weights": weights}
    validate_state(out)
    return out


def actor_keys() -> list[str]:
    return list(ACTOR_WEIGHT_KEYS)


ACTOR_WEIGHT_KEYS: tuple[str, ...] = tuple(
    key for kind, prefix in _weight_keys({})
    for key in ((prefix + ".w", prefix + ".b") if kind != "f32s" else (prefix,))
    if prefix.startswith("actor.")
)


# ----------------------------------------------------------------------------------------------
# numpy reference forward (mirrors cpu_infer.rs actor path)
# ----------------------------------------------------------------------------------------------
def _lin(w: dict, name: str, x: np.ndarray) -> np.ndarray:
    return x @ w[name + ".w"].T + w[name + ".b"]


def _ln(x: np.ndarray, w: dict, name: str) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True, dtype=np.float32)
    d = x - mean
    var = (d * d).mean(axis=-1, keepdims=True, dtype=np.float32)
    return d / np.sqrt(var + LN_EPS) * w[name + ".w"] + w[name + ".b"]


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (np.float32(1.0) + np.exp(-x))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def _masked_log_softmax(logits: np.ndarray, ok: np.ndarray) -> np.ndarray:
    m = np.where(ok, logits, NEG_MASK_F32).astype(np.float32)
    mx = m.max()
    d = m - mx
    lse = np.log(np.exp(d).sum(dtype=np.float32))
    return (d - lse).astype(np.float32)


def _pool(toks: np.ndarray, valid: list[bool]) -> np.ndarray:
    ed = toks.shape[1]
    out = np.zeros(2 * ed, dtype=np.float32)
    idx = [i for i, v in enumerate(valid) if v]
    if not idx:
        return out
    sel = toks[idx]
    out[:ed] = sel.sum(axis=0, dtype=np.float32) / np.float32(len(idx))
    out[ed:] = sel.max(axis=0)
    return out


def _moe(h: np.ndarray, w: dict, prefix: str, meta: dict) -> np.ndarray:
    hd = int(meta["hidden_dim"])
    exp_d = int(meta["moe_expert_dim"])
    n_exp = int(meta["moe_experts"])
    x = _ln(h, w, prefix + ".ln")
    logits = _lin(w, prefix + ".router", x)
    probs = _softmax(logits.astype(np.float32))
    gates = probs / np.sqrt((probs * probs).sum(dtype=np.float32))
    hh = _silu(_lin(w, prefix + ".fc1", x))
    for e in range(n_exp):
        a = hd + e * exp_d
        hh[a : a + exp_d] = hh[a : a + exp_d] * gates[e]
    return h + _lin(w, prefix + ".fc2", hh)


def _trunk_forward(w: dict, meta: dict, prefix: str, obs: np.ndarray):
    ed = int(meta["entity_dim"])
    g_dim = int(meta["global_dim"])
    s_dim = int(meta["slot_dim"])
    o_dim = int(meta["offer_dim"])
    n_heads = int(meta["attn_heads"])
    head_dim = ed // n_heads

    g = obs[:g_dim]
    tok = np.zeros((7, ed), dtype=np.float32)
    tok[0] = _lin(w, prefix + "global_enc", g)
    slot_valid = [False] * 3
    for s in range(3):
        start = g_dim + s * s_dim
        sl = obs[start : start + s_dim]
        if sl[SLOT_INTACT_OFFSET] > np.float32(0.5):
            slot_valid[s] = True
            tok[1 + s] = _lin(w, prefix + "slot_enc", sl)
    offer_valid = [False] * 3
    for k in range(3):
        start = g_dim + 3 * s_dim + k * o_dim
        of = obs[start : start + o_dim]
        if of[OFFER_PRESENT_OFFSET] > np.float32(0.5):
            offer_valid[k] = True
            tok[4 + k] = _lin(w, prefix + "offer_enc", of)

    active = [0] + [1 + s for s in range(3) if slot_valid[s]] + [4 + k for k in range(3) if offer_valid[k]]
    x = tok[active]
    xln = np.stack([_ln(row, w, prefix + "attn_ln") for row in x]).astype(np.float32)
    qkv = _lin(w, prefix + "attn_qkv", xln)
    q = qkv[:, :ed].reshape(-1, n_heads, head_dim)
    k = qkv[:, ed : 2 * ed].reshape(-1, n_heads, head_dim)
    v = qkv[:, 2 * ed :].reshape(-1, n_heads, head_dim)
    scores = np.einsum("ahd,bhd->hab", q, k, optimize=True) * np.float32(1.0 / np.sqrt(head_dim))
    att = _softmax(scores.astype(np.float32), axis=-1)
    ctx = np.einsum("hab,bhd->ahd", att, v, optimize=True).reshape(-1, ed).astype(np.float32)
    x = x + _lin(w, prefix + "attn_out", ctx)
    xln2 = np.stack([_ln(row, w, prefix + "tok_ffn_ln") for row in x]).astype(np.float32)
    ff = _lin(w, prefix + "tok_ffn2", _silu(_lin(w, prefix + "tok_ffn1", xln2)))
    x = x + ff
    tok[active] = x

    cat = np.concatenate([g, tok[0], _pool(tok[1:4], slot_valid), _pool(tok[4:7], offer_valid)])
    h = _lin(w, prefix + "in_proj", cat.astype(np.float32))
    h = _moe(h, w, prefix + "moe1", meta)
    h = _moe(h, w, prefix + "moe2", meta)
    h = _ln(h, w, prefix + "final_ln")
    return h, tok


def forward_actor(state_or_weights: dict, obs, mask=None) -> np.ndarray:
    """Actor forward pass.  Returns the 48 masked log-probabilities (float32, -1e9 on illegal)."""
    if "weights" in state_or_weights:
        meta = state_or_weights["meta"]
        w = state_or_weights["weights"]
    else:
        w = state_or_weights
        meta = _DEFAULT_META
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    if obs.shape[0] != int(meta["obs_dim"]):
        raise ValueError(f"obs has {obs.shape[0]} entries, expected {meta['obs_dim']}")
    if mask is None:
        ok = np.ones(48, dtype=bool)
    else:
        ok = np.asarray(mask, dtype=bool).reshape(-1)
        if ok.shape[0] != 48:
            raise ValueError(f"mask has {ok.shape[0]} entries, expected 48")
    hd = int(meta["hidden_dim"])
    ed = int(meta["entity_dim"])
    p = "actor.trunk."
    h, tok = _trunk_forward(w, meta, p, obs)
    slot_toks = tok[1:4]
    offer_toks = tok[4:7]

    out = np.full(48, NEG_MASK_F32, dtype=np.float32)
    has_board = bool(ok[0] or ok[1])
    has_trick = bool(ok[2:24].any())
    has_trick_slots = bool(ok[9:24].any())
    has_sg = bool(ok[24] or ok[25] or ok[26])
    has_disc = bool(ok[27:42].any())
    has_fam = bool(ok[42] or ok[43])
    any_buy = bool(ok[44] or ok[45] or ok[46])
    leave_ok = bool(ok[47])
    has_shop = any_buy or leave_ok

    if has_board:
        out[0:2] = _masked_log_softmax(_lin(w, "actor.board", h), ok[0:2])

    slot_scores = np.zeros((3, 6), dtype=np.float32)
    if has_trick_slots or has_sg:
        for s in range(3):
            needed = (
                has_trick_slots
                and bool(ok[9 + s] or ok[12 + s] or ok[15 + s] or ok[18 + s] or ok[21 + s])
            ) or bool(ok[24 + s])
            if needed:
                ent_in = np.concatenate([h, slot_toks[s]]).astype(np.float32)
                hid = _silu(_lin(w, "actor.slot_fc1", ent_in))
                slot_scores[s] = _lin(w, "actor.slot_fc2", hid)

    if has_trick:
        fam_logits = _lin(w, "actor.trick_family", h)
        fam_mask = [bool(x) for x in ok[2:9]] + [
            bool(ok[9 + f * 3] or ok[10 + f * 3] or ok[11 + f * 3]) for f in range(5)
        ]
        fam_lp = _masked_log_softmax(fam_logits, np.array(fam_mask, dtype=bool))
        out[2:9] = fam_lp[:7]
        for f in range(5):
            if fam_mask[7 + f]:
                within = _masked_log_softmax(slot_scores[:, f], ok[9 + f * 3 : 12 + f * 3])
                for s in range(3):
                    out[9 + f * 3 + s] = fam_lp[7 + f] + within[s]

    if has_sg:
        out[24:27] = _masked_log_softmax(slot_scores[:, 5].copy(), ok[24:27])

    if has_disc:
        out[27:42] = _masked_log_softmax(_lin(w, "actor.discard", h), ok[27:42])

    if has_fam:
        out[42:44] = _masked_log_softmax(_lin(w, "actor.fam_rule", h), ok[42:44])

    if has_shop:
        offer_logits = np.zeros(3, dtype=np.float32)
        if any_buy:
            for k in range(3):
                if ok[44 + k]:
                    ent_in = np.concatenate([h, offer_toks[k]]).astype(np.float32)
                    hid = _silu(_lin(w, "actor.offer_fc1", ent_in))
                    offer_logits[k] = _lin(w, "actor.offer_fc2", hid)[0]
        shop_dec_logits = _lin(w, "actor.shop_decision", h)
        shop_dec_lp = _masked_log_softmax(shop_dec_logits, np.array([any_buy, leave_ok], dtype=bool))
        if any_buy:
            within_offer = _masked_log_softmax(offer_logits, ok[44:47])
            for k in range(3):
                out[44 + k] = shop_dec_lp[0] + within_offer[k]
        out[47] = shop_dec_lp[1]

    out[~ok] = NEG_MASK_F32
    return out.astype(np.float32)


_DEFAULT_META = {
    "version": VERSION,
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


def select_greedy_action(log_probs, mask) -> int:
    """Mirror of ``pukey_engine::select_greedy_action``: hierarchical family-then-within greedy."""
    lp = np.asarray(log_probs, dtype=np.float32)
    ok = np.asarray(mask, dtype=bool)
    best_prob = np.float32(-1.0)
    best_act = 0

    def group(start: int, length: int) -> None:
        nonlocal best_prob, best_act
        gp = np.float32(0.0)
        gb = -1
        gbl = np.float32(-np.inf)
        for off in range(length):
            idx = start + off
            if ok[idx]:
                v = lp[idx]
                gp = np.float32(gp + np.exp(v))
                if v > gbl:
                    gbl = v
                    gb = idx
        if gb != -1 and gp > best_prob:
            best_prob = gp
            best_act = gb

    for idx in range(9):
        group(idx, 1)
    for fam in range(5):
        group(9 + fam * 3, 3)
    for idx in range(24, 44):
        group(idx, 1)
    group(44, 3)
    group(47, 1)
    return int(best_act)


if __name__ == "__main__":
    import sys

    st = load_pukey(sys.argv[1] if len(sys.argv) > 1 else "reference/pukey-ai/release-v9/model.pukey")
    params = sum(int(v.size) for v in st["weights"].values())
    actor_params = sum(int(v.size) for k, v in st["weights"].items() if k.startswith("actor."))
    print("meta:", st["meta"])
    print(f"tensors={len(st['weights'])} params={params} actor_params={actor_params}")
