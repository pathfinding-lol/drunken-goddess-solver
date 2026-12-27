"""Shared `.rvw` value-model format helpers (must match src/value_model.rs exactly).

Format: JSON object
  format="reflux-value-net", version=1, feature_spec="reflux-v1", activation="silu",
  hidden1, hidden2, w1, b1, w2, b2, w3, b3, checksum (FNV-1a 64 over raw f32 LE bytes of
  w1, b1, w2, b2, w3, b3 in that order), optional metrics.

Version 2 adds the optional second output head `p_nd` = P(clear the run with zero busts):
  version=2, ..., w3, b3, w3_pnd, b3_pnd, checksum (FNV-1a 64 over w1, b1, w2, b2, w3, b3,
  w3_pnd, b3_pnd in that order). Version 1 files stay valid and have p_nd = 0.0.
"""
from __future__ import annotations

import json
import struct
from typing import Iterable

FORMAT = "reflux-value-net"
VERSION = 1
VERSION_PAIR = 2
FEATURE_SPEC = "reflux-v1"
ACTIVATION = "silu"
FEATURE_DIM = 72

FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x00000100000001B3
MASK64 = (1 << 64) - 1


def fnv1a64_floats(arrays: Iterable[Iterable[float]]) -> str:
    """FNV-1a 64 over the little-endian f32 bytes of the given float arrays, in order."""
    h = FNV_OFFSET
    for arr in arrays:
        packed = b"".join(struct.pack("<f", float(v)) for v in arr)
        for b in packed:
            h ^= b
            h = (h * FNV_PRIME) & MASK64
    return f"{h:016x}"


def _flatten(arr) -> list[float]:
    # numpy array or nested list -> flat list of floats (f32-exact values)
    if hasattr(arr, "ravel"):
        return [float(v) for v in arr.ravel().tolist()]
    out: list[float] = []
    for item in arr:
        if isinstance(item, (list, tuple)):
            out.extend(_flatten(item))
        else:
            out.append(float(item))
    return out


def make_payload(
    w1, b1, w2, b2, w3, b3: float, hidden1: int, hidden2: int,
    feature_dim: int = FEATURE_DIM, metrics: dict | None = None,
) -> dict:
    w1 = _flatten(w1)
    b1 = _flatten(b1)
    w2 = _flatten(w2)
    b2 = _flatten(b2)
    w3 = _flatten(w3)
    b3 = float(b3)
    expected = [hidden1 * feature_dim, hidden1, hidden2 * hidden1, hidden2, hidden2]
    for name, arr, exp in zip(("w1", "b1", "w2", "b2", "w3"), (w1, b1, w2, b2, w3), expected):
        if len(arr) != exp:
            raise ValueError(f"{name}: got {len(arr)} values, expected {exp}")
    payload = {
        "format": FORMAT,
        "version": VERSION,
        "feature_spec": FEATURE_SPEC,
        "activation": ACTIVATION,
        "hidden1": hidden1,
        "hidden2": hidden2,
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "w3": w3,
        "b3": b3,
    }
    payload["checksum"] = fnv1a64_floats([w1, b1, w2, b2, w3, [b3]])
    if metrics is not None:
        payload["metrics"] = metrics
    return payload


def write_rvw(path: str, w1, b1, w2, b2, w3, b3: float, hidden1: int, hidden2: int,
              metrics: dict | None = None) -> dict:
    payload = make_payload(w1, b1, w2, b2, w3, b3, hidden1, hidden2, metrics=metrics)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
        f.write("\n")
    return payload


def write_zero_model(path: str, hidden1: int = 64, hidden2: int = 64, feature_dim: int = FEATURE_DIM) -> dict:
    d = feature_dim
    return write_rvw(
        path,
        [0.0] * (hidden1 * d), [0.0] * hidden1,
        [0.0] * (hidden2 * hidden1), [0.0] * hidden2,
        [0.0] * hidden2, 0.0,
        hidden1, hidden2,
        metrics={"note": "placeholder zero model (outputs 0.5); replace with trained weights"},
    )


def payload_checksum(payload: dict) -> str:
    arrays = [payload["w1"], payload["b1"], payload["w2"], payload["b2"], payload["w3"], [payload["b3"]]]
    if payload.get("version") == VERSION_PAIR:
        arrays += [payload["w3_pnd"], [payload["b3_pnd"]]]
    return fnv1a64_floats(arrays)


def make_payload_v2(
    w1, b1, w2, b2, w3, b3: float, w3_pnd, b3_pnd: float, hidden1: int, hidden2: int,
    feature_dim: int = FEATURE_DIM, metrics: dict | None = None,
) -> dict:
    """Version 2 payload: p_clear head (w3, b3) + p_nd head (w3_pnd, b3_pnd)."""
    w1 = _flatten(w1)
    b1 = _flatten(b1)
    w2 = _flatten(w2)
    b2 = _flatten(b2)
    w3 = _flatten(w3)
    b3 = float(b3)
    w3_pnd = _flatten(w3_pnd)
    b3_pnd = float(b3_pnd)
    expected = [hidden1 * feature_dim, hidden1, hidden2 * hidden1, hidden2, hidden2, hidden2]
    for name, arr, exp in zip(("w1", "b1", "w2", "b2", "w3", "w3_pnd"),
                              (w1, b1, w2, b2, w3, w3_pnd), expected):
        if len(arr) != exp:
            raise ValueError(f"{name}: got {len(arr)} values, expected {exp}")
    payload = {
        "format": FORMAT,
        "version": VERSION_PAIR,
        "feature_spec": FEATURE_SPEC,
        "activation": ACTIVATION,
        "hidden1": hidden1,
        "hidden2": hidden2,
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "w3": w3,
        "b3": b3,
        "w3_pnd": w3_pnd,
        "b3_pnd": b3_pnd,
    }
    payload["checksum"] = fnv1a64_floats([w1, b1, w2, b2, w3, [b3], w3_pnd, [b3_pnd]])
    if metrics is not None:
        payload["metrics"] = metrics
    return payload


def write_rvw_v2(path: str, w1, b1, w2, b2, w3, b3: float, w3_pnd, b3_pnd: float,
                 hidden1: int, hidden2: int, metrics: dict | None = None) -> dict:
    payload = make_payload_v2(w1, b1, w2, b2, w3, b3, w3_pnd, b3_pnd, hidden1, hidden2, metrics=metrics)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
        f.write("\n")
    return payload


def read_rvw(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    expected = payload_checksum(payload)
    if payload.get("checksum") != expected:
        raise ValueError(f"checksum mismatch: file {payload.get('checksum')} vs computed {expected}")
    return payload


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 2:
        p = write_zero_model(sys.argv[1])
        print(f"wrote zero model to {sys.argv[1]} (checksum {p['checksum']})")
