"""Print numpy predictions of a `.rvw` value model for dataset rows (Rust<->Python parity helper).

Usage:
    python tools/tune/parity_check.py <model.rvw> <features.f32> <row> [<row> ...]

The forward pass mirrors `ValueNet::logit`/`predict` in `src/value_model.rs` exactly:
Linear -> SiLU -> Linear -> SiLU -> Linear -> sigmoid, float32 weights, float32 input.
Compare the output with:
    check_value_model <model.rvw> --row <features.f32> <row>
"""

import json
import sys

import numpy as np


def forward(payload: dict, x: np.ndarray) -> tuple[float, float]:
    def linear(w: list[float], b: list[float], inp: np.ndarray) -> np.ndarray:
        wm = np.asarray(w, dtype=np.float32).reshape(len(b), inp.shape[0])
        bv = np.asarray(b, dtype=np.float32)
        return wm @ inp + bv

    def silu(v: np.ndarray) -> np.ndarray:
        return v / (np.float32(1.0) + np.exp(-v))

    h = silu(linear(payload["w1"], payload["b1"], x.astype(np.float32)))
    h = silu(linear(payload["w2"], payload["b2"], h))
    z = float(np.asarray(payload["w3"], dtype=np.float32) @ h + np.float32(payload["b3"]))
    p = 1.0 / (1.0 + np.exp(-z))
    return z, p


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    model_path, feat_path = sys.argv[1], sys.argv[2]
    rows = [int(r) for r in sys.argv[3:]]
    with open(model_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    hidden1 = int(payload["hidden1"])
    dim = len(payload["w1"]) // hidden1
    raw = np.fromfile(feat_path, dtype=np.float32)
    if raw.size % dim != 0:
        raise SystemExit(f"{feat_path} size {raw.size} is not a multiple of {dim}")
    table = raw.reshape(-1, dim)
    for r in rows:
        z, p = forward(payload, table[r])
        print(f"row {r}: logit={z:.6f} predict={p:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
