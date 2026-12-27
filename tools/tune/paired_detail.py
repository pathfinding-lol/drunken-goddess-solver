"""Paired comparison of two campaign JSON files on their common seeds (clears and zero-deaths)."""
import json, math, sys
from fractions import Fraction
from itertools import combinations

def load(path):
    d = json.load(open(path))
    return {int(e["seed"]): e for e in d["episodes_detail"]}

def mcnemar(b, c):
    # exact two-sided binomial test on discordant pairs
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1))
    return min(1.0, float(Fraction(2 * tail, 1 << n)))

def pair(pa, pb):
    A, B = load(pa), load(pb)
    common = sorted(set(A) & set(B))
    row = {"n": len(common)}
    for key in ("cleared", "zero_death"):
        a = sum(1 for s in common if A[s][key]); b = sum(1 for s in common if B[s][key])
        only_a = sum(1 for s in common if A[s][key] and not B[s][key])
        only_b = sum(1 for s in common if B[s][key] and not A[s][key])
        both = sum(1 for s in common if A[s][key] and B[s][key])
        neither = len(common) - only_a - only_b - both
        row[key] = (a, b, only_a, only_b, both, neither, mcnemar(only_a, only_b))
    return row

if __name__ == "__main__":
    rows = [pair(a, b) for a, b in zip(sys.argv[1::2], sys.argv[2::2])]
    tot = {"n": 0, "cleared": [0]*6, "zero_death": [0]*6}
    for pa, pb, r in zip(sys.argv[1::2], sys.argv[2::2], rows):
        for key in ("cleared", "zero_death"):
            a, b, oa, ob, both, neither, p = r[key]
            print(f"{pa.split('/')[-1]} vs {pb.split('/')[-1]} n={r['n']} {key}: A={a} B={b} Aonly={oa} Bonly={ob} both={both} neither={neither} p={p:.4f}")
    if len(rows) > 1:
        for key in ("cleared", "zero_death"):
            vals = [0]*6
            for r in rows:
                vals = [x + y for x, y in zip(vals, r[key][:6])]
            print(f"POOLED n={sum(r['n'] for r in rows)} {key}: A={vals[0]} B={vals[1]} Aonly={vals[2]} Bonly={vals[3]} both={vals[4]} neither={vals[5]} p={mcnemar(vals[2], vals[3]):.4f}")
