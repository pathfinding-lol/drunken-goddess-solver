#!/usr/bin/env python3
"""Paired comparison of campaign JSON files run on the same seeds.

Usage:
  py -3 tools/tune/paired_eval.py A.json B.json [A2.json B2.json ...]

Each pair (A, B) must cover the same seed set. For clears and zero-deaths it prints the paired
win/loss counts (A only / B only / both / neither) and the two-sided exact McNemar test p-value
(two-sided binomial on the discordant pairs, H0: P(A only) = P(B only) = 0.5). The last row pools
all pairs (the two seed columns). All rows are also printed as a markdown table.
"""
import json
import math
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    eps = {int(e["seed"]): e for e in d["episodes_detail"]}
    return d, eps


def mcnemar_exact(a, b):
    """Two-sided exact McNemar p-value for discordant counts a (A only) and b (B only)."""
    n = a + b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(a, b) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired(eps_a, eps_b, key):
    seeds = sorted(set(eps_a) & set(eps_b))
    a_only = b_only = both = neither = 0
    ca = cb = 0
    for s in seeds:
        va = bool(eps_a[s][key])
        vb = bool(eps_b[s][key])
        ca += va
        cb += vb
        if va and vb:
            both += 1
        elif va:
            a_only += 1
        elif vb:
            b_only += 1
        else:
            neither += 1
    n = len(seeds)
    return {
        "n": n,
        "a": ca,
        "b": cb,
        "a_only": a_only,
        "b_only": b_only,
        "both": both,
        "neither": neither,
        "p": mcnemar_exact(a_only, b_only),
    }


def fmt_row(name, r):
    ar = 100.0 * r["a"] / r["n"] if r["n"] else 0.0
    br = 100.0 * r["b"] / r["n"] if r["n"] else 0.0
    delta = 100.0 * (r["a"] - r["b"]) / r["n"] if r["n"] else 0.0
    return (
        f"| {name} | {r['n']} | {r['a']} ({ar:.2f}%) | {r['b']} ({br:.2f}%) | {delta:+.2f} | "
        f"{r['a_only']} / {r['b_only']} | {r['both']} / {r['neither']} | {r['p']:.4g} |"
    )


def main(argv):
    if len(argv) < 3 or (len(argv) - 1) % 2 != 0:
        print(__doc__)
        return 2
    pairs = [(argv[i], argv[i + 1]) for i in range(1, len(argv), 2)]
    header = (
        "| pair | n | A clears | B clears | delta (pp) | A only / B only | both / neither | McNemar p |\n"
        "|---|---|---|---|---|---|---|---|"
    )
    out_md = []
    for clear_key, title in (("cleared", "clears"), ("zero_death", "zero-deaths")):
        pooled_a = {}
        pooled_b = {}
        rows = []
        print(f"\n=== {title} ===")
        print(header)
        for i, (pa, pb) in enumerate(pairs):
            da, ea = load(pa)
            db, eb = load(pb)
            if set(ea) != set(eb):
                print(f"seed sets differ: {pa} vs {pb} ({len(set(ea) ^ set(eb))} seeds)")
                return 2
            r = paired(ea, eb, clear_key)
            name = f"{da.get('agent', '?')} vs {db.get('agent', '?')} [{pa.split('/')[-1]} vs {pb.split('/')[-1]}]"
            row = fmt_row(name, r)
            rows.append(row)
            print(row)
            for s, e in ea.items():
                pooled_a[s] = e
                pooled_b[s] = e
            # pooled needs matching entries; accumulate after the loop
        # Pool across all pairs (the seed columns are disjoint in normal use).
        all_a, all_b = {}, {}
        ok = True
        for pa, pb in pairs:
            _, ea = load(pa)
            _, eb = load(pb)
            for s in ea:
                if s in all_a:
                    ok = False
                all_a[s] = ea[s]
                all_b[s] = eb[s]
        if ok and all_a:
            r = paired(all_a, all_b, clear_key)
            row = fmt_row("pooled", r)
            rows.append(row)
            print(row)
        out_md.append((title, rows))
    print("\n=== markdown ===")
    for title, rows in out_md:
        print(f"\n{title}:\n" + header)
        print("\n".join(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
