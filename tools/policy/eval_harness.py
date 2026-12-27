"""Paired evaluation harness for pukey-policy checkpoints (tools/policy).

Runs any `.pukey` checkpoint through the same paired campaign protocol used for the
benchmark tables (default: 256 seeds per column, columns 20000 and 9200000), then pairs
the episode results against the baseline `benchmarks/raw/pukey-policy-<col>-256.json`
on the common seeds with the exact two-sided McNemar test from tools/tune/paired_detail.py.

Usage:
  py -3 tools/policy/eval_harness.py --ckpt models/policy_x.pukey --tag x
  py -3 tools/policy/eval_harness.py --ckpt models/policy_smoke.pukey --tag smoke --n 16 --jobs 6
  py -3 tools/policy/eval_harness.py --ckpt A.pukey --tag a --compare tools/policy/runs/b-20000-256.json

Env-knob arms (no checkpoint; the agent is a reflux scope and knobs go through --env):
  py -3 tools/policy/eval_harness.py --agent reflux --tag arm --n 64 --jobs 12 \
      --base 'benchmarks/diag/tune/macro-base2-{col}-64.json' --env REFLUX_OVERRIDDEN=actor

--ckpt is optional now: when omitted, `--model` is not passed to the binary (required for reflux
arms; `--agent pukey-policy` still requires it). `--base PATTERN` is a per-column baseline JSON
template with `{col}` (default: <baseline-dir>/pukey-policy-<col>-256.json); `--compare`
overrides it and may also contain `{col}`. `--env KEY=VALUE` (repeatable) adds environment
variables to the campaign subprocess. Pairing is always on the common seeds.

Exit code 0 if every requested run finished with the requested number of episodes, else 1.
A run whose output JSON already exists with the right episode count is reused (skip the sim).
A campaign run that fails without writing its JSON is retried up to 3 times (10 s apart), e.g.
while the binary is being rebuilt.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "tune"))
from paired_detail import mcnemar  # noqa: E402  (exact two-sided McNemar on discordant pairs)


def load_episodes(path):
    with open(path) as f:
        d = json.load(f)
    return {int(e["seed"]): e for e in d["episodes_detail"]}


def pair_episodes(a, b):
    """a = base, b = candidate; returns per-key counts on the common seeds."""
    common = sorted(set(a) & set(b))
    row = {"n": len(common)}
    for key in ("cleared", "zero_death"):
        ka = sum(1 for s in common if a[s][key])
        kb = sum(1 for s in common if b[s][key])
        oa = sum(1 for s in common if a[s][key] and not b[s][key])
        ob = sum(1 for s in common if b[s][key] and not a[s][key])
        row[key] = {"a": ka, "b": kb, "only_a": oa, "only_b": ob, "p": mcnemar(oa, ob)}
    return row


def pool(rows, key):
    a = sum(r[key]["a"] for r in rows)
    b = sum(r[key]["b"] for r in rows)
    oa = sum(r[key]["only_a"] for r in rows)
    ob = sum(r[key]["only_b"] for r in rows)
    return {"a": a, "b": b, "only_a": oa, "only_b": ob, "p": mcnemar(oa, ob)}


def main():
    ap = argparse.ArgumentParser(description="Paired campaign evaluation of a .pukey checkpoint")
    ap.add_argument("--ckpt", default=None, help="path to the .pukey checkpoint (required for pukey-policy)")
    ap.add_argument("--tag", required=True, help="name for the output files (<tag>-<col>-<n>.json)")
    ap.add_argument("--seeds", default="20000,9200000", help="comma list of column seed starts")
    ap.add_argument("--n", type=int, default=256, help="episodes per column (default 256)")
    ap.add_argument("--jobs", type=int, default=6, help="parallel episodes (default 6)")
    ap.add_argument("--baseline-dir", default=os.path.join(ROOT, "benchmarks", "raw"))
    ap.add_argument("--base", default=None,
                    help="per-column baseline JSON template with {col} (default: <baseline-dir>/pukey-policy-{col}-256.json)")
    ap.add_argument("--compare", default=None,
                    help="optional JSON (template with {col} allowed) of another run to pair against instead of the baseline")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="extra environment variable for the campaign subprocess (repeatable)")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "tools", "policy", "runs"))
    ap.add_argument("--binary", default=os.path.join(ROOT, "target", "release", "reflux-solver.exe"))
    ap.add_argument("--agent", default="pukey-policy")
    args = ap.parse_args()
    if not os.path.isabs(args.binary):
        args.binary = os.path.join(ROOT, args.binary)

    env = dict(os.environ)
    for item in args.env:
        if "=" not in item:
            print(f"ERROR: --env expects KEY=VALUE, got '{item}'")
            return 1
        k, v = item.split("=", 1)
        env[k] = v
    ckpt = None
    if args.ckpt is not None:
        ckpt = os.path.abspath(args.ckpt)
        if not os.path.isfile(ckpt):
            print(f"ERROR: checkpoint not found: {ckpt}")
            return 1
    elif args.agent == "pukey-policy":
        print("ERROR: --ckpt is required for --agent pukey-policy")
        return 1
    base_pattern = args.base or os.path.join(args.baseline_dir, "pukey-policy-{col}-256.json")
    os.makedirs(args.out_dir, exist_ok=True)
    cols = [s.strip() for s in args.seeds.split(",") if s.strip()]
    failed = False
    rows = []
    summary_parts = []
    ckpt_txt = os.path.relpath(ckpt, ROOT) if ckpt else "none"
    env_txt = ",".join(args.env) if args.env else "none"
    print(f"eval_harness agent={args.agent} ckpt={ckpt_txt} tag={args.tag} n={args.n} jobs={args.jobs} "
          f"base={base_pattern} env={env_txt}")
    for col in cols:
        out = os.path.join(args.out_dir, f"{args.tag}-{col}-{args.n}.json")
        log = os.path.join(args.out_dir, f"{args.tag}-{col}-{args.n}.log")
        t0 = time.time()
        reused = False
        if os.path.isfile(out):
            try:
                reused = len(load_episodes(out)) == args.n
            except Exception:
                reused = False
        if not reused:
            cmd = [args.binary, "campaign", "--seeds", f"{col}:{args.n}", "--agent", args.agent]
            if ckpt is not None:
                cmd += ["--model", ckpt]
            cmd += ["--jobs", str(args.jobs), "--verbose", "--json", out]
            rc = None
            err = ""
            for attempt in range(1, 4):
                try:
                    with open(log, "w") as lf:
                        rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
                except OSError as e:  # binary missing or locked by a rebuild
                    rc, err = None, str(e)
                if rc == 0 and os.path.isfile(out):
                    break
                if attempt < 3:
                    time.sleep(10)
            if rc != 0 or not os.path.isfile(out):
                print(f"FAIL run col={col}: rc={rc} {err} (see {os.path.relpath(log, ROOT)})")
                failed = True
                summary_parts.append(f"col_{col}=FAIL")
                continue
        try:
            cand = load_episodes(out)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL parse col={col}: {e}")
            failed = True
            summary_parts.append(f"col_{col}=FAIL")
            continue
        if len(cand) != args.n:
            print(f"FAIL col={col}: expected {args.n} episodes, got {len(cand)}")
            failed = True
            summary_parts.append(f"col_{col}=FAIL")
            continue
        base_path = (args.compare if args.compare else base_pattern).replace("{col}", col)
        if not os.path.isabs(base_path):
            base_path = os.path.join(ROOT, base_path)
        base = load_episodes(base_path)
        r = pair_episodes(base, cand)
        r["col"] = col
        rows.append(r)
        c, z = r["cleared"], r["zero_death"]
        how = "reuse" if reused else f"{time.time() - t0:.0f}s"
        print(f"col {col}: n={r['n']} clears base={c['a']} ckpt={c['b']} only_base={c['only_a']} "
              f"only_ckpt={c['only_b']} p={c['p']:.4f} | zero-death base={z['a']} ckpt={z['b']} "
              f"only_base={z['only_a']} only_ckpt={z['only_b']} p={z['p']:.4f} ({how})")
        summary_parts.append(
            f"col_{col}=n{r['n']}/ckpt{c['b']}/base{c['a']}/ob{c['only_a']}/oc{c['only_b']}/p{c['p']:.4f}"
            f"/zd_ckpt{z['b']}/zd_base{z['a']}/zd_ob{z['only_a']}/zd_oc{z['only_b']}/zd_p{z['p']:.4f}")
    if rows:
        pc = pool(rows, "cleared")
        pz = pool(rows, "zero_death")
        n = sum(r["n"] for r in rows)
        print(f"POOLED: n={n} clears base={pc['a']} ckpt={pc['b']} only_base={pc['only_a']} "
              f"only_ckpt={pc['only_b']} p={pc['p']:.4f} | zero-death base={pz['a']} ckpt={pz['b']} "
              f"only_base={pz['only_a']} only_ckpt={pz['only_b']} p={pz['p']:.4f}")
        summary_parts.append(
            f"pooled=n{n}/ckpt{pc['b']}/base{pc['a']}/ob{pc['only_a']}/oc{pc['only_b']}/p{pc['p']:.4f}"
            f"/zd_ckpt{pz['b']}/zd_base{pz['a']}/zd_ob{pz['only_a']}/zd_oc{pz['only_b']}/zd_p{pz['p']:.4f}")
    print("EVAL_RESULT tag=" + args.tag + " " + " ".join(summary_parts))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
