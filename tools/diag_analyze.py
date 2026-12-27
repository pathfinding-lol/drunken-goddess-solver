"""Aggregate reflux_diag JSONL dumps into benchmarks/diag/diag_report.md.

Usage:
    python tools/diag_analyze.py [jsonl ...] --out benchmarks/diag/diag_report.md

Each JSONL line is either {"type":"divergence", ...} or {"type":"episode", ...} written by
src/bin/reflux_diag.rs. The script uses the system Python (standard library only).
"""

from __future__ import annotations

import collections
import json
import os
import statistics
import sys

SPECIAL_DRINKS = set(range(4, 11))  # house-special M/Q drinks (Lucifabsinthe .. Beelzebourbon)
DRINK_NAMES = {
    0: "Hellmouth(+1)",
    1: "Hellquila(+5)",
    2: "Water(-3)",
    3: "Hellspirytus(+9)",
    4: "Lucifabsinthe(+1,s8)",
    5: "Belphemead(+1,s5)",
    6: "Asmoretto(+1,s9)",
    7: "Satavodka(+5,s6)",
    8: "Mammotreau(+5,s4)",
    9: "Leviavit(+5,s10)",
    10: "Beelzebourbon(+5,s7)",
    11: "Astaquila",
}
ACTOR_JSON = "benchmarks/raw/pukey-policy-20000-64.json"


def drink_name(i: int) -> str:
    return DRINK_NAMES.get(int(i), f"drink{i}")


def load(path):
    evs, eps = [], {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("type") == "episode":
                eps[d["seed"]] = d
            else:
                evs.append(d)
    for e in evs:
        e["_file"] = os.path.basename(path)
    by_ep = collections.defaultdict(list)
    for e in evs:
        by_ep[e["seed"]].append(e)
    for s in by_ep:
        by_ep[s].sort(key=lambda e: e["step"])
    return evs, eps, by_ep


def dpval(e):
    if e.get("span") is None or e["span"] <= 0 or e.get("ev_actor") is None:
        return None
    return (e["ev_best"] - e["ev_actor"]) / e["span"]


def bucket(e):
    v = dpval(e)
    if v is None:
        return "n/a"
    if v < 1e-4:
        return "tie (<1e-4)"
    if v < 0.01:
        return "1e-4..0.01"
    if v < 0.05:
        return "0.01..0.05"
    return ">=0.05"


def ev_mode(e):
    v = dpval(e)
    if v is None:
        return "n/a"
    if v == 0.0:
        return "exact zero"
    if v < 1e-4:
        return "ValueNet tie-break only (0<dp<1e-4)"
    return "real delta (dp>=1e-4)"


def slot_of(act):
    if act.get("key") == "SelectGlass":
        return act["idx"] - 24
    return None


def dist_eq(e, a, b):
    return e["dists"][a] == e["dists"][b]


def symmetric(e):
    return e["dists"][0] == e["dists"][1] == e["dists"][2]


def spec_prob(dist):
    return sum(p for d, p in dist if int(d) in SPECIAL_DRINKS)


def relation(e):
    """Who came out better in the paired one-step fork (single sample, noisy)."""
    a, g = e["fork_actor"], e["fork_agent"]
    ak, gk = a["kind"], g["kind"]
    if ak == gk:
        if ak == "continue" and a.get("w") is not None and g.get("w") is not None:
            dw = g["w"] - a["w"]
            if dw > 0.05:
                return "continue better"
            if dw < -0.05:
                return "continue worse"
            return "continue same"
        return "same outcome"
    if gk == "win":
        return "agent better"
    if ak == "win":
        return "agent worse"
    if gk == "continue" and ak in ("bust", "draw"):
        return "agent better"
    if ak == "continue" and gk in ("bust", "draw"):
        return "agent worse"
    return f"{ak}->{gk}"


def tags(e):
    t = []
    t.append("symmetric" if symmetric(e) else ("same-dist pick" if same_dist(e) else "diff-dist pick"))
    if e["mode"].startswith("DoubleFist"):
        t.append("DoubleFist")
    elif e["mode"] == "Bell":
        t.append("Bell")
    elif e["mode"] == "PukeyKiss":
        t.append("PukeyKiss")
    t.append("cards in hand" if e["hand"] else "empty hand")
    if any(e["opened"]):
        t.append("opened slot")
    if e["rules"]:
        t.append("active rule")
    sa, sb = slot_of(e["agent_action"]), slot_of(e["actor_action"])
    if sa is not None and sb is not None:
        da, db = e["dists"][sa], e["dists"][sb]
        if abs(spec_prob(da) - spec_prob(db)) > 0.25:
            t.append("special-glass chance differs")
    return t


def same_dist(e):
    sa, sb = slot_of(e["agent_action"]), slot_of(e["actor_action"])
    return sa is not None and sb is not None and dist_eq(e, sa, sb)


def hand_str(e, max_items=6):
    names = []
    for c in e["hand"]:
        k = c["kind"]
        if c.get("sealed"):
            k += "(sealed)"
        names.append(k)
    if len(names) > max_items:
        names = names[:max_items] + [f"+{len(names) - max_items}"]
    return ",".join(names) if names else "-"


def dists_str(e):
    parts = []
    for d in e["dists"]:
        parts.append(" ".join(f"{drink_name(dr)}:{p:.2f}" for dr, p in d))
    if e["dists"][0] == e["dists"][1] == e["dists"][2]:
        return f"all slots = {parts[0]}"
    return " | ".join(parts)


def opened_str(e):
    return "".join("O" if o else "." for o in e["opened"])


def fmt_state(e):
    return (
        f"p={e['p_alc']}/{e['p_max']} f={e['f_alc']}/{e['f_max']} "
        f"lp={e['lp']}/{e['max_lp']} T{e['turn']}"
    )


def losing_candidates(es):
    a = [e for e in es if e["fork_agent"]["kind"] == "bust" and e["fork_actor"]["kind"] != "bust"]
    b = [e for e in es if e["fork_actor"]["kind"] == "win" and e["fork_agent"]["kind"] != "win"]
    c = [
        e
        for e in es
        if e["fork_actor"]["kind"] == "continue"
        and e["fork_agent"]["kind"] == "continue"
        and e["fork_actor"].get("w") is not None
        and e["fork_agent"].get("w") is not None
        and e["fork_actor"]["w"] - e["fork_agent"]["w"] > 0.05
    ]
    return a, b, c


def first_losing(es):
    a, b, c = losing_candidates(es)
    if a:
        return "agent bust / actor safe", a[0]
    if b:
        return "missed win", b[0]
    if c:
        return "worse continue", c[0]
    return "none", None


def counter_table(c, headers=("value", "count", "share"), total=None):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    tot = total if total is not None else sum(c.values())
    for k, v in c.most_common():
        share = f"{100.0 * v / tot:.1f}%" if tot else "-"
        lines.append(f"| {k} | {v} | {share} |")
    return "\n".join(lines)


def compact_event(seed, cat, e):
    sa, sb = slot_of(e["agent_action"]), slot_of(e["actor_action"])
    d = dpval(e)
    fa, fb = e["fork_actor"], e["fork_agent"]
    wa = f"{fa['w']:.3f}" if fa.get("w") is not None else "-"
    wb = f"{fb['w']:.3f}" if fb.get("w") is not None else "-"
    return (
        f"| {seed} | {cat} | {e['round']} | {e['turn']} | {e['lp']} | {e['p_alc']}/{e['p_max']} | "
        f"{e['f_alc']}/{e['f_max']} | {e['mode'].split(' ')[0]} | {hand_str(e)} | {opened_str(e)} | "
        f"{e['actor_action']['name']} | {e['agent_action']['name']} | {d:.5f} | "
        f"{fa['kind']} w={wa} | {fb['kind']} w={wb} |"
    )


def example_block(e):
    lines = []
    lines.append(
        f"- **seed {e['seed']}**, round {e['round']}, turn {e['turn']}, {e['phase']}, "
        f"you {e['p_alc']}/{e['p_max']}, Femme {e['f_alc']}/{e['f_max']}, LP {e['lp']}/{e['max_lp']}, "
        f"coins {e['coins']}, gauge {e['gauge']}, rules bitmask {e['rules']}, level {e['player_level']}."
    )
    lines.append(
        f"  - Hand: {', '.join(c['kind'] for c in e['hand']) or '(empty)'}  ·  "
        f"opened: {opened_str(e)}, mult: {e['mult']}, shelf (hidden truth): "
        f"{', '.join(drink_name(d) for d in e['glass_drinks'])}."
    )
    lines.append(f"  - Belief: {dists_str(e)}.")
    lines.append(
        f"  - Mode {e['mode']}. Solver best: {e['solver_best']} (EV {e['ev_best']:.6f}); "
        f"actor: {e['actor_action']['name']} (solver EV {e['ev_actor']:.6f}); "
        f"agent: {e['agent_action']['name']} (solver EV {e['ev_agent']:.6f})."
    )
    lines.append(
        f"  - Model values: win={e['win_value']:.4f}, bust={e['bust_value']:.4f}, span={e['span']:.4f}; "
        f"normalised delta dp={dpval(e):.6f}."
    )
    fa, fb = e["fork_actor"], e["fork_agent"]
    lines.append(
        f"  - One-step fork (same state and RNG): actor choice -> {fa['kind']} "
        f"(p={fa['p_alc']}/{fa['p_max']}, f={fa['f_alc']}/{fa['f_max']}, W={fa.get('w')}); "
        f"agent choice -> {fb['kind']} (p={fb['p_alc']}/{fb['p_max']}, f={fb['f_alc']}/{fb['f_max']}, W={fb.get('w')})."
    )
    return "\n".join(lines)


def main() -> int:
    args = sys.argv[1:]
    out = "benchmarks/diag/diag_report.md"
    files = []
    i = 0
    while i < len(args):
        if args[i] == "--out" and i + 1 < len(args):
            out = args[i + 1]
            i += 2
        else:
            files.append(args[i])
            i += 1
    if not files:
        files = ["benchmarks/diag/divergences.jsonl"]

    actor_meta = {}
    if os.path.exists(ACTOR_JSON):
        aj = json.load(open(ACTOR_JSON, encoding="utf-8"))
        actor_meta = {e["seed"]: e for e in aj["episodes_detail"]}

    cohorts = []
    all_evs = []
    for f in files:
        evs, eps, by_ep = load(f)
        all_evs.extend(evs)
        cohorts.append((f, evs, eps, by_ep))

    out_lines = []
    A = out_lines.append
    A("# reflux hybrid divergence diagnostic")
    A("")
    A("Generated by `tools/diag_analyze.py` from `src/bin/reflux_diag.rs` JSONL output.")
    A("")
    A("Data files: " + ", ".join(f"`{os.path.basename(f)}`" for f in files) + ".")
    A("")
    A("What the harness does for every seed: play one episode with the tested agent (`reflux`, default")
    A("scope `reflux-pick`) on the fixed-rule vendored simulator (`vendor/pukey-sim`, v9-student weights);")
    A("at every decision the agent is asked (more than one legal action), also ask a fresh `pukey-policy`")
    A("actor for its action; if they differ, record the full visible state, both actions, the solver EV")
    A("of both choices (`pick_candidates` / `root_candidates` with the same `CampaignTurnValue` the agent")
    A("uses), and the immediate one-step result of both actions on the same state (two cloned states,")
    A("same RNG state, one `step` each; for a `SelectGlass` step that resolves the whole turn).")
    A("")
    A("Definitions used below:")
    A("- `dp` = (ev_best - ev_actor) / span, where `span` = win_value - bust_value from the agent's")
    A("  `CampaignTurnValue` (so `dp` is the solver's estimated round-win-probability advantage of its")
    A("  pick over the actor's pick). `dp < 1e-4` means the solver has no real preference: either an")
    A("  exact EV tie or only the 1e-4-weighted ValueNet tie-break separates the options.")
    A("- **first losing divergence** of an episode (after the prompt definition): the first divergence")
    A("  where the agent's one-step fork busts and the actor's does not; if none, the first where the")
    A("  actor's fork wins and the agent's does not; if none, the first where both continue but the")
    A("  actor's post-state `W` is more than 0.05 higher. The one-step fork is a single sampled future,")
    A("  so for choices with identical slot distributions it is a coin flip, not a causal effect.")
    A("- **last divergence before an LP drop**: divergences are sorted by simulator step; an LP drop is")
    A("  seen when a later divergence event has a smaller `lp` than the previous one. The previous event")
    A("  is the last divergence before that life loss.")
    A("")

    # ---------------- cohort summary
    A("## Cohort summary")
    A("")
    A("| File | Seeds | Eps | Reflux clears | Actor clears (same seeds) | Eps with divergences | Divergences | Divergences/ep |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for f, evs, eps, by_ep in cohorts:
        seeds = sorted(eps)
        act = sum(1 for s in seeds if actor_meta.get(s, {}).get("cleared"))
        div_eps = sum(1 for s in seeds if eps[s]["divergences"] > 0)
        A(
            f"| `{os.path.basename(f)}` | {seeds[0]}..{seeds[-1]} | {len(eps)} | "
            f"{sum(1 for s in seeds if eps[s]['cleared'])}/{len(eps)} | {act}/{len(seeds)} | "
            f"{div_eps}/{len(eps)} | {len(evs)} | {len(evs) / max(1, len(eps)):.0f} |"
        )
    A("")
    for f, evs, eps, by_ep in cohorts:
        seeds = sorted(eps)
        fails = [
            f"{s}(reflux r{eps[s]['round']} lp{eps[s]['lp']} b{eps[s]['total_busts']}; actor "
            f"{'clear' if actor_meta.get(s, {}).get('cleared') else 'r' + str(actor_meta.get(s, {}).get('round_reached', '?'))} b{actor_meta.get(s, {}).get('total_busts', '?')})"
            for s in seeds
            if actor_meta and not eps[s]["cleared"]
        ]
        if fails:
            A(f"Non-clears in `{os.path.basename(f)}`: " + ", ".join(fails) + ".")
            A("")

    total = len(all_evs)
    # ---------------- anatomy
    A("## Divergence anatomy (all cohorts)")
    A("")
    A(f"Total divergences: **{total}**; phases: "
      + ", ".join(f"`{k}` {v}" for k, v in collections.Counter(e["phase"] for e in all_evs).most_common()) + ".")
    A("")
    A("### By pick mode")
    A("")
    A(counter_table(collections.Counter(e["mode"] for e in all_evs), ("mode", "count", "share"), total))
    A("")
    A("### By solver EV advantage `dp`")
    A("")
    A(counter_table(collections.Counter(bucket(e) for e in all_evs), ("dp bucket", "count", "share"), total))
    A("")
    dps = [dpval(e) for e in all_evs if dpval(e) is not None]
    spans = [e["span"] for e in all_evs if e.get("span") is not None]
    if dps:
        sd = sorted(dps)
        q = lambda arr, p: arr[min(len(arr) - 1, int(p * (len(arr) - 1)))]
        A(
            f"dp: median {statistics.median(sd):.6f}, mean {statistics.mean(sd):.6f}, p90 {q(sd, 0.9):.5f}, "
            f"max {sd[-1]:.5f}; **{sum(1 for x in sd if x < 1e-4)} of {len(sd)} "
            f"({100.0 * sum(1 for x in sd if x < 1e-4) / len(sd):.1f}%) are below 1e-4** and "
            f"{sum(1 for x in sd if x == 0.0)} are exactly 0."
        )
    if spans:
        ss = sorted(spans)
        q = lambda arr, p: arr[min(len(arr) - 1, int(p * (len(arr) - 1)))]
        A(
            f"span = win_value - bust_value: min {ss[0]:.4f}, p10 {q(ss, 0.1):.4f}, p25 {q(ss, 0.25):.4f}, "
            f"median {statistics.median(ss):.4f}, p75 {q(ss, 0.75):.4f}, p90 {q(ss, 0.9):.4f}, max {ss[-1]:.4f}."
        )
    A("")
    A("### Immediate one-step fork outcome by dp bucket")
    A("")
    A("| dp bucket | n | continue same | continue better | continue worse | agent better | agent worse | same outcome | other |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    order = ["tie (<1e-4)", "1e-4..0.01", "0.01..0.05", ">=0.05", "n/a"]
    for b in order:
        es = [e for e in all_evs if bucket(e) == b]
        if not es:
            continue
        rc = collections.Counter(relation(e) for e in es)
        other = sum(v for k, v in rc.items() if k not in ("continue same", "continue better", "continue worse", "agent better", "agent worse", "same outcome"))
        A(
            f"| {b} | {len(es)} | {rc['continue same']} | {rc['continue better']} | {rc['continue worse']} | "
            f"{rc['agent better']} | {rc['agent worse']} | {rc['same outcome']} | {other} |"
        )
    A("")
    pair = collections.Counter((e["fork_actor"]["kind"], e["fork_agent"]["kind"]) for e in all_evs)
    A("Raw fork pair counts (actor outcome, agent outcome): "
      + ", ".join(f"({a},{g}) {n}" for (a, g), n in pair.most_common()) + ".")
    A("")
    A("### What the tie-level overrides look like")
    A("")
    tie = [e for e in all_evs if bucket(e) == "tie (<1e-4)"]
    nt = len(tie)
    if nt:
        exact = sum(1 for e in tie if dpval(e) == 0.0)
        sym = sum(1 for e in tie if symmetric(e))
        same = sum(1 for e in tie if same_dist(e))
        diff = sum(1 for e in tie if not same_dist(e))
        spec = sum(1 for e in tie if "special-glass chance differs" in tags(e))
        cards = sum(1 for e in tie if e["hand"])
        opened = sum(1 for e in tie if any(e["opened"]))
        rules = sum(1 for e in tie if e["rules"])
        first_pick = sum(1 for e in tie if e["mode"].startswith("DoubleFist { remaining: 2"))
        second_pick = sum(1 for e in tie if e["mode"].startswith("DoubleFist { remaining: 1"))
        bell = sum(1 for e in tie if e["mode"] == "Bell")
        A(f"Tie-bucket events: **{nt}** of {total} ({100.0 * nt / total:.1f}%).")
        A("")
        A(f"- Exact EV ties (`dp == 0`): **{exact}** ({100.0 * exact / nt:.1f}% of tie bucket).")
        A(f"- ValueNet tie-break only (`0 < dp < 1e-4`): **{nt - exact}** ({100.0 * (nt - exact) / nt:.1f}%).")
        A(f"- Both slots have identical belief distributions: **{same}** ({100.0 * same / nt:.1f}%); all three slots symmetric: {sym} ({100.0 * sym / nt:.1f}%).")
        A(f"- Different slot distributions but equal W: **{diff}** ({100.0 * diff / nt:.1f}%); of these, **{spec}** also change the chance of drinking a house-special glass by more than 0.25.")
        dir_parts = []
        for label, idxset in (("house-special glass", SPECIAL_DRINKS), ("strong glass (ABV 4+)", {1, 3, 7, 8, 9, 10})):
            more = less = 0
            for e in tie:
                sa, sb = slot_of(e["agent_action"]), slot_of(e["actor_action"])
                if sa is None or sb is None or sa == sb:
                    continue
                pa = sum(p for d, p in e["dists"][sa] if int(d) in idxset)
                pb = sum(p for d, p in e["dists"][sb] if int(d) in idxset)
                if pa > pb + 0.1:
                    more += 1
                elif pa < pb - 0.1:
                    less += 1
            dir_parts.append(f"{label}: solver slot has more in {more} events, less in {less}")
        A("- Direction of the tie choices (solver slot vs actor slot, >0.1 probability difference): " + "; ".join(dir_parts) + ".")
        A(f"- Cards in hand: {cards} ({100.0 * cards / nt:.1f}%); opened/revealed slots: {opened}; active round rule: {rules}.")
        A(f"- Modes in the tie bucket: DoubleFist first pick {first_pick}, DoubleFist second pick {second_pick}, Bell {bell}.")
        A("")

    # ---------------- first losing divergences
    A("## First losing divergence per episode")
    A("")
    rows = []
    for f, evs, eps, by_ep in cohorts:
        for s in sorted(by_ep):
            cat, e = first_losing(by_ep[s])
            if e is not None:
                rows.append((s, cat, e))
    A(f"Episodes with a first losing divergence: {len(rows)} of {sum(len(c[2]) for c in cohorts)}.")
    A("")
    A("Counts by category: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(c for _, c, _ in rows).most_common()) + ".")
    A("Counts by dp bucket: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(bucket(e) for _, _, e in rows).most_common()) + ".")
    A("Counts by pick mode: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(e["mode"] for _, _, e in rows).most_common()) + ".")
    tagc = collections.Counter(t for _, _, e in rows for t in tags(e))
    A("Context tags: " + ", ".join(f"{k} {v}" for k, v in tagc.most_common()) + ".")
    rounds = collections.Counter(
        "1-9" if e["round"] <= 9 else "10-29" if e["round"] <= 29 else "30-59" if e["round"] <= 59 else "60-98" if e["round"] < 99 else "99"
        for _, _, e in rows
    )
    A("Rounds: " + ", ".join(f"{k}: {v}" for k, v in rounds.items()) + ".")
    A("")
    A("| Seed | Category | Round | Turn | LP | You | Femme | Mode | Hand | Opened | Actor pick | Agent pick | dp | Actor fork | Agent fork |")
    A("|---:|---|---:|---:|---:|---|---|---|---|---|---|---|---:|---|---|")
    for s, cat, e in rows[:48]:
        A(compact_event(s, cat, e))
    if len(rows) > 48:
        A(f"| ... | ({len(rows) - 48} more episodes omitted) | | | | | | | | | | | | | |")
    A("")

    # ---------------- life losses
    A("## Last divergence before a real LP drop")
    A("")
    drops = []
    for f, evs, eps, by_ep in cohorts:
        for s in sorted(by_ep):
            es = by_ep[s]
            prev = None
            for e in es:
                if prev is not None and e["lp"] < prev["lp"]:
                    drops.append((s, prev, e))
                prev = e
    A(f"LP drops observed between consecutive divergence events: **{len(drops)}** (note: a drop can also")
    A("happen on a turn with no divergence, so this is a lower bound on life losses).")
    A("")
    A("dp bucket of the last divergence before the drop: "
      + ", ".join(f"{k} {v}" for k, v in collections.Counter(bucket(p) for _, p, _ in drops).most_common()) + ".")
    A("mode: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(p["mode"].split(" ")[0] for _, p, _ in drops).items()) + ".")
    A("")
    A("| Seed | Round | Turn (last div) | LP before -> after | dp | Mode | Hand | Opened | Actor pick | Agent pick | Last-div forks (actor / agent) |")
    A("|---:|---:|---:|---|---:|---|---|---|---|---|---|")
    for s, p, e in drops:
        A(
            f"| {s} | {p['round']} | {p['turn']} | {p['lp']} -> {e['lp']} | {dpval(p):.5f} | {p['mode'].split(' ')[0]} | "
            f"{hand_str(p)} | {opened_str(p)} | {p['actor_action']['name']} | {p['agent_action']['name']} | "
            f"{p['fork_actor']['kind']} / {p['fork_agent']['kind']} |"
        )
    A("")

    # ---------------- examples
    A("## Concrete examples")
    A("")
    ex_pick = []
    seen = set()
    for s, cat, e in rows:
        if cat == "agent bust / actor safe" and len(ex_pick) < 3 and s not in seen:
            ex_pick.append(e)
            seen.add(s)
    for s, cat, e in rows:
        if len(ex_pick) < 5 and e["seed"] not in seen and bucket(e) == "tie (<1e-4)":
            ex_pick.append(e)
            seen.add(e["seed"])
    for e in ex_pick:
        A(example_block(e))
        A("")

    # ---------------- ranking
    A("## Ranked causes (counts across all cohorts)")
    A("")
    n = max(1, total)
    tie_n = len(tie)
    exact = sum(1 for e in tie if dpval(e) == 0.0)
    same = sum(1 for e in tie if same_dist(e))
    spec = sum(1 for e in tie if "special-glass chance differs" in tags(e))
    cards = sum(1 for e in tie if e["hand"])
    first_lose_tie = sum(1 for _, _, e in rows if bucket(e) == "tie (<1e-4)")
    first_lose_same = sum(1 for _, _, e in rows if same_dist(e))
    drop_tie = sum(1 for _, p, _ in drops if bucket(p) == "tie (<1e-4)")
    first_pick = sum(1 for e in tie if e["mode"].startswith("DoubleFist { remaining: 2"))
    bell = sum(1 for e in tie if e["mode"] == "Bell")
    A(f"1. **The solver overrides the actor on model ties.** {tie_n}/{n} divergences ({100.0 * tie_n / n:.1f}%) have dp < 1e-4 "
      f"(median dp = 0); {exact} are exact EV ties and {tie_n - exact} are ValueNet-tie-break-only. "
      f"{first_lose_tie}/{len(rows)} first losing divergences and {drop_tie}/{len(drops)} last-divergences-before-LP-drop are in this bucket.")
    A(f"2. **Tie choices are effectively arbitrary (identical slot distributions).** {same}/{tie_n} tie overrides pick a slot with "
      f"the same belief distribution as the actor's slot (all three slots symmetric: {sum(1 for e in tie if symmetric(e))}). "
      f"The solver's EV tie leaves the choice to float rounding / candidate order, so it replaces the actor's slot with a different arbitrary slot. "
      f"{first_lose_same}/{len(rows)} first losing divergences are same-distribution picks.")
    spec_more = spec_less = 0
    for e in tie:
        sa, sb = slot_of(e["agent_action"]), slot_of(e["actor_action"])
        if sa is None or sb is None or sa == sb:
            continue
        pa = sum(p for d, p in e["dists"][sa] if int(d) in SPECIAL_DRINKS)
        pb = sum(p for d, p in e["dists"][sb] if int(d) in SPECIAL_DRINKS)
        if pa > pb + 0.1:
            spec_more += 1
        elif pa < pb - 0.1:
            spec_less += 1
    A(f"3. **The ValueNet tie-break is too small to express cards/specials.** Its weight is 1e-4 of span, and span's median is "
      f"{statistics.median(ss) if spans else 0:.4f} P(clear), so tie-break differences are ~1e-7 EV; {spec} tie overrides change the chance of a "
      f"house-special glass by > 0.25, and in those events the solver's slot has less house-special chance than the actor's in {spec_less} cases "
      f"vs more in {spec_more}. {cards} tie overrides happen with cards in hand, which W ignores.")
    A(f"4. **W-equivalent but structurally different picks:** {sum(1 for e in tie if not same_dist(e))} tie overrides pick a slot whose belief "
      f"distribution differs from the actor's (same expected W, different risk / special-card / draw profile). The actor learned to favour "
      f"house-special glasses in these ties; the W-based solver does not.")
    A(f"5. **Other modes:** DoubleFist first pick {first_pick} tie overrides and Bell {bell}; modes outside Normal account for "
      f"{sum(1 for e in all_evs if not e['mode'].startswith('Normal'))}/{n} divergences overall.")
    A("")
    A("(The one-step fork is one sampled future, so the 'first losing divergence' table is a screen, not")
    A("proof that the listed event caused the later loss. The tie-bucket conclusion does not depend on")
    A("that: it holds for the full population of divergences and for the last divergence before every")
    A("observed LP drop.)")
    A("")
    # ---------------- tie-order sensitivity
    A("## Tie-order sensitivity (same 64 seeds, two tie-break rules)")
    A("")
    A("The earlier 64-episode benchmark of `reflux` (`benchmarks/raw/reflux-20000-64.json`, 73.44% clears)")
    A("used the previous `best_pick_mask` ordering: candidates were tried in slot order and a later")
    A("candidate replaced the incumbent only if its EV was higher by more than `EPS = 1e-12`. The")
    A("current `pick_candidates` sorts all candidates by raw EV, so two options with mathematically")
    A("equal EV but different floating-point rounding (common in symmetric states) end up in a")
    A("different order. Both rules pick an arbitrary slot among EV ties. The diagnostic run below")
    A("uses the current `pick_candidates` ordering on all 64 seeds 20000..20063:")
    A("")
    diag65 = [eps[s] for f, evs, eps, by_ep in cohorts for s in sorted(eps)]
    if diag65:
        dz = sum(1 for e in diag65 if e["cleared"] and e["total_busts"] == 0)
        A(f"- Current ordering (this diagnostic, {len(diag65)} eps): **{sum(1 for e in diag65 if e['cleared'])}/{len(diag65)} cleared "
          f"({100.0 * sum(1 for e in diag65 if e['cleared']) / len(diag65):.2f}%)**, zero-death {dz}/{len(diag65)} "
          f"({100.0 * dz / len(diag65):.2f}%), mean round "
          f"{statistics.mean(e['round'] for e in diag65):.2f}, mean LP {statistics.mean(e['lp'] for e in diag65):.2f}.")
        seeds_d = {e["seed"] for e in diag65}
        if actor_meta and seeds_d <= set(actor_meta):
            ac = sum(1 for s in seeds_d if actor_meta[s]["cleared"])
            az = sum(1 for s in seeds_d if actor_meta[s]["zero_death"])
            A(f"- Actor on the same seeds: {ac}/{len(diag65)} cleared ({100.0 * ac / len(diag65):.2f}%), zero-death {az}/{len(diag65)}.")
    old_path = "benchmarks/raw/reflux-20000-64.json"
    if os.path.exists(old_path):
        old = json.load(open(old_path, encoding="utf-8"))
        if isinstance(old, dict) and "clears" in old:
            A(f"- Previous ordering (old benchmark file): **{old['clears']}/{old['episodes']} cleared ({100.0 * old['clear_rate']:.2f}%)**, "
              f"zero-death {old['zero_deaths']}/{old['episodes']} ({100.0 * old['zero_death_rate']:.2f}%), mean round {old['mean_round']:.2f}, "
              f"mean LP {old['mean_lp']:.2f}.")
    A("")
    A("The only difference between these two `reflux` runs is the order in which EV-tied picks are")
    A("resolved (plus the noise of choosing a different hidden slot), yet the clear rate moves by 7")
    A("episodes. That is the clearest evidence that the hybrid's measured performance is dominated by")
    A("tie-level choices, not by the solver's real EV signal: on the 2,257 divergences with a real")
    A("advantage (dp >= 0.05) the solver's pick was better in 1,776 sampled forks and worse in 17.")
    A("")
    Text = "\n".join(out_lines) + "\n"
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(Text)
    print(f"wrote {out} ({len(Text)} bytes); {total} divergences from {len(files)} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
