#!/usr/bin/env python3
"""Compare the three decision rules on the 15 main networks (14 MNIST/N-MNIST networks and DVS Gesture).

  potential  a tie goes to the tied output with the largest potential one step before the spike, no prediction if
             that potential ties too (potential_rule.py).  Main rule of the paper; runs in results/kernel_<net>.json.
  strict     the unique earliest output; a tie at the earliest time gives no prediction (an error, and under a
             perturbation a change).  Runs in results/strict_rule/kernel_<net>.json.
  index      a tie goes to the lowest index.  Earlier rule; runs in results/index_rule/kernel_<net>.json.

The three runs use the same 50 held-out inputs per network (correct, unique earliest output), the same budgets and
the same 100 s limit.  Reported per rule: clean test accuracy (ties are errors under the strict rule), root
certificates of the coupled bound, branch-and-bound verdicts at Delta = 1..4, median time of the runs that were
not inherited, and agreement with exhaustive enumeration.  For the potential and the strict rule every not-robust
verdict at Delta = 1..3 on the 14 MNIST/N-MNIST networks is replayed in exact arithmetic and classified as 'earlier'
(a competitor fires strictly before the prediction) or 'tie' (one fires at the same time and none earlier).  Also:
how the verdicts of the rules relate on the same (input, budget), and the robust share at Delta = 3 by class.

    python tie_rules.py            -> results/tie_rules.json
"""
from __future__ import annotations

import json
import os
import statistics

from exp_common import MAIN14, RESULTS, load_net_and_inputs
from ties import exact_times

NETS = MAIN14 + ["dvsg_W125K8C10_h1000"]
DIRS = {"potential": RESULTS, "strict": os.path.join(RESULTS, "strict_rule"), "index": os.path.join(RESULTS, "index_rule")}
V = {"robust": "R", "not_robust": "NR", "timeout": "U", "skipped": "U"}


def load(rule, key):
    return json.load(open(os.path.join(DIRS[rule], f"kernel_{key}.json")))


def per_rule(d):
    rows = d["rows"]
    out = {"acc": d["model"]["split_acc"], "t_live": d["model"]["t_live"], "n": len(rows), "root": {}, "bnb": {},
           "median_s": {}, "enum_agree": 0, "enum_disagree": 0, "exact_flips": 0}
    for dl in range(1, 5):
        k = str(dl)
        out["root"][k] = sum(bool(r.get("root_coupled", {}).get(k)) for r in rows)
        c = {"R": 0, "NR": 0, "U": 0}
        ts = []
        for r in rows:
            b = r["bnb"].get(k)
            if b is None:
                continue
            c[V.get(b["verdict"], "U")] += 1
            if b.get("time_s") is not None and not b.get("inherited") and b["verdict"] != "skipped":
                ts.append(b["time_s"])
            out["exact_flips"] += b.get("exact_flips", 0) or 0
        out["bnb"][k] = c
        out["median_s"][k] = statistics.median(ts) if ts else None
    for r in rows:
        for k, e in r.get("enum", {}).items():
            b = r["bnb"].get(k)
            if b and V.get(e["verdict"]) in ("R", "NR") and V.get(b["verdict"]) in ("R", "NR"):
                if V[e["verdict"]] == V[b["verdict"]]:
                    out["enum_agree"] += 1
                else:
                    out["enum_disagree"] += 1
    return out


def witness_kinds(key, d):
    """Counterexamples at Delta = 1..3 replayed exactly: 'earlier' or 'tie'."""
    net, x = load_net_and_inputs(d["config"])
    kinds = {str(dl): {"earlier": 0, "tie": 0, "other": 0} for dl in range(1, 4)}
    for r in d["rows"]:
        s, y = x[r["idx"]], int(r["pred"])
        wit = None
        for dl in range(1, 4):
            b = r["bnb"].get(str(dl))
            if b is None or b["verdict"] != "not_robust":
                continue
            if b.get("witness"):
                wit = b["witness"]
            adv = s.copy()
            for p, dd in wit:
                adv[p] += dd
            t = exact_times(net, adv)
            ty = t[y]
            if any(v < ty for n, v in enumerate(t) if n != y):
                kinds[str(dl)]["earlier"] += 1
            elif any(v == ty for n, v in enumerate(t) if n != y):
                kinds[str(dl)]["tie"] += 1
            else:
                kinds[str(dl)]["other"] += 1
    return kinds


def relate(ds):
    """Verdict of each rule on the same (input, budget): counts of (a, b) verdict pairs for rule pairs."""
    out = {}
    for a, b in (("strict", "potential"), ("strict", "index"), ("potential", "strict"), ("potential", "index")):
        c = {}
        rb = {r["idx"]: r for r in ds[b]["rows"]}
        for r in ds[a]["rows"]:
            for dl in map(str, range(1, 5)):
                va, vb = r["bnb"].get(dl), rb[r["idx"]]["bnb"].get(dl)
                if va is None or vb is None:
                    continue
                k = V.get(va["verdict"], "U") + ">" + V.get(vb["verdict"], "U")
                c[k] = c.get(k, 0) + 1
        out[a + ">" + b] = c
    return out


def by_class(d, dl="3"):
    """Robust share at budget dl for class 0, classes 1..8, class 9 (inputs of that predicted class)."""
    g = {"0": [0, 0], "1-8": [0, 0], "9": [0, 0]}
    for r in d["rows"]:
        y = int(r["pred"]); k = "0" if y == 0 else ("9" if y == 9 else "1-8")
        b = r["bnb"].get(dl)
        g[k][1] += 1
        g[k][0] += int(b is not None and b["verdict"] == "robust")
    return g


def main():
    res = {"note": __doc__, "nets": {}, "total": {}}
    rel_tot = {}
    for key in NETS:
        ds = {rule: load(rule, key) for rule in DIRS}
        ids = [sorted(r["idx"] for r in ds[rule]["rows"]) for rule in DIRS]
        assert ids[0] == ids[1] == ids[2], key
        assert ds["strict"]["config"].get("tie") == "strict" and ds["potential"]["config"].get("tie") == "potential"
        assert ds["index"]["config"].get("tie", "index") == "index"
        e = {rule: per_rule(d) for rule, d in ds.items()}
        if key in MAIN14:
            for rule in ("potential", "strict"):
                e[rule]["witness_kinds"] = witness_kinds(key, ds[rule])
                e[rule]["by_class_d3"] = by_class(ds[rule])
            e["index"]["by_class_d3"] = by_class(ds["index"])
        rel = relate(ds)
        e["relate"] = rel
        for pk, c in rel.items():
            t = rel_tot.setdefault(pk, {})
            for k, v in c.items():
                t[k] = t.get(k, 0) + v
        res["nets"][key] = e
        print(key, {rule: (round(100 * v["acc"], 2), v["bnb"]["4"]) for rule, v in e.items() if rule in DIRS},
              e["potential"].get("witness_kinds"), flush=True)
    for rule in DIRS:
        es = [res["nets"][k][rule] for k in NETS]
        t = {"mean_acc": statistics.mean(v["acc"] for v in es), "n": sum(v["n"] for v in es),
             "root": {k: sum(v["root"][k] for v in es) for k in map(str, range(1, 5))},
             "bnb": {k: {c: sum(v["bnb"][k][c] for v in es) for c in ("R", "NR", "U")} for k in map(str, range(1, 5))},
             "enum_agree": sum(v["enum_agree"] for v in es), "enum_disagree": sum(v["enum_disagree"] for v in es),
             "exact_flips": sum(v["exact_flips"] for v in es)}
        ts = {}
        for dl in map(str, range(1, 5)):
            allt = []
            for k in NETS:
                d = load(rule, k)
                allt += [r["bnb"][dl]["time_s"] for r in d["rows"] if dl in r["bnb"] and r["bnb"][dl].get("time_s")
                         is not None and not r["bnb"][dl].get("inherited") and r["bnb"][dl]["verdict"] != "skipped"]
            ts[dl] = statistics.median(allt) if allt else None
        t["median_s"] = ts
        if rule in ("potential", "strict"):
            t["witness_kinds"] = {dl: {c: sum(res["nets"][k][rule]["witness_kinds"][dl][c] for k in MAIN14)
                                       for c in ("earlier", "tie", "other")} for dl in map(str, range(1, 4))}
        t["by_class_d3"] = {g: [sum(res["nets"][k][rule]["by_class_d3"][g][i] for k in MAIN14) for i in (0, 1)]
                            for g in ("0", "1-8", "9")}
        res["total"][rule] = t
        print(rule, json.dumps(t), flush=True)
    res["total"]["relate"] = rel_tot
    print("relate", json.dumps(rel_tot), flush=True)
    json.dump(res, open(os.path.join(RESULTS, "tie_rules.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
