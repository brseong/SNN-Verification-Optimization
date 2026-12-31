#!/usr/bin/env python3
"""Hardware-independent search metrics from the stored held-out runs (results/kernel_<net>.json).

For every network and budget Delta in {2, 3} (Delta = 2: all 50 inputs, Delta = 3: the first 20 inputs, the
protocol of tab:times) this reports, per method,
  candidates   leaf forward evaluations (perturbed inputs simulated); the clean input counts as one
  nodes        search nodes (BnB and enumeration)
  bound_calls  evaluations of the coupled bound (BnB only)
on the runs that each method decided (inherited verdicts excluded).  For inputs on which enumeration timed out the
number of perturbed inputs it would have to simulate is the live admissible count (results 'live' field, computed
by kernel_experiment.count_live); this is exact for robust inputs and an upper bound for not-robust ones.
Counters are deterministic, so they do not depend on machine load.

    python search_counts.py            -> results/search_counts.json and a printed summary
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
NETS = ["legacy_h200", "legacy_h500", "if_T5_h200", "if_T5_h500", "if_T8_h200", "if_T8_h500",
        "lif09_T8_h200", "lif09_T8_h500", "lif05_T8_h200", "lif05_T8_h500",
        "nm_if_T5_h200", "nm_if_T8_h200", "nm_if_T8_h500", "nm_lif09_T8_h200", "dvsg_W125K8C10_h1000"]


def ran(x):
    return x is not None and x["verdict"] in ("robust", "not_robust") and not x.get("inherited")


def summ(v):
    v = [float(a) for a in v]
    return {"n": len(v), "median": float(np.median(v)) if v else None, "mean": float(np.mean(v)) if v else None}


def main():
    out = {"note": "counters copied from the stored runs; deterministic, independent of the (shared) machine",
           "nets": {}}
    for net in NETS:
        f = os.path.join(R, f"kernel_{net}.json")
        if not os.path.exists(f):
            continue
        rows = json.load(open(f))["rows"]
        per = {}
        for d, nin in (("2", 50), ("3", 20)):
            b_c, e_c, b_n, b_b, ratio, live_all, e_to_live, b_time, e_time = [], [], [], [], [], [], [], [], []
            for r in rows[:nin]:
                b, e = r["bnb"].get(d), r["enum"].get(d)
                live = int(r["live"][d]["inputs"])
                live_all.append(live)
                if ran(b):
                    b_c.append(b["candidates"]); b_n.append(b["nodes"]); b_b.append(b["bound_calls"])
                if ran(b) and ran(e):
                    e_c.append(e["candidates"])
                    ratio.append(e["candidates"] / max(1, b["candidates"]))
                    b_time.append(b["time_s"]); e_time.append(e["time_s"])
                    if b["verdict"] == "robust":
                        assert e["candidates"] == live, (net, d, r["idx"], e["candidates"], live)
                elif ran(b) and e is not None and e["verdict"] in ("timeout", "skipped"):
                    e_to_live.append(live)
            per[d] = {"inputs": nin,
                      "bnb_candidates": summ(b_c), "bnb_nodes": summ(b_n), "bnb_bound_calls": summ(b_b),
                      "enum_candidates_common": summ(e_c),
                      "candidate_ratio_enum_over_bnb_common": summ(ratio),
                      "live_admissible_all": summ(live_all),
                      "enum_unresolved": len(e_to_live), "live_admissible_where_enum_unresolved": summ(e_to_live),
                      "cpu_enum_throughput_cand_per_s": (float(np.sum(e_c) / np.sum(e_time)) if e_time else None),
                      "cpu_bnb_candidates_per_s": (float(np.sum([x for x in b_c]) / max(1e-9, np.sum(
                          [r["bnb"][d]["time_s"] for r in rows[:nin] if ran(r["bnb"].get(d))]))) if b_c else None)}
        out["nets"][net] = per
    json.dump(out, open(os.path.join(R, "search_counts.json"), "w"), indent=1)
    print(f"{'net':22s} D | BnB cand med/mean | enum cand med/mean (common) | ratio med/mean | enum unres, live med"
          f" | CPU enum cand/s")
    for net, per in out["nets"].items():
        for d, s in per.items():
            bc, ec, ra = s["bnb_candidates"], s["enum_candidates_common"], s["candidate_ratio_enum_over_bnb_common"]
            lu = s["live_admissible_where_enum_unresolved"]
            f = lambda x: "-" if x is None else (f"{x:.3g}")
            print(f"{net:22s} {d} | {f(bc['median'])}/{f(bc['mean'])} | {f(ec['median'])}/{f(ec['mean'])} | "
                  f"{f(ra['median'])}/{f(ra['mean'])} | {s['enum_unresolved']}, {f(lu['median'])} | "
                  f"{f(s['cpu_enum_throughput_cand_per_s'])}")


if __name__ == "__main__":
    main()
