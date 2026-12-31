#!/usr/bin/env python3
"""Merge the verified-robust-accuracy shards in results/vra/ into results/vra_summary.json.

Each network was verified on 500 test inputs drawn uniformly from those it classifies correctly
with a unique earliest output spike (indices in results/vra_meta.json), with a 30 s limit per budget.
Verified robust accuracy at budget Delta = (correct-unique fraction of the test set) x R/500; the upper
value also counts unresolved inputs, i.e. it is the fraction not refuted.
"""
import glob
import json
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
NETS = ["if_T5_h200", "stab2_if_T5_h200", "h2_if_T8", "stab2_h2_if_T8", "stabd0.25_h2_if_T8", "h3_if_T10", "stab2_h3_if_T10",
        "stabd0.02_h3_if_T10",
        "legacy_h200", "if_T5_h500", "lif09_T8_h200", "nm_if_T8_h200", "nm_lif09_T8_h200",
        "cert0.5_if_T5_h200", "cert0.5_h2_if_T8", "cert0.5_h3_if_T10"]

meta = {}
for f in sorted(glob.glob(os.path.join(R, "vra_meta*.json"))):  # depth networks, main networks, certified training
    meta.update(json.load(open(f)))
out = {}
for net in NETS:
    if net not in meta:
        continue
    rows = []
    fs = sorted(glob.glob(os.path.join(R, "vra", f"kernel_{net}__*.json")))
    for f in fs:
        rows += json.load(open(f))["rows"]
    if not rows:
        continue
    nc = meta[net]["n_correct_unique"] if isinstance(meta[net], dict) else meta[net]
    acc = nc / 10000
    res = {"n": len(rows), "shards": len(fs), "clean": acc, "D": {}}
    line = f"{net:18s} shards {len(fs)} n {len(rows)} clean {acc * 100:.2f}"
    for dl in range(1, 5):
        k = str(dl)
        vs = [r["bnb"][k] for r in rows if r["bnb"].get(k)]
        if not vs:
            continue
        Rr = sum(v["verdict"] == "robust" for v in vs)
        NR = sum(v["verdict"] == "not_robust" for v in vs)
        U = len(vs) - Rr - NR
        lo, hi = acc * Rr / len(rows), acc * (Rr + U) / len(rows)
        res["D"][k] = {"R": Rr, "NR": NR, "U": U, "vra": lo, "upper": hi}
        line += f" | D{dl} {lo * 100:5.1f} [{hi * 100:5.1f}] U{U}"
    out[net] = res
    print(line)
json.dump(out, open(os.path.join(R, "vra_summary.json"), "w"), indent=1)
