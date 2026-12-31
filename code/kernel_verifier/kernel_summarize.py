#!/usr/bin/env python3
"""Summarise the JSON files written by kernel_experiment.py.

    python kernel_summarize.py results/kernel_*.json
Prints one block per file: per budget the exact verdict counts, the root
certificates, and the solver times of branch-and-bound and of enumeration.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np


def stats(v):
    return (f"mean {np.mean(v):8.3f} med {np.median(v):8.3f} max {np.max(v):8.2f}" if len(v) else "-")


def main():
    for path in sys.argv[1:]:
        d = json.load(open(path))
        rows, m, cfg = d["rows"], d["model"], d["config"]
        n = len(rows)
        print(f"== {os.path.basename(path)}  T={m['T']} beta={m['beta']} layers={m['layers']} "
              f"acc={m['split_acc'] * 100:.2f}% inputs={n} limit={cfg['limit']}s")
        deltas = sorted(int(k) for k in rows[0]["root_coupled"])
        for dl in deltas:
            k = str(dl)
            line = [f"  d={dl}"]
            adm = np.median([float(r["admissible"][k]) for r in rows])
            live = np.median([float(r["live"][k]["inputs"]) for r in rows])
            line.append(f"|eps| {adm:.1e} live {live:.1e}")
            line.append(f"rootC {sum(r['root_coupled'][k] for r in rows):2d} rootU {sum(r['root_uncoupled'][k] for r in rows):2d}")
            for name in ("bnb", "enum"):
                have = [r[name][k] for r in rows if k in r[name]]
                if not have:
                    continue
                R = sum(x["verdict"] == "robust" for x in have)
                NR = sum(x["verdict"] == "not_robust" for x in have)
                UN = len(have) - R - NR
                # solver time over runs that were actually executed and finished
                t = [x["time_s"] for x in have if x["verdict"] in ("robust", "not_robust") and not x.get("inherited")]
                tr = [x["time_s"] for x in have if x["verdict"] == "robust"]
                line.append(f"{name}[{len(have)}] R/NR/unres {R}/{NR}/{UN} t(all) {stats(t)} t(R) {stats(tr)}")
                if name == "bnb":
                    rc = sum(bool(x.get("root_certified")) for x in have if x["verdict"] == "robust")
                    line.append(f"rootcert-of-R {rc}/{R}")
            print(" | ".join(line))
        mm = [r["enum"][k]["min_margin"] for r in rows for k in r["enum"]
              if r["enum"][k].get("min_margin") not in (None, float("inf")) and r["enum"][k]["verdict"] == "robust"]
        if mm:
            print(f"  min |V - theta| over enumerated robust runs: {min(mm):.3e}; rounding slack eps = {m['eps']}")


if __name__ == "__main__":
    main()
