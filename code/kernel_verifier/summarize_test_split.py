#!/usr/bin/env python3
"""Aggregate the held-out test-split study into the numbers used in the paper.

Reads results/exact_enum_test50_*.json, results/test_split_bnb_*.json and
results/root_cert_test50_*.json and prints, per hidden width:
  * exact verdicts and adversarial incidence with a 95% Wilson interval,
  * agreement between the BnB verifier and exact enumeration,
  * solver-time statistics of BnB + KIB, unbounded BnB and enumeration,
  * root-certification counts of the coupled and uncoupled bounds.
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def stats(v):
    return f"mean {st.mean(v):.2f} / median {st.median(v):.2f} / max {max(v):.1f} (n={len(v)})" if v else "-"


def main():
    for h in (200, 500):
        en = RES / f"exact_enum_test50_784_{h}_10.json"
        bn = RES / f"test_split_bnb_h{h}.json"
        rc = RES / f"root_cert_test50_h{h}.json"
        if not en.exists():
            continue
        E = {r["idx"]: r for r in json.load(open(en))["rows"]}
        print(f"\n===== n_h = {h}: {len(E)} test samples =====")
        exact = {}
        for d in (1, 2):
            v = {i: r[f"d{d}"]["verdict"] for i, r in E.items()}
            exact[d] = v
            nr = sum(x == "not_robust" for x in v.values()); n = len(v)
            lo, hi = wilson(nr, n)
            t_all = [r[f"d{d}"]["time_s"] for r in E.values()]
            t_rob = [r[f"d{d}"]["time_s"] for r in E.values() if r[f"d{d}"]["verdict"] == "robust"]
            print(f" Delta={d}: exact R/NR = {n - nr}/{nr}; incidence {100 * nr / n:.0f}% (95% Wilson {lo:.1f}-{hi:.1f}%)"
                  f" | enumeration time all: {stats(t_all)}; robust only: {stats(t_rob)}")
        print(" min threshold margin over all enumerated inputs: %.2e" % min(r[f"d{d}"]["min_margin"] for r in E.values() for d in (1, 2)))
        if bn.exists():
            B = json.load(open(bn))["results"]
            for d in (1, 2):
                rows = [r for r in B if r["method"] == "bcibp" and r["delta"] == d]
                if not rows:
                    continue
                done = [r for r in rows if r["verdict"] in ("robust", "not_robust")]
                mism = [r["index"] for r in done if exact[d].get(r["index"]) != r["verdict"]]
                other = sorted({r["verdict"] for r in rows} - {"robust", "not_robust"})
                rootp = sum(1 for r in done if r["verdict"] == "robust" and r["ibp_calls"] is not None and r["ibp_calls"] == r["ibp_prunes"] and r["ibp_calls"] <= d + 1)
                print(f" BnB+KIB Delta={d}: {len(done)}/{len(rows)} completed {other or ''}; disagreements with exact: {mism}; "
                      f"solver {stats([r['solver_time_s'] for r in done])}; R only: {stats([r['solver_time_s'] for r in done if r['verdict'] == 'robust'])}; "
                      f"decided by root proofs only: {rootp}")
                slow = sorted(((r["solver_time_s"], r["index"], r["verdict"]) for r in done), reverse=True)[:4]
                print("   slowest:", [(round(t, 1), i, v[0]) for t, i, v in slow])
            nb = [r for r in B if r["method"] == "nobound"]
            if nb:
                done = [r for r in nb if r["verdict"] in ("robust", "not_robust")]
                ids = [r["index"] for r in nb]
                bc = [r for r in B if r["method"] == "bcibp" and r["delta"] == nb[0]["delta"] and r["index"] in ids]
                en_t = [E[i][f"d{nb[0]['delta']}"]["time_s"] for i in ids if i in E]
                print(f" first-{len(nb)} subset, Delta={nb[0]['delta']}: unbounded BnB {len(done)}/{len(nb)} completed, solver {stats([r['solver_time_s'] for r in done])}"
                      f" | KIB on same: {stats([r['solver_time_s'] for r in bc if r['solver_time_s'] is not None])} | enumeration on same: {stats(en_t)}")
                print("   unbounded mismatches:", [r["index"] for r in done if exact[nb[0]["delta"]].get(r["index"]) != r["verdict"]])
        if rc.exists():
            Rr = json.load(open(rc))["rows"]
            md = json.load(open(rc))["config"]["max_delta"]
            for name in ("coupled", "uncoupled"):
                counts = [sum(r[f"{name}_d{d}"]["certified"] for r in Rr) for d in range(1, md + 1)]
                # time of the samples that were still alive (certified at Delta - 1) when Delta was tried
                times = []
                for d in range(1, md + 1):
                    v = [r[f"{name}_d{d}"]["time_s"] for r in Rr if d == 1 or r[f"{name}_d{d - 1}"]["certified"]]
                    times.append(round(st.median(v), 3) if v else None)
                print(f" root certification ({name}), Delta=1..{md}:", counts, "| median time per attempted sample (s):", times)
            # soundness cross-check of root certificates against exact verdicts
            bad = [(r["idx"], d) for r in Rr for d in (1, 2) if r[f"coupled_d{d}"]["certified"] and exact[d].get(r["idx"]) != "robust"]
            rob = {d: sum(v == "robust" for v in exact[d].values()) for d in (1, 2)}
            print(" root certificates contradicting exact verdicts:", bad, "| robust by exact:", rob)
        dp = RES / f"test_split_bnb_h{h}_d345.json"
        if dp.exists():
            D = json.load(open(dp))["results"]
            for d in (3, 4, 5):
                rows = [r for r in D if r["delta"] == d]
                c = {k: sum(r["verdict"] == k for r in rows) for k in ("robust", "not_robust", "timeout", "error")}
                done = [r["solver_time_s"] for r in rows if r["verdict"] in ("robust", "not_robust") and r["solver_time_s"] is not None]
                print(f" budget pilot Delta={d} (10 samples, 120 s): R/NR/TO = {c['robust']}/{c['not_robust']}/{c['timeout']} err={c['error']}; completed median {st.median(done):.3f}s" if done else f" budget pilot Delta={d}: {c}")


if __name__ == "__main__":
    main()
