#!/usr/bin/env python3
"""Tables of the second certified-training scaling study: results/certscale2/*.json -> summary.{txt,json}."""
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "certscale2")
REPORT = [1, 2, 4, 8, 16, 32, 64]


def main():
    lines, summ = [], {"bound": {}, "groups": {}, "attack": {}, "attackval": {}, "mindelta": {}, "checks": {}}
    lines.append("== bound-only certified accuracy, full test split (% of all test inputs; potential tie rule; Delta = " + " ".join(map(str, REPORT)) + ")")
    groups = {}
    sc_n = sc_bad = np_n = np_bad = nets_sc = 0
    for f in sorted(glob.glob(os.path.join(OUT, "bound_*.json"))):
        r = json.load(open(f))
        c = {int(k): v for k, v in r["certified_acc"].items()}
        m = r.get("meta", {})
        summ["bound"][r["name"]] = {"n": r["n"], "clean": r["clean_acc"], "cert": {d: c[d] for d in REPORT if d in c},
                                    "epochs": m.get("epochs"), "selected_epoch": m.get("selected_epoch"), "train_time_s": m.get("train_time_s")}
        tag = f"ep={m.get('epochs')} sel={m.get('selected_epoch')}"
        if m.get("cert"):
            tag += f" cert={m['cert']} target={m['cert_delta']} train={m.get('train_time_s', 0) / 60:.0f}min"
        elif m.get("stab"):
            tag += f" stab={m['stab']}"
        lines.append(f"{r['name']:36s} n={r['n']:5d} clean {r['clean_acc'] * 100:6.2f} | " + " ".join(f"{c[d] * 100:5.1f}" for d in REPORT if d in c) + f" | {tag}")
        g = re.sub(r"_s\d+$", "", r["name"])
        groups.setdefault(g, []).append(r)
        if "stored_check" in r:
            nets_sc += 1
            sc_n += r["stored_check"]["compared"]
            sc_bad += r["stored_check"]["mismatch"]
        if "numpy_check" in r:
            np_n += r["numpy_check"]["compared"]
            np_bad += r["numpy_check"]["mismatch"]
    summ["checks"] = {"stored_root_coupled": {"networks": nets_sc, "compared": sc_n, "mismatch": sc_bad},
                      "numpy_root_certificate": {"compared": np_n, "mismatch": np_bad}}
    lines.append(f"sanity: stored root_coupled: {nets_sc} networks, {sc_n} verdicts, {sc_bad} mismatches; "
                 f"Net.root_certificate (NumPy): {np_n} verdicts, {np_bad} mismatches")
    lines.append("== seeds: mean (min-max) over seeds")
    for g, rs in sorted(groups.items()):
        if len(rs) < 2:
            continue
        cl = np.array([r["clean_acc"] for r in rs]) * 100
        row = f"{g:32s} seeds={len(rs)} clean {cl.mean():5.2f} ({cl.min():.2f}-{cl.max():.2f}) |"
        summ["groups"][g] = {"seeds": len(rs), "clean": [cl.mean(), cl.min(), cl.max()], "cert": {}}
        for d in REPORT:
            v = np.array([r["certified_acc"][str(d)] for r in rs]) * 100
            row += f" D{d}: {v.mean():4.1f} ({v.min():.1f}-{v.max():.1f})"
            summ["groups"][g]["cert"][d] = [v.mean(), v.min(), v.max()]
        lines.append(row)
    lines.append("== attack validation against stored complete-verifier verdicts (results/kernel_<name>.json): found / not-robust (input, Delta) pairs;"
                 " at each input's minimal not-robust Delta; false witnesses on robust pairs; old GPU beam on the same pairs")
    tot = np.zeros(6, dtype=int)
    for f in sorted(glob.glob(os.path.join(OUT, "attackval_*.json"))):
        r = json.load(open(f))
        summ["attackval"][r["name"]] = {k: v for k, v in r.items() if k != "pairs"}
        ob = r.get("old_beam_found_pairs")
        lines.append(f"{r['name']:32s} new {r['found_pairs']}/{r['not_robust_pairs']}  minimal {r['found_at_minimal_delta']}/{r['not_robust_inputs']}  "
                     f"false {r['false_witnesses_on_robust']}/{r['robust_pairs']}  old beam {ob}/{r['not_robust_pairs']} minimal {r.get('old_beam_found_at_minimal')}/{r['not_robust_inputs']}"
                     f"  time new {r['time_new_s']:.0f}s old {r['time_old_s'] and round(r['time_old_s'])}s")
        tot += np.array([r["found_pairs"], r["not_robust_pairs"], r["found_at_minimal_delta"], r["not_robust_inputs"], ob or 0, r.get("old_beam_found_at_minimal") or 0])
    if tot[1]:
        lines.append(f"{'TOTAL':32s} new {tot[0]}/{tot[1]} ({tot[0] / tot[1] * 100:.1f}%)  minimal {tot[2]}/{tot[3]} ({tot[2] / tot[3] * 100:.1f}%)  old beam {tot[4]}/{tot[1]} minimal {tot[5]}/{tot[3]}")
    lines.append("== attack on the first inputs of a seeded permutation of the test split: per Delta  empirical robust acc% / certified acc% (gap)")
    for f in sorted(glob.glob(os.path.join(OUT, "attack_*.json"))):
        r = json.load(open(f))
        summ["attack"][r["name"]] = {"n": r["n"], "clean": r["clean_acc"], "summary": r["summary"], "time_s": r["time_s"]}
        lines.append(f"{r['name']:32s} n={r['n']} clean {r['clean_acc'] * 100:5.1f} | " + " | ".join(
            f"D{d}: {v['empirical_robust_acc'] * 100:5.1f} / {v['certified_acc'] * 100:5.1f} ({v['unresolved'] * 100:4.1f})"
            for d, v in r["summary"].items()) + f" | {r['time_s']:.0f}s")
    lines.append("== smallest Delta at which the attack succeeds (over correctly classified inputs; 1e6 = none within dmax)")
    for f in sorted(glob.glob(os.path.join(OUT, "mindelta_*.json"))):
        r = json.load(open(f))
        summ["mindelta"][r["name"]] = {k: v for k, v in r.items() if k != "rows"}
        lines.append(f"{r['name']:32s} n={r['n']} correct={r['correct']} found={r['found']} within {r['dmax']} | quartiles {r['quartiles_over_correct']} | cdf {r['cdf']}")
    open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
