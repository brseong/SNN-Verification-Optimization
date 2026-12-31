#!/usr/bin/env python3
"""Tables of the certified-training scaling study from results/certscale/*.json -> results/certscale/summary.{json,txt}."""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "certscale")
REPORT = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]


def main():
    lines, summ = [], {"bound": {}, "attack": {}, "checks": {}}
    lines.append("== bound-only certified accuracy (% of all test inputs; potential tie rule; Delta = " + " ".join(map(str, REPORT)) + ")")
    sc_n = sc_bad = np_n = np_bad = nets_sc = 0
    for f in sorted(glob.glob(os.path.join(OUT, "bound_*.json"))):
        r = json.load(open(f))
        c = {int(k): v for k, v in r["certified_acc"].items()}
        summ["bound"][r["name"]] = {"n": r["n"], "clean": r["clean_acc"], "cert": {d: c[d] for d in REPORT}}
        m = r.get("meta", {})
        tag = ""
        if m.get("cert"):
            tag = f"cert={m['cert']} d={m['cert_delta']} ep={m['epochs']}"
        elif m.get("stab"):
            tag = f"stab={m['stab']}" + (" deep" if m.get("stab_deep") else "")
        lines.append(f"{r['name']:34s} n={r['n']:5d} clean {r['clean_acc'] * 100:6.2f} | " + " ".join(f"{c[d] * 100:5.1f}" for d in REPORT) + f" | {tag}")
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
    lines.append("== attack (first 500 inputs of a seeded permutation): per Delta  ASR% of correct | empirical robust acc% | certified acc% | unresolved%")
    for f in sorted(glob.glob(os.path.join(OUT, "attack_*.json"))):
        r = json.load(open(f))
        summ["attack"][r["name"]] = {"n": r["n"], "clean": r["clean_acc"], "summary": r["summary"], "time_s": r["time_s"]}
        lines.append(f"{r['name']:30s} clean {r['clean_acc'] * 100:5.1f} | " + " | ".join(
            f"D{d}: {v['attack_success_of_correct'] * 100:5.1f} {v['empirical_robust_acc'] * 100:5.1f} {v['certified_acc'] * 100:5.1f} {v['unresolved'] * 100:5.1f}"
            for d, v in r["summary"].items()) + f" | {r['time_s']:.0f}s")
    open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
