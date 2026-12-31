#!/usr/bin/env python3
"""Compare spike-time attacks with exact verdicts: merge results/attack/attack_<net>.json into
results/attack_summary.json and print one line per network.

For every budget Delta and network:
  NR        inputs the verifier refutes (a witness exists)
  missed    NR inputs where neither the beam nor the random attack finds a witness at this or any smaller budget
  missed_strong  the same after the stronger re-attack of attack_strong.py (results/attack_strong/), if present
  R         inputs the verifier proves robust; an attack success there would be a bug (counted as 'false')
  U         inputs the verifier leaves undecided; 'U_found' of them are refuted by an attack
  attack_robust  inputs on which the attacks fail (R + missed + U - U_found), i.e. the robust count an
                 attack-based evaluation would report; 'over' = attack_robust - R - (U - U_found) = missed
"""
import glob
import json
import os
import statistics

R_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def summarise(path, strong_path=None):
    d = json.load(open(path))
    strong = {}                        # (idx, delta) -> found by the stronger re-attack (attack_strong.py)
    if strong_path and os.path.exists(strong_path):
        for q in json.load(open(strong_path))["rows"]:
            strong[(q["idx"], str(q["delta"]))] = q["beam"] or q["random"]
    out = {}
    for row in d["rows"]:
        hit = False                    # a witness found at a smaller budget is a witness for every larger one
        hit_s = False                  # the same, counting the stronger re-attack as well
        for k in sorted((k for k, v in row.items() if isinstance(v, dict)), key=int):
            v = dict(row[k])
            hit = hit or v["beam"] or v["random"]
            hit_s = hit_s or hit or strong.get((row["idx"], k), False)
            v["any"] = hit
            s = out.setdefault(k, {"n": 0, "R": 0, "NR": 0, "U": 0, "missed": 0, "beam_only": 0, "false": 0,
                                   "U_found": 0, "beam_s": [], "random_s": [], "verifier_s": []})
            s["n"] += 1
            found = v["any"]
            if v["verdict"] == "robust":
                s["R"] += 1
                s["false"] += int(found)
            elif v["verdict"] == "not_robust":
                s["NR"] += 1
                s["missed"] += int(not found)
                s["missed_strong"] = s.get("missed_strong", 0) + int(not hit_s)
                s["beam_only"] += int(v["beam"])
            else:
                s["U"] += 1
                s["U_found"] += int(found)
            s["beam_s"].append(v["beam_s"])
            s["random_s"].append(v["random_s"])
            if v.get("verifier_s") is not None:
                s["verifier_s"].append(v["verifier_s"])
    for k, s in out.items():
        for key in ("beam_s", "random_s", "verifier_s"):
            xs = s.pop(key)
            s["median_" + key] = statistics.median(xs) if xs else None
            s["mean_" + key] = sum(xs) / len(xs) if xs else None
        s["attack_robust"] = s["n"] - (s["NR"] - s["missed"]) - s["U_found"]
    return out


def main():
    res = {}
    for f in sorted(glob.glob(os.path.join(R_DIR, "attack", "attack_*.json"))):
        net = os.path.basename(f)[len("attack_"):-len(".json")]
        res[net] = summarise(f, os.path.join(R_DIR, "attack_strong", f"strong_{net}.json"))
        line = f"{net:20s}"
        for k in sorted(res[net], key=int):
            s = res[net][k]
            if s["NR"] or s["U"]:
                line += f" | D{k} NR {s['NR']:3d} miss {s['missed']:2d} U {s['U']:2d}/{s['U_found']:2d}"
            if s["false"]:
                line += f" FALSE {s['false']}"
        print(line)
    tot = {}
    for net, per in res.items():
        for k, s in per.items():
            t = tot.setdefault(k, {"NR": 0, "missed": 0, "missed_strong": 0, "false": 0, "nets_with_miss": 0})
            t["NR"] += s["NR"]; t["missed"] += s["missed"]; t["false"] += s["false"]
            t["missed_strong"] += s.get("missed_strong", 0)
            t["nets_with_miss"] += int(s["missed"] > 0)
    for k in sorted(tot, key=int):
        t = tot[k]
        print(f"total D{k}: NR {t['NR']} missed {t['missed']} ({100 * t['missed'] / max(1, t['NR']):.1f}%) "
              f"in {t['nets_with_miss']} nets, false alarms {t['false']}; after the stronger re-attack {t['missed_strong']}")
    json.dump({"per_net": res, "total": tot}, open(os.path.join(R_DIR, "attack_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
