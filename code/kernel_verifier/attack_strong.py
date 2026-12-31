#!/usr/bin/env python3
"""Re-attack, with a stronger budget, the not-robust inputs that the default attacks of spike_attack.py missed.

    python attack_strong.py --attack results/attack/attack_<net>.json --width 64 --random 20000 --output ...

For every input and budget (in increasing order) where the verifier found a witness but neither default attack
found one at that or a smaller budget, run the beam search with a wider beam and the random attack with more
samples. A witness found at a smaller budget counts for the larger ones. Every witness is confirmed with
Net.exact_predict (inside spike_attack).
"""
from __future__ import annotations

import argparse
import json

import ttfs_kernel as tk
from spike_attack import beam_attack, random_attack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", required=True, help="results/attack/attack_<net>.json from spike_attack.py")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--random", type=int, default=20000)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    A = json.load(open(args.attack))
    R = json.load(open(A["result"]))
    cfg = R["config"]
    net = tk.load_net(cfg["net"]) if cfg.get("net") else tk.load_legacy(cfg["legacy_dir"], cfg.get("legacy_T", 5))
    if cfg.get("tie") == "potential":
        import potential_rule
        net = potential_rule.wrap(net)
    else:
        net.tie = cfg.get("tie", "index")
    if cfg.get("npz"):
        x, _ = tk.load_npz_times(cfg["npz"], cfg.get("split", "test"))
    else:
        x, _ = tk.load_times(cfg.get("dataset", "mnist"), cfg.get("split", "test"), net.T, cfg.get("raw_dir"))
    out = []
    for row in A["rows"]:
        ks = sorted((k for k, v in row.items() if isinstance(v, dict)), key=int)
        hit = False
        for k in ks:
            v = row[k]
            hit = hit or v["beam"] or v["random"]
            if hit or v["verdict"] != "not_robust":
                continue
            s, y, d = x[row["idx"]], int(row["pred"]), int(k)
            b = beam_attack(net, s, y, d, width=args.width)
            r = random_attack(net, s, y, d, n=args.random, seed=100 + d) if not b["found"] else {"found": False,
                                                                                                 "time_s": 0.0}
            found = b["found"] or r["found"]
            out.append({"idx": row["idx"], "delta": d, "beam": b["found"], "random": r["found"],
                        "beam_s": b["time_s"], "random_s": r["time_s"], "verifier_s": v.get("verifier_s")})
            hit = hit or found
    json.dump({"attack": args.attack, "width": args.width, "random": args.random, "rows": out},
              open(args.output, "w"), indent=1)
    n = len(out)
    print(args.output, "missed", n, "found now", sum(o["beam"] or o["random"] for o in out))


if __name__ == "__main__":
    main()
