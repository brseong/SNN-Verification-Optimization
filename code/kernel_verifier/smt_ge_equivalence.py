#!/usr/bin/env python3
"""Does it matter that the released Z3 encoding fires at V >= theta while the
simulator, the MILP and the search fire at V > theta?

The two rules give different networks only if some potential equals theta
exactly for some admissible input.  For the small networks of the SMT
comparison this script simulates every input of a split under every
perturbation with Delta <= 1 and records the smallest |V - theta| over all
neurons, layers and time steps (all T-1 columns, not only the live ones).
If that margin is far above floating-point rounding, no potential equals
theta, the two encodings have the same solutions, and the reported SMT
verdicts are those of the strict rule.

    python smt_ge_equivalence.py --models models/5_784_10_10 models/5_784_20_10 --split train
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import ttfs_kernel as tk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, nargs="+", required=True)
    ap.add_argument("--T", type=int, default=5)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()
    x, _ = tk.load_times("mnist", args.split, args.T)
    if args.limit:
        x = x[:args.limit]
    out = {}
    for m in args.models:
        net = tk.load_legacy(m, args.T)
        assert net.L == 2
        K, theta, T = net.K, net.theta, net.T
        W1, W2 = net.W
        W1T = np.ascontiguousarray(W1.T)
        margin = np.inf
        n_cand = 0
        for s in x:
            pix = np.concatenate([np.nonzero(s > 0)[0], np.nonzero(s < T - 1)[0]])
            off = np.concatenate([-np.ones((s > 0).sum(), dtype=np.int64), np.ones((s < T - 1).sum(), dtype=np.int64)])
            dK = K[s[pix] + off] - K[s[pix]]                                  # (n_opt, T-1)
            V1 = (W1 @ K[s])[None] + np.concatenate([np.zeros((1,) + (W1.shape[0], T - 1)),
                                                     W1T[pix][:, :, None] * dK[:, None, :]])
            cross = V1 > theta
            sh = np.where(cross.any(-1), cross.argmax(-1) + 1, T - 1)
            V2 = W2 @ K[sh]
            margin = min(margin, float(np.abs(V1 - theta).min()), float(np.abs(V2 - theta).min()))
            n_cand += len(V1)
        u = 2.0 ** -53
        bound = max(w.shape[1] * u / (1 - w.shape[1] * u) * float(np.abs(w).sum(axis=1).max()) for w in net.W)
        out[m] = {"inputs": int(len(x)), "simulated": int(n_cand), "min_margin": margin, "rounding_bound": bound,
                  "ratio": margin / bound}
        print(m, json.dumps(out[m]), flush=True)
    if args.output:
        json.dump({"config": vars(args), "models": out}, open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()
