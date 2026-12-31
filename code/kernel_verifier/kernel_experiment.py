#!/usr/bin/env python3
"""Held-out evaluation of one network with ttfs_kernel.py.

Inputs: the first N test inputs, in a seeded permutation, that the network
classifies correctly with a unique earliest output spike (the rule used for
all held-out experiments of the paper).  For every input and budget Delta:

  root      does the bound alone certify robustness?  coupled (multiple-choice
            knapsack, split cover) and uncoupled (per-pixel intervals)
  bnb       complete branch-and-bound with the coupled bound, time limit
  enum      exhaustive enumeration of every perturbation that can matter
            (no bound), time limit, for Delta <= --enum-max-delta

Robustness is monotone in Delta, so a witness found at Delta settles all
larger budgets; after a timeout the larger budgets of that method are skipped
and counted as unresolved.

Run from a directory with data/ (see ttfs_kernel.RAW_DIRS), single thread:
    OMP_NUM_THREADS=1 python kernel_experiment.py --net models_new/if_T8_h200/net.npz \
        --dataset mnist --output results/kernel_if_T8_h200.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import ttfs_kernel as tk


def count_live(opts, delta):
    """Number of distinct perturbations built from live options with total cost <= delta (plus the clean input)."""
    cost = np.abs(opts.off)
    poly = np.zeros(delta + 1, dtype=object)
    poly[0] = 1
    for i in range(opts.n_rank):
        c = cost[opts.first[i]:opts.first[i + 1]]
        new = poly.copy()
        for k in range(1, delta + 1):
            ways = int((c == k).sum())
            if ways:
                new[k:] = new[k:] + ways * poly[:delta + 1 - k]
        poly = new
    return int(poly.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", type=str, default=None, help="net.npz written by train_surrogate_ttfs.py")
    ap.add_argument("--legacy-dir", type=str, default=None, help="directory with weights_<i>.npy (released IF models)")
    ap.add_argument("--legacy-T", type=int, default=5)
    ap.add_argument("--dataset", choices=["mnist", "fmnist"], default="mnist")
    ap.add_argument("--raw-dir", type=str, default=None)
    ap.add_argument("--npz", type=str, default=None,
                    help="pre-encoded spike times (x_train, y_train, x_test, y_test); overrides --dataset")
    ap.add_argument("--split", choices=["test", "train"], default="test")
    ap.add_argument("--indices", type=int, nargs="*", default=None,
                    help="explicit input indices (skips the selection rule; misclassified inputs are dropped)")
    ap.add_argument("--n-samples", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--root-max-delta", type=int, default=8)
    ap.add_argument("--bnb-max-delta", type=int, default=6)
    ap.add_argument("--enum-max-delta", type=int, default=3)
    ap.add_argument("--enum-full-samples", type=int, default=None,
                    help="run the enumeration beyond Delta = 2 only on the first this-many inputs")
    ap.add_argument("--limit", type=float, default=300.0)
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--tie", choices=["index", "strict", "potential"], default="index",
                    help="tie rule of the decision: lowest index wins (index), no prediction on a tie (strict), or the "
                         "largest potential among the tied outputs wins (potential, potential_rule.PotentialNet)")
    ap.add_argument("--lazy-tables", action="store_true",
                    help="branch and bound: test the root bound on the rank-0 knapsack table before building the "
                         "per-rank tables (same verdicts, far less memory when the root bound certifies)")
    ap.add_argument("--engine", choices=["input", "portfolio"], default="input",
                    help="search of the complete verifier: 'input' branches on input shifts (Net.verify); 'portfolio' "
                         "picks per input and budget between that and branching on first-layer threshold events "
                         "(neuron_split.verify_portfolio)")
    ap.add_argument("--order", choices=["index", "influence", "outweight"], default="index",
                    help="search order of the live inputs in branch and bound: input index (default), or largest "
                         "effect on the first-layer potentials first (influence; outweight also weights each "
                         "first-layer neuron by its outgoing weights).  Verdicts do not depend on the order.")
    args = ap.parse_args()

    net = tk.load_net(args.net) if args.net else tk.load_legacy(args.legacy_dir, args.legacy_T)
    if args.tie == "potential":
        import potential_rule
        net = potential_rule.wrap(net)
    else:
        net.tie = args.tie
    net.order = args.order
    T = net.T
    if args.npz:
        x, y = tk.load_npz_times(args.npz, args.split)
        assert x.max() <= T - 1, "the encoding of the npz file does not match the horizon of the network"
    else:
        x, y = tk.load_times(args.dataset, args.split, T, args.raw_dir)
    pred, s_out = [], []
    for a in range(0, len(x), 2000):
        p, s = net.predict(x[a:a + 2000], return_times=True)
        pred.append(p)
        s_out.append(s)
    pred, s_out = np.concatenate(pred), np.concatenate(s_out)
    acc = float((pred == y).mean())
    unique = (s_out == s_out.min(axis=1, keepdims=True)).sum(axis=1) == 1
    order = np.random.default_rng(args.seed).permutation(len(x))
    indices = [int(i) for i in order if pred[i] == y[i] and unique[i]][:args.n_samples]
    if args.indices:
        indices = [int(i) for i in args.indices if pred[i] == y[i]]
    print(f"model: T={T} beta={net.beta} layers={[w.shape for w in net.W]} {args.split} acc {acc * 100:.2f}% "
          f"live input times <= {net.t_live}, unique-winner correct inputs {int((unique & (pred == y)).sum())}", flush=True)

    dmax = max(args.root_max_delta, args.bnb_max_delta, args.enum_max_delta)
    rows = []
    for pos, idx in enumerate(indices):
        s, yh = x[idx], int(pred[idx])
        enum_dmax = args.enum_max_delta
        if args.enum_full_samples is not None and pos >= args.enum_full_samples:
            enum_dmax = min(enum_dmax, 2)
        row = {"idx": idx, "pred": yh, "admissible": {}, "live": {}, "root_coupled": {}, "root_uncoupled": {},
               "root_time_s": {}, "bnb": {}, "enum": {}}
        for d in range(1, dmax + 1):
            row["admissible"][d] = count_admissible_str(s, T, d)
            opts = net.options(s, d)
            row["live"][d] = {"pixels": int(opts.n_rank), "options": int(len(opts.pix)), "inputs": str(count_live(opts, d))}
        alive_c = alive_u = True
        for d in range(1, args.root_max_delta + 1):
            tic = time.perf_counter()
            alive_c = alive_c and net.root_certificate(s, yh, d, True, "split")
            row["root_time_s"][d] = time.perf_counter() - tic
            alive_u = alive_u and net.root_certificate(s, yh, d, False, "split")
            row["root_coupled"][d], row["root_uncoupled"][d] = bool(alive_c), bool(alive_u)
        for name, dm, kw in (("bnb", args.bnb_max_delta, dict(use_bound=True, mode="split", lazy_tables=args.lazy_tables)),
                             ("enum", enum_dmax, dict(use_bound=False, mode="ball"))):
            state = None                                   # None | 'not_robust' | 'timeout'
            for d in range(1, dm + 1):
                if state == "not_robust":
                    row[name][d] = {"verdict": "not_robust", "inherited": True, "time_s": 0.0}
                    continue
                if state == "timeout":
                    row[name][d] = {"verdict": "skipped", "time_s": None}
                    continue
                if name == "bnb" and args.engine == "portfolio":
                    import neuron_split
                    r = neuron_split.verify_portfolio(net, s, yh, d, time_limit=args.limit)
                    if r["verdict"] == "unknown":
                        r["verdict"] = "timeout"
                    if r.get("witness") is not None:
                        r["witness"] = [[int(a), int(b)] for a, b in r["witness"]]
                else:
                    r = net.verify(s, yh, d, time_limit=args.limit, track_margin=(name == "enum"), **kw)
                row[name][d] = {k: r.get(k) for k in ("verdict", "time_s", "nodes", "candidates", "bound_calls",
                                                     "pruned", "root_certified", "table_s", "witness",
                                                     "exact_checks", "exact_flips", "engine", "unstable", "options")}
                if name == "enum":
                    row[name][d]["min_margin"] = r["min_margin"]
                if r["verdict"] in ("not_robust", "timeout"):
                    state = r["verdict"]
        for d in range(1, min(args.bnb_max_delta, enum_dmax) + 1):
            a, b = row["bnb"][d]["verdict"], row["enum"][d]["verdict"]
            if a in ("robust", "not_robust") and b in ("robust", "not_robust"):
                assert a == b, f"verdict mismatch idx={idx} delta={d}: bnb={a} enum={b}"
        rows.append(row)

        def tag(m, d):
            v = row[m][d]["verdict"]
            return {"robust": "R", "not_robust": "N", "timeout": "T", "skipped": "-"}[v]
        print(f"idx={idx:5d} y={yh} live_px={row['live'][1]['pixels']:3d} "
              f"root {''.join('Y' if row['root_coupled'][d] else '.' for d in range(1, args.root_max_delta + 1))} "
              f"unc {''.join('Y' if row['root_uncoupled'][d] else '.' for d in range(1, args.root_max_delta + 1))} "
              f"bnb {''.join(tag('bnb', d) for d in range(1, args.bnb_max_delta + 1))} "
              f"[{' '.join('%.2f' % row['bnb'][d]['time_s'] if row['bnb'][d]['time_s'] is not None else '-' for d in range(1, args.bnb_max_delta + 1))}] "
              f"enum {''.join(tag('enum', d) for d in range(1, enum_dmax + 1))} "
              f"[{' '.join('%.2f' % row['enum'][d]['time_s'] if row['enum'][d]['time_s'] is not None else '-' for d in range(1, enum_dmax + 1))}]",
              flush=True)

    out = {"config": vars(args), "model": {"T": T, "beta": net.beta, "theta": net.theta,
                                           "layers": [list(w.shape) for w in net.W], "split_acc": acc,
                                           "n_correct_unique": int((unique & (pred == y)).sum()),
                                           "t_live": net.t_live, "eps": net.eps},
           "rows": rows}
    json.dump(out, open(args.output, "w"), indent=1)


def count_admissible_str(s, T, d):
    return str(tk.count_admissible(s, T, d))


if __name__ == "__main__":
    main()
