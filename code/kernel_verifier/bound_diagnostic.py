#!/usr/bin/env python3
"""Where does the root bound lose precision?  (one hidden layer)

For every input that is robust at budget Delta (according to a result file of
kernel_experiment.py) this script compares, over the whole perturbation set
(one shared budget, all distinct inputs that can matter):

  can_change   hidden neurons whose spike time can change under SOME
               admissible perturbation; the first-layer bound is exact per
               neuron, so this is also what the bound sees
  together     the largest number of hidden neurons that change spike time
               under ONE perturbation (exhaustive, Delta <= 2)
  gap_true     worst-case spike-time gap between the best competitor and the
               predicted output, over all perturbations
  gap_bound    the gap that the interval step from hidden to output layer
               can guarantee (>= 1, or 0 with the tie rule, certifies)

    python bound_diagnostic.py --legacy-dir models/5_784_200_10 \
        --results results/kernel_legacy_h200.json --label "S4NN" --output results/diag_legacy_h200.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import ttfs_kernel as tk


def perturbed_first_layer(net, s, D):
    """First-layer potentials of every distinct perturbation that can matter, for D <= 2 (ball)."""
    assert D in (1, 2)
    opts = net.options(s, D)
    P0 = net.W[0] @ net.Kl[0][s]
    W1T = net.W1T
    single = P0[None] + W1T[opts.pix][:, :, None] * opts.dK[:, None, :]
    if D == 1:
        return P0, single
    unit = np.nonzero(np.abs(opts.off) == 1)[0]
    G = W1T[opts.pix[unit]][:, :, None] * opts.dK[unit][:, None, :]
    iu, ju = np.triu_indices(len(unit), 1)
    keep = opts.rank[unit][iu] != opts.rank[unit][ju]
    pairs = P0[None] + G[iu[keep]] + G[ju[keep]]
    return P0, np.concatenate([single, pairs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", type=str, default=None)
    ap.add_argument("--legacy-dir", type=str, default=None)
    ap.add_argument("--legacy-T", type=int, default=5)
    ap.add_argument("--results", type=str, required=True, help="kernel_experiment.py output for the same network")
    ap.add_argument("--delta", type=int, default=2)
    ap.add_argument("--label", type=str, default="")
    ap.add_argument("--output", type=str, required=True)
    args = ap.parse_args()
    net = tk.load_net(args.net) if args.net else tk.load_legacy(args.legacy_dir, args.legacy_T)
    assert net.L == 2, "one hidden layer only"
    res = json.load(open(args.results))
    cfg = res["config"]
    if cfg.get("npz"):
        x, _ = tk.load_npz_times(cfg["npz"], cfg.get("split", "test"))
    else:
        x, _ = tk.load_times(cfg.get("dataset", "mnist"), cfg.get("split", "test"), net.T)
    D, k = args.delta, str(args.delta)
    rows = []
    for r in res["rows"]:
        if r["bnb"][k]["verdict"] != "robust":
            continue
        s, y = x[r["idx"]], r["pred"]
        opts = net.options(s, D)
        P0, V1 = perturbed_first_layer(net, s, D)
        Smax, Smin = net._tables(opts, D, 0, True, keep_all=False)
        lo = net._spike((P0 + Smax[D, 0])[None] + net.eps[0])[0]
        hi = net._spike((P0 + Smin[D, 0])[None] - net.eps[0])[0]
        s1 = net._spike(P0[None])[0]
        sh = net._spike(V1)
        changed = (sh != s1[None]).sum(1)
        s2 = net._spike(net.W[1] @ net.Kl[1][sh])
        gap_true = int((np.delete(s2, y, axis=1).min(1) - s2[:, y]).min())
        Fmax, Fmin = net.KMAX[1][lo, hi], net.KMIN[1][lo, hi]
        olo = net._spike((net.Wpos[1] @ Fmax + net.Wneg[1] @ Fmin)[None] + net.eps[1])[0]
        ohi = net._spike((net.Wpos[1] @ Fmin + net.Wneg[1] @ Fmax)[None] - net.eps[1])[0]
        rows.append({"idx": r["idx"], "can_change": int((lo < hi).sum()), "together_max": int(changed.max()),
                     "together_mean": float(changed.mean()), "gap_true": gap_true,
                     "gap_bound": int(np.delete(olo, y).min() - ohi[y]),
                     "root_certified": bool(r["root_coupled"][k])})
    agg = {key: float(np.mean([q[key] for q in rows])) for key in ("can_change", "together_max", "together_mean",
                                                                     "gap_true", "gap_bound")}
    agg.update(n_robust=len(rows), root_certified=sum(q["root_certified"] for q in rows),
               n_hidden=int(net.W[0].shape[0]), label=args.label, delta=D)
    print(json.dumps(agg))
    json.dump({"config": vars(args), "summary": agg, "rows": rows}, open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()
