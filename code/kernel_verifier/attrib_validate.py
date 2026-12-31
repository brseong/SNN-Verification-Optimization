#!/usr/bin/env python3
"""Brute-force soundness check of the attribution bound (attrib_kernel.py) on random small networks.

For every random instance, region of the cover and fragile threshold, every admissible perturbation in the
region is simulated and its spike time at every layer must lie inside the bound of that layer.

    python attrib_validate.py --trials 3000
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from ttfs_kernel import Net
from kernel_validate import all_shifts
import attrib_kernel as ak


def layer_times(net, X):
    """Spike times of every layer on live potential columns (the semantics the bounds describe; later
    crossings are equivalent to no spike by the decision-horizon lemma)."""
    out, s = [], X
    for l, w in enumerate(net.W):
        s = net._spike(w @ net.Kl[l][s])
        out.append(s)
    assert (s.argmin(1) == net.predict(X).reshape(-1)).all()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    st = {"trials": 0, "regions": 0, "checks": 0, "attrib_certs": 0, "interval_certs": 0, "robust": 0,
          "tighter_cells": 0, "by_L": {}}
    for trial in range(args.trials):
        T = int(rng.integers(5, 10))
        L = int(rng.integers(2, 5))
        while T - 2 - L < 1:
            L -= 1
        beta = float(rng.choice([1.0, 0.9, 0.7, 0.5]))
        delta = int(rng.integers(1, 4))
        N = int(rng.integers(4, 9))
        widths = [int(rng.integers(3, 8)) for _ in range(L - 1)] + [3]
        dims = [N] + widths
        scale = float(rng.choice([0.3, 0.5, 1.0, 2.0]))
        W = [rng.normal(rng.choice([0.0, 0.15, 0.4]), scale, size=(dims[i + 1], dims[i])) for i in range(L)]
        net = Net(W, T, beta, theta=1.0)
        s = rng.integers(0, T, size=N)
        y = int(net.predict(s)[0])
        D = all_shifts(s, T, delta)
        X = s[None] + D
        LT = layer_times(net, X)
        robust = bool((LT[-1].argmin(1) == y).all())
        st["robust"] += int(robust)
        early = np.maximum(-D, 0).sum(1)
        late = np.maximum(D, 0).sum(1)
        opts = net.options(s, delta)
        P0 = net.W[0] @ net.Kl[0][s]
        for mode in ("split", "ball"):
            ball = mode == "ball"
            ca, cb = net._costs(opts, ball)
            for A, B in net._splits(delta, mode):
                inr = (early + late <= delta) if ball else ((early <= A) & (late <= B))
                sel = np.nonzero((ca <= A) & (cb <= B))[0]
                Smax, Smin = net._tables(opts, A, B, ball, keep_all=False)
                st["regions"] += 1
                for tau in ak.TAUS + (-1.0,):
                    trace = []
                    lo, hi = ak.region_bounds(net, P0, opts, sel, ca, cb, A, B, Smax[A, B], Smin[A, B], tau,
                                              trace=trace)
                    for l, (lb, ub) in enumerate(trace):
                        tl = LT[l][inr]
                        bad = (tl < lb[None]) | (tl > ub[None])
                        assert not bad.any(), (trial, mode, A, B, tau, l, lb, ub, tl[bad.any(1)][:3])
                        st["checks"] += int(tl.size)
                    if tau == ak.TAUS[0] and robust is False and ak.separated(lo, hi, y):
                        # certificate for one region only; fine if the region itself is robust
                        assert (LT[-1][inr].argmin(1) == y).all(), (trial, "false certificate")
        if robust:
            a = ak.attrib_root(net, s, y, delta)
            b = net.root_certificate(s, y, delta, True, "split")
            st["attrib_certs"] += int(a)
            st["interval_certs"] += int(b)
            assert a or not b, (trial, "attribution weaker than interval")
        else:
            assert not ak.attrib_root(net, s, y, delta), (trial, "false root certificate")
        st["trials"] += 1
        st["by_L"][str(L)] = st["by_L"].get(str(L), 0) + 1
    print(json.dumps(st))
    if args.output:
        json.dump(st, open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()
