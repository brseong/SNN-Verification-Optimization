#!/usr/bin/env python3
"""Brute-force validation of ttfs_kernel.py on random small networks.

For every random instance all admissible inputs are generated explicitly and
simulated with the reference simulator.  Checked against that ground truth:
  1. exhaustive search and branch-and-bound return the true verdict;
  2. a root certificate (coupled or uncoupled, either cover) is never issued
     for a non-robust instance;
  3. the knapsack tables equal the true maximum and minimum of every
     first-layer potential over every region of the cover (exactness).

    python kernel_validate.py --trials 4000
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from ttfs_kernel import Net, count_admissible


def all_shifts(s, T, delta):
    out, cur = [], np.zeros(len(s), dtype=np.int64)

    def rec(i, rem):
        if i == len(s):
            out.append(cur.copy())
            return
        for d in range(-rem, rem + 1):
            if 0 <= s[i] + d <= T - 1:
                cur[i] = d
                rec(i + 1, rem - abs(d))
        cur[i] = 0

    rec(0, delta)
    return np.asarray(out)


def make_kernel(rng, T):
    """A random fixed kernel kappa(0..T-1) of one of several shapes (None = the default beta**u)."""
    kind = str(rng.choice(["beta", "cuba", "alpha", "random", "signed"]))
    u = np.arange(T, dtype=np.float64)
    if kind == "beta":
        return kind, None
    if kind == "cuba":                     # I(t) = a I(t-1) + x(t), V(t) = b V(t-1) + I(t)
        a, b = float(rng.choice([0.5, 0.8, 0.9])), float(rng.choice([1.0, 0.9, 0.7]))
        return kind, np.array([sum(a ** j * b ** (k - j) for j in range(k + 1)) for k in range(T)])
    if kind == "alpha":                    # (u + 1) exp(-u / tau), rises and decays
        tau = float(rng.choice([1.0, 2.0, 3.0]))
        return kind, (u + 1) * np.exp(-u / tau)
    if kind == "random":
        return kind, rng.uniform(0.0, 2.0, size=T)
    return kind, rng.normal(0.5, 1.0, size=T)


def ref_predict(W, kv, T, theta, S):
    """Independent reference: potentials summed term by term from the kernel values, first crossing + 1."""
    S = np.atleast_2d(S)
    out = []
    for s in S:
        times = list(s)
        for w in W:
            nxt = []
            for row in w:
                st = T - 1
                for t in range(T - 1):
                    V = sum(row[m] * kv[t - sm] for m, sm in enumerate(times) if sm <= t)
                    if V > theta:
                        st = t + 1
                        break
                nxt.append(st)
            times = nxt
        out.append(min(range(len(times)), key=lambda n: (times[n], n)))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", type=str, default=None)
    ap.add_argument("--kernels", action="store_true", help="random kernel shapes, checked against an independent simulator")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    stats = {"trials": 0, "robust": 0, "not_robust": 0, "root_coupled_split": 0, "root_coupled_ball": 0,
             "root_uncoupled": 0, "table_cells_checked": 0, "by_beta": {}}
    for trial in range(args.trials):
        T = int(rng.integers(5, 9))
        L = int(rng.integers(2, 4))
        if T - 2 - L < 1:
            L = 2
        beta = float(rng.choice([1.0, 0.9, 0.7, 0.5]))
        delta = int(rng.integers(1, 4))
        N, widths = int(rng.integers(4, 8)), [int(rng.integers(3, 6)) for _ in range(L - 1)] + [3]
        dims = [N] + widths
        scale = float(rng.choice([0.5, 1.0, 2.0]))
        W = [rng.normal(0.15, scale, size=(dims[i + 1], dims[i])) for i in range(L)]
        kind, kern = make_kernel(rng, T) if args.kernels else ("beta", None)
        net = Net(W, T, beta, theta=1.0, kernel=kern)
        s = rng.integers(0, T, size=N)
        y = int(net.predict(s)[0])

        D = all_shifts(s, T, delta)
        assert len(D) == count_admissible(s, T, delta)
        preds = net.predict(s[None] + D)
        if args.kernels:
            kv = net.kernel if kern is not None else beta ** np.arange(T, dtype=np.float64)
            sub = D if len(D) <= 400 else D[rng.choice(len(D), 400, replace=False)]
            ref = ref_predict(net.W, kv, T, 1.0, s[None] + sub)
            chk = net.predict(s[None] + sub)
            assert (ref == chk).all(), (trial, kind, "simulator disagrees with the independent reference")
            assert all(net.exact_predict(s + d) == c for d, c in zip(sub[:20], chk[:20])), (trial, kind, "exact")
        robust = bool((preds == y).all())

        ex = net.verify(s, y, delta, use_bound=False, mode="ball")
        bs = net.verify(s, y, delta, use_bound=True, mode="split")
        bb = net.verify(s, y, delta, use_bound=True, mode="ball")
        want = "robust" if robust else "not_robust"
        assert ex["verdict"] == bs["verdict"] == bb["verdict"] == want, (trial, want, ex, bs, bb)
        if robust:
            assert ex["candidates"] <= len(D)

        certs = {"root_coupled_split": net.root_certificate(s, y, delta, True, "split"),
                 "root_coupled_ball": net.root_certificate(s, y, delta, True, "ball"),
                 "root_uncoupled": net.root_certificate(s, y, delta, False, "split")}
        for k, v in certs.items():
            assert robust or not v, (trial, k, "certificate for a non-robust instance")
            stats[k] += int(v)
        assert certs["root_coupled_split"] or not certs["root_coupled_ball"]      # split cover is at least as strong
        assert certs["root_coupled_split"] or not certs["root_uncoupled"]
        assert bs["root_certified"] == certs["root_coupled_split"]

        # exactness of the knapsack tables on every region of both covers
        opts = net.options(s, delta)
        P0 = net.W[0] @ net.Kl[0][s]
        V1 = np.einsum("hn,mnt->mht", net.W[0], net.Kl[0][s[None] + D])
        ce = np.maximum(-D, 0).sum(axis=1)
        cl = np.maximum(D, 0).sum(axis=1)
        for mode in ("split", "ball"):
            for A, B in net._splits(delta, mode):
                Smax, Smin = net._tables(opts, A, B, mode == "ball", keep_all=False)
                region = (ce + cl <= A) if mode == "ball" else ((ce <= A) & (cl <= B))
                assert np.allclose(P0 + Smax[A, B], V1[region].max(axis=0), atol=1e-9, rtol=0)
                assert np.allclose(P0 + Smin[A, B], V1[region].min(axis=0), atol=1e-9, rtol=0)
                stats["table_cells_checked"] += 2 * P0.size

        stats["trials"] += 1
        stats["robust" if robust else "not_robust"] += 1
        b = stats["by_beta"].setdefault(kind if args.kernels else str(beta), {"trials": 0, "robust": 0, "root_coupled_split": 0})
        b["trials"] += 1
        b["robust"] += int(robust)
        b["root_coupled_split"] += int(certs["root_coupled_split"])
    print(json.dumps(stats, indent=1))
    if args.output:
        json.dump(stats, open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()
