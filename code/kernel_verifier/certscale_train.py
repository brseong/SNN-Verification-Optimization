#!/usr/bin/env python3
"""Certified training at larger target budgets: a thin wrapper around train_surrogate_ttfs.py (not modified).

    python certscale_train.py --cs-bound {knapsack,topk,box} <arguments of train_surrogate_ttfs.py>

--cs-bound selects the first-layer bound of the certified loss:
  knapsack  the budget-coupled bound of the verifier.  train_surrogate_ttfs.knapsack_first_bounds is replaced by
            an equal-valued version that only builds the cost classes that exist (a move costs at most T-1
            steps, so classes T..delta are empty and partitions that use them are dominated); `--cs-selfcheck`
            compares it with the original on random inputs.  Without this the Delta = 16 loss does not fit.
  topk      the repository's cardinality bound (sum of the delta largest single-pixel changes; ignores the
            cost of a move), unchanged.
  box       fully decoupled per-pixel box: every pixel takes its worst admissible move (|shift| <= delta)
            independently, no shared budget (the training analogue of Net._uncoupled).
The wrapper passes `--cert-bound knapsack` to the trainer for knapsack and box (box replaces the function), so
the stored meta says cert_bound=knapsack for box networks; the real bound is in the network name and in
<out>/cs_bound.txt.
"""
import os
import sys

import torch

import train_surrogate_ttfs as ts

_orig_kfb = ts.knapsack_first_bounds
_orig_parts = ts.budget_partitions


def fast_knapsack_first_bounds(s, w, tabs, ctabs, delta, conv=None):
    if conv is not None:
        return _orig_kfb(s, w, tabs, ctabs, delta, conv)
    Kl = tabs[0]
    CE, CL = ctabs
    T = Kl.shape[0]
    C = min(delta, T - 1)                                          # largest cost of a single move
    parts = [p for p in _parts_upto(delta, C)]
    c = Kl.shape[1]
    V = torch.einsum("bnc,hn->bhc", Kl[s], w)
    Wp, Wn = w.clamp(min=0)[None], (-w).clamp(min=0)[None]
    ce, cl = CE[s], CL[s]                                          # (B, N, c)
    ups, dns = [], []
    for t in range(c):
        e = [(ce[:, None, :, t] == k).to(w.dtype) for k in range(1, C + 1)]
        l = [(cl[:, None, :, t] == k).to(w.dtype) for k in range(1, C + 1)]
        ups.append(ts.knapsack_sum([Wp * e[k] + Wn * l[k] for k in range(C)], delta, parts))
        dns.append(ts.knapsack_sum([Wp * l[k] + Wn * e[k] for k in range(C)], delta, parts))
    return V, torch.stack(ups, -1), torch.stack(dns, -1)


_cache = {}


def _parts_upto(delta, C):
    """budget_partitions(delta) restricted to parts <= C, padded with zeros to length delta."""
    if (delta, C) not in _cache:
        out = []

        def rec(c, rem, cur):
            if c > C:
                if rem == 0:
                    out.append(tuple(cur) + (0,) * (delta - C))
                return
            for n in range(rem // c + 1):
                rec(c + 1, rem - c * n, cur + [n])
        rec(1, delta, [])
        _cache[delta, C] = out
    return _cache[delta, C]


def box_first_bounds(s, w, tabs, ctabs, delta, conv=None):
    assert conv is None, "box bound: dense first layer only"
    Kl, KU, KD = tabs
    V = torch.einsum("bnc,hn->bhc", Kl[s], w)
    Wp, Wn = w.clamp(min=0), (-w).clamp(min=0)
    A, Bt = KU[s], KD[s]                                           # (B, N, c) largest increase / decrease of the kernel
    up = torch.einsum("bnc,hn->bhc", A, Wp) + torch.einsum("bnc,hn->bhc", Bt, Wn)
    dn = torch.einsum("bnc,hn->bhc", Bt, Wp) + torch.einsum("bnc,hn->bhc", A, Wn)
    return V, up, dn


def selfcheck():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    worst = 0.0
    for T, delta in ((5, 2), (5, 5), (5, 6), (8, 4), (8, 6)):
        w = torch.randn(7, 40, device=dev, dtype=torch.float64)
        s = torch.randint(0, T, (5, 40), device=dev)
        tabs = tuple(t.double() for t in ts.stability_tables(T, 1.0, delta, T - 1, dev))
        ct = ts.cost_tables(T, delta, T - 1, dev)
        a = _orig_kfb(s, w, tabs, ct, delta)
        b = fast_knapsack_first_bounds(s, w, tabs, ct, delta)
        box = box_first_bounds(s, w, tabs, ct, delta)
        d = max(float((x - y).abs().max()) for x, y in zip(a, b))
        assert bool((box[1] >= a[1] - 1e-9).all()) and bool((box[2] >= a[2] - 1e-9).all()), "box must dominate the knapsack"
        worst = max(worst, d)
        print(f"T={T} delta={delta}: max |fast - original| = {d:.2e}; box >= knapsack ok", flush=True)
    assert worst < 1e-9
    print("selfcheck ok")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--cs-selfcheck" in argv:
        selfcheck()
        sys.exit(0)
    i = argv.index("--cs-bound")
    bound = argv[i + 1]
    argv = argv[:i] + argv[i + 2:]
    assert bound in ("knapsack", "topk", "box")
    if bound == "knapsack":
        ts.knapsack_first_bounds = fast_knapsack_first_bounds
        argv += ["--cert-bound", "knapsack"]
    elif bound == "box":
        ts.knapsack_first_bounds = box_first_bounds
        argv += ["--cert-bound", "knapsack"]
    else:
        argv += ["--cert-bound", "topk"]
    sys.argv = [sys.argv[0]] + argv
    ts.main()
    out = argv[argv.index("--out") + 1]
    open(os.path.join(out, "cs_bound.txt"), "w").write(bound + "\n")
