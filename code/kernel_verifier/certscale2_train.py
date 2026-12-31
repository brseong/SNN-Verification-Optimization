#!/usr/bin/env python3
"""Certified training at large target budgets, second study: a thin wrapper around train_surrogate_ttfs.py
(not modified) with a first-layer bound that is cheap for any budget and any input size.

    python certscale2_train.py --cs2-bound {knapsack,topk,topk-orig} <arguments of train_surrogate_ttfs.py>

Both bounds of the certified loss are evaluated by one routine (beta = 1, dense first layer):
  * the pixels of every input are grouped by spike time v once per step; for every v the sum of the n largest
    gains among the pixels firing at v (n = 0..delta) is a top-k over that group only (differentiable);
  * for a column t the pixels firing at v form one class: moved earlier (v > t, cost v - t, gain w+) or moved
    later (v <= t, cost t + 1 - v, gain w-) for the increase, and the mirrored gains for the decrease.  Classes
    whose cost exceeds delta do not exist.
      knapsack : 0/1 knapsack over the classes with their true costs and the shared budget delta
                 (= train_surrogate_ttfs.knapsack_first_bounds, the 'ball' table of the verifier);
      topk     : the same dynamic program with every cost set to 1, i.e. the sum of the delta largest
                 single-pixel changes (= the inline top-k bound of train_surrogate_ttfs.bound_forward).
    The knapsack is a dynamic program over the classes (costs 1..min(delta, T-1), earlier and later), batched
    over all columns and both directions.  `--cs2-selfcheck` compares both bounds with the original
    implementations in float64.  `--cs2-bound topk-orig` runs the trainer's own inline top-k bound unchanged
    (faster for small inputs; used for the N-MNIST top-k networks).
The wrapper passes `--cert-bound knapsack` to the trainer in both cases (it replaces the function), so the stored
meta says cert_bound=knapsack; the real bound is in the network name and in <out>/cs2_bound.txt.
"""
import os
import sys

import torch

import train_surrogate_ttfs as ts

_orig_kfb = ts.knapsack_first_bounds
MODE = {"bound": "knapsack"}


def class_tables(s, w, D, T):
    """(B, H, 2, T+1, D): the D largest gains (descending, zero-padded) among the pixels with s == v, for the
    positive parts (index 0) and the negative parts (index 1) of the weights; slot v = T is an empty class.
    The pixels of every input are grouped by spike time once; a class is gathered as a padded list of pixel
    indices (padding points to an extra zero-gain column, which cannot change a top-n sum of gains >= 0)."""
    B, N = s.shape
    H = w.shape[0]
    zc = torch.zeros(H, 1, dtype=w.dtype, device=w.device)
    G = (torch.cat([w.clamp(min=0), zc], 1), torch.cat([(-w).clamp(min=0), zc], 1))             # (H, N+1)
    order = torch.argsort(s, dim=1, stable=True)
    counts = torch.stack([(s == v).sum(1) for v in range(T)], 1)       # (B, T)
    starts = counts.cumsum(1) - counts
    out = [[], []]
    zero = torch.zeros(H, B, D, dtype=w.dtype, device=w.device)
    for v in range(T):
        nmax = int(counts[:, v].max())
        if nmax == 0:
            out[0].append(zero)
            out[1].append(zero)
            continue
        ar = torch.arange(nmax, device=s.device)[None]
        pos = (starts[:, v:v + 1] + ar).clamp(max=N - 1)
        idx = torch.where(ar < counts[:, v:v + 1], order.gather(1, pos), torch.full_like(pos, N))   # (B, nmax)
        k = min(D, nmax)
        for q in (0, 1):
            top = torch.topk(G[q][:, idx], k, dim=-1).values                                    # (H, B, k)
            out[q].append(top if k == D else torch.cat([top, zero[..., :D - k]], -1))
    out[0].append(zero)
    out[1].append(zero)
    return torch.stack([torch.stack(o, 2) for o in out], 2).transpose(0, 1)                     # (B, H, 2, T+1, D)


_idx_cache = {}


def _slots(T, c0, C, dev):
    """Class slots of the 2*c0 (column, direction) combinations.  For combination q = 2*t + dir (dir 0: increase,
    1: decrease) and cost c = 1..C: flat index into (2, T+1) of the class moved earlier (v = t + c, gain w+ for
    the increase) and of the class moved later (v = t + 1 - c, gain w- for the increase); empty slot if absent."""
    key = (T, c0, C, dev)
    if key not in _idx_cache:
        E = torch.empty(2 * c0, C, dtype=torch.long)
        L = torch.empty(2 * c0, C, dtype=torch.long)
        for t in range(c0):
            for d in (0, 1):
                for c in range(1, C + 1):
                    ve = t + c if t + c <= T - 1 else T
                    vl = t + 1 - c if (t + 1 - c >= 0 and t + 1 <= T - 1) else T
                    E[2 * t + d, c - 1] = d * (T + 1) + ve              # increase: w+ (sign 0); decrease: w- (sign 1)
                    L[2 * t + d, c - 1] = (1 - d) * (T + 1) + vl
        _idx_cache[key] = (E.to(dev), L.to(dev))
    return _idx_cache[key]


def cs2_first_bounds(s, w, tabs, ctabs, delta, conv=None):
    assert conv is None, "cs2 bounds: dense first layer only"
    Kl = tabs[0]
    T, c0 = Kl.shape[0], Kl.shape[1]
    B, H, D = s.shape[0], w.shape[0], delta
    V = torch.einsum("bnc,hn->bhc", Kl[s], w)
    C = min(delta, T - 1)                                              # largest cost of a single move
    TV = class_tables(s, w, D, T).reshape(B, H, 2 * (T + 1), D)
    E, L = _slots(T, c0, C, w.device)
    if MODE["bound"] == "topk":                                       # every cost 1: the delta largest changes
        vals = torch.cat([TV[:, :, E], TV[:, :, L]], dim=-1)          # (B, H, 2*c0, C, 2D)
        res = torch.topk(vals.reshape(B, H, 2 * c0, C * 2 * D), D, dim=-1).values.sum(-1)
    else:
        cum = torch.cat([torch.zeros_like(TV[..., :1]), TV.cumsum(-1)], -1)     # top-n sums, n = 0..D
        GE, GL = cum[:, :, E], cum[:, :, L]                           # (B, H, 2*c0, C, D+1)
        F = GE[..., 0, :]                                             # earlier class of cost 1: F[b] = top-b sum
        steps = [(1, GL[..., 0, :])] + [(c, g[..., c - 1, :]) for c in range(2, C + 1) for g in (GE, GL)]
        pad = torch.nn.functional.pad
        for k, (c, g) in enumerate(steps):
            nmax = D // c
            if k == len(steps) - 1:                                   # last class: only the full budget is read
                acc = F[..., -1]
                for n in range(1, nmax + 1):
                    acc = torch.maximum(acc, F[..., D - c * n] + g[..., n])
                F = acc[..., None]
                break
            acc = F
            for n in range(1, nmax + 1):                              # n items of this class
                acc = torch.maximum(acc, pad(F[..., :D + 1 - c * n] + g[..., n:n + 1], (c * n, 0), value=float("-inf")))
            F = acc
        res = F[..., -1]
    res = res.reshape(B, H, c0, 2)
    return V, res[..., 0], res[..., 1]


def selfcheck():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    import certscale_train as c1
    worst = 0.0
    for T, delta in ((5, 2), (5, 5), (5, 6), (8, 1), (8, 3), (8, 4), (8, 6), (8, 8), (8, 16)):
        w = torch.randn(7, 60, device=dev, dtype=torch.float64).requires_grad_()
        s = torch.randint(0, T, (5, 60), device=dev)
        s[0, :50] = T - 1                                              # an input with nearly empty classes
        tabs = tuple(t.double() for t in ts.stability_tables(T, 1.0, delta, T - 1, dev))
        ct = ts.cost_tables(T, delta, T - 1, dev)
        MODE["bound"] = "knapsack"
        b = cs2_first_bounds(s, w, tabs, ct, delta)
        a = _orig_kfb(s, w, tabs, ct, delta) if delta <= 6 else c1.fast_knapsack_first_bounds(s, w, tabs, ct, delta)
        dk = max(float((x - y).abs().max()) for x, y in zip(a, b))
        ga = torch.autograd.grad(a[1].sum() + 2 * a[2].sum(), w)[0]
        gb = torch.autograd.grad(b[1].sum() + 2 * b[2].sum(), w)[0]
        dg = float((ga - gb).abs().max())
        # top-k: compare the outputs of bound_forward (inline top-k) with the replaced function in top-k mode
        MODE["bound"] = "topk"
        ws = [w * 0.05, torch.randn(4, 7, device=dev, dtype=torch.float64)]
        ref = ts.bound_forward(s, ws, T, 1.0, 2.0, delta, tabs, bound="topk")
        ts.knapsack_first_bounds = cs2_first_bounds
        mine = ts.bound_forward(s, ws, T, 1.0, 2.0, delta, tabs, bound="knapsack", ctabs=ct)
        ts.knapsack_first_bounds = _orig_kfb
        dt = max(float((x - y).abs().max()) for x, y in zip(ref, mine))
        tk_up = cs2_first_bounds(s, w, tabs, ct, delta)
        assert bool((tk_up[1] >= b[1] - 1e-9).all()) and bool((tk_up[2] >= b[2] - 1e-9).all()), "top-k must dominate the knapsack"
        worst = max(worst, dk, dt, dg)
        print(f"T={T} delta={delta}: knapsack |cs2 - original| = {dk:.2e} (gradient {dg:.2e}); top-k |cs2 - inline| = {dt:.2e}; top-k >= knapsack ok",
              flush=True)
    assert worst < 1e-9
    print("selfcheck ok")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--cs2-selfcheck" in argv:
        selfcheck()
        sys.exit(0)
    i = argv.index("--cs2-bound")
    bound = argv[i + 1]
    argv = argv[:i] + argv[i + 2:]
    assert bound in ("knapsack", "topk", "topk-orig")
    if bound == "topk-orig":
        argv += ["--cert-bound", "topk"]
    else:
        MODE["bound"] = bound
        ts.knapsack_first_bounds = cs2_first_bounds
        argv += ["--cert-bound", "knapsack"]
    sys.argv = [sys.argv[0]] + argv
    ts.main()
    out = argv[argv.index("--out") + 1]
    open(os.path.join(out, "cs2_bound.txt"), "w").write(bound + "\n")
