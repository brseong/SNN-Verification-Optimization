#!/usr/bin/env python3
"""CROWN-style output bounds with knapsack concretisation (prototype, one hidden layer).

The interval step from the hidden to the output layer treats every hidden
neuron independently.  Here the output potentials are bounded instead by
linear functions of the first-layer potentials, as in CROWN:

  1. exact per-neuron bounds L(h,t) <= V(h,t) <= U(h,t) from the knapsack
     tables of KIB (the "intermediate bounds" of CROWN);
  2. every hidden indicator z(h,v) = 1[s(h) <= v] = OR_{t<v} 1[V(h,t) > theta]
     is enclosed between two affine functions of V(h,.)  (stable neurons are
     constants; unstable ones use the chord through (theta,0),(U,1) from
     below and the chord through (L,0),(theta,1) from above, or the
     constants 0 and 1, whichever is tighter at the clean input);
  3. V(o,u) = sum_h w(h,o) kappa(u - s(h)) is a linear combination of the
     indicators, so each output potential is bounded by an affine function
     of the first-layer potentials, hence of the input shifts;
  4. CONCRETISATION: the extreme of that affine function over the shared L1
     budget is a multiple-choice knapsack over input shifts -- the same
     dynamic program as KIB, solved exactly.  This step replaces the
     dual-norm concretisation of CROWN for Lp balls, and it is where the
     budget coupling between hidden neurons is kept.

The result is intersected with the interval bound, so it is never looser.

    python crown_kernel.py --validate 3000
    python crown_kernel.py --legacy-dir models/5_784_200_10 --results results/kernel_legacy_h200.json \
        --max-delta 4 --output results/crown_legacy_h200.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import ttfs_kernel as tk


def mckp_extremes(opts, G, A, B, ball):
    """Max and min over admissible shift choices of the total gain, for S objectives at once. G: (n_opt, S)."""
    ca, cb = tk.Net._costs(opts, ball)
    S = G.shape[1]
    cmax, cmin = np.zeros((A + 1, B + 1, S)), np.zeros((A + 1, B + 1, S))
    for i in range(opts.n_rank):
        nmax, nmin = cmax.copy(), cmin.copy()
        for o in range(opts.first[i], opts.first[i + 1]):
            a, b = int(ca[o]), int(cb[o])
            if a > A or b > B:
                continue
            np.maximum(nmax[a:, b:], cmax[:A + 1 - a, :B + 1 - b] + G[o], out=nmax[a:, b:])
            np.minimum(nmin[a:, b:], cmin[:A + 1 - a, :B + 1 - b] + G[o], out=nmin[a:, b:])
        cmax, cmin = nmax, nmin
    return cmax[A, B], cmin[A, B]


def mckp_min_argmin(opts, G, A, B, ball):
    """Minimum over admissible shift choices of the total gain for S objectives, with the minimising options.
    Returns (min (S,), list of S lists of option indices)."""
    ca, cb = tk.Net._costs(opts, ball)
    S = G.shape[1]
    cur = np.zeros((A + 1, B + 1, S))
    choice = np.full((opts.n_rank, A + 1, B + 1, S), -1, dtype=np.int32)
    for i in range(opts.n_rank):
        new = cur.copy()
        ch = choice[i]
        for o in range(opts.first[i], opts.first[i + 1]):
            a, b = int(ca[o]), int(cb[o])
            if a > A or b > B:
                continue
            cand = cur[:A + 1 - a, :B + 1 - b] + G[o]
            better = cand < new[a:, b:]
            new[a:, b:] = np.where(better, cand, new[a:, b:])
            ch[a:, b:][better] = o
        cur = new
    picks = []
    for sp in range(S):
        a, b, sel = A, B, []
        for i in range(opts.n_rank - 1, -1, -1):
            o = choice[i, a, b, sp]
            if o >= 0:
                sel.append(int(o))
                a -= int(ca[o])
                b -= int(cb[o])
        picks.append(sel)
    return cur[A, B], picks


def relaxations(P0, L, U, theta, c1, tol):
    """Affine enclosures of z(h,v), v = 1..c1-1:  z >= lo_k0 + lo_k1 . V(h,:),  z <= up_k0 + up_k1 . V(h,:)."""
    n1, c0 = P0.shape
    on, off = L > theta, U <= theta
    uns = ~on & ~off
    lo_k0, up_k0 = np.zeros((n1, c1)), np.zeros((n1, c1))
    lo_k1, up_k1 = np.zeros((n1, c1, c0)), np.zeros((n1, c1, c0))
    du = np.where(U - theta > tol, U - theta, np.inf)        # chord slope 1/du from below
    dl = np.where(theta - L > tol, theta - L, np.inf)        # chord slope 1/dl from above
    for v in range(1, c1):
        m = min(v, c0)
        any_on = on[:, :m].any(1)
        all_off = off[:, :m].all(1)
        mid = ~any_on & ~all_off
        lo_k0[any_on, v] = 1.0
        up_k0[any_on, v] = 1.0
        # lower: chord on the unstable time with the largest clean chord value, if the clean input fires
        val = np.where(uns[:, :m] & (P0[:, :m] > theta) & np.isfinite(du[:, :m]),
                       (P0[:, :m] - theta) / du[:, :m], -np.inf)
        tstar = val.argmax(1)
        use = mid & np.isfinite(val.max(1))
        h = np.nonzero(use)[0]
        a = 1.0 / du[h, tstar[h]]
        lo_k1[h, v, tstar[h]] = a
        lo_k0[h, v] = -theta * a
        # upper: constant 1 if the clean input fires; else sum of chords over unstable times if < 1 at clean
        clean_on = (P0[:, :m] > theta).any(1)
        chord_ok = (np.isfinite(dl[:, :m]) | ~uns[:, :m]).all(1)
        k1 = np.where(uns[:, :m], 1.0 / dl[:, :m], 0.0)
        k0 = np.where(uns[:, :m], -L[:, :m] / dl[:, :m], 0.0).sum(1)
        cv = k0 + (k1 * P0[:, :m]).sum(1)
        use_chord = mid & ~clean_on & chord_ok & (cv < 1.0)
        const_one = mid & ~use_chord
        up_k0[const_one, v] = 1.0
        hc = np.nonzero(use_chord)[0]
        up_k0[hc, v] = k0[hc]
        up_k1[hc, v, :m] = k1[hc]
    return lo_k0, lo_k1, up_k0, up_k1


def output_bounds(net, s, y, opts, P0, A, B, ball):
    """Bounds on V(o,u) for the region (A,B): lower for the prediction, upper for the competitors."""
    theta, beta = net.theta, net.beta
    c1 = net.cols[1]
    W2 = net.W[1]
    n_out, n1 = W2.shape
    Smax, Smin = net._tables(opts, A, B, ball, keep_all=False)
    U = P0 + Smax[A, B] + net.eps[0]
    L = P0 + Smin[A, B] - net.eps[0]
    # interval bounds (as in Net._certify)
    lo = net._spike(U[None])[0]
    hi = net._spike(L[None])[0]
    Fmax, Fmin = net.KMAX[1][lo, hi], net.KMIN[1][lo, hi]
    up_ibp = net.Wpos[1] @ Fmax + net.Wneg[1] @ Fmin
    lo_ibp = net.Wpos[1] @ Fmin + net.Wneg[1] @ Fmax
    # gamma(u,v): kappa(u - s) = sum_v gamma(u,v) z_v
    gam = np.zeros((c1, c1))
    for u in range(c1):
        gam[u, u] = 1.0
        for v in range(u):
            gam[u, v] = beta ** (u - v) - beta ** (u - v - 1)
    lo_k0, lo_k1, up_k0, up_k1 = relaxations(P0, L, U, theta, c1, tol=1e-6 * theta)
    specs = [(y, u, -1) for u in range(1, c1)] + [(o, u, +1) for o in range(n_out) if o != y for u in range(1, c1)]
    S = len(specs)
    C = np.stack([W2[o][:, None] * gam[u][None, :] for o, u, _ in specs])        # (S, n1, c1)
    sign = np.array([d for _, _, d in specs])[:, None, None]
    use_up = (C * sign) > 0                                                        # upper relaxation needed
    k0 = np.where(use_up, up_k0[None], lo_k0[None])                                 # (S, n1, c1)
    k1 = np.where(use_up[..., None], up_k1[None], lo_k1[None])                      # (S, n1, c1, c0)
    C[:, :, 0] = 0.0                                                                # z(h,0) = 0
    const = (C * k0).sum((1, 2))
    coefV = np.einsum("shv,shvt->sht", C, k1)                                       # (S, n1, c0)
    const = const + np.einsum("sht,ht->s", coefV, P0)
    G = np.einsum("ph,sht,pt->ps", net.W1T[opts.pix], coefV, opts.dK)               # (n_opt, S)
    gmax, gmin = mckp_extremes(opts, G, A, B, ball)
    up_c = np.full((n_out, c1), -np.inf)
    lo_c = np.full((n_out, c1), np.inf)
    up_c[:, 0] = 0.0
    lo_c[:, 0] = 0.0
    for i, (o, u, d) in enumerate(specs):
        if d > 0:
            up_c[o, u] = const[i] + gmax[i]
        else:
            lo_c[o, u] = const[i] + gmin[i]
    up = np.minimum(up_ibp, np.where(np.isfinite(up_c), up_c, np.inf))
    low = np.maximum(lo_ibp, np.where(np.isfinite(lo_c), lo_c, -np.inf))
    return up, low, up_ibp, lo_ibp


def output_bounds_alpha(net, s, y, opts, P0, A, B, ball, iters=25, lr=0.3):
    """As output_bounds, but the slopes of the relaxations of unstable hidden neurons are optimised per
    objective by projected sign-supergradient ascent (the analogue of alpha-CROWN).  Every iterate is a sound
    bound, because any slope in the admissible range gives a valid enclosure and the knapsack is solved
    exactly; the best iterate is kept."""
    theta, beta = net.theta, net.beta
    c1 = net.cols[1]
    W2 = net.W[1]
    n_out, n1 = W2.shape
    c0 = P0.shape[1]
    Smax, Smin = net._tables(opts, A, B, ball, keep_all=False)
    U = P0 + Smax[A, B] + net.eps[0]
    L = P0 + Smin[A, B] - net.eps[0]
    lo = net._spike(U[None])[0]
    hi = net._spike(L[None])[0]
    Fmax, Fmin = net.KMAX[1][lo, hi], net.KMIN[1][lo, hi]
    up_ibp = net.Wpos[1] @ Fmax + net.Wneg[1] @ Fmin
    lo_ibp = net.Wpos[1] @ Fmin + net.Wneg[1] @ Fmax
    gam = np.zeros((c1, c1))
    for u in range(c1):
        gam[u, u] = 1.0
        for v in range(u):
            gam[u, v] = beta ** (u - v) - beta ** (u - v - 1)
    tol = 1e-6 * theta
    on, off = L > theta, U <= theta
    uns = ~on & ~off
    du = np.where(U - theta > tol, U - theta, np.inf)
    dl = np.where(theta - L > tol, theta - L, np.inf)
    # per (h, v): exact constants, lower chord (t*, a0), upper chord sum (ck0, ck1)
    const_val = np.full((n1, c1), np.nan)
    has_lo = np.zeros((n1, c1), bool); tstar = np.zeros((n1, c1), int); a0 = np.zeros((n1, c1))
    has_up = np.zeros((n1, c1), bool); ck0 = np.zeros((n1, c1)); ck1 = np.zeros((n1, c1, c0))
    init_lo = np.zeros((n1, c1)); init_up = np.zeros((n1, c1))
    const_val[:, 0] = 0.0
    for v in range(1, c1):
        m = min(v, c0)
        any_on = on[:, :m].any(1); all_off = off[:, :m].all(1)
        const_val[any_on, v] = 1.0
        const_val[all_off & ~any_on, v] = 0.0
        mid = ~any_on & ~all_off
        val = np.where(uns[:, :m] & np.isfinite(du[:, :m]), (P0[:, :m] - theta) / du[:, :m], -np.inf)
        ts = val.argmax(1)
        ok = mid & np.isfinite(val.max(1))
        has_lo[:, v] = ok; tstar[:, v] = ts
        a0[ok, v] = 1.0 / du[np.nonzero(ok)[0], ts[ok]]
        init_lo[:, v] = (ok & (val.max(1) > 0)).astype(float)
        chord_ok = (np.isfinite(dl[:, :m]) | ~uns[:, :m]).all(1)
        k1 = np.where(uns[:, :m], 1.0 / dl[:, :m], 0.0)
        k0 = np.where(uns[:, :m], -L[:, :m] / dl[:, :m], 0.0).sum(1)
        cv = k0 + (k1 * P0[:, :m]).sum(1)
        okc = mid & chord_ok
        has_up[:, v] = okc; ck0[okc, v] = k0[okc]; ck1[okc, v, :m] = k1[okc]
        init_up[:, v] = (okc & ~(P0[:, :m] > theta).any(1) & (cv < 1.0)).astype(float)
    # objectives: minimise sgn * V(o,u);  sgn = +1 lower bound for the prediction, -1 upper bound for competitors
    specs = [(y, u, +1) for u in range(1, c1)] + [(o, u, -1) for o in range(n_out) if o != y for u in range(1, c1)]
    S = len(specs)
    C = np.stack([sg * W2[o][:, None] * gam[u][None, :] for o, u, sg in specs])     # (S, n1, c1)
    C[:, :, 0] = 0.0
    pos = C > 0
    is_const = ~np.isnan(const_val)[None] & np.ones((S, 1, 1), bool)
    lo_var = pos & has_lo[None] & ~is_const
    up_var = ~pos & (C != 0) & has_up[None] & ~is_const
    alpha = np.where(lo_var, init_lo[None], np.where(up_var, init_up[None], 0.0))
    cv_const = np.nan_to_num(const_val, nan=0.0)
    # mid neurons without an admissible chord: lower 0, upper 1
    fallback = np.where(~is_const & ~lo_var & ~up_var & (C != 0), np.where(pos, 0.0, 1.0), 0.0)
    WP = net.W1T[opts.pix]
    best = np.full(S, -np.inf)
    hh = np.arange(n1)[None, :, None]
    for it in range(iters + 1):
        k0 = np.where(is_const, cv_const[None], 0.0) + fallback
        k0 = k0 + np.where(lo_var, -theta * alpha * a0[None], 0.0)
        k0 = k0 + np.where(up_var, (1.0 - alpha) + alpha * ck0[None], 0.0)
        k1 = np.zeros((S, n1, c1, c0))
        sidx, hidx, vidx = np.nonzero(lo_var)
        k1[sidx, hidx, vidx, tstar[hidx, vidx]] = alpha[sidx, hidx, vidx] * a0[hidx, vidx]
        k1 += np.where(up_var[..., None], alpha[..., None] * ck1[None], 0.0)
        coefV = np.einsum("shv,shvt->sht", C, k1)
        const = (C * k0).sum((1, 2)) + np.einsum("sht,ht->s", coefV, P0)
        G = np.einsum("ph,sht,pt->ps", WP, coefV, opts.dK)
        gmin, picks = mckp_min_argmin(opts, G, A, B, ball)
        val = const + gmin
        best = np.maximum(best, val)
        if it == iters:
            break
        # supergradient w.r.t. alpha at the minimiser
        Vstar = np.repeat(P0[None], S, axis=0)
        for sp, sel in enumerate(picks):
            for o in sel:
                Vstar[sp] += net.W1T[opts.pix[o]][:, None] * opts.dK[o][None, :]
        Vt = np.take_along_axis(Vstar[:, :, None, :], tstar[None, :, :, None].repeat(S, 0), axis=3)[..., 0]
        g_lo = C * a0[None] * (Vt - theta)
        cs = ck0[None] + np.einsum("shvt,sht->shv", np.broadcast_to(ck1[None], (S, n1, c1, c0)), Vstar)
        g_up = C * (cs - 1.0)
        g = np.where(lo_var, g_lo, 0.0) + np.where(up_var, g_up, 0.0)
        step = lr * (0.85 ** it)
        alpha = np.clip(alpha + step * np.sign(g), 0.0, 1.0)
    up_c = up_ibp.copy(); lo_c = lo_ibp.copy()
    for i, (o, u, sg) in enumerate(specs):
        if sg > 0:
            lo_c[o, u] = max(lo_c[o, u], best[i])
        else:
            up_c[o, u] = min(up_c[o, u], -best[i])
    return up_c, lo_c, up_ibp, lo_ibp


def certify_from(net, up, low, y, slack):
    e = net._spike((up + slack)[None])[0]          # earliest possible output spikes
    l_y = int(net._spike((low[y] - slack)[None])[0])  # latest possible spike of the prediction
    ok = True
    for o in range(up.shape[0]):
        if o == y:
            continue
        ok &= bool(l_y < e[o]) if o < y else bool(l_y <= e[o])
    return ok


def crown_root_certificate(net, s, y, delta, mode="split", alpha_iters=0):
    """(certified by CROWN+knapsack, certified by intervals) at the root of the search."""
    assert net.L == 2, "prototype: one hidden layer"
    s = np.asarray(s)
    opts = net.options(s, delta)
    P0 = net.W[0] @ net.Kl[0][s]
    slack = net.eps[1] + 1e-6 * net.theta
    c_ok = i_ok = True
    for A, B in net._splits(delta, mode):
        if alpha_iters:
            up, low, up_ibp, lo_ibp = output_bounds_alpha(net, s, y, opts, P0, A, B, mode == "ball", iters=alpha_iters)
        else:
            up, low, up_ibp, lo_ibp = output_bounds(net, s, y, opts, P0, A, B, mode == "ball")
        c_ok &= certify_from(net, up, low, y, slack)
        i_ok &= certify_from(net, up_ibp, lo_ibp, y, net.eps[1])
    return c_ok, i_ok


def validate(trials, seed, alpha_iters=0):
    from kernel_validate import all_shifts
    rng = np.random.default_rng(seed)
    st = {"trials": 0, "robust": 0, "crown": 0, "interval": 0, "interval_not_crown": 0}
    for _ in range(trials):
        T = int(rng.integers(5, 9))
        beta = float(rng.choice([1.0, 0.9, 0.7, 0.5]))
        delta = int(rng.integers(1, 4))
        N, n1 = int(rng.integers(4, 8)), int(rng.integers(3, 7))
        scale = float(rng.choice([0.5, 1.0, 2.0]))
        W = [rng.normal(0.15, scale, size=(n1, N)), rng.normal(0.15, scale, size=(3, n1))]
        net = tk.Net(W, T, beta, theta=1.0)
        s = rng.integers(0, T, size=N)
        y = int(net.predict(s)[0])
        robust = bool((net.predict(s[None] + all_shifts(s, T, delta)) == y).all())
        for mode in ("split", "ball"):
            c, i = crown_root_certificate(net, s, y, delta, mode, alpha_iters)
            assert robust or not c, "CROWN certificate for a non-robust instance"
            assert c or not i, "interval certificate not covered"
        st["trials"] += 1
        st["robust"] += robust
        st["crown"] += c
        st["interval"] += i
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--net", type=str, default=None)
    ap.add_argument("--legacy-dir", type=str, default=None)
    ap.add_argument("--legacy-T", type=int, default=5)
    ap.add_argument("--results", type=str, default=None)
    ap.add_argument("--max-delta", type=int, default=4)
    ap.add_argument("--alpha-iters", type=int, default=0, help="slope optimisation steps (0: heuristic slopes)")
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()
    if args.validate:
        print(json.dumps(validate(args.validate, args.seed, args.alpha_iters)))
        return
    net = tk.load_net(args.net) if args.net else tk.load_legacy(args.legacy_dir, args.legacy_T)
    res = json.load(open(args.results))
    cfg = res["config"]
    x = (tk.load_npz_times(cfg["npz"], cfg.get("split", "test"))[0] if cfg.get("npz")
         else tk.load_times(cfg.get("dataset", "mnist"), cfg.get("split", "test"), net.T)[0])
    out = {d: {"robust": 0, "crown": 0, "interval": 0, "time_s": []} for d in range(1, args.max_delta + 1)}
    for r in res["rows"]:
        s, y = x[r["idx"]], r["pred"]
        for d in range(1, args.max_delta + 1):
            if r["bnb"].get(str(d), {}).get("verdict") != "robust":
                continue
            t0 = time.perf_counter()
            c, i = crown_root_certificate(net, s, y, d, alpha_iters=args.alpha_iters)
            out[d]["time_s"].append(time.perf_counter() - t0)
            out[d]["robust"] += 1
            out[d]["crown"] += c
            out[d]["interval"] += i
            assert i == bool(r["root_coupled"][str(d)]), "interval certificate differs from the stored one"
    for d, v in out.items():
        t = v.pop("time_s")
        v["mean_time_s"] = float(np.mean(t)) if t else None
        print(f"Delta={d}: robust {v['robust']}, root certified: interval {v['interval']}, CROWN+knapsack {v['crown']}, "
              f"mean time {v['mean_time_s'] if v['mean_time_s'] is None else round(v['mean_time_s'], 3)} s", flush=True)
    if args.output:
        json.dump({"config": vars(args), "by_delta": out}, open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()
