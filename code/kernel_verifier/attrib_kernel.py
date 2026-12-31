#!/usr/bin/env python3
"""Attribution bound for the layers after the first (prototype).

A perturbation in a budget region (A, B) moves a set J of single-pixel options
with total cost sum_j c_j <= D = A + B.  If a neuron needs a potential change
larger than m to change its spike time, and the change is bounded by a sum of
per-option terms g_j, then some option j in J carries g_j > c_j * m / D
(weighted pigeonhole).  Every spike-time change is therefore attributed to at
least one moved option, and the change of a next-layer potential is bounded by
a sum over the moved options of what the neurons attributed to each of them
can contribute.  That sum is again a multiple-choice knapsack over options,
solved exactly by the same DP as the first layer.  Neurons that can change
under (almost) any option are kept in a "fragile" set and counted once with
their full interval contribution, so the bound is never weaker than the
interval step (fragile set = all neurons gives the interval step exactly).

The bound is applied layer after layer: attributions of layer l+1 neurons are
derived from the per-option bounds of layer l+1 potentials.

    python attrib_kernel.py --net models_kernel/if_T5_h200/net.npz \
        --results results/kernel_if_T5_h200.json --deltas 2 3 4 --oracle --output results/attrib_if_T5_h200.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import ttfs_kernel as tk

TAUS = (1.01, 0.5, 0.2, 0.1, 0.05, 0.02)


def mckp(opts, sel, ca, cb, A, B, gain, sense):
    """max (sense > 0) or min of sum_j gain[j] over option sets with at most one option per pixel and
    early/late costs at most (A, B).  gain: (len(sel), F) -> (F,)."""
    F = gain.shape[1]
    cur = np.zeros((A + 1, B + 1, F))
    ranks = opts.rank[sel]
    order = np.argsort(ranks, kind="stable")
    bounds = np.flatnonzero(np.diff(ranks[order])) + 1
    op = np.maximum if sense > 0 else np.minimum
    for grp in np.split(order, bounds):
        new = cur.copy()
        for k in grp:
            a, b = int(ca[sel[k]]), int(cb[sel[k]])
            op(new[a:, b:], cur[:A + 1 - a, :B + 1 - b] + gain[k], out=new[a:, b:])
        cur = new
    return cur[A, B]


def attribute(theta, V0, s0, Cp, Cn, Fp, Fn, c, D, eps):
    """Which options can be blamed for an earlier (E) or later (Lt) spike of each neuron.
    V0 (n, cl) reference potentials, s0 reference spikes, Cp/Cn (m, n, cl) per-option bounds on the
    upward/downward change, Fp/Fn (n, cl) the part not attributed to options.  Returns E, Lt (m, n) and
    the neurons that must be treated as fragile."""
    n, cl = V0.shape
    crossed = s0 <= cl
    t0 = np.where(crossed, s0 - 1, cl)
    before = np.arange(cl)[None, :] < t0[:, None]
    need_e = theta - V0 - Fp - 2 * eps
    frag = (before & (need_e <= 0)).any(axis=1)
    E = ((Cp * D >= c[:, None, None] * np.maximum(need_e, 0)[None]) & before[None]).any(axis=2)
    tc = np.minimum(t0, cl - 1)
    rows = np.arange(n)
    need_l = V0[rows, tc] - theta + Fn[rows, tc] - 2 * eps
    frag |= crossed & (need_l <= 0)
    Lt = crossed[None] & (-Cn[:, rows, tc] * D >= c[:, None] * np.maximum(need_l, 0)[None])
    return E, Lt, frag


def contributions(net, l, s0, lo, hi):
    """Largest upward / downward change of every layer-(l+1) potential caused by neuron h of layer l
    moving from s0[h] to an earlier time in [lo, s0) or a later time in (s0, hi].
    Returns pe, pl (>= 0) and ne, nl (<= 0), each (n_next, n, c_next)."""
    K = net.Kl[l]
    k0 = K[s0]
    has_e, has_l = lo < s0, hi > s0
    e_hi = np.maximum(s0 - 1, lo)
    l_lo = np.minimum(s0 + 1, hi)
    dmax_e = np.where(has_e[:, None], net.KMAX[l][lo, e_hi] - k0, 0.0)
    dmin_e = np.where(has_e[:, None], net.KMIN[l][lo, e_hi] - k0, 0.0)
    dmax_l = np.where(has_l[:, None], net.KMAX[l][l_lo, hi] - k0, 0.0)
    dmin_l = np.where(has_l[:, None], net.KMIN[l][l_lo, hi] - k0, 0.0)
    Wp, Wn = net.Wpos[l][:, :, None], net.Wneg[l][:, :, None]
    pe = np.maximum(Wp * dmax_e[None] + Wn * dmin_e[None], 0.0)
    pl = np.maximum(Wp * dmax_l[None] + Wn * dmin_l[None], 0.0)
    ne = np.minimum(Wp * dmin_e[None] + Wn * dmax_e[None], 0.0)
    nl = np.minimum(Wp * dmin_l[None] + Wn * dmax_l[None], 0.0)
    return pe, pl, ne, nl


def separated(lo, hi, y):
    hy = hi[y]
    ok = True
    if y > 0:
        ok &= bool((hy < lo[:y]).all())
    if y + 1 < len(lo):
        ok &= bool((hy <= lo[y + 1:]).all())
    return ok


def region_bounds(net, P, opts, sel, ca, cb, A, B, up1, dn1, tau, stats=None, trace=None):
    """Output-layer spike-time bounds (lo, hi) for one budget region with the attribution bound at every
    layer after the first (intersected with the interval step)."""
    D = A + B
    m = len(sel)
    c = (ca[sel] + cb[sel]).astype(np.float64)
    G = net.W1T[opts.pix[sel]][:, :, None] * opts.dK[sel][:, None, :]          # (m, n1, c0)
    V0, eps = P, net.eps[0]
    s0 = net._spike(V0[None])[0]
    lo = net._spike((P + up1)[None] + eps)[0]
    hi = net._spike((P + dn1)[None] - eps)[0]
    Cp, Cn = np.maximum(G, 0.0), np.minimum(G, 0.0)
    Fp = Fn = np.zeros_like(V0)
    if trace is not None:
        trace.append((lo.copy(), hi.copy()))
    for l in range(1, net.L):
        E, Lt, frag = attribute(net.theta, V0, s0, Cp, Cn, Fp, Fn, c, D, eps)
        changeable = (lo < s0) | (hi > s0)
        E &= changeable[None]
        Lt &= changeable[None]
        deg = (E | Lt).sum(axis=0) / max(m, 1)
        S = frag | (deg > tau)
        if stats is not None:
            stats.setdefault("frag", []).append(int((S & changeable).sum()))
            stats.setdefault("changeable", []).append(int(changeable.sum()))
        pe, pl, ne, nl = contributions(net, l, s0, lo, hi)
        n_next, _, c_next = pe.shape
        Fp = np.maximum(pe, pl)[:, S].sum(axis=1)
        Fn = np.minimum(ne, nl)[:, S].sum(axis=1)
        keep = ~S
        Ef, Lf = E[:, keep].astype(np.float64), Lt[:, keep].astype(np.float64)
        nk, F = int(keep.sum()), n_next * c_next

        def flat(a):
            return a[:, keep].transpose(1, 0, 2).reshape(nk, F)
        Cp = Ef @ flat(pe) + Lf @ flat(pl)
        Cn = Ef @ flat(ne) + Lf @ flat(nl)
        Up = mckp(opts, sel, ca, cb, A, B, Cp, +1).reshape(n_next, c_next)
        Dn = mckp(opts, sel, ca, cb, A, B, Cn, -1).reshape(n_next, c_next)
        Cp, Cn = Cp.reshape(m, n_next, c_next), Cn.reshape(m, n_next, c_next)
        V1 = net.W[l] @ net.Kl[l][s0]
        Fmax, Fmin = net.KMAX[l][lo, hi], net.KMIN[l][lo, hi]
        Imax = net.Wpos[l] @ Fmax + net.Wneg[l] @ Fmin
        Imin = net.Wpos[l] @ Fmin + net.Wneg[l] @ Fmax
        Vmax = np.minimum(V1 + Fp + Up, Imax)
        Vmin = np.maximum(V1 + Fn + Dn, Imin)
        eps = net.eps[l]
        lo = net._spike(Vmax[None] + eps)[0]
        hi = net._spike(Vmin[None] - eps)[0]
        V0, s0 = V1, net._spike(V1[None])[0]
        if trace is not None:
            trace.append((lo.copy(), hi.copy()))
    return lo, hi


def attrib_root(net, s, y, delta, taus=TAUS, mode="split", stats=None):
    """True iff the attribution bound certifies every region of the cover for some fragile threshold."""
    s = np.asarray(s)
    opts = net.options(s, delta)
    P0 = net.W[0] @ net.Kl[0][s]
    ball = mode == "ball"
    ca, cb = net._costs(opts, ball)
    for A, B in net._splits(delta, mode):
        sel = np.nonzero((ca <= A) & (cb <= B))[0]
        Smax, Smin = net._tables(opts, A, B, ball, keep_all=False)
        up1, dn1 = Smax[A, B], Smin[A, B]
        ok = False
        for tau in taus:
            lo, hi = region_bounds(net, P0, opts, sel, ca, cb, A, B, up1, dn1, tau, stats)
            if separated(lo, hi, y):
                ok = True
                if stats is not None:
                    stats.setdefault("tau", []).append(tau)
                break
        if not ok:
            return False
    return True


def oracle_root(net, s, y, delta, mode="split"):
    """Exact per-(neuron, time) output-potential extremes over every perturbation of each region
    (delta <= 2), then the same separation test: the best any per-potential bound can do."""
    assert delta <= 2
    s = np.asarray(s)
    opts = net.options(s, delta)
    P0 = net.W[0] @ net.Kl[0][s]
    ball = mode == "ball"
    ca, cb = net._costs(opts, ball)
    G = net.W1T[opts.pix][:, :, None] * opts.dK[:, None, :]
    unit = np.nonzero(np.abs(opts.off) == 1)[0]
    iu, ju = np.triu_indices(len(unit), 1)
    keep = opts.rank[unit][iu] != opts.rank[unit][ju]
    iu, ju = unit[iu[keep]], unit[ju[keep]]
    for A, B in net._splits(delta, mode):
        V1 = [P0[None]]
        one = np.nonzero((ca <= A) & (cb <= B))[0]
        V1.append(P0[None] + G[one])
        if delta == 2:
            ok = (ca[iu] + ca[ju] <= A) & (cb[iu] + cb[ju] <= B)
            for c0 in range(0, int(ok.sum()), 20000):
                a_, b_ = iu[ok][c0:c0 + 20000], ju[ok][c0:c0 + 20000]
                V1.append(P0[None] + G[a_] + G[b_])
        Vmax = Vmin = None
        for V in V1:
            sp = net._spike(V)
            for l in range(1, net.L):
                U = net.W[l] @ net.Kl[l][sp]
                if l < net.L - 1:
                    sp = net._spike(U)
            Vmax = U.max(0) if Vmax is None else np.maximum(Vmax, U.max(0))
            Vmin = U.min(0) if Vmin is None else np.minimum(Vmin, U.min(0))
        eps = net.eps[net.L - 1]
        lo = net._spike(Vmax[None] + eps)[0]
        hi = net._spike(Vmin[None] - eps)[0]
        if not separated(lo, hi, y):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", type=str, default=None)
    ap.add_argument("--legacy-dir", type=str, default=None)
    ap.add_argument("--legacy-T", type=int, default=5)
    ap.add_argument("--results", type=str, required=True)
    ap.add_argument("--deltas", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--max-inputs", type=int, default=50)
    ap.add_argument("--output", type=str, required=True)
    args = ap.parse_args()
    net = tk.load_net(args.net) if args.net else tk.load_legacy(args.legacy_dir, args.legacy_T)
    res = json.load(open(args.results))
    cfg = res["config"]
    if cfg.get("npz"):
        x, _ = tk.load_npz_times(cfg["npz"], cfg.get("split", "test"))
    else:
        x, _ = tk.load_times(cfg.get("dataset", "mnist"), cfg.get("split", "test"), net.T)
    out = {"config": vars(args), "rows": []}
    for r in res["rows"][:args.max_inputs]:
        s, y = x[r["idx"]], r["pred"]
        row = {"idx": r["idx"]}
        for d in args.deltas:
            k = str(d)
            v = r["bnb"].get(k, {}).get("verdict", "missing")
            st = {}
            t0 = time.perf_counter()
            a = attrib_root(net, s, y, d, stats=st) if v == "robust" else None
            ta = time.perf_counter() - t0
            o = oracle_root(net, s, y, d) if (args.oracle and d <= 2 and v == "robust") else None
            row[k] = {"verdict": v, "bcibp": bool(r["root_coupled"].get(k, False)), "attrib": a, "oracle": o,
                      "attrib_s": ta, "frag": st.get("frag"), "changeable": st.get("changeable"),
                      "tau": st.get("tau")}
        out["rows"].append(row)
        print(r["idx"], " ".join(f"d{d}:{row[str(d)]['verdict'][:3]} b={int(row[str(d)]['bcibp'])} "
                                 f"a={row[str(d)]['attrib']} o={row[str(d)]['oracle']} "
                                 f"{row[str(d)]['attrib_s']:.2f}s" for d in args.deltas), flush=True)
    summ = {}
    for d in args.deltas:
        k = str(d)
        rob = [q[k] for q in out["rows"] if q[k]["verdict"] == "robust"]
        summ[k] = {"robust": len(rob), "bcibp": sum(q["bcibp"] for q in rob), "attrib": sum(bool(q["attrib"]) for q in rob),
                   "oracle": (sum(bool(q["oracle"]) for q in rob) if args.oracle and d <= 2 else None),
                   "attrib_s_mean": float(np.mean([q["attrib_s"] for q in rob])) if rob else None}
    out["summary"] = summ
    print(json.dumps(summ))
    json.dump(out, open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------- search with the attribution bound
def node_certified(net, P, opts, ca, cb, i0, a, b, Smax, Smin, y, taus=TAUS):
    """Attribution bound for the subtree that may still shift pixels of rank >= i0 with budget (a, b)."""
    lo_opt = opts.first[i0]
    idx = np.arange(lo_opt, len(opts.pix))
    sel = idx[(ca[idx] <= a) & (cb[idx] <= b)]
    if len(sel) == 0:
        return True
    up1, dn1 = Smax[i0, a, b], Smin[i0, a, b]
    for tau in taus:
        lo, hi = region_bounds(net, P, opts, sel, ca, cb, a, b, up1, dn1, tau)
        if separated(lo, hi, y):
            return True
    return False


def verify(net, s, y, delta, use_attrib=True, attrib_min_r=2, mode="split", time_limit=None, chunk=2048,
           taus=TAUS):
    """ttfs_kernel.Net.verify (branch and bound) plus the attribution bound at every recursion node with
    remaining budget >= attrib_min_r that the interval step did not prune."""
    s = np.asarray(s)
    tic = time.perf_counter()
    st = {"nodes": 0, "candidates": 1, "bound_calls": 0, "pruned": 0, "attrib_calls": 0, "attrib_pruned": 0,
          "attrib_s": 0.0, "nodes_by_r": {}, "attrib_by_r": {}, "exact_checks": 0, "exact_flips": 0}
    opts = net.options(s, delta)
    P0 = net.W[0] @ net.Kl[0][s]
    ball = mode == "ball"
    ca, cb = net._costs(opts, ball)
    W1T, R = net.W1T, opts.n_rank
    opt_idx = np.arange(len(opts.pix))

    def check_time():
        if time_limit is not None and time.perf_counter() - tic > time_limit:
            raise tk.Timeout

    def try_attrib(P, i0, a, b, Smax, Smin):
        r = a + b
        if not use_attrib or r < attrib_min_r:
            return False
        t0 = time.perf_counter()
        ok = node_certified(net, P, opts, ca, cb, i0, a, b, Smax, Smin, y, taus)
        st["attrib_s"] += time.perf_counter() - t0
        st["attrib_calls"] += 1
        k = str(r)
        st["attrib_by_r"][k] = st["attrib_by_r"].get(k, 0) + int(ok)
        st["attrib_pruned"] += int(ok)
        return ok

    def rec(P, i0, a, b, path, Smax, Smin):
        st["nodes"] += 1
        k = str(a + b)
        st["nodes_by_r"][k] = st["nodes_by_r"].get(k, 0) + 1
        check_time()
        if try_attrib(P, i0, a, b, Smax, Smin):
            return None
        lo_r, hi_r = i0 + 1, R
        while lo_r < hi_r:
            mid = (lo_r + hi_r) // 2
            st["bound_calls"] += 1
            if net._certify((P + Smax[mid, a, b])[None], (P + Smin[mid, a, b])[None], y)[0]:
                hi_r = mid
            else:
                lo_r = mid + 1
        r_end = hi_r
        sel = opt_idx[opts.first[i0]:opts.first[r_end]]
        sel = sel[(ca[sel] <= a) & (cb[sel] <= b)]
        for c0 in range(0, len(sel), chunk):
            idx = sel[c0:c0 + chunk]
            Pc = P[None] + W1T[opts.pix[idx]][:, :, None] * opts.dK[idx][:, None, :]
            pred, _, flag = net._from_hidden_flag(Pc)
            for j in np.nonzero(flag)[0]:
                sj = s.copy()
                for pp, dd in path:
                    sj[pp] += dd
                sj[opts.pix[idx[j]]] += opts.off[idx[j]]
                ex = net.exact_predict(sj)
                st["exact_checks"] += 1
                st["exact_flips"] += int(ex != pred[j])
                pred[j] = ex
            st["candidates"] += len(idx)
            bad = np.nonzero(pred != y)[0]
            if len(bad):
                o = int(idx[bad[0]])
                return path + [(int(opts.pix[o]), int(opts.off[o]))]
            a2, b2 = a - ca[idx], b - cb[idx]
            todo = np.nonzero(a2 + b2 > 0)[0]
            if len(todo):
                nxt = opts.rank[idx[todo]] + 1
                st["bound_calls"] += len(todo)
                cert = net._certify(Pc[todo] + Smax[np.minimum(nxt, R), a2[todo], b2[todo]],
                                    Pc[todo] + Smin[np.minimum(nxt, R), a2[todo], b2[todo]], y)
                st["pruned"] += int(cert.sum())
                todo = todo[~cert]
            for j in todo:
                o = int(idx[j])
                if opts.rank[o] + 1 >= R:
                    continue
                w = rec(Pc[j], int(opts.rank[o]) + 1, int(a2[j]), int(b2[j]),
                        path + [(int(opts.pix[o]), int(opts.off[o]))], Smax, Smin)
                if w is not None:
                    return w
        return None

    witness, verdict = None, "robust"
    try:
        for A, B in net._splits(delta, mode):
            t0 = time.perf_counter()
            Smax, Smin = net._tables(opts, A, B, ball, keep_all=True)
            st["table_s"] = st.get("table_s", 0.0) + time.perf_counter() - t0
            if net._certify((P0 + Smax[0, A, B])[None], (P0 + Smin[0, A, B])[None], y)[0]:
                continue
            check_time()
            witness = rec(P0, 0, A, B, [], Smax, Smin)
            if witness is not None:
                break
        if witness is not None:
            adv = s.copy()
            for p, d in witness:
                adv[p] += d
            assert sum(abs(d) for _, d in witness) <= delta and net.exact_predict(adv) != y
            verdict = "not_robust"
    except tk.Timeout:
        verdict = "timeout"
    st.update(verdict=verdict, witness=witness, time_s=time.perf_counter() - tic)
    return st
