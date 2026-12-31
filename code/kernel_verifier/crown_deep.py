#!/usr/bin/env python3
"""CROWN-style bounds with knapsack concretisation for TTFS networks with any number of hidden layers.

Generalises crown_kernel.py (one hidden layer) by standard CROWN back-substitution.  Notation: layer 1 is
the first hidden layer, layer L the output; V_l(n,t) is the potential of neuron n of layer l on its live
columns t < cols[l-1] (ttfs_kernel.Net.cols), and z_l(n,v) = 1[s_l(n) <= v] = OR_{t<v} 1[V_l(n,t) > theta]
its spike indicator.

  1. Layer 1: exact per-(neuron, time) bounds from the multiple-choice-knapsack tables of KIB.
  2. Layer l >= 2: the interval step of the verifier (spike-time intervals of layer l-1, Net._certify) gives
     L_ibp <= V_l <= U_ibp.  For every (n,t) that the interval step leaves unstable (L <= theta < U) the
     bound below is computed and intersected with the interval bound.  The result is the intermediate
     bound used for the relaxations of the next layer.
  3. Back-substitution.  V_l(n,t) = sum_m W[n,m] sum_{v<=t} gamma(t,v) z_{l-1}(m,v), with
     gamma(t,v) = K[v,t] - K[v+1,t] (any fixed kernel; gamma = identity for integrate-and-fire).  Every
     indicator z_k(m,v) is enclosed between two affine functions of V_k(m, t<v), valid on the box of the
     intermediate bounds:
       stable:   z = 1 if some L_k(m,t) > theta (t<v);  z = 0 if all U_k(m,t) <= theta
       lower:    z >= sum_t a_t (V(t) - theta) / (U(t) - theta),   a_t >= 0, sum_t a_t <= 1
                 (a convex combination of the S-CROWN chords through (theta,0),(U,1); a = 0 is the
                 constant 0)
       upper:    z <= (1 - b) + b * sum_t (V(t) - L(t)) / (theta - L(t)),   b in [0,1]
                 (union bound with the chords through (L,0),(theta,1); b = 0 is the constant 1)
     For a positive coefficient the lower enclosure is used, for a negative one the upper.  Substituting
     layer by layer turns the objective into an affine function of the first-layer potentials, which are
     affine in the input-shift options: V_1 = P0 + sum_{chosen options o} W0[:, pix_o] dK[o].
  4. Concretisation: the minimum of that affine function over the admissible shifts (one option per pixel,
     costs within the budget region) is a multiple-choice knapsack, solved exactly by dynamic programming.
     This is where the coupling through the shared budget is kept.
  5. Output check: upper bounds on the potentials of the competitors and lower bounds for the prediction,
     then the tie-aware spike-time comparison of Net._certify (crown_kernel.certify_from, lowest index wins).

Slopes.  'heuristic': the lower chord at the unstable time with the largest clean chord value if the clean
input fires (else 0); the upper chord sum if the clean input does not fire and the sum is < 1 at the clean
input (else 1), as in crown_kernel.py.  'opt' additionally optimises a_t and b per output objective
(alpha-CROWN analogue, projected Adam on autograd supergradients at the knapsack minimiser); every
iterate is a sound bound and the best one is kept.  Intermediate bounds always use the heuristic slopes.

Slopes 'opt_all' optimise the slopes of every layer for every objective, intermediate bounds included.

Floating point: every bound computed by back-substitution is widened by 1e-7 times the sum of the
absolute values of all terms that enter it plus 1e-9 theta (orders of magnitude above the a-priori slack
eps of ttfs_kernel, which the interval bounds keep).  With the bound disabled (method='ibp') the pipeline
reproduces Net.root_certificate exactly (checked in --validate).

Also here: verify_cascade (the verifier's branch-and-bound with this bound tried at shallow nodes),
diagnostics by exact enumeration (Delta <= 3), and the aggregation into results/crown_deep.json.

    python crown_deep.py --validate 3000 --seed 0 --profile random        # also: --profile planted
    python crown_deep.py --validate-cascade 1500 --profile planted
    python crown_deep.py --net h2_if_T8 --deltas 1 2 3 4 --slopes heuristic opt --output root_h2_if_T8.json
    python crown_deep.py --net h2_if_T8 --deltas 1 2 3 --slopes opt_all --iters 20 --skip-not-robust \
        --output root_h2_if_T8_optall.json
    python crown_deep.py --diagnose --net h2_if_T8 --deltas 1 2 --output diag_h2_if_T8.json
    python crown_deep.py --net h2_if_T8 --deltas 2 3 4 --subtrees 30 --output sub_h2_if_T8.json
    python crown_deep.py --net h2_if_T8 --deltas 2 3 4 --cascade 100 --crown-depth 2 --output cascade_h2_if_T8.json
    python crown_deep.py --aggregate <directory with the files above>     # -> results/crown_deep.json
Run single-threaded (OMP_NUM_THREADS=1); MNIST is read from $MNIST_RAW unless the result file names a raw_dir.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import ttfs_kernel as tk
from crown_kernel import certify_from, mckp_min_argmin

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_MNIST = os.environ.get("MNIST_RAW")  # folder with the raw MNIST idx files
REL_MARGIN = 1e-7
CHUNK = 384


# ---------------------------------------------------------------------------------------------- helpers
def gamma_matrix(net):
    """gamma[t,v] with K[s,t] = sum_{v=s}^{t} gamma[t,v] for s <= t (K = kappa(t-s)[s<=t])."""
    K = net.K
    c = K.shape[1]
    g = np.zeros((c, c))
    for t in range(c):
        for v in range(t + 1):
            g[t, v] = K[v, t] - K[v + 1, t]
    return g


def clean_potentials(net, s):
    P = [net.W[0] @ net.Kl[0][s]]
    for l in range(1, net.L):
        P.append(net.W[l] @ net.Kl[l][net._spike(P[-1])])
    return P


def mckp_min(opts, G, ca, cb, A, B):
    """Minimum over admissible option sets of the total gain, for S objectives at once. G: (n_opt, S)."""
    S = G.shape[1]
    cur = np.zeros((A + 1, B + 1, S))
    for i in range(opts.n_rank):
        new = cur.copy()
        for o in range(opts.first[i], opts.first[i + 1]):
            a, b = int(ca[o]), int(cb[o])
            if a > A or b > B:
                continue
            np.minimum(new[a:, b:], cur[:A + 1 - a, :B + 1 - b] + G[o], out=new[a:, b:])
        cur = new
    return cur[A, B]


def subset_options(opts, r0):
    """The options of rank >= r0, re-ranked from 0 (np.unique order is kept, so live pixels stay aligned)."""
    keep = opts.rank >= r0
    first = opts.first[r0:] - opts.first[r0]
    return tk.Options(opts.pix[keep], opts.off[keep], opts.rank[keep] - r0, opts.dK[keep],
                      max(opts.n_rank - r0, 0), first)


class Context:
    """Per-input data shared by all regions: options, live first-layer weights, clean potentials."""

    def __init__(self, net, s, delta, mode, node=None):
        """node = (P, r0): a node of the verifier's search, first-layer potentials P after the shifts on the
        path, remaining options = those of rank >= r0 (pixels the path has not touched)."""
        self.net, self.s, self.delta, self.mode = net, np.asarray(s), delta, mode
        self.ball = mode == "ball"
        self.opts = net.options(self.s, delta)
        if node is None:
            self.P = clean_potentials(net, self.s)
        else:
            Pn, r0 = node
            self.opts = subset_options(self.opts, r0)
            self.P = [Pn]
            for l in range(1, net.L):
                self.P.append(net.W[l] @ net.Kl[l][net._spike(self.P[-1])])
        self.ca, self.cb = tk.Net._costs(self.opts, self.ball)
        self.P0 = self.P[0]
        self.live = np.unique(self.opts.pix) if len(self.opts.pix) else np.zeros(0, dtype=np.int64)
        W0 = net.W[0][:, self.live]
        self.sparse = None
        if W0.size and (W0 != 0).mean() < 0.2:
            import scipy.sparse as sp
            self.sparse = sp.csr_matrix(W0.T)                 # (R, n1)
        self.W0live = W0
        if not hasattr(net, "_gamma"):
            net._gamma = gamma_matrix(net)
        self.gam = net._gamma
        self.tol = 1e-6 * net.theta

    def gains(self, LV):
        """G[o, s] = sum_{h,t} LV[s,h,t] W0[h, pix_o] dK[o,t].  LV: (S, n1, c0)."""
        opts = self.opts
        S, n1, c0 = LV.shape
        if len(opts.pix) == 0:
            return np.zeros((0, S))
        if self.sparse is not None:
            Q = np.stack([(self.sparse @ LV[:, :, t].T) for t in range(c0)], axis=2)       # (R, S, c0)
        else:
            Q = np.einsum("hr,sht->rst", self.W0live, LV, optimize=True)                   # (R, S, c0)
        return np.einsum("ost,ot->os", Q[opts.rank], opts.dK, optimize=True)


# ---------------------------------------------------------------------------------------------- relaxations
def relax_data(Lb, Ub, theta, cz, tol):
    """Slope-independent data of the enclosures of z(n,v), v < cz, from bounds on V(n, t), t < cz - 1."""
    n, c = Lb.shape
    on_t, off_t = Lb > theta, Ub <= theta
    uns_t = ~on_t & ~off_t
    du = np.where(Ub - theta > tol, Ub - theta, np.inf)
    dl = np.where(theta - Lb > tol, theta - Lb, np.inf)
    on = np.zeros((n, cz), bool)
    mid = np.zeros((n, cz), bool)
    lo_ok = np.zeros((n, cz, c), bool)          # usable lower chord at time t
    up_ok = np.zeros((n, cz), bool)             # usable upper chord sum
    ck0 = np.zeros((n, cz))
    ck1 = np.zeros((n, cz, c))
    for v in range(1, cz):
        m = v
        any_on = on_t[:, :m].any(1)
        all_off = off_t[:, :m].all(1)
        on[:, v] = any_on
        mid[:, v] = ~any_on & ~all_off
        lo_ok[:, v, :m] = mid[:, v, None] & uns_t[:, :m] & np.isfinite(du[:, :m])
        okc = mid[:, v] & (np.isfinite(dl[:, :m]) | ~uns_t[:, :m]).all(1)
        up_ok[:, v] = okc
        k1 = np.where(uns_t[:, :m] & np.isfinite(dl[:, :m]), 1.0 / dl[:, :m], 0.0)
        k0 = np.where(uns_t[:, :m] & np.isfinite(dl[:, :m]), -Lb[:, :m] / dl[:, :m], 0.0).sum(1)
        ck0[okc, v] = k0[okc]
        ck1[okc, v, :m] = k1[okc]
    inv_du = np.where(np.isfinite(du), 1.0 / du, 0.0)
    return dict(on=on, mid=mid, lo_ok=lo_ok, up_ok=up_ok, ck0=ck0, ck1=ck1, inv_du=inv_du, uns_t=uns_t)


def heuristic_slopes(rd, P, theta):
    """a (n, cz, c) and b (n, cz) of the heuristic: chords that are tight-ish at the clean input."""
    n, cz, c = rd["lo_ok"].shape
    a = np.zeros((n, cz, c))
    b = np.zeros((n, cz))
    for v in range(1, cz):
        m = v
        val = np.where(rd["lo_ok"][:, v, :m], (P[:, :m] - theta) * rd["inv_du"][:, :m], -np.inf)
        ts = val.argmax(1)
        use = np.isfinite(val.max(1)) & (val.max(1) > 0)
        h = np.nonzero(use)[0]
        a[h, v, ts[h]] = 1.0
        clean_on = (P[:, :m] > theta).any(1)
        cv = rd["ck0"][:, v] + (rd["ck1"][:, v, :m] * P[:, :m]).sum(1)
        b[:, v] = (rd["up_ok"][:, v] & ~clean_on & (cv < 1.0)).astype(float)
    return a, b


def relax_coeffs(rd, a, b, theta):
    """lo0, lo1, up0, up1 of z >= lo0 + lo1.V and z <= up0 + up1.V (shared slopes)."""
    on, mid = rd["on"].astype(float), rd["mid"]
    lo1 = a * rd["inv_du"][:, None, :]
    lo0 = on + np.where(mid, -theta * lo1.sum(2), 0.0)
    up0 = on + np.where(mid, (1.0 - b) + b * rd["ck0"], 0.0)
    up1 = np.where(mid[..., None], b[..., None] * rd["ck1"], 0.0)
    return lo0, lo1, up0, up1


# ---------------------------------------------------------------------------------------------- back-substitution
def backsub(ctx, rel, l, obj_n, obj_t, sign):
    """Coefficients of the affine minorant of sign * V_l(obj_n, obj_t) in the first-layer potentials.
    Returns (LV (S, n1, c0), const (S,), mag (S,)), mag = sum of |terms| (for the rounding margin)."""
    if l < 2:
        raise ValueError("layer 1 is exact")
    net, gam = ctx.net, ctx.gam
    c_l = net.cols[l - 1]
    W = net.W[l - 1]
    Lz = sign[:, None, None] * W[obj_n][:, :, None] * gam[obj_t, :c_l][:, None, :]          # (S, n_{l-1}, c_l)
    S = len(obj_n)
    const = np.zeros(S)
    mag = np.zeros(S)
    for k in range(l - 1, 0, -1):
        lo0, lo1, up0, up1 = rel[k]
        Lp, Ln = np.maximum(Lz, 0.0), np.minimum(Lz, 0.0)
        tc = Lp * lo0 + Ln * up0
        const += tc.sum((1, 2))
        mag += np.abs(tc).sum((1, 2))
        LV = np.einsum("snv,nvt->snt", Lp, lo1, optimize=True) + np.einsum("snv,nvt->snt", Ln, up1, optimize=True)
        if k == 1:
            break
        c_k = net.cols[k - 1]
        X = LV @ gam[:c_k, :c_k]                                                            # (S, n_k, v)
        Lz = np.einsum("snv,nm->smv", X, net.W[k - 1], optimize=True)                       # (S, n_{k-1}, v)
    return LV, const, mag


def minorant(ctx, rel, l, obj_n, obj_t, sign):
    """sign * V_l(obj_n, obj_t) >= const + sum_{chosen options o} G[o]  for every admissible input.
    Returns (const (S,), G (n_opt, S), mag (S,))."""
    LV, const, mag = backsub(ctx, rel, l, obj_n, obj_t, sign)
    const = const + np.einsum("sht,ht->s", LV, ctx.P0)
    mag = mag + np.einsum("sht,ht->s", np.abs(LV), np.abs(ctx.P0))
    G = ctx.gains(LV)
    return const, G, mag + np.abs(G).sum(0)


def crown_layer(ctx, rel, A, B, l, obj_n, obj_t, sign, chunk=CHUNK):
    """Sound lower bounds of sign * V_l(obj_n, obj_t) over the region (A, B)."""
    out = np.empty(len(obj_n))
    for c0 in range(0, len(obj_n), chunk):
        sl = slice(c0, c0 + chunk)
        const, G, mag = minorant(ctx, rel, l, obj_n[sl], obj_t[sl], sign[sl])
        gmin = mckp_min(ctx.opts, G, ctx.ca, ctx.cb, A, B)
        out[sl] = const + gmin - REL_MARGIN * mag - 1e-9 * ctx.net.theta
    return out


# ---------------------------------------------------------------------------------------------- slope optimisation
def optimise_layer(ctx, rel_data, rel_heur, A, B, l, obj_n, obj_t, sign, iters, lr=0.2, chunk=96):
    """Per-objective slopes (all hidden layers below l) for the objectives sign * V_l(obj_n, obj_t), projected
    Adam.  Returns the best sound lower bound over the iterates (iterate 0 = heuristic slopes)."""
    out = np.empty(len(obj_n))
    for c0 in range(0, len(obj_n), chunk):
        sl = slice(c0, c0 + chunk)
        out[sl] = _optimise_chunk(ctx, rel_data, rel_heur, A, B, l, obj_n[sl], obj_t[sl], sign[sl], iters, lr)
    return out


def _optimise_chunk(ctx, rel_data, rel_heur, A, B, Lt, obj_n, obj_t, sign, iters, lr):
    import torch
    torch.set_num_threads(1)
    net, th = ctx.net, ctx.net.theta
    L = Lt
    S = len(obj_n)
    dt = torch.float64
    gam = torch.tensor(ctx.gam, dtype=dt)
    Ws = [torch.tensor(w, dtype=dt) for w in net.W]
    P0 = torch.tensor(ctx.P0, dtype=dt)
    W0live = torch.tensor(ctx.W0live, dtype=dt)
    rank = torch.tensor(ctx.opts.rank, dtype=torch.long)
    dK = torch.tensor(ctx.opts.dK, dtype=dt)
    params, fixed = {}, {}
    for k in range(1, L):
        rd = rel_data[k]
        a0, b0 = rel_heur[k]
        pa = torch.tensor(np.broadcast_to(a0[None], (S,) + a0.shape).copy(), dtype=dt, requires_grad=True)
        pb = torch.tensor(np.broadcast_to(b0[None], (S,) + b0.shape).copy(), dtype=dt, requires_grad=True)
        params[k] = (pa, pb)
        fixed[k] = {key: torch.tensor(rd[key].astype(np.float64), dtype=dt)
                    for key in ("on", "mid", "lo_ok", "up_ok", "ck0", "ck1", "inv_du")}
    opt = torch.optim.Adam([p for pr in params.values() for p in pr], lr=lr)
    sg = torch.tensor(sign, dtype=dt)
    best = np.full(S, -np.inf)
    on_idx = torch.tensor(obj_n, dtype=torch.long)
    ot_idx = torch.tensor(obj_t, dtype=torch.long)
    c_L = net.cols[L - 1]
    for it in range(iters + 1):
        Lz = sg[:, None, None] * Ws[L - 1][on_idx][:, :, None] * gam[ot_idx, :c_L][:, None, :]
        const = torch.zeros(S, dtype=dt)
        mag = torch.zeros(S, dtype=dt)
        for k in range(L - 1, 0, -1):
            f = fixed[k]
            pa, pb = params[k]
            a = pa.clamp(0.0, 1.0) * f["lo_ok"][None]
            a = a / torch.clamp(a.sum(-1, keepdim=True), min=1.0)
            b = pb.clamp(0.0, 1.0) * f["up_ok"][None]
            lo1 = a * f["inv_du"][None, :, None, :]
            lo0 = f["on"][None] + f["mid"][None] * (-th * lo1.sum(-1))
            up0 = f["on"][None] + f["mid"][None] * ((1.0 - b) + b * f["ck0"][None])
            up1 = f["mid"][None, ..., None] * b[..., None] * f["ck1"][None]
            Lp, Ln = torch.clamp(Lz, min=0.0), torch.clamp(Lz, max=0.0)
            tc = Lp * lo0 + Ln * up0
            const = const + tc.sum((1, 2))
            mag = mag + tc.abs().sum((1, 2)).detach()
            LV = torch.einsum("snv,snvt->snt", Lp, lo1) + torch.einsum("snv,snvt->snt", Ln, up1)
            if k == 1:
                break
            c_k = net.cols[k - 1]
            X = LV @ gam[:c_k, :c_k]
            Lz = torch.einsum("snv,nm->smv", X, Ws[k - 1])
        const = const + torch.einsum("sht,ht->s", LV, P0)
        mag = mag + torch.einsum("sht,ht->s", LV.abs(), P0.abs()).detach()
        Q = torch.einsum("hr,sht->rst", W0live, LV)
        G = torch.einsum("ost,ot->os", Q[rank], dK) if len(rank) else torch.zeros((0, S), dtype=dt)
        Gn = G.detach().numpy()
        gmin, picks = mckp_min_argmin(ctx.opts, Gn, A, B, ctx.ball)
        val = const.detach().numpy() + gmin - REL_MARGIN * (mag.numpy() + np.abs(Gn).sum(0)) - 1e-9 * th
        best = np.maximum(best, val)
        if it == iters:
            break
        mask = torch.zeros_like(G)
        for sp_, sel in enumerate(picks):
            if sel:
                mask[sel, sp_] = 1.0
        bound = const + (G * mask).sum(0)
        opt.zero_grad()
        (-bound.sum()).backward()
        opt.step()
        with torch.no_grad():
            for pa, pb in params.values():
                pa.clamp_(0.0, 1.0)
                pb.clamp_(0.0, 1.0)
    return best


# ---------------------------------------------------------------------------------------------- regions
def region_bounds(ctx, A, B, y, method="crown", slopes="heuristic", iters=30, need_layers=False, oracle=None):
    """Bounds of every layer over the region (A,B).  method: 'ibp' (KIB, as Net._certify) or 'crown'.
    oracle (diagnostics only): list over layers of exact (min, max) potentials or None; a given hidden layer's
    bounds are replaced by them (the tightest box any intermediate bound could reach).
    Returns dict(Lb=[...], Ub=[...], certified=bool, stats)."""
    net = ctx.net
    th = net.theta
    Smax, Smin = net._tables(ctx.opts, A, B, ctx.ball, keep_all=False)
    Lb = [ctx.P0 + Smin[A, B] - net.eps[0]]
    Ub = [ctx.P0 + Smax[A, B] + net.eps[0]]
    rel, rel_data, rel_heur = {}, {}, {}
    st = {"ibp_unstable": [int(((Lb[0] <= th) & (Ub[0] > th)).sum())], "crown_unstable": [None],
          "refined": [0]}
    for l in range(2, net.L + 1):
        lo = net._spike(Ub[-1])
        hi = net._spike(Lb[-1])
        Fmax, Fmin = net.KMAX[l - 1][lo, hi], net.KMIN[l - 1][lo, hi]
        Ui = net.Wpos[l - 1] @ Fmax + net.Wneg[l - 1] @ Fmin + net.eps[l - 1]
        Li = net.Wpos[l - 1] @ Fmin + net.Wneg[l - 1] @ Fmax - net.eps[l - 1]
        orc = oracle is not None and l < net.L and oracle[l - 1] is not None
        if method == "ibp" or orc:
            if orc:
                Li = np.maximum(Li, oracle[l - 1][0] - net.eps[l - 1])
                Ui = np.minimum(Ui, oracle[l - 1][1] + net.eps[l - 1])
            if method != "ibp":
                k = l - 1
                rd = relax_data(Lb[k - 1], Ub[k - 1], th, net.cols[k], ctx.tol)
                a, b = heuristic_slopes(rd, ctx.P[k - 1], th)
                rel_data[k], rel_heur[k] = rd, (a, b)
                rel[k] = relax_coeffs(rd, a, b, th)
            Lb.append(Li)
            Ub.append(Ui)
            continue
        k = l - 1
        rd = relax_data(Lb[k - 1], Ub[k - 1], th, net.cols[k], ctx.tol)
        a, b = heuristic_slopes(rd, ctx.P[k - 1], th)
        rel_data[k], rel_heur[k] = rd, (a, b)
        rel[k] = relax_coeffs(rd, a, b, th)
        uns = (Li <= th) & (Ui > th)
        if l < net.L:
            n_idx, t_idx = np.nonzero(uns)
            obj_n = np.concatenate([n_idx, n_idx])
            obj_t = np.concatenate([t_idx, t_idx])
            sign = np.concatenate([np.ones(len(n_idx)), -np.ones(len(n_idx))])
        else:
            want = uns.copy()
            n_idx, t_idx = np.nonzero(want)
            sign = np.where(n_idx == y, 1.0, -1.0)
            obj_n, obj_t = n_idx, t_idx
        Lnew, Unew = Li.copy(), Ui.copy()
        if len(obj_n):
            if iters > 0 and ((l == net.L and slopes == "opt") or slopes == "opt_all"):
                bnd = optimise_layer(ctx, rel_data, rel_heur, A, B, l, obj_n, obj_t, sign, iters)
            else:
                bnd = crown_layer(ctx, rel, A, B, l, obj_n, obj_t, sign)
            pos = sign > 0
            Lnew[obj_n[pos], obj_t[pos]] = np.maximum(Li[obj_n[pos], obj_t[pos]], bnd[pos])
            Unew[obj_n[~pos], obj_t[~pos]] = np.minimum(Ui[obj_n[~pos], obj_t[~pos]], -bnd[~pos])
        st["ibp_unstable"].append(int(uns.sum()))
        st["crown_unstable"].append(int(((Lnew <= th) & (Unew > th)).sum()))
        st["refined"].append(int(len(obj_n)))
        Lb.append(Lnew)
        Ub.append(Unew)
    cert = certify_from(net, Ub[-1], Lb[-1], y, 0.0)
    out = {"certified": bool(cert), "stats": st}
    if need_layers:
        out.update(Lb=Lb, Ub=Ub, rel=rel, rel_data=rel_data, rel_heur=rel_heur)
    return out


def root_certificate(net, s, y, delta, mode="split", method="crown", slopes="heuristic", iters=30,
                     stop_early=True):
    """True iff the bound proves robustness on every region of the cover.  Returns (certified, per-region stats)."""
    ctx = Context(net, s, delta, mode)
    ok, stats = True, []
    for A, B in net._splits(delta, mode):
        r = region_bounds(ctx, A, B, y, method, slopes, iters)
        stats.append(dict(region=[A, B], certified=r["certified"], **r["stats"]))
        ok &= r["certified"]
        if not ok and stop_early:
            break
    return bool(ok), stats


# ---------------------------------------------------------------------------------------------- cascade search
def verify_cascade(net, s, y, delta, time_limit=None, crown_depth=1, slopes="heuristic", iters=0, chunk=2048):
    """Net.verify(use_bound=True, mode='split') with one change: when KIB fails on a node of depth
    < crown_depth (depth 0 = the root of a region, depth 1 = one shift fixed), the bound of this file is
    tried on that subtree before branching.  crown_depth = 0: the verifier; 1: the cascade "KIB, then this
    bound, then search" at the root only; 2: also at every child of the root.  Same leaf checks (exact
    arithmetic for near-threshold candidates) and witness replay."""
    s = np.asarray(s)
    tic = time.perf_counter()
    st = {"nodes": 0, "candidates": 1, "bound_calls": 0, "pruned": 0, "crown_calls": 0, "crown_pruned": 0,
          "crown_s": 0.0, "root_certified_ibp": False, "root_certified_crown": False, "exact_checks": 0}
    opts = net.options(s, delta)
    P0 = net.W[0] @ net.Kl[0][s]
    p0, _, f0 = net._from_hidden_flag(P0[None])
    if f0[0]:
        p0 = [net.exact_predict(s)]
    assert int(p0[0]) == y
    ca, cb = tk.Net._costs(opts, False)
    W1T, R = net.W1T, opts.n_rank
    opt_idx = np.arange(len(opts.pix))

    def check_time():
        if time_limit is not None and time.perf_counter() - tic > time_limit:
            raise tk.Timeout

    def crown_ok(P, r0, a, b):
        if r0 >= R:
            return False
        t0 = time.perf_counter()
        st["crown_calls"] += 1
        ctx = Context(net, s, delta, "split", node=(P, r0))
        ok = region_bounds(ctx, a, b, y, "crown", slopes, iters)["certified"]
        st["crown_s"] += time.perf_counter() - t0
        st["crown_pruned"] += int(ok)
        return ok

    def rec(P, i0, a, b, path, Smax, Smin):
        st["nodes"] += 1
        check_time()
        lo_r, hi_r = i0 + 1, R
        while lo_r < hi_r:
            mid = (lo_r + hi_r) // 2
            st["bound_calls"] += 1
            if net._certify((P + Smax[mid, a, b])[None], (P + Smin[mid, a, b])[None], y)[0]:
                hi_r = mid
            else:
                lo_r = mid + 1
        sel = opt_idx[opts.first[i0]:opts.first[hi_r]]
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
                pred[j] = net.exact_predict(sj)
                st["exact_checks"] += 1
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
                cert = net._certify(Pc[todo] + Smax[nxt, a2[todo], b2[todo]],
                                    Pc[todo] + Smin[nxt, a2[todo], b2[todo]], y)
                st["pruned"] += int(cert.sum())
                todo = todo[~cert]
            for j in todo:
                o = int(idx[j])
                if opts.rank[o] + 1 >= R:
                    continue
                if len(path) + 1 < crown_depth:
                    check_time()
                    if crown_ok(Pc[j], int(opts.rank[o]) + 1, int(a2[j]), int(b2[j])):
                        continue
                w = rec(Pc[j], int(opts.rank[o]) + 1, int(a2[j]), int(b2[j]),
                        path + [(int(opts.pix[o]), int(opts.off[o]))], Smax, Smin)
                if w is not None:
                    return w
        return None

    witness, verdict = None, "robust"
    try:
        all_ibp = all_any = True
        for A, B in net._splits(delta, "split"):
            Smax, Smin = net._tables(opts, A, B, False, keep_all=True)
            st["bound_calls"] += 1
            if net._certify((P0 + Smax[0, A, B])[None], (P0 + Smin[0, A, B])[None], y)[0]:
                continue
            all_ibp = False
            check_time()
            if crown_depth > 0 and crown_ok(P0, 0, A, B):
                continue
            all_any = False
            witness = rec(P0, 0, A, B, [], Smax, Smin)
            if witness is not None:
                break
        st["root_certified_ibp"] = bool(witness is None and all_ibp)
        st["root_certified_crown"] = bool(witness is None and all_any and not all_ibp)
        if witness is not None:
            adv = s.copy()
            for p, d in witness:
                adv[p] += d
            assert sum(abs(d) for _, d in witness) <= delta and net.exact_predict(adv) != y, "witness replay failed"
            verdict = "not_robust"
    except tk.Timeout:
        verdict = "timeout"
    st.update(verdict=verdict, witness=witness, time_s=time.perf_counter() - tic)
    return st


def cascade_net(name, deltas, limit, crown_depth, out_path, which=("timeout",), rows_limit=None):
    """Runs verify_cascade on the inputs whose stored verifier verdict is in `which`."""
    net, x, res = load_stored(name)
    out = {"net": name, "limit": limit, "crown_depth": crown_depth, "rows": []}
    if os.path.exists(out_path):
        out = json.load(open(out_path))
    done = {(r["idx"], r["delta"]) for r in out["rows"]}
    for d in deltas:
        sel = [r for r in res["rows"] if r["bnb"].get(str(d), {}).get("verdict") in which]
        for r in (sel[:rows_limit] if rows_limit else sel):
            if (r["idx"], d) in done:
                continue
            st = verify_cascade(net, x[r["idx"]], r["pred"], d, limit, crown_depth)
            st.pop("witness")
            st.update(idx=r["idx"], delta=d, stored=r["bnb"][str(d)]["verdict"], stored_time_s=r["bnb"][str(d)].get("time_s"))
            out["rows"].append(st)
            print(f"{name} D={d} idx={r['idx']} stored={st['stored']} cascade={st['verdict']} ({st['time_s']:.1f}s, "
                  f"nodes {st['nodes']}, crown calls {st['crown_calls']} pruned {st['crown_pruned']} "
                  f"in {st['crown_s']:.1f}s)", flush=True)
            json.dump(out, open(out_path, "w"), indent=1)
    return out


# ---------------------------------------------------------------------------------------------- validation
def forward_all(net, S):
    """Potentials of every layer on live columns for a batch of inputs S (B, N)."""
    V = [np.einsum("hn,bnt->bht", net.W[0], net.Kl[0][S], optimize=True)]
    for l in range(1, net.L):
        V.append(np.einsum("hn,bnt->bht", net.W[l], net.Kl[l][net._spike(V[-1])], optimize=True))
    return V


def make_instance(rng, profile, kernels):
    """A random network with 2 or 3 hidden layers and a random input.
    'random':  dense Gaussian weights, as kernel_validate.py, optionally a random kernel shape;
    'planted': first-layer neurons driven over threshold by one strong input weight or two medium ones,
               sparse positive/negative later layers whose neurons need several such spikes; this is the
               regime where the coupled affine bound is tighter than intervals."""
    from kernel_validate import make_kernel
    L = int(rng.integers(3, 5))
    T = int(rng.integers(L + 3, L + 7 if profile == "random" else L + 6))
    if profile == "random":
        N = int(rng.integers(4, 8))
        dims = [N] + [int(rng.integers(3, 7)) for _ in range(L - 1)] + [3]
        scale = float(rng.choice([0.5, 1.0, 2.0]))
        mu = float(rng.choice([0.0, 0.15, 0.3]))
        W = [rng.normal(mu, scale, size=(dims[i + 1], dims[i])) for i in range(L)]
    else:
        N = int(rng.integers(7, 11))
        n1, n2 = int(rng.integers(6, 12)), int(rng.integers(4, 7))
        dims = [N, n1] + [n2] * (L - 2) + [3]
        p_strong = float(rng.choice([0.7, 0.85, 1.0]))
        W0 = rng.normal(0, 0.15, size=(n1, N)) * (rng.random((n1, N)) < 0.3)
        for h in range(n1):
            if rng.random() < p_strong:
                W0[h, rng.integers(N)] = rng.uniform(1.05, 2.0)
            else:
                W0[h, rng.choice(N, 2, replace=False)] = rng.uniform(0.55, 1.0, size=2)
        W = [W0]
        lo, hi = float(rng.choice([0.3, 0.4])), float(rng.choice([0.6, 0.7]))
        neg = float(rng.choice([0.1, 0.2]))
        for i in range(1, L):
            Wi = rng.uniform(lo, hi, size=(dims[i + 1], dims[i])) * (rng.random((dims[i + 1], dims[i])) < 0.5)
            W.append(Wi * np.where(rng.random(Wi.shape) < neg, -1.0, 1.0))
    if kernels and rng.random() < (0.5 if profile == "random" else 0.3):
        kind, kern = make_kernel(rng, T)
        beta = 1.0
    else:
        kind, kern = "beta", None
        beta = float(rng.choice([1.0, 1.0, 0.9, 0.7])) if profile == "random" else 1.0
    net = tk.Net(W, T, beta, theta=1.0, kernel=kern)
    s = rng.integers(0, T, size=N)
    return net, s, int(rng.integers(1, 4)), kind


def validate(trials, seed, kernels=True, iters=8, iters_all=4, profile="random"):
    """Random networks with 2-3 hidden layers, every admissible input enumerated.  Checks: (a) every bound of
    every layer and region contains all reachable potentials (all slope variants); (b) no certificate for a
    non-robust instance; (c) the affine minorants lie below the true potentials at every admissible input
    and the knapsack returns their exact minimum (brute force); (d) with the bound disabled the pipeline
    equals Net.root_certificate; (e) the bound is never looser than the interval bound."""
    from kernel_validate import all_shifts
    rng = np.random.default_rng(seed)
    variants = (("ibp", "heuristic", 0), ("crown", "heuristic", 0), ("crown", "opt", iters),
                ("crown", "opt_all", iters_all))
    keyof = {("ibp", "heuristic"): "ibp", ("crown", "heuristic"): "crown", ("crown", "opt"): "opt",
             ("crown", "opt_all"): "opt_all"}
    st = {"profile": profile, "seed": seed, "trials": 0, "robust": 0, "not_robust": 0, "by_depth": {},
          "by_delta": {}, "bound_cells_checked": 0, "crown_tighter_cells_checked": 0,
          "minorant_points_checked": 0, "knapsack_min_checked": 0, "crown_tighter_cells": 0,
          "cert": {f"{k}_{m}": 0 for k in keyof.values() for m in ("split", "ball")},
          "violations": 0, "false_certificates": 0, "ibp_replica_mismatch": 0, "crown_weaker_than_ibp": 0,
          "certified_only_by_crown": 0, "robust_not_certified_by_ibp": 0}
    t0 = time.time()
    for trial in range(trials):
        net, s, delta, kind = make_instance(rng, profile, kernels)
        L, T = net.L, net.T
        y = int(net.predict(s)[0])
        D = all_shifts(s, T, delta)
        X = s[None] + D
        preds = net.predict(X)
        robust = bool((preds == y).all())
        Vall = forward_all(net, X)
        ce = np.maximum(-D, 0).sum(1)
        cl = np.maximum(D, 0).sum(1)
        res = {}
        for mode in ("split", "ball"):
            ctx = Context(net, s, delta, mode)
            M = (D[:, ctx.opts.pix] == ctx.opts.off[None]).astype(np.float64)      # option indicators
            for meth, slopes, it in variants:
                key = keyof[(meth, slopes)]
                ok = True
                for A, B in net._splits(delta, mode):
                    r = region_bounds(ctx, A, B, y, meth, slopes, it, need_layers=True)
                    ok &= r["certified"]
                    region = (ce + cl <= A) if mode == "ball" else ((ce <= A) & (cl <= B))
                    for li in range(net.L):
                        Vr = Vall[li][region]
                        if (Vr > r["Ub"][li][None] + 1e-12).any() or (Vr < r["Lb"][li][None] - 1e-12).any():
                            st["violations"] += 1
                            raise AssertionError(f"bound violated trial={trial} layer={li + 1} {key} {mode}")
                        st["bound_cells_checked"] += 2 * r["Ub"][li].size
                    if meth == "ibp":
                        res[("ibpL", mode, A, B)] = (r["Lb"], r["Ub"])
                        continue
                    Li_, Ui_ = res[("ibpL", mode, A, B)]
                    for li in range(1, net.L):
                        if (r["Ub"][li] > Ui_[li] + 1e-12).any() or (r["Lb"][li] < Li_[li] - 1e-12).any():
                            st["crown_weaker_than_ibp"] += 1
                        nt = int((r["Ub"][li] < Ui_[li] - 1e-9).sum() + (r["Lb"][li] > Li_[li] + 1e-9).sum())
                        st["crown_tighter_cells_checked"] += nt
                        if key == "crown":
                            st["crown_tighter_cells"] += nt
                    if key != "crown":
                        continue
                    # (c) minorants of every potential of every layer >= 2, against brute force
                    Mr = M[region]
                    for l in range(2, net.L + 1):
                        nn, tt = np.meshgrid(np.arange(net.W[l - 1].shape[0]), np.arange(net.cols[l - 1]),
                                             indexing="ij")
                        nn, tt = nn.ravel(), tt.ravel()
                        on = np.concatenate([nn, nn])
                        ot = np.concatenate([tt, tt])
                        sg = np.concatenate([np.ones(len(nn)), -np.ones(len(nn))])
                        const, G, mag = minorant(ctx, r["rel"], l, on, ot, sg)
                        frel = const[None] + Mr @ G
                        ftrue = sg[None] * Vall[l - 1][region][:, on, ot]
                        tol = 1e-9 * (1.0 + mag)
                        if (frel > ftrue + tol[None]).any():
                            raise AssertionError(f"minorant above the potential trial={trial} layer={l}")
                        dp = const + mckp_min(ctx.opts, G, ctx.ca, ctx.cb, A, B)
                        if (np.abs(dp - frel.min(0)) > tol).any():
                            raise AssertionError(f"knapsack differs from the brute-force minimum trial={trial}")
                        st["minorant_points_checked"] += frel.size
                        st["knapsack_min_checked"] += len(dp)
                res[(key, mode)] = ok
                if ok and not robust:
                    st["false_certificates"] += 1
                    raise AssertionError(f"certificate for a non-robust instance trial={trial} {key} {mode}")
                st["cert"][f"{key}_{mode}"] += int(ok)
            if res[("ibp", mode)] != net.root_certificate(s, y, delta, True, mode):
                st["ibp_replica_mismatch"] += 1
                raise AssertionError("IBP replica differs from Net.root_certificate")
            assert res[("crown", mode)] or not res[("ibp", mode)]
        st["trials"] += 1
        st["robust" if robust else "not_robust"] += 1
        st["robust_not_certified_by_ibp"] += int(robust and not res[("ibp", "split")])
        st["certified_only_by_crown"] += int(any(res[(k, "split")] for k in ("crown", "opt", "opt_all"))
                                             and not res[("ibp", "split")])
        bd = st["by_depth"].setdefault(str(L - 1), {"trials": 0, "robust": 0, "ibp_split": 0, "crown_split": 0,
                                                     "opt_split": 0, "opt_all_split": 0})
        bd["trials"] += 1
        bd["robust"] += int(robust)
        for k in ("ibp", "crown", "opt", "opt_all"):
            bd[k + "_split"] += int(res[(k, "split")])
        bdd = st["by_delta"].setdefault(str(delta), {"trials": 0, "robust": 0, "ibp_split": 0, "crown_split": 0,
                                                       "opt_split": 0, "opt_all_split": 0})
        bdd["trials"] += 1
        bdd["robust"] += int(robust)
        for k in ("ibp", "crown", "opt", "opt_all"):
            bdd[k + "_split"] += int(res[(k, "split")])
        if (trial + 1) % 250 == 0:
            print(f"[{trial + 1}/{trials}] {time.time() - t0:.0f}s {json.dumps(st['cert'])} "
                  f"robust={st['robust']} cells={st['bound_cells_checked']} pts={st['minorant_points_checked']}",
                  flush=True)
    return st


def validate_cascade(trials, seed, profile="planted", kernels=True):
    """verify_cascade (bound tried at depth < 3) against exhaustive enumeration on random networks."""
    from kernel_validate import all_shifts
    rng = np.random.default_rng(seed)
    st = {"profile": profile, "trials": 0, "robust": 0, "agree": 0, "crown_pruned_nodes": 0,
          "instances_with_crown_pruning": 0, "root_certified_crown": 0}
    for trial in range(trials):
        net, s, delta, _ = make_instance(rng, profile, kernels)
        y = int(net.predict(s)[0])
        D = all_shifts(s, net.T, delta)
        robust = bool((net.predict(s[None] + D) == y).all())
        r = verify_cascade(net, s, y, delta, None, crown_depth=3)
        want = "robust" if robust else "not_robust"
        if r["verdict"] != want:
            raise AssertionError(f"cascade verdict {r['verdict']} != {want} trial={trial}")
        st["trials"] += 1
        st["robust"] += int(robust)
        st["agree"] += 1
        st["crown_pruned_nodes"] += r["crown_pruned"]
        st["instances_with_crown_pruning"] += int(r["crown_pruned"] > 0)
        st["root_certified_crown"] += int(r["root_certified_crown"])
    return st


# ---------------------------------------------------------------------------------------------- diagnostics
def clean_slack(Lb, Ub, P, theta, cz):
    """Smallest slack at the clean input of ANY affine enclosure of z(n,v) valid on the box [Lb, Ub] of
    V(n, t<v):  lower  z(P) - max(0, max_t (P_t - theta)/(U_t - theta)),  upper  min(1, sum_t (P_t - L_t)/
    (theta - L_t)) - z(P)  (sums over unstable t).  That these are the optima over all affine functions was
    checked by linear programming.  Returns (s_lo, s_up), shape (n, cz); 0 for stable indicators."""
    n, c = Lb.shape
    on_t, off_t = Lb > theta, Ub <= theta
    uns = ~on_t & ~off_t
    tiny = 1e-300
    ch_lo = np.where(uns & (P > theta), (P - theta) / np.maximum(Ub - theta, tiny), 0.0)
    ch_up = np.where(uns, (P - Lb) / np.maximum(theta - Lb, tiny), 0.0)
    s_lo, s_up = np.zeros((n, cz)), np.zeros((n, cz))
    for v in range(1, cz):
        m = v
        mid = ~on_t[:, :m].any(1) & ~off_t[:, :m].all(1)
        zP = (P[:, :m] > theta).any(1)
        s_lo[:, v] = np.where(mid & zP, 1.0 - np.minimum(1.0, ch_lo[:, :m].max(1)), 0.0)
        s_up[:, v] = np.where(mid & ~zP, np.minimum(1.0, ch_up[:, :m].sum(1)), 0.0)
    return s_lo, s_up


def enumerate_live(net, s, D, chunk=4096):
    """Yields first-layer potentials (batch, n1, c0) of every distinct live perturbation in the L1 ball
    (D <= 3: at most three shifted pixels; the clean input first)."""
    opts = net.options(s, D)
    P0 = net.W[0] @ net.Kl[0][s]
    G = net.W1T[opts.pix][:, :, None] * opts.dK[:, None, :]
    cost = np.abs(opts.off)
    rank = opts.rank
    n = len(cost)
    buf, size = [P0[None]], 1

    def emit(V):
        nonlocal buf, size
        buf.append(V)
        size += len(V)
        if size >= chunk:
            out = np.concatenate(buf)
            buf, size = [], 0
            return out
        return None

    def batches():
        for i in range(n):                                   # singles
            if cost[i] <= D:
                yield (P0 + G[i])[None]
        if D >= 2:
            for i in range(n):                               # pairs i < j, distinct pixels
                js = np.nonzero((np.arange(n) > i) & (rank != rank[i]) & (cost + cost[i] <= D))[0]
                if len(js):
                    yield P0[None] + G[i][None] + G[js]
        if D >= 3:
            unit = np.nonzero(cost == 1)[0]
            for a_, i in enumerate(unit):                    # triples of unit shifts, i < j < k
                Pi = P0 + G[i]
                for j in unit[a_ + 1:]:
                    if rank[j] == rank[i]:
                        continue
                    ks = unit[(unit > j) & (rank[unit] != rank[i]) & (rank[unit] != rank[j])]
                    if len(ks):
                        yield (Pi + G[j])[None] + G[ks]
        if D >= 4:
            raise ValueError("enumeration implemented for D <= 3")

    for V in batches():
        out = emit(V)
        if out is not None:
            yield out
    if size:
        yield np.concatenate(buf)


def exact_ranges(net, s, y, D):
    """Exact min/max of every potential of every layer over the ball, neurons whose spike can change, and the
    worst-case output spike gap (competitor minus prediction), by enumeration."""
    mn = mx = None
    changed = None
    gap = np.inf
    n_pert = 0
    s_clean = None
    for V1 in enumerate_live(net, s, D):
        V = [V1]
        for l in range(1, net.L):
            V.append(np.einsum("hn,bnt->bht", net.W[l], net.Kl[l][net._spike(V[-1])], optimize=True))
        sp = [net._spike(v) for v in V]
        if s_clean is None:
            s_clean = [q[0] for q in sp]
            mn = [v.min(0) for v in V]
            mx = [v.max(0) for v in V]
            changed = [np.zeros(q.shape[1], bool) for q in sp]
        else:
            mn = [np.minimum(a, v.min(0)) for a, v in zip(mn, V)]
            mx = [np.maximum(a, v.max(0)) for a, v in zip(mx, V)]
        changed = [c | (q != sc[None]).any(0) for c, q, sc in zip(changed, sp, s_clean)]
        so = sp[-1]
        gap = min(gap, int((np.delete(so, y, 1).min(1) - so[:, y]).min()))
        n_pert += len(V1)
    return dict(mn=mn, mx=mx, changed=changed, gap=gap, n_pert=n_pert)


def diagnose_input(net, s, y, D):
    th = net.theta
    ex = exact_ranges(net, s, y, D)
    ctx = Context(net, s, D, "ball")
    hidden_orc = [None] + [(ex["mn"][l], ex["mx"][l]) for l in range(1, net.L - 1)] + [None]
    runs = {"ibp": region_bounds(ctx, D, 0, y, "ibp", need_layers=True),
            "crown": region_bounds(ctx, D, 0, y, "crown", "heuristic", need_layers=True),
            "oracle_ibp": region_bounds(ctx, D, 0, y, "ibp", need_layers=True, oracle=hidden_orc),
            "oracle_crown": region_bounds(ctx, D, 0, y, "crown", "heuristic", need_layers=True, oracle=hidden_orc)}
    if net.L >= 4:
        orc2 = [None, (ex["mn"][1], ex["mx"][1])] + [None] * (net.L - 2)
        runs["oracle2_ibp"] = region_bounds(ctx, D, 0, y, "ibp", need_layers=True, oracle=orc2)
    out = {"n_pert": ex["n_pert"], "gap_true": ex["gap"], "layers": []}
    # CLEB of the paper: exact per-neuron output ranges, then the tie-aware spike-time check
    Uo, Lo = ex["mx"][-1] + net.eps[-1], ex["mn"][-1] - net.eps[-1]
    out["cert_cleb"] = bool(certify_from(net, Uo, Lo, y, 0.0))
    out["gap_cleb"] = int(np.delete(net._spike(Uo), y).min() - net._spike(Lo)[y])
    for key, r in runs.items():
        lo, hi = net._spike(r["Ub"][-1]), net._spike(r["Lb"][-1])
        out[f"gap_{key}"] = int(np.delete(lo, y).min() - hi[y])
        out[f"cert_{key}"] = bool(r["certified"])
    for l in range(net.L):
        tl, tu = ex["mn"][l], ex["mx"][l]
        row = {"layer": l + 1, "n": int(tl.shape[0]), "cells": int(tl.size),
               "unstable_true": int(((tl <= th) & (tu > th)).sum()),
               "spike_change_true": int(ex["changed"][l].sum()), "width_true": float((tu - tl).mean())}
        for key in ("ibp", "crown"):
            Lb, Ub = runs[key]["Lb"][l], runs[key]["Ub"][l]
            row[f"unstable_{key}"] = int(((Lb <= th) & (Ub > th)).sum())
            row[f"spike_change_{key}"] = int((net._spike(Ub) < net._spike(Lb)).sum())
            row[f"width_{key}"] = float((Ub - Lb).mean())
        out["layers"].append(row)
    # slope-independent ceiling of any single-neuron affine enclosure at layer 2 (first relaxed step)
    Lb1, Ub1 = runs["crown"]["Lb"][0], runs["crown"]["Ub"][0]
    P1 = ctx.P[0]
    c2 = net.cols[1]
    s_lo, s_up = clean_slack(Lb1, Ub1, P1, th, c2)
    Wg = net.W[1][:, :, None, None] * ctx.gam[:c2, :c2][None, None, :, :]           # (n2, n1, t, v)
    Wg = Wg.transpose(0, 2, 1, 3)                                                   # (n2, t, n1, v)
    S_plus = np.einsum("ntmv,mv->nt", np.maximum(Wg, 0), s_lo) + np.einsum("ntmv,mv->nt", np.maximum(-Wg, 0), s_up)
    S_minus = np.einsum("ntmv,mv->nt", np.maximum(-Wg, 0), s_lo) + np.einsum("ntmv,mv->nt", np.maximum(Wg, 0), s_up)
    V2c = ctx.P[1]
    ceil_L, ceil_U = V2c - S_plus, V2c + S_minus
    tl, tu = ex["mn"][1], ex["mx"][1]
    Lc, Uc = runs["crown"]["Lb"][1], runs["crown"]["Ub"][1]
    true_on, true_off = tl > th, tu <= th
    false_on = true_on & (Lc <= th)              # truly fires, bound cannot show it
    false_off = true_off & (Uc > th)             # truly silent, bound cannot show it
    out["layer2"] = {
        "unstable_l1_indicators": int(((s_lo > 0) | (s_up > 0)).sum()),
        "mid_l1_indicators": int(sum(((~(Lb1[:, :v] > th).any(1)) & (~(Ub1[:, :v] <= th).all(1))).sum()
                                     for v in range(1, c2))),
        "false_unstable": int(false_on.sum() + false_off.sum()),
        "false_unstable_beyond_any_affine": int((false_on & (ceil_L <= th)).sum() + (false_off & (ceil_U > th)).sum()),
        "mean_clean_slack_lower": float(S_plus.mean()), "mean_clean_slack_upper": float(S_minus.mean()),
        "mean_true_margin_on": float((tl - th)[true_on].mean()) if true_on.any() else None,
        "mean_true_margin_off": float((th - tu)[true_off].mean()) if true_off.any() else None,
        "mean_slack_lower_on_false": float(S_plus[false_on].mean()) if false_on.any() else None,
        "mean_slack_upper_off_false": float(S_minus[false_off].mean()) if false_off.any() else None,
        "mean_s_lo_per_unstable": float(s_lo[s_lo > 0].mean()) if (s_lo > 0).any() else None,
        "mean_s_up_per_unstable": float(s_up[s_up > 0].mean()) if (s_up > 0).any() else None,
    }
    return out


def diagnose_net(name, deltas, out_path, rows_limit=None):
    net, x, res = load_stored(name)
    out = {"net": name, "rows": []}
    if os.path.exists(out_path):
        out = json.load(open(out_path))
    done = {(r["idx"], r["delta"]) for r in out["rows"]}
    rows = res["rows"][:rows_limit] if rows_limit else res["rows"]
    for r in rows:
        for d in deltas:
            if (r["idx"], d) in done or r["bnb"].get(str(d), {}).get("verdict") != "robust":
                continue
            t0 = time.perf_counter()
            dg = diagnose_input(net, x[r["idx"]], r["pred"], d)
            dg.update(idx=r["idx"], delta=d, time_s=time.perf_counter() - t0, root_stored=bool(r["root_coupled"][str(d)]))
            out["rows"].append(dg)
            l2 = dg["layer2"]
            print(f"{name} idx={r['idx']} D={d} gap true {dg['gap_true']} ibp {dg['gap_ibp']} crown {dg['gap_crown']} "
                  f"oracle-ibp {dg['gap_oracle_ibp']} | L2 uns true/ibp/crown {dg['layers'][1]['unstable_true']}/"
                  f"{dg['layers'][1]['unstable_ibp']}/{dg['layers'][1]['unstable_crown']} false {l2['false_unstable']} "
                  f"beyond-affine {l2['false_unstable_beyond_any_affine']} ({dg['time_s']:.1f}s)", flush=True)
            json.dump(out, open(out_path, "w"), indent=1)
    return out


def subtree_rates(name, delta, rows_sel, n_sample, out_path, seed=0):
    """Depth-1 subtrees of the verifier's search (split cover, children it would expand: ranks below the
    certified tail): fraction certified by KIB, and in addition by the bound of this file."""
    net, x, res = load_stored(name)
    rng = np.random.default_rng(seed)
    out = {"net": name, "delta": delta, "rows": []}
    if os.path.exists(out_path):
        out = json.load(open(out_path))
    done = {r["idx"] for r in out["rows"]}
    for r in rows_sel:
        if r["idx"] in done:
            continue
        s, y = x[r["idx"]], r["pred"]
        opts = net.options(s, delta)
        P0 = net.W[0] @ net.Kl[0][s]
        ca, cb = tk.Net._costs(opts, False)
        rec = {"idx": r["idx"], "bnb": r["bnb"][str(delta)]["verdict"], "regions": []}
        t0 = time.perf_counter()
        for A, B in net._splits(delta, "split"):
            Smax, Smin = net._tables(opts, A, B, False, keep_all=True)
            if net._certify((P0 + Smax[0, A, B])[None], (P0 + Smin[0, A, B])[None], y)[0]:
                rec["regions"].append({"region": [A, B], "root_certified": True})
                continue
            lo_r, hi_r = 1, opts.n_rank
            while lo_r < hi_r:
                mid = (lo_r + hi_r) // 2
                if net._certify((P0 + Smax[mid, A, B])[None], (P0 + Smin[mid, A, B])[None], y)[0]:
                    hi_r = mid
                else:
                    lo_r = mid + 1
            cand = [o for o in range(opts.first[0], opts.first[hi_r]) if ca[o] <= A and cb[o] <= B
                    and (A - ca[o]) + (B - cb[o]) > 0 and opts.rank[o] + 1 < opts.n_rank]
            pick = rng.choice(len(cand), size=min(n_sample, len(cand)), replace=False) if cand else []
            n_ibp = n_crown = n_leaf_bad = 0
            tc = 0.0
            for j in pick:
                o = cand[j]
                P = P0 + net.W1T[opts.pix[o]][:, None] * opts.dK[o][None, :]
                if int(net._from_hidden(P[None])[0][0]) != y:
                    n_leaf_bad += 1
                nxt, a2, b2 = int(opts.rank[o]) + 1, int(A - ca[o]), int(B - cb[o])
                if net._certify((P + Smax[nxt, a2, b2])[None], (P + Smin[nxt, a2, b2])[None], y)[0]:
                    n_ibp += 1
                    continue
                t1 = time.perf_counter()
                ctx = Context(net, s, delta, "split", node=(P, nxt))
                n_crown += int(region_bounds(ctx, a2, b2, y, "crown", "heuristic")["certified"])
                tc += time.perf_counter() - t1
            rec["regions"].append({"region": [A, B], "root_certified": False, "tail_rank": int(hi_r),
                                   "n_rank": int(opts.n_rank), "children": len(cand), "sampled": len(pick),
                                   "ibp": n_ibp, "crown_extra": n_crown, "leaf_counterexamples": n_leaf_bad,
                                   "crown_time_s": tc})
        rec["time_s"] = time.perf_counter() - t0
        out["rows"].append(rec)
        tot = [g for g in rec["regions"] if not g["root_certified"]]
        print(f"{name} D={delta} idx={r['idx']} bnb={rec['bnb']} sampled {sum(g['sampled'] for g in tot)} "
              f"ibp {sum(g['ibp'] for g in tot)} crown+ {sum(g['crown_extra'] for g in tot)} "
              f"({rec['time_s']:.0f}s)", flush=True)
        json.dump(out, open(out_path, "w"), indent=1)
    return out


# ---------------------------------------------------------------------------------------------- aggregation
NETS = ["h2_if_T8", "h3_if_T10", "conv8h_if_T8", "stab2_h2_if_T8", "stab2_h3_if_T10", "stab2_conv8h_if_T8",
        "cert0.5_h2_if_T8", "cert0.5_h3_if_T10"]


def aggregate(src_dir, out_path):
    """Collects the runs written to src_dir (root_<net>.json, cascade_<net>.json, sub_<net>_D<d>.json,
    diag_<net>.json, validate_*.json) into one result file."""
    def jl(name):
        f = os.path.join(src_dir, name)
        return json.load(open(f)) if os.path.exists(f) else None

    out = {"about": "crown_deep.py: CROWN-style back-substitution through all hidden layers with exact "
                    "multiple-choice-knapsack concretisation; root proofs on the stored held-out inputs of "
                    "results/kernel_<net>.json (split cover, as the stored KIB root), cascade, diagnostics.",
           "validation": {}, "root": {}, "cascade_decided": {}, "cascade_unresolved": {}, "subtrees": {},
           "diagnostics": {}, "rows": {},
           "legend": {
               "root": "per network and Delta: stored verifier verdict counts; root proofs by KIB (recomputed, equal "
                       "to the stored root_coupled), by this bound with heuristic slopes (root_crown), with optimised "
                       "output slopes (root_crown_opt, 30 Adam steps), with all slopes optimised incl. intermediate "
                       "bounds (root_crown_opt_all, 20 steps; opt_all_* give the evaluated subset), union of all; "
                       "extra = inputs certified by a variant of this bound but not by KIB, with stored verifier time",
               "cascade_decided": "decided inputs: stored verifier time vs 'KIB, then this bound (heuristic), then "
                                  "the verifier' (bound time measured here, verifier time stored)",
               "cascade_root_only_unresolved": "verify_cascade with the bound at the root only, 100 s, on inputs the "
                                               "verifier left unresolved (partial: stab2 networks)",
               "cascade_unresolved": "verify_cascade with the bound at the root and every depth-1 node, 100 s limit, "
                                     "on inputs the verifier timed out on (accuracy-trained networks: first 15 per "
                                     "budget)",
               "subtrees": "depth-1 subtrees of unresolved inputs (30 sampled per region among the children the "
                           "verifier expands): certified by KIB, and in addition by this bound",
               "diagnostics": "exact enumeration over the L1 ball (Delta <= 3; Delta = 3 on the first 12 inputs, h3 all): "
                              "per layer mean counts of neurons whose spike time can change and of unstable "
                              "(neuron, time) cells, true / KIB / this bound; certified counts for KIB, this "
                              "bound, oracle_* = exact boxes for every hidden layer then the interval or this bound at "
                              "the output, oracle2 = exact layer-2 box only, cleb = exact per-neuron output ranges "
                              "(the CLEB of the paper); layer2_ceiling = slope-independent limit of any single-neuron "
                              "affine enclosure: smallest slack at the clean input per unstable first-layer indicator "
                              "(s_lo, s_up), summed with |weights| per layer-2 potential (clean_slack), and the number "
                              "of layer-2 cells that are truly stable, unstable under this bound, and cannot be made "
                              "stable by any such enclosure (beyond_any_affine)"}}
    for key in ("random", "planted", "cascade_random", "cascade_planted"):
        v = jl(f"validate_{key}.json")
        if v is not None:
            out["validation"][key] = v
    for net in NETS + ["if_T5_h200"]:
        r = jl(f"root_{net}.json")
        if r is not None:
            ro = jl(f"root_{net}_optall.json")
            if ro is not None:
                oa = {(q["idx"], q["delta"]): q for q in ro["rows"]}
                oa_d = set(ro["deltas"])
                order = list(dict.fromkeys(row["idx"] for row in r["rows"]))
                last = max(order.index(q["idx"]) for q in ro["rows"]) if ro["rows"] else -1
                for row in r["rows"]:
                    q = oa.get((row["idx"], row["delta"]))
                    if q is not None:
                        row["opt_all"], row["opt_all_s"] = bool(q["opt_all"]), q["opt_all_s"]
                    elif row["delta"] in oa_d and row["bnb"] == "not_robust" and order.index(row["idx"]) <= last:
                        row["opt_all"] = False          # skipped: a certificate is impossible
            by = {}
            for row in r["rows"]:
                d = str(row["delta"])
                b = by.setdefault(d, {"inputs": 0, "robust": 0, "not_robust": 0, "unresolved": 0,
                                      "root_bcibp": 0, "root_crown": 0, "root_crown_opt": 0,
                                      "root_crown_opt_all": None, "extra": [], "time_crown_s": [], "time_opt_s": []})
                b["inputs"] += 1
                v = row["bnb"]
                b["robust" if v == "robust" else "not_robust" if v == "not_robust" else "unresolved"] += 1
                b["root_bcibp"] += int(row["ibp"])
                b["root_crown"] += int(row.get("heuristic", False))
                b["root_crown_opt"] += int(row.get("opt", False))
                b["root_any_variant"] = b.get("root_any_variant", 0) + int(any(row.get(k_, False) for k_ in
                                                                              ("ibp", "heuristic", "opt", "opt_all")))
                if "opt_all" in row:
                    b["root_crown_opt_all"] = (b["root_crown_opt_all"] or 0) + int(row["opt_all"])
                    b["opt_all_inputs"] = b.get("opt_all_inputs", 0) + 1
                    b["opt_all_robust_inputs"] = b.get("opt_all_robust_inputs", 0) + int(v == "robust")
                    b["opt_all_bcibp_on_subset"] = b.get("opt_all_bcibp_on_subset", 0) + int(row["ibp"])
                    b["opt_all_opt_on_subset"] = b.get("opt_all_opt_on_subset", 0) + int(row.get("opt", False))
                if not row["ibp"]:
                    b["time_crown_s"].append(row.get("heuristic_s", 0.0))
                    b["time_opt_s"].append(row.get("opt_s", 0.0))
                if any(row.get(k, False) for k in ("heuristic", "opt", "opt_all")) and not row["ibp"]:
                    b["extra"].append({"idx": row["idx"], "bnb": v, "bnb_time_s": row["bnb_time_s"],
                                       "crown": bool(row.get("heuristic")), "opt": bool(row.get("opt")),
                                       "opt_all": row.get("opt_all")})
            for b in by.values():
                tc, to = b.pop("time_crown_s"), b.pop("time_opt_s")
                b["mean_time_crown_s"] = float(np.mean(tc)) if tc else None
                b["mean_time_opt_s"] = float(np.mean(to)) if to else None
            out["root"][net] = by
            out["rows"][net] = [{k: row.get(k) for k in ("idx", "delta", "bnb", "bnb_time_s", "bnb_inherited",
                                                         "ibp", "heuristic", "heuristic_s", "opt", "opt_s",
                                                         "opt_all", "opt_all_s") if k in row} for row in r["rows"]]
            # cascade on decided inputs (stored verifier times; bound time measured here)
            cd_ = {}
            for row in r["rows"]:
                if row["bnb"] not in ("robust", "not_robust") or row["bnb_inherited"]:
                    continue
                c = cd_.setdefault(str(row["delta"]), {"inputs": 0, "verifier_total_s": 0.0, "cascade_total_s": 0.0,
                                                       "extra": 0, "extra_max_verifier_s": 0.0})
                c["inputs"] += 1
                c["verifier_total_s"] += row["bnb_time_s"]
                if row["ibp"]:
                    c["cascade_total_s"] += row["bnb_time_s"]
                elif row.get("heuristic"):
                    c["cascade_total_s"] += row["heuristic_s"]
                    c["extra"] += 1
                    c["extra_max_verifier_s"] = max(c["extra_max_verifier_s"], row["bnb_time_s"])
                else:
                    c["cascade_total_s"] += row["heuristic_s"] + row["bnb_time_s"]
            out["cascade_decided"][net] = cd_
        c1 = jl(f"cascade1_{net}.json")
        if c1 is not None:
            out.setdefault("cascade_root_only_unresolved", {})[net] = {
                "unresolved": len(c1["rows"]), "resolved": sum(r_["verdict"] != "timeout" for r_ in c1["rows"]),
                "resolved_with_crown_pruning": sum(r_["verdict"] != "timeout" and r_["crown_pruned"] > 0
                                                   for r_ in c1["rows"]),
                "crown_pruned": sum(r_["crown_pruned"] for r_ in c1["rows"]), "rows": c1["rows"]}
        c = jl(f"cascade_{net}.json")
        if c is not None:
            by = {}
            for row in c["rows"]:
                b = by.setdefault(str(row["delta"]), {"unresolved": 0, "resolved_robust": 0, "resolved_not_robust": 0,
                                                      "root_certified_crown": 0, "crown_calls": 0, "crown_pruned": 0,
                                                      "limit_s": c["limit"], "crown_depth": c["crown_depth"]})
                b["unresolved"] += 1
                b["resolved_robust"] += int(row["verdict"] == "robust")
                b["resolved_not_robust"] += int(row["verdict"] == "not_robust")
                b["root_certified_crown"] += int(row["root_certified_crown"])
                b["crown_calls"] += row["crown_calls"]
                b["crown_pruned"] += row["crown_pruned"]
            out["cascade_unresolved"][net] = {"by_delta": by, "rows": c["rows"]}
        for d in range(1, 7):
            sdat = jl(f"sub_{net}_D{d}.json")
            if sdat is None:
                continue
            regs = [g for row in sdat["rows"] for g in row["regions"] if not g["root_certified"]]
            out["subtrees"].setdefault(net, {})[str(d)] = {
                "inputs": len(sdat["rows"]), "sampled": sum(g["sampled"] for g in regs),
                "bcibp": sum(g["ibp"] for g in regs), "crown_extra": sum(g["crown_extra"] for g in regs),
                "children_total": sum(g["children"] for g in regs)}
        dg = jl(f"diagB_{net}.json") or jl(f"diag_{net}.json")
        dg3 = jl(f"diag3_{net}.json")
        if dg is not None and dg3 is not None:
            dg["rows"] = dg["rows"] + dg3["rows"]
        if dg is not None:
            by = {}
            for row in dg["rows"]:
                by.setdefault(str(row["delta"]), []).append(row)
            summ = {}
            for d, rows in by.items():
                L = len(rows[0]["layers"])
                sm = {"robust_inputs": len(rows),
                      "cert": {k: sum(int(r_[f"cert_{k}"]) for r_ in rows)
                               for k in ("ibp", "crown", "oracle_ibp", "oracle_crown", "oracle2_ibp", "cleb")
                               if all(f"cert_{k}" in r_ for r_ in rows)},
                      "mean_gap": {k: float(np.mean([r_[f"gap_{k}"] for r_ in rows]))
                                   for k in ("true", "ibp", "crown", "oracle_ibp", "oracle_crown", "cleb")
                                   if all(f"gap_{k}" in r_ for r_ in rows)},
                      "layers": []}
                for li in range(L):
                    keys = [k for k in rows[0]["layers"][li] if k not in ("layer",)]
                    sm["layers"].append({"layer": li + 1, **{k: float(np.mean([r_["layers"][li][k] for r_ in rows]))
                                                             for k in keys}})
                l2 = [r_["layer2"] for r_ in rows]
                sm["layer2_ceiling"] = {}
                for k in l2[0]:
                    vals = [q[k] for q in l2 if q[k] is not None]
                    sm["layer2_ceiling"][k] = float(np.mean(vals)) if vals else None
                sm["layer2_ceiling"]["total_false_unstable"] = int(sum(q["false_unstable"] for q in l2))
                sm["layer2_ceiling"]["total_beyond_any_affine"] = int(sum(q["false_unstable_beyond_any_affine"] for q in l2))
                summ[d] = sm
            out["diagnostics"][net] = summ
            out.setdefault("diagnostics_rows", {})[net] = dg["rows"]
    json.dump(out, open(out_path, "w"), indent=1)
    return out


# ---------------------------------------------------------------------------------------------- experiments
def load_stored(name):
    res = json.load(open(os.path.join(HERE, "results", f"kernel_{name}.json")))
    net = tk.load_net(os.path.join(HERE, "models_kernel", name, "net.npz"))
    cfg = res["config"]
    if cfg.get("npz"):
        x, _ = tk.load_npz_times(cfg["npz"], cfg.get("split", "test"))
    else:
        x, _ = tk.load_times(cfg.get("dataset", "mnist"), cfg.get("split", "test"), net.T, cfg.get("raw_dir") or RAW_MNIST)
    return net, x, res


def run_net(name, deltas, slopes_list, iters, mode, out_path, rows_limit=None, skip_not_robust=False):
    net, x, res = load_stored(name)
    rows = res["rows"][:rows_limit] if rows_limit else res["rows"]
    out = {"net": name, "mode": mode, "iters": iters, "deltas": deltas, "rows": []}
    if os.path.exists(out_path):
        prev = json.load(open(out_path))
        if prev.get("mode") == mode:
            out = prev
    done = {(r["idx"], r["delta"]) for r in out["rows"]}
    for r in rows:
        s, y = x[r["idx"]], r["pred"]
        assert int(net.predict(s)[0]) == y
        for d in deltas:
            if (r["idx"], d) in done:
                continue
            k = str(d)
            b = r["bnb"].get(k, {"verdict": "missing"})
            if skip_not_robust and b.get("verdict") == "not_robust":
                continue
            rec = {"idx": r["idx"], "delta": d, "bnb": b.get("verdict"), "bnb_time_s": b.get("time_s"),
                   "bnb_inherited": bool(b.get("inherited", False)),
                   "root_stored": bool(r["root_coupled"].get(k, False))}
            t0 = time.perf_counter()
            ibp, _ = root_certificate(net, s, y, d, mode, "ibp")
            rec["ibp"], rec["ibp_s"] = ibp, time.perf_counter() - t0
            if mode == "split":
                assert ibp == rec["root_stored"], (name, r["idx"], d, "KIB replica differs from the stored root")
            for sl in slopes_list:
                if ibp:
                    rec[sl], rec[sl + "_s"], rec[sl + "_stats"] = True, 0.0, None
                    continue
                t0 = time.perf_counter()
                ok, stats = root_certificate(net, s, y, d, mode, "crown", sl, iters, stop_early=True)
                rec[sl], rec[sl + "_s"], rec[sl + "_stats"] = ok, time.perf_counter() - t0, stats
                if ok and rec["bnb"] == "not_robust":
                    raise AssertionError(f"certificate for a non-robust input {name} idx={r['idx']} delta={d}")
            out["rows"].append(rec)
            print(f"{name} idx={r['idx']:5d} D={d} bnb={rec['bnb']:10s} ibp={int(ibp)} "
                  + " ".join(f"{sl}={int(rec[sl])}({rec[sl + '_s']:.1f}s)" for sl in slopes_list), flush=True)
            json.dump(out, open(out_path, "w"), indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-kernels", action="store_true")
    ap.add_argument("--profile", type=str, default="random", choices=["random", "planted"])
    ap.add_argument("--net", type=str, default=None)
    ap.add_argument("--deltas", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--slopes", type=str, nargs="+", default=["heuristic"])
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--mode", type=str, default="split")
    ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--output", type=str, default=None)
    ap.add_argument("--diagnose", action="store_true", help="exact enumeration diagnostics (Delta <= 2)")
    ap.add_argument("--subtrees", type=int, default=0, help="sample this many depth-1 subtrees per region of "
                    "every input the verifier left unresolved (or, with --all-rows, of every input)")
    ap.add_argument("--all-rows", action="store_true")
    ap.add_argument("--skip-not-robust", action="store_true")
    ap.add_argument("--cascade", type=float, default=0.0, help="time limit of the cascade search on the inputs "
                    "the verifier left unresolved")
    ap.add_argument("--crown-depth", type=int, default=2, help="1: root only, 2: root and depth-1 nodes")
    ap.add_argument("--validate-cascade", type=int, default=0)
    ap.add_argument("--aggregate", type=str, default=None, help="directory with the per-run files")
    args = ap.parse_args()
    if args.aggregate:
        aggregate(args.aggregate, args.output or os.path.join(HERE, "results", "crown_deep.json"))
        return
    if args.validate_cascade:
        st = validate_cascade(args.validate_cascade, args.seed, args.profile)
        print(json.dumps(st, indent=1))
        if args.output:
            json.dump(st, open(args.output, "w"), indent=1)
        return
    if args.cascade:
        cascade_net(args.net, args.deltas, args.cascade, args.crown_depth, args.output, rows_limit=args.rows)
        return
    if args.subtrees:
        _, _, res = load_stored(args.net)
        for d in args.deltas:
            sel = [r for r in res["rows"] if args.all_rows or
                   r["bnb"].get(str(d), {}).get("verdict") == "timeout"]
            subtree_rates(args.net, d, sel[:args.rows] if args.rows else sel, args.subtrees,
                          args.output.replace(".json", f"_D{d}.json"))
        return
    if args.diagnose:
        diagnose_net(args.net, args.deltas, args.output, args.rows)
        return
    if args.validate:
        st = validate(args.validate, args.seed, not args.no_kernels, profile=args.profile)
        print(json.dumps(st, indent=1))
        if args.output:
            json.dump(st, open(args.output, "w"), indent=1)
        return
    run_net(args.net, args.deltas, args.slopes, args.iters, args.mode, args.output, args.rows, args.skip_not_robust)


if __name__ == "__main__":
    main()
