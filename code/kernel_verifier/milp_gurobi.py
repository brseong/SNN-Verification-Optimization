#!/usr/bin/env python3
"""Mixed-integer linear programming baseline for the single-spike networks of ttfs_kernel.py, solved with Gurobi.

The program asks for an admissible input whose prediction differs from y (infeasible = robust).  It uses the
same reductions as the verifier, so that the comparison measures the solver and not the encoding:
only the shifts of Net.options (decision horizon) and only the live potential columns of every layer.

Variables and constraints
  z_o in {0,1}       option o (pixel p moves by d) is taken; at most one option per pixel; sum |d| z_o <= Delta
  V_1(h,t)           = V_1^0(h,t) + sum_o w_{h,p(o)} * (K[s_p+d, t] - K[s_p, t]) * z_o       (linear in z)
  a_l(h,t) in {0,1}  = [V_l(h,t) > theta]   big-M, strict side as V >= theta + eps_strict
  f_l(h,t) in {0,1}  = [neuron fired at or before column t] = OR_{t' <= t} a_l(h,t')
  V_{l+1}(k,t)       = sum_h w_{kh} sum_{j<t} (K[j+1,t] - K[j+2,t]) f_l(h,j)               (spike at j+1)
  s_o                = 1 + sum_t (1 - f_L(o,t))                                            output spike time
  misclassification: one competitor o is chosen; s_o <= s_y if o < y, s_o <= s_y - 1 if o > y (lowest-index
  tie rule); with net.tie == 'strict', s_o <= s_y for every o.
Big-M constants come from sound bounds: the sum of the Delta largest single-pixel changes for the first layer
and the positive / negative weight sums for later layers (a spike contributes a kernel value in [0, 1]).

A witness returned by the solver is replayed with Net.predict and, if needed, Net.exact_predict; a witness
that does not change the prediction is reported as 'spurious' (solver tolerance), never as 'not_robust'.
"""
from __future__ import annotations

import time

import numpy as np

import gurobipy as gp
from gurobipy import GRB


def _first_layer_bounds(net, s, opts, delta):
    """Per (h, t): V0, and the sum of the delta largest single-pixel increases / decreases."""
    V0 = net.W[0] @ net.Kl[0][s]                                            # (n1, c0)
    if len(opts.pix) == 0:
        z = np.zeros_like(V0)
        return V0, z, z
    ch = net.W[0][:, opts.pix][:, :, None] * opts.dK[None]                 # (n1, n_opt, c0)
    up = np.maximum.reduceat(np.maximum(ch, 0.0), opts.first[:-1], axis=1)  # (n1, n_rank, c0)
    dn = np.maximum.reduceat(np.maximum(-ch, 0.0), opts.first[:-1], axis=1)
    k = min(delta, up.shape[1])
    U = -np.partition(-up, k - 1, axis=1)[:, :k].sum(1)
    D = -np.partition(-dn, k - 1, axis=1)[:, :k].sum(1)
    return V0, U, D


def build(net, s, y, delta, eps_strict=None):
    s = np.asarray(s)
    theta, T = net.theta, net.T
    if hasattr(net, "_decide_pot"):
        raise NotImplementedError("the potential rule is encoded in milp_highs.build (use --solver gurobi there)")
    if eps_strict is None:
        eps_strict = 1e-6 * max(1.0, abs(theta))
    opts = net.options(s, delta)
    m = gp.Model("ttfs_nonrobust")
    m.Params.OutputFlag = 0
    n_opt = len(opts.pix)
    z = m.addMVar(n_opt, vtype=GRB.BINARY, name="z")
    if n_opt:
        cost = np.abs(opts.off).astype(float)
        m.addConstr(cost @ z <= delta)
        for r in range(opts.n_rank):
            a, b = opts.first[r], opts.first[r + 1]
            if b - a > 1:
                m.addConstr(z[a:b].sum() <= 1)
    V0, U, D = _first_layer_bounds(net, s, opts, delta)
    eps_pad = 1e-6 * (1.0 + np.abs(V0).max())
    f_prev = None
    for l in range(net.L):
        c = net.cols[l]
        n = net.W[l].shape[0]
        a = m.addMVar((n, c), vtype=GRB.BINARY, name=f"a{l}")
        f = m.addMVar((n, c), vtype=GRB.BINARY, name=f"f{l}")
        if l == 0:
            hi = V0 + U - theta + eps_pad
            lo = V0 - D - theta - eps_pad
        else:
            hi = np.repeat(np.maximum(net.W[l], 0).sum(1)[:, None], c, axis=1) - theta + eps_pad
            lo = np.repeat(np.minimum(net.W[l], 0).sum(1)[:, None], c, axis=1) - theta - eps_pad
        for t in range(c):
            if l == 0:
                if n_opt:
                    A = net.W[0][:, opts.pix] * opts.dK[:, t][None, :]
                    expr = A @ z + V0[:, t]
                else:
                    expr = None
            else:
                Kl = net.K
                coef = np.zeros(net.cols[l - 1])
                for j in range(min(t, net.cols[l - 1])):
                    k1 = Kl[j + 1, t] if j + 1 <= t else 0.0
                    k2 = Kl[j + 2, t] if j + 2 <= t else 0.0
                    coef[j] = k1 - k2
                js = np.nonzero(coef)[0]
                expr = None
                for j in js:
                    term = (net.W[l] * coef[j]) @ f_prev[:, j]
                    expr = term if expr is None else expr + term
            if expr is None:                                             # constant potential
                val = V0[:, t] if l == 0 else np.zeros(n)
                fixed = (val > theta).astype(float)
                m.addConstr(a[:, t] == fixed)
            else:
                # a = 1  =>  V - theta >= eps_strict ;  a = 0  =>  V - theta <= 0
                Mhi = np.maximum(hi[:, t], eps_strict)
                Mlo = np.minimum(lo[:, t], 0.0)
                m.addConstr(expr - theta <= Mhi * a[:, t])
                m.addConstr(expr - theta >= eps_strict + (Mlo - eps_strict) * (1 - a[:, t]))
            m.addConstr(f[:, t] >= a[:, t])
            if t == 0:
                m.addConstr(f[:, t] <= a[:, t])
            else:
                m.addConstr(f[:, t] >= f[:, t - 1])
                m.addConstr(f[:, t] <= f[:, t - 1] + a[:, t])
        f_prev = f
    cL = net.cols[-1]
    nout = net.W[-1].shape[0]
    sp = [1 + cL - f_prev[o, :].sum() for o in range(nout)]               # output spike times
    comp = [o for o in range(nout) if o != y]
    q = m.addMVar(len(comp), vtype=GRB.BINARY, name="q")
    m.addConstr(q.sum() == 1)
    M = float(T + 1)
    for i, o in enumerate(comp):
        if o < y or getattr(net, "tie", "index") == "strict":
            m.addConstr(sp[o] - sp[y] <= M * (1 - q[i]))
        else:
            m.addConstr(sp[o] - sp[y] <= -1 + M * (1 - q[i]))
    m.setObjective(0.0, GRB.MINIMIZE)
    return m, z, opts


def milp_verify(net, s, y, delta, time_limit=None, threads=1):
    s = np.asarray(s)
    tic = time.perf_counter()
    m, z, opts = build(net, s, y, delta)
    m.Params.Threads = threads
    m.Params.FeasibilityTol = 1e-7
    m.Params.IntFeasTol = 1e-7
    if time_limit is not None:
        m.Params.TimeLimit = max(0.01, time_limit - (time.perf_counter() - tic))
    build_s = time.perf_counter() - tic
    m.optimize()
    res = {"time_s": time.perf_counter() - tic, "build_s": build_s, "n_vars": m.NumVars, "n_constrs": m.NumConstrs,
           "n_bin": m.NumBinVars, "status": int(m.Status), "witness": None}
    if m.Status == GRB.INFEASIBLE:
        res["verdict"] = "robust"
    elif m.SolCount > 0:
        zz = np.round(z.X).astype(int) if len(opts.pix) else np.zeros(0, dtype=int)
        adv = s.copy()
        for o in np.nonzero(zz)[0]:
            adv[opts.pix[o]] += opts.off[o]
        p = int(net.predict(adv)[0])
        if p == y:
            p = int(net.exact_predict(adv))
        res["verdict"] = "not_robust" if p != y else "spurious"
        res["witness"] = adv.tolist()
    elif m.Status == GRB.TIME_LIMIT:
        res["verdict"] = "timeout"
    else:
        res["verdict"] = f"status_{m.Status}"
    m.dispose()
    return res


if __name__ == "__main__":
    import argparse
    import json
    import sys

    from ttfs_kernel import Net

    ap = argparse.ArgumentParser(description="validate the MILP against exhaustive search on random small nets")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    agree, count, spurious = 0, {"robust": 0, "not_robust": 0}, 0
    for trial in range(args.trials):
        T = int(rng.integers(5, 9))
        L = int(rng.integers(2, 4))
        if T - 2 - L < 1:
            L = 2
        beta = float(rng.choice([1.0, 0.9, 0.5]))
        delta = int(rng.integers(1, 4))
        N, widths = int(rng.integers(4, 10)), [int(rng.integers(3, 7)) for _ in range(L - 1)] + [3]
        dims = [N] + widths
        scale = float(rng.choice([0.5, 1.0, 2.0]))
        W = [rng.normal(0.15, scale, size=(dims[i + 1], dims[i])) for i in range(L)]
        net = Net(W, T, beta, theta=1.0)
        s = rng.integers(0, T, size=N)
        y = int(net.predict(s)[0])
        ex = net.verify(s, y, delta, use_bound=False, mode="ball")
        mi = milp_verify(net, s, y, delta)
        if mi["verdict"] == "spurious":
            spurious += 1
        ok = mi["verdict"] == ex["verdict"]
        agree += ok
        count[ex["verdict"]] += 1
        if not ok:
            print("MISMATCH", trial, T, L, beta, delta, ex["verdict"], mi["verdict"], file=sys.stderr)
    out = {"trials": args.trials, "agree": agree, "spurious": spurious, **count}
    print(json.dumps(out))
    if args.output:
        json.dump(out, open(args.output, "w"), indent=1)
