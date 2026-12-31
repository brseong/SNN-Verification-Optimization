#!/usr/bin/env python3
"""MILP encoding of the full semantics (Appendix B), solved with Gurobi, under the potential rule.

Unlike milp_highs.py / milp_gurobi.py, this model uses none of the verifier's reductions: every input has a
spike-time variable, every potential column 0..T-2 of every layer is encoded, and nothing is pruned by the
decision horizon.  It replaces the CBC model of the released code (adv_rob_mnist_module.run_milp_single).

Variables (all layers l = 0..L, layer 0 = inputs)
  s_{0,p} in {0..T-1} integer, d_p >= |s_{0,p} - s0_p|, sum_p d_p <= Delta                     (xi_1, xi_7)
  c_{l,m,t} in {0,1}  = [s_{l,m} <= t], t = 0..T-2, big-M with M_time = T + 1                  (xi_3)
  V_{l,n}(t)          = sum_m w_{n,m} sum_{k<=t} K[k,t] (c_{l-1,m,k} - c_{l-1,m,k-1})           (any kernel)
  alpha_{l,n,t}       = [V_{l,n}(t) > theta], big-M with M_act[l] = max row abs sum * kmax + |theta| + 10   (xi_4)
  sigma_{l,n,t}       = first crossing at column t (t <= T-3): alpha_t and no alpha before      (xi_5, xi_6)
  s_{l,n}             = sum_t (t+1) sigma_{l,n,t} + (T-1) (1 - sum_t sigma_{l,n,t})
Decision (potential rule, xi_8): one competitor o is chosen (q_o), it fires strictly earlier (r_o) or ties with
V_o(s_y - 1) >= V_y(s_y - 1) at the column that made y fire (column T-2 if y is silent).
Infeasible = robust.  A witness is replayed with PotentialNet.predict and exact_predict.

    python milp_full_gurobi.py validate [--trials 300]
    python milp_full_gurobi.py run --results results/kernel_orig_h200.json --deltas 1 2 3 4 --n-rows 10 \
        --limit 300 --output results/milp_full/orig_h200.json
Run from a directory that holds data/ and models/ as kernel_experiment.py, with PYTHONPATH pointing here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

import gurobipy as gp
from gurobipy import GRB

import potential_rule
import ttfs_kernel as tk


def build(net, s0, y, delta, eps_strict=None):
    s0 = np.asarray(s0).astype(int)
    T, theta, L = net.T, net.theta, net.L
    C = T - 1                                    # potential columns 0..T-2
    if eps_strict is None:
        eps_strict = 1e-6 * max(1.0, abs(theta))
    K = net.K                                    # (T, T-1): K[k, t] = kappa(t - k), zero for k > t
    kmax = max(1.0, float(np.abs(K).max()))
    m = gp.Model("ttfs_full")
    m.Params.OutputFlag = 0
    N = len(s0)
    s_in = m.addMVar(N, lb=0, ub=T - 1, vtype=GRB.INTEGER, name="s0")
    d = m.addMVar(N, lb=0, ub=T - 1, vtype=GRB.INTEGER, name="d")
    m.addConstr(s_in - s0 <= d)
    m.addConstr(s0 - s_in <= d)
    m.addConstr(d.sum() <= delta)
    Mt = float(T + 1)
    s_prev, V = s_in, None
    for l in range(L):
        W = net.W[l]
        n, n_prev = W.shape
        c = m.addMVar((n_prev, C), vtype=GRB.BINARY, name=f"c{l}")
        for t in range(C):                        # c = 1 <=> s <= t
            m.addConstr(s_prev <= t + (1 - c[:, t]) * Mt)
            m.addConstr(s_prev >= t + 1 - c[:, t] * Mt)
        Mact = float(np.abs(W).sum(axis=1).max()) * kmax + abs(theta) + 10.0
        alpha = m.addMVar((n, C), vtype=GRB.BINARY, name=f"alpha{l}")
        V = []
        for t in range(C):
            # sum_k K[k,t] (c_k - c_{k-1}) = sum_k (K[k,t] - K[k+1,t]) c_k
            expr = None
            for k in range(t + 1):
                coef = K[k, t] - (K[k + 1, t] if k + 1 <= t else 0.0)
                if coef != 0.0:
                    term = (W * coef) @ c[:, k]
                    expr = term if expr is None else expr + term
            V.append(expr)
            if expr is None:
                m.addConstr(alpha[:, t] == (1.0 if 0.0 > theta else 0.0))
            else:
                m.addConstr(expr <= theta + Mact * alpha[:, t])
                m.addConstr(expr >= theta + eps_strict - Mact * (1 - alpha[:, t]))
        S = T - 2                                 # crossing at column t <= T-3 gives a spike at t + 1 <= T - 2
        sigma = m.addMVar((n, S), vtype=GRB.BINARY, name=f"sigma{l}")
        for t in range(S):
            m.addConstr(sigma[:, t] <= alpha[:, t])
            for tp in range(t):
                m.addConstr(sigma[:, t] <= 1 - alpha[:, tp])
            rhs = alpha[:, t]
            for tp in range(t):
                rhs = rhs - alpha[:, tp]
            m.addConstr(sigma[:, t] >= rhs)
        s_l = m.addMVar(n, lb=1, ub=T - 1, vtype=GRB.INTEGER, name=f"s{l + 1}")
        times = np.arange(1, S + 1, dtype=float) - (T - 1)
        m.addConstr(s_l == (T - 1) + sigma @ times)
        s_prev = s_l
    nout = net.W[-1].shape[0]
    comp = [o for o in range(nout) if o != y]
    q = m.addMVar(len(comp), vtype=GRB.BINARY, name="q")
    r = m.addMVar(len(comp), vtype=GRB.BINARY, name="r")
    m.addConstr(q.sum() == 1)
    m.addConstr(r <= q)
    Mv = 2.0 * float(np.abs(net.W[-1]).sum(axis=1).max()) * kmax + 1.0
    S = T - 2
    for i, o in enumerate(comp):
        m.addConstr(s_prev[o] - s_prev[y] <= -r[i] + Mt * (1 - q[i]))
        for t in range(C):
            g = sigma[y, t] if t < S else 1 - sigma[y, :].sum()
            diff = (V[t][o] - V[t][y]) if V[t] is not None else 0.0
            m.addConstr(diff >= -eps_strict - Mv * (1 - g) - Mv * (1 - q[i]) - Mv * r[i])
    m.setObjective(0.0, GRB.MINIMIZE)
    return m, s_in


def milp_verify(net, s0, y, delta, time_limit=None, threads=1):
    s0 = np.asarray(s0)
    tic = time.perf_counter()
    m, s_in = build(net, s0, y, delta)
    m.Params.Threads = threads
    m.Params.FeasibilityTol = 1e-7
    m.Params.IntFeasTol = 1e-7
    build_s = time.perf_counter() - tic
    if time_limit is not None:
        m.Params.TimeLimit = max(0.01, time_limit - build_s)
    m.optimize()
    res = {"time_s": time.perf_counter() - tic, "build_s": build_s, "n_vars": m.NumVars, "n_constrs": m.NumConstrs,
           "n_bin": m.NumBinVars, "nnz": m.NumNZs, "status": int(m.Status), "nodes": float(m.NodeCount), "witness": None}
    if m.Status == GRB.INFEASIBLE:
        res["verdict"] = "robust"
    elif m.SolCount > 0:
        adv = np.round(s_in.X).astype(int)
        ok = int(np.abs(adv - s0).sum()) <= delta and adv.min() >= 0 and adv.max() <= net.T - 1
        p = int(net.predict(adv)[0])
        if p == y:
            p = int(net.exact_predict(adv))
        res["verdict"] = "not_robust" if (ok and p != y) else "spurious"
        res["witness"] = adv.tolist()
    elif m.Status == GRB.TIME_LIMIT:
        res["verdict"] = "timeout"
    else:
        res["verdict"] = f"status_{m.Status}"
    m.dispose()
    return res


def cmd_validate(args):
    rng = np.random.default_rng(args.seed)
    agree, spurious, count, made = 0, 0, {"robust": 0, "not_robust": 0}, 0
    while made < args.trials:
        T = int(rng.integers(5, 9))
        L = int(rng.integers(1, 4))
        if T - 2 - L < 1:
            L = 2
        beta = float(rng.choice([1.0, 0.9, 0.5]))
        delta = int(rng.integers(1, 4))
        N, widths = int(rng.integers(4, 9)), [int(rng.integers(3, 7)) for _ in range(L - 1)] + [3]
        dims = [N] + widths
        scale = float(rng.choice([0.5, 1.0, 2.0]))
        W = [rng.normal(0.15, scale, size=(dims[i + 1], dims[i])) for i in range(L)]
        net = potential_rule.wrap(tk.Net(W, T, beta, theta=1.0))
        s = rng.integers(0, T, size=N)
        y = int(net.predict(s)[0])
        if y < 0:
            continue
        made += 1
        ex = potential_rule.brute(net, s, y, delta)
        ex = "not_robust" if ex else "robust"
        mi = milp_verify(net, s, y, delta)
        spurious += mi["verdict"] == "spurious"
        ok = mi["verdict"] == ex
        agree += ok
        count[ex] += 1
        if not ok:
            print("MISMATCH", made, T, L, beta, delta, ex, mi["verdict"], file=sys.stderr, flush=True)
    out = {"trials": args.trials, "agree": agree, "spurious": spurious, **count, "gurobi": gp.gurobi.version()}
    print(json.dumps(out))
    if args.output:
        json.dump(out, open(args.output, "w"), indent=1)


def cmd_run(args):
    d = json.load(open(args.results))
    cfg = d["config"]
    net = tk.load_net(cfg["net"]) if cfg.get("net") else tk.load_legacy(cfg["legacy_dir"], cfg.get("legacy_T", 5))
    net = potential_rule.wrap(net)
    if cfg.get("npz"):
        x, _ = tk.load_npz_times(cfg["npz"], cfg.get("split", "test"))
    else:
        x, _ = tk.load_times(cfg.get("dataset", "mnist"), cfg.get("split", "test"), net.T, cfg.get("raw_dir"))
    name = os.path.basename(args.results)[len("kernel_"):-len(".json")]
    out = {"network": name, "config": {"solver": "gurobi", "gurobi_version": list(gp.gurobi.version()), "threads": args.threads,
                                       "limit_s": args.limit, "deltas": args.deltas, "tie": "potential",
                                       "encoding": "full semantics, no decision horizon"}, "rows": []}
    for row in d["rows"][:args.n_rows]:
        idx, y = int(row["idx"]), int(row["pred"])
        s = x[idx]
        assert int(net.predict(s)[0]) == y
        rec = {"idx": idx, "pred": y, "milp": {}, "verifier": {}}
        for delta in args.deltas:
            b = row["bnb"].get(str(delta))
            if b:
                rec["verifier"][str(delta)] = {"verdict": b["verdict"], "time_s": b.get("time_s")}
            r = milp_verify(net, s, y, delta, time_limit=args.limit, threads=args.threads)
            r.pop("witness")
            rec["milp"][str(delta)] = r
            vv = rec["verifier"].get(str(delta), {}).get("verdict")
            flag = "  *** DISAGREEMENT ***" if r["verdict"] in ("robust", "not_robust") and vv in ("robust", "not_robust") and r["verdict"] != vv else ""
            print(f"[{name}] idx={idx:5d} D={delta} milp={r['verdict']:10s} {r['time_s']:7.2f}s vars={r['n_vars']} "
                  f"constrs={r['n_constrs']} nodes={r['nodes']:.0f} | verifier={vv}{flag}", flush=True)
        out["rows"].append(rec)
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        json.dump(out, open(args.output, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--trials", type=int, default=300)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--output", type=str, default=None)
    r = sub.add_parser("run")
    r.add_argument("--results", type=str, required=True)
    r.add_argument("--n-rows", type=int, default=10)
    r.add_argument("--deltas", type=int, nargs="+", default=[1])
    r.add_argument("--limit", type=float, default=300.0)
    r.add_argument("--threads", type=int, default=1)
    r.add_argument("--output", type=str, required=True)
    args = ap.parse_args()
    {"validate": cmd_validate, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
