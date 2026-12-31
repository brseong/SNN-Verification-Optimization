#!/usr/bin/env python3
"""The MILP baseline of milp_gurobi.py, solved with the open-source solver HiGHS through scipy.optimize.milp.

The model is built once into a solver-neutral form (MilpModel: all variables binary, a sparse constraint matrix,
row senses '<' '>' '=' and right-hand sides).  Its variables and rows are those of milp_gurobi.build, in the
same order (`check-formulation` compares the two matrices entry by entry), so HiGHS and Gurobi see the same
formulation:
  columns  z (one per option of Net.options) | a_0, f_0 | a_1, f_1 | ... | q (one per competitor)
           a_l, f_l are (n_l, cols[l]) blocks in C order, column index = offset + h * cols[l] + t
  rows     sum |d| z <= Delta ; sum_{o of pixel p} z_o <= 1 for pixels with >= 2 options
           per layer l and live column t:
             V constant (no variable term)       a(.,t) = [V(.,t) > theta]
             otherwise (big-M, M from sound bounds, strict side with eps_strict)
               A_t z - Mhi a(.,t)               <= theta - V0(.,t)           (a = 0  =>  V <= theta)
               A_t z + (Mlo - eps) a(.,t)       >= Mlo + theta - V0(.,t)     (a = 1  =>  V >= theta + eps)
             with A_t = W_0[:, pix] * dK[:, t] for l = 0 and sum_j (W_l coef_j) f_{l-1}(., j) for l > 0
             f(.,t) >= a(.,t) ; f(.,0) <= a(.,0) ; f(.,t) >= f(.,t-1) ; f(.,t) <= f(.,t-1) + a(.,t)
           sum q = 1 ; for competitor o:  sum_t f_L(y,t) - sum_t f_L(o,t) + M q_o <= M  (M - 1 if o > y under the
           lowest-index tie rule; under net.tie == 'strict' a tie is a counterexample for every o)
           potential rule (a potential_rule.PotentialNet, the rule of the paper): extra binaries r (one per
           competitor, after q), r_o <= q_o, and with S = min(cols[L], T-2) spike columns
             sum_{t<S} f_L(y,t) - sum_{t<S} f_L(o,t) + M q_o + r_o <= M      (s_o <= s_y - r_o for the chosen o)
             V_L(o,t) - V_L(y,t) - Mv g_t - Mv q_o + Mv r_o >= -2 Mv - eps   for every column t
           where g_t = f_L(y,t) - f_L(y,t-1) marks the column t = s_y - 1 that made y fire (g_{T-2} =
           1 - f_L(y,S-1) if y stays silent): the chosen competitor fires strictly earlier (r_o = 1) or ties
           with a potential at least that of y at the deciding column (o wins the tie or there is no prediction).
           This rule is built in the neutral form only (--solver highs | gurobi), not by milp_gurobi.build.
The objective is zero (feasibility problem): infeasible = robust.  The same arrays go to
  HiGHS   scipy.optimize.milp(c=0, integrality=1, bounds=[0,1], LinearConstraint(A, row_lo, row_hi)),
          options threads=1, mip_feasibility_tolerance=primal_feasibility_tolerance=1e-7 (Gurobi's
          FeasibilityTol / IntFeasTol of milp_gurobi.py), time_limit = limit - build time
  Gurobi  gurobipy addMVar(binary) + addMConstr(A, x, sense, rhs)     (--solver gurobi)
and `--solver gurobi-native` calls milp_gurobi.milp_verify, i.e. the model built by gurobipy expressions.
A witness is replayed with Net.predict and, in exact rational arithmetic, Net.exact_predict; a witness that is
not admissible or does not change the prediction is reported as 'spurious', never as 'not_robust'.

Subcommands
  validate            random small nets (same generator and seed as milp_gurobi.py) against exhaustive
                      Net.verify; optionally stored MNIST instances against Net.verify
  check-formulation   the neutral arrays equal the model of milp_gurobi.build (needs gurobipy)
  run                 the baseline on the inputs of a stored results/kernel_<net>.json
  summarize           merge `run` outputs (and a `validate` output) into one JSON and print the table

Run single-threaded, from a directory that holds data/ (see ttfs_kernel.RAW_DIRS) or with --raw-dir:
    OMP_NUM_THREADS=1 python milp_highs.py run --results results/kernel_if_T5_h200.json --deltas 2 3 \
        --n-rows 20 --limit 100 --output run_if_T5_h200.json
The same run with Gurobi on the identical arrays (needs a full license; the size-limited one stops at 2000
variables / constraints): add --solver gurobi (or --solver gurobi-native for milp_gurobi.milp_verify).
Every instance runs in a forked child that is killed at limit + --grace seconds (HiGHS overran its own time
limit by minutes in presolve on the DVS models).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import re
import sys
import time
import warnings

import numpy as np
import scipy
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

import ttfs_kernel as tk

LE, GE, EQ = "<", ">", "="                       # gurobipy sense characters
HIGHS_INFEASIBLE, HIGHS_UNB_OR_INF, HIGHS_OPTIMAL, HIGHS_TIME_LIMIT, HIGHS_MEMORY_LIMIT = 8, 9, 7, 13, 18


def highs_version():
    try:
        import scipy.optimize._highspy._core as _h
        return f"{_h.HIGHS_VERSION_MAJOR}.{_h.HIGHS_VERSION_MINOR}.{_h.HIGHS_VERSION_PATCH}"
    except Exception:                                                     # pragma: no cover
        return "unknown"


# ---------------------------------------------------------------------------------------------- model
@dataclasses.dataclass
class MilpModel:
    A: sp.csc_array          # (n_constrs, n_vars), every variable binary
    sense: np.ndarray        # '<' | '>' | '='
    rhs: np.ndarray
    opts: tk.Options         # z column o is option o
    n_vars: int
    build_s: float

    @property
    def n_constrs(self):
        return int(self.A.shape[0])

    @property
    def nnz(self):
        return int(self.A.nnz)


class _Rows:
    """Accumulates blocks of rows as COO triplets.  add(k, terms, sense, rhs) appends k rows; every term is
    (local row index array, column array, value array or scalar)."""

    def __init__(self):
        self.r, self.c, self.v, self.sense, self.rhs = [], [], [], [], []
        self.n = 0

    def add(self, k, terms, sense, rhs):
        for ri, ci, vi in terms:
            ri = np.asarray(ri)
            vi = np.broadcast_to(np.asarray(vi, dtype=np.float64), ri.shape)
            keep = vi != 0
            if not keep.all():
                ri, ci, vi = ri[keep], np.asarray(ci)[keep], vi[keep]
            self.r.append((ri + self.n).astype(np.int32))
            self.c.append(np.asarray(ci, dtype=np.int32))
            self.v.append(np.array(vi, dtype=np.float64))
        self.sense.append(np.full(k, sense, dtype="<U1"))
        self.rhs.append(np.broadcast_to(np.asarray(rhs, dtype=np.float64), (k,)).copy())
        self.n += k

    def matrix(self, n_vars):
        r, c, v = np.concatenate(self.r), np.concatenate(self.c), np.concatenate(self.v)
        self.r = self.c = self.v = None
        A = sp.csc_array((v, (r, c)), shape=(self.n, n_vars))
        del r, c, v
        A.sum_duplicates()
        return A, np.concatenate(self.sense), np.concatenate(self.rhs)


def _first_layer_bounds(net, s, opts, delta):
    """Per (h, t): V0, and the sum of the delta largest single-pixel increases / decreases.
    Identical to milp_gurobi._first_layer_bounds (kept here so that HiGHS runs do not need gurobipy)."""
    V0 = net.W[0] @ net.Kl[0][s]                                            # (n1, c0)
    if len(opts.pix) == 0:
        z = np.zeros_like(V0)
        return V0, z, z
    ch = net.W[0][:, opts.pix][:, :, None] * opts.dK[None]                 # (n1, n_opt, c0)
    up = np.maximum.reduceat(np.maximum(ch, 0.0), opts.first[:-1], axis=1)  # (n1, n_rank, c0)
    dn = np.maximum.reduceat(np.maximum(-ch, 0.0), opts.first[:-1], axis=1)
    del ch
    k = min(delta, up.shape[1])
    U = -np.partition(-up, k - 1, axis=1)[:, :k].sum(1)
    D = -np.partition(-dn, k - 1, axis=1)[:, :k].sum(1)
    return V0, U, D


def build(net, s, y, delta, eps_strict=None):
    """Solver-neutral form of milp_gurobi.build(net, s, y, delta): same variables, rows, order and constants."""
    tic = time.perf_counter()
    s = np.asarray(s)
    theta, T = net.theta, net.T
    if eps_strict is None:
        eps_strict = 1e-6 * max(1.0, abs(theta))
    opts = net.options(s, delta)
    n_opt = len(opts.pix)
    # column layout = order of the addMVar calls of milp_gurobi.build
    zcol = np.arange(n_opt)
    nxt = n_opt
    acol, fcol = [], []
    for l in range(net.L):
        n, c = net.W[l].shape[0], net.cols[l]
        acol.append(nxt + np.arange(n * c).reshape(n, c))
        nxt += n * c
        fcol.append(nxt + np.arange(n * c).reshape(n, c))
        nxt += n * c
    nout = net.W[-1].shape[0]
    comp = [o for o in range(nout) if o != y]
    qcol = nxt + np.arange(len(comp))
    nxt += len(comp)
    potential = hasattr(net, "_decide_pot")                # potential_rule.PotentialNet
    if potential:
        rcol = nxt + np.arange(len(comp))
        nxt += len(comp)
    VL = {}                                                # last layer: column t -> (terms, const) of V_L(., t)

    R = _Rows()
    if n_opt:
        R.add(1, [(np.zeros(n_opt, dtype=np.int64), zcol, np.abs(opts.off).astype(float))], LE, float(delta))
        multi = np.nonzero(np.diff(opts.first) > 1)[0]                     # ranks with >= 2 options
        if len(multi):
            sel = np.isin(opts.rank, multi)
            R.add(len(multi), [(np.searchsorted(multi, opts.rank[sel]), zcol[sel], 1.0)], LE, 1.0)
    V0, U, D = _first_layer_bounds(net, s, opts, delta)
    eps_pad = 1e-6 * (1.0 + np.abs(V0).max())
    for l in range(net.L):
        c = net.cols[l]
        n = net.W[l].shape[0]
        ar = np.arange(n)
        a, f = acol[l], fcol[l]
        if l == 0:
            hi = V0 + U - theta + eps_pad
            lo = V0 - D - theta - eps_pad
        else:
            hi = np.repeat(np.maximum(net.W[l], 0).sum(1)[:, None], c, axis=1) - theta + eps_pad
            lo = np.repeat(np.minimum(net.W[l], 0).sum(1)[:, None], c, axis=1) - theta - eps_pad
            n_prev = net.W[l].shape[1]
        for t in range(c):
            terms, const = None, 0.0
            if l == 0:
                if n_opt:
                    js = np.nonzero(opts.dK[:, t])[0]
                    blk = net.W[0][:, opts.pix[js]] * opts.dK[js, t][None, :]          # (n1, |js|)
                    terms = [(np.repeat(ar, len(js)), np.tile(zcol[js], n), blk.ravel())]
                    const = V0[:, t]
            else:
                Kl = net.K
                coef = np.zeros(net.cols[l - 1])
                for j in range(min(t, net.cols[l - 1])):
                    k1 = Kl[j + 1, t] if j + 1 <= t else 0.0
                    k2 = Kl[j + 2, t] if j + 2 <= t else 0.0
                    coef[j] = k1 - k2
                js = np.nonzero(coef)[0]
                if len(js):
                    terms = [(np.repeat(ar, n_prev), np.tile(fcol[l - 1][:, j], n), (net.W[l] * coef[j]).ravel())
                             for j in js]
            if l == net.L - 1:
                VL[t] = (terms, const if terms is not None else (V0[:, t] if l == 0 else np.zeros(n)))
            if terms is None:                                                   # constant potential
                val = V0[:, t] if l == 0 else np.zeros(n)
                R.add(n, [(ar, a[:, t], 1.0)], EQ, (val > theta).astype(float))
            else:
                Mhi = np.maximum(hi[:, t], eps_strict)
                Mlo = np.minimum(lo[:, t], 0.0)
                R.add(n, terms + [(ar, a[:, t], -Mhi)], LE, theta - const)
                R.add(n, terms + [(ar, a[:, t], Mlo - eps_strict)], GE, Mlo + theta - const)
            R.add(n, [(ar, f[:, t], 1.0), (ar, a[:, t], -1.0)], GE, 0.0)
            if t == 0:
                R.add(n, [(ar, f[:, t], 1.0), (ar, a[:, t], -1.0)], LE, 0.0)
            else:
                R.add(n, [(ar, f[:, t], 1.0), (ar, f[:, t - 1], -1.0)], GE, 0.0)
                R.add(n, [(ar, f[:, t], 1.0), (ar, f[:, t - 1], -1.0), (ar, a[:, t], -1.0)], LE, 0.0)
    cL = net.cols[-1]
    fL = fcol[-1]
    R.add(1, [(np.zeros(len(comp), dtype=np.int64), qcol, 1.0)], EQ, 1.0)
    M = float(T + 1)
    z0 = np.zeros(cL, dtype=np.int64)
    one = np.zeros(1, dtype=np.int64)
    for i, o in enumerate(comp):           # s_o - s_y = sum_t f_L(y,t) - sum_t f_L(o,t) <= M (1 - q_i) [- 1]
        if potential:
            continue
        R.add(1, [(z0, fL[y], 1.0), (z0, fL[o], -1.0), (one, qcol[i:i + 1], M)],
              LE, M if (o < y or getattr(net, "tie", "index") == "strict") else M - 1.0)
    if potential:
        S = min(cL, T - 2)                 # columns whose crossing gives a spike before the terminal time
        assert cL == S + 1, "the potential rule needs the output potential at column T - 2"
        zS = np.zeros(S, dtype=np.int64)
        kscale = max(1.0, float(np.abs(net.K).max()))
        Mv = kscale * float(hi.max() - lo.min()) + 1.0     # |V_L(o,t) - V_L(y,t)| <= Mv (hi, lo of the last layer)

        def row_of(terms, k):              # the entries of row k of a block of `terms`, as one-row terms
            out = []
            for ri, ci, vi in terms or []:
                ri = np.asarray(ri)
                sel = ri == k
                vi = np.broadcast_to(np.asarray(vi, dtype=np.float64), ri.shape)
                out.append((np.zeros(int(sel.sum()), dtype=np.int64), np.asarray(ci)[sel], vi[sel]))
            return out

        for i, o in enumerate(comp):
            R.add(1, [(zS, fL[y, :S], 1.0), (zS, fL[o, :S], -1.0), (one, qcol[i:i + 1], M), (one, rcol[i:i + 1], 1.0)],
                  LE, M)
            R.add(1, [(one, rcol[i:i + 1], 1.0), (one, qcol[i:i + 1], -1.0)], LE, 0.0)
            for t in range(cL):
                terms, const = VL[t]
                const = np.broadcast_to(np.asarray(const, dtype=np.float64), (nout,))
                row = row_of(terms, o) + [(a, b, -c) for a, b, c in row_of(terms, y)]
                # g_t = f(y,t) - f(y,t-1) for t < S ; g_S = 1 - f(y,S-1)
                if t < S:
                    row.append((one, fL[y, t:t + 1], -Mv))
                    if t > 0:
                        row.append((one, fL[y, t - 1:t], Mv))
                    rhs = -2.0 * Mv
                else:
                    row.append((one, fL[y, S - 1:S], Mv))
                    rhs = -Mv
                row += [(one, qcol[i:i + 1], -Mv), (one, rcol[i:i + 1], Mv)]
                R.add(1, row, GE, rhs - eps_strict - (const[o] - const[y]))
    A, sense, rhs = R.matrix(nxt)
    return MilpModel(A, sense, rhs, opts, nxt, time.perf_counter() - tic)


# ---------------------------------------------------------------------------------------------- solvers
@contextlib.contextmanager
def _stdout_to(path):
    """Redirect the process-level stdout (file descriptor 1, used by the HiGHS C++ code) to a file."""
    if not path:
        yield
        return
    import ctypes
    libc = ctypes.CDLL(None)
    sys.stdout.flush()
    libc.fflush(None)
    saved = os.dup(1)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(fd, 1)
    os.close(fd)
    try:
        yield
    finally:
        sys.stdout.flush()
        libc.fflush(None)
        os.dup2(saved, 1)
        os.close(saved)


def solve_highs(model, time_limit, threads=1, log_file=None, presolve=True):
    """Returns (kind, x, info); kind in infeasible | feasible | timeout | memout | status_<k>."""
    n = model.n_vars
    row_lo = np.where(model.sense == LE, -np.inf, model.rhs)
    row_hi = np.where(model.sense == GE, np.inf, model.rhs)
    options = {"disp": False, "presolve": bool(presolve), "threads": int(threads), "random_seed": 0,
               "mip_feasibility_tolerance": 1e-7, "primal_feasibility_tolerance": 1e-7}
    if time_limit is not None:
        options["time_limit"] = float(max(0.01, time_limit))
    if log_file:                         # HiGHS ignores log_file when set through scipy: capture the console
        options["disp"] = True
    with warnings.catch_warnings(), _stdout_to(log_file):
        warnings.simplefilter("ignore", RuntimeWarning)               # "options passed to HiGHS verbatim"
        res = milp(c=np.zeros(n), integrality=np.ones(n, dtype=np.uint8), bounds=Bounds(0.0, 1.0),
                   constraints=LinearConstraint(model.A, row_lo, row_hi), options=options)
    m = re.search(r"HiGHS Status (\d+)", res.message or "")
    hstat = int(m.group(1)) if m else -1
    info = {"highs_status": hstat, "message": res.message, "mip_node_count": res.get("mip_node_count"),
            "mip_gap": res.get("mip_gap")}
    if log_file and os.path.exists(log_file):
        txt = open(log_file).read()
        for key, pat in (("mip_node_count", r"^\s*Nodes\s+(\d+)"), ("lp_iterations", r"^\s*LP iterations\s+(\d+)"),
                         ("presolve_rows_cols", r"Presolve reductions: rows (\d+)\(-?\d+\); columns (\d+)")):
            mm = re.search(pat, txt, re.M)
            if mm:
                info[key] = [int(g) for g in mm.groups()] if len(mm.groups()) > 1 else int(mm.group(1))
    if hstat in (HIGHS_INFEASIBLE, HIGHS_UNB_OR_INF):     # all variables in [0, 1]: unbounded is impossible
        return "infeasible", None, info
    if res.x is not None:
        return "feasible", np.asarray(res.x), info
    if hstat == HIGHS_TIME_LIMIT:
        return "timeout", None, info
    if hstat == HIGHS_MEMORY_LIMIT:
        return "memout", None, info
    return f"status_{hstat}", None, info


def solve_gurobi(model, time_limit, threads=1, log_file=None, presolve=True):
    """The same arrays through gurobipy's matrix interface (FeasibilityTol / IntFeasTol as milp_gurobi.py)."""
    import gurobipy as gp
    from gurobipy import GRB
    m = gp.Model("ttfs_nonrobust")
    m.Params.OutputFlag = 0
    if log_file:
        m.Params.LogFile = str(log_file)
    x = m.addMVar(model.n_vars, vtype=GRB.BINARY, name="x")
    m.addMConstr(model.A.tocsr(), x, model.sense, model.rhs)
    m.setObjective(0.0, GRB.MINIMIZE)
    m.Params.Threads = threads
    m.Params.FeasibilityTol = 1e-7
    m.Params.IntFeasTol = 1e-7
    if not presolve:
        m.Params.Presolve = 0
    if time_limit is not None:
        m.Params.TimeLimit = max(0.01, time_limit)
    m.optimize()
    info = {"gurobi_status": int(m.Status), "mip_node_count": float(m.NodeCount)}
    if m.Status == GRB.INFEASIBLE:
        kind, xx = "infeasible", None
    elif m.SolCount > 0:
        kind, xx = "feasible", np.asarray(x.X)
    elif m.Status == GRB.TIME_LIMIT:
        kind, xx = "timeout", None
    else:
        kind, xx = f"status_{m.Status}", None
    m.dispose()
    return kind, xx, info


def replay(net, s, y, delta, opts, zz):
    """Adversarial input of a 0/1 option vector; prediction in float and exact rational arithmetic."""
    sel = np.nonzero(zz)[0]
    adv = np.asarray(s).copy()
    np.add.at(adv, opts.pix[sel], opts.off[sel])
    admissible = bool(len(np.unique(opts.pix[sel])) == len(sel) and int(np.abs(opts.off[sel]).sum()) <= delta
                      and adv.min() >= 0 and adv.max() <= net.T - 1)
    p_float = int(net.predict(adv)[0])
    p_exact = int(net.exact_predict(adv))
    return adv, admissible, p_float, p_exact


def milp_verify(net, s, y, delta, time_limit=None, threads=1, solver="highs", log_file=None, presolve=True,
                on_built=None, on_solved=None):
    """Verdict robust | not_robust | timeout | spurious | memout | status_<k>, with model size and times.
    on_built(dict) is called with the model size before solving, on_solved() after solving (before the
    exact replay of a witness, which is not part of the solve time)."""
    s = np.asarray(s)
    if solver == "gurobi-native":
        import milp_gurobi
        r = milp_gurobi.milp_verify(net, s, y, delta, time_limit=time_limit, threads=threads)
        r.update(solver=solver, solve_s=r["time_s"] - r["build_s"], nnz=None, n_options=None)
        if r.get("witness") is not None:                   # same exact replay as for the neutral model
            adv = np.asarray(r["witness"])
            ch = np.nonzero(adv != s)[0]
            r["admissible"] = bool(int(np.abs(adv - s).sum()) <= delta and adv.min() >= 0 and adv.max() <= net.T - 1)
            r["replay_float"], r["replay_exact"] = int(net.predict(adv)[0]), int(net.exact_predict(adv))
            r["witness"] = [[int(p), int(adv[p] - s[p])] for p in ch]
            if r["verdict"] == "not_robust" and not (r["admissible"] and r["replay_exact"] != y):
                r["verdict"] = "spurious"
        return r
    tic = time.perf_counter()
    model = build(net, s, y, delta)
    build_s = time.perf_counter() - tic
    res = {"solver": solver, "build_s": build_s, "n_vars": model.n_vars, "n_bin": model.n_vars,
           "n_constrs": model.n_constrs, "nnz": model.nnz, "n_options": int(len(model.opts.pix)),
           "presolve": bool(presolve), "witness": None}
    if on_built is not None:
        on_built(dict(res))
    left = None if time_limit is None else time_limit - build_s
    if left is not None and left <= 0:
        kind, x, info = "timeout", None, {"note": "model building exceeded the time limit"}
    else:
        solve = solve_highs if solver == "highs" else solve_gurobi
        kind, x, info = solve(model, left, threads, log_file, presolve)
    res["time_s"] = time.perf_counter() - tic
    res["solve_s"] = res["time_s"] - build_s
    res.update(info)
    if on_solved is not None:
        on_solved()
    if kind == "infeasible":
        res["verdict"] = "robust"
    elif kind == "feasible":
        zz = np.round(x[:len(model.opts.pix)]).astype(int)
        t0 = time.perf_counter()
        adv, admissible, p_float, p_exact = replay(net, s, y, delta, model.opts, zz)
        res["replay_s"] = time.perf_counter() - t0
        res.update(replay_float=p_float, replay_exact=p_exact, admissible=admissible)
        res["verdict"] = "not_robust" if admissible and p_exact != y else "spurious"
        res["witness"] = [[int(model.opts.pix[o]), int(model.opts.off[o])] for o in np.nonzero(zz)[0]]
    else:
        res["verdict"] = kind
    return res



def _guarded_child(conn, net, s, y, delta, kw):
    try:
        r = milp_verify(net, s, y, delta, on_built=lambda size: conn.send(("built", size)),
                        on_solved=lambda: conn.send(("solved", None)), **kw)
    except MemoryError:
        r = {"verdict": "memout", "note": "MemoryError in the solver process"}
    conn.send(("result", r))
    conn.close()


def guarded_verify(net, s, y, delta, time_limit, grace=30.0, **kw):
    """milp_verify in a forked child process that is killed at time_limit + grace seconds of wall-clock time.
    HiGHS does not check its time limit everywhere in presolve; on the largest models it overran it by
    minutes.  A killed run is a 'timeout' (hard_kill=True); a child that dies without an answer (e.g. killed
    for lack of memory) is 'crashed'.  The model size is reported by the child before it starts solving."""
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    rd, wr = ctx.Pipe(duplex=False)
    tic = time.perf_counter()
    proc = ctx.Process(target=_guarded_child, args=(wr, net, s, y, delta, dict(kw, time_limit=time_limit)))
    proc.start()
    wr.close()
    size, result = {}, None
    deadline = tic + time_limit + grace
    try:
        while result is None:
            left = deadline - time.perf_counter()
            if left <= 0 or not rd.poll(left):
                break
            tag, val = rd.recv()
            if tag == "built":
                size = val
            elif tag == "solved":                        # the exact replay of a witness is not timed
                deadline = time.perf_counter() + 3600.0
            else:
                result = val
    except EOFError:
        pass
    if result is None:
        killed = proc.is_alive()
        if killed:
            proc.kill()
        proc.join()
        result = dict(size, verdict="timeout" if killed else "crashed", hard_kill=killed, exitcode=proc.exitcode,
                      time_s=time.perf_counter() - tic, witness=None)
        if "build_s" in size:
            result["solve_s"] = result["time_s"] - size["build_s"]
    else:
        proc.join()
    return result

# ---------------------------------------------------------------------------------------------- validation
def random_instances(trials, seed, tie="index"):
    """The random small networks of milp_gurobi.py's validation (same generator, same sequence).
    Under tie == 'strict' a draw whose clean output is tied has no prediction; it is skipped and drawing continues
    until `trials` instances are produced (under 'index' no draw is skipped, so the sequence is unchanged)."""
    rng = np.random.default_rng(seed)
    trial, made = -1, 0
    while made < trials:
        trial += 1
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
        net = tk.Net(W, T, beta, theta=1.0)
        if tie == "potential":
            import potential_rule
            net = potential_rule.wrap(net)
        else:
            net.tie = tie
        s = rng.integers(0, T, size=N)
        y = int(net.predict(s)[0])
        if y < 0:
            continue
        made += 1
        yield trial, net, s, y, delta, dict(T=T, L=L, beta=beta, delta=delta, N=N)


def load_stored(results_path, raw_dir=None):
    """Network, input times and the stored result of results/kernel_<net>.json."""
    d = json.load(open(results_path))
    cfg = d["config"]
    net = tk.load_net(cfg["net"]) if cfg.get("net") else tk.load_legacy(cfg["legacy_dir"], cfg.get("legacy_T", 5))
    if cfg.get("tie") == "potential":                     # decision rule of the stored run
        import potential_rule
        net = potential_rule.wrap(net)
    else:
        net.tie = cfg.get("tie", "index")
    if cfg.get("npz"):
        x, _ = tk.load_npz_times(cfg["npz"], cfg.get("split", "test"))
    else:
        x, _ = tk.load_times(cfg.get("dataset", "mnist"), cfg.get("split", "test"), net.T,
                             raw_dir or cfg.get("raw_dir"))
    return net, x, d


def cmd_validate(args):
    pre = args.presolve == "on"
    out = {"solver": args.solver, "tie": args.tie, "threads": args.threads, "presolve": args.presolve, "highs_version": highs_version(),
           "random": None, "stored": []}
    agree, count, spurious, replayed, mism = 0, {"robust": 0, "not_robust": 0}, 0, 0, []
    for trial, net, s, y, delta, meta in random_instances(args.trials, args.seed, args.tie):
        ex = net.verify(s, y, delta, use_bound=False, mode="ball")
        mi = milp_verify(net, s, y, delta, threads=args.threads, solver=args.solver, presolve=pre)
        spurious += mi["verdict"] == "spurious"
        if mi["verdict"] == "not_robust":
            replayed += int(mi["replay_exact"] != y and mi["admissible"])
        ok = mi["verdict"] == ex["verdict"]
        agree += ok
        count[ex["verdict"]] += 1
        if not ok:
            mism.append({"trial": trial, **meta, "exact": ex["verdict"], "milp": mi["verdict"]})
            print("MISMATCH", trial, meta, ex["verdict"], mi["verdict"], file=sys.stderr, flush=True)
    out["random"] = {"trials": args.trials, "seed": args.seed, "agree": agree, "spurious": spurious, **count,
                     "milp_not_robust_replayed_exactly": replayed, "mismatches": mism}
    print(json.dumps({k: v for k, v in out["random"].items() if k != "mismatches"}), flush=True)
    for path in args.stored or []:
        net, x, d = load_stored(path, args.raw_dir)
        name = os.path.basename(path)[len("kernel_"):-len(".json")]
        for row in d["rows"][:args.stored_rows]:
            s, y = x[row["idx"]], int(row["pred"])
            for delta in args.stored_deltas:
                ex = net.verify(s, y, delta, use_bound=True, mode="split", time_limit=args.limit)
                mi = guarded_verify(net, s, y, delta, args.limit, threads=args.threads, solver=args.solver,
                                    presolve=pre)
                rec = {"network": name, "idx": int(row["idx"]), "delta": delta, "verify": ex["verdict"],
                       "verify_s": ex["time_s"], "milp": mi["verdict"], "milp_s": mi["time_s"],
                       "stored_bnb": row["bnb"].get(str(delta), {}).get("verdict"),
                       "n_vars": mi.get("n_vars"), "n_constrs": mi.get("n_constrs"), "nnz": mi.get("nnz")}
                if mi["verdict"] == "not_robust":
                    rec["replayed_exactly"] = bool(mi["replay_exact"] != y and mi["admissible"])
                out["stored"].append(rec)
                print(json.dumps(rec), flush=True)
    st = out["stored"]
    dec = [r for r in st if r["milp"] in ("robust", "not_robust") and r["verify"] in ("robust", "not_robust")]
    out["stored_summary"] = {"instances": len(st), "both_decided": len(dec),
                             "agree": sum(r["milp"] == r["verify"] for r in dec),
                             "robust": sum(r["verify"] == "robust" for r in dec),
                             "not_robust": sum(r["verify"] == "not_robust" for r in dec),
                             "milp_not_robust_replayed_exactly": sum(r.get("replayed_exactly", False) for r in st),
                             "spurious": sum(r["milp"] == "spurious" for r in st),
                             "milp_timeout": sum(r["milp"] == "timeout" for r in st)}
    if st:
        print(json.dumps(out["stored_summary"]), flush=True)
    if args.output:
        json.dump(out, open(args.output, "w"), indent=1)


def cmd_check_formulation(args):
    """Compare the neutral arrays with the gurobipy model of milp_gurobi.build."""
    import milp_gurobi

    def compare(net, s, y, delta):
        mg, _, _ = milp_gurobi.build(net, s, y, delta)
        mg.update()
        Ag = sp.csr_array(mg.getA())
        Ag.eliminate_zeros()
        cons = mg.getConstrs()
        sg = np.array(mg.getAttr("Sense", cons))
        rg = np.array(mg.getAttr("RHS", cons))
        vt = set(mg.getAttr("VType", mg.getVars()))
        mine = build(net, s, y, delta)
        Am = sp.csr_array(mine.A)
        Am.eliminate_zeros()
        same_shape = Ag.shape == Am.shape
        r = {"shape_g": list(Ag.shape), "shape_h": list(Am.shape), "vtypes": sorted(vt)}
        if same_shape:
            dA = abs(Ag - Am)
            r.update(max_abs_dA=float(dA.max()) if dA.nnz else 0.0, nnz_g=int(Ag.nnz), nnz_h=int(Am.nnz),
                     sense_equal=bool((sg == mine.sense).all()),
                     max_abs_drhs=float(np.abs(rg - mine.rhs).max()) if len(rg) else 0.0)
            scale = 1e-9 * max(1.0, float(abs(Ag).max()) if Ag.nnz else 1.0)
            r["identical"] = bool(r["sense_equal"] and r["max_abs_dA"] <= scale and r["max_abs_drhs"] <= scale
                                  and Ag.nnz == Am.nnz and vt == {"B"})
        else:
            r["identical"] = False
        mg.dispose()
        return r

    res = {"random": [], "stored": []}
    for trial, net, s, y, delta, meta in random_instances(args.trials, args.seed, args.tie):
        r = compare(net, s, y, delta)
        res["random"].append({"trial": trial, **meta, **r})
        if not r["identical"]:
            print("DIFFERENT", trial, meta, r, file=sys.stderr, flush=True)
    for path in args.stored or []:
        net, x, d = load_stored(path, args.raw_dir)
        for row in d["rows"][:args.stored_rows]:
            for delta in args.stored_deltas:
                r = compare(net, x[row["idx"]], int(row["pred"]), delta)
                res["stored"].append({"results": os.path.basename(path), "idx": row["idx"], "delta": delta, **r})
                print(json.dumps(res["stored"][-1]), flush=True)
    allr = res["random"] + res["stored"]
    res["summary"] = {"compared": len(allr), "identical": sum(r["identical"] for r in allr)}
    print(json.dumps(res["summary"]), flush=True)
    if args.output:
        json.dump(res, open(args.output, "w"), indent=1)


# ---------------------------------------------------------------------------------------------- baseline run
def _dump(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def cmd_run(args):
    net, x, d = load_stored(args.results, args.raw_dir)
    name = args.name or os.path.basename(args.results)[len("kernel_"):-len(".json")]
    rows_in = d["rows"][args.start_row:args.start_row + args.n_rows]
    out = {"network": name, "results": os.path.abspath(args.results),
           "config": {"solver": args.solver, "highs_version": highs_version(), "scipy_version": scipy.__version__,
                      "threads": args.threads, "limit_s": args.limit, "deltas": args.deltas,
                      "presolve": args.presolve, "hard_kill_after_s": args.limit + args.grace,
                      "no_skip": bool(args.no_skip),
                      "rows": [args.start_row, args.start_row + len(rows_in)],
                      "limit_note": "the limit covers model building and solving (solver limit = limit - build); "
                                    "the solver process is killed at limit + grace seconds",
                      "inheritance": "a not_robust verdict at a smaller budget is inherited by larger budgets "
                                     "(robustness is monotone in Delta); after a timeout or memout the larger "
                                     "budgets of that input are skipped",
                      "stored_verifier_config": d["config"]},
           "model": d.get("model"), "rows": []}
    print(f"[{name}] layers {[w.shape for w in net.W]} T={net.T} rows {len(rows_in)} deltas {args.deltas} "
          f"solver {args.solver} (HiGHS {highs_version()}, threads {args.threads}, presolve {args.presolve}) "
          f"limit {args.limit}s", flush=True)
    for row in rows_in:
        idx, y = int(row["idx"]), int(row["pred"])
        s = x[idx]
        assert int(net.predict(s)[0]) == y, f"stored prediction does not replay for idx {idx}"
        rec = {"idx": idx, "pred": y, "milp": {}, "verifier": {}}
        state = None
        for delta in args.deltas:
            b = row["bnb"].get(str(delta))
            if b is not None:
                rec["verifier"][str(delta)] = {"verdict": b["verdict"], "time_s": b.get("time_s"),
                                               "inherited": bool(b.get("inherited", False))}
            if state == "not_robust":
                rec["milp"][str(delta)] = {"verdict": "not_robust", "inherited": True, "time_s": 0.0}
                continue
            if state == "unresolved":
                rec["milp"][str(delta)] = {"verdict": "skipped", "time_s": None}
                continue
            log_file = os.path.join(args.log_dir, f"{name}_{idx}_d{delta}.log") if args.log_dir else None
            r = guarded_verify(net, s, y, delta, args.limit, grace=args.grace, threads=args.threads,
                               solver=args.solver, log_file=log_file, presolve=args.presolve == "on")
            rec["milp"][str(delta)] = r
            if r["verdict"] == "not_robust":
                state = "not_robust"
            elif r["verdict"] not in ("robust", "spurious") and not args.no_skip:
                state = "unresolved"
            vv = rec["verifier"].get(str(delta), {}).get("verdict")
            flag = ""
            if r["verdict"] in ("robust", "not_robust") and vv in ("robust", "not_robust") and r["verdict"] != vv:
                flag = "  *** DISAGREEMENT WITH THE VERIFIER ***"
            print(f"[{name}] idx={idx:5d} D={delta} milp={r['verdict']:10s} {r['time_s']:7.2f}s "
                  f"(build {_f(r.get('build_s'))}s) vars={r.get('n_vars')} constrs={r.get('n_constrs')} "
                  f"nnz={r.get('nnz')} nodes={r.get('mip_node_count')} "
                  f"| verifier={vv} {rec['verifier'].get(str(delta), {}).get('time_s')}{flag}", flush=True)
        out["rows"].append(rec)
        _dump(out, args.output)
    _dump(out, args.output)


# ---------------------------------------------------------------------------------------------- summary
DECIDED = ("robust", "not_robust")


def summarize_run(run):
    """Per budget: MILP and stored-verifier counts on the same inputs, model sizes, disagreements."""
    rows = run["rows"]
    summ, dis, spur = {}, [], []
    for delta in run["config"]["deltas"]:
        key = str(delta)
        m = [r["milp"][key] for r in rows]
        v = [r["verifier"].get(key, {"verdict": "missing"}) for r in rows]
        ran = [e for e in m if e["verdict"] != "skipped" and not e.get("inherited")]
        dec = [e for e in ran if e["verdict"] in DECIDED]
        vran = [e for e in v if e["verdict"] in DECIDED and not e.get("inherited")]
        sizes = [e for e in ran if "n_vars" in e]
        s = {"inputs": len(rows),
             "milp": {"ran": len(ran), "decided": len(dec),
                      "robust": sum(e["verdict"] == "robust" for e in dec),
                      "not_robust": sum(e["verdict"] == "not_robust" for e in dec),
                      "not_robust_inherited": sum(bool(e.get("inherited")) for e in m),
                      "timeout": sum(e["verdict"] == "timeout" for e in ran),
                      "timeout_hard_kill": sum(bool(e.get("hard_kill")) for e in ran),
                      "spurious": sum(e["verdict"] == "spurious" for e in ran),
                      "other": sum(e["verdict"] not in DECIDED + ("timeout", "spurious") for e in ran),
                      "skipped": sum(e["verdict"] == "skipped" for e in m),
                      "decided_incl_inherited": sum(e["verdict"] in DECIDED for e in m),
                      "mean_time_decided_s": float(np.mean([e["time_s"] for e in dec])) if dec else None,
                      "median_time_decided_s": float(np.median([e["time_s"] for e in dec])) if dec else None,
                      "mean_build_s": float(np.mean([e["build_s"] for e in sizes])) if sizes else None},
             "verifier": {"decided_incl_inherited": sum(e["verdict"] in DECIDED for e in v),
                          "ran_decided": len(vran),
                          "robust": sum(e["verdict"] == "robust" for e in v),
                          "not_robust": sum(e["verdict"] == "not_robust" for e in v),
                          "timeout": sum(e["verdict"] == "timeout" for e in v),
                          "skipped": sum(e["verdict"] == "skipped" for e in v),
                          "mean_time_ran_decided_s": float(np.mean([e["time_s"] for e in vran])) if vran else None},
             "model_size": {k: {"mean": float(np.mean([e[k] for e in sizes])), "min": int(min(e[k] for e in sizes)),
                                "max": int(max(e[k] for e in sizes))}
                            for k in ("n_vars", "n_bin", "n_constrs", "nnz", "n_options")
                            if all(e.get(k) is not None for e in sizes)} if sizes else None}
        # verifier mean time on the inputs the MILP decided by itself (paired comparison)
        dec_ids = {id(e) for e in dec}
        pair = [(e, vv) for e, vv in zip(m, v)
                if id(e) in dec_ids and vv["verdict"] in DECIDED and not vv.get("inherited")]
        s["paired"] = {"n": len(pair),
                       "milp_mean_s": float(np.mean([e["time_s"] for e, _ in pair])) if pair else None,
                       "verifier_mean_s": float(np.mean([vv["time_s"] for _, vv in pair])) if pair else None}
        agree = 0
        for r, e, vv in zip(rows, m, v):
            if e["verdict"] in DECIDED and vv["verdict"] in DECIDED:
                if e["verdict"] == vv["verdict"]:
                    agree += 1
                else:
                    dis.append({"network": run["network"], "idx": r["idx"], "delta": delta, "milp": e["verdict"],
                                "verifier": vv["verdict"], "witness": e.get("witness")})
            if e["verdict"] == "spurious":
                spur.append({"network": run["network"], "idx": r["idx"], "delta": delta,
                             "admissible": e.get("admissible"), "replay_float": e.get("replay_float"),
                             "replay_exact": e.get("replay_exact")})
        s["both_decided"] = sum(e["verdict"] in DECIDED and vv["verdict"] in DECIDED for e, vv in zip(m, v))
        s["agree"] = agree
        summ[key] = s
    return summ, dis, spur


def _f(x, fmt="%.2f"):
    return "-" if x is None else fmt % x


def cmd_summarize(args):
    runs = [json.load(open(p)) for p in args.runs]
    out = {"description": "MILP baseline (shift-indicator model of milp_gurobi.py) solved with HiGHS via "
                          "scipy.optimize.milp, on the inputs of the stored verifier runs; verdicts compared with "
                          "the stored branch-and-bound verdicts (results/kernel_<net>.json, 'bnb').",
           "solver": runs[0]["config"]["solver"] if runs else None, "highs_version": highs_version(),
           "scipy_version": scipy.__version__,
           "threads": runs[0]["config"]["threads"] if runs else None,
           "threads_note": "HiGHS threads=1 (and OMP/BLAS threads 1) for comparability with the single-threaded "
                           "verifier; at most 2 solver processes ran at a time on a shared 12-core machine",
           "limit_s": runs[0]["config"]["limit_s"] if runs else None,
           "inheritance": runs[0]["config"]["inheritance"] if runs else None,
           "validation": {os.path.basename(f): json.load(open(f)) for f in args.validation or []},
           "formulation_check": {os.path.basename(f): json.load(open(f)).get("summary")
                                 for f in args.formulation_check or []},
           "attachments": {kv.split("=", 1)[0]: json.load(open(kv.split("=", 1)[1])) for kv in args.attach or []},
           "networks": {}, "disagreements": [], "spurious": []}
    supp = [json.load(open(p)) for p in args.supp_runs or []]
    out["supplementary"] = {}
    for section, rs in (("networks", runs), ("supplementary", supp)):
        for run in rs:
            summ, dis, spur = summarize_run(run)
            out[section][run["network"]] = {"results": run["results"], "config": run["config"],
                                            "model": run["model"], "summary": summ, "rows": run["rows"]}
            out["disagreements"] += dis
            out["spurious"] += spur
    hdr = (f"{'network':40s} {'D':>2s} | {'MILP ran':>8s} {'dec':>4s} {'R':>3s} {'N':>3s} {'N(inh)':>6s} {'T':>3s} "
           f"{'sp':>3s} {'skip':>4s} {'mean s':>7s} | {'verif dec':>9s} {'ran-dec':>7s} {'T':>3s} {'mean s':>7s} | "
           f"{'paired n':>8s} {'MILP s':>7s} {'verif s':>7s} | {'vars':>8s} {'bins':>8s} {'constrs':>8s} {'nnz':>10s}")
    print(f"solver HiGHS {highs_version()} via scipy {scipy.__version__}.optimize.milp, threads=1, "
          f"limit {out['limit_s']} s per instance (build + solve), hard kill at limit + 30 s")
    for section in ("networks", "supplementary"):
        if not out[section]:
            continue
        print(f"\n{section}:")
        print(hdr)
        print("-" * len(hdr))
        for name, net in out[section].items():
            for key, s in net["summary"].items():
                mm, vv, ms = s["milp"], s["verifier"], s["model_size"]
                print(f"{name:40s} {key:>2s} | {mm['ran']:8d} {mm['decided']:4d} {mm['robust']:3d} {mm['not_robust']:3d} "
                      f"{mm['not_robust_inherited']:6d} {mm['timeout']:3d} {mm['spurious']:3d} {mm['skipped']:4d} "
                      f"{_f(mm['mean_time_decided_s']):>7s} | {vv['decided_incl_inherited']:6d}/{s['inputs']:<2d} "
                      f"{vv['ran_decided']:7d} {vv['timeout']:3d} {_f(vv['mean_time_ran_decided_s']):>7s} | "
                      f"{s['paired']['n']:8d} {_f(s['paired']['milp_mean_s']):>7s} "
                      f"{_f(s['paired']['verifier_mean_s']):>7s} | "
                      + (f"{ms['n_vars']['mean']:8.0f} {ms['n_bin']['mean']:8.0f} {ms['n_constrs']['mean']:8.0f} "
                         f"{ms['nnz']['mean']:10.0f}" if ms else ""))
    allsum = [s for sec in ("networks", "supplementary") for n in out[sec].values() for s in n["summary"].values()]
    print(f"\ndecided MILP verdicts compared with the verifier (incl. inherited, all sections): "
          f"{sum(s['both_decided'] for s in allsum)}, agree {sum(s['agree'] for s in allsum)}, "
          f"disagreements {len(out['disagreements'])}, spurious witnesses {len(out['spurious'])}")
    for x in out["disagreements"]:
        print("CRITICAL DISAGREEMENT", json.dumps(x))
    _dump(out, args.output)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    solver_kw = dict(choices=["highs", "gurobi", "gurobi-native"], default="highs")

    v = sub.add_parser("validate", help="agreement with Net.verify on random small nets and stored instances")
    v.add_argument("--trials", type=int, default=300)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--tie", choices=["index", "strict", "potential"], default="index", help="decision rule of the random nets")
    v.add_argument("--solver", **solver_kw)
    v.add_argument("--threads", type=int, default=1)
    v.add_argument("--presolve", choices=["on", "off"], default="on")
    v.add_argument("--stored", type=str, nargs="*", default=None, help="results/kernel_<net>.json files")
    v.add_argument("--stored-rows", type=int, default=5)
    v.add_argument("--stored-deltas", type=int, nargs="+", default=[1, 2])
    v.add_argument("--limit", type=float, default=100.0)
    v.add_argument("--raw-dir", type=str, default=None)
    v.add_argument("--output", type=str, default=None)

    c = sub.add_parser("check-formulation", help="neutral arrays == milp_gurobi.build (needs gurobipy)")
    c.add_argument("--trials", type=int, default=100)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--tie", choices=["index", "strict", "potential"], default="index", help="decision rule of the random nets")
    c.add_argument("--stored", type=str, nargs="*", default=None)
    c.add_argument("--stored-rows", type=int, default=2)
    c.add_argument("--stored-deltas", type=int, nargs="+", default=[1, 2])
    c.add_argument("--raw-dir", type=str, default=None)
    c.add_argument("--output", type=str, default=None)

    r = sub.add_parser("run", help="baseline on the inputs of a stored kernel_<net>.json")
    r.add_argument("--results", type=str, required=True)
    r.add_argument("--name", type=str, default=None)
    r.add_argument("--n-rows", type=int, default=20)
    r.add_argument("--start-row", type=int, default=0)
    r.add_argument("--deltas", type=int, nargs="+", default=[2, 3, 4])
    r.add_argument("--limit", type=float, default=100.0)
    r.add_argument("--solver", **solver_kw)
    r.add_argument("--threads", type=int, default=1)
    r.add_argument("--presolve", choices=["on", "off"], default="on")
    r.add_argument("--grace", type=float, default=30.0, help="kill the solver process at limit + grace seconds")
    r.add_argument("--no-skip", action="store_true", help="run larger budgets also after a timeout")
    r.add_argument("--raw-dir", type=str, default=None)
    r.add_argument("--log-dir", type=str, default=None, help="write one solver log per instance here")
    r.add_argument("--output", type=str, required=True)

    s = sub.add_parser("summarize", help="merge run outputs, print the table")
    s.add_argument("--runs", type=str, nargs="+", required=True)
    s.add_argument("--supp-runs", type=str, nargs="*", default=None, help="supplementary run outputs (own table)")
    s.add_argument("--validation", type=str, nargs="*", default=None, help="validate outputs")
    s.add_argument("--formulation-check", type=str, nargs="*", default=None, help="check-formulation outputs")
    s.add_argument("--attach", type=str, nargs="*", default=None, help="name=file.json, stored under 'attachments'")
    s.add_argument("--output", type=str, required=True)

    args = ap.parse_args()
    {"validate": cmd_validate, "check-formulation": cmd_check_formulation, "run": cmd_run,
     "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
