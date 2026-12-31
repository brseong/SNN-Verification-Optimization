#!/usr/bin/env python3
"""Branch and bound on first-layer threshold events (neuron splitting), prototype prover.

The verifier of ttfs_kernel.py branches on input shifts.  This file branches instead on the events

    e = (h, t):   V_h(t) > theta   ("on")      or      V_h(t) <= theta   ("off")

of first-layer neurons, as beta-CROWN does for ReLU networks.  It is first of all a PROVER: it returns 'robust' or
'unknown'; a counterexample ('not_robust') is returned only when a leaf enumeration happens to find one
(see "Leaves" and "Completeness" below).  It works for any kernel (leaky or not)
and any depth, because it only uses the facts that V_h(t) - V0_h(t) is a separable sum over the chosen
input shifts and that Net._certify is sound for any sound first-layer bounds.

Node.  A set of side constraints sigma_c * (V_c - theta) >= 0 (sigma = +1 on, -1 off) on root-unstable events.

Bound of a node.
  (1) direct use: an event fixed on gets V_min = +inf, an event fixed off gets V_max = -inf, which narrows
      the spike-time window [lo_h, hi_h] of its neuron.  The branching event of a neuron is always its
      earliest undecided column, so the on-child has a point window.
  (2) Lagrangian: for a target event e and multipliers lam >= 0,

          max_{x in node} G_e(x)  <=  sum_c lam_c sigma_c (V0_c - theta)
                                      + max_{x in budget region} sum_p [ g_e(p, d_p) + sum_c lam_c sigma_c g_c(p, d_p) ]

      and the inner maximum is a multiple-choice knapsack with modified item values.  Every lam >= 0 is
      sound; lam = 0 is the bound of ttfs_kernel.py.  The multipliers are improved by a few projected
      Polyak steps whose target is the only value that matters, the threshold (a first-layer bound is used
      by the later layers only through its comparison with theta).  Children start from the parent's
      multipliers.  Bounds of the parent stay valid in the child, so bounds only ever tighten along a path.
  (3) a node is closed if Net._certify accepts its bounds, or if it is infeasible: an event fixed on whose
      constrained maximum is <= theta, an event fixed off whose constrained minimum is > theta, or a
      neuron whose window is empty.

Knapsack for many objectives at once (class _Region).  The budget is tiny, so the knapsack is solved by
candidate lists instead of a dynamic program over all inputs: options with the same signed shift d form a
class (one option per input, equal cost); an optimal solution never needs an option outside the
K_d = A + B - |d| + 1 best of its class (if it uses one, at most K_d - 1 other inputs are in use, so one of
the K_d best is free and at least as good).  The maximum over all cost-feasible subsets of the candidate
slots with pairwise different inputs is therefore exact; it is evaluated for all objectives in one batch.

Budget cover.  mode='split' proves every region (earlier budget j, later budget Delta - j) of the cover of
Net.verify separately, each with its own search tree; mode='ball' runs a single search with the one shared
budget (the knapsack then has classes of cost |d| and the root bound is the 'ball' table of ttfs_kernel.py).
Measured on the stored hard inputs, 'ball' needs fewer nodes in total (one tree instead of Delta + 1).

Branching.  The neuron whose two children reduce a continuous surrogate of the certification deficit most
(what-if evaluation of the interval propagation, product rule); the event is its earliest undecided column.

Leaves.  A node with no undecided first-layer neuron that the interval check still rejects is either
infeasible without the Lagrangian bound noticing (duality gap), or contains a counterexample, or (deeper
networks, ties) is robust but beyond the interval check.  All points of a leaf produce the same hidden spikes,
so one of three things settles it (_leaf): the prediction of the pattern is y; or an aggregated-constraint
dual (max_x sum_c lam_c * constraint_c(x) < 0 for some lam >= 0, one more knapsack) proves the leaf empty; or
a point of the leaf is found (a maximiser of that dual, or an input-shift search restricted to the leaf and
cut by suffix knapsack tables of its constraints, _enumerate_node) and evaluated concretely (float forward
pass, exact arithmetic when a comparison is within the rounding slack, as Net.verify does): it closes the
leaf (only a point that satisfies every constraint with a margin above the rounding slack may stand for the
leaf) or is a counterexample, which is replayed in exact arithmetic.  With enum_flips = k the enumeration of
all points is also tried (small cap) on every open node whose path already contains k flip constraints
(measured: rarely succeeds, off by default).

Completeness.  Every path ends in a leaf after finitely many splits and leaves are settled exactly, so the
procedure is complete in principle; in practice the verdict is 'unknown' when the time or node limit is
hit or a leaf enumeration exceeds its cap.  A production version would replace the capped leaf enumeration
by the existing input-shift branch and bound restricted to the leaf (with its tail bound), so that a leaf
can never be the reason for 'unknown'.

Optional coupled layer-2 bound (prove(..., priced=True), off by default; PotentialNet only).  The interval
step charges every unstable first-layer neuron in full.  Instead, a neuron whose clean spike time s0 lies in
its window is charged per chosen input shift: moving it earlier needs V_h(t') > theta at a clean-off column
t', i.e. a total gain above mu = theta - V0_h(t'), so sum_p min(1, g_{h,t'}(p, d_p)^+ / mu) >= 1 whenever it
happens (later: the same with the clean-on column s0 - 1).  Hence

    U_n(t)(x) - U_n(t)(clean)  <=  sum_p sum_h [ bE_h * FE_h(p, d_p) + bL_h * FL_h(p, d_p) ]

with bE/bL the largest gain of the layer-2 potential from an earlier/later spike of h and FE/FL those item
fractions; the right-hand side is again a multiple-choice knapsack, and the side constraints enter through the
same multipliers.  It is intersected with the interval bound.  Measured: sound on the random networks, a few
more proofs there, but no change of the search tree on the trained networks tried (it is about as loose as
the interval bound when the budget buys 3-4 shifts), so it is not the default.

Hybrid with the input-shift search (prove(..., input_depth=k), off by default).  _input_search is the search
of Net.verify restricted to a node: tails are cut when the node's constraints cannot hold or when
Net._certify accepts the tail bound combined with the node's fixed events and Lagrangian bounds.  It is always
the last resort for a leaf (so the prover is complete: 'unknown' only comes from the time or node limit).
Handing whole open nodes to it at fixed depths was measured and is slower than pure neuron splitting on
every input tried: the node's constraints cut few input options, so each node costs almost a full search.

Portfolio (select_engine, verify_portfolio).  One engine per input for the whole time limit: neuron
splitting if (root-unstable first-layer neurons) / (input options) <= rho, else Net.verify.

    python neuron_split.py validate [trials] [seed] [--priced] [--ball] [--hybrid depth every cap] [--portfolio rho]
"""
from __future__ import annotations

import itertools
import time

import numpy as np

import ttfs_kernel as tk


class _Region:
    """One budget region (A, B) of one input: root bounds, unstable events, the batched knapsack."""

    def __init__(self, net, opts, P0, A, B, ball=False):
        self.net, self.A, self.B = net, A, B
        self.ball = ball                                                              # one shared budget A (B = 0)
        ca, cb = net._costs(opts, ball)
        ok = np.nonzero((ca <= A) & (cb <= B))[0]
        ok = ok[np.argsort(opts.off[ok], kind="stable")]                              # every shift class is a slice
        self.opt_ids = ok
        self.pix = opts.pix[ok]
        off = opts.off[ok]
        Smax, Smin = net._tables(opts, A, B, ball, keep_all=False)
        self.ca, self.cb = ca[ok], cb[ok]
        self.P0 = P0
        self.Ub0, self.Lb0 = P0 + Smax[A, B], P0 + Smin[A, B]
        eps, theta = net.eps[0], net.theta
        uns = (self.Ub0 + eps > theta) & (self.Lb0 - eps <= theta)
        self.eh, self.et = np.nonzero(uns)
        self.nE = len(self.eh)
        self.eidx = -np.ones(P0.shape, dtype=np.int64)
        self.eidx[self.eh, self.et] = np.arange(self.nE)
        self.P0e = P0[self.eh, self.et]
        # gains of every allowed option on every root-unstable event
        self.GevT = np.ascontiguousarray((net.W1T[self.pix][:, self.eh] * opts.dK[ok][:, self.et]).T)   # (nE, n_ok)
        self.n_ok = len(ok)
        # candidate slots: K_d best options of every shift class
        self.classes = []
        slot_cost = []
        for d in np.unique(off):
            rows = np.nonzero(off == d)[0]
            K = min(len(rows), A + B - abs(int(d)) + 1)
            self.classes.append((int(rows[0]), int(rows[-1]) + 1, K))
            slot_cost += [(int(self.ca[rows[0]]), int(self.cb[rows[0]]), len(self.classes) - 1)] * K
        self.nslot = len(slot_cost)
        combos = [()]

        def rec(start, a, b, cur):
            for k in range(start, self.nslot):
                ka, kb, _ = slot_cost[k]
                if a + ka <= A and b + kb <= B:
                    combos.append(cur + (k,))
                    rec(k + 1, a + ka, b + kb, cur + (k,))
        rec(0, 0, 0, ())
        self.Minc = np.zeros((len(combos), max(self.nslot, 1)))
        pairs = {}
        rows_p, cols_p = [], []
        for ci, cmb in enumerate(combos):
            self.Minc[ci, list(cmb)] = 1.0
            for i, k in itertools.combinations(cmb, 2):
                if slot_cost[i][2] != slot_cost[k][2]:                               # same class: inputs differ
                    j = pairs.setdefault((i, k), len(pairs))
                    rows_p.append(ci)
                    cols_p.append(j)
        self.pairs = np.array(list(pairs.keys()), dtype=np.int64).reshape(-1, 2)
        self.PairInc = np.zeros((len(combos), max(len(pairs), 1)), dtype=np.float32)
        self.PairInc[rows_p, cols_p] = 1.0

    def knapsack(self, H):
        """Exact max over admissible shift choices of the summed item values, for J objectives.
        H: (J, n_ok).  Returns (best (J,), ids (J, nslot) option rows of the candidate slots,
        mask (J, nslot) slots used by a maximiser)."""
        J = H.shape[0]
        if self.nslot == 0:
            return np.zeros(J), np.zeros((J, 1), dtype=np.int64), np.zeros((J, 1))
        vals = np.empty((J, self.nslot))
        ids = np.empty((J, self.nslot), dtype=np.int64)
        k0 = 0
        for a, b, K in self.classes:
            sub = H[:, a:b]
            if b - a > K:
                part = np.argpartition(sub, b - a - K, axis=1)[:, b - a - K:]
                vals[:, k0:k0 + K] = np.take_along_axis(sub, part, axis=1)
                ids[:, k0:k0 + K] = part + a
            else:
                vals[:, k0:k0 + K] = sub
                ids[:, k0:k0 + K] = np.arange(a, b)[None, :]
            k0 += K
        cv = vals @ self.Minc.T                                                       # (J, ncombo)
        if len(self.pairs):
            px = self.pix[ids]
            conf = (px[:, self.pairs[:, 0]] == px[:, self.pairs[:, 1]]).astype(np.float32)
            cv[(conf @ self.PairInc.T) > 0] = -np.inf
        best = cv.argmax(axis=1)
        return cv[np.arange(J), best], ids, self.Minc[best]


class _Node:
    __slots__ = ("Ub", "Lb", "F1", "F0", "U2max", "U2min", "cons", "sig", "Lam", "depth")


def _spike_first(cross, T):
    return np.where(cross.any(axis=-1), cross.argmax(axis=-1) + 1, T - 1)


def _deficit(net, lo, hi, y, tau_min=1):
    """Heuristic only (never used for a verdict): a continuous surrogate of how far the interval check is
    from succeeding, from first-layer windows lo, hi (B, n_1).  Returns (deficit (B,), straddle (B,))."""
    theta, T = net.theta, net.T
    strad = np.zeros(len(lo))
    Umax = Umin = None
    for l in range(1, net.L):
        Fmax, Fmin = net.KMAX[l][lo, hi], net.KMIN[l][lo, hi]
        Umax = net.Wpos[l] @ Fmax + net.Wneg[l] @ Fmin + net.eps[l]
        Umin = net.Wpos[l] @ Fmin + net.Wneg[l] @ Fmax - net.eps[l]
        if l < net.L - 1:
            strad += np.minimum(np.maximum(Umax - theta, 0), np.maximum(theta - Umin, 0)).sum(axis=(1, 2))
            lo = _spike_first(Umax > theta, T)
            hi = np.maximum(_spike_first(Umin > theta, T), lo)
    B, n_out, c = Umax.shape
    exc = np.maximum(Umax - theta, 0.0)
    others = np.ones(n_out, dtype=bool)
    others[y] = False
    cum = np.concatenate([np.zeros((B, n_out, 1)), np.cumsum(exc, axis=2)], axis=2)   # cum[.., k] = sum_{t<k}
    best = np.full(B, np.inf)
    for tau in range(max(1, tau_min), T):
        col = tau - 1
        if col >= c:
            break
        dy = np.maximum(theta - Umin[:, y, col], 0.0) if tau < T - 1 else 0.0
        tie = np.maximum(Umax[:, :, col] - Umin[:, y, col][:, None], 0.0)
        term = np.minimum(tie, exc[:, :, col]) if tau < T - 1 else tie
        tot = dy + (cum[:, :, col] + term)[:, others].sum(axis=1)
        best = np.minimum(best, tot)
    return best, strad


def _layers_from(net, lo, hi, y, U2max=None, U2min=None):
    """The interval check of PotentialNet._certify from first-layer windows lo, hi (n_1,), with optional extra
    sound bounds on the potentials of layer 2 (intersected with the interval bounds).
    Returns (certified, Umax2, Umin2) where Umax2/Umin2 are the layer-2 bounds actually used."""
    T, theta = net.T, net.theta
    lo, hi = lo[None], hi[None]
    U2 = None
    Umax = Umin = None
    for l in range(1, net.L):
        Fmax, Fmin = net.KMAX[l][lo, hi], net.KMIN[l][lo, hi]
        Umax = net.Wpos[l] @ Fmax + net.Wneg[l] @ Fmin
        Umin = net.Wpos[l] @ Fmin + net.Wneg[l] @ Fmax
        if l == 1:
            if U2max is not None:
                Umax = np.minimum(Umax, U2max[None])
                Umin = np.maximum(Umin, U2min[None])
            U2 = (Umax[0], Umin[0])
        lo = _spike_first(Umax + net.eps[l] > theta, T)
        hi = _spike_first(Umin - net.eps[l] > theta, T)
        if (lo > hi).any():
            return None, U2[0], U2[1]                                                 # empty: no admissible point
    hy = hi[:, y]
    col = hy - 1
    vy = Umin[0, y, col] - net.eps[-1]
    vo = Umax[0, :, col[0]] + net.eps[-1]
    ok = (hy[:, None] < lo) | ((hy[:, None] == lo) & (vy[:, None] > vo[None] + net.eps[-1]))
    ok[:, y] = True
    return bool(ok.all()), U2[0], U2[1]


def _concrete(net, reg, opts, s, y, P0, rows):
    """Concrete evaluation of the point that applies the options `rows` (indices into the region's options).
    Returns None if the prediction is kept, else the witness (confirmed in exact arithmetic)."""
    P = P0.copy()
    for o in rows:
        P += net.W1T[reg.pix[o]][:, None] * opts.dK[reg.opt_ids[o]][None, :]
    pred, _, flag = net._from_hidden_flag(P[None])
    if not flag[0] and int(pred[0]) == y:
        return None
    adv = np.array(s, dtype=np.int64)
    for o in rows:
        adv[reg.pix[o]] += opts.off[reg.opt_ids[o]]
    if net.exact_predict(adv) == y:
        return None
    assert adv.min() >= 0 and adv.max() <= net.T - 1 and int(np.abs(adv - s).sum()) <= reg.A + reg.B
    return [(int(reg.pix[o]), int(opts.off[reg.opt_ids[o]])) for o in rows]


def _dual_empty(reg, SG, base, tol, iters):
    """Aggregated-constraint dual of a node with constraints base_c + sum_{o in x} SG[c, o] >= 0:
    f(lam) = max_x sum_c lam_c * (constraint c at x) for lam >= 0, sum lam = 1.  f(lam) < 0 proves the node empty.
    Cutting planes (Kelley): the LP only proposes the next lam, f is always the exact knapsack value.
    Returns ('empty', None, lams) | ('point', rows, lams) a maximiser that satisfies every constraint |
            ('gap', None, lams) dual optimum reached and >= 0 | ('open', None, lams) iteration limit."""
    from scipy.optimize import linprog
    nc = len(base)
    lam = np.full(nc, 1.0 / nc)
    cuts, lams = [], []
    A_eq = np.concatenate([np.ones(nc), [0.0]])[None]
    bounds = [(0, None)] * nc + [(None, None)]
    cost = np.concatenate([np.zeros(nc), [1.0]])
    scale = 1.0 + float(np.abs(base).max())
    for _ in range(iters):
        val, ids, mask = reg.knapsack((lam @ SG)[None])
        f = float(lam @ base + val[0])
        lams.append(lam)
        if f < -tol:
            return "empty", None, lams
        rows = ids[0][mask[0] > 0]
        r = base + SG[:, rows].sum(axis=1)
        if (r >= -tol).all():
            return "point", [int(o) for o in rows], lams
        cuts.append(r)
        C = np.asarray(cuts)
        res = linprog(cost, A_ub=np.hstack([C, -np.ones((len(C), 1))]), b_ub=np.zeros(len(C)), A_eq=A_eq, b_eq=[1.0],
                      bounds=bounds, method="highs")
        if res.status != 0:
            break
        if f - res.x[-1] < 1e-9 * scale:
            return "gap", None, lams
        lam = np.maximum(res.x[:nc], 0.0)
        lam /= lam.sum()
    return "open", None, lams


def _leaf(net, reg, opts, s, y, P0, lo, cons, sig, cap, deadline=None, dual_iters=200):
    """A node whose first-layer spike times are all decided (lo): every admissible point of it produces the same
    hidden spikes, hence the same prediction.  Returns ('closed', how) | ('witness', w) | ('limit', None).
      1. the prediction of the pattern itself is y (and no comparison is within the rounding slack): closed;
      2. aggregated constraints: for multipliers lam >= 0 (sum 1), max_x sum_c lam_c * (constraint c at x) < 0
         proves the leaf empty; lam is optimised by cutting planes (the LP only proposes lam, the bound is always
         the knapsack value), and every maximiser that happens to satisfy all constraints is a point of the leaf
         and is evaluated concretely (it decides the leaf);
      3. otherwise (duality gap) the capped enumeration with the last multipliers as surrogate constraints,
         stopped at the first point of the leaf."""
    theta, T = net.theta, net.T
    st_, flag, V = lo[None], False, None
    for l in range(1, net.L):
        V = net.W[l] @ net.Kl[l][st_]
        flag |= bool((np.abs(V - theta) <= net.eps[l]).any())
        st_ = net._spike(V)
    if hasattr(net, "_decide_pot"):
        pred, close = net._decide_pot(st_, V)
        flag |= bool(close[0])
    else:
        pred = net._decide(st_)
    if not flag and int(pred[0]) == y:
        return "closed", "pattern"
    cons = np.asarray(cons, dtype=np.int64)
    sig = np.asarray(sig, dtype=np.float64)
    nc = len(cons)
    if nc == 0:
        w = _concrete(net, reg, opts, s, y, P0, [])
        return ("closed", "point") if w is None else ("witness", w)
    SG = reg.GevT[cons] * sig[:, None]
    base = sig * (reg.P0e[cons] - theta)
    tol = 4.0 * net.eps[0]
    how, rows, lams = _dual_empty(reg, SG, base, tol, dual_iters)
    if how == "empty":
        return "closed", "empty"
    if how == "point":
        w = _concrete(net, reg, opts, s, y, P0, rows)
        if w is not None:
            return "witness", w
        if (base + SG[:, rows].sum(axis=1) >= tol).all():                             # certainly inside the leaf
            return "closed", "point"
    # the last multipliers become surrogate constraints of the enumeration (implied by the node's constraints)
    res, w = _enumerate_node(net, reg, opts, s, y, P0, cons, sig, cap, deadline, uniform=True, extra=np.asarray(lams[-4:]))
    return (res, "enum") if res == "closed" else (res, w)


def _enumerate_node(net, reg, opts, s, y, P0, cons, sig, cap, deadline=None, uniform=False, extra=None):
    """Exact treatment of one node: every admissible shift choice of the region that satisfies the node's side
    constraints (relaxed by the rounding slack, so none is missed) is enumerated and evaluated concretely.
    The search runs over inputs in a fixed order and is cut by suffix knapsack tables of the constraints: a
    partial choice is dropped when some constraint cannot be met any more with the remaining budget and inputs.
    Returns ('closed', n_points)  every point of the node keeps the prediction,
            ('witness', [(input, shift), ...])  a counterexample confirmed in exact arithmetic,
            ('limit', None)  more than cap search nodes (or out of time)."""
    theta, A, B = net.theta, reg.A, reg.B
    tol = 4.0 * net.eps[0]
    cons = np.asarray(cons, dtype=np.int64)
    sig = np.asarray(sig, dtype=np.float64)
    base = sig * (reg.P0e[cons] - theta)
    n0 = len(base)
    V = (reg.GevT[cons] * sig[:, None]).T                                             # (n_ok, nc), want base + sum >= 0
    if extra is not None and len(extra):                                              # surrogates: extra (k, nc) >= 0, rows sum to 1
        V = np.concatenate([V, V @ extra.T], axis=1)
        base = np.concatenate([base, extra @ base])
    nc = len(base)
    # search order of the inputs: those that cover the largest share of what some violated constraint still
    # needs come first, so that the tail tables of the remaining inputs are small and cut early
    upix, rank = np.unique(reg.pix, return_inverse=True)
    need = np.maximum(-base, 0.0)
    share = (np.maximum(V, 0.0) / np.where(need > 0, need, np.inf)[None, :]).max(axis=1) if nc else np.zeros(len(rank))
    pscore = np.zeros(len(upix))
    np.maximum.at(pscore, rank, share)
    new_rank = np.empty(len(upix), dtype=np.int64)
    new_rank[np.argsort(-pscore, kind="stable")] = np.arange(len(upix))
    rank = new_rank[rank]
    order = np.argsort(rank, kind="stable")
    rank = rank[order]
    oid = reg.opt_ids[order]
    pix, off = reg.pix[order], opts.off[oid]
    ca, cb = reg.ca[order], reg.cb[order]
    V = np.ascontiguousarray(V[order])
    R, n_ok = len(upix), len(pix)
    first = np.searchsorted(rank, np.arange(R + 1))
    S = np.zeros((R + 2, A + 1, B + 1, nc))                                          # S[i]: best of inputs of rank >= i
    for i in range(R - 1, -1, -1):
        new = S[i + 1].copy()
        for o in range(first[i], first[i + 1]):
            a, b = int(ca[o]), int(cb[o])
            np.maximum(new[a:, b:], S[i + 1][:A + 1 - a, :B + 1 - b] + V[o], out=new[a:, b:])
        S[i] = new
    if nc and (base + S[0, A, B] < -tol).any():
        return "closed", 0
    stack = [(0, A, B, np.zeros(nc), ())]
    count = points = 0
    while stack:
        i, a, b, cur, chosen = stack.pop()
        count += 1
        if count > cap or (deadline is not None and time.perf_counter() > deadline):
            return "limit", None
        if (base + cur >= -tol).all():                                                # the point "chosen and nothing else"
            points += 1
            P = P0.copy()
            for o in chosen:
                P += net.W1T[pix[o]][:, None] * opts.dK[oid[o]][None, :]
            pred, _, flag = net._from_hidden_flag(P[None])
            bad = int(pred[0]) != y
            if flag[0] or bad:
                adv = np.array(s, dtype=np.int64)
                for o in chosen:
                    adv[pix[o]] += off[o]
                bad = net.exact_predict(adv) != y
                if bad:
                    assert adv.min() >= 0 and adv.max() <= net.T - 1 and int(np.abs(adv - s).sum()) <= A + B
                    return "witness", [(int(pix[o]), int(off[o])) for o in chosen]
            if uniform and (base[:n0] + cur[:n0] >= tol).all():                       # certainly inside the leaf, and
                return "closed", points                                               # all points of a leaf agree
        if a + b == 0 or i >= R:
            continue
        o = np.arange(first[i], n_ok)
        o = o[(ca[o] <= a) & (cb[o] <= b)]
        if not len(o):
            continue
        keep = (base + cur + V[o] + S[rank[o] + 1, a - ca[o], b - cb[o]] >= -tol).all(axis=1)
        for oo in o[keep][::-1]:                                                      # most promising input on top
            stack.append((int(rank[oo]) + 1, a - int(ca[oo]), b - int(cb[oo]), cur + V[oo], chosen + (int(oo),)))
    return "closed", points


class _Limit(Exception):
    pass


def _input_search(net, opts, s, y, P0, A, B, ball, Smax, Smin, nd, cap=None, deadline=None, chunk=1024):
    """Input-shift branch and bound (the search of Net.verify, same order, same suffix tables Smax/Smin over the
    input ranks) restricted to one node of the neuron-split tree.  A partial choice of shifts with the tail
    "inputs of rank >= r, remaining budget" is dropped when
      * the node's side constraints cannot hold anywhere in the tail (an event fixed on whose tail maximum is
        <= theta, or fixed off whose tail minimum is > theta), or
      * Net._certify accepts the tail bounds after the node's knowledge is applied: fixed events, and the
        node's own Lagrangian bounds Ub/Lb, which hold for every point of the node.
    Every visited point that satisfies the node's constraints (relaxed by the rounding slack) is evaluated
    concretely; a misclassified one is confirmed in exact arithmetic.
    Returns ('closed', candidates) | ('witness', [(input, shift), ...]) | ('limit', candidates)."""
    theta, eps0 = net.theta, net.eps[0]
    ca, cb = net._costs(opts, ball)
    R = opts.n_rank
    F1, F0, Ubn, Lbn = nd.F1, nd.F0, nd.Ub, nd.Lb
    any_fixed = bool(F1.any() or F0.any())
    W1T = net.W1T
    opt_idx = np.arange(len(opts.pix))
    cnt = [0]

    def tail_closed(Pb, rk, a, b):
        Vmax, Vmin = Pb + Smax[rk, a, b], Pb + Smin[rk, a, b]
        if any_fixed:
            done = ((F1 & (Vmax + eps0 <= theta)) | (F0 & (Vmin - eps0 > theta))).any(axis=(1, 2))
        else:
            done = np.zeros(len(Pb), dtype=bool)
        k = np.nonzero(~done)[0]
        if len(k):
            Vx = np.where(F0, -np.inf, np.minimum(Vmax[k], Ubn))
            Vn = np.where(F1, np.inf, np.maximum(Vmin[k], Lbn))
            done[k] = net._certify(Vx, Vn, y)
        return done

    def rec(P, i0, a, b, path):
        if deadline is not None and time.perf_counter() > deadline:
            raise _Limit
        lo_r, hi_r = i0 + 1, R                                # smallest rank whose tail is closed
        while lo_r < hi_r:
            mid = (lo_r + hi_r) // 2
            if tail_closed(P[None], np.array([mid]), np.array([a]), np.array([b]))[0]:
                hi_r = mid
            else:
                lo_r = mid + 1
        sel = opt_idx[opts.first[i0]:opts.first[hi_r]]
        sel = sel[(ca[sel] <= a) & (cb[sel] <= b)]
        for c0_ in range(0, len(sel), chunk):
            idx = sel[c0_:c0_ + chunk]
            cnt[0] += len(idx)
            if cap is not None and cnt[0] > cap:
                raise _Limit
            Pc = P[None] + W1T[opts.pix[idx]][:, :, None] * opts.dK[idx][:, None, :]
            if any_fixed:                                     # points that can belong to the node
                inn = np.nonzero(~((F1 & (Pc <= theta - eps0)) | (F0 & (Pc > theta + eps0))).any(axis=(1, 2)))[0]
            else:
                inn = np.arange(len(idx))
            if len(inn):
                pred, _, flag = net._from_hidden_flag(Pc[inn])
                for q in np.nonzero(flag | (pred != y))[0]:
                    o = int(idx[inn[q]])
                    w = path + [(int(opts.pix[o]), int(opts.off[o]))]
                    adv = np.array(s, dtype=np.int64)
                    for pp, dd in w:
                        adv[pp] += dd
                    if net.exact_predict(adv) != y:
                        assert adv.min() >= 0 and adv.max() <= net.T - 1 and int(np.abs(adv - s).sum()) <= A + B
                        return w
            a2, b2 = a - ca[idx], b - cb[idx]
            todo = np.nonzero(a2 + b2 > 0)[0]
            if len(todo):
                todo = todo[~tail_closed(Pc[todo], opts.rank[idx[todo]] + 1, a2[todo], b2[todo])]
            for j in todo:
                o = int(idx[j])
                if opts.rank[o] + 1 >= R:
                    continue
                w = rec(Pc[j], int(opts.rank[o]) + 1, int(a2[j]), int(b2[j]),
                        path + [(int(opts.pix[o]), int(opts.off[o]))])
                if w is not None:
                    return w
        return None

    try:
        w = rec(P0, 0, A, B, [])
    except _Limit:
        return "limit", cnt[0]
    return ("closed", cnt[0]) if w is None else ("witness", w)


def prove(net, s, y, delta, time_limit=None, node_limit=None, iters=6, rounds=2, priced=False, debug=None,
          leaf_cap=20000, enum_flips=None, enum_cap=300, node_dual=0, mode="split",
          input_depth=None, input_every=1, input_cap=20000, input_growth=1.0):
    """Neuron-split prover.  Returns a dict with verdict 'robust' or 'unknown' and counters.
    priced=True adds the experimental coupled layer-2 bound (see the module docstring); the default uses the
    event bounds and Net._certify only.
    leaf_cap: search-node cap of the exact enumeration of a leaf (a node with nothing left to split).
    enum_flips: if not None, the enumeration (cap enum_cap) is also tried on every open node whose path has at
    least this many flip constraints (events fixed to the opposite of their clean state).
    mode: 'split' proves every region (earlier budget j, later budget delta - j) of the cover separately, as
    Net.verify does; 'ball' runs one search with the single shared budget.
    node_dual: if > 0, every open node with at least two flip constraints is tested for emptiness with at most
    this many cutting-plane steps of the aggregated-constraint dual (_dual_empty).
    input_depth: hybrid.  If not None, every open node at depth input_depth, input_depth + input_every, ... is
    handed to the input-shift search restricted to the node (_input_search) with a cap of input_cap *
    input_growth ** k candidates at the k-th such depth; if the cap is hit, neuron splitting goes on below the
    node.  input_depth = 0 with input_cap = None is the plain input-shift search.  Independently of this, a
    leaf that _leaf cannot settle is always handed to the uncapped input-shift search, so 'unknown' can only
    come from the time or node limit.
    The verdict is 'robust', 'unknown', or 'not_robust' when a counterexample is found (always confirmed in
    exact arithmetic).
    debug: optional callback(region, node, why) used by the validation to check every node by enumeration."""
    import potential_rule
    s = np.asarray(s)
    tic = time.perf_counter()
    assert net.L >= 2, "needs at least one hidden layer"
    priced = priced and isinstance(net, potential_rule.PotentialNet)
    theta, T, eps0, eps1 = net.theta, net.T, net.eps[0], net.eps[1]
    c0, c1 = net.cols[0], net.cols[1]
    n1, n2 = net.W[0].shape[0], net.W[1].shape[0]
    W2p, W2n = net.Wpos[1], -net.Wneg[1]                                              # both >= 0, (n2, n1)
    st = {"nodes": 0, "closed_cert": 0, "closed_infeasible": 0, "max_depth": 0, "lagr_evals": 0,
          "regions": 0, "regions_root": 0, "root_certified": False, "region_nodes": [],
          "enum_calls": 0, "closed_enum": 0, "enum_limit": 0, "stuck_leaves": 0, "witness": None, "why_unknown": None}
    opts = net.options(s, delta)
    P0 = net.W[0] @ net.Kl[0][s]
    s0 = _spike_first(P0 > theta, T)                                                  # clean first-layer spike times
    tau0 = int(net.predict(s, return_times=True)[1][0][y])           # y cannot be shown to fire earlier than this
    verdict = "robust"
    cols0 = np.arange(c0)[None, :]
    K1 = net.Kl[1]                                                                    # (T, c1)

    def out_of_time():
        return time_limit is not None and time.perf_counter() - tic > time_limit

    def windows(nd):
        Vmax = np.where(nd.F0, -np.inf, nd.Ub)
        Vmin = np.where(nd.F1, np.inf, nd.Lb)
        lo = _spike_first(Vmax + eps0 > theta, T)
        hi = _spike_first(Vmin - eps0 > theta, T)
        return Vmax, Vmin, lo, hi

    def closed(nd):
        """('infeasible' | 'cert' | None, windows and layer-2 bounds)."""
        if (nd.F1 & (nd.Ub + eps0 <= theta)).any() or (nd.F0 & (nd.Lb - eps0 > theta)).any():
            return "infeasible", None
        Vmax, Vmin, lo, hi = windows(nd)
        if (lo > hi).any():
            return "infeasible", None
        if priced:
            ok, Umax2, Umin2 = _layers_from(net, lo, hi, y, nd.U2max, nd.U2min)
            if ok is None or (Umax2 + 2 * eps1 < Umin2).any():
                return "infeasible", None
        else:
            ok, Umax2, Umin2 = net._certify(Vmax[None], Vmin[None], y)[0], None, None
        if ok:
            return "cert", None
        return None, (Vmax, Vmin, lo, hi, Umax2, Umin2)

    for A, B in net._splits(delta, mode):
        st["regions"] += 1
        reg = _Region(net, opts, P0, A, B, mode == "ball")
        tabs = None                                                                   # per-rank tables, built on demand
        nE = reg.nE
        nL = 2 * nE + 2 * n2 * c1                                                     # multiplier columns
        # static item fractions for the priced layer-2 bound: share of the threshold distance of an event that one
        # option covers (clean-off events: towards on; clean-on events: towards off)
        if priced:
            m_on = np.maximum(theta - reg.P0e - 2 * eps0, 1e-300)
            m_off = np.maximum(reg.P0e - theta - 2 * eps0, 1e-300)
            clean_on = reg.P0e > theta
            with np.errstate(over="ignore"):
                reg.FonE = np.where(clean_on[:, None], 0.0, np.minimum(1.0, np.maximum(reg.GevT, 0.0) / m_on[:, None]))
                reg.FoffE = np.where(clean_on[:, None], np.minimum(1.0, np.maximum(-reg.GevT, 0.0) / m_off[:, None]), 0.0)
        root = _Node()
        root.Ub, root.Lb = reg.Ub0.copy(), reg.Lb0.copy()
        root.F1 = np.zeros(P0.shape, dtype=bool)
        root.F0 = np.zeros(P0.shape, dtype=bool)
        root.U2max, root.U2min = np.full((n2, c1), np.inf), np.full((n2, c1), -np.inf)
        root.cons, root.sig, root.Lam, root.depth = [], [], np.zeros((0, nL)), 0
        stack = [root]
        n_reg = 0
        while stack:
            if out_of_time() or (node_limit is not None and st["nodes"] >= node_limit):
                verdict, st["why_unknown"] = "unknown", "time" if out_of_time() else "node_limit"
                break
            nd = stack.pop()
            st["nodes"] += 1
            n_reg += 1
            st["max_depth"] = max(st["max_depth"], nd.depth)
            why, win = closed(nd)
            cons = np.asarray(nd.cons, dtype=np.int64)
            sig = np.asarray(nd.sig, dtype=np.float64)
            SG = reg.GevT[cons] * sig[:, None]                                        # (ncons, n_ok)
            base_r = sig * (reg.P0e[cons] - theta)                                    # (ncons,)
            for _ in range(rounds):
                if why is not None or not (priced or len(cons)):
                    break
                Vmax, Vmin, lo, hi, Umax2, Umin2 = win
                hs = np.nonzero(lo < hi)[0]
                # ---- event targets (only useful under constraints; at the root the tables are exact)
                tg = [np.zeros(0, dtype=np.int64)]
                if len(cons):
                    if len(hs):
                        e_on = reg.eidx[hs, lo[hs] - 1]
                        tg.append(e_on[(e_on >= 0) & ~nd.F1[hs, lo[hs] - 1]])
                        # earliest clean-on column inside the window: can the neuron still be delayed?
                        inwin = (cols0 >= lo[hs, None] - 1) & (cols0 <= hi[hs, None] - 2)
                        cand = inwin & (P0[hs] > theta) & ~nd.F0[hs] & (reg.eidx[hs] >= 0)
                        hh = np.nonzero(cand.any(axis=1))[0]
                        tg.append(nE + reg.eidx[hs[hh], cand[hh].argmax(axis=1)])
                    tg.append(cons[sig > 0])
                    tg.append(nE + cons[sig < 0])
                tg = np.unique(np.concatenate(tg))
                ev = tg % max(nE, 1)
                dr = np.where(tg < nE, 1.0, -1.0)
                Q = [reg.GevT[ev] * dr[:, None]]
                goal = [dr * (theta - reg.P0e[ev]) - eps0]
                nev = len(tg)
                # ---- priced layer-2 objectives
                if priced:
                    inw = (s0 >= lo) & (s0 <= hi)
                    pr_ = (lo < hi) & inw                                             # priced neurons (reference: clean time)
                    un_ = (lo < hi) & ~inw                                            # interval only
                    ref = np.where(pr_, s0, lo)
                    Kref = K1[ref]
                    Kref[un_] = 0.0
                    bmax = net.W[1] @ Kref                                            # (n2, c1)
                    bmin = bmax.copy()
                    if un_.any():
                        Fx, Fn = net.KMAX[1][lo[un_], hi[un_]], net.KMIN[1][lo[un_], hi[un_]]
                        bmax += net.Wpos[1][:, un_] @ Fx + net.Wneg[1][:, un_] @ Fn
                        bmin += net.Wpos[1][:, un_] @ Fn + net.Wneg[1][:, un_] @ Fx
                    uns2 = (Umax2 + eps1 > theta) & (Umin2 - eps1 <= theta)
                    uns2[:, 0] = False                                                # nothing has fired before column 0
                    pn = np.nonzero(pr_)[0]
                    on_, ot_ = np.nonzero(uns2)
                    if len(pn) and len(on_):
                        lop, hip, sp = lo[pn], hi[pn], s0[pn]
                        Ks = K1[sp]                                                   # (npn, c1)
                        hasE, hasL = lop < sp, hip > sp
                        eE = np.where(hasE[:, None], net.KMAX[1][lop, np.maximum(sp - 1, lop)] - Ks, 0.0)
                        eN = np.where(hasE[:, None], Ks - net.KMIN[1][lop, np.maximum(sp - 1, lop)], 0.0)
                        lE = np.where(hasL[:, None], net.KMAX[1][np.minimum(sp + 1, hip), hip] - Ks, 0.0)
                        lN = np.where(hasL[:, None], Ks - net.KMIN[1][np.minimum(sp + 1, hip), hip], 0.0)
                        eE, eN, lE, lN = (np.maximum(v, 0.0) for v in (eE, eN, lE, lN))
                        # item fractions: early (cumulative max over admissible early columns), late (clean column)
                        Me = (cols0 >= lop[:, None] - 1) & (cols0 <= sp[:, None] - 2) & (Vmax[pn] + eps0 > theta) \
                            & (reg.eidx[pn] >= 0)
                        FE = np.zeros((len(pn), c0, reg.n_ok))
                        FE[Me] = reg.FonE[reg.eidx[pn][Me]]
                        np.maximum.accumulate(FE, axis=1, out=FE)
                        FL = np.zeros((len(pn), reg.n_ok))
                        okL = hasL & (sp - 1 < c0)
                        eL = reg.eidx[pn[okL], sp[okL] - 1]
                        assert (eL >= 0).all()
                        FL[okL] = reg.FoffE[eL]
                        W2p_, W2n_ = W2p[:, pn], W2n[:, pn]
                        for t in np.unique(ot_):
                            nn = on_[ot_ == t]
                            FEt = FE[:, min(t - 1, c0 - 1), :]
                            # max objective of U_n(t), then max objective of -U_n(t)
                            bE = W2p_[nn] * eE[None, :, t] + W2n_[nn] * eN[None, :, t]
                            bL = W2p_[nn] * lE[None, :, t] + W2n_[nn] * lN[None, :, t]
                            Q.append(bE @ FEt + bL @ FL)
                            goal.append(theta - eps1 - bmax[nn, t])
                            tg = np.concatenate([tg, 2 * nE + nn * c1 + t])
                            bE = W2p_[nn] * eN[None, :, t] + W2n_[nn] * eE[None, :, t]
                            bL = W2p_[nn] * lN[None, :, t] + W2n_[nn] * lE[None, :, t]
                            Q.append(bE @ FEt + bL @ FL)
                            goal.append(-theta - eps1 + bmin[nn, t])
                            tg = np.concatenate([tg, 2 * nE + n2 * c1 + nn * c1 + t])
                J = len(tg)
                if J == 0:
                    break
                Q = np.concatenate(Q, axis=0)
                goal = np.concatenate(goal)
                isev = np.arange(J) < nev
                lam = nd.Lam[:, tg].copy()                                            # (ncons, J)
                act = np.ones(J, dtype=bool)
                changed = False
                for _it in range(iters if len(cons) else 1):
                    ja = np.nonzero(act)[0]
                    if not len(ja) or out_of_time():
                        break
                    st["lagr_evals"] += 1
                    la = lam[:, ja]
                    best, ids, mask = reg.knapsack(Q[ja] + la.T @ SG)
                    D = base_r @ la + best
                    slack = (2.0 + la.sum(axis=0)) * np.where(isev[ja], eps0, eps0 + eps1)
                    gap = D + slack - goal[ja]
                    # -- apply the bounds
                    je = isev[ja]
                    up = je & (dr[np.minimum(ja, nev - 1)] > 0) if nev else je
                    if up.any():
                        e_ = ev[ja[up]]
                        new = reg.P0e[e_] + D[up] + slack[up]
                        h_, t_ = reg.eh[e_], reg.et[e_]
                        changed |= bool(((new + eps0 <= theta) & (nd.Ub[h_, t_] + eps0 > theta)).any())
                        nd.Ub[h_, t_] = np.minimum(nd.Ub[h_, t_], new)
                    dn = je & ~up
                    if dn.any():
                        e_ = ev[ja[dn]]
                        new = reg.P0e[e_] - D[dn] - slack[dn]
                        h_, t_ = reg.eh[e_], reg.et[e_]
                        changed |= bool(((new - eps0 > theta) & (nd.Lb[h_, t_] - eps0 <= theta)).any())
                        nd.Lb[h_, t_] = np.maximum(nd.Lb[h_, t_], new)
                    if (~je).any():
                        k2 = tg[ja[~je]] - 2 * nE
                        neg = k2 >= n2 * c1
                        k2 = k2 % (n2 * c1)
                        n_, t_ = k2 // c1, k2 % c1
                        v = D[~je] + slack[~je]
                        if (~neg).any():
                            new = bmax[n_[~neg], t_[~neg]] + v[~neg]
                            nd.U2max[n_[~neg], t_[~neg]] = np.minimum(nd.U2max[n_[~neg], t_[~neg]], new)
                        if neg.any():
                            new = bmin[n_[neg], t_[neg]] - v[neg]
                            nd.U2min[n_[neg], t_[neg]] = np.maximum(nd.U2min[n_[neg], t_[neg]], new)
                    if not len(cons):
                        break
                    r = base_r[None, :] + np.einsum("cjk,jk->jc", SG[:, ids], mask)  # (Ja, ncons)
                    rt = np.where((r < 0) | (la.T > 0), r, 0.0)
                    nrm = (rt * rt).sum(axis=1)
                    live = (gap > 0) & (nrm > 0)
                    eta = np.where(live, 1.05 * gap / np.where(nrm > 0, nrm, 1.0), 0.0)
                    lam[:, ja] = np.maximum(la - (rt * eta[:, None]).T, 0.0)
                    act[ja[~live]] = False
                nd.Lam = nd.Lam.copy()
                nd.Lam[:, tg] = lam
                why, win = closed(nd)
                if not changed:
                    break
            if debug is not None:
                debug(reg, nd, why)
            if why == "cert":
                st["closed_cert"] += 1
                continue
            if why == "infeasible":
                st["closed_infeasible"] += 1
                continue
            # ---- branching
            Vmax, Vmin, lo, hi = win[:4]
            hs = np.nonzero(lo < hi)[0]
            stuck = not len(hs)                                                       # nothing left to split
            n_flip = int(((sig > 0) != (reg.P0e[cons] > theta)).sum())
            if node_dual and not stuck and n_flip >= 2:
                how, rows, _ = _dual_empty(reg, SG, base_r, 4.0 * eps0, node_dual)
                st["dual_calls"] = st.get("dual_calls", 0) + 1
                if how == "empty":
                    st["closed_dual"] = st.get("closed_dual", 0) + 1
                    if debug is not None:
                        debug(reg, nd, "enum")
                    continue
                if how == "point":
                    wit = _concrete(net, reg, opts, s, y, P0, rows)
                    if wit is not None:
                        verdict, st["witness"] = "not_robust", wit
                        break
            if stuck or (enum_flips is not None and n_flip >= enum_flips):
                st["enum_calls"] += 1
                dl = None if time_limit is None else tic + time_limit
                if stuck:
                    res, wit = _leaf(net, reg, opts, s, y, P0, lo, cons, sig, leaf_cap, dl)
                    if res == "closed":
                        st["leaf_" + wit] = st.get("leaf_" + wit, 0) + 1
                else:
                    res, wit = _enumerate_node(net, reg, opts, s, y, P0, cons, sig, enum_cap, dl)
                if res == "closed":
                    st["closed_enum"] += 1
                    if debug is not None:
                        debug(reg, nd, "enum")
                    continue
                if res == "witness":
                    verdict, st["witness"] = "not_robust", wit
                    break
                st["enum_limit"] += 1
            attempt = stuck
            cap_now = None
            if not stuck and input_depth is not None and nd.depth >= input_depth \
                    and (nd.depth - input_depth) % max(1, input_every) == 0:
                attempt = True
                if input_cap is not None:
                    cap_now = int(input_cap * input_growth ** ((nd.depth - input_depth) // max(1, input_every)))
            if attempt:
                if tabs is None:
                    tabs = net._tables(opts, A, B, mode == "ball", keep_all=True)
                st["input_calls"] = st.get("input_calls", 0) + 1
                res, wit = _input_search(net, opts, s, y, P0, A, B, mode == "ball", tabs[0], tabs[1], nd, cap_now,
                                         None if time_limit is None else tic + time_limit)
                if res == "witness":
                    verdict, st["witness"] = "not_robust", wit
                    break
                st["input_cands"] = st.get("input_cands", 0) + wit
                if res == "closed":
                    st["closed_input"] = st.get("closed_input", 0) + 1
                    if debug is not None:
                        debug(reg, nd, "enum")
                    continue
                st["input_limit"] = st.get("input_limit", 0) + 1
                if stuck:                                                             # only the time limit ends here
                    st["stuck_leaves"] += 1
                    verdict, st["why_unknown"] = "unknown", "time"
                    break
            cross = Vmax[hs] + eps0 > theta
            cross &= cols0 > lo[hs, None] - 1
            lo_off = np.minimum(_spike_first(cross, T), hi[hs])
            C = len(hs)
            lo_b = np.tile(lo, (2 * C + 1, 1))
            hi_b = np.tile(hi, (2 * C + 1, 1))
            hi_b[1 + np.arange(C), hs] = lo[hs]                                       # on: point window
            lo_b[1 + C + np.arange(C), hs] = lo_off                                   # off: next column
            dfc, strad = _deficit(net, lo_b, hi_b, y, tau0)
            i_on, i_off = dfc[0] - dfc[1:1 + C], dfc[0] - dfc[1 + C:]
            tiny = 1e-9 * (1.0 + abs(dfc[0]))
            score = np.maximum(i_on, tiny) * np.maximum(i_off, tiny)
            if not (score > 4 * tiny * tiny).any():
                j_on, j_off = strad[0] - strad[1:1 + C], strad[0] - strad[1 + C:]
                tiny2 = 1e-9 * (1.0 + abs(strad[0]))
                score = np.maximum(j_on, tiny2) * np.maximum(j_off, tiny2) + 1e-12 * (hi[hs] - lo[hs])
            k = int(score.argmax())
            h, t = int(hs[k]), int(lo[hs[k]] - 1)
            e = int(reg.eidx[h, t])
            if e < 0:                                                                 # cannot happen (root-stable event)
                verdict = "unknown"
                break
            for sgn in (-1.0, 1.0):                                                   # the on-child is processed first
                ch = _Node()
                ch.Ub, ch.Lb, ch.F1, ch.F0 = nd.Ub.copy(), nd.Lb.copy(), nd.F1.copy(), nd.F0.copy()
                ch.U2max, ch.U2min = nd.U2max.copy(), nd.U2min.copy()
                (ch.F1 if sgn > 0 else ch.F0)[h, t] = True
                ch.cons, ch.sig = nd.cons + [e], nd.sig + [sgn]
                ch.Lam = np.vstack([nd.Lam, np.zeros((1, nL))])
                ch.depth = nd.depth + 1
                stack.append(ch)
        st["region_nodes"].append(n_reg)
        st["regions_root"] += int(n_reg == 1 and verdict == "robust")
        if verdict != "robust":
            break
    st["root_certified"] = verdict == "robust" and st["regions_root"] == st["regions"]
    st.update(verdict=verdict, time_s=time.perf_counter() - tic, priced=bool(priced))
    return st


# ------------------------------------------------------------------------------------------ portfolio
def select_engine(net, s, delta, rho=0.015):
    """Per-input choice between the two searches.  U = number of first-layer neurons whose spike time is not
    fixed by the root bound (single shared budget), n = number of input options.  Neuron splitting is chosen
    when U / n <= rho: few neurons to split against many inputs to branch on.  Returns (engine, U, n)."""
    s = np.asarray(s)
    opts = net.options(s, delta)
    n = len(opts.pix)
    if n == 0:
        return "input", 0, 0
    P0 = net.W[0] @ net.Kl[0][s]
    Smax, Smin = net._tables(opts, delta, 0, True, keep_all=False)
    lo = _spike_first(P0 + Smax[delta, 0] + net.eps[0] > net.theta, net.T)
    hi = _spike_first(P0 + Smin[delta, 0] - net.eps[0] > net.theta, net.T)
    U = int((lo < hi).sum())
    return ("neuron" if U <= rho * n else "input"), U, n


def verify_portfolio(net, s, y, delta, time_limit=None, rho=0.015, mode="ball", **kw):
    """Runs the engine picked by select_engine for the whole time limit: prove(mode=mode) or Net.verify.
    Both are complete, and both confirm counterexamples in exact arithmetic.  The verdict is 'robust',
    'not_robust' or 'unknown' (time limit)."""
    tic = time.perf_counter()
    engine, U, n = select_engine(net, s, delta, rho)
    left = None if time_limit is None else max(0.0, time_limit - (time.perf_counter() - tic))
    if engine == "neuron":
        st = prove(net, s, y, delta, time_limit=left, mode=mode, **kw)
    else:
        st = net.verify(s, y, delta, use_bound=True, mode="split", time_limit=left)
        if st["verdict"] == "timeout":
            st["verdict"] = "unknown"
        st.setdefault("closed_enum", 0)
    st.update(engine=engine, unstable=U, options=n, time_s=time.perf_counter() - tic)
    return st


# ------------------------------------------------------------------------------------------ validation
def _enumerate(net, s, delta):
    """All admissible shift vectors x (clipped ball), as (shift array, earlier cost, later cost)."""
    N, T = len(s), net.T
    res = []

    def rec(p, cur, a, b):
        if p == N:
            res.append((np.array(cur), a, b))
            return
        for d in range(-(delta - a - b), delta - a - b + 1):
            if 0 <= s[p] + d <= T - 1:
                rec(p + 1, cur + [d], a + max(-d, 0), b + max(d, 0))
    rec(0, [], 0, 0)
    return res


def validate(trials=400, seed=0, check_nodes=True, verbose=False, **kw):
    """Random tiny networks: the prover must never say 'robust' when exhaustive enumeration in exact arithmetic
    finds a counterexample; with check_nodes every node's bounds are compared with the enumeration of the node."""
    import potential_rule
    from milp_highs import random_instances
    stats = {"trials": 0, "truth_robust": 0, "truth_not_robust": 0, "new_robust": 0, "new_unknown_on_robust": 0,
             "old_robust": 0, "old_root_certified": 0, "new_root_certified": 0, "UNSOUND": 0, "nodes_checked": 0,
             "bound_violations": 0, "proofs_with_splits": 0, "new_nodes_total": 0, "by_L": {}}
    for trial, net, s, y, delta, info in random_instances(trials, seed, tie="potential"):
        ref = potential_rule.brute(net, s, y, delta)                                 # True: not robust
        old = net.verify(s, y, delta, use_bound=True, mode="split")
        assert (old["verdict"] == "not_robust") == ref
        dbg = None
        if check_nodes:
            pts = _enumerate(net, s, delta)
            V = np.stack([net.W[0] @ net.Kl[0][s + x] for x, _, _ in pts])           # (n_pts, n1, c0)
            ab = np.array([(a, b) for _, a, b in pts])
            tol = 1e-9 * max(1.0, float(np.abs(net.W[0]).sum(axis=1).max()))

            def dbg(reg, nd, why, V=V, ab=ab, tol=tol):
                inreg = (ab.sum(axis=1) <= reg.A) if reg.ball else (ab[:, 0] <= reg.A) & (ab[:, 1] <= reg.B)
                Ve = V[:, reg.eh, reg.et]
                for e, sg in zip(nd.cons, nd.sig):
                    inreg &= (Ve[:, e] > net.theta) if sg > 0 else (Ve[:, e] <= net.theta)
                stats["nodes_checked"] += 1
                if inreg.any():
                    bad = (V[inreg].max(axis=0) > nd.Ub + tol).any() or (V[inreg].min(axis=0) < nd.Lb - tol).any()
                    U2 = net.W[1] @ net.Kl[1][net._spike(V[inreg])]                    # true layer-2 potentials
                    tol2 = 1e-9 * max(1.0, float(np.abs(net.W[1]).sum(axis=1).max()))
                    bad |= (U2.max(axis=0) > nd.U2max + tol2).any() or (U2.min(axis=0) < nd.U2min - tol2).any()
                    bad |= why == "infeasible"
                    if why in ("cert", "enum"):                                       # every point of a closed node
                        for i in np.nonzero(inreg)[0]:                                # must keep the prediction
                            bad |= net.exact_predict(s + pts[i][0]) != y
                    if bad:
                        stats["bound_violations"] += 1
                        print("BOUND VIOLATION trial", trial, info, why, nd.cons, nd.sig, flush=True)
        if kw.get("portfolio"):
            new = verify_portfolio(net, s, y, delta, rho=kw.get("rho", 0.015), debug=dbg)
            stats["engine_neuron"] = stats.get("engine_neuron", 0) + int(new["engine"] == "neuron")
            new.setdefault("root_certified", False)
        else:
            new = prove(net, s, y, delta, node_limit=20000, debug=dbg, **kw)
        stats["trials"] += 1
        stats["truth_not_robust" if ref else "truth_robust"] += 1
        stats["old_robust"] += int(old["verdict"] == "robust")
        stats["old_root_certified"] += int(old["root_certified"])
        stats["new_root_certified"] += int(new["root_certified"])
        stats["new_robust"] += int(new["verdict"] == "robust")
        stats["new_not_robust"] = stats.get("new_not_robust", 0) + int(new["verdict"] == "not_robust")
        stats["new_unknown"] = stats.get("new_unknown", 0) + int(new["verdict"] == "unknown")
        stats["closed_enum"] = stats.get("closed_enum", 0) + new["closed_enum"]
        if new["verdict"] == "not_robust" and not ref:
            stats["UNSOUND"] += 1
            print("FALSE WITNESS trial", trial, info, flush=True)
        stats["new_unknown_on_robust"] += int(new["verdict"] != "robust" and not ref)
        stats["proofs_with_splits"] += int(new["verdict"] == "robust" and not new["root_certified"])
        stats["new_nodes_total"] += new["nodes"]
        bl = stats["by_L"].setdefault(str(info["L"] - 1) + "_hidden", {"trials": 0, "truth_robust": 0, "new_robust": 0,
                                                                         "old_root_certified": 0})
        bl["trials"] += 1
        bl["truth_robust"] += int(not ref)
        bl["new_robust"] += int(new["verdict"] == "robust")
        bl["old_root_certified"] += int(old["root_certified"])
        if new["verdict"] == "robust" and ref:
            stats["UNSOUND"] += 1
            print("UNSOUND trial", trial, info, flush=True)
        if verbose and not ref:
            print(trial, info, "new", new["verdict"], new["nodes"], "old root", old["root_certified"], flush=True)
    return stats


if __name__ == "__main__":
    import json
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "validate":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
        sd = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        kw = {"priced": True} if "--priced" in sys.argv else {}
        if "--ball" in sys.argv:
            kw["mode"] = "ball"
        if "--portfolio" in sys.argv:
            kw.update(portfolio=True, rho=float(sys.argv[sys.argv.index("--portfolio") + 1]))
        if "--hybrid" in sys.argv:
            i = sys.argv.index("--hybrid")
            kw.update(input_depth=int(sys.argv[i + 1]), input_every=int(sys.argv[i + 2]), input_cap=int(sys.argv[i + 3]))
        if "--enum-flips" in sys.argv:
            kw["enum_flips"] = int(sys.argv[sys.argv.index("--enum-flips") + 1])
        print(json.dumps(validate(n, sd, **kw), indent=1))
