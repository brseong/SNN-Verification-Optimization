#!/usr/bin/env python3
"""Machine check of the 3-SAT reduction used in the NP-completeness proof.

For a 3-CNF formula Phi over n variables with m clauses we build the TTFS
network M_Phi of the proof (two hidden layers, T = 6, budget Delta = n) and
decide non-robustness by exhaustive enumeration of the clipped L1 ball.
The script asserts, for every tested formula,

        Phi satisfiable   <=>   M_Phi is NOT robust at (s0, y_hat, Delta).

Semantics (identical to the paper and to utils/mnist_net.py::forward):
    V_{l,k}(t) = sum_j w_{l-1,j,k} * 1[s_{l-1,j} <= t]
    s_{l,k}    = min({t >= 1 : V_{l,k}(t-1) > theta} U {T-1})
    y_hat      = argmin_k s_{L,k}   (lowest index wins ties)

The proof uses one global threshold theta = 1 and rational weights.  Scaling
all incoming weights of a neuron and its threshold by the same positive
integer does not change any comparison, so the check below uses the
equivalent integer weights / per-neuron thresholds and is exact.
"""
from __future__ import annotations

import argparse
import itertools
import random

import numpy as np

T = 6


def forward_batch(times, layers):
    """times: (B, N) int array of input spike times.  layers: list of
    (W, thr) with W int array (n_out, n_in), thr int array (n_out,).
    Returns (B, n_last) output spike times."""
    s = times
    grid = np.arange(T - 1)                                  # t = 0 .. T-2
    for W, thr in layers:
        fired = (s[:, None, :] <= grid[None, :, None])       # (B, T-1, n_in)
        V = fired.astype(np.int64) @ W.T.astype(np.int64)    # (B, T-1, n_out)
        cross = V > thr[None, None, :]
        any_cross = cross.any(axis=1)
        first = cross.argmax(axis=1)                         # first crossing t
        s = np.where(any_cross, first + 1, T - 1)
    return s


def l1_ball(s0, delta):
    """All integer vectors within L1 distance delta of s0, clipped to [0,T-1]."""
    n = len(s0)
    out = []

    def rec(i, rem, cur):
        if i == n:
            out.append(tuple(cur))
            return
        for d in range(-rem, rem + 1):
            v = s0[i] + d
            if 0 <= v <= T - 1:
                cur.append(v)
                rec(i + 1, rem - abs(d), cur)
                cur.pop()

    rec(0, delta, [])
    return np.array(out, dtype=np.int64)


def build(n, clauses):
    """clauses: list of tuples of literals; literal = (var, sign), sign in {+1,-1}."""
    m = len(clauses)
    lit = lambda v, sg: v if sg > 0 else n + v           # input index of a literal
    n_in = 2 * n + (n + 1)                                   # literals + n+1 triggers
    trig = list(range(2 * n, n_in))
    s0 = [1] * n_in                                          # every input spikes at t = 1

    # hidden layer 1: m clause neurons, n check neurons, 1 relay  (theta scaled to 3)
    W1 = np.zeros((m + n + 1, n_in), dtype=np.int64)
    for j, cl in enumerate(clauses):
        for (v, sg) in set(cl):
            W1[j, lit(v, sg)] = 6                            # weight 2   (x3)
    for i in range(n):
        W1[m + i, lit(i, +1)] = 2                            # weight 2/3 (x3)
        W1[m + i, lit(i, -1)] = 2
    W1[m + n, trig] = 6                                      # weight 2   (x3)
    th1 = np.full(m + n + 1, 3, dtype=np.int64)

    # hidden layer 2: aggregator g (theta scaled to 2m-1), relay r2
    W2 = np.zeros((2, m + n + 1), dtype=np.int64)
    W2[0, :m] = 2                                            # weight 2/(2m-1)
    W2[0, m:m + n] = -2 * (2 * m - 1)                        # weight -2
    W2[1, m + n] = 2
    th2 = np.array([2 * m - 1, 1], dtype=np.int64)

    # outputs: index 0 = target (fed by the relay), index 1 = attack (fed by g)
    W3 = np.array([[0, 2], [2, 0]], dtype=np.int64)
    th3 = np.array([1, 1], dtype=np.int64)
    return s0, [(W1, th1), (W2, th2), (W3, th3)]


def satisfiable(n, clauses):
    for bits in itertools.product([False, True], repeat=n):
        if all(any(bits[v] == (sg > 0) for (v, sg) in cl) for cl in clauses):
            return True
    return False


def non_robust(n, clauses):
    s0, layers = build(n, clauses)
    base = forward_batch(np.array([s0]), layers)[0]
    assert int(np.argmin(base)) == 0 and tuple(base) == (4, 5), base   # y_hat = target
    ball = l1_ball(s0, n)                                    # Delta = n
    out = forward_batch(ball, layers)
    pred = out.argmin(axis=1)                                # numpy argmin = lowest index on ties
    assert out[:, 0].min() >= 3 and out[:, 0].max() <= 4     # target always fires at 3 or 4
    return bool((pred != 0).any()), len(ball)


def all_clauses(n, max_width=3):
    lits = [(v, sg) for v in range(n) for sg in (+1, -1)]
    return [c for w in range(1, max_width + 1) for c in itertools.combinations(lits, w)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random-n3", type=int, default=1500)
    ap.add_argument("--random-n4", type=int, default=150)
    ap.add_argument("--random-n5", type=int, default=12)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    stats = {}

    def check(n, clauses):
        sat = satisfiable(n, clauses)
        nr, size = non_robust(n, clauses)
        assert sat == nr, (n, clauses, sat, nr)
        st = stats.setdefault(n, dict(formulas=0, sat=0, unsat=0, ball=size))
        st["formulas"] += 1
        st["sat" if sat else "unsat"] += 1

    # exhaustive: n = 1 (all formulas), n = 2 (all formulas with <= 4 clauses)
    for n, max_m in ((1, 3), (2, 4)):
        cls = all_clauses(n)
        for m in range(1, max_m + 1):
            for f in itertools.combinations(cls, m):
                check(n, list(f))
    # random: n = 3, 4, 5 with clause counts that give a mix of SAT / UNSAT
    for n, count in ((3, args.random_n3), (4, args.random_n4), (5, args.random_n5)):
        cls = all_clauses(n)
        for _ in range(count):
            m = rng.randint(1, 4 * n + 2)
            f = [rng.choice(cls) for _ in range(m)]
            if rng.random() < 0.3:                 # force some UNSAT instances
                v = rng.randrange(n)
                f += [((v, +1),), ((v, -1),)]
            check(n, f)

    for n in sorted(stats):
        st = stats[n]
        print(f"n={n}: {st['formulas']} formulas ({st['sat']} SAT, {st['unsat']} UNSAT), "
              f"|L1 ball| = {st['ball']}, SAT <=> non-robust on all")
    print("OK")


if __name__ == "__main__":
    main()
