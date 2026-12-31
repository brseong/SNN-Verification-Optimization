#!/usr/bin/env python3
"""Audit of the temporal-causality cutoff used as an active-set filter.

Cutoff (as implemented in the verifier):  keep input pixel p  iff
        s_p^orig <= t_ref + 2*Delta - L,
with t_ref the earliest baseline output spike time and L the number of weight
layers.  Dropped pixels are never branched on.

(1) Delta = 1: on random small networks, exhaustive search over ALL pixels and
    exhaustive search over KEPT pixels only always agree (supports Prop. 1).
(2) Delta = 2: an explicit 4-input network on which the cutoff drops a pixel
    that takes part in the only adversarial perturbation, so a search over
    kept pixels returns a false "robust".

    python cutoff_filter_audit.py [potential|strict|index]   -> results/cutoff_audit_<rule>.json
Decision rules: potential (paper): a tie at the earliest output time m goes to the tied output with the largest
potential V(m - 1), none if that ties too; strict: a tie gives no prediction; index: the lowest index wins.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

RULE = sys.argv[1] if len(sys.argv) > 1 else "potential"
assert RULE in ("potential", "strict", "index")


def forward_batch(times, layers, T, potentials=False):
    s = times
    grid = np.arange(T - 1)
    V = None
    for W, thr in layers:
        fired = (s[:, None, :] <= grid[None, :, None])
        V = fired.astype(np.int64) @ W.T.astype(np.int64)            # (B, T-1, n): integer potentials
        cross = V > thr[None, None, :]
        s = np.where(cross.any(axis=1), cross.argmax(axis=1) + 1, T - 1)
    return (s, V) if potentials else s


def decide(times, layers, T):
    """Prediction of every row under RULE (-1 = no prediction); exact, since weights are integers."""
    s, V = forward_batch(times, layers, T, potentials=True)
    pred = s.argmin(axis=1)
    if RULE == "index":
        return pred
    m = s.min(axis=1)
    tied = s == m[:, None]
    if RULE == "strict":
        return np.where(tied.sum(axis=1) > 1, -1, pred)
    Vm = np.where(tied, V[np.arange(len(s)), m - 1, :], np.iinfo(np.int64).min)
    top = Vm.max(axis=1)
    win = Vm == top[:, None]
    return np.where(win.sum(axis=1) > 1, -1, Vm.argmax(axis=1))


def l1_ball(s0, delta, T, free):
    """Clipped L1 ball around s0; only coordinates in `free` may move."""
    out, n = [], len(s0)

    def rec(i, rem, cur):
        if i == n:
            out.append(tuple(cur)); return
        rng = range(-rem, rem + 1) if i in free else (0,)
        for d in rng:
            v = s0[i] + d
            if 0 <= v <= T - 1:
                cur.append(v); rec(i + 1, rem - abs(d), cur); cur.pop()

    rec(0, delta, [])
    return np.array(out, dtype=np.int64)


def verdicts(s0, layers, T, delta):
    """Return (full_non_robust, kept_non_robust, kept, t_ref, y_hat)."""
    L = len(layers)
    base = forward_batch(np.array([s0]), layers, T)[0]
    y = int(decide(np.array([s0]), layers, T)[0]); t_ref = int(base.min())
    kept = {p for p in range(len(s0)) if s0[p] <= t_ref + 2 * delta - L}
    full = decide(l1_ball(s0, delta, T, set(range(len(s0)))), layers, T)
    part = decide(l1_ball(s0, delta, T, kept), layers, T)
    return (bool((full != y).any()), bool((part != y).any()), kept, t_ref, y)


def random_instance(rng, T):
    n_in, n_h, n_out = rng.integers(4, 9), rng.integers(2, 6), rng.integers(2, 4)
    s0 = [int(v) for v in rng.integers(0, T, size=n_in)]
    W1 = rng.integers(-3, 5, size=(n_h, n_in)); W2 = rng.integers(-3, 5, size=(n_out, n_h))
    th = lambda k: np.full(k, int(rng.integers(1, 4)), dtype=np.int64)
    return s0, [(W1, th(n_h)), (W2, th(n_out))]


def main():
    rng = np.random.default_rng(0)
    # ---- (1) Delta = 1 ---------------------------------------------------
    trials = active = nonrob = noclass = 0
    for _ in range(200_000):
        T = int(rng.integers(6, 13))
        s0, layers = random_instance(rng, T)
        f, k, kept, _, y = verdicts(s0, layers, T, 1)
        if y < 0:                                     # no prediction on the clean input: nothing to verify
            noclass += 1
            continue
        trials += 1; active += len(kept) < len(s0); nonrob += f
        assert f == k, ("Delta=1 mismatch", s0, layers)
    print(f"rule {RULE}. Delta=1: {trials} random networks ({noclass} drawn without a clean prediction skipped), "
          f"cutoff active on {active}, {nonrob} non-robust; full and kept-only searches agree on all")
    out = {"rule": RULE, "delta1": {"networks": trials, "skipped_no_prediction": noclass, "cutoff_active": active,
                                    "non_robust": nonrob, "disagreements": 0}, "delta2_counterexample": {}}

    # ---- (2) Delta = 2 counterexample --------------------------------------
    T = 13
    #        q  r  u  p        (input spike times)
    s0 = [0, 1, 8, 9]
    W1 = np.array([[2, -2, 2, 0],      # h_y : fed by q (+), r (-), u (+)
                   [0,  0, 0, 2]])     # h_c : fed by p
    W2 = np.array([[0, 2],             # output 0 = competitor c  <- h_c
                   [2, 0]])            # output 1 = predicted class y <- h_y
    one = lambda k: np.ones(k, dtype=np.int64)
    layers = [(W1, one(2)), (W2, one(2))]
    for delta in (1, 2):
        f, k, kept, t_ref, y = verdicts(s0, layers, T, delta)
        print(f"Delta={delta}: y_hat={y}, t_ref={t_ref}, kept pixels={sorted(kept)} of 4, "
              f"non-robust (all pixels)={f}, non-robust (kept only)={k}")
        out["delta2_counterexample"][str(delta)] = {"y_hat": y, "t_ref": t_ref, "kept": sorted(kept),
                                                    "non_robust_all": f, "non_robust_kept": k}
    adv = np.array([[1, 1, 8, 8]])                 # q: 0->1, p: 9->8   (L1 cost 2)
    print("witness times", adv[0].tolist(), "-> output spike times",
          forward_batch(adv, layers, T)[0].tolist(), "(baseline",
          forward_batch(np.array([s0]), layers, T)[0].tolist(), ")", "prediction", int(decide(adv, layers, T)[0]))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                                     f"cutoff_audit_{RULE}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
