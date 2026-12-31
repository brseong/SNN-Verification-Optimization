#!/usr/bin/env python3
"""Ablation: the exact first-layer knapsack of KIB versus a cardinality-only bound that ignores shift costs.

Cardinality bound, region (A, B) of the split cover (earlier budget A, later budget B):
  upper change of V_h(t) = sum of the A largest positive single-input changes among earlier shifts of at most A
                           steps + sum of the B largest among later shifts of at most B steps
(lower: the most negative ones).  It is sound because at most A inputs move earlier and at most B later, each by a
shift that is admissible on its own; it is never tighter than the knapsack, which also charges the shift lengths.
Variant 'sum' is the literal stability-penalty bound: the A + B largest single-input changes over all shifts that
are admissible in the region, without separating earlier and later moves (looser still).

    python ablation_cardinality.py validate            # soundness on random small networks vs brute force
    python ablation_cardinality.py root <net> ...       # root certification, Delta = 1..4, all 50 inputs
    python ablation_cardinality.py bnb <net> ...        # BnB at Delta = 2 (50 inputs) and 3 (first 20), both bounds
Results: results/ablation_cardinality/<kind>_<net>.json; summary via 'python ablation_cardinality.py summary'.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time

import numpy as np

import ttfs_kernel as tk
from exp_common import MAIN14, RESULTS, STAB3, load_net_and_inputs, load_result, ran

OUT = os.path.join(RESULTS, "ablation_cardinality")


class CardNet(tk.Net):
    variant = "split"

    def _tables(self, opts, A, B, ball, keep_all):
        ca, cb = self._costs(opts, ball)
        n1, c0, R = self.W[0].shape[0], self.cols[0], opts.n_rank
        shape = (A + 1, B + 1, n1, c0)
        if keep_all:
            Smax, Smin = np.zeros((R + 1,) + shape), np.zeros((R + 1,) + shape)
        if self.variant == "sum":
            K = A + B
            top_max, top_min = np.zeros((K, n1, c0)), np.zeros((K, n1, c0))
        else:
            tE_max = {x: np.zeros((x, n1, c0)) for x in range(1, A + 1)}
            tE_min = {x: np.zeros((x, n1, c0)) for x in range(1, A + 1)}
            tL_max = {y: np.zeros((y, n1, c0)) for y in range(1, B + 1)}
            tL_min = {y: np.zeros((y, n1, c0)) for y in range(1, B + 1)}
        cur_max, cur_min = np.zeros(shape), np.zeros(shape)
        for i in range(R - 1, -1, -1):
            os_ = range(opts.first[i], opts.first[i + 1])
            g = {o: self.W1T[opts.pix[o]][:, None] * opts.dK[o][None, :] for o in os_ if ca[o] <= A and cb[o] <= B}
            if self.variant == "sum":
                if g:
                    gm = np.maximum(0.0, np.max(np.stack(list(g.values())), axis=0))
                    gn = np.minimum(0.0, np.min(np.stack(list(g.values())), axis=0))
                    top_max = -np.sort(-np.concatenate([top_max, gm[None]]), axis=0)[:K] if K else top_max
                    top_min = np.sort(np.concatenate([top_min, gn[None]]), axis=0)[:K] if K else top_min
                # a region (x, y) <= (A, B) is bounded by the region (A, B) itself (sound, monotone)
                for x in range(A + 1):
                    for y in range(B + 1):
                        k = x + y
                        cur_max[x, y] = top_max[:k].sum(axis=0) if k else 0.0
                        cur_min[x, y] = top_min[:k].sum(axis=0) if k else 0.0
            else:
                for x in range(1, A + 1):
                    ge = [v for o, v in g.items() if 0 < ca[o] <= x and cb[o] == 0]
                    if ge:
                        gm = np.maximum(0.0, np.max(np.stack(ge), axis=0))
                        gn = np.minimum(0.0, np.min(np.stack(ge), axis=0))
                        tE_max[x] = -np.sort(-np.concatenate([tE_max[x], gm[None]]), axis=0)[:x]
                        tE_min[x] = np.sort(np.concatenate([tE_min[x], gn[None]]), axis=0)[:x]
                for y in range(1, B + 1):
                    gl = [v for o, v in g.items() if 0 < cb[o] <= y and ca[o] == 0]
                    if gl:
                        gm = np.maximum(0.0, np.max(np.stack(gl), axis=0))
                        gn = np.minimum(0.0, np.min(np.stack(gl), axis=0))
                        tL_max[y] = -np.sort(-np.concatenate([tL_max[y], gm[None]]), axis=0)[:y]
                        tL_min[y] = np.sort(np.concatenate([tL_min[y], gn[None]]), axis=0)[:y]
                eM = [np.zeros((n1, c0))] + [tE_max[x].sum(axis=0) for x in range(1, A + 1)]
                em = [np.zeros((n1, c0))] + [tE_min[x].sum(axis=0) for x in range(1, A + 1)]
                lM = [np.zeros((n1, c0))] + [tL_max[y].sum(axis=0) for y in range(1, B + 1)]
                lm = [np.zeros((n1, c0))] + [tL_min[y].sum(axis=0) for y in range(1, B + 1)]
                for x in range(A + 1):
                    for y in range(B + 1):
                        cur_max[x, y] = eM[x] + lM[y]
                        cur_min[x, y] = em[x] + lm[y]
            if keep_all:
                Smax[i], Smin[i] = cur_max, cur_min
            else:
                cur_max, cur_min = cur_max.copy(), cur_min.copy()
        if keep_all:
            return Smax, Smin
        return cur_max, cur_min


class CardSumNet(CardNet):
    variant = "sum"


def validate(n_nets=300, seed=0):
    """Random small nets: exact extremes of every first-layer potential over each split region (brute force) vs the
    knapsack (must be equal) and both cardinality variants (must be at least as wide)."""
    rng = np.random.default_rng(seed)
    worst = {"knap_gap": 0.0, "card_viol": 0.0, "sum_viol": 0.0}
    looser = {"split": 0, "sum": 0}
    checks = 0
    for it in range(n_nets):
        T = int(rng.choice([5, 6, 8])); N = int(rng.integers(3, 7)); n1 = int(rng.integers(2, 5))
        beta = float(rng.choice([1.0, 0.9, 0.5])); delta = int(rng.integers(1, 4))
        W = [rng.normal(size=(n1, N)), rng.normal(size=(3, n1))]
        nets = {k: c(W, T, beta, 1.0) for k, c in (("knap", tk.Net), ("split", CardNet), ("sum", CardSumNet))}
        net = nets["knap"]
        s = rng.integers(0, T, size=N)
        opts = net.options(s, delta)
        P0 = net.W[0] @ net.Kl[0][s]
        # all perturbations restricted to live options, with (earlier total, later total)
        per_pix = [[(0, 0)] + [(int(opts.off[o]), o) for o in range(opts.first[i], opts.first[i + 1])]
                   for i in range(opts.n_rank)]
        for A, B in net._splits(delta, "split"):
            hi = np.full_like(P0, -np.inf); lo = np.full_like(P0, np.inf)
            for combo in itertools.product(*per_pix):
                e = sum(-d for d, _ in combo if d < 0); l = sum(d for d, _ in combo if d > 0)
                if e > A or l > B:
                    continue
                V = P0.copy()
                for d, o in combo:
                    if d:
                        V += net.W1T[opts.pix[o]][:, None] * opts.dK[o][None, :]
                hi = np.maximum(hi, V); lo = np.minimum(lo, V)
            for k, nt in nets.items():
                Smax, Smin = nt._tables(opts, A, B, False, keep_all=False)
                up, dn = P0 + Smax[A, B], P0 + Smin[A, B]
                if k == "knap":
                    worst["knap_gap"] = max(worst["knap_gap"], float(np.abs(up - hi).max()), float(np.abs(dn - lo).max()))
                else:
                    v = max(float((hi - up).max()), float((dn - lo).max()))
                    worst[f"{'card' if k == 'split' else 'sum'}_viol"] = max(worst[f"{'card' if k == 'split' else 'sum'}_viol"], v)
                    looser[k] += int((up - hi).max() > 1e-9 or (lo - dn).max() > 1e-9)
            checks += 1
    res = {"random_nets": n_nets, "regions_checked": checks, "max_abs_gap_knapsack_vs_exact": worst["knap_gap"],
           "max_violation_cardinality_split": worst["card_viol"], "max_violation_cardinality_sum": worst["sum_viol"],
           "regions_where_cardinality_split_is_looser": looser["split"],
           "regions_where_cardinality_sum_is_looser": looser["sum"]}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "validate.json"), "w"), indent=1)
    print(res)


def root(key):
    R = load_result(key)
    out = {"net": key, "rows": []}
    nets = {}
    for k, cls in (("card", CardNet), ("cardsum", CardSumNet)):
        nets[k], x = load_net_and_inputs(R["config"], cls)
    for r in R["rows"]:
        s, y = x[r["idx"]], int(r["pred"])
        row = {"idx": r["idx"], "knap": {d: bool(r["root_coupled"][str(d)]) for d in range(1, 5)}}
        for k, net in nets.items():
            alive = True
            row[k] = {}
            for d in range(1, 5):
                alive = alive and net.root_certificate(s, y, d, True, "split")
                row[k][d] = bool(alive)
                if row[k][d] and not row["knap"][d]:
                    raise AssertionError(f"cardinality certified but knapsack did not: {key} {r['idx']} {d}")
        out["rows"].append(row)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, f"root_{key}.json"), "w"), indent=1)
    c = {k: [sum(rw[k][d] for rw in out["rows"]) for d in range(1, 5)] for k in ("knap", "card", "cardsum")}
    print(key, c, flush=True)


def bnb(key, limit=100.0):
    R = load_result(key)
    card, x = load_net_and_inputs(R["config"], CardNet)
    knap = tk.Net(card.W, card.T, card.beta, card.theta)
    out = {"net": key, "limit": limit, "machine": "shared (other pipelines running), one thread", "rows": []}
    for d, nin in ((2, 50), (3, 20)):
        for r in R["rows"][:nin]:
            st = r["bnb"].get(str(d))
            if not ran(st):
                continue
            s, y = x[r["idx"]], int(r["pred"])
            row = {"idx": r["idx"], "delta": d, "stored": st["verdict"]}
            for k, net in (("knap", knap), ("card", card)):
                v = net.verify(s, y, d, use_bound=True, mode="split", time_limit=limit)
                row[k] = {q: v[q] for q in ("verdict", "time_s", "nodes", "candidates", "bound_calls", "pruned",
                                            "root_certified")}
                if v["verdict"] in ("robust", "not_robust") and v["verdict"] != st["verdict"]:
                    raise AssertionError(f"verdict mismatch {key} {r['idx']} d={d} {k}: {v['verdict']} vs {st['verdict']}")
            out["rows"].append(row)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, f"bnb_{key}.json"), "w"), indent=1)
    for d in (2, 3):
        rs = [q for q in out["rows"] if q["delta"] == d]
        f = lambda k: (np.mean([q[k]["time_s"] for q in rs]), sum(q[k]["verdict"] != "timeout" for q in rs),
                       np.mean([q[k]["candidates"] for q in rs]))
        print(key, d, "knap", f("knap"), "card", f("card"), flush=True)


def summary():
    res = {"note": "root counts are cumulative over Delta like the paper; BnB on the inputs the stored BnB decided "
                   "(not inherited), Delta=2 all 50 inputs, Delta=3 the first 20; knapsack rerun in the same process "
                   "for same-load timing; machine shared with other pipelines", "root": {}, "bnb": {}}
    v = os.path.join(OUT, "validate.json")
    if os.path.exists(v):
        res["validate"] = json.load(open(v))
    for key in MAIN14 + STAB3:
        f = os.path.join(OUT, f"root_{key}.json")
        if os.path.exists(f):
            rows = json.load(open(f))["rows"]
            res["root"][key] = {k: {d: sum(rw[k][str(d)] for rw in rows) for d in range(1, 5)}
                                for k in ("knap", "card", "cardsum")}
        f = os.path.join(OUT, f"bnb_{key}.json")
        if os.path.exists(f):
            rows = json.load(open(f))["rows"]
            per = {}
            for d in (2, 3):
                rs = [q for q in rows if q["delta"] == d]
                per[d] = {k: {"n": len(rs), "decided": sum(q[k]["verdict"] != "timeout" for q in rs),
                              "mean_time_s": float(np.mean([q[k]["time_s"] for q in rs])) if rs else None,
                              "mean_candidates": float(np.mean([q[k]["candidates"] for q in rs])) if rs else None,
                              "mean_nodes": float(np.mean([q[k]["nodes"] for q in rs])) if rs else None}
                          for k in ("knap", "card")}
            res["bnb"][key] = per
    json.dump(res, open(os.path.join(RESULTS, "ablation_cardinality.json"), "w"), indent=1)
    print(json.dumps(res["root"], indent=0)[:4000])
    for key, per in res["bnb"].items():
        for d, s in per.items():
            print(key, d, {k: (s[k]["decided"], s[k]["n"], round(s[k]["mean_time_s"], 3), round(s[k]["mean_candidates"]))
                           for k in s})


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "validate":
        validate()
    elif cmd == "root":
        for k in sys.argv[2:]:
            root(k)
    elif cmd == "bnb":
        for k in sys.argv[2:]:
            bnb(k)
    elif cmd == "summary":
        summary()
