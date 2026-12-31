#!/usr/bin/env python3
"""Spike-time attacks on single-spike networks (ttfs_kernel.Net), to compare attack-based robustness estimates
with exact verdicts.

Two attacks under the same threat model as the verifier (input spike times move, clipped to [0, T-1], sum of
|shifts| <= Delta), both restricted to the shifts that can matter (Net.options, decision horizon):
  random  : uniformly random admissible perturbations that spend the whole budget
  beam    : beam search over single shifts; a state is a set of shifted pixels; it is scored by
            score = gap - 0.5 * tanh(closeness), lower is better for the attacker, where
            gap = min over competitors c of (s_c - s_y + k_c)   (the attack succeeds iff gap <= 0), where k_c = 1
                  if y keeps a tie with c under the network's rule (index: c > y; strict: never; potential:
                  V_c(s_y - 1) < V_y(s_y - 1)) and 0 otherwise
            closeness = (max_c max_{t < s_y - 1} V_c(t) - V_y(s_y - 1)) / theta on the output potentials,
            so that the integer gap dominates and the potentials break ties.
Every witness is replayed with Net.predict and confirmed with Net.exact_predict.
"""
from __future__ import annotations

import time

import numpy as np

from ttfs_kernel import Net


def _out(net, V1):
    """Output potentials on live columns and spike times of all layers, from first-layer potentials (B, n1, c0)."""
    s = net._spike(V1)
    V = V1
    for l in range(1, net.L):
        V = net.W[l] @ net.Kl[l][s]
        s = net._spike(V)
    return V, s


def rule(net):
    return "potential" if hasattr(net, "_decide_pot") else getattr(net, "tie", "index")


def decide(net, Vout, sout):
    """Predictions under the network's tie rule; -1 for no prediction or a potential tie too close for floats
    (such candidates are confirmed exactly by _confirm)."""
    r = rule(net)
    if r == "potential":
        pred, close = net._decide_pot(sout, Vout)
        return np.where(close, -1, pred)
    pred = sout.argmin(axis=1)
    if r == "strict":
        pred = np.where((sout == sout.min(axis=1, keepdims=True)).sum(axis=1) > 1, -1, pred)
    return pred


def _tie_kept(net, Vout, sout, y):
    """(B, n_out) 1 where y keeps a tie with output c at y's spike time, 0 where c would take it (or no prediction)."""
    B, n_out, c = Vout.shape
    r = rule(net)
    if r == "strict":
        return np.zeros((B, n_out), dtype=int)
    if r == "index":
        return np.broadcast_to((np.arange(n_out) > y).astype(int)[None, :], (B, n_out))
    col = np.clip(sout[:, y] - 1, 0, c - 1)                               # potential that made y fire
    Vm = Vout[np.arange(B), :, col]
    return (Vm < Vm[:, [y]]).astype(int)


def _score(net, Vout, sout, y):
    B, n_out, c = Vout.shape
    sy = sout[:, y]
    gaps = sout - sy[:, None] + _tie_kept(net, Vout, sout, y)
    gaps[:, y] = 10 ** 6
    gap = gaps.min(axis=1)
    # closeness: how near a competitor is to crossing before y fires, versus how far above threshold y is
    cols = np.arange(c)[None, :]
    before = cols < (sy - 1)[:, None]                                     # columns strictly before y's crossing
    Vc = np.where(np.arange(n_out)[None, :, None] == y, -np.inf, Vout)
    Vc = np.where(before[:, None, :], Vc, -np.inf).max(axis=(1, 2))
    yc = np.clip(sy - 1, 0, c - 1)
    Vy = Vout[np.arange(B), y, yc]
    Vc = np.where(np.isfinite(Vc), Vc, Vy - net.theta)
    close = (Vc - Vy) / max(abs(net.theta), 1e-12)
    return gap - 0.5 * np.tanh(close)


def _confirm(net, s, y, opts, chosen):
    adv = s.copy()
    for o in chosen:
        adv[opts.pix[o]] += opts.off[o]
    if int(net.predict(adv)[0]) == y:
        return None
    if int(net.exact_predict(adv)) == y:
        return None
    return adv


def beam_attack(net, s, y, delta, width=8, time_limit=None):
    s = np.asarray(s)
    tic = time.perf_counter()
    opts = net.options(s, delta)
    n_opt = len(opts.pix)
    res = {"found": False, "evals": 0}
    if n_opt == 0:
        res["time_s"] = time.perf_counter() - tic
        return res
    P0 = net.W[0] @ net.Kl[0][s]
    # contribution of every option to the first-layer potentials: (n_opt, n1, c0)
    C = net.W[0][:, opts.pix].T[:, :, None] * opts.dK[:, None, :]
    cost = np.abs(opts.off)
    beam = [(0.0, (), 0, P0)]                                             # score, chosen options, spent, V1
    seen = set()
    while beam:
        cand_V, cand_meta = [], []
        for _, chosen, spent, V in beam:
            used = {int(opts.pix[o]) for o in chosen}
            ok = (cost <= delta - spent) & ~np.isin(opts.pix, list(used)) if used else (cost <= delta - spent)
            idx = np.nonzero(ok)[0]
            if len(idx) == 0:
                continue
            cand_V.append(V[None] + C[idx])
            cand_meta += [(chosen, o, spent) for o in idx]
        if not cand_meta:
            break
        Vb = np.concatenate(cand_V)
        Vout, sout = _out(net, Vb)
        sc = _score(net, Vout, sout, y)
        res["evals"] += len(sc)
        order = np.argsort(sc, kind="stable")
        new = []
        for i in order:
            chosen, o, spent = cand_meta[i]
            key = tuple(sorted(chosen + (int(o),)))
            if key in seen:
                continue
            seen.add(key)
            if sc[i] <= 0.5:                                              # gap <= 0: the prediction changes
                adv = _confirm(net, s, y, opts, key)
                if adv is not None:
                    res.update(found=True, witness=adv.tolist(), time_s=time.perf_counter() - tic)
                    return res
            new.append((float(sc[i]), key, spent + int(cost[o]), Vb[i]))
            if len(new) >= width:
                break
        beam = new
        if time_limit is not None and time.perf_counter() - tic > time_limit:
            break
    res["time_s"] = time.perf_counter() - tic
    return res


def random_attack(net, s, y, delta, n=2000, seed=0, chunk=500):
    s = np.asarray(s)
    tic = time.perf_counter()
    rng = np.random.default_rng(seed)
    opts = net.options(s, delta)
    res = {"found": False, "evals": 0}
    if len(opts.pix) == 0:
        res["time_s"] = time.perf_counter() - tic
        return res
    P0 = net.W[0] @ net.Kl[0][s]
    C = net.W[0][:, opts.pix].T[:, :, None] * opts.dK[:, None, :]
    cost = np.abs(opts.off)
    for a in range(0, n, chunk):
        Vs, sets = [], []
        for _ in range(min(chunk, n - a)):
            spent, used, chosen = 0, set(), []
            for o in rng.permutation(len(opts.pix)):
                if spent + cost[o] <= delta and int(opts.pix[o]) not in used:
                    chosen.append(int(o)); used.add(int(opts.pix[o])); spent += int(cost[o])
                    if spent == delta:
                        break
            sets.append(chosen)
            Vs.append(P0 + C[chosen].sum(0) if chosen else P0)
        Vout, sout = _out(net, np.stack(Vs))
        pred = decide(net, Vout, sout)
        res["evals"] += len(pred)
        for i in np.nonzero(pred != y)[0]:
            adv = _confirm(net, s, y, opts, sets[i])
            if adv is not None:
                res.update(found=True, witness=adv.tolist(), time_s=time.perf_counter() - tic)
                return res
    res["time_s"] = time.perf_counter() - tic
    return res


if __name__ == "__main__":
    import argparse
    import json
    import os

    import ttfs_kernel as tk

    ap = argparse.ArgumentParser(description="attack the inputs of a kernel_experiment result file and compare "
                                             "with its exact verdicts")
    ap.add_argument("--result", required=True, help="results/kernel_<name>.json (verdicts and config)")
    ap.add_argument("--max-delta", type=int, default=6)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--random", type=int, default=2000)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    R = json.load(open(args.result))
    cfg = R["config"]
    net = tk.load_net(cfg["net"]) if cfg.get("net") else tk.load_legacy(cfg["legacy_dir"], cfg.get("legacy_T", 5))
    if cfg.get("tie") == "potential":
        import potential_rule
        net = potential_rule.wrap(net)
    else:
        net.tie = cfg.get("tie", "index")
    if cfg.get("npz"):
        x, _ = tk.load_npz_times(cfg["npz"], cfg.get("split", "test"))
    else:
        x, _ = tk.load_times(cfg.get("dataset", "mnist"), cfg.get("split", "test"), net.T, cfg.get("raw_dir"))
    rows = []
    for r in R["rows"]:
        s = x[r["idx"]]
        y = int(r["pred"])
        row = {"idx": r["idx"], "pred": y}
        for d in range(1, args.max_delta + 1):
            k = str(d)
            v = r["bnb"].get(k)
            if v is None:
                continue
            b = beam_attack(net, s, y, d, width=args.width)
            rnd = random_attack(net, s, y, d, n=args.random, seed=d) if not b["found"] else {"found": False, "time_s": 0.0}
            row[k] = {"verdict": v["verdict"], "beam": b["found"], "random": rnd["found"],
                      "beam_s": b["time_s"], "random_s": rnd["time_s"], "verifier_s": v.get("time_s")}
        rows.append(row)
    json.dump({"result": args.result, "width": args.width, "random": args.random, "rows": rows},
              open(args.output, "w"), indent=1)
    print(args.output, len(rows))
