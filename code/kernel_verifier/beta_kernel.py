#!/usr/bin/env python3
"""Neuron-split branch and bound with Lagrangian split constraints (beta-CROWN analogue, prototype).

Extends crown_kernel.py.  A subproblem fixes some first-layer threshold
events e(h,t) = 1[V(h,t) > theta] to 0 or 1.  Its bound is

    min over admissible shifts x of  R_s(x) + sum_j beta_sj * g_j(x),   beta >= 0,

where R_s is the CROWN relaxation of objective s (sign * output potential),
valid on the subproblem, and g_j(x) <= 0 is the split constraint of event j
(V - theta <= 0 for e = 0, theta - V <= 0 for e = 1).  For every beta >= 0
this is a lower bound on the subproblem (weak duality), it is linear in the
first-layer potentials and therefore in the input shifts, and its minimum is
the multiple-choice knapsack of KIB.  Slopes alpha and multipliers beta
are improved by projected sign-supergradient steps; every iterate is sound.

Fixed events make the indicator of their neuron exact on the subproblem and
tighten the interval bound of the hidden spike time.  Branching picks the
unfixed unstable event with the largest score.  The procedure certifies a
region when every leaf is certified; it is incomplete on its own (a leaf may
stay uncertified), so a complete verifier falls back to input branching.

    python beta_kernel.py --validate 1000
    python beta_kernel.py --net models_kernel/if_T5_h200/net.npz --results results/kernel_if_T5_h200.json \
        --deltas 2 3 --max-nodes 64 --output results/beta_if_T5_h200.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import ttfs_kernel as tk
from crown_kernel import certify_from, mckp_min_argmin


class Region:
    """Data shared by all subproblems of one budget region (A, B) of one input."""

    def __init__(self, net, s, y, opts, P0, A, B, ball):
        self.net, self.y, self.opts, self.P0, self.A, self.B, self.ball = net, y, opts, P0, A, B, ball
        theta, beta = net.theta, net.beta
        c1 = net.cols[1]
        W2 = net.W[1]
        n_out, n1 = W2.shape
        Smax, Smin = net._tables(opts, A, B, ball, keep_all=False)
        self.U = P0 + Smax[A, B] + net.eps[0]
        self.L = P0 + Smin[A, B] - net.eps[0]
        gam = np.zeros((c1, c1))
        for u in range(c1):
            gam[u, u] = 1.0
            for v in range(u):
                gam[u, v] = beta ** (u - v) - beta ** (u - v - 1)
        self.gam = gam
        self.WP = net.W1T[opts.pix]
        up_root, _ = self.interval_outputs(np.zeros_like(self.U, bool), np.zeros_like(self.U, bool))
        specs = [(y, u, +1) for u in range(1, c1)]
        for o in range(n_out):
            if o != y and not (up_root[o, 1:] <= theta).all():
                specs += [(o, u, -1) for u in range(1, c1)]
        self.specs = specs
        C = np.stack([sg * W2[o][:, None] * gam[u][None, :] for o, u, sg in specs])
        C[:, :, 0] = 0.0
        self.C = C

    def interval_outputs(self, F0, F1):
        """Interval bounds on the output potentials, with the hidden spike-time intervals tightened by the
        fixed events (valid on the subproblem)."""
        net = self.net
        Ue = np.where(F0, -np.inf, self.U)              # e = 0: cannot cross at that time
        Le = np.where(F1, np.inf, self.L)               # e = 1: crosses at that time
        lo = net._spike(Ue[None])[0]
        hi = net._spike(Le[None])[0]
        hi = np.maximum(hi, lo)
        Fmax, Fmin = net.KMAX[1][lo, hi], net.KMIN[1][lo, hi]
        return net.Wpos[1] @ Fmax + net.Wneg[1] @ Fmin, net.Wpos[1] @ Fmin + net.Wneg[1] @ Fmax

    def bound(self, F0, F1, iters=12, lr=0.3):
        """Sound lower bounds on every objective of the subproblem; also returns branching scores."""
        net, P0, U, L, C = self.net, self.P0, self.U, self.L, self.C
        theta = net.theta
        n1, c0 = P0.shape
        c1 = net.cols[1]
        S = C.shape[0]
        tol = 1e-6 * theta
        on = (L > theta) | F1
        off = ((U <= theta) | F0) & ~on
        uns = ~on & ~off
        du = np.where(U - theta > tol, U - theta, np.inf)
        dl = np.where(theta - L > tol, theta - L, np.inf)
        const_val = np.full((n1, c1), np.nan)
        const_val[:, 0] = 0.0
        has_lo = np.zeros((n1, c1), bool); tstar = np.zeros((n1, c1), int); a0 = np.zeros((n1, c1))
        has_up = np.zeros((n1, c1), bool); ck0 = np.zeros((n1, c1)); ck1 = np.zeros((n1, c1, c0))
        init_lo = np.zeros((n1, c1)); init_up = np.zeros((n1, c1)); mid_all = np.zeros((n1, c1), bool)
        for v in range(1, c1):
            m = min(v, c0)
            any_on = on[:, :m].any(1)
            all_off = off[:, :m].all(1)
            const_val[any_on, v] = 1.0
            const_val[all_off & ~any_on, v] = 0.0
            mid = ~any_on & ~all_off
            mid_all[:, v] = mid
            val = np.where(uns[:, :m] & np.isfinite(du[:, :m]), (P0[:, :m] - theta) / du[:, :m], -np.inf)
            ts = val.argmax(1)
            ok = mid & np.isfinite(val.max(1))
            has_lo[:, v] = ok; tstar[:, v] = ts
            a0[ok, v] = 1.0 / du[np.nonzero(ok)[0], ts[ok]]
            init_lo[:, v] = (ok & (val.max(1) > 0)).astype(float)
            chord_ok = (np.isfinite(dl[:, :m]) | ~uns[:, :m]).all(1)
            k1 = np.where(uns[:, :m], 1.0 / dl[:, :m], 0.0)
            k0 = np.where(uns[:, :m], -L[:, :m] / dl[:, :m], 0.0).sum(1)
            cv = k0 + (k1 * P0[:, :m]).sum(1)
            okc = mid & chord_ok
            has_up[:, v] = okc; ck0[okc, v] = k0[okc]; ck1[okc, v, :m] = k1[okc]
            init_up[:, v] = (okc & ~(P0[:, :m] > theta).any(1) & (cv < 1.0)).astype(float)
        pos = C > 0
        is_const = ~np.isnan(const_val)[None] & np.ones((S, 1, 1), bool)
        lo_var = pos & has_lo[None] & ~is_const
        up_var = ~pos & (C != 0) & has_up[None] & ~is_const
        alpha = np.where(lo_var, init_lo[None], np.where(up_var, init_up[None], 0.0))
        cv_const = np.nan_to_num(const_val, nan=0.0)
        fallback = np.where(~is_const & ~lo_var & ~up_var & (C != 0), np.where(pos, 0.0, 1.0), 0.0)
        # split constraints g_j = sgn_j * (V(h_j, t_j) - theta) <= 0
        jh0, jt0 = np.nonzero(F0)
        jh1, jt1 = np.nonzero(F1)
        jh = np.concatenate([jh0, jh1]); jt = np.concatenate([jt0, jt1])
        jsg = np.concatenate([np.ones(len(jh0)), -np.ones(len(jh1))])
        J = len(jh)
        betas = np.zeros((S, J))
        bscale = (np.abs(C[:, jh, :]).sum(2) / np.maximum(U[jh, jt] - L[jh, jt], tol)) if J else np.zeros((S, 0))
        best = np.full(S, -np.inf)
        for it in range(iters + 1):
            k0 = np.where(is_const, cv_const[None], 0.0) + fallback
            k0 = k0 + np.where(lo_var, -theta * alpha * a0[None], 0.0)
            k0 = k0 + np.where(up_var, (1.0 - alpha) + alpha * ck0[None], 0.0)
            k1 = np.zeros((S, n1, c1, c0))
            si, hi_, vi = np.nonzero(lo_var)
            k1[si, hi_, vi, tstar[hi_, vi]] = alpha[si, hi_, vi] * a0[hi_, vi]
            k1 += np.where(up_var[..., None], alpha[..., None] * ck1[None], 0.0)
            coefV = np.einsum("shv,shvt->sht", C, k1)
            const = (C * k0).sum((1, 2))
            if J:
                np.add.at(coefV, (slice(None), jh, jt), betas * jsg[None])
                const = const - (betas * jsg[None]).sum(1) * theta
            const = const + np.einsum("sht,ht->s", coefV, P0)
            G = np.einsum("ph,sht,pt->ps", self.WP, coefV, self.opts.dK)
            gmin, picks = mckp_min_argmin(self.opts, G, self.A, self.B, self.ball)
            best = np.maximum(best, const + gmin)
            if it == iters:
                break
            Vstar = np.repeat(P0[None], S, axis=0)
            for sp, sel in enumerate(picks):
                for o in sel:
                    Vstar[sp] += net.W1T[self.opts.pix[o]][:, None] * self.opts.dK[o][None, :]
            Vt = np.take_along_axis(Vstar[:, :, None, :], np.repeat(tstar[None, :, :, None], S, 0), axis=3)[..., 0]
            g_lo = C * a0[None] * (Vt - theta)
            cs = ck0[None] + np.einsum("hvt,sht->shv", ck1, Vstar)
            g_up = C * (cs - 1.0)
            g = np.where(lo_var, g_lo, 0.0) + np.where(up_var, g_up, 0.0)
            step = lr * (0.85 ** it)
            alpha = np.clip(alpha + step * np.sign(g), 0.0, 1.0)
            if J:
                gj = jsg[None] * (Vstar[:, jh, jt] - theta)
                betas = np.maximum(0.0, betas + step * bscale * np.sign(gj))
        # branching scores for unfixed unstable events
        bal = np.where(uns, np.minimum(U - theta, theta - L) / np.maximum(U - L, tol), 0.0)
        wsum = np.abs(C).sum(0)                                  # (n1, c1)
        score = np.zeros((n1, c0))
        for t in range(c0):
            score[:, t] = (wsum[:, t + 1:] * mid_all[:, t + 1:]).sum(1) * bal[:, t]
        return best, score

    def certify(self, F0, F1, iters):
        best, score = self.bound(F0, F1, iters)
        up_i, lo_i = self.interval_outputs(F0, F1)
        up, low = up_i.copy(), lo_i.copy()
        for i, (o, u, sg) in enumerate(self.specs):
            if sg > 0:
                low[o, u] = max(low[o, u], best[i])
            else:
                up[o, u] = min(up[o, u], -best[i])
        slack = self.net.eps[1] + 1e-6 * self.net.theta
        return certify_from(self.net, up, low, self.y, slack), score


def split_certificate(net, s, y, delta, mode="split", max_nodes=64, iters=12, time_limit=None):
    """True if neuron-split branch and bound certifies every budget region within the node limit."""
    assert net.L == 2, "prototype: one hidden layer"
    s = np.asarray(s)
    t0 = time.perf_counter()
    opts = net.options(s, delta)
    P0 = net.W[0] @ net.Kl[0][s]
    stats = {"nodes": 0}
    for A, B in net._splits(delta, mode):
        reg = Region(net, s, y, opts, P0, A, B, mode == "ball")
        n1, c0 = P0.shape
        queue = [(np.zeros((n1, c0), bool), np.zeros((n1, c0), bool))]
        nodes = 0
        while queue:
            if nodes >= max_nodes or (time_limit and time.perf_counter() - t0 > time_limit):
                stats["nodes"] += nodes
                return False, stats
            F0, F1 = queue.pop()
            nodes += 1
            ok, score = reg.certify(F0, F1, iters)
            if ok:
                continue
            score = np.where(F0 | F1, 0.0, score)
            if score.max() <= 0:
                stats["nodes"] += nodes
                return False, stats
            h, t = np.unravel_index(score.argmax(), score.shape)
            G0, G1 = F0.copy(), F1.copy()
            G0[h, t] = True
            G1[h, t] = True
            queue.append((G0, F1.copy()))
            queue.append((F0.copy(), G1))
        stats["nodes"] += nodes
    return True, stats


def validate(trials, seed, max_nodes):
    from kernel_validate import all_shifts
    rng = np.random.default_rng(seed)
    st = {"trials": 0, "robust": 0, "split": 0}
    for _ in range(trials):
        T = int(rng.integers(5, 9))
        beta = float(rng.choice([1.0, 0.9, 0.7, 0.5]))
        delta = int(rng.integers(1, 4))
        N, n1 = int(rng.integers(4, 8)), int(rng.integers(3, 7))
        scale = float(rng.choice([0.5, 1.0, 2.0]))
        W = [rng.normal(0.15, scale, size=(n1, N)), rng.normal(0.15, scale, size=(3, n1))]
        net = tk.Net(W, T, beta, theta=1.0)
        s = rng.integers(0, T, size=N)
        y = int(net.predict(s)[0])
        robust = bool((net.predict(s[None] + all_shifts(s, T, delta)) == y).all())
        ok, _ = split_certificate(net, s, y, delta, max_nodes=max_nodes, iters=8)
        assert robust or not ok, "split certificate for a non-robust instance"
        st["trials"] += 1
        st["robust"] += robust
        st["split"] += ok
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--net", type=str, default=None)
    ap.add_argument("--legacy-dir", type=str, default=None)
    ap.add_argument("--legacy-T", type=int, default=5)
    ap.add_argument("--results", type=str, default=None)
    ap.add_argument("--deltas", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--max-nodes", type=int, default=64)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--time-limit", type=float, default=100.0)
    ap.add_argument("--only-unresolved", action="store_true",
                    help="run only on inputs that input branching left unresolved or that are robust")
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()
    if args.validate:
        print(json.dumps(validate(args.validate, args.seed, args.max_nodes)))
        return
    net = tk.load_net(args.net) if args.net else tk.load_legacy(args.legacy_dir, args.legacy_T)
    res = json.load(open(args.results))
    cfg = res["config"]
    x = (tk.load_npz_times(cfg["npz"], cfg.get("split", "test"))[0] if cfg.get("npz")
         else tk.load_times(cfg.get("dataset", "mnist"), cfg.get("split", "test"), net.T)[0])
    out = {}
    for d in args.deltas:
        k = str(d)
        rec = []
        for r in res["rows"]:
            v = r["bnb"].get(k, {}).get("verdict")
            if v == "not_robust":
                continue
            if args.only_unresolved and v == "robust":
                continue
            t0 = time.perf_counter()
            ok, st = split_certificate(net, x[r["idx"]], r["pred"], d, max_nodes=args.max_nodes, iters=args.iters,
                                       time_limit=args.time_limit)
            rec.append({"idx": r["idx"], "bnb_verdict": v, "bnb_time_s": r["bnb"][k].get("time_s"),
                        "root_interval": bool(r["root_coupled"][k]), "split_certified": bool(ok),
                        "nodes": st["nodes"], "time_s": time.perf_counter() - t0})
            assert not (ok and v == "not_robust")
            print(f"Delta={d} idx={r['idx']:5d} bnb={v:9s} ({r['bnb'][k].get('time_s') or 0:.2f}s) "
                  f"interval_root={rec[-1]['root_interval']!s:5s} split={ok!s:5s} nodes={st['nodes']:4d} "
                  f"t={rec[-1]['time_s']:.2f}s", flush=True)
        out[d] = rec
        n = len(rec)
        print(f"== Delta={d}: inputs {n}, certified by neuron-split BaB {sum(q['split_certified'] for q in rec)}, "
              f"by interval root {sum(q['root_interval'] for q in rec)}, "
              f"unresolved by input BnB {sum(q['bnb_verdict'] not in ('robust', 'not_robust') for q in rec)}, "
              f"of those certified now {sum(q['split_certified'] and q['bnb_verdict'] not in ('robust', 'not_robust') for q in rec)}",
              flush=True)
    if args.output:
        json.dump({"config": vars(args), "by_delta": out}, open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()
