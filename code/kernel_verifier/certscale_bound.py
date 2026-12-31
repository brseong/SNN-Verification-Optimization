#!/usr/bin/env python3
"""Bound-only certified accuracy on a whole test split (experiment A of the certified-training scaling study).

The certificate is the one kernel_experiment.py stores as `root_coupled`: under the potential tie rule
(potential_rule.PotentialNet), for every budget d' = 1..d the split cover {(j, d'-j)} of the L1 ball must pass
Net._certify on the exact first-layer knapsack extremes (Net.root_certificate(s, y, d', True, "split")).

Batched float64 torch evaluation of the SAME quantity for non-leaky networks (beta = 1, no kernel):
  * with beta = 1 a pixel changes V_h(t) by +-w_hp or not at all; the cheapest move that does costs s-t steps
    earlier (pixel firing after t) or t+1-s steps later (pixel firing at or before t).  Earlier moves use only the
    'earlier' budget A and later moves only B, and for one (h, t) and one direction a pixel has at most one
    useful move, so the table entry Smax[A, B][h, t] of Net._tables(ball=False) equals E_up(A) + L_up(B), each
    a 0/1 knapsack whose items fall into cost classes; inside a class the best n items are the n largest gains.
  * the top-n sums are read from the weights of every neuron sorted once; the classes are combined by a small
    dynamic program over the budget.  One table of size D+1 serves every budget d <= D and every split.
  * the class-separation step is a line-by-line port of PotentialNet._certify (same eps slack, same tables).
Only the summation order differs from NumPy (rounding ~1e-13, far below the eps slack); `--check` compares the
verdicts with the stored root_coupled values and `--numpy-check` with Net.root_certificate directly.

    python certscale_bound.py --nets if_T5_h200 stab2_if_T5_h200 ... [--dmax 32]
Writes results/certscale/bound_<name>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

import potential_rule
import ttfs_kernel as tk

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "certscale")
MNIST_RAW = os.environ.get("MNIST_RAW")  # folder with the raw MNIST idx files
REPORT = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]


def load(name, split="test"):
    path = os.path.join(HERE, "models_kernel", name, "net.npz")
    z = np.load(path, allow_pickle=False)
    meta = eval(str(z["meta"]))
    net = potential_rule.wrap(tk.load_net(path))
    ds = meta["dataset"]
    if ds == "mnist":
        x, y = tk.load_times("mnist", split, net.T, MNIST_RAW)
    else:
        x, y = tk.load_npz_times(ds, split)
    return net, x, y, meta


class GpuBound:
    def __init__(self, net, dev="cuda"):
        assert net.kernel is None and net.beta == 1.0, "beta = 1 only"
        assert hasattr(net, "_decide_pot"), "potential rule expected"
        self.net, self.dev = net, dev
        f = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev, dtype=torch.float64)
        self.T, self.L, self.theta = net.T, net.L, net.theta
        self.c0 = net.cols[0]
        W0 = net.W[0]
        self.W0 = f(W0)
        self.K0 = f(net.Kl[0])                                    # (T, c0)
        self.sorted = {}
        for sign, G in (("p", np.maximum(W0, 0.0)), ("n", np.maximum(-W0, 0.0))):
            K = max(1, int((G > 0).sum(axis=1).max()))
            order = np.argsort(-G, axis=1, kind="stable")[:, :K]
            self.sorted[sign] = (torch.as_tensor(order, device=dev), f(np.take_along_axis(G, order, axis=1)))
        self.Wpos = [f(w) for w in net.Wpos]
        self.Wneg = [f(w) for w in net.Wneg]
        self.KMAX = [f(k) for k in net.KMAX]
        self.KMIN = [f(k) for k in net.KMIN]
        self.eps = [float(e) for e in net.eps]

    # ---- first-layer knapsack tables for budgets 0..D
    def tables(self, s, D):
        """s: (B, N) long.  Returns P0 (B, n1, c0) and EU, LU, ED, LD, each (B, n1, c0, D+1)."""
        B = s.shape[0]
        T, c0 = self.T, self.c0
        P0 = torch.matmul(self.W0, self.K0[s])                    # (B, n1, c0)
        top = {}
        for sign in ("p", "n"):
            order, w = self.sorted[sign]
            ss = s[:, order]                                      # (B, n1, K)
            for v in range(T):
                m = ss == v
                cw = torch.cumsum(torch.where(m, w[None], torch.zeros((), dtype=w.dtype, device=w.device)), dim=2)
                cnt = torch.cumsum(m.to(torch.int64), dim=2)
                idx = torch.where(m, cnt.clamp(max=D + 1), torch.zeros_like(cnt))
                out = torch.zeros(B, w.shape[0], D + 2, dtype=torch.float64, device=self.dev)
                out.scatter_(2, idx, cw)
                out[..., 0] = 0.0
                top[sign, v] = torch.cummax(out[..., :D + 1], dim=2).values     # top-n sum, n = 0..D
                del m, cw, cnt, idx, out
            del ss

        def combine(classes):
            """classes: list of (cost c, table G (B, n1, D+1)).  0/1 knapsack value for budgets 0..D."""
            F = torch.zeros(B, self.W0.shape[0], D + 1, dtype=torch.float64, device=self.dev)
            for c, G in classes:
                if c > D:
                    continue
                new = F.clone()
                for n in range(1, D // c + 1):
                    new[..., c * n:] = torch.maximum(new[..., c * n:], F[..., :D + 1 - c * n] + G[..., n:n + 1])
                F = new
            return F
        EU, LU, ED, LD = [], [], [], []
        for t in range(c0):
            e_cls = [(c, t + c) for c in range(1, T - t)]                    # (cost, spike time) moved earlier to t
            l_cls = [(c, t + 1 - c) for c in range(1, t + 2)]               # moved later to t + 1 (<= T-1)
            EU.append(combine([(c, top["p", v]) for c, v in e_cls]))
            LU.append(combine([(c, top["n", v]) for c, v in l_cls]))
            ED.append(combine([(c, top["n", v]) for c, v in e_cls]))
            LD.append(combine([(c, top["p", v]) for c, v in l_cls]))
        st = lambda X: torch.stack(X, dim=2)                                 # (B, n1, c0, D+1)
        return P0, st(EU), st(LU), st(ED), st(LD)

    def _spike(self, V):
        nb = (~(V > self.theta)).to(torch.int64).cumprod(dim=-1).sum(dim=-1)   # columns before the first crossing
        return torch.where(nb < V.shape[-1], nb + 1, torch.full_like(nb, self.T - 1))

    def certify(self, Vmax, Vmin, y):
        """Port of PotentialNet._certify.  Vmax, Vmin: (R, n1, c0); y: (R,) long."""
        lo = self._spike(Vmax + self.eps[0])
        hi = self._spike(Vmin - self.eps[0])
        Umax, Umin = Vmax, Vmin
        for l in range(1, self.L):
            Fmax, Fmin = self.KMAX[l][lo, hi], self.KMIN[l][lo, hi]
            Umax = torch.matmul(self.Wpos[l], Fmax) + torch.matmul(self.Wneg[l], Fmin)
            Umin = torch.matmul(self.Wpos[l], Fmin) + torch.matmul(self.Wneg[l], Fmax)
            lo = self._spike(Umax + self.eps[l])
            hi = self._spike(Umin - self.eps[l])
        R = lo.shape[0]
        ar = torch.arange(R, device=self.dev)
        hy = hi[ar, y]
        col = hy - 1
        vy = Umin[ar, y, col] - self.eps[-1]
        vo = Umax[ar, :, col] + self.eps[-1]
        ok = (hy[:, None] < lo) | ((hy[:, None] == lo) & (vy[:, None] > vo + self.eps[-1]))
        ok[ar, y] = True
        return ok.all(dim=1)

    def first_fail(self, s, y, D, d_start=1, rows=None):
        """Smallest budget d in d_start..D at which the bound fails (D + 1 if none).  s (B, N), y (B,) on device."""
        B = s.shape[0]
        n1, c0 = self.W0.shape[0], self.c0
        if rows is None:
            rows = max(64, int(1.2e9 / (n1 * c0 * 8 * 12)))
        P0, EU, LU, ED, LD = self.tables(s, D)
        fail = torch.full((B,), D + 1, dtype=torch.int64, device=self.dev)
        alive = torch.arange(B, device=self.dev)
        for d in range(d_start, D + 1):
            if len(alive) == 0:
                break
            j = torch.arange(d + 1, device=self.dev)
            ok = torch.ones(len(alive), dtype=torch.bool, device=self.dev)
            per = max(1, rows // (d + 1))
            for a in range(0, len(alive), per):
                ia = alive[a:a + per]
                up = EU[ia][..., j] + LU[ia][..., d - j]                     # (n, n1, c0, d+1)
                dn = ED[ia][..., j] + LD[ia][..., d - j]
                n = len(ia)
                Vmax = (P0[ia][..., None] + up).permute(0, 3, 1, 2).reshape(n * (d + 1), n1, c0)
                Vmin = (P0[ia][..., None] - dn).permute(0, 3, 1, 2).reshape(n * (d + 1), n1, c0)
                c = self.certify(Vmax, Vmin, y[ia].repeat_interleave(d + 1))
                ok[a:a + per] = c.view(n, d + 1).all(dim=1)
            fail[alive[~ok]] = d
            alive = alive[ok]
        return fail


def evaluate(name, dmax=32, stage=6, batch=None, dev="cuda", limit=None, indices=None):
    """first-fail budget of every correctly classified test input (0 for misclassified)."""
    net, x, y, meta = load(name)
    if limit:
        x, y = x[:limit], y[:limit]
    pred = np.concatenate([net.predict(x[a:a + 1000]) for a in range(0, len(x), 1000)])
    gb = GpuBound(net, dev)
    n1, K = net.W[0].shape[0], max(v[0].shape[1] for v in gb.sorted.values())
    if batch is None:
        per_in = n1 * K * 8 * 6 + n1 * (dmax + 2) * 8 * (2 * net.T + 4 * net.cols[0] + 4)
        batch = int(max(8, min(1024, 5e9 / per_in)))
    idx = np.nonzero(pred == y)[0] if indices is None else np.asarray([i for i in indices if pred[i] == y[i]])
    fail = np.zeros(len(x), dtype=np.int64)                      # 0: misclassified (never certified)
    xs, ys = torch.as_tensor(x, device=dev), torch.as_tensor(pred, device=dev)
    tic = time.time()
    with torch.no_grad():
        d1 = min(stage, dmax)
        f1 = np.zeros(len(idx), dtype=np.int64)
        for a in range(0, len(idx), batch):
            ib = torch.as_tensor(idx[a:a + batch], device=dev)
            f1[a:a + batch] = gb.first_fail(xs[ib], ys[ib], d1).cpu().numpy()
        t1 = time.time() - tic
        fail[idx] = f1
        if dmax > d1:
            rest = idx[f1 > d1]
            for a in range(0, len(rest), batch):
                ib = torch.as_tensor(rest[a:a + batch], device=dev)
                fail[rest[a:a + batch]] = gb.first_fail(xs[ib], ys[ib], dmax, d_start=d1 + 1).cpu().numpy()
    return {"name": name, "n": len(x), "clean_acc": float((pred == y).mean()), "pred": pred, "y": y, "fail": fail,
            "time_s": time.time() - tic, "stage1_s": t1, "meta": meta, "net": net, "x": x, "gb": gb}


def stored_check(name, r):
    """Compare with root_coupled of results/kernel_<name>.json (50 inputs).  Returns (compared, mismatches)."""
    p = os.path.join(HERE, "results", f"kernel_{name}.json")
    if not os.path.exists(p):
        return None
    R = json.load(open(p))
    if R["config"].get("tie") != "potential":
        return None
    n = bad = 0
    for row in R["rows"]:
        i = row["idx"]
        if i >= r["n"]:
            continue
        assert int(row["pred"]) == int(r["pred"][i]), "stored prediction differs"
        for d, v in row["root_coupled"].items():
            mine = bool(r["fail"][i] > int(d))
            n += 1
            bad += int(mine != bool(v))
    return n, bad


def numpy_check(r, n_inputs, deltas, seed=0, prefer_alive=True):
    """Compare with Net.root_certificate (cumulative over d' <= d is implied by using the first-fail budget):
    for every sampled input the NumPy bound must certify first_fail - 1 (if in deltas) and reject first_fail."""
    net, x, pred, fail = r["net"], r["x"], r["pred"], r["fail"]
    rng = np.random.default_rng(seed)
    cand = np.nonzero(fail > 0)[0]
    if prefer_alive:                                             # half of the sample from the inputs certified furthest
        far = cand[np.argsort(-fail[cand], kind="stable")[:max(n_inputs * 4, 8)]]
        pick = np.concatenate([rng.choice(far, n_inputs // 2, replace=False),
                               rng.choice(cand, n_inputs - n_inputs // 2, replace=False)])
    else:
        pick = rng.choice(cand, n_inputs, replace=False)
    n = bad = 0
    detail = []
    for i in pick:
        for d in deltas:
            ref = bool(net.root_certificate(x[i], int(pred[i]), d, True, "split"))
            # mine: certified at d itself (not cumulative) is not stored; compare where the two notions agree
            ff = int(fail[i])
            if d < ff:
                mine = True
            elif d == ff:
                mine = False
            else:
                continue                                         # beyond the first failure: cumulative AND, no claim
            n += 1
            bad += int(mine != ref)
            detail.append([int(i), d, ff, ref])
    return n, bad, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", required=True)
    ap.add_argument("--dmax", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--numpy-check", type=int, default=0, help="inputs compared with Net.root_certificate")
    ap.add_argument("--numpy-deltas", type=int, nargs="*", default=[1, 2, 3, 4, 6, 8, 12, 16])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name in args.nets:
        out = os.path.join(OUT, f"bound_{name}.json")
        if os.path.exists(out) and not args.force and not args.numpy_check:
            continue
        r = evaluate(name, args.dmax, limit=args.limit)
        fail = r["fail"]
        cert = {d: float((fail > d).mean()) for d in range(1, args.dmax + 1)}
        res = {"name": name, "n": r["n"], "clean_acc": r["clean_acc"], "certified_acc": cert,
               "time_s": r["time_s"], "dmax": args.dmax, "tie": "potential",
               "meta": {k: v for k, v in r["meta"].items() if isinstance(v, (int, float, str, list, bool, type(None)))},
               "first_fail": fail.tolist()}
        sc = stored_check(name, r)
        if sc:
            res["stored_check"] = {"compared": sc[0], "mismatch": sc[1]}
        if args.numpy_check:
            tic = time.time()
            n, bad, det = numpy_check(r, args.numpy_check, args.numpy_deltas)
            res["numpy_check"] = {"compared": n, "mismatch": bad, "detail": det, "time_s": time.time() - tic}
        if not args.limit:
            json.dump(res, open(out, "w"))
        print(f"{name:34s} clean {r['clean_acc'] * 100:6.2f} | " + " ".join(f"{cert[d] * 100:5.1f}" for d in REPORT if d <= args.dmax)
              + f" | {r['time_s']:.0f}s (stage1 {r['stage1_s']:.0f}s) stored {sc} numpy {res.get('numpy_check', {}).get('compared')}/{res.get('numpy_check', {}).get('mismatch')}",
              flush=True)


if __name__ == "__main__":
    main()
