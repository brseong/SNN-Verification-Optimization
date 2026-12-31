#!/usr/bin/env python3
"""Empirical robustness under the spike-shift threat model (experiment D).

The attack is the beam search of spike_attack.beam_attack (the repository's strongest attack; attack_strong.py
runs it with a wider beam), with the candidate scoring moved to the GPU: same states, same score
(spike_attack._score under the potential rule), same stable ordering and de-duplication, and every witness is
confirmed with the repository's spike_attack._confirm (Net.predict and Net.exact_predict).  `--compare` runs
both implementations on a few inputs.

Inputs: the first --n test inputs of a seeded permutation (all of them, misclassified ones count as not robust).
Budgets in increasing order; a witness at a smaller budget counts for the larger ones; inputs that the bound
certifies at a budget (results/certscale/bound_<name>.json) are not attacked there (no witness can exist).

    python certscale_attack.py --nets if_T5_h200 ... --n 500   (beam width 64 for Delta <= 8, 16 above)
Writes results/certscale/attack_<name>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

import spike_attack
from certscale_bound import GpuBound, load, OUT


class GpuBeam:
    def __init__(self, net, dev="cuda"):
        self.net, self.dev = net, dev
        self.gb = GpuBound(net, dev)
        f = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev, dtype=torch.float64)
        self.W = [f(w) for w in net.W]
        self.Kl = [f(k) for k in net.Kl]
        self.theta = net.theta

    def _out(self, V1):
        s = self.gb._spike(V1)
        V = V1
        for l in range(1, self.net.L):
            V = torch.matmul(self.W[l], self.Kl[l][s])
            s = self.gb._spike(V)
        return V, s

    def _score(self, Vout, sout, y):
        B, n_out, c = Vout.shape
        ar = torch.arange(B, device=self.dev)
        sy = sout[:, y]
        col = (sy - 1).clamp(0, c - 1)
        Vm = Vout[ar, :, col]
        kept = (Vm < Vm[:, [y]]).to(torch.int64)                      # potential rule (spike_attack._tie_kept)
        gaps = sout - sy[:, None] + kept
        gaps[:, y] = 10 ** 6
        gap = gaps.min(dim=1).values
        cols = torch.arange(c, device=self.dev)[None, :]
        before = cols < (sy - 1)[:, None]
        ninf = torch.full((), -float("inf"), dtype=Vout.dtype, device=self.dev)
        Vc = torch.where((torch.arange(n_out, device=self.dev) == y)[None, :, None], ninf, Vout)
        Vc = torch.where(before[:, None, :], Vc, ninf).amax(dim=(1, 2))
        Vy = Vout[ar, y, col]
        Vc = torch.where(torch.isfinite(Vc), Vc, Vy - self.theta)
        close = (Vc - Vy) / max(abs(self.theta), 1e-12)
        return gap.to(torch.float64) - 0.5 * torch.tanh(close)

    def attack(self, s, y, delta, width=16, chunk=40000):
        net, dev = self.net, self.dev
        s = np.asarray(s)
        tic = time.perf_counter()
        opts = net.options(s, delta)
        n_opt = len(opts.pix)
        res = {"found": False, "evals": 0}
        if n_opt == 0:
            res["time_s"] = time.perf_counter() - tic
            return res
        st = torch.as_tensor(s, device=dev)
        P0 = torch.matmul(self.W[0], self.Kl[0][st])
        pix = torch.as_tensor(opts.pix, device=dev)
        dK = torch.as_tensor(opts.dK, device=dev, dtype=torch.float64)
        Wc = self.W[0][:, pix].t().contiguous()                       # (n_opt, n1)
        cost = torch.as_tensor(np.abs(opts.off), device=dev)
        cost_np = np.abs(opts.off)
        beam = [((), 0, P0)]
        seen = set()
        while beam:
            sc_parts, par, optidx = [], [], []
            for bi, (chosen, spent, V) in enumerate(beam):
                ok = cost <= delta - spent
                if chosen:
                    used = pix[torch.as_tensor(list(chosen), device=dev)]
                    ok &= ~torch.isin(pix, used)
                idx = torch.nonzero(ok)[:, 0]
                if len(idx) == 0:
                    continue
                for a in range(0, len(idx), chunk):
                    ia = idx[a:a + chunk]
                    Vb = V[None] + Wc[ia][:, :, None] * dK[ia][:, None, :]
                    Vout, sout = self._out(Vb)
                    sc_parts.append(self._score(Vout, sout, y))
                par.append(torch.full((len(idx),), bi, dtype=torch.int64, device=dev))
                optidx.append(idx)
            if not sc_parts:
                break
            sc = torch.cat(sc_parts)
            par, optidx = torch.cat(par), torch.cat(optidx)
            res["evals"] += len(sc)
            order = torch.argsort(sc, stable=True)
            new = []
            pos = 0
            while pos < len(order) and len(new) < width:
                blk = order[pos:pos + 4096]
                pos += 4096
                sc_b, par_b, opt_b = sc[blk].cpu().numpy(), par[blk].cpu().numpy(), optidx[blk].cpu().numpy()
                for q in range(len(blk)):
                    chosen, spent, V = beam[par_b[q]]
                    o = int(opt_b[q])
                    key = tuple(sorted(chosen + (o,)))
                    if key in seen:
                        continue
                    seen.add(key)
                    if sc_b[q] <= 0.5:
                        adv = spike_attack._confirm(net, s, y, opts, key)
                        if adv is not None:
                            res.update(found=True, witness=adv.tolist(), time_s=time.perf_counter() - tic)
                            return res
                    new.append((key, spent + int(cost_np[o]), V + Wc[o][:, None] * dK[o][None, :]))
                    if len(new) >= width:
                        break
            beam = new
        res["time_s"] = time.perf_counter() - tic
        return res


def compare(name, n=6, deltas=(2, 4, 8), width=8, seed=1):
    net, x, y, _ = load(name)
    pred = net.predict(x[:2000])
    gbm = GpuBeam(net)
    rng = np.random.default_rng(seed)
    idx = rng.choice(np.nonzero(pred == y[:2000])[0], n, replace=False)
    agree = tot = 0
    for i in idx:
        for d in deltas:
            a = spike_attack.beam_attack(net, x[i], int(pred[i]), d, width=width)
            b = gbm.attack(x[i], int(pred[i]), d, width=width)
            tot += 1
            agree += int(a["found"] == b["found"])
            print(name, int(i), d, "numpy", a["found"], f"{a['time_s']:.2f}s evals {a['evals']}", "gpu", b["found"],
                  f"{b['time_s']:.2f}s evals {b['evals']}", flush=True)
    print(f"compare {name}: found-flags agree {agree}/{tot}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--deltas", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--width", type=int, default=16, help="beam width for budgets > --small")
    ap.add_argument("--width-small", type=int, default=64, help="beam width for budgets <= --small (attack_strong.py uses 64)")
    ap.add_argument("--small", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    for name in args.nets:
        if args.compare:
            compare(name)
            continue
        out = os.path.join(OUT, f"attack_{name}.json")
        if os.path.exists(out):
            continue
        net, x, y, _ = load(name)
        B = json.load(open(os.path.join(OUT, f"bound_{name}.json")))
        ff = np.asarray(B["first_fail"])
        idx = np.random.default_rng(args.seed).permutation(len(x))[:args.n]
        pred = net.predict(x[idx])
        gbm = GpuBeam(net)
        rows = []
        tic = time.time()
        for k, i in enumerate(idx):
            row = {"idx": int(i), "correct": bool(pred[k] == y[i]), "first_fail": int(ff[i]), "broken_at": None,
                   "attack_s": 0.0}
            if row["correct"]:
                assert ff[i] > 0
                for d in args.deltas:
                    if ff[i] > d:                                     # certified: no witness exists
                        continue
                    r = gbm.attack(x[i], int(pred[k]), d, width=args.width_small if d <= args.small else args.width)
                    row["attack_s"] += r["time_s"]
                    if r["found"]:
                        assert int(np.abs(np.asarray(r["witness"]) - x[i]).sum()) <= d
                        row["broken_at"] = d
                        break
            rows.append(row)
        summ = {}
        for d in args.deltas:
            correct = sum(r["correct"] for r in rows)
            broken = sum(r["correct"] and r["broken_at"] is not None and r["broken_at"] <= d for r in rows)
            cert = sum(r["first_fail"] > d for r in rows)
            summ[d] = {"attack_success_of_correct": broken / max(1, correct), "empirical_robust_acc": (correct - broken) / len(rows),
                       "certified_acc": cert / len(rows), "unresolved": (correct - broken - cert) / len(rows)}
        res = {"name": name, "n": len(rows), "width": args.width, "width_small": args.width_small, "small": args.small, "clean_acc": sum(r["correct"] for r in rows) / len(rows),
               "summary": summ, "time_s": time.time() - tic, "rows": rows}
        json.dump(res, open(out, "w"))
        print(f"{name:34s} clean {res['clean_acc'] * 100:5.1f} | " + " | ".join(
            f"D{d}: asr {v['attack_success_of_correct'] * 100:5.1f} emp {v['empirical_robust_acc'] * 100:5.1f} cert {v['certified_acc'] * 100:5.1f}"
            for d, v in summ.items()) + f" | {res['time_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
