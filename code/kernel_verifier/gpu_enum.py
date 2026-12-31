#!/usr/bin/env python3
"""Horizon-reduced exhaustive enumeration on the GPU for one-hidden-layer single-spike networks (baseline).

Every candidate is the clean input with at most Delta inputs shifted (distinct inputs, total shift <= Delta), drawn
from the live options of ttfs_kernel.Net.options, i.e. exactly the set that Net.verify(use_bound=False, mode='ball')
enumerates.  First-layer potentials are rank-Delta updates of the clean potentials (float32), the output layer is
evaluated from the first-layer spike times, and the search stops at the first witness.  Candidates whose float32
potentials lie within an a-priori rounding bound of the threshold are re-checked on the CPU in float64 and, if still
too close, in exact rational arithmetic (Net.exact_predict); every witness is replayed exactly.

Sets of size 1 and 2 are evaluated in vectorised batches; a set of size k >= 3 is a chain of k - 2 prefix options
(Python loop) followed by a vectorised pair.

    python gpu_enum.py validate                   # verdicts vs the stored runs at Delta = 1, 2
    python gpu_enum.py time [net ...]             # timing protocol, results/gpu_enum.json (only the named nets)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

import ttfs_kernel as tk
from exp_common import RESULTS, load_net_and_inputs, load_result, ran
from kernel_experiment import count_live

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
U32 = 2.0 ** -24


class Timeout(Exception):
    pass


class GpuEnum:
    def __init__(self, net, device="cuda", batch_floats=40e6, pair_block=4e6):
        assert net.L == 2, "one hidden layer only"
        self.net, self.dev = net, device
        self.T, self.theta = net.T, float(net.theta)
        self.c0, self.c1 = net.cols
        self.n1 = net.W[0].shape[0]
        self.W1T = torch.tensor(net.W1T, dtype=torch.float32, device=device)
        self.W2T = torch.tensor(net.W[1].T, dtype=torch.float32, device=device)          # (n1, n_out)
        self.K1 = torch.tensor(net.Kl[1][:self.c1, :self.c1], dtype=torch.float32, device=device)   # (v, t)
        self.eps2 = 4.0 * (self.n1 + 16) * U32 * float(np.abs(net.W[1]).sum(axis=1).max()) + net.eps[1]
        self.batch = max(256, int(batch_floats // (self.n1 * max(self.c0, self.c1))))
        self.pair_block = pair_block
        # float64 copies for the batched re-check of near-threshold candidates (same slack as the CPU path)
        self.W1T64 = torch.tensor(net.W1T, dtype=torch.float64, device=device)
        self.W2T64 = torch.tensor(net.W[1].T, dtype=torch.float64, device=device)
        self.K164 = torch.tensor(net.Kl[1][:self.c1, :self.c1], dtype=torch.float64, device=device)

    # ------------------------------------------------------------------ evaluation of a batch of potentials
    def _eval(self, V, W2T=None, K1=None, eps1=None, eps2=None):
        th = self.theta
        W2T = self.W2T if W2T is None else W2T
        K1 = self.K1 if K1 is None else K1
        eps1 = self.eps1 if eps1 is None else eps1
        eps2 = self.eps2 if eps2 is None else eps2
        cross = V > th
        anyc = cross.any(dim=2)
        first = cross.to(torch.uint8).argmax(dim=2)
        s1 = torch.where(anyc, first + 1, torch.full_like(first, self.T - 1))
        flag = ((V - th).abs() <= eps1).any(dim=2).any(dim=1)
        A = torch.stack([(s1 == v).to(V.dtype) for v in range(self.c1)], dim=1)        # (M, v, n1)
        B = A @ W2T                                                                     # (M, v, n_out)
        V2 = torch.einsum("mvo,vt->mot", B, K1)
        cross2 = V2 > th
        any2 = cross2.any(dim=2)
        f2 = cross2.to(torch.uint8).argmax(dim=2)
        s2 = torch.where(any2, f2 + 1, torch.full_like(f2, self.T - 1))
        flag |= ((V2 - th).abs() <= eps2).any(dim=2).any(dim=1)
        pred = s2.argmin(dim=1)                                                         # first minimum = lowest index
        if hasattr(self.net, "_decide_pot"):            # potential rule: largest V(m - 1) among the tied outputs
            m = s2.min(dim=1).values
            tied = s2 == m[:, None]
            Vm = V2.gather(2, (m - 1).view(-1, 1, 1).expand(-1, V2.shape[1], 1)).squeeze(2)
            Vm = torch.where(tied, Vm, torch.full_like(Vm, -float("inf")))
            top = Vm.topk(2, dim=1).values
            pred = Vm.argmax(dim=1)
            flag |= (tied.sum(dim=1) > 1) & (top[:, 0] - top[:, 1] <= 2.0 * eps2)      # too close: float64, then exact
        elif getattr(self.net, "tie", "index") == "strict":                              # a tie is no prediction
            tie = (s2 == s2.min(dim=1, keepdim=True).values).sum(dim=1) > 1
            pred = torch.where(tie, torch.full_like(pred, -1), pred)
        return pred, flag

    def _check(self, V, sets):
        """V: (M, n1, c0) float32 potentials, sets: list of index tensors (M,) of the options of each candidate."""
        self.cand += V.shape[0]
        pred, flag = self._eval(V)
        bad = (pred != self.y) & ~flag
        nf = int(flag.sum())
        if nf:
            self.flagged += nf
            fi = torch.nonzero(flag).flatten()
            V64 = self.P064[None].expand(len(fi), -1, -1).clone()
            for t in sets:
                o = t[fi]
                V64 += self.W1T64[self.pix_t[o]][:, :, None] * self.dK64[o][:, None, :]
            p64, f64 = self._eval(V64, self.W2T64, self.K164, self.net.eps[0], self.net.eps[1])
            b64 = (p64 != self.y) & ~f64
            if bool(b64.any()):
                j = int(fi[torch.nonzero(b64)[0]])
                o = [int(t[j]) for t in sets]
                if self.net.exact_predict(self._adv(o)) != self.y:
                    return o
                self.replay_fail += 1
            for j in fi[f64].tolist():                  # still too close in float64: exact arithmetic
                self.exact += 1
                o = [int(t[j]) for t in sets]
                if self.net.exact_predict(self._adv(o)) != self.y:
                    return o
        if bool(bad.any()):
            j = int(torch.nonzero(bad)[0])
            o = [int(t[j]) for t in sets]
            if self.net.exact_predict(self._adv(o)) != self.y:
                return o
            self.replay_fail += 1          # float32 decision not confirmed; keep searching
        if time.perf_counter() - self.tic > self.limit:
            raise Timeout
        return None

    def _adv(self, o):
        adv = self.s.copy()
        for k in o:
            adv[self.opts.pix[k]] += self.opts.off[k]
        return adv

    def _cpu_pred(self, o):
        net, opts = self.net, self.opts
        V = self.P0.copy()
        for k in o:
            V += net.W1T[opts.pix[k]][:, None] * opts.dK[k][None, :]
        pred, _, f = net._from_hidden_flag(V[None])
        if f[0]:
            self.exact += 1
            return net.exact_predict(self._adv(o))
        return int(pred[0])

    # ------------------------------------------------------------------ enumeration
    def _singles(self, prefV, pre, start, budget):
        idx = torch.nonzero(self.cost_t[start:] <= budget).flatten() + start
        for a in range(0, len(idx), self.batch):
            ii = idx[a:a + self.batch]
            V = prefV[None] + self.D[ii]
            w = self._check(V, pre + [ii])
            if w is not None:
                return w
        return None

    def verify(self, s, y, delta, limit=100.0):
        net = self.net
        self.tic = time.perf_counter()
        self.s, self.y, self.limit = np.asarray(s), int(y), float(limit)
        self.cand, self.flagged, self.exact, self.replay_fail = 0, 0, 0, 0
        opts = self.opts = net.options(self.s, delta)
        self.P0 = net.W[0] @ net.Kl[0][self.s]
        self.nopt = len(opts.pix)
        self.cost = np.abs(opts.off)
        self.rank = opts.rank
        self.first = opts.first
        self.cost_t = torch.tensor(self.cost, device=self.dev)
        self.rank_t = torch.tensor(self.rank, device=self.dev)
        pix = torch.tensor(opts.pix, device=self.dev)
        dK = torch.tensor(opts.dK, dtype=torch.float32, device=self.dev)
        self.D = self.W1T[pix][:, :, None] * dK[:, None, :] if self.nopt else torch.zeros((0, self.n1, self.c0),
                                                                                              device=self.dev)
        self.pix_t = pix
        self.dK64 = torch.tensor(opts.dK, dtype=torch.float64, device=self.dev)
        self.P064 = torch.tensor(self.P0, dtype=torch.float64, device=self.dev)
        dmax = float(self.D.abs().max()) if self.nopt else 0.0
        self.eps1 = 8.0 * (delta + 3) * U32 * (float(np.abs(self.P0).max()) + delta * dmax) + net.eps[0]
        P0t = torch.tensor(self.P0, dtype=torch.float32, device=self.dev)
        self._pl = {}
        verdict, wit = "robust", None
        try:
            # (the clean input is classified correctly with a unique earliest spike by the selection rule)
            wit = self._singles(P0t, [], 0, delta)
            if wit is None:
                # pairs and longer chains need the per-pair index tensors to be expanded to the batch size
                wit = self._chain_top(P0t, delta)
            if wit is not None:
                verdict = "not_robust"
        except Timeout:
            verdict = "timeout"
        torch.cuda.synchronize()
        el = time.perf_counter() - self.tic
        out = {"verdict": verdict, "time_s": el, "candidates": int(self.cand), "flagged": int(self.flagged),
               "exact_checks": int(self.exact), "replay_fail": int(self.replay_fail), "options": int(self.nopt)}
        if wit is not None:
            out["witness"] = [[int(opts.pix[k]), int(opts.off[k])] for k in wit]
        return out

    def _chain_top(self, P0t, delta):
        # wrap _chain so that prefix indices are broadcast to batch tensors inside _check
        return self._chain_b(P0t, [], 0, delta)

    def _chain_b(self, prefV, pre, start, budget, do_pairs=True):
        """Sets = prefix + >= 2 options after `start`: pairs (top level only), triples in bulk, and longer sets by
        recursing on the first option (whose children then contribute their triples)."""
        if do_pairs:
            w = self._pairs_b(prefV, pre, start, budget)
            if w is not None:
                return w
        if budget >= 3:
            w = self._triples_bulk(prefV, pre, start, budget)
            if w is not None:
                return w
        if budget < 4:
            return None
        for a in range(start, self.nopt):
            ca = int(self.cost[a])
            if ca > budget - 3:
                continue
            r1 = int(self.rank[a]) + 1
            nxt = int(self.first[r1]) if r1 < len(self.first) else self.nopt
            if nxt >= self.nopt:
                continue
            w = self._chain_b(prefV + self.D[a], pre + [a], nxt, budget - ca, do_pairs=False)
            if w is not None:
                return w
        return None

    def _pairlist(self, r, cap=4e7):
        """All option pairs (b, c), rank_b < rank_c, cost_b + cost_c <= r, sorted by b; None if more than cap."""
        if r in self._pl:
            return self._pl[r]
        n = self.nopt
        bs, cs, tot = [], [], 0
        bb = max(1, int(self.pair_block // max(1, n)))
        for b0 in range(0, n, bb):
            b1 = min(n, b0 + bb)
            r1 = int(self.rank[b0]) + 1
            c0 = int(self.first[r1]) if r1 < len(self.first) else n
            if c0 >= n:
                break
            m = (self.rank_t[c0:][None, :] > self.rank_t[b0:b1][:, None]) & \
                ((self.cost_t[b0:b1][:, None] + self.cost_t[c0:][None, :]) <= r)
            bi, ci = torch.nonzero(m, as_tuple=True)
            tot += len(bi)
            if tot > cap:
                self._pl[r] = None
                return None
            bs.append(bi + b0); cs.append(ci + c0)
        Pb = torch.cat(bs) if bs else torch.zeros(0, dtype=torch.long, device=self.dev)
        Pc = torch.cat(cs) if cs else torch.zeros(0, dtype=torch.long, device=self.dev)
        self._pl[r] = (Pb, Pc, self.rank_t[Pb].contiguous())
        return self._pl[r]

    def _triples_bulk(self, prefV, pre, start, budget):
        idx = torch.arange(start, self.nopt, device=self.dev)
        for c in range(1, budget - 1):
            r = budget - c
            a_idx = idx[self.cost_t[start:] == c]
            if len(a_idx) == 0:
                continue
            pl = self._pairlist(r)
            if pl is None:                                  # too many pairs to hold: loop over the first option
                for a in a_idx.tolist():
                    r1 = int(self.rank[a]) + 1
                    nxt = int(self.first[r1]) if r1 < len(self.first) else self.nopt
                    if nxt < self.nopt:
                        w = self._pairs_b(prefV + self.D[a], pre + [a], nxt, r)
                        if w is not None:
                            return w
                continue
            Pb, Pc, rPb = pl
            sa = torch.searchsorted(rPb, self.rank_t[a_idx], right=True)
            cnt = len(Pb) - sa
            cum = torch.cumsum(cnt, 0)
            total = int(cum[-1]) if len(cum) else 0
            for g0 in range(0, total, self.batch):
                off = torch.arange(g0, min(total, g0 + self.batch), device=self.dev)
                ai = torch.searchsorted(cum, off, right=True)
                pi = sa[ai] + off - (cum[ai] - cnt[ai])
                x, y_, z = a_idx[ai], Pb[pi], Pc[pi]
                V = prefV[None] + self.D[x] + self.D[y_] + self.D[z]
                pre_t = [torch.full_like(x, p) for p in pre]
                w = self._check(V, pre_t + [x, y_, z])
                if w is not None:
                    return w
        return None

    def _pairs_b(self, prefV, pre, start, budget):
        n = self.nopt
        if start >= n or budget < 2:
            return None
        nc_all = n - start
        bb = max(1, int(self.pair_block // max(1, nc_all)))
        for b0 in range(start, n, bb):
            b1 = min(n, b0 + bb)
            r1 = int(self.rank[b0]) + 1
            c0 = int(self.first[r1]) if r1 < len(self.first) else n
            if c0 >= n:
                break
            rb, cb = self.rank_t[b0:b1], self.cost_t[b0:b1]
            rc, cc = self.rank_t[c0:], self.cost_t[c0:]
            m = (rc[None, :] > rb[:, None]) & ((cb[:, None] + cc[None, :]) <= budget)
            bi, ci = torch.nonzero(m, as_tuple=True)
            bi, ci = bi + b0, ci + c0
            for a in range(0, len(bi), self.batch):
                x, z = bi[a:a + self.batch], ci[a:a + self.batch]
                V = prefV[None] + self.D[x] + self.D[z]
                pre_t = [torch.full_like(x, p) for p in pre]
                w = self._check(V, pre_t + [x, z])
                if w is not None:
                    return w
        return None


def stored_bnb(r, d):
    v = r["bnb"].get(str(d))
    return v


def validate(keys=("legacy_h200", "if_T8_h500", "nm_if_T8_h200")):
    res = {}
    for key in keys:
        R = load_result(key)
        net, x = load_net_and_inputs(R["config"])
        g = GpuEnum(net)
        mism, live_mism, n = 0, 0, 0
        rows = []
        for r in R["rows"]:
            s, y = x[r["idx"]], int(r["pred"])
            for d in (1, 2):
                st = r["bnb"][str(d)]
                if st.get("inherited"):
                    continue
                o = g.verify(s, y, d, limit=300.0)
                n += 1
                if o["verdict"] != st["verdict"]:
                    mism += 1
                    print("MISMATCH", key, r["idx"], d, o["verdict"], st["verdict"], flush=True)
                live = count_live(net.options(s, d), d) - 1
                if o["verdict"] == "robust" and o["candidates"] != live:
                    live_mism += 1
                    print("COUNT MISMATCH", key, r["idx"], d, o["candidates"], live, flush=True)
                rows.append({"idx": r["idx"], "delta": d, **{k: o[k] for k in ("verdict", "time_s", "candidates",
                                                                              "flagged", "exact_checks", "replay_fail")}})
        res[key] = {"instances": n, "verdict_mismatches": mism, "count_mismatches_on_robust": live_mism, "rows": rows}
        print(key, "instances", n, "mismatches", mism, "count mismatches", live_mism, flush=True)
    os.makedirs(os.path.join(RESULTS, "gpu_enum"), exist_ok=True)
    json.dump(res, open(os.path.join(RESULTS, "gpu_enum", "validate.json"), "w"), indent=1)


def timing(only=None):
    plan = [("legacy_h200", [3, 4], 20), ("if_T5_h500", [3, 4], 20), ("if_T8_h500", [3, 4], 20),
            ("nm_if_T8_h200", [3, 4], 20), ("nm_if_T8_h500", [3, 4], 20),
            ("dvsg_W125K8C10_h1000", [2, 3], 10)]
    out = {"note": "GPU RTX 4090 shared with another 100%-utilisation job (a trivial add+compare kernel ran at "
                   "about 100 GB/s), so times are upper bounds of the unshared time; float32 with float64 and exact "
                   "re-checks of near-threshold candidates; limit 100 s per instance; a not-robust verdict at a smaller "
                   "budget is inherited, a timeout skips the larger budget; BnB times are the stored single-thread "
                   "CPU runs (shared machine)", "nets": {}}
    path = os.path.join(RESULTS, "gpu_enum.json")
    if only:                                            # re-time some networks, keep the others of the stored file
        out["nets"] = json.load(open(path))["nets"]
        plan = [p for p in plan if p[0] in only]
    for key, deltas, nin in plan:
        R = load_result(key)
        net, x = load_net_and_inputs(R["config"])
        g = GpuEnum(net)
        rows = []
        for r in R["rows"][:nin]:
            s, y = x[r["idx"]], int(r["pred"])
            row = {"idx": r["idx"]}
            state = None
            for d in deltas:
                st = r["bnb"].get(str(d))
                live = count_live(net.options(s, d), d) - 1
                if state == "not_robust" or (st is not None and st.get("inherited")):
                    row[d] = {"verdict": "not_robust", "inherited": True, "live": live,
                              "bnb": None if st is None else st}
                    state = "not_robust"
                    continue
                if state == "timeout":
                    row[d] = {"verdict": "skipped", "live": live}
                    continue
                o = g.verify(s, y, d, limit=100.0)
                o["live"] = live
                o["bnb_verdict"] = None if st is None else st["verdict"]
                o["bnb_time_s"] = None if st is None else st["time_s"]
                o["bnb_candidates"] = None if st is None else st.get("candidates")
                if st is not None and ran(st) and o["verdict"] in ("robust", "not_robust") and o["verdict"] != st["verdict"]:
                    print("MISMATCH", key, r["idx"], d, o["verdict"], st["verdict"], flush=True)
                    o["MISMATCH"] = True
                if o["verdict"] == "robust" and o["candidates"] != live:
                    print("COUNT MISMATCH", key, r["idx"], d, o["candidates"], live, flush=True)
                    o["COUNT_MISMATCH"] = True
                row[d] = o
                state = o["verdict"] if o["verdict"] in ("not_robust", "timeout") else None
                print(key, r["idx"], d, o["verdict"], f"{o['time_s']:.2f}s", o["candidates"], "live", live,
                      "bnb", o["bnb_verdict"], o["bnb_time_s"], flush=True)
            rows.append(row)
        summ = {}
        for d in deltas:
            ran_g = [rw[d] for rw in rows if d in rw and "time_s" in rw[d] and not rw[d].get("inherited")]
            dec = [q for q in ran_g if q["verdict"] in ("robust", "not_robust")]
            thr = [q["candidates"] / q["time_s"] for q in ran_g if q["time_s"] > 0.5]
            both = [q for q in dec if q.get("bnb_verdict") in ("robust", "not_robust")]
            summ[d] = {"ran": len(ran_g), "decided": len(dec), "timeouts": sum(q["verdict"] == "timeout" for q in ran_g),
                       "mean_time_decided": float(np.mean([q["time_s"] for q in dec])) if dec else None,
                       "throughput_cand_per_s_median": float(np.median(thr)) if thr else None,
                       "common_decided": len(both),
                       "gpu_mean_common": float(np.mean([q["time_s"] for q in both])) if both else None,
                       "bnb_mean_common": float(np.mean([q["bnb_time_s"] for q in both])) if both else None,
                       "live_median": float(np.median([q["live"] for q in ran_g])) if ran_g else None}
        out["nets"][key] = {"summary": summ, "rows": rows}
        json.dump(out, open(path, "w"), indent=1, default=str)
        print(key, json.dumps(summ), flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_MEM_FRACTION", 0.085)))
    if sys.argv[1] == "validate":
        validate()
    elif sys.argv[1] == "time":
        timing(sys.argv[2:] or None)
