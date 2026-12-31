#!/usr/bin/env python3
"""Stronger spike-shift attack (second scaling study): margin-guided greedy search with swaps and restarts.

Threat model: integer shifts of input spike times, clipped to [0, T-1], total |shift| <= Delta (as the verifier).
Networks: non-leaky (beta = 1, no kernel), dense, potential tie rule (potential_rule.PotentialNet).

Objective.  With output potentials V_o(t) on columns t = 0..T-2, the prediction differs from y iff
    J = max_{o != y, t} min( V_o(t) - theta  [dropped at the terminal column],  V_o(t) - V_y(t),
                             min_{t' < t} (theta - V_y(t')) )  >  0
(o crosses at t, beats y's potential there, and y has not crossed before).  J is piecewise constant in the input
because hidden spikes are discrete, and its maximum is usually attained by a constant term (output column 0 is
always 0).  The search uses J_tau: every hidden neuron's "fired by column t" indicator is replaced by
sigmoid((max_{t'<=t} V_h(t') - theta) / tau_h), and min / max by log-sum-exp versions with temperature tau_o.

Search (all rows of a batch in parallel on the GPU; a row = one input with one configuration):
  1. gradient of J_tau with respect to the first-layer potentials -> first-order gain of every single-pixel move
     (pixel, new time), including moves of already-moved pixels (their cost increment can be <= 0: local search);
  2. the best K moves by gain, by gain per unit of extra cost, and (for swaps) among cost-reducing moves are
     evaluated exactly (hard network for success, J_tau for ranking);
  3. the row takes the move with the best J_tau ('abs' rows) or the best improvement per unit cost ('ratio'
     rows); when no move improves, it undoes one earlier move (the least harmful, then tabu) and continues.
  Rows per input (34): eleven temperature pairs x {abs, ratio}, targeted rows (the runner-up classes), randomised
  rows (multiplicative noise on the choice), and rows that search with budget 1.5 Delta + 2; see Attack.configs.
  All rows of an input stop when one of them has a witness within the budget.
  4. for Delta <= 8, inputs that survive get a beam search (width 32, two configurations): the best distinct
     successors of all states of an input are pooled at every step.
  5. every witness is minimised (moves undone or shortened while the hard network still misclassifies) and
     counts only if its final cost is within Delta.  Before that, every single-pixel move is
  enumerated (complete for one moved pixel).
Every witness is re-checked with PotentialNet.predict (float64 with exact rational fallback) and its L1 cost.

    python certscale2_attack.py validate --nets nm_if_T8_h200 ...     against stored complete-verifier verdicts
    python certscale2_attack.py eval --nets ... --n 1000              empirical robust accuracy at Delta 4 8 16 32
    python certscale2_attack.py mindelta --nets nm_if_T8_h200 --n 1000 --dmax 64
Writes results/certscale2/{attackval,attack,mindelta}_<name>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from certscale_bound import load

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "certscale2")
BIG = 1e30


class Attack:
    def __init__(self, net, dev="cuda"):
        assert net.kernel is None and net.beta == 1.0 and hasattr(net, "_decide_pot")
        self.net, self.dev = net, dev
        f = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev, dtype=torch.float64)
        self.W = [f(w) for w in net.W]
        self.W32 = [w.float() for w in self.W]
        self.W0T = self.W[0].t().contiguous()                       # (N, n1)
        self.K0 = f(net.Kl[0])                                      # (T, c0)
        self.K032 = self.K0.float()
        self.cols = list(net.cols)
        self.T, self.theta, self.L = net.T, float(net.theta), net.L
        assert self.cols[-1] == self.T - 1
        self.N, self.n1, self.c0 = net.W[0].shape[1], net.W[0].shape[0], net.cols[0]
        self.tol = 8.0 * max(float(e) for e in net.eps)
        self.tgrid = torch.arange(self.T, device=dev)
        self.beam_cfg = (((0.05, 0.1), False), ((0.5, 0.5), True))
        self.stats = {}
        self.beam_max_delta = 8

    # ---- objective from first-layer potentials V1 (R, n1, c0)
    #      tau None: the hard network, exact max-min (success iff > tol)
    #      tau (R, 2): soft hidden indicators with temperature tau[:, 0]; min and max replaced by smooth
    #      (log-sum-exp) versions with temperature tau[:, 1], so that every (class, column) term keeps a gradient
    #      (the exact max is constant on most of the input space: output column 0 always gives -theta)
    def J(self, V1, y, allow, tau=None, m=None):
        """m: optional precomputed cummax(V1) - theta (shared between the hard and the soft evaluation).
        The soft objective is evaluated in the dtype of V1 / m (float32 in the search), the hard one in float64."""
        V = V1
        for l in range(1, self.L):
            if l > 1 or m is None:
                m = torch.cummax(V, dim=-1).values - self.theta
            F = (m > 0).to(m.dtype) if tau is None else torch.sigmoid(m / tau[:, 0, None, None].to(m.dtype))
            A = torch.cat([torch.zeros_like(F[..., :1]), F], dim=-1)[..., :self.cols[l]]
            V = torch.einsum("rhc,kh->rkc", A, self.W[l] if F.dtype == torch.float64 else self.W32[l])
        R, n_out, c = V.shape
        Vy = V[torch.arange(R, device=V.device), y]                  # (R, c)
        d = self.theta - Vy                                           # > 0 while y has not crossed
        a = V - self.theta
        a = torch.cat([a[..., :-1], torch.full_like(a[..., :1], BIG)], dim=-1)
        b = V - Vy[:, None, :]
        if tau is None:
            pre = torch.cummin(d, dim=-1).values
            pre = torch.cat([torch.full_like(pre[:, :1], BIG), pre[:, :-1]], dim=-1)
            g = torch.minimum(torch.minimum(a, b), pre[:, None, :]).amax(dim=-1)   # (R, n_out)
            g = g.masked_fill(~allow, -BIG)
            return g.amax(dim=-1), g
        to = tau[:, 1, None].to(V.dtype)
        pre = -to * torch.logcumsumexp(-d / to, dim=-1)               # smooth running minimum
        pre = torch.cat([torch.full_like(pre[:, :1], BIG), pre[:, :-1]], dim=-1)
        to = to[:, None]
        g = -to * torch.logsumexp(torch.stack([-a / to, -b / to, (-pre[:, None, :] / to).expand_as(a)], 0), dim=0)
        g = g[..., self.L - 1:]                                       # earlier output columns are identically 0
        g = to[..., 0] * torch.logsumexp(g / to, dim=-1)              # (R, n_out)
        g = g.masked_fill(~allow, -BIG)
        return to[:, 0, 0] * torch.logsumexp(g / to[..., 0], dim=-1), g

    def V1(self, x):
        return torch.einsum("rnc,hn->rhc", self.K0[x], self.W[0])

    # ---- complete enumeration of single-pixel moves; returns the cheapest witness cost per input (or 0)
    def single(self, s0, y, delta, chunk=12000):
        B = s0.shape[0]
        best = np.zeros(B, dtype=np.int64)
        wit = [None] * B
        V1 = self.V1(s0)
        allow = torch.ones(1, self.W[-1].shape[0], dtype=torch.bool, device=self.dev)
        for b in range(B):
            cost = (self.tgrid[None, :] - s0[b][:, None]).abs()                      # (N, T)
            dK = self.K0[None, :, :] - self.K0[s0[b]][:, None, :]                    # (N, T, c0)
            ok = (cost >= 1) & (cost <= delta) & (dK.abs().sum(-1) > 0)
            idx = torch.nonzero(ok.view(-1))[:, 0]
            if len(idx) == 0:
                continue
            idx = idx[torch.argsort(cost.view(-1)[idx], stable=True)]                # cheapest first
            al = allow.clone()
            al[0, y[b]] = False
            for a in range(0, len(idx), chunk):
                ia = idx[a:a + chunk]
                p, sn = ia // self.T, ia % self.T
                Vc = V1[b][None] + self.W0T[p][:, :, None] * dK[p, sn][:, None, :]
                Jh = self.J(Vc, y[b].expand(len(ia)), al.expand(len(ia), -1))[0]
                hit = torch.nonzero(Jh > self.tol)[:, 0]
                if len(hit):
                    h = int(hit[0])
                    x = s0[b].clone()
                    x[p[h]] = sn[h]
                    best[b] = int(cost.view(-1)[ia[h]])
                    wit[b] = x.cpu().numpy()
                    break
        return best, wit

    # ---- batched greedy / local search.  All arguments are per row.
    def search(self, s0, y, budget, tau, ratio, allow, noise, K=32, max_kicks=6, gen=None, group=None, goal=None):
        dev, T, N = self.dev, self.T, self.N
        R = s0.shape[0]
        ar = torch.arange(R, device=dev)
        x = s0.clone()
        spent = torch.zeros(R, dtype=torch.int64, device=dev)
        active = torch.ones(R, dtype=torch.bool, device=dev)
        tabu = torch.zeros(R, N, dtype=torch.bool, device=dev)
        kicks = torch.zeros(R, dtype=torch.int64, device=dev)
        found = torch.zeros(R, dtype=torch.bool, device=dev)
        wit = s0.clone()
        wcost = torch.zeros(R, dtype=torch.int64, device=dev)
        max_steps = int(2 * int(budget.max()) + 4 * max_kicks + 8)
        K0T = self.K0                                                   # (T, c0)
        for step in range(max_steps):
            rows = torch.nonzero(active)[:, 0]
            if len(rows) == 0:
                break
            xr, s0r, yr, taur = x[rows], s0[rows], y[rows], tau[rows]
            V1 = self.V1(xr)
            V1f = V1.float().requires_grad_()
            with torch.enable_grad():
                Jc = self.J(V1f, yr, allow[rows], taur)[0]
                G = torch.autograd.grad(Jc.sum(), V1f)[0]
            Jc = Jc.detach()
            Mb = torch.einsum("rhc,hn->rnc", G, self.W32[0])             # (r, N, c0)
            lin = torch.einsum("rnc,tc->rnt", Mb, self.K032) - (Mb * self.K032[xr]).sum(-1, keepdim=True)
            del Mb, G, V1f
            cinc = (self.tgrid[None, None, :] - s0r[..., None]).abs() - (xr - s0r).abs()[..., None]
            feas = (self.tgrid[None, None, :] != xr[..., None]) & ((spent[rows][:, None, None] + cinc) <= budget[rows][:, None, None])
            feas &= ~tabu[rows][..., None]
            ninf = torch.full((), -BIG, dtype=lin.dtype, device=dev)
            r = len(rows)
            l1 = torch.where(feas, lin, ninf).view(r, -1)
            l2 = torch.where(feas & (lin > 0), lin / cinc.clamp(min=0.25).to(lin.dtype), ninf).view(r, -1)
            l3 = torch.where(feas & (cinc < 0), lin, ninf).view(r, -1)
            k = min(K, l1.shape[1])
            cand = torch.cat([l1.topk(k, dim=1).indices, l2.topk(k, dim=1).indices, l3.topk(max(4, k // 4), dim=1).indices], dim=1)
            del l1, l2, l3, lin
            p, sn = cand // T, cand % T                                   # (r, Kc)
            Kc = cand.shape[1]
            ci = cinc.view(r, -1).gather(1, cand)
            fe = feas.view(r, -1).gather(1, cand)
            del cinc, feas
            dK = K0T[sn] - K0T[xr.gather(1, p)]                          # (r, Kc, c0)
            Jh = torch.empty(r, Kc, dtype=torch.float64, device=dev)
            Js = torch.empty(r, Kc, dtype=torch.float32, device=dev)
            per = max(1, int(0.35e9 / (Kc * self.n1 * self.c0 * 8)))
            for a in range(0, r, per):
                sl = slice(a, a + per)
                n = len(rows[sl])
                m = V1[sl, None] + self.W0T[p[sl]][..., None] * dK[sl][:, :, None, :]   # (n, Kc, n1, c0)
                m = torch.cummax(m.view(n * Kc, self.n1, self.c0), dim=-1).values - self.theta
                yy = yr[sl].repeat_interleave(Kc)
                al = allow[rows[sl]].repeat_interleave(Kc, dim=0)
                Jh[sl] = self.J(None, yy, torch.ones_like(al).scatter_(1, yy[:, None], False), m=m)[0].view(n, Kc)
                Js[sl] = self.J(None, yy, al, taur[sl].repeat_interleave(Kc, dim=0), m=m.float())[0].view(n, Kc)
                del m
            Js = Js.double()
            Jc = Jc.double()
            # success: cheapest successful candidate
            succ = fe & (Jh > self.tol)
            tot = spent[rows][:, None] + ci
            sc = torch.where(succ, tot, torch.full_like(tot, 10 ** 9))
            bc, bi = sc.min(dim=1)
            hit = bc < 10 ** 9
            if hit.any():
                hr = rows[hit]
                w = x[hr].clone()
                w[torch.arange(len(hr), device=dev), p[hit, bi[hit]]] = sn[hit, bi[hit]]
                wit[hr], wcost[hr], found[hr] = w, bc[hit], True
                active[hr] = False
                if group is not None:                                     # a witness within the real budget ends
                    done = hr[bc[hit] <= goal[hr]]                        # every row of that input
                    if len(done):
                        gdone = torch.zeros(int(group.max()) + 1, dtype=torch.bool, device=dev)
                        gdone[group[done]] = True
                        active &= ~gdone[group]
            # move selection
            imp = Js - Jc[:, None]
            nz = noise[rows]
            if gen is not None and bool((nz > 0).any()):
                imp = imp * (1.0 + nz[:, None] * (2 * torch.rand(imp.shape, device=dev, dtype=imp.dtype, generator=gen) - 1))
            good = fe & (Js - Jc[:, None] > 1e-5 * self.theta)
            val = torch.where(ratio[rows][:, None], imp / ci.clamp(min=0.25).to(imp.dtype), imp)
            val = torch.where(good, val, ninf)
            bv, bj = val.max(dim=1)
            ok = (bv > -BIG / 2) & active[rows]
            # kick for stuck rows: best cost-reducing move, the pixel becomes tabu
            kv = torch.where(fe & (ci < 0), Js, ninf)
            kb, kj = kv.max(dim=1)
            stuck = ~ok & active[rows]
            can_kick = stuck & (kb > -BIG / 2) & (kicks[rows] < max_kicks)
            choose = torch.where(ok, bj, kj)
            mv = ok | can_kick
            mr = rows[mv]
            pm, sm = p[mv, choose[mv]], sn[mv, choose[mv]]
            x[mr, pm] = sm
            spent[mr] += ci[mv, choose[mv]]
            kr = rows[can_kick]
            tabu[kr, p[can_kick, kj[can_kick]]] = True
            kicks[kr] += 1
            active[rows[stuck & ~can_kick]] = False
        return found.cpu().numpy(), wit.cpu().numpy(), wcost.cpu().numpy()

    # ---- beam search: W states per input, pooled selection of the best distinct successors
    def beam(self, s0, y, budget, tau, ratio=False, W=32, K=24):
        """s0 (G, N), y (G,), budget (G,) tensors; tau = (tau_hidden, tau_out) in units of theta.
        A state's value is J_tau (ratio=False) or its gain over the clean input per unit of cost spent."""
        dev, T, N = self.dev, self.T, self.N
        G = s0.shape[0]
        x = s0.repeat_interleave(W, dim=0)                              # (G*W, N)
        spent = torch.zeros(G * W, dtype=torch.int64, device=dev)
        valid = torch.zeros(G * W, dtype=torch.bool, device=dev)
        valid[::W] = True                                               # one copy of the clean input per group
        gen = torch.Generator(device=dev)
        gen.manual_seed(12345)
        rnd = torch.randint(-2 ** 62, 2 ** 62, (N, T), device=dev, generator=gen)
        hx = rnd[torch.arange(N, device=dev)[None], x].sum(1)
        alive = torch.ones(G, dtype=torch.bool, device=dev)
        found = torch.zeros(G, dtype=torch.bool, device=dev)
        wit = s0.clone()
        wcost = torch.zeros(G, dtype=torch.int64, device=dev)
        taut = torch.tensor(tau, dtype=torch.float64, device=dev).mul(self.theta)
        allow = torch.ones(G, self.W[-1].shape[0], dtype=torch.bool, device=dev)
        allow[torch.arange(G, device=dev), y] = False
        J0 = self.J(self.V1(s0).float(), y, allow, taut.expand(G, 2))[0].double()
        arW = torch.arange(W, device=dev)
        for step in range(int(budget.max()) + 2):
            ga = torch.nonzero(alive)[:, 0]
            g = len(ga)
            if g == 0:
                break
            rows = (ga[:, None] * W + arW[None]).view(-1)
            r = g * W
            xr, s0r, yr = x[rows], s0[ga].repeat_interleave(W, dim=0), y[ga].repeat_interleave(W)
            alr, taur, bud = allow[ga].repeat_interleave(W, dim=0), taut.expand(r, 2), budget[ga].repeat_interleave(W)
            V1 = self.V1(xr)
            V1f = V1.float().requires_grad_()
            with torch.enable_grad():
                Jc = self.J(V1f, yr, alr, taur)[0]
                Gd = torch.autograd.grad(Jc.sum(), V1f)[0]
            Mb = torch.einsum("rhc,hn->rnc", Gd, self.W32[0])
            lin = torch.einsum("rnc,tc->rnt", Mb, self.K032) - (Mb * self.K032[xr]).sum(-1, keepdim=True)
            del Mb, Gd, V1f, Jc
            cinc = ((self.tgrid[None, None, :] - s0r[..., None]).abs() - (xr - s0r).abs()[..., None]).to(torch.int16)
            feas = (self.tgrid[None, None, :] != xr[..., None]) & ((spent[rows][:, None, None] + cinc) <= bud[:, None, None])
            feas &= valid[rows][:, None, None]
            ninf = torch.full((), -BIG, dtype=lin.dtype, device=dev)
            l1 = torch.where(feas, lin, ninf).view(r, -1)
            l2 = torch.where(feas & (lin > 0), lin / cinc.clamp(min=1).to(lin.dtype), ninf).view(r, -1)
            k = min(K, l1.shape[1])
            cand = torch.cat([l1.topk(k, dim=1).indices, l2.topk(k, dim=1).indices], dim=1)
            del l1, l2, lin
            p, sn = cand // T, cand % T
            Kc = cand.shape[1]
            ci = cinc.view(r, -1).gather(1, cand).long()
            fe = feas.view(r, -1).gather(1, cand)
            del cinc, feas
            xo = xr.gather(1, p)
            dK = self.K0[sn] - self.K0[xo]
            Jh = torch.empty(r, Kc, dtype=torch.float64, device=dev)
            Js = torch.empty(r, Kc, dtype=torch.float32, device=dev)
            per = max(1, int(0.35e9 / (Kc * self.n1 * self.c0 * 8)))
            for a in range(0, r, per):
                sl = slice(a, a + per)
                n = len(rows[sl])
                m = V1[sl, None] + self.W0T[p[sl]][..., None] * dK[sl][:, :, None, :]
                m = torch.cummax(m.view(n * Kc, self.n1, self.c0), dim=-1).values - self.theta
                yy = yr[sl].repeat_interleave(Kc)
                al = alr[sl].repeat_interleave(Kc, dim=0)
                Jh[sl] = self.J(None, yy, al, m=m)[0].view(n, Kc)
                Js[sl] = self.J(None, yy, al, taur[sl].repeat_interleave(Kc, dim=0), m=m.float())[0].view(n, Kc)
                del m
            tot = spent[rows][:, None] + ci
            # success: cheapest successful candidate of the group
            sc = torch.where(fe & (Jh > self.tol), tot, torch.full_like(tot, 10 ** 9)).view(g, W * Kc)
            bc, bi = sc.min(dim=1)
            hit = bc < 10 ** 9
            if hit.any():
                hg = ga[hit]
                pr = rows.view(g, W)[hit, bi[hit] // Kc]
                w = x[pr].clone()
                w[torch.arange(len(hg), device=dev), p.view(g, -1)[hit, bi[hit]]] = sn.view(g, -1)[hit, bi[hit]]
                wit[hg], wcost[hg], found[hg], alive[hg] = w, bc[hit], True, False
            # pooled selection of the W best distinct successors
            val = Js.double()
            if ratio:
                val = (val - J0[ga].repeat_interleave(W)[:, None]) / tot.clamp(min=1).double()
            val = torch.where(fe, val, torch.full_like(val, -BIG)).view(g, W * Kc)
            hc = (hx[rows][:, None] - rnd[p, xo] + rnd[p, sn]).view(g, W * Kc)
            M = min(3 * W, W * Kc)
            vv, idx = val.topk(M, dim=1)
            hv = hc.gather(1, idx)
            dup = (torch.tril(hv[:, :, None] == hv[:, None, :], diagonal=-1)).any(dim=2)
            keep = ~dup & (vv > -BIG / 2)
            sel = torch.argsort((~keep).long(), dim=1, stable=True)[:, :W]
            ok = keep.gather(1, sel)                                     # (g, W)
            ci_flat = idx.gather(1, sel)
            par = ci_flat // Kc                                           # parent slot within the group
            xn = xr.view(g, W, N).gather(1, par[..., None].expand(g, W, N)).clone()
            pp = p.view(g, -1).gather(1, ci_flat)
            xn.scatter_(2, pp[..., None], sn.view(g, -1).gather(1, ci_flat)[..., None])
            x[rows] = xn.view(r, N)
            spent[rows] = tot.view(g, -1).gather(1, ci_flat).view(-1)
            hx[rows] = hv.gather(1, sel).view(-1)
            valid[rows] = ok.view(-1)
            alive[ga[~ok.any(dim=1)]] = False
        return found.cpu().numpy(), wit.cpu().numpy(), wcost.cpu().numpy()

    # ---- rows of one batch of inputs
    def configs(self, strength=1):
        """(tau_hidden / theta, tau_out / theta, ratio rule, target rank or None, noise, over-budget flag).
        Over-budget rows search with budget 1.5 Delta + 2; their witnesses count only if pruning brings the
        cost down to Delta.  Cold temperatures find the few-move witnesses of small budgets (a hidden neuron
        next to its threshold); hot ones (tau_hidden 0.3-1 theta, ratio rule) find most witnesses at Delta >= 16."""
        cold = ((0.01, 0.05), (0.02, 0.1), (0.05, 0.1))
        hot = ((0.1, 0.2), (0.2, 0.3), (0.3, 0.3), (0.5, 0.2), (0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (2.0, 1.0))
        if strength == 0:                                               # reduced set
            return [(th, to, True, None, 0.0, False) for th, to in ((0.05, 0.1), (0.2, 0.3), (0.5, 0.5), (1.0, 0.5))]
        cfg = [(th, to, r, None, 0.0, False) for th, to in cold + hot for r in (False, True)]
        cfg += [(0.5, 0.5, True, 0, 0.0, False), (0.5, 0.5, True, 1, 0.0, False), (0.05, 0.1, True, 0, 0.0, False)]
        cfg += [(0.5, 0.5, True, None, 0.6, False), (1.0, 0.5, True, None, 0.6, False), (0.2, 0.3, True, None, 0.6, False), (0.02, 0.1, True, None, 0.6, False)]
        cfg += [(0.5, 0.5, True, None, 0.0, True), (1.0, 0.5, True, None, 0.0, True), (0.2, 0.3, True, None, 0.0, True),
                (0.05, 0.1, True, None, 0.0, True), (0.3, 0.3, False, None, 0.0, True)]
        for _ in range(strength - 1):
            cfg += [(th, to, r, None, 0.8, ob) for th, to in hot[1:7] for r in (False, True) for ob in (False, True)]
            cfg += [(0.5, 0.5, True, 2, 0.3, False), (1.0, 0.5, True, 0, 0.5, True)]
        return cfg

    def attack(self, s0, y, delta, strength=1, K=32, seed=0, single=True, prune_top=4, beam_w=32):
        """s0 (B, N) numpy, y (B,) numpy predictions (= labels), delta int or (B,) array.
        Returns cost (B,) of the cheapest witness found (0: none) and the witnesses."""
        dev = self.dev
        B = len(s0)
        delta = np.broadcast_to(np.asarray(delta, dtype=np.int64), (B,)).copy()
        st, yt = torch.as_tensor(s0, device=dev), torch.as_tensor(y, device=dev)
        cost = np.zeros(B, dtype=np.int64)
        wit = [None] * B
        with torch.no_grad():
            if single:
                cost, wit = self.single(st, yt, int(delta.max()))
                for b in range(B):
                    if cost[b] > delta[b]:
                        cost[b], wit[b] = 0, None
            todo = np.nonzero(cost == 0)[0]
            if len(todo) == 0:
                return cost, wit
            cfg = self.configs(strength)
            C = len(cfg)
            tt = torch.as_tensor(todo, device=dev)
            n_out = self.W[-1].shape[0]
            # runner-up classes from the per-class objective of the clean input
            allow_all = torch.ones(len(todo), n_out, dtype=torch.bool, device=dev)
            allow_all[torch.arange(len(todo), device=dev), yt[tt]] = False
            g = self.J(self.V1(st[tt]), yt[tt], allow_all, torch.tensor([0.05, 0.1], dtype=torch.float64, device=dev).mul(self.theta).expand(len(todo), 2))[1]
            rank = torch.argsort(g, dim=1, descending=True)                     # (n, n_out) best targets first
            rows_s, rows_y, rows_b, rows_tau, rows_ratio, rows_allow, rows_noise = [], [], [], [], [], [], []
            for (th, to, ratio, tgt, nz, ob) in cfg:
                rows_s.append(st[tt])
                rows_y.append(yt[tt])
                rows_b.append(torch.as_tensor((delta[todo] * 3) // 2 + 2 if ob else delta[todo], device=dev))
                rows_tau.append(torch.tensor([th, to], dtype=torch.float64, device=dev).mul(self.theta).expand(len(todo), 2))
                rows_ratio.append(torch.full((len(todo),), ratio, dtype=torch.bool, device=dev))
                rows_noise.append(torch.full((len(todo),), nz, dtype=torch.float64, device=dev))
                if tgt is None:
                    rows_allow.append(allow_all)
                else:
                    al = torch.zeros_like(allow_all)
                    al[torch.arange(len(todo), device=dev), rank[:, min(tgt, n_out - 2)]] = True
                    rows_allow.append(al)
            gen = torch.Generator(device=dev)
            gen.manual_seed(seed)
            grp = torch.arange(len(todo), device=dev).repeat(C)
            goal = torch.as_tensor(delta[todo], device=dev).repeat(C)
            f, w, wc = self.search(torch.cat(rows_s), torch.cat(rows_y), torch.cat(rows_b), torch.cat(rows_tau),
                                   torch.cat(rows_ratio), torch.cat(rows_allow), torch.cat(rows_noise), K=K, gen=gen,
                                   group=grp, goal=goal)
        f, w, wc = f.reshape(C, len(todo)), w.reshape(C, len(todo), -1), wc.reshape(C, len(todo))
        for k, b in enumerate(todo):
            best = None
            tried = 0
            for c in np.argsort(np.where(f[:, k], wc[:, k], 10 ** 9), kind="stable"):
                if not f[c, k] or tried >= prune_top:
                    break
                tried += 1
                with torch.no_grad():
                    wp = self.prune(st[b], torch.as_tensor(w[c, k], device=dev), yt[b]).cpu().numpy()
                cst = int(np.abs(wp - s0[b]).sum())
                ok = cst <= delta[b] and self.confirm(s0[b], int(y[b]), wp, int(delta[b]))
                self.stats.setdefault(("row_ok" if ok else "row_fail", cfg[c]), [0])[0] += 1    # diagnostics
                if ok and (best is None or cst < best[0]):
                    best = (cst, wp)
            if best is not None:
                cost[b], wit[b] = best
            for c in range(C):                                              # which rows reach a witness at all
                if f[c, k]:
                    self.stats.setdefault(("row_found", cfg[c]), [0])[0] += 1
        # beam search on the inputs the greedy rows did not break
        left = np.asarray([b for b in todo if cost[b] == 0], dtype=np.int64)
        gb = max(1, int(1.5e9 / (max(1, beam_w) * (self.N * self.T * 22 + self.N * self.c0 * 8 * 2 + self.N * 16))))
        for (tau, ratio) in (self.beam_cfg if (beam_w > 0 and int(delta.max()) <= self.beam_max_delta) else ()):
            left = np.asarray([b for b in left if cost[b] == 0], dtype=np.int64)
            for a in range(0, len(left), gb):
                lb = left[a:a + gb]
                tl = torch.as_tensor(lb, device=dev)
                with torch.no_grad():
                    f, w, wc = self.beam(st[tl], yt[tl], torch.as_tensor(delta[lb], device=dev), tau, ratio, W=beam_w, K=max(8, (3 * K) // 4))
                    for k, b in enumerate(lb):
                        if f[k]:
                            wp = self.prune(st[b], torch.as_tensor(w[k], device=dev), yt[b]).cpu().numpy()
                            cst = int(np.abs(wp - s0[b]).sum())
                            if cst <= delta[b] and self.confirm(s0[b], int(y[b]), wp, int(delta[b])):
                                cost[b], wit[b] = cst, wp
        for b in range(B):                                                   # witnesses of the single-move pass
            if wit[b] is not None and cost[b] and not self.confirm(s0[b], int(y[b]), wit[b], int(delta[b])):
                cost[b], wit[b] = 0, None
        return cost, wit

    def prune(self, s0, w, y):
        """Witness minimisation: undo a moved pixel, or pull it one step back, while the hard network still
        misclassifies; the step with the largest saving first.  s0, w: (N,) tensors.  Returns the reduced witness."""
        w = w.clone()
        al = torch.ones(1, self.W[-1].shape[0], dtype=torch.bool, device=self.dev)
        al[0, y] = False
        while True:
            mv = torch.nonzero(w != s0)[:, 0]
            if len(mv) == 0:
                return w
            cur = w[mv]
            step = cur + torch.sign(s0[mv] - cur)
            p = torch.cat([mv, mv])
            sn = torch.cat([s0[mv], step])
            save = (cur - s0[mv]).abs()
            save = torch.cat([save, torch.ones_like(save)])
            Vc = self.V1(w[None])[0][None] + self.W0T[p][:, :, None] * (self.K0[sn] - self.K0[w[p]])[:, None, :]
            Jh = self.J(Vc, y.expand(len(p)), al.expand(len(p), -1))[0]
            ok = Jh > self.tol
            if not bool(ok.any()):
                return w
            score = torch.where(ok, save.double() + 1e-3 * torch.tanh(Jh / self.theta), torch.full_like(Jh, -1.0))
            j = int(score.argmax())
            w[p[j]] = sn[j]

    def confirm(self, s, y, adv, delta):
        adv = np.asarray(adv)
        if adv.min() < 0 or adv.max() > self.T - 1 or int(np.abs(adv - s).sum()) > delta:
            return False
        return int(self.net.predict(adv)[0]) != y


ARGS_BEAM = 32
FAST_ABOVE = 10 ** 6


def rows_per_batch(att, strength, K, mem=1.5e9):
    C = len(att.configs(strength))
    per_row = att.N * att.T * 4 * 10 + att.N * att.c0 * 8 * 3 + att.N * 10
    return max(1, int(mem / (per_row * C)))


def run_attack(att, x, y, idx, delta, strength, K, seed=0, beam_w=None):
    """Attack inputs idx at budget delta (int or array).  Returns {i: (cost, witness)} for found witnesses.
    Budgets above FAST_ABOVE use the reduced configuration (strength 0, K / 2); the default never does."""
    beam_w = ARGS_BEAM if beam_w is None else beam_w
    delta = np.broadcast_to(np.asarray(delta, dtype=np.int64), (len(idx),))
    big = delta > FAST_ABOVE
    if big.any() and not big.all():
        out = run_attack(att, x, y, [i for i, b in zip(idx, big) if not b], delta[~big], strength, K, seed, beam_w)
        out.update(run_attack(att, x, y, [i for i, b in zip(idx, big) if b], delta[big], strength, K, seed, beam_w))
        return out
    if big.all() and len(idx):
        strength, K, beam_w = 0, max(8, K // 2), 0
    out = {}
    bs = rows_per_batch(att, strength, K)
    for a in range(0, len(idx), bs):
        ib = np.asarray(idx[a:a + bs])
        cost, wit = att.attack(x[ib], y[ib], delta[a:a + bs], strength=strength, K=K, seed=seed + a, beam_w=beam_w)
        for k, i in enumerate(ib):
            if cost[k] > 0:
                out[int(i)] = (int(cost[k]), wit[k])
    return out


# ---------------------------------------------------------------------------------------------- experiments
def validate(name, args):
    """Stored complete-verifier verdicts (results/kernel_<name>.json, potential rule) as ground truth."""
    net, x, y, _ = load(name)
    R = json.load(open(os.path.join(HERE, "results", f"kernel_{name}.json")))
    assert R["config"].get("tie") == "potential"
    att = Attack(net)
    pairs = []                                                       # (idx, delta, verdict)
    for row in R["rows"]:
        for d, v in row["bnb"].items():
            if v["verdict"] in ("not_robust", "robust"):
                pairs.append((row["idx"], int(d), v["verdict"], int(row["pred"])))
    idx_all = sorted({p[0] for p in pairs})
    pred = {i: int(net.predict(x[i])[0]) for i in idx_all}
    assert all(pred[i] == q for i, _, _, q in pairs), "stored prediction differs"
    res = {"name": name, "pairs": [], "strength": args.strength, "K": args.K, "beam": args.beam}
    tic = time.time()
    yp = np.zeros(len(x), dtype=np.int64)
    for i in idx_all:
        yp[i] = pred[i]
    found = {}
    for d in sorted({p[1] for p in pairs}):
        ids = [p[0] for p in pairs if p[1] == d]
        got = run_attack(att, x, yp, ids, d, args.strength, args.K)
        for i in ids:
            found[i, d] = got.get(i, (0, None))[0]
    t_new = time.time() - tic
    old = {}
    t_old = None
    if args.old_beam:
        from certscale_attack import GpuBeam
        gbm = GpuBeam(net)
        tic = time.time()
        for i, d, v, q in pairs:
            if v == "not_robust":
                old[i, d] = bool(gbm.attack(x[i], q, d, width=64 if d <= 8 else 16)["found"])
        t_old = time.time() - tic
    nr = [(i, d) for i, d, v, _ in pairs if v == "not_robust"]
    rb = [(i, d) for i, d, v, _ in pairs if v == "robust"]
    first = {}
    for i, d in nr:
        first[i] = min(first.get(i, 10 ** 9), d)
    res.update(not_robust_pairs=len(nr), found_pairs=sum(found[k] > 0 for k in nr),
               not_robust_inputs=len(first), found_at_minimal_delta=sum(found[i, d] > 0 for i, d in first.items()),
               robust_pairs=len(rb), false_witnesses_on_robust=sum(found[k] > 0 for k in rb),
               old_beam_found_pairs=(sum(old[k] for k in nr) if args.old_beam else None),
               old_beam_found_at_minimal=(sum(old[i, d] for i, d in first.items()) if args.old_beam else None),
               time_new_s=t_new, time_old_s=t_old,
               pairs=[[i, d, v, int(found[i, d]), (bool(old.get((i, d))) if (i, d) in old else None)] for i, d, v, _ in pairs])
    json.dump(res, open(os.path.join(OUT, f"attackval_{name}.json"), "w"))
    print(f"validate {name:32s} not-robust pairs found {res['found_pairs']}/{res['not_robust_pairs']}  at minimal Delta "
          f"{res['found_at_minimal_delta']}/{res['not_robust_inputs']}  false witnesses on robust {res['false_witnesses_on_robust']}/{res['robust_pairs']}"
          f"  old beam {res['old_beam_found_pairs']}/{res['not_robust_pairs']} (minimal {res['old_beam_found_at_minimal']})"
          f"  time new {t_new:.0f}s old {t_old}", flush=True)


def first_fail(name, n):
    for d in ("certscale2", "certscale"):
        p = os.path.join(HERE, "results", d, f"bound_{name}.json")
        if os.path.exists(p):
            B = json.load(open(p))
            assert B["n"] == n
            return np.asarray(B["first_fail"]), B["dmax"]
    raise FileNotFoundError(f"no bound file for {name}")


def evaluate(name, args):
    out = os.path.join(OUT, f"attack_{name}.json")
    if os.path.exists(out) and not args.force:
        return
    net, x, y, _ = load(name)
    ff, dmax = first_fail(name, len(x))
    idx = np.random.default_rng(args.seed).permutation(len(x))[:args.n]
    pred = np.concatenate([net.predict(x[idx[a:a + 500]]) for a in range(0, len(idx), 500)])
    yp = np.zeros(len(x), dtype=np.int64)
    yp[idx] = pred
    correct = pred == y[idx]
    att = Attack(net)
    broken = {}                                                       # idx -> cheapest witness cost
    tic = time.time()
    times = {}
    for d in sorted(args.deltas):
        t0 = time.time()
        assert d <= dmax
        todo = [int(i) for k, i in enumerate(idx) if correct[k] and ff[i] <= d and int(i) not in broken]
        got = run_attack(att, x, yp, todo, d, args.strength, args.K)
        for i, (c, w) in got.items():
            assert c <= d and ff[i] <= c, "witness inside a certified ball"
            broken[i] = c
        times[d] = time.time() - t0
        print(f"  {name} Delta {d}: attacked {len(todo)}, found {len(got)} ({times[d]:.0f}s)", flush=True)
        if args.stats:
            for k_, v_ in sorted(att.stats.items(), key=str):
                print("     ", k_, v_[0])
            att.stats = {}
    rows = [{"idx": int(i), "correct": bool(correct[k]), "first_fail": int(ff[i]), "broken_cost": broken.get(int(i))} for k, i in enumerate(idx)]
    summ = {}
    nc = int(correct.sum())
    for d in sorted(args.deltas):
        b = sum(r["correct"] and r["broken_cost"] is not None and r["broken_cost"] <= d for r in rows)
        cert = sum(r["first_fail"] > d for r in rows)
        summ[d] = {"attack_success_of_correct": b / max(1, nc), "empirical_robust_acc": (nc - b) / len(rows),
                   "certified_acc": cert / len(rows), "unresolved": (nc - b - cert) / len(rows), "attack_time_s": times[d]}
    res = {"name": name, "n": len(rows), "strength": args.strength, "K": args.K, "clean_acc": nc / len(rows), "summary": summ,
           "time_s": time.time() - tic, "rows": rows}
    json.dump(res, open(out, "w"))
    print(f"{name:34s} clean {res['clean_acc'] * 100:5.1f} | " + " | ".join(
        f"D{d}: emp {v['empirical_robust_acc'] * 100:5.1f} cert {v['certified_acc'] * 100:5.1f}" for d, v in summ.items())
        + f" | {res['time_s']:.0f}s", flush=True)


def mindelta(name, args):
    """Smallest budget at which the attack succeeds, per input: ascending budget schedule, then descending
    refinement below the cheapest witness found."""
    out = os.path.join(OUT, f"mindelta_{name}.json")
    if os.path.exists(out) and not args.force:
        return
    net, x, y, _ = load(name)
    try:
        ff, _ = first_fail(name, len(x))
    except FileNotFoundError:
        ff = np.ones(len(x), dtype=np.int64)
    idx = np.random.default_rng(args.seed).permutation(len(x))[:args.n]
    pred = np.concatenate([net.predict(x[idx[a:a + 500]]) for a in range(0, len(idx), 500)])
    yp = np.zeros(len(x), dtype=np.int64)
    yp[idx] = pred
    correct = pred == y[idx]
    att = Attack(net)
    best = {}
    tic = time.time()
    sched = [d for d in (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64) if d <= args.dmax]
    for d in sched:
        todo = [int(i) for k, i in enumerate(idx) if correct[k] and ff[i] <= d and int(i) not in best]
        got = run_attack(att, x, yp, todo, d, args.strength, args.K)
        for i, (c, w) in got.items():
            best[i] = c
        print(f"  budget {d}: attacked {len(todo)}, found {len(got)}, total {len(best)} ({time.time() - tic:.0f}s)", flush=True)
    for rnd in range(64):                                             # refinement: try cost - 1 until it fails
        todo = [i for i, c in best.items() if c > 1 and ff[i] <= c - 1 and not (rnd and i not in improved)]
        if not todo:
            break
        got = run_attack(att, x, yp, todo, np.asarray([best[i] - 1 for i in todo]), args.strength, args.K, seed=1000 + rnd)
        improved = set()
        for i, (c, w) in got.items():
            assert c < best[i]
            best[i] = c
            improved.add(i)
        print(f"  refinement {rnd}: tried {len(todo)}, improved {len(improved)} ({time.time() - tic:.0f}s)", flush=True)
        if not improved:
            break
    costs = np.asarray([best.get(int(i), 0) for k, i in enumerate(idx) if correct[k]])
    nc = int(correct.sum())
    fnd = costs[costs > 0]
    full = np.where(costs > 0, costs, 10 ** 6)                        # not found within dmax: beyond dmax
    q = lambda p: float(np.percentile(full, p, method="inverted_cdf"))
    res = {"name": name, "n": len(idx), "correct": nc, "dmax": args.dmax, "found": int(len(fnd)), "strength": args.strength,
           "quartiles_over_correct": {"q25": q(25), "median": q(50), "q75": q(75), "q90": q(90)},
           "mean_found": float(fnd.mean()) if len(fnd) else None,
           "cdf": {d: float((full <= d).mean()) for d in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64) if d <= args.dmax},
           "time_s": time.time() - tic,
           "rows": [{"idx": int(i), "correct": bool(correct[k]), "first_fail": int(ff[i]), "min_cost": best.get(int(i))} for k, i in enumerate(idx)]}
    json.dump(res, open(out, "w"))
    print(f"mindelta {name}: found {len(fnd)}/{nc} correct inputs within {args.dmax}; quartiles {res['quartiles_over_correct']} "
          f"cdf {res['cdf']} | {res['time_s']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "eval", "mindelta"])
    ap.add_argument("--nets", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--deltas", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--dmax", type=int, default=64)
    ap.add_argument("--strength", type=int, default=1)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--beam", type=int, default=32, help="beam width of the second phase, budgets <= 8 (0: greedy rows only)")
    ap.add_argument("--fast-above", type=int, default=10 ** 6, help="budgets above this use the reduced configuration")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--old-beam", action="store_true")
    ap.add_argument("--stats", action="store_true", help="eval: per-configuration counts")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    global ARGS_BEAM, FAST_ABOVE
    ARGS_BEAM, FAST_ABOVE = args.beam, args.fast_above
    for name in args.nets:
        {"validate": validate, "eval": evaluate, "mindelta": mindelta}[args.mode](name, args)


if __name__ == "__main__":
    main()
