#!/usr/bin/env python3
"""Train single-spike (TTFS) networks from scratch with surrogate gradients.

The forward pass is the neuron model of ttfs_kernel.py, simulated step by step:
    u(t) = beta * u(t-1) + arriving spikes(t) @ W^T,   first crossing u(t) > theta,
    one spike per neuron, the spike arrives at the next layer one step later.
beta = 1 is the non-leaky integrate-and-fire neuron of the paper; beta < 1 adds
a leak (there is no reset because a neuron fires once).  --syn a > 0 adds an
exponentially decaying synaptic current, I(t) = a*I(t-1) + arriving(t) @ W^T,
u(t) = beta*u(t-1) + I(t) (current-based LIF); the exported network then carries
the kernel kappa(u) = sum_{j<=u} a**j beta**(u-j).

Training follows the recipe of ETTFS (Che et al., 2024) in three respects:
backpropagation through time with an arctan surrogate for the threshold, a
one-spike constraint enforced by an accumulated mask, and a temporal
weighting decoder (an output spike at an earlier step scores higher) followed
by a classification loss.  It differs in that it keeps the conventions of the
verified model: strict threshold, unit synaptic delay, no bias, and the
earliest-spike decision rule with lowest-index tie-breaking.

A checkpoint is selected on a validation split of the training set; the test
split is evaluated once, with the float64 NumPy reference simulator.

    python train_surrogate_ttfs.py --dataset mnist --hidden 200 --T 5 --beta 1.0 --out models_new/if_T5_h200
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

import ttfs_kernel as tk


class ATan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        a = ctx.alpha
        return grad * (a / 2) / (1 + (math.pi / 2 * a * x) ** 2), None


def kernel_values(T, beta, syn=0.0):
    """kappa(0..T-1) of the neuron model: beta**u for delta synapses, the current-based LIF kernel for syn > 0."""
    if syn == 0.0:
        return float(beta) ** np.arange(T, dtype=np.float64)
    return np.array([sum(syn ** j * beta ** (k - j) for j in range(k + 1)) for k in range(T)], dtype=np.float64)


def forward(s, weights, T, beta, theta, alpha, mask="product", drop=None, conv=None, syn=0.0, arriving=None):
    """s: (B, N) integer spike times. Returns the list of output first-crossing indicators z[t], t = 0..T-2.

    mask='product': z[t] = H(u[t] - theta) * (1 - fired before t)        (accumulated one-spike mask)
    mask='cummax' : z[t] = F[t] - F[t-1],  F[t] = H(max_{t' <= t} u[t'] - theta)   (same forward values)
    drop: optional list of dropout probabilities for the spikes arriving at each layer (training only);
          a dropped neuron loses its single spike, the others are not rescaled.
    conv: (C_in, H, W, stride, padding) if weights[0] is a convolution kernel (C_out, C_in, k, k).
    arriving: optional list of the T-1 input arrival indicators (B, N) (default: one-hot of s), e.g. a tensor
          that requires grad for the input-side gradient of greedy_attack."""
    Tm = T - 1
    B = s.shape[0]

    def lin(li, w, a):
        if li == 0 and conv is not None:
            ci, h, wd, st, pd = conv
            return torch.nn.functional.conv2d(a.view(a.shape[0], ci, h, wd), w, stride=st, padding=pd).flatten(1)
        return a @ w.t()
    arriving = [(s == t).to(weights[0].dtype) for t in range(Tm)] if arriving is None else list(arriving)
    out = None
    for li, w in enumerate(weights):
        if drop is not None and drop[li] > 0:
            keep = (torch.rand(B, arriving[0].shape[1], device=w.device) >= drop[li]).to(w.dtype)
            arriving = [a * keep for a in arriving]
        n_out_l = lin(li, w, arriving[0][:1]).shape[1]
        u = torch.zeros(B, n_out_l, device=w.device, dtype=w.dtype)
        cur = torch.zeros_like(u)
        fired = torch.zeros_like(u)
        best = None
        out = []
        for t in range(Tm):
            if syn == 0.0:
                u = beta * u + lin(li, w, arriving[t])
            else:
                cur = syn * cur + lin(li, w, arriving[t])
                u = beta * u + cur
            if mask == "product":
                z = ATan.apply(u - theta, alpha) * (1 - fired)   # first crossing only
                fired = fired + z
            else:
                best = u if best is None else torch.maximum(best, u)
                f = ATan.apply(best - theta, alpha)
                z = f - fired
                fired = f
            out.append(z)
        arriving = [torch.zeros_like(out[0])] + out[:-1]          # unit synaptic delay
    return out


def spike_times(z, T):
    """Hard output spike times (B, n_out): crossing step + 1, or T-1 when silent."""
    zs = torch.stack(z, dim=1)                                    # (B, T-1, n)
    steps = torch.arange(1, T, device=zs.device, dtype=zs.dtype)[None, :, None]
    return (zs * steps).sum(1) + (1 - zs.sum(1)) * (T - 1)


def predict(z, T):
    t = spike_times(z, T)
    n = t.shape[1]
    idx = torch.arange(n, device=t.device, dtype=t.dtype)[None]
    return (t * n + idx).argmin(dim=1)                            # earliest spike, lowest index on ties


def stability_tables(T, beta, delta, c0, dev, syn=0.0):
    """Kernel tables for the stability penalty.  Kl[s, t] = kappa(t - s) on the first c0 columns;
    up[s, t] / dn[s, t] = largest increase / decrease of kappa(t - s) when the spike at s moves by
    1 <= |d| <= delta within [0, T-1]."""
    s = np.arange(T)[:, None]
    t = np.arange(c0)[None, :]
    kv = kernel_values(T, beta, syn)
    kap = lambda u: np.where(u >= 0, kv[np.clip(u, 0, T - 1)], 0.0)
    base = kap(t - s)
    up, dn = np.zeros((T, c0)), np.zeros((T, c0))
    for d in range(-delta, delta + 1):
        if d == 0:
            continue
        ok = ((s + d >= 0) & (s + d <= T - 1)).astype(float)
        ch = (kap(t - s - d) - base) * ok
        up, dn = np.maximum(up, ch), np.maximum(dn, -ch)
    f = lambda a: torch.as_tensor(a, device=dev, dtype=torch.float32)
    return f(base), f(up), f(dn)


def cost_tables(T, delta, c0, dev):
    """Cost of the cheapest single-pixel move that changes column t of a pixel firing at s (beta = 1, delta
    synapses), for the knapsack bound of certified training:
        CE[s, t] = s - t      move earlier so that the spike reaches column t   (needs 1 <= s - t <= delta),
        CL[s, t] = t - s + 1  move later past column t                          (needs 1 <= t - s + 1 <= delta, t + 1 <= T - 1),
    0 where no such move exists.  These are the costs of ttfs_kernel.Net.options / _costs in 'ball' mode:
    CE[s, t] > 0 iff stability_tables' up[s, t] > 0 and CL[s, t] > 0 iff dn[s, t] > 0."""
    s = np.arange(T)[:, None]
    t = np.arange(c0)[None, :]
    ce = s - t
    cl = t - s + 1
    ce = np.where((ce >= 1) & (ce <= delta), ce, 0)
    cl = np.where((cl >= 1) & (cl <= delta) & (t + 1 <= T - 1), cl, 0)
    f = lambda a: torch.as_tensor(a, device=dev, dtype=torch.long)
    return f(ce), f(cl)


def budget_partitions(delta):
    """Count vectors (n_1, ..., n_delta) with sum_c c * n_c = delta: every way of spending the whole budget on
    items of integer cost 1..delta (sets that spend less are dominated because all gains are >= 0)."""
    out = []

    def rec(c, rem, cur):
        if c > delta:
            if rem == 0:
                out.append(tuple(cur))
            return
        for n in range(rem // c + 1):
            rec(c + 1, rem - c * n, cur + [n])
    rec(1, delta, [])
    return out


def knapsack_sum(gains, delta, parts):
    """Exact 0/1 knapsack with nonnegative gains and integer costs 1..delta on the last axis.
    gains[c-1]: (..., P) gain of every item of cost c (0 where the item has another cost or does not exist).
    Returns (...,): the largest total gain of a set of items with total cost <= delta, as the max over the ways
    of spending the budget (budget_partitions) of the sum of the top-n_c gains of every cost class; differentiable
    like the top-k of the uncoupled bound."""
    cums = []
    for c, g in enumerate(gains, 1):
        kmax = delta // c
        top = torch.topk(g, min(kmax, g.shape[-1]), dim=-1).values            # sorted descending
        cum = torch.cat([torch.zeros_like(top[..., :1]), top.cumsum(-1)], -1)  # sum of top-n, n = 0..k
        if cum.shape[-1] < kmax + 1:                                          # fewer items than the budget allows
            cum = torch.cat([cum, cum[..., -1:].expand(*cum.shape[:-1], kmax + 1 - cum.shape[-1])], -1)
        cums.append(cum)
    best = None
    for ns in parts:
        tot = cums[0][..., ns[0]]
        for c in range(1, delta):
            if ns[c]:
                tot = tot + cums[c][..., ns[c]]
        best = tot if best is None else torch.maximum(best, tot)
    return best


def knapsack_first_bounds(s, w, tabs, ctabs, delta, conv=None):
    """First-layer part of bound_forward with the exact budget-coupled (knapsack) bound of the verifier
    (beta = 1): for every neuron and column, the largest increase (up) / decrease (dn) of the potential over
    all inputs within the shared L1 shift budget delta, where a pixel of weight w > 0 raises the potential of
    column t by w at the cost CE[s, t] (earlier) and a pixel of weight w < 0 by |w| at the cost CL[s, t]
    (later), and symmetrically for the decrease.  This equals ttfs_kernel.Net._tables(..., ball=True) on the
    live columns and is <= the uncoupled top-delta bound everywhere.  Dense W1 (H, N) or, with conv =
    (C_in, H, W, stride, padding), a kernel (C_out, C_in, K, K) evaluated on receptive-field patches as in
    conv_first_bounds.  Returns V, up, dn, each (B, n1, T-1)."""
    Kl = tabs[0]
    CE, CL = ctabs
    parts = budget_partitions(delta)
    B, c = s.shape[0], Kl.shape[1]
    cls = range(1, delta + 1)
    if conv is None:
        V = torch.einsum("bnc,hn->bhc", Kl[s], w)
        Wp, Wn = w.clamp(min=0)[None], (-w).clamp(min=0)[None]              # (1, H, N)
        E = [(CE[s] == k).to(w.dtype) for k in cls]                           # (B, N, c)
        Lt = [(CL[s] == k).to(w.dtype) for k in cls]
        ups, dns = [], []
        for t in range(c):
            e = [x[:, None, :, t] for x in E]                                 # (B, 1, N)
            l = [x[:, None, :, t] for x in Lt]
            ups.append(knapsack_sum([Wp * e[k] + Wn * l[k] for k in range(delta)], delta, parts))
            dns.append(knapsack_sum([Wp * l[k] + Wn * e[k] for k in range(delta)], delta, parts))
        return V, torch.stack(ups, -1), torch.stack(dns, -1)
    ci, h, wd, st, pd = conv
    co, k = w.shape[0], w.shape[-1]
    F = torch.nn.functional
    img = lambda X: X.permute(0, 2, 1).reshape(B * c, ci, h, wd)
    V = F.conv2d(img(Kl[s]), w, stride=st, padding=pd).reshape(B, c, -1).transpose(1, 2)
    unf = lambda X: F.unfold(img(X), k, padding=pd, stride=st).view(B, c, ci * k * k, -1)   # (B, c, P, L)
    E = [unf((CE[s] == q).to(w.dtype)) for q in cls]
    Lt = [unf((CL[s] == q).to(w.dtype)) for q in cls]
    w2 = w.reshape(co, -1)
    Wp, Wn = w2.clamp(min=0)[None, :, None, :], (-w2).clamp(min=0)[None, :, None, :]       # (1, C_out, 1, P)
    ups, dns = [], []
    for t in range(c):
        e = [x[:, t].transpose(1, 2)[:, None] for x in E]                     # (B, 1, L, P)
        l = [x[:, t].transpose(1, 2)[:, None] for x in Lt]
        ups.append(knapsack_sum([Wp * e[q] + Wn * l[q] for q in range(delta)], delta, parts).reshape(B, -1))
        dns.append(knapsack_sum([Wp * l[q] + Wn * e[q] for q in range(delta)], delta, parts).reshape(B, -1))
    return V, torch.stack(ups, -1), torch.stack(dns, -1)


def stability_penalty(s, W1, tabs, theta, delta, margin):
    """Hinge penalty on first-layer neurons whose spike time a budget-delta shift could change, using the
    sound per-neuron bound "sum of the delta largest single-pixel changes" (>= the exact knapsack value).
    s: (B, N) spike times, W1: (H, N) dense first-layer weights.  Returns (penalty, unstable fraction)."""
    Kl, KU, KD = tabs
    c0 = Kl.shape[1]
    V = torch.einsum("bnc,hn->bhc", Kl[s], W1)                       # (B, H, c0)
    cross = V > theta
    any_c = cross.any(-1)
    t0 = torch.where(any_c, cross.float().argmax(-1), torch.full_like(any_c, c0, dtype=torch.long))
    cols = torch.arange(c0, device=s.device)[None, None]
    before = cols < t0[..., None]
    at = cols == t0[..., None]
    Wp, Wn = W1.clamp(min=0), (-W1).clamp(min=0)
    A, Bt = KU[s], KD[s]                                              # (B, N, c0)
    pen = V.new_zeros(())
    unstable = torch.zeros_like(any_c)
    for t in range(c0):
        a, b = A[:, None, :, t], Bt[:, None, :, t]
        vup = Wp[None] * a + Wn[None] * b                             # (B, H, N) largest increase per pixel
        vdn = Wp[None] * b + Wn[None] * a                             # largest decrease per pixel
        up = torch.topk(vup, delta, dim=-1).values.sum(-1)
        dn = torch.topk(vdn, delta, dim=-1).values.sum(-1)
        e = (V[..., t] + up - theta) * before[..., t]
        l = (theta - V[..., t] + dn) * at[..., t]
        # the margin applies only on the columns that carry a hinge (masked columns contribute nothing)
        pen = pen + (torch.relu(e + margin) * before[..., t] + torch.relu(l + margin) * at[..., t]).sum() / (s.shape[0] * W1.shape[0])
        unstable |= ((e > 0) & before[..., t]) | ((l >= 0) & at[..., t])
    return pen, unstable.float().mean()


def conv_first_bounds(s, w, tabs, delta, conv):
    """First-layer part of bound_forward for a convolutional first layer (kernel w: (C_out, C_in, K, K), no bias),
    without forming the dense matrix.  It computes the same quantity as the dense path: the nominal potential V
    and the sum of the delta largest single-input increases (up) and decreases (dn) per first-layer neuron and
    time step.  A neuron only sees the C_in x K x K patch of its receptive field (the other inputs have weight
    0, positions in the zero padding are no inputs), and all changes are >= 0, so the top-delta over the patch
    (unfold) equals the top-delta over all inputs.  conv = (C_in, H, W, stride, padding).
    Returns V, up, dn, each (B, C_out*H1*W1, T-1), neurons in the order of conv2d(...).flatten(1), which is the
    row order of the exported dense matrix."""
    Kl, KU, KD = tabs                                                    # (T, c)
    ci, h, wd, st, pd = conv
    co, k = w.shape[0], w.shape[-1]
    B, c = s.shape[0], Kl.shape[1]
    F = torch.nn.functional
    img = lambda X: X.permute(0, 2, 1).reshape(B * c, ci, h, wd)        # (B, N, c) -> (B*c, C_in, H, W)
    V = F.conv2d(img(Kl[s]), w, stride=st, padding=pd).reshape(B, c, -1).transpose(1, 2)   # (B, n1, c)
    unf = lambda X: F.unfold(img(X), k, padding=pd, stride=st).view(B, c, ci * k * k, -1)  # (B, c, P, L)
    A, Bt = unf(KU[s]), unf(KD[s])                                       # zero padding -> zero change
    w2 = w.reshape(co, -1)                                               # (C_out, P), same (C_in, K, K) order as unfold
    Wp, Wn = w2.clamp(min=0)[None, :, None, :], (-w2).clamp(min=0)[None, :, None, :]   # (1, C_out, 1, P)
    ups, dns = [], []
    for t in range(c):
        a, b = A[:, t].transpose(1, 2)[:, None], Bt[:, t].transpose(1, 2)[:, None]       # (B, 1, L, P)
        ups.append(torch.topk(Wp * a + Wn * b, delta, dim=-1).values.sum(-1).reshape(B, -1))
        dns.append(torch.topk(Wp * b + Wn * a, delta, dim=-1).values.sum(-1).reshape(B, -1))
    return V, torch.stack(ups, -1), torch.stack(dns, -1)


def bound_forward(s, weights, T, theta, alpha, delta, tabs, conv=None, bound="topk", ctabs=None, scale=1.0):
    """Interval bounds on the first-crossing indicators under the shared shift budget (beta = 1, dense layers),
    for IBP-style certified training.  First layer: V +- the sum of the delta largest single-input changes,
    an upper bound on the knapsack value (bound='topk'), or the exact knapsack value itself
    (bound='knapsack', needs ctabs = cost_tables(...), see knapsack_first_bounds); later layers: interval
    propagation of the arrival indicators.
    conv: (C_in, H, W, stride, padding) if weights[0] is a convolution kernel (see conv_first_bounds).
    scale < 1 shrinks the first-layer radius (V +- scale * change): the perturbation-size ramp of IBP training
    (not a sound bound while scale < 1).
    Returns (z_early, z_late), each (B, n_out, T-1): output crossing indicators of the earliest and of the
    latest admissible firing, so that the score of the label is at least the one computed from z_late and the
    score of every other class at most the one computed from z_early."""
    Kl, KU, KD = tabs                                                    # (T, T-1)
    if bound == "knapsack":
        V, up, dn = knapsack_first_bounds(s, weights[0], tabs, ctabs, delta, conv)
        Vmax, Vmin = (V + up, V - dn) if scale == 1.0 else (V + scale * up, V - scale * dn)
    elif conv is not None:
        V, up, dn = conv_first_bounds(s, weights[0], tabs, delta, conv)
        Vmax, Vmin = (V + up, V - dn) if scale == 1.0 else (V + scale * up, V - scale * dn)
    else:
        W1 = weights[0]
        V = torch.einsum("bnc,hn->bhc", Kl[s], W1)
        Wp, Wn = W1.clamp(min=0), (-W1).clamp(min=0)
        A, Bt = KU[s], KD[s]
        ups, dns = [], []
        for t in range(Kl.shape[1]):
            a, b = A[:, None, :, t], Bt[:, None, :, t]
            ups.append(torch.topk(Wp[None] * a + Wn[None] * b, delta, dim=-1).values.sum(-1))
            dns.append(torch.topk(Wp[None] * b + Wn[None] * a, delta, dim=-1).values.sum(-1))
        Vmax, Vmin = V + torch.stack(ups, -1), V - torch.stack(dns, -1)
        if scale != 1.0:
            Vmax, Vmin = V + scale * torch.stack(ups, -1), V - scale * torch.stack(dns, -1)

    def fired(Vx):                                                       # F[t] = H(max_{t' <= t} V(t') - theta)
        return ATan.apply(torch.cummax(Vx, dim=-1).values - theta, alpha)
    Fe, Fl = fired(Vmax), fired(Vmin)                                    # fired by t: earliest >= latest
    for w in weights[1:]:
        pad = lambda F: torch.cat([torch.zeros_like(F[..., :1]), F[..., :-1]], -1)   # unit delay
        Ae, Al = pad(Fe), pad(Fl)
        wp, wn = w.clamp(min=0), w.clamp(max=0)
        Vmax = torch.einsum("bhc,kh->bkc", Ae, wp) + torch.einsum("bhc,kh->bkc", Al, wn)
        Vmin = torch.einsum("bhc,kh->bkc", Al, wp) + torch.einsum("bhc,kh->bkc", Ae, wn)
        Fe, Fl = fired(Vmax), fired(Vmin)
    zero = torch.zeros_like(Fe[..., :1])
    return torch.diff(Fe, dim=-1, prepend=zero), torch.diff(Fl, dim=-1, prepend=zero)


def margins(z, y, dec):
    """Decoder scores (B, n_out) and label margins (B,) = score of the label minus the largest other score."""
    score = (torch.stack(z, dim=1) * dec[None, :, None]).sum(1)
    lab = torch.nn.functional.one_hot(y, score.shape[1]).bool()
    other = torch.where(lab, torch.full_like(score, -float("inf")), score).max(1).values
    return score, score[lab] - other


def greedy_attack(s, weights, y, T, beta, theta, alpha, mask, conv, syn, delta, dec, n_cand=0, steps=None):
    """Cheap batched spike-time attack under the verifier's threat model (integer shifts, times clipped to
    [0, T-1], sum of |shifts| <= delta), for the adversarial term of --cert-mix adv.  Greedy over unit moves:
    at every step the margin of the surrogate forward pass is differentiated with respect to the one-hot
    arrival tensor, the effect of moving pixel p from s to s +- 1 is estimated as grad[s +- 1, p] - grad[s, p]
    (a silent pixel, s = T-1, carries no indicator), and the most harmful move is applied; with n_cand > 0
    the n_cand most harmful moves by this estimate are evaluated exactly and the one with the smallest
    margin is applied (only if it lowers the margin).  `steps` unit moves (default delta), so the total shift
    is at most delta.  Returns the attacked spike times (B, N), no gradient."""
    Tm = T - 1
    B, N = s.shape
    s = s.detach().clone()
    dt = weights[0].dtype
    rows = torch.arange(B, device=s.device)

    def eval_margin(x):
        with torch.no_grad():
            return margins(forward(x, weights, T, beta, theta, alpha, mask, conv=conv, syn=syn), y, dec)[1]
    for _ in range(delta if steps is None else steps):
        arr = torch.stack([(s == t).to(dt) for t in range(Tm)]).requires_grad_()     # (T-1, B, N)
        with torch.enable_grad():
            z = forward(s, weights, T, beta, theta, alpha, mask, conv=conv, syn=syn, arriving=list(arr))
            _, m = margins(z, y, dec)
            g, = torch.autograd.grad(m.sum(), arr)
        g = torch.cat([g, torch.zeros_like(g[:1])]).permute(1, 2, 0)                  # (B, N, T), silent = 0
        cur = g.gather(-1, s[..., None])[..., 0]
        eff_m = g.gather(-1, (s - 1).clamp(min=0)[..., None])[..., 0] - cur
        eff_p = g.gather(-1, (s + 1).clamp(max=T - 1)[..., None])[..., 0] - cur
        inf = torch.full_like(cur, float("inf"))
        eff = torch.stack([torch.where(s == 0, inf, eff_m), torch.where(s == T - 1, inf, eff_p)], -1).view(B, -1)
        if n_cand <= 0:
            best = eff.argmin(1)
            ok = eff[rows, best] < 0
            cand_p, cand_d = best // 2, (best % 2) * 2 - 1
            s = torch.where(ok[:, None], s.scatter(1, cand_p[:, None], (s.gather(1, cand_p[:, None]) + cand_d[:, None]).clamp(0, T - 1)), s)
            continue
        m0 = m.detach()
        top = torch.topk(-eff, min(n_cand, eff.shape[1]), dim=1).indices                 # (B, n_cand)
        best_m, best_s = m0, s
        for j in range(top.shape[1]):
            c = top[:, j]
            p, d = c // 2, (c % 2) * 2 - 1
            valid = torch.isfinite(eff[rows, c])
            sc = s.scatter(1, p[:, None], (s.gather(1, p[:, None]) + d[:, None]).clamp(0, T - 1))
            sc = torch.where(valid[:, None], sc, s)
            mc = eval_margin(sc)
            better = mc < best_m
            best_m, best_s = torch.where(better, mc, best_m), torch.where(better[:, None], sc, best_s)
        s = best_s
    return s


def load_init(path, conv, conv_args, dims, theta, dev):
    """Weights of a trained network (net.npz written by this script, dense layers at the exported threshold)
    as float32 training tensors at threshold theta; a convolutional first layer is recovered from its dense
    matrix by reading the patch of an output position whose receptive field lies inside the image.
    Returns (weights, max abs reconstruction error of the dense first-layer matrix)."""
    z = np.load(os.path.join(path, "net.npz"), allow_pickle=False)
    k = float(z["theta"]) / theta
    W = [z[f"W{i}"] / k for i in range(int(z["n_layers"]))]
    assert [w.shape for w in W] == [(dims[i + 1], dims[i]) for i in range(len(dims) - 1)], \
        f"--init network has layers {[w.shape for w in W]}, expected {[(dims[i + 1], dims[i]) for i in range(len(dims) - 1)]}"
    err = 0.0
    ws = []
    for i, w in enumerate(W):
        if i == 0 and conv is not None:
            ci, h, wd, st, pd = conv
            cc, kk = conv_args[0], conv_args[1]
            h1, w1 = (h + 2 * pd - kk) // st + 1, (wd + 2 * pd - kk) // st + 1
            oy = next(o for o in range(h1) if o * st - pd >= 0 and o * st - pd + kk <= h)
            ox = next(o for o in range(w1) if o * st - pd >= 0 and o * st - pd + kk <= wd)
            c, cin, ky, kx = np.meshgrid(np.arange(cc), np.arange(ci), np.arange(kk), np.arange(kk), indexing="ij")
            rows = (c * h1 + oy) * w1 + ox
            cols = (cin * h + oy * st - pd + ky) * wd + ox * st - pd + kx
            kernel = w[rows, cols]                                               # (C_out, C_in, K, K)
            eye = torch.eye(dims[0], dtype=torch.float64).view(dims[0], ci, h, wd)
            M = torch.nn.functional.conv2d(eye, torch.as_tensor(kernel), stride=st, padding=pd).flatten(1).t().numpy()
            err = float(np.abs(M - w).max())
            ws.append(torch.as_tensor(kernel, device=dev, dtype=torch.float32))
        else:
            ws.append(torch.as_tensor(w, device=dev, dtype=torch.float32))
    return [w.requires_grad_() for w in ws], err


def deep_tables(T, beta, cols, dev, syn=0.0):
    """Per layer l >= 1: kernel on live columns Kl[s, t] and its extrema over spike-time intervals
    KMAX[lo, hi, t], KMIN[lo, hi, t] (as in ttfs_kernel.Net)."""
    s = np.arange(T)[:, None]
    t = np.arange(T - 1)[None, :]
    K = np.where(s <= t, kernel_values(T, beta, syn)[np.maximum(t - s, 0)], 0.0)
    kmax, kmin = np.zeros((T, T, T - 1)), np.zeros((T, T, T - 1))
    for lo in range(T):
        for hi in range(lo, T):
            kmax[lo, hi], kmin[lo, hi] = K[lo:hi + 1].max(0), K[lo:hi + 1].min(0)
    f = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev, dtype=torch.float32)
    return [(f(K[:, :c]), f(kmax[:, :, :c]), f(kmin[:, :, :c])) for c in cols]


def deep_penalty(s, Ws, tabs, dtabs, theta, delta, margin, last):
    """Stability penalty on every hidden layer: the first layer as in stability_penalty, the later layers
    with interval bounds propagated from the spike-time ranges of the layer below (the interval step of
    the verifier, with the per-neuron first-layer bound "sum of the delta largest single-pixel changes").
    Ws: dense weights of all layers; layers 1 .. last-1 (0-based) are penalised after the first.
    Returns (penalty, unstable fraction of the first layer, unstable fraction of the later layers)."""
    Kl, KU, KD = tabs
    c0 = Kl.shape[1]
    W1 = Ws[0]
    V = torch.einsum("bnc,hn->bhc", Kl[s], W1)
    Wp, Wn = W1.clamp(min=0), (-W1).clamp(min=0)
    A, Bt = KU[s], KD[s]
    ups, dns = [], []
    for t in range(c0):
        a, b = A[:, None, :, t], Bt[:, None, :, t]
        ups.append(torch.topk(Wp[None] * a + Wn[None] * b, delta, dim=-1).values.sum(-1))
        dns.append(torch.topk(Wp[None] * b + Wn[None] * a, delta, dim=-1).values.sum(-1))
    up, dn = torch.stack(ups, -1), torch.stack(dns, -1)

    def hinge(V, Vmax, Vmin):
        c = V.shape[-1]
        cross = V > theta
        any_c = cross.any(-1)
        t0 = torch.where(any_c, cross.float().argmax(-1), torch.full_like(any_c, c, dtype=torch.long))
        cols = torch.arange(c, device=V.device)[None, None]
        before, at = cols < t0[..., None], cols == t0[..., None]
        e = (Vmax - theta) * before
        l = (theta - Vmin) * at
        pen = (torch.relu(e + margin) * before + torch.relu(l + margin) * at).sum() / (V.shape[0] * V.shape[1])
        unst = (((e > 0) & before) | ((l >= 0) & at)).any(-1)
        return pen, unst

    def spikes(Vx):
        cross = Vx > theta
        T1 = dtabs[0][0].shape[0] - 1
        return torch.where(cross.any(-1), cross.float().argmax(-1) + 1, torch.full(cross.shape[:-1], T1, device=Vx.device, dtype=torch.long))

    pen, u1 = hinge(V, V + up, V - dn)
    s_nom, lo, hi = spikes(V), spikes((V + up).detach()), spikes((V - dn).detach())
    unst_deep = []
    for l in range(1, last):
        Kc, KMAXc, KMINc = dtabs[l]
        W = Ws[l]
        Vn = torch.einsum("bnc,hn->bhc", Kc[s_nom], W)
        Fmax, Fmin = KMAXc[lo, hi], KMINc[lo, hi]                     # (B, n, c)
        Wpl, Wnl = W.clamp(min=0), W.clamp(max=0)
        Vmax = torch.einsum("bnc,hn->bhc", Fmax, Wpl) + torch.einsum("bnc,hn->bhc", Fmin, Wnl)
        Vmin = torch.einsum("bnc,hn->bhc", Fmin, Wpl) + torch.einsum("bnc,hn->bhc", Fmax, Wnl)
        p, u = hinge(Vn, Vmax, Vmin)
        pen = pen + p
        unst_deep.append(u.float().mean())
        s_nom, lo, hi = spikes(Vn.detach()), spikes(Vmax.detach()), spikes(Vmin.detach())
    ud = torch.stack(unst_deep).mean() if unst_deep else torch.zeros(())
    return pen, u1.float().mean(), ud


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mnist", "fmnist"], default="mnist")
    ap.add_argument("--raw-dir", type=str, default=None)
    ap.add_argument("--npz", type=str, default=None,
                    help="pre-encoded spike times (x_train, y_train, x_test, y_test); overrides --dataset")
    ap.add_argument("--image-shape", type=int, nargs=3, default=None, metavar=("C", "H", "W"),
                    help="layout of the flattened input, needed for --shift (default 1 28 28)")
    ap.add_argument("--hidden", type=int, nargs="*", default=[200],
                    help="fully connected hidden widths (after the convolution, if --conv is given)")
    ap.add_argument("--conv", type=int, nargs=4, default=None, metavar=("C", "K", "STRIDE", "PAD"),
                    help="first hidden layer is a convolution with C channels, kernel K (no bias); "
                         "it is exported as the equivalent dense matrix")
    ap.add_argument("--T", type=int, default=5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--syn", type=float, default=0.0, help="synaptic current decay (0 = delta synapses)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=2.0, help="width parameter of the arctan surrogate")
    ap.add_argument("--logit-scale", type=float, default=None,
                    help="scale of the decoder scores before the cross-entropy (default: T - 2)")
    ap.add_argument("--mask", choices=["product", "cummax"], default="product")
    ap.add_argument("--drop-in", type=float, default=0.0, help="dropout on input spikes (training only)")
    ap.add_argument("--drop-hid", type=float, default=0.0, help="dropout on hidden spikes (training only)")
    ap.add_argument("--jitter", type=float, default=0.0,
                    help="fraction of input spikes moved by one step at random (training only)")
    ap.add_argument("--wd", type=float, default=0.0, help="decoupled weight decay")
    ap.add_argument("--shift", type=int, default=0,
                    help="random image translation by up to this many pixels (training only)")
    ap.add_argument("--val", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--export-theta", type=float, default=100.0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--stab", type=float, default=0.0, help="weight of the first-layer stability penalty")
    ap.add_argument("--stab-delta", type=int, default=2, help="shift budget of the stability penalty")
    ap.add_argument("--stab-margin", type=float, default=0.0, help="hinge margin, in units of the threshold")
    ap.add_argument("--stab-sub", type=int, default=0, help="evaluate the penalty on this many inputs of a batch (0: all)")
    ap.add_argument("--stab-deep", action="store_true", help="also penalise the later hidden layers (interval step)")
    ap.add_argument("--stab-warmup", type=int, default=0, help="epochs before the penalty is switched on")
    ap.add_argument("--cert", type=float, default=0.0,
                    help="IBP-style certified training: weight of the worst-case loss (0 = off, beta = 1 only)")
    ap.add_argument("--cert-delta", type=int, default=2, help="shift budget of the certified loss")
    ap.add_argument("--cert-ramp", type=int, default=30, help="epochs over which the certified weight ramps up")
    ap.add_argument("--cert-eps-ramp", type=int, default=0,
                    help="epochs over which the first-layer radius of the certified bound ramps from 0 to its full "
                         "size (IBP perturbation ramp; 0: full radius from the start)")
    ap.add_argument("--cert-sub", type=int, default=0, help="evaluate the certified loss on this many inputs (0: all)")
    ap.add_argument("--select-from", type=int, default=0,
                    help="select the checkpoint (best validation accuracy) among the epochs >= this one, "
                         "e.g. the end of the certified ramp (0: all epochs)")
    ap.add_argument("--cert-bound", choices=["topk", "knapsack"], default="topk",
                    help="first-layer bound of the certified loss: sum of the delta largest single-pixel changes "
                         "(topk) or the exact budget-coupled knapsack value of the verifier (knapsack)")
    ap.add_argument("--cert-mix", choices=["none", "adv"], default="none",
                    help="adv: replace the clean cross-entropy by the cross-entropy on inputs attacked with "
                         "greedy_attack (CC-IBP / SABR style convex combination)")
    ap.add_argument("--adv-delta", type=int, default=None, help="budget of the attack (default: --cert-delta)")
    ap.add_argument("--adv-cand", type=int, default=0,
                    help="candidates per attack step evaluated exactly (0: apply the gradient estimate)")
    ap.add_argument("--sabr", action="store_true",
                    help="propagate the certified bound around the attacked input with the remaining budget "
                         "cert_delta - adv_delta instead of around the clean input with cert_delta")
    ap.add_argument("--init", type=str, default=None,
                    help="directory of a trained network (net.npz) to start from instead of random weights")
    ap.add_argument("--val-cert", action="store_true",
                    help="also evaluate the certified-bound accuracy on the validation split every epoch")
    ap.add_argument("--select-rule", choices=["val", "certok"], default="val",
                    help="checkpoint selection among the epochs >= --select-from: best validation accuracy "
                         "(val), or best validation accuracy among the epochs whose validation certified-bound "
                         "accuracy is at least --select-certok-frac times its maximum (certok, implies --val-cert)")
    ap.add_argument("--select-certok-frac", type=float, default=0.9)
    ap.add_argument("--save-epochs", type=str, default=None,
                    help="also save the weights of every epoch >= --select-from to this .pt file (post-hoc selection)")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    if args.select_rule == "certok":
        args.val_cert = True
    if args.adv_delta is None:
        args.adv_delta = args.cert_delta

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)
    T, beta, theta = args.T, args.beta, 1.0
    if args.npz:
        x_all, y_all = tk.load_npz_times(args.npz, "train")
        x_test, y_test = tk.load_npz_times(args.npz, "test")
        assert x_all.max() == T - 1, "the encoding of the npz file does not match --T"
    else:
        x_all, y_all = tk.load_times(args.dataset, "train", T, args.raw_dir)
        x_test, y_test = tk.load_times(args.dataset, "test", T, args.raw_dir)
    n_in, n_out = x_all.shape[1], int(y_all.max()) + 1
    C, H, W = args.image_shape or (1, 28, 28)
    assert (args.shift == 0 and args.conv is None) or C * H * W == n_in, "--image-shape does not match the input size"
    conv = None
    if args.conv:
        cc, kk, st_, pd_ = args.conv
        h1, w1 = (H + 2 * pd_ - kk) // st_ + 1, (W + 2 * pd_ - kk) // st_ + 1
        conv = (C, H, W, st_, pd_)
        dims = [n_in, cc * h1 * w1] + list(args.hidden) + [n_out]
    else:
        dims = [n_in] + list(args.hidden) + [n_out]
    L = len(dims) - 1
    perm = np.random.default_rng(args.seed).permutation(len(x_all))
    val_idx, tr_idx = perm[:args.val], perm[args.val:]
    to_dev = lambda a: torch.as_tensor(a, device=dev)
    x_tr, y_tr, x_val, y_val = to_dev(x_all[tr_idx]), to_dev(y_all[tr_idx]), to_dev(x_all[val_idx]), to_dev(y_all[val_idx])

    # initial scale: potentials of the order of the threshold on typical inputs
    t_live = T - 2 - L
    live = float((x_all[tr_idx[:2000]] <= t_live).mean())
    fan = [live * n_in] + [0.4 * h for h in dims[1:-1]]
    weights = []
    init_err = None
    if args.init:
        weights, init_err = load_init(args.init, conv, args.conv, dims, theta, dev)
    for i in range(L if not args.init else 0):
        if i == 0 and conv is not None:
            f0 = live * C * args.conv[1] ** 2
            w = torch.randn(args.conv[0], C, args.conv[1], args.conv[1], device=dev) / math.sqrt(f0) + 0.3 / f0
        else:
            w = torch.randn(dims[i + 1], dims[i], device=dev) / math.sqrt(fan[i]) + 0.3 / fan[i]
        weights.append(w.requires_grad_())
    opt = torch.optim.AdamW(weights, lr=args.lr, weight_decay=args.wd)
    drop = [args.drop_in] + [args.drop_hid] * (L - 1)
    n_iter = args.epochs * math.ceil(len(x_tr) / args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_iter)

    # temporal weighting decoder: crossing at the earliest possible step scores 1, the last
    # step (indistinguishable from silence in the decision rule) scores 0
    t_min = L - 1
    dec = torch.tensor([max(0.0, (T - 2 - t) / (T - 2 - t_min)) if t >= t_min else 0.0 for t in range(T - 1)],
                       device=dev)
    scale = args.logit_scale if args.logit_scale is not None else float(T - 2)
    stab_tabs = stability_tables(T, beta, args.stab_delta, T - 1 - L, dev, args.syn) if args.stab > 0 else None
    deep_tabs = deep_tables(T, beta, [T - 2 - (L - l) for l in range(1, L + 1)], dev, args.syn) if args.stab_deep else None
    if args.cert > 0:
        assert beta == 1.0 and args.syn == 0.0, "certified training is implemented for non-leaky networks with delta synapses"
    cert_tabs = stability_tables(T, beta, args.cert_delta, T - 1, dev) if args.cert > 0 else None
    bound_delta = args.cert_delta                                   # budget of the bound (around the clean input)
    if args.cert > 0 and args.cert_mix == "adv" and args.sabr:      # SABR: around the attacked input, remaining budget
        assert 0 < args.adv_delta < args.cert_delta, "--sabr needs 0 < --adv-delta < --cert-delta"
        bound_delta = args.cert_delta - args.adv_delta
        cert_tabs = stability_tables(T, beta, bound_delta, T - 1, dev)
    cert_ctabs = cost_tables(T, bound_delta, T - 1, dev) if (args.cert > 0 and args.cert_bound == "knapsack") else None
    bound_kw = dict(conv=conv, bound=args.cert_bound, ctabs=cert_ctabs)

    def dense_first(w):
        if conv is None:
            return w
        eye = torch.eye(n_in, device=dev, dtype=w.dtype).view(n_in, conv[0], conv[1], conv[2])
        return torch.nn.functional.conv2d(eye, w, stride=conv[3], padding=conv[4]).flatten(1).t()

    def evaluate(x, y):
        correct = 0
        with torch.no_grad():
            for a in range(0, len(x), 4096):
                z = forward(x[a:a + 4096], weights, T, beta, theta, args.alpha, args.mask, conv=conv, syn=args.syn)
                correct += int((predict(z, T) == y[a:a + 4096]).sum())
        return correct / len(x)

    def evaluate_cert(x, y):
        """Fraction of inputs whose label score beats every other class under the certified bound (budget
        bound_delta around the clean input), i.e. the certified accuracy of the training bound."""
        ok = 0
        with torch.no_grad():
            for a in range(0, len(x), 256):
                ze, zl = bound_forward(x[a:a + 256], weights, T, theta, args.alpha, bound_delta, cert_tabs, **bound_kw)
                se, sl = (ze * dec[None, None, :]).sum(-1), (zl * dec[None, None, :]).sum(-1)
                lab = torch.nn.functional.one_hot(y[a:a + 256], se.shape[1]).bool()
                oth = torch.where(lab, torch.full_like(se, -1.0), se).max(1).values
                ok += int((sl[lab] > oth).sum())
        return ok / len(x)

    best = (-1.0, None, -1)
    log = []
    epoch_weights = {}                                              # CPU copies for --select-rule certok
    init_val_acc = evaluate(x_val, y_val) if args.init else None
    if args.init:
        print(f"init from {args.init}: dense reconstruction error {init_err:.3e}, val acc {init_val_acc * 100:.2f}%"
              + (f", val cert-bound-ok {evaluate_cert(x_val, y_val):.3f}" if (args.val_cert and cert_tabs is not None) else ""),
              flush=True)
    tic = time.time()
    for ep in range(args.epochs):
        order = torch.randperm(len(x_tr), device=dev)
        tot, tot_unst, tot_unst_d, tot_cert, tot_adv = 0.0, 0.0, 0.0, 0.0, 0.0
        for a in range(0, len(order), args.batch):
            idx = order[a:a + args.batch]
            xb = x_tr[idx]
            if args.shift > 0:
                k, B = args.shift, len(idx)
                pad = torch.nn.functional.pad(xb.view(B, C, H, W), (k, k, k, k), value=T - 1)
                oy = torch.randint(0, 2 * k + 1, (B,), device=dev)
                ox = torch.randint(0, 2 * k + 1, (B,), device=dev)
                rows = (oy[:, None] + torch.arange(H, device=dev))[:, None, :, None]
                cols = (ox[:, None] + torch.arange(W, device=dev))[:, None, None, :]
                xb = pad[torch.arange(B, device=dev)[:, None, None, None],
                         torch.arange(C, device=dev)[None, :, None, None], rows, cols].reshape(B, n_in)
            if args.jitter > 0:
                move = torch.rand(xb.shape, device=dev) < args.jitter
                step = torch.randint(0, 2, xb.shape, device=dev) * 2 - 1
                xb = torch.where(move, (xb + step).clamp(0, T - 1), xb)
            xc = xb                                                                  # centre of the bound
            if cert_tabs is not None and args.cert_mix == "adv":
                xa = greedy_attack(xb, weights, y_tr[idx], T, beta, theta, args.alpha, args.mask, conv, args.syn,
                                   args.adv_delta, dec, args.adv_cand)
                with torch.no_grad():
                    za = forward(xa, weights, T, beta, theta, args.alpha, args.mask, conv=conv, syn=args.syn)
                    tot_adv += float((predict(za, T) == y_tr[idx]).float().mean()) * len(idx)
                xb = xa
                if args.sabr:
                    xc = xa
            z = forward(xb, weights, T, beta, theta, args.alpha, args.mask, drop, conv=conv, syn=args.syn)
            score = (torch.stack(z, dim=1) * dec[None, :, None]).sum(1)          # (B, 10)
            loss = torch.nn.functional.cross_entropy(scale * score, y_tr[idx])
            if cert_tabs is not None:
                kc = args.cert * min(1.0, (ep + 1) / max(1, args.cert_ramp))
                lam = min(1.0, (ep + 1) / args.cert_eps_ramp) if args.cert_eps_ramp > 0 else 1.0
                xs = xc[:args.cert_sub] if args.cert_sub > 0 else xc
                ys = y_tr[idx][:len(xs)]
                ze, zl = bound_forward(xs, weights, T, theta, args.alpha, bound_delta, cert_tabs, scale=lam, **bound_kw)
                se, sl = (ze * dec[None, None, :]).sum(-1), (zl * dec[None, None, :]).sum(-1)
                lab = torch.nn.functional.one_hot(ys, se.shape[1]).bool()
                worst = torch.where(lab, sl, se)
                loss = (1 - kc) * loss + kc * torch.nn.functional.cross_entropy(scale * worst, ys)
                with torch.no_grad():                                            # diagnostic: worst-case label score
                    oth = torch.where(lab, torch.full_like(worst, -1.0), worst).max(1).values   # strictly above the rest
                    tot_cert += float((sl[lab] > oth).float().mean()) * len(idx)
            if stab_tabs is not None and ep >= args.stab_warmup:
                xs = xb[:args.stab_sub] if args.stab_sub > 0 else xb
                if deep_tabs is not None:
                    pen, unst, unst_d = deep_penalty(xs, [dense_first(weights[0])] + list(weights[1:]), stab_tabs,
                                                     deep_tabs, theta, args.stab_delta, args.stab_margin, L - 1)
                    tot_unst_d += float(unst_d) * len(idx)
                else:
                    pen, unst = stability_penalty(xs, dense_first(weights[0]), stab_tabs, theta, args.stab_delta,
                                                  args.stab_margin)
                loss = loss + args.stab * pen
                tot_unst += float(unst) * len(idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(idx)
        acc_val = evaluate(x_val, y_val)
        if acc_val > best[0] and ep >= min(args.select_from, args.epochs - 1):
            best = (acc_val, [w.detach().clone() for w in weights], ep)
        log.append({"epoch": ep, "loss": tot / len(x_tr), "val_acc": acc_val, "unstable": tot_unst / len(x_tr), "unstable_deep": tot_unst_d / len(x_tr)})
        if cert_tabs is not None:
            log[-1]["cert_bound_ok"] = tot_cert / len(x_tr)
            if args.cert_mix == "adv":
                log[-1]["adv_acc"] = tot_adv / len(x_tr)
            if args.val_cert:
                log[-1]["val_cert_ok"] = evaluate_cert(x_val, y_val)
        if (args.select_rule == "certok" or args.save_epochs) and ep >= min(args.select_from, args.epochs - 1):
            epoch_weights[ep] = [w.detach().cpu().clone() for w in weights]
        if ep % 10 == 0 or ep == args.epochs - 1 or args.epochs <= 40:
            print(f"epoch {ep:3d} loss {tot / len(x_tr):.4f} unstable {tot_unst / len(x_tr):.4f}/{tot_unst_d / len(x_tr):.4f} val {acc_val * 100:.2f}% "
                  f"best {best[0] * 100:.2f}% (ep {best[2]}) {time.time() - tic:.0f}s"
                  + (f" cert-bound-ok {tot_cert / len(x_tr):.3f}" if cert_tabs is not None else "")
                  + (f" adv-acc {tot_adv / len(x_tr):.3f}" if (cert_tabs is not None and args.cert_mix == "adv") else "")
                  + (f" val-cert-ok {log[-1]['val_cert_ok']:.3f}" if "val_cert_ok" in log[-1] else ""), flush=True)
    selected_val_rule = best[2]
    if args.select_rule == "certok":
        cand = [l for l in log if l["epoch"] in epoch_weights]
        m = max(l["val_cert_ok"] for l in cand)
        ok = [l for l in cand if l["val_cert_ok"] >= args.select_certok_frac * m]
        sel = max(ok, key=lambda l: (l["val_acc"], -l["epoch"]))          # best val acc, earliest epoch on ties
        best = (sel["val_acc"], [w.to(dev) for w in epoch_weights[sel["epoch"]]], sel["epoch"])
        print(f"select-rule certok: max val-cert-ok {m:.3f}, {len(ok)} epochs within {args.select_certok_frac} of it, "
              f"selected epoch {sel['epoch']} (val {sel['val_acc'] * 100:.2f}%, val-cert-ok {sel['val_cert_ok']:.3f}); "
              f"the val rule would select epoch {selected_val_rule}", flush=True)

    if args.save_epochs:
        torch.save({"epochs": epoch_weights, "log": log, "conv": conv, "dims": dims, "T": T}, args.save_epochs)

    # export: float64, threshold rescaled; accuracy with the reference simulator
    k = args.export_theta / theta
    W = []
    for i, w in enumerate(best[1]):
        if i == 0 and conv is not None:            # dense matrix of the convolution: apply it to the unit inputs
            eye = torch.eye(n_in, dtype=torch.float64).view(n_in, conv[0], conv[1], conv[2])
            M = torch.nn.functional.conv2d(eye, w.double().cpu(), stride=conv[3], padding=conv[4]).flatten(1)
            W.append(M.t().contiguous().numpy() * k)
        else:
            W.append(w.double().cpu().numpy() * k)
    net = (tk.Net(W, T, beta, args.export_theta) if args.syn == 0.0
           else tk.Net(W, T, beta, args.export_theta, kernel=kernel_values(T, beta, args.syn)))
    acc_test = net.accuracy(x_test, y_test)
    acc_val64 = net.accuracy(x_all[val_idx], y_all[val_idx])
    os.makedirs(args.out, exist_ok=True)
    meta = {"dataset": args.npz or args.dataset, "hidden": args.hidden, "T": T, "beta": beta, "syn": args.syn, "theta": args.export_theta,
            "epochs": args.epochs, "selected_epoch": best[2], "val_acc_float32": best[0],
            "val_acc": acc_val64, "test_acc": acc_test, "seed": args.seed, "lr": args.lr,
            "batch": args.batch, "alpha": args.alpha, "logit_scale": scale, "mask": args.mask,
            "drop_in": args.drop_in, "drop_hid": args.drop_hid, "jitter": args.jitter, "wd": args.wd,
            "shift": args.shift, "conv": args.conv, "dims": dims, "train_time_s": time.time() - tic,
            "stab": args.stab, "stab_delta": args.stab_delta, "stab_margin": args.stab_margin,
            "stab_sub": args.stab_sub, "stab_warmup": args.stab_warmup, "stab_deep": args.stab_deep, "cert": args.cert, "cert_delta": args.cert_delta,
            "cert_ramp": args.cert_ramp, "cert_sub": args.cert_sub, "select_from": args.select_from, "cert_eps_ramp": args.cert_eps_ramp,
            "cert_bound": args.cert_bound, "cert_mix": args.cert_mix, "adv_delta": args.adv_delta, "adv_cand": args.adv_cand,
            "sabr": args.sabr, "init": args.init, "init_val_acc": init_val_acc, "init_dense_err": init_err,
            "select_rule": args.select_rule, "select_certok_frac": args.select_certok_frac,
            "selected_epoch_val_rule": selected_val_rule,
            "val_cert_ok": log[best[2]].get("val_cert_ok") if 0 <= best[2] < len(log) else None}
    tk.save_net(os.path.join(args.out, "net.npz"), net, **meta)
    json.dump({"meta": meta, "log": log}, open(os.path.join(args.out, "train_log.json"), "w"), indent=1)
    if beta == 1.0 and args.syn == 0.0 and args.dataset == "mnist" and not args.npz and conv is None:   # layout of the released IF models
        d = os.path.join(args.out, "legacy", "_".join([str(T)] + [str(n) for n in dims]))
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "weights_0.npy"), W[0].reshape(dims[1], 28, 28))
        for i in range(1, L):
            np.save(os.path.join(d, f"weights_{i}.npy"), W[i].reshape(dims[i + 1], dims[i], 1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
