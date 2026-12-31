#!/usr/bin/env python3
"""Single-spike (TTFS) networks with a fixed leak kernel: exact simulation,
exhaustive enumeration, budget-coupled bounds and a vectorised verifier.

Neuron model (fully connected, L weight layers, discrete time 0..T-1):

    V_n(t) = sum_m w_nm * kappa(t - s_m) * [s_m <= t]         kappa(u) = beta**u, 0 < beta <= 1, by default
    s_n    = min({t + 1 : 0 <= t <= T-2, V_n(t) > theta}  U  {T-1})

Every neuron fires at most once, so there is no reset.  beta = 1 is the
non-leaky integrate-and-fire model of the paper (same semantics as
utils/mnist_net.py::forward of the released code); beta < 1 is a leaky
integrate-and-fire neuron with delta synapses, u(t) = beta*u(t-1) + input(t).
Any other fixed causal kernel kappa(0..T-1) can be passed as `kernel`, e.g. the current-based LIF neuron
I(t) = a*I(t-1) + input(t), u(t) = beta*u(t-1) + I(t), kappa(u) = sum_{j<=u} a**j beta**(u-j), or an alpha
kernel.  Nothing below depends on the shape of kappa: before its first spike a neuron's potential is a sum of
one fixed term per pre-synaptic spike, which is all the knapsack needs.
The predicted class is the output neuron with the earliest spike.  Ties are
resolved by the attribute `tie`: 'index' (the lowest index wins, the historical
rule) or 'strict' (no prediction, class -1; a perturbation that creates a tie
is a counterexample).

Threat model: every input spike time may move by an integer, the result is
clipped to [0, T-1], and the sum of |shifts| is at most Delta.

What this file provides
  Net.predict            reference simulation over all time steps
  Net.verify             complete search: exhaustive (use_bound=False) or
                         branch-and-bound with the coupled bound
  Net.root_certificate   bound-only certification (coupled or uncoupled)

Two facts are used throughout.
(1) Decision horizon.  A spike of layer l-1 at time s can change the decision
    only through potentials of layer l at times t <= T-3-(L-l); in particular
    an input spike matters only if s <= T-2-L.  Potentials at later times are
    never evaluated ("live columns"), and a shift whose old and new time are
    both after the horizon is dropped, because it changes no live potential.
    This is exact for every budget.
(2) Coupled first-layer bound.  For a fixed neuron h and time t the largest
    (smallest) potential over the admissible set is a multiple-choice
    knapsack: every pixel picks one shift (or none), the costs add up to the
    budget.  A dynamic program over pixels and budget solves it exactly.  With
    beta = 1 each pixel has one useful shift per (h, t) and the program is the
    0/1 knapsack of KIB.
"""
from __future__ import annotations

import dataclasses
import time

import numpy as np


class Timeout(Exception):
    pass


def load_idx_images(raw_dir, split):
    """Read the MNIST / FashionMNIST idx files. Returns (images uint8 (n, 784), labels (n,))."""
    import os
    stem = "train" if split == "train" else "t10k"
    with open(os.path.join(raw_dir, f"{stem}-images-idx3-ubyte"), "rb") as f:
        buf = f.read()
    n = int.from_bytes(buf[4:8], "big")
    images = np.frombuffer(buf, dtype=np.uint8, offset=16).reshape(n, 784)
    with open(os.path.join(raw_dir, f"{stem}-labels-idx1-ubyte"), "rb") as f:
        labels = np.frombuffer(f.read(), dtype=np.uint8, offset=8).astype(np.int64)
    return images, labels


def encode_ttfs(images, T):
    """Intensity-to-latency code of the paper: brighter pixels spike earlier."""
    return np.floor((255 - images.astype(np.int64)) * (T - 1) / 255).astype(np.int64)


RAW_DIRS = {"mnist": "data/mnist/MNIST/raw", "fmnist": "data/FashionMNIST/raw"}


def load_times(dataset, split, T, raw_dir=None):
    images, labels = load_idx_images(raw_dir or RAW_DIRS[dataset], split)
    return encode_ttfs(images, T), labels


def load_npz_times(path, split):
    """Pre-encoded spike times (e.g. the N-MNIST cache written by utils/load.py::load_nmnist of the
    released code): arrays x_train, y_train, x_test, y_test; inputs are flattened in C order."""
    z = np.load(path)
    x, y = z[f"x_{split}"], z[f"y_{split}"]
    return x.reshape(len(x), -1).astype(np.int64), y.astype(np.int64)


def count_admissible(s, T, delta):
    """Number of admissible inputs (all shifts, also those that cannot matter)."""
    poly = np.zeros(delta + 1, dtype=object)
    poly[0] = 1
    for sp in s:
        new = poly.copy()
        for c in range(1, delta + 1):
            ways = int(sp - c >= 0) + int(sp + c <= T - 1)
            if ways:
                new[c:] = new[c:] + ways * poly[:delta + 1 - c]
        poly = new
    return int(poly.sum())


@dataclasses.dataclass
class Options:
    pix: np.ndarray      # input index of every option
    off: np.ndarray      # signed shift
    rank: np.ndarray     # rank of the pixel among live pixels (search order)
    dK: np.ndarray       # (n_opt, c0) change of the pixel's kernel row on live columns
    n_rank: int
    first: np.ndarray    # first option index of every rank (length n_rank + 1)


class Net:
    def __init__(self, W, T, beta=1.0, theta=1.0, kernel=None, tie="index"):
        assert tie in ("index", "strict")
        self.tie = tie
        self.W = [np.ascontiguousarray(np.asarray(w, dtype=np.float64).reshape(w.shape[0], -1)) for w in W]
        self.T, self.beta, self.theta = int(T), float(beta), float(theta)
        self.L = len(self.W)
        T = self.T
        s = np.arange(T)[:, None]
        t = np.arange(T - 1)[None, :]
        if kernel is None:
            self.kernel = None
            self.K = np.where(s <= t, self.beta ** np.maximum(t - s, 0).astype(np.float64), 0.0)   # (T, T-1)
        else:
            self.kernel = np.ascontiguousarray(np.asarray(kernel, dtype=np.float64).reshape(-1)[:T])
            if len(self.kernel) < T - 1:
                raise ValueError("the kernel needs at least T-1 values")
            kv = np.concatenate([self.kernel, np.zeros(max(0, T - len(self.kernel)))])
            self.K = np.where(s <= t, kv[np.maximum(t - s, 0)], 0.0)
        # live potential columns of layer l (1-based): t < cols[l-1]
        self.cols = [T - 2 - (self.L - l) for l in range(1, self.L + 1)]
        if self.cols[0] < 1:
            raise ValueError("T is too small for this depth: no input spike can reach the output in time")
        self.t_live = self.cols[0] - 1                       # an input spike matters iff s <= t_live
        self.Kl = [np.ascontiguousarray(self.K[:, :c]) for c in self.cols]
        # interval kernels: extrema of K[s, t] over s in [lo, hi]
        kmax = np.zeros((T, T, T - 1))
        kmin = np.zeros((T, T, T - 1))
        for lo in range(T):
            for hi in range(lo, T):
                kmax[lo, hi] = self.K[lo:hi + 1].max(axis=0)
                kmin[lo, hi] = self.K[lo:hi + 1].min(axis=0)
        self.KMAX = [np.ascontiguousarray(kmax[:, :, :c]) for c in self.cols]
        self.KMIN = [np.ascontiguousarray(kmin[:, :, :c]) for c in self.cols]
        self.Wpos = [np.maximum(w, 0.0) for w in self.W]
        self.Wneg = [np.minimum(w, 0.0) for w in self.W]
        self.W1T = np.ascontiguousarray(self.W[0].T)        # (N, n_1)
        # slack that covers floating-point rounding of sums (a-priori bound with a safety factor)
        u = 2.0 ** -53
        kscale = 1.0 if kernel is None else max(1.0, float(np.abs(self.K).max()))
        self.eps = [64.0 * (w.shape[1] + 16) * u * kscale * float(np.abs(w).sum(axis=1).max()) for w in self.W]

    # ------------------------------------------------------------------ simulation
    def _spike(self, V):
        cross = V > self.theta
        return np.where(cross.any(axis=-1), cross.argmax(axis=-1) + 1, self.T - 1)

    def predict(self, times, return_times=False):
        """Reference simulation over all T-1 potential columns. times: (B, N) or (N,)."""
        x = np.atleast_2d(np.asarray(times))
        s = x
        for w in self.W:
            s = self._spike(w @ self.K[s])
        pred = self._decide(s)
        return (pred, s) if return_times else pred

    def _decide(self, s):
        """Predicted class from output spike times (B, c): earliest spike; ties by self.tie."""
        pred = s.argmin(axis=1)
        if self.tie == "strict":
            tie = (s == s.min(axis=1, keepdims=True)).sum(axis=1) > 1
            pred = np.where(tie, -1, pred)
        return pred

    def accuracy(self, times, labels, chunk=2000):
        ok = 0
        for a in range(0, len(times), chunk):
            ok += int((self.predict(times[a:a + chunk]) == labels[a:a + chunk]).sum())
        return ok / len(times)

    # ------------------------------------------------------------------ exact arithmetic
    def _exact_setup(self):
        if getattr(self, "_xW", None) is not None:
            return
        from fractions import Fraction
        self._xW = [[[Fraction(float(v)) for v in row] for row in w] for w in self.W]
        if self.kernel is None:
            b = Fraction(self.beta)
            self._xk = [b ** k for k in range(self.T)]
        else:
            self._xk = [Fraction(float(v)) for v in self.kernel] + [Fraction(0)] * (self.T - len(self.kernel))
        self._xth = Fraction(self.theta)

    def exact_predict(self, s):
        """Prediction in exact rational arithmetic over the stored float64 weights, kernel fl(beta)**k and
        threshold.  This is the reference semantics; it is used where a float comparison is too close to call."""
        from fractions import Fraction
        self._exact_setup()
        T = self.T
        times = [int(v) for v in np.asarray(s).reshape(-1)]
        zero = Fraction(0)
        for W in self._xW:
            groups = {}
            for m, tm in enumerate(times):
                if tm <= T - 2:
                    groups.setdefault(tm, []).append(m)
            keys = sorted(groups)
            out = []
            for row in W:
                gs = {k: sum((row[m] for m in groups[k]), zero) for k in keys}
                st = T - 1
                for t in range(T - 1):
                    V = sum((gs[k] * self._xk[t - k] for k in keys if k <= t), zero)
                    if V > self._xth:
                        st = t + 1
                        break
                out.append(st)
            times = out
        if self.tie == "strict":
            m = min(times)
            win = [n for n, v in enumerate(times) if v == m]
            return win[0] if len(win) == 1 else -1
        return min(range(len(times)), key=lambda n: (times[n], n))

    def _from_hidden_flag(self, V1):
        """As _from_hidden, plus a flag for candidates whose decision depends on a comparison closer to the
        threshold than the a-priori rounding slack; their float prediction is not trusted."""
        flag = (np.abs(V1 - self.theta) <= self.eps[0]).any(axis=(1, 2))
        s = self._spike(V1)
        for l in range(1, self.L):
            V = self.W[l] @ self.Kl[l][s]
            flag |= (np.abs(V - self.theta) <= self.eps[l]).any(axis=(1, 2))
            s = self._spike(V)
        return self._decide(s), s, flag

    def _from_hidden(self, V1):
        """Forward from first-layer potentials on live columns. V1: (B, n_1, c0)."""
        s = self._spike(V1)
        for l in range(1, self.L):
            s = self._spike(self.W[l] @ self.Kl[l][s])
        return self._decide(s), s

    def _certify(self, Vmax, Vmin, y):
        """Sound class-separation check from first-layer potential bounds. (B, n_1, c0) -> (B,) bool."""
        lo = self._spike(Vmax + self.eps[0])                 # earliest possible spike
        hi = self._spike(Vmin - self.eps[0])                 # latest possible spike
        for l in range(1, self.L):
            Fmax, Fmin = self.KMAX[l][lo, hi], self.KMIN[l][lo, hi]
            Umax = self.Wpos[l] @ Fmax + self.Wneg[l] @ Fmin
            Umin = self.Wpos[l] @ Fmin + self.Wneg[l] @ Fmax
            lo = self._spike(Umax + self.eps[l])
            hi = self._spike(Umin - self.eps[l])
        hy = hi[:, y]
        ok = np.ones(len(hy), dtype=bool)
        if self.tie == "strict":                             # the prediction must fire strictly first
            others = np.ones(lo.shape[1], dtype=bool)
            others[y] = False
            return (hy[:, None] < lo[:, others]).all(axis=1)
        if y > 0:
            ok &= (hy[:, None] < lo[:, :y]).all(axis=1)      # a lower index wins ties
        if y + 1 < lo.shape[1]:
            ok &= (hy[:, None] <= lo[:, y + 1:]).all(axis=1)
        return ok

    # ------------------------------------------------------------------ options and tables
    def options(self, s, delta):
        """All single-pixel shifts with |shift| <= delta that change a live first-layer column."""
        T, tl = self.T, self.t_live
        pix, off = [], []
        for p in np.nonzero(s - delta <= tl)[0]:
            sp = int(s[p])
            for d in range(-delta, delta + 1):
                ns = sp + d
                if d == 0 or ns < 0 or ns > T - 1 or min(sp, ns) > tl:
                    continue
                pix.append(int(p))
                off.append(d)
        pix = np.asarray(pix, dtype=np.int64)
        off = np.asarray(off, dtype=np.int64)
        live, rank = np.unique(pix, return_inverse=True)
        dK = self.Kl[0][s[pix] + off] - self.Kl[0][s[pix]] if len(pix) else np.zeros((0, self.cols[0]))
        order = getattr(self, "order", "index")
        if order != "index" and len(pix):
            # Search order of the live pixels.  The search is complete for any fixed order (the suffix tables
            # follow it); putting the pixels with the largest effect first lets the bound close the tail sooner.
            #   influence : largest total change of the first-layer potentials by one shift of the pixel
            #   outweight : the same, every first-layer neuron weighted by its absolute outgoing weight
            wabs = np.abs(self.W[0][:, live])                                  # (n1, n_live)
            if order == "outweight" and self.L > 1:
                wabs = wabs * np.abs(self.W[1]).sum(axis=0)[:, None]
            elif order not in ("influence", "outweight"):
                raise ValueError(f"unknown search order {order!r}")
            opt_score = np.abs(dK).sum(axis=1) * wabs.sum(axis=0)[rank]         # per option
            pix_score = np.zeros(len(live))
            np.maximum.at(pix_score, rank, opt_score)
            new_rank = np.empty(len(live), dtype=np.int64)
            new_rank[np.argsort(-pix_score, kind="stable")] = np.arange(len(live))
            rank = new_rank[rank]
            perm = np.argsort(rank, kind="stable")
            pix, off, rank, dK = pix[perm], off[perm], rank[perm], dK[perm]
        first = np.searchsorted(rank, np.arange(len(live) + 1))
        return Options(pix, off, rank, dK, len(live), first)

    @staticmethod
    def _costs(opts, ball):
        ce, cl = np.maximum(-opts.off, 0), np.maximum(opts.off, 0)
        return (ce + cl, np.zeros_like(ce)) if ball else (ce, cl)

    def _tables(self, opts, A, B, ball, keep_all, check=None):
        """Suffix multiple-choice-knapsack tables.  S[i][x][y][h][t] is the largest (smallest) total
        change of V_h(t) by shifting pixels of rank >= i with costs at most (x, y).
        Returns (Smax, Smin); with keep_all=False only the tables for i = 0.
        check, if given, is called once per rank (verify passes its time-limit check)."""
        ca, cb = self._costs(opts, ball)
        n1, c0, R = self.W[0].shape[0], self.cols[0], opts.n_rank
        shape = (A + 1, B + 1, n1, c0)
        if keep_all:
            Smax = np.zeros((R + 1,) + shape)
            Smin = np.zeros((R + 1,) + shape)
        cur_max, cur_min = np.zeros(shape), np.zeros(shape)
        for i in range(R - 1, -1, -1):
            if check is not None:
                check()
            new_max, new_min = cur_max.copy(), cur_min.copy()
            for o in range(opts.first[i], opts.first[i + 1]):
                a, b = int(ca[o]), int(cb[o])
                if a > A or b > B:
                    continue
                g = self.W1T[opts.pix[o]][:, None] * opts.dK[o][None, :]
                np.maximum(new_max[a:, b:], cur_max[:A + 1 - a, :B + 1 - b] + g, out=new_max[a:, b:])
                np.minimum(new_min[a:, b:], cur_min[:A + 1 - a, :B + 1 - b] + g, out=new_min[a:, b:])
            cur_max, cur_min = new_max, new_min
            if keep_all:
                Smax[i], Smin[i] = cur_max, cur_min
        if keep_all:
            return Smax, Smin
        return cur_max, cur_min

    def _uncoupled(self, opts, A, B, ball):
        """Every pixel takes its best admissible shift independently (no shared budget)."""
        ca, cb = self._costs(opts, ball)
        n1, c0 = self.W[0].shape[0], self.cols[0]
        up, dn = np.zeros((n1, c0)), np.zeros((n1, c0))
        for i in range(opts.n_rank):
            bmax, bmin = np.zeros((n1, c0)), np.zeros((n1, c0))
            for o in range(opts.first[i], opts.first[i + 1]):
                if ca[o] > A or cb[o] > B:
                    continue
                g = self.W1T[opts.pix[o]][:, None] * opts.dK[o][None, :]
                np.maximum(bmax, g, out=bmax)
                np.minimum(bmin, g, out=bmin)
            up += bmax
            dn += bmin
        return up, dn

    @staticmethod
    def _splits(delta, mode):
        """Budget regions that cover the L1 ball.  'split': (earlier, later) = (j, delta - j);
        'ball': one region with a single shared budget."""
        return [(delta, 0)] if mode == "ball" else [(j, delta - j) for j in range(delta + 1)]

    # ------------------------------------------------------------------ bound-only certification
    def root_certificate(self, s, y, delta, coupled=True, mode="split"):
        """True iff the bound alone proves robustness (every region of the cover is certified)."""
        s = np.asarray(s)
        opts = self.options(s, delta)
        P0 = self.W[0] @ self.Kl[0][s]
        ball = mode == "ball"
        for A, B in self._splits(delta, mode):
            if coupled:
                Smax, Smin = self._tables(opts, A, B, ball, keep_all=False)
                up, dn = Smax[A, B], Smin[A, B]
            else:
                up, dn = self._uncoupled(opts, A, B, ball)
            if not self._certify((P0 + up)[None], (P0 + dn)[None], y)[0]:
                return False
        return True

    # ------------------------------------------------------------------ complete search
    def verify(self, s, y, delta, use_bound=True, mode="split", time_limit=None, chunk=2048,
               track_margin=False, lazy_tables=False):
        """Complete verification of one input.

        use_bound=False, mode='ball' : exhaustive enumeration of every perturbation that can matter
        use_bound=True               : branch-and-bound; a subtree is skipped when the coupled bound
                                       certifies it
        lazy_tables=True             : build the per-rank tables only for regions the root bound does
                                       not certify (identical verdicts and counters, less memory)
        Returns a dict with verdict ('robust' | 'not_robust' | 'timeout'), witness, counters, time."""
        s = np.asarray(s)
        tic = time.perf_counter()
        st = {"nodes": 0, "candidates": 1, "bound_calls": 0, "pruned": 0, "root_certified": False,
              "min_margin": np.inf, "table_s": 0.0, "exact_checks": 0, "exact_flips": 0}
        opts = self.options(s, delta)
        P0 = self.W[0] @ self.Kl[0][s]
        p0, _, f0 = self._from_hidden_flag(P0[None])
        if f0[0]:
            st["exact_checks"] += 1
            p0 = [self.exact_predict(s)]
        assert int(p0[0]) == y, "y must be the prediction on the clean input"
        ball = mode == "ball"
        ca, cb = self._costs(opts, ball)
        W1T, theta, R = self.W1T, self.theta, opts.n_rank
        opt_idx = np.arange(len(opts.pix))

        def check_time():
            if time_limit is not None and time.perf_counter() - tic > time_limit:
                raise Timeout

        def rec(P, i0, a, b, path, Smax, Smin):
            st["nodes"] += 1
            check_time()
            r_end = R
            if use_bound:
                lo_r, hi_r = i0 + 1, R                       # smallest rank whose tail region is certified
                while lo_r < hi_r:
                    mid = (lo_r + hi_r) // 2
                    st["bound_calls"] += 1
                    if self._certify((P + Smax[mid, a, b])[None], (P + Smin[mid, a, b])[None], y)[0]:
                        hi_r = mid
                    else:
                        lo_r = mid + 1
                r_end = hi_r
            sel = opt_idx[opts.first[i0]:opts.first[r_end]]
            sel = sel[(ca[sel] <= a) & (cb[sel] <= b)]
            for c0 in range(0, len(sel), chunk):
                idx = sel[c0:c0 + chunk]
                Pc = P[None] + W1T[opts.pix[idx]][:, :, None] * opts.dK[idx][:, None, :]
                pred, _, flag = self._from_hidden_flag(Pc)
                for j in np.nonzero(flag)[0]:
                    sj = s.copy()
                    for pp, dd in path:
                        sj[pp] += dd
                    sj[opts.pix[idx[j]]] += opts.off[idx[j]]
                    ex = self.exact_predict(sj)
                    st["exact_checks"] += 1
                    st["exact_flips"] += int(ex != pred[j])
                    pred[j] = ex
                st["candidates"] += len(idx)
                if track_margin:
                    st["min_margin"] = min(st["min_margin"], float(np.abs(Pc - theta).min()))
                bad = np.nonzero(pred != y)[0]
                if len(bad):
                    o = int(idx[bad[0]])
                    return path + [(int(opts.pix[o]), int(opts.off[o]))]
                a2, b2 = a - ca[idx], b - cb[idx]
                todo = np.nonzero(a2 + b2 > 0)[0]
                if use_bound and len(todo):
                    nxt = opts.rank[idx[todo]] + 1
                    st["bound_calls"] += len(todo)
                    cert = self._certify(Pc[todo] + Smax[nxt, a2[todo], b2[todo]],
                                         Pc[todo] + Smin[nxt, a2[todo], b2[todo]], y)
                    st["pruned"] += int(cert.sum())
                    todo = todo[~cert]
                for j in todo:
                    o = int(idx[j])
                    if opts.rank[o] + 1 >= R:
                        continue
                    w = rec(Pc[j], int(opts.rank[o]) + 1, int(a2[j]), int(b2[j]),
                            path + [(int(opts.pix[o]), int(opts.off[o]))], Smax, Smin)
                    if w is not None:
                        return w
            return None

        witness, verdict = None, "robust"
        try:
            regions = self._splits(delta, mode)
            certified = []
            for A, B in regions:
                Smax = Smin = None
                if use_bound:
                    t0 = time.perf_counter()
                    if lazy_tables:
                        # Root test on the i = 0 table alone (bitwise equal to Smax[0]); the per-rank tables,
                        # which take (R+1) times the memory, are built only when the root test fails.  Building
                        # them past the time limit ends in the same timeout that rec() would raise on entry.
                        r_max, r_min = self._tables(opts, A, B, ball, keep_all=False)
                        root_ok = self._certify((P0 + r_max[A, B])[None], (P0 + r_min[A, B])[None], y)[0]
                        del r_max, r_min
                        if not root_ok:
                            check_time()
                            Smax, Smin = self._tables(opts, A, B, ball, keep_all=True, check=check_time)
                    else:
                        Smax, Smin = self._tables(opts, A, B, ball, keep_all=True)
                        root_ok = self._certify((P0 + Smax[0, A, B])[None], (P0 + Smin[0, A, B])[None], y)[0]
                    st["table_s"] += time.perf_counter() - t0
                    st["bound_calls"] += 1
                    if root_ok:
                        certified.append(True)
                        continue
                    certified.append(False)
                    check_time()
                witness = rec(P0, 0, A, B, [], Smax, Smin)
                if witness is not None:
                    break
            st["root_certified"] = bool(use_bound and witness is None and all(certified)
                                        and len(certified) == len(regions))
            if witness is not None:
                adv = s.copy()
                for p, d in witness:
                    adv[p] += d
                cost = sum(abs(d) for _, d in witness)
                replay = int(self.predict(adv)[0])
                replay_exact = self.exact_predict(adv)
                assert cost <= delta and adv.min() >= 0 and adv.max() <= self.T - 1 and replay_exact != y, \
                    "witness failed the replay in exact arithmetic"
                st["replay_exact"] = replay_exact
                verdict = "not_robust"
                st["replay_pred"] = replay
        except Timeout:
            verdict = "timeout"
        st.update(verdict=verdict, witness=witness, time_s=time.perf_counter() - tic,
                  live_pixels=int(R), live_options=int(len(opts.pix)))
        if not track_margin:
            st.pop("min_margin")
        return st


def save_net(path, net, **meta):
    arrays = {f"W{i}": w for i, w in enumerate(net.W)}
    if getattr(net, "kernel", None) is not None:
        arrays["kernel"] = net.kernel
    np.savez(path, T=net.T, beta=net.beta, theta=net.theta, n_layers=net.L,
             meta=np.array(repr(meta)), **arrays)


def load_net(path):
    z = np.load(path, allow_pickle=False)
    W = [z[f"W{i}"] for i in range(int(z["n_layers"]))]
    return Net(W, int(z["T"]), float(z["beta"]), float(z["theta"]),
               kernel=z["kernel"] if "kernel" in z.files else None)


def load_legacy(model_dir, T, theta=100.0):
    """Weights of the released IF models (weights_<layer>.npy, threshold 100)."""
    import glob
    import os
    files = sorted(glob.glob(os.path.join(model_dir, "weights_*.npy")),
                   key=lambda f: int(os.path.basename(f).split("_")[1].split(".")[0]))
    return Net([np.load(f) for f in files], T, 1.0, theta)
