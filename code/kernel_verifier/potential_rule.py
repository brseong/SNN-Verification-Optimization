#!/usr/bin/env python3
"""Decision rule that resolves ties by the membrane potential (comparison rule of Appendix app:ties).

Rule.  Let m be the earliest output spike time.  If one output fires at m it is the prediction.  If several do,
the prediction is the one among them with the largest potential V(m - 1), the potential that caused (or, at the
terminal time T - 1, failed to cause) the spike; if the largest potential is attained twice there is no prediction
(class -1).  The rule is symmetric in the classes and never needs the index.

Consequences for the verifier (class PotentialNet):
  * horizon: a tie at the terminal time is decided by output potentials at column T - 2, so every layer keeps one
    more potential column than under the index or strict rule (decision horizon h_1 + 1);
  * certification: y is certified against o if s_y^max < s_o^min, or if s_y^max = s_o^min = m and
    V_y^min(m - 1) > V_o^max(m - 1) (then a tie can only happen at m and y wins it);
  * exact arithmetic: a float comparison of two tied potentials closer than the rounding slack is redone exactly.

    python potential_rule.py validate [trials] [--kernels]   random small networks against brute-force enumeration
    python potential_rule.py accuracy <net> ...         test accuracy under the index, strict and potential rules
    python potential_rule.py run <results_dir> <net> .. re-verify the not-robust inputs of stored strict-rule runs
    python potential_rule.py summary <results_dir>      -> results/ties_potential.json
Run from a directory that holds data/ (as kernel_experiment.py), with PYTHONPATH pointing here.
"""
from __future__ import annotations

import glob
import itertools
import json
import os
import sys
from fractions import Fraction

import numpy as np

import ttfs_kernel as tk

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "ties_potential")


class PotentialNet(tk.Net):
    def __init__(self, W, T, beta=1.0, theta=1.0, kernel=None):
        super().__init__(W, T, beta, theta, kernel, tie="index")
        T = self.T
        self.cols = [min(c + 1, T - 1) for c in self.cols]           # one more column per layer
        self.t_live = self.cols[0] - 1
        self.Kl = [np.ascontiguousarray(self.K[:, :c]) for c in self.cols]
        kmax = np.zeros((T, T, T - 1))
        kmin = np.zeros((T, T, T - 1))
        for lo in range(T):
            for hi in range(lo, T):
                kmax[lo, hi] = self.K[lo:hi + 1].max(axis=0)
                kmin[lo, hi] = self.K[lo:hi + 1].min(axis=0)
        self.KMAX = [np.ascontiguousarray(kmax[:, :, :c]) for c in self.cols]
        self.KMIN = [np.ascontiguousarray(kmin[:, :, :c]) for c in self.cols]

    # ---- decision from output spike times s (B, c) and output potentials V (B, c, cols >= m)
    def _decide_pot(self, s, V):
        B = len(s)
        m = s.min(axis=1)
        Vm = V[np.arange(B), :, m - 1]                                # (B, c) potential at column m - 1
        Vm = np.where(s == m[:, None], Vm, -np.inf)
        order = np.sort(Vm, axis=1)
        top, second = order[:, -1], order[:, -2]
        pred = Vm.argmax(axis=1)
        tied = (s == m[:, None]).sum(axis=1) > 1
        close = tied & (top - second <= 2.0 * self.eps[-1])           # too close for floats (or equal)
        return pred, close

    def predict(self, times, return_times=False):
        x = np.atleast_2d(np.asarray(times))
        s = x
        V = None
        for w in self.W:
            V = w @ self.K[s]
            s = self._spike(V)
        pred, close = self._decide_pot(s, V)
        for i in np.nonzero(close)[0]:
            pred[i] = self.exact_predict(x[i])
        return (pred, s) if return_times else pred

    def _from_hidden_flag(self, V1):
        flag = (np.abs(V1 - self.theta) <= self.eps[0]).any(axis=(1, 2))
        s = self._spike(V1)
        V = V1
        for l in range(1, self.L):
            V = self.W[l] @ self.Kl[l][s]
            flag |= (np.abs(V - self.theta) <= self.eps[l]).any(axis=(1, 2))
            s = self._spike(V)
        pred, close = self._decide_pot(s, V)
        return pred, s, flag | close

    def exact_predict(self, s):
        self._exact_setup()
        T = self.T
        times = [int(v) for v in np.asarray(s).reshape(-1)]
        zero = Fraction(0)
        pots = None
        for W in self._xW:
            groups = {}
            for mm, tm in enumerate(times):
                if tm <= T - 2:
                    groups.setdefault(tm, []).append(mm)
            keys = sorted(groups)
            out, pots = [], []
            for row in W:
                gs = {k: sum((row[mm] for mm in groups[k]), zero) for k in keys}
                Vs = [sum((gs[k] * self._xk[t - k] for k in keys if k <= t), zero) for t in range(T - 1)]
                st = T - 1
                for t in range(T - 1):
                    if Vs[t] > self._xth:
                        st = t + 1
                        break
                out.append(st)
                pots.append(Vs)
            times = out
        m = min(times)
        cand = [n for n, v in enumerate(times) if v == m]
        if len(cand) == 1:
            return cand[0]
        best = max(pots[n][m - 1] for n in cand)
        win = [n for n in cand if pots[n][m - 1] == best]
        return win[0] if len(win) == 1 else -1

    def _certify(self, Vmax, Vmin, y):
        lo = self._spike(Vmax + self.eps[0])
        hi = self._spike(Vmin - self.eps[0])
        Umax, Umin = Vmax, Vmin
        for l in range(1, self.L):
            Fmax, Fmin = self.KMAX[l][lo, hi], self.KMIN[l][lo, hi]
            Umax = self.Wpos[l] @ Fmax + self.Wneg[l] @ Fmin
            Umin = self.Wpos[l] @ Fmin + self.Wneg[l] @ Fmax
            lo = self._spike(Umax + self.eps[l])
            hi = self._spike(Umin - self.eps[l])
        B = len(lo)
        hy = hi[:, y]
        col = hy - 1
        vy = Umin[np.arange(B), y, col] - self.eps[-1]                # lowest potential of y at column hy - 1
        vo = Umax[np.arange(B), :, col] + self.eps[-1]                # highest potential of the others there
        ok = (hy[:, None] < lo) | ((hy[:, None] == lo) & (vy[:, None] > vo + self.eps[-1]))
        ok[:, y] = True
        return ok.all(axis=1)


def wrap(net):
    return PotentialNet(net.W, net.T, net.beta, net.theta, net.kernel)


# ------------------------------------------------------------------------------------------ validation
def brute(net, s, y, delta):
    """Is some input of the clipped L1 ball of radius delta predicted differently? (exact arithmetic)"""
    N, T = len(s), net.T
    for k in range(1, min(delta, N) + 1):
        for pix in itertools.combinations(range(N), k):
            for off in itertools.product(*[[d for d in range(-delta, delta + 1) if d] for _ in pix]):
                if sum(map(abs, off)) > delta:
                    continue
                adv = s.copy()
                adv[list(pix)] += off
                if adv.min() < 0 or adv.max() > T - 1:
                    continue                                          # the clipped ball contains the clipped point
                if net.exact_predict(adv) != y:
                    return True
    return False


def validate(trials=400, seed=0, kernels=False):
    from kernel_validate import make_kernel
    rng = np.random.default_rng(seed)
    stats = {"trials": 0, "robust": 0, "not_robust": 0, "mismatch": 0, "root_certified": 0, "false_certificates": 0,
             "clean_ties_resolved": 0}
    while stats["trials"] < trials:
        L = int(rng.integers(2, 4))
        T = int(rng.integers(L + 3, 9))
        N = int(rng.integers(3, 7))
        dims = [N] + [int(rng.integers(2, 5)) for _ in range(L - 1)] + [int(rng.integers(2, 4))]
        scale = rng.choice([1.0, 0.5])                                # coarse weights make ties frequent
        W = [np.round(rng.normal(0.4, 1.0, (dims[i + 1], dims[i])) / scale) * scale for i in range(L)]
        beta = float(rng.choice([1.0, 0.5, 0.9]))
        kern = make_kernel(rng, T)[1] if kernels else None             # random kernel shapes (kernel_validate.py)
        net = PotentialNet(W, T, beta, 1.0, kern)
        s = rng.integers(0, T, N)
        y = int(net.exact_predict(s))
        if y < 0:
            continue
        assert int(net.predict(s)[0]) == y
        delta = int(rng.integers(1, 4))
        ref = brute(net, s, y, delta)
        r = net.verify(s, y, delta, use_bound=True, mode="split")
        e = net.verify(s, y, delta, use_bound=False, mode="ball")
        cert = net.root_certificate(s, y, delta, True, "split")
        stats["trials"] += 1
        stats["not_robust" if ref else "robust"] += 1
        stats["root_certified"] += int(cert)
        stats["false_certificates"] += int(cert and ref)
        t = tk.Net(W, T, beta, 1.0, kern).predict(s, return_times=True)[1][0]
        stats["clean_ties_resolved"] += int((t == t.min()).sum() > 1)
        if (r["verdict"] == "not_robust") != ref or (e["verdict"] == "not_robust") != ref:
            stats["mismatch"] += 1
            print("MISMATCH", dims, T, beta, s.tolist(), y, delta, ref, r["verdict"], e["verdict"], flush=True)
    print(json.dumps(stats), flush=True)
    os.makedirs(OUT, exist_ok=True)
    stats.update(seed=seed, kernels=kernels)
    json.dump(stats, open(os.path.join(OUT, "validate_kernels.json" if kernels else "validate.json"), "w"), indent=1)
    return stats


# ------------------------------------------------------------------------------------------ experiments
def load(results_dir, key):
    R = json.load(open(os.path.join(results_dir, f"kernel_{key}.json")))
    cfg = R["config"]
    net = tk.load_net(cfg["net"]) if cfg.get("net") else tk.load_legacy(cfg["legacy_dir"], cfg.get("legacy_T", 5))
    if cfg.get("npz"):
        x, y = tk.load_npz_times(cfg["npz"], cfg.get("split", "test"))
    else:
        x, y = tk.load_times(cfg.get("dataset", "mnist"), cfg.get("split", "test"), net.T, cfg.get("raw_dir"))
    return R, net, x, y


def accuracy(results_dir, key):
    R, net, x, y = load(results_dir, key)
    pn = wrap(net)
    acc = {}
    for name, n in (("index", net), ("potential", pn)):
        ok = 0
        for a in range(0, len(x), 2000):
            ok += int((n.predict(x[a:a + 2000]) == y[a:a + 2000]).sum())
        acc[name] = ok / len(x)
    net.tie = "strict"
    acc["strict"] = float(np.mean(np.concatenate([net.predict(x[a:a + 2000]) for a in range(0, len(x), 2000)]) == y))
    net.tie = "index"
    print(key, {k: round(v * 100, 2) for k, v in acc.items()}, flush=True)
    return acc


def run(results_dir, key, limit=100.0, dmax=3):
    """Every input that the stored strict-rule run refutes at Delta <= dmax is verified under the potential rule."""
    R, net, x, y = load(results_dir, key)
    assert R["config"].get("tie") == "strict", "the stored run must use the strict rule"
    pn = wrap(net)
    out = {"net": key, "limit": limit, "accuracy": accuracy(results_dir, key), "potential": {}}
    for r in R["rows"]:
        s, yh = x[r["idx"]], int(r["pred"])
        assert int(pn.predict(s)[0]) == yh                           # a unique earliest spike wins under both rules
        nr = False
        for d in range(1, dmax + 1):
            st = r["bnb"].get(str(d))
            if st is None or st["verdict"] != "not_robust":
                continue
            if nr:
                v = {"verdict": "not_robust", "inherited": True, "time_s": 0.0}
            else:
                q = pn.verify(s, yh, d, use_bound=True, mode="split", time_limit=limit)
                v = {k: q[k] for k in ("verdict", "time_s", "candidates", "witness", "root_certified")}
                nr = q["verdict"] == "not_robust"
            out["potential"].setdefault(str(d), []).append({"idx": r["idx"], **v})
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, f"potential_{key}.json"), "w"), indent=1)
    print(key, "potential rule: robust/timeout/of strict not-robust",
          {d: (sum(q["verdict"] == "robust" for q in v), sum(q["verdict"] == "timeout" for q in v), len(v))
           for d, v in out["potential"].items()}, flush=True)


def summary():
    res = {"note": "strict-rule not-robust inputs re-verified under the potential tie rule; accuracy per rule",
           "per_net": {}, "total": {}}
    for f in sorted(glob.glob(os.path.join(OUT, "potential_*.json"))):
        d = json.load(open(f))
        per = {k: {"strict_not_robust": len(v), "potential_robust": sum(q["verdict"] == "robust" for q in v),
                   "potential_timeout": sum(q["verdict"] == "timeout" for q in v)} for k, v in d["potential"].items()}
        res["per_net"][d["net"]] = {"accuracy": d["accuracy"], "by_delta": per}
        for k, v in per.items():
            t = res["total"].setdefault(k, {"strict_not_robust": 0, "potential_robust": 0, "potential_timeout": 0})
            for kk in t:
                t[kk] += v[kk]
    json.dump(res, open(os.path.join(HERE, "results", "ties_potential.json"), "w"), indent=1)
    print(json.dumps(res["total"], indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "validate":
        validate(int(sys.argv[2]) if len(sys.argv) > 2 else 400, kernels="--kernels" in sys.argv)
    elif cmd == "accuracy":
        for k in sys.argv[3:]:
            accuracy(sys.argv[2], k)
    elif cmd == "run":
        for k in sys.argv[3:]:
            run(sys.argv[2], k)
    elif cmd == "summary":
        summary()
