#!/usr/bin/env python3
"""How much do the verdicts depend on the lowest-index tie rule of the prediction?

(1) witnesses: every not-robust verdict at Delta = 1..4 of the stored BnB runs (the witness of a smaller budget for
    inherited verdicts) is replayed in exact arithmetic; 'tie' = no competitor fires strictly before the target but
    one with a lower index fires at the same time, 'strict' = some competitor fires strictly earlier.
(2) strict robustness: every input the stored run proves robust at Delta = 1..3 is verified again with ties counted
    as not robust (the target must fire strictly before every other output), BnB with the coupled bound, 100 s.

(3) lenient robustness: every input the stored run refutes at Delta = 1..3 is verified again with ties resolved in
    favour of the target (it only has to fire no later than every other output).

    python ties.py <net> ...      -> results/ties/<net>.json
    python ties.py lenient <net> ...  -> results/ties/lenient_<net>.json;  python ties.py summary -> results/ties.json
"""
from __future__ import annotations

import json
import os
import sys
from fractions import Fraction

import numpy as np

import ttfs_kernel as tk
from exp_common import MAIN14, RESULTS, load_net_and_inputs, load_result

OUT = os.path.join(RESULTS, "ties")


def exact_times(net, s):
    net._exact_setup()
    T = net.T
    times = [int(v) for v in np.asarray(s).reshape(-1)]
    zero = Fraction(0)
    for W in net._xW:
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
                V = sum((gs[k] * net._xk[t - k] for k in keys if k <= t), zero)
                if V > net._xth:
                    st = t + 1
                    break
            out.append(st)
        times = out
    return times


class StrictNet(tk.Net):
    """Prediction = the unique earliest output; a tie at the earliest time is returned as class -1."""

    def _from_hidden_flag(self, V1):
        pred, s, flag = super()._from_hidden_flag(V1)
        tie = (s == s.min(axis=1, keepdims=True)).sum(axis=1) > 1
        pred = np.where(tie, -1, pred)
        return pred, s, flag

    def _certify(self, Vmax, Vmin, y):
        lo = self._spike(Vmax + self.eps[0])
        hi = self._spike(Vmin - self.eps[0])
        for l in range(1, self.L):
            Fmax, Fmin = self.KMAX[l][lo, hi], self.KMIN[l][lo, hi]
            Umax = self.Wpos[l] @ Fmax + self.Wneg[l] @ Fmin
            Umin = self.Wpos[l] @ Fmin + self.Wneg[l] @ Fmax
            lo = self._spike(Umax + self.eps[l])
            hi = self._spike(Umin - self.eps[l])
        others = np.ones(lo.shape[1], dtype=bool)
        others[y] = False
        return (hi[:, y][:, None] < lo[:, others]).all(axis=1)

    def exact_predict(self, s):
        t = exact_times(self, s)
        m = min(t)
        win = [n for n, v in enumerate(t) if v == m]
        return win[0] if len(win) == 1 else -1


class LenientNet(tk.Net):
    """Prediction = the target whenever it is among the earliest outputs (ties resolved in its favour)."""
    _y = None

    def verify(self, s, y, delta, **kw):
        self._y = int(y)
        return super().verify(s, y, delta, **kw)

    def _from_hidden_flag(self, V1):
        pred, s, flag = super()._from_hidden_flag(V1)
        if self._y is not None:
            pred = np.where(s[:, self._y] == s.min(axis=1), self._y, pred)
        return pred, s, flag

    def _certify(self, Vmax, Vmin, y):
        lo = self._spike(Vmax + self.eps[0])
        hi = self._spike(Vmin - self.eps[0])
        for l in range(1, self.L):
            Fmax, Fmin = self.KMAX[l][lo, hi], self.KMIN[l][lo, hi]
            Umax = self.Wpos[l] @ Fmax + self.Wneg[l] @ Fmin
            Umin = self.Wpos[l] @ Fmin + self.Wneg[l] @ Fmax
            lo = self._spike(Umax + self.eps[l])
            hi = self._spike(Umin - self.eps[l])
        others = np.ones(lo.shape[1], dtype=bool)
        others[y] = False
        return (hi[:, y][:, None] <= lo[:, others]).all(axis=1)

    def exact_predict(self, s):
        t = exact_times(self, s)
        if self._y is not None and t[self._y] == min(t):
            return self._y
        return min(range(len(t)), key=lambda n: (t[n], n))


def run_lenient(key, limit=100.0):
    R = load_result(key)
    net, x = load_net_and_inputs(R["config"])
    len_net = LenientNet(net.W, net.T, net.beta, net.theta)
    out = {"net": key, "limit": limit, "machine": "shared (other pipelines running), one thread", "lenient": {}}
    for r in R["rows"]:
        s, y = x[r["idx"]], int(r["pred"])
        nr = False
        for d in range(1, 4):
            st = r["bnb"].get(str(d))
            if st is None or st["verdict"] != "not_robust":
                continue
            if nr:
                v = {"verdict": "not_robust", "inherited": True, "time_s": 0.0}
            else:
                q = len_net.verify(s, y, d, use_bound=True, mode="split", time_limit=limit)
                v = {k: q[k] for k in ("verdict", "time_s", "candidates", "witness")}
                nr = q["verdict"] == "not_robust"
            out["lenient"].setdefault(str(d), []).append({"idx": r["idx"], **v})
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, f"lenient_{key}.json"), "w"), indent=1)
    sr = {d: (sum(q["verdict"] == "robust" for q in v), sum(q["verdict"] == "timeout" for q in v), len(v))
          for d, v in out["lenient"].items()}
    print(key, "lenient: robust/timeout/of not-robust", sr, flush=True)


def run(key, limit=100.0):
    R = load_result(key)
    net, x = load_net_and_inputs(R["config"])
    strict = StrictNet(net.W, net.T, net.beta, net.theta)
    out = {"net": key, "limit": limit, "machine": "shared (other pipelines running), one thread",
           "witness": {}, "strict": {}}
    for r in R["rows"]:
        s, y = x[r["idx"]], int(r["pred"])
        wit = None
        for d in range(1, 5):
            st = r["bnb"].get(str(d))
            if st is None or st["verdict"] != "not_robust":
                continue
            if st.get("witness"):
                wit = st["witness"]
            assert wit is not None, (key, r["idx"], d)
            adv = s.copy()
            for p, dd in wit:
                adv[p] += dd
            t = exact_times(net, adv)
            ty = t[y]
            strictly = any(v < ty for n, v in enumerate(t) if n != y)
            tie_lower = any(v == ty for n, v in enumerate(t) if n < y)
            kind = "strict" if strictly else ("tie" if tie_lower else "unexpected")
            out["witness"].setdefault(str(d), []).append({"idx": r["idx"], "kind": kind,
                                                          "inherited": bool(st.get("inherited"))})
        strict_nr = False
        for d in range(1, 4):
            st = r["bnb"].get(str(d))
            if st is None or st["verdict"] != "robust":
                continue
            if strict_nr:
                v = {"verdict": "not_robust", "inherited": True, "time_s": 0.0}
            else:
                q = strict.verify(s, y, d, use_bound=True, mode="split", time_limit=limit)
                v = {k: q[k] for k in ("verdict", "time_s", "candidates", "witness")}
                if q["verdict"] == "not_robust":
                    strict_nr = True
            out["strict"].setdefault(str(d), []).append({"idx": r["idx"], **v})
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, f"{key}.json"), "w"), indent=1)
    w = {d: (sum(q["kind"] == "tie" for q in v), len(v)) for d, v in out["witness"].items()}
    sr = {d: (sum(q["verdict"] == "not_robust" for q in v), sum(q["verdict"] == "timeout" for q in v), len(v))
          for d, v in out["strict"].items()}
    print(key, "tie witnesses/NR", w, "strict: NR/timeout/of robust", sr, flush=True)


def summary():
    res = {"note": "witness kinds per Delta (inherited verdicts carry the witness of the smaller budget); strict = "
                   "re-verification of the stored robust verdicts with ties counted as not robust", "nets": {}}
    tot = {}
    for key in MAIN14:
        f = os.path.join(OUT, f"{key}.json")
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        per = {}
        for k, v in d["witness"].items():
            per.setdefault(k, {})["NR"] = len(v)
            per[k]["tie_only"] = sum(q["kind"] == "tie" for q in v)
            per[k]["unexpected"] = sum(q["kind"] == "unexpected" for q in v)
        for k, v in d["strict"].items():
            per.setdefault(k, {})["robust"] = len(v)
            per[k]["strict_not_robust"] = sum(q["verdict"] == "not_robust" for q in v)
            per[k]["strict_timeout"] = sum(q["verdict"] == "timeout" for q in v)
        fl = os.path.join(OUT, f"lenient_{key}.json")
        if os.path.exists(fl):
            for k, v in json.load(open(fl))["lenient"].items():
                per.setdefault(k, {})["lenient_robust"] = sum(q["verdict"] == "robust" for q in v)
                per[k]["lenient_timeout"] = sum(q["verdict"] == "timeout" for q in v)
        res["nets"][key] = per
        for k, v in per.items():
            t = tot.setdefault(k, {})
            for a, b in v.items():
                t[a] = t.get(a, 0) + b
    res["total"] = tot
    json.dump(res, open(os.path.join(RESULTS, "ties.json"), "w"), indent=1)
    print(json.dumps(tot, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    elif sys.argv[1] == "lenient":
        for k in sys.argv[2:]:
            run_lenient(k)
    else:
        for k in sys.argv[1:]:
            run(k)
