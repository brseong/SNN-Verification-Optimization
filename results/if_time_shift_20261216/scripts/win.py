import itertools, numpy as np
from fractions import Fraction as F
def true_T(w, s, th, N, dl=1):
    for tau in range(N - dl):
        if sum(wi for wi, si in zip(w, s) if si <= tau) > th: return tau + dl
    return N
def planes(w, lo, hi, th, N, dl=1):
    """returns T_lo,T_hi and (A, alphas, B) for upper/lower voltage lines; None if no slope"""
    Ts = [true_T(w, s, th, N, dl) for s in itertools.product(*[range(a, b + 1) for a, b in zip(lo, hi)])]
    Tlo, Thi = min(Ts), max(Ts)
    tlo, thi = Tlo - dl, min(Thi - dl, N - dl - 1)
    out = {}
    for side in ("up", "low"):
        A = B = F(0); al = []
        for wi, l, u in zip(w, lo, hi):
            wi = F(wi)
            if u <= tlo: B += wi; al.append(F(0)); continue
            if l > thi: al.append(F(0)); continue
            use_upper = (wi > 0) == (side == "up")
            if use_upper:   # (tau - s + u - tlo)/(u - tlo)
                den = F(u - tlo); c = F(u - tlo)
            else:           # (tau - s + 1)/(thi - l + 1)
                den = F(thi - l + 1); c = F(1)
            a = wi / den; A += a; al.append(a); B += a * c
        out[side] = (A, al, B)
    return Tlo, Thi, tlo, thi, out
def L(s, pl, th, dl=1):
    A, al, B = pl; return dl + (F(th) - B + sum(a * x for a, x in zip(al, s))) / A
if __name__ == "__main__":
    rng = np.random.default_rng(0); found = 0
    for trial in range(20000):
        n = 2; N = 6
        w = [F(int(x), 10) for x in rng.integers(-12, 13, n)]
        lo = [int(x) for x in rng.integers(0, 4, n)]; hi = [l + int(x) for l, x in zip(lo, rng.integers(0, 3, n))]
        th = F(5, 10)
        if 0 in w: continue
        Tlo, Thi, tlo, thi, out = planes(w, lo, hi, th, N)
        if Tlo == Thi or out["low"][0] <= 0: continue
        bad = []
        for s in itertools.product(*[range(a, b + 1) for a, b in zip(lo, hi)]):
            U = L(s, out["low"], th) + 1; T = true_T(w, s, th, N)
            if U < T: bad.append((s, T, float(U)))
        if bad:
            found += 1
            print([float(x) for x in w], lo, hi, "T", Tlo, Thi, "win", tlo, thi, bad[:4])
            if found > 12: break
    print("found", found)
