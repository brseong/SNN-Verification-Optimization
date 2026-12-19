import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from fractions import Fraction as F
from win import true_T, planes, L
for f in fm.findSystemFonts():
    if "NotoSansCJK-Regular" in f: fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "Noto Sans CJK KR"; plt.rcParams["axes.unicode_minus"] = False
INK, SEC, UP, LO, GRID, BAD, SHADE = "#191919", "#666666", "#f47230", "#257de0", "#e6e6e6", "#dc3c3d", "#f1f1f1"
fig, ax = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
for a in ax.flat:
    a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    for s in ("left", "bottom"): a.spines[s].set_color(SEC)
    a.tick_params(colors=SEC)
dot = dict(s=60, zorder=4, edgecolor="white", linewidth=2)

# ---- case 1: lower bound, terminal clamp
w, lo, hi, th, N = [F(1)], [2], [5], F(9, 10), 5
Tlo, Thi, tlo, thi, out = planes(w, lo, hi, th, N)
S = range(lo[0], hi[0] + 1); T = [true_T(w, (s,), th, N) for s in S]
raw = [L((s,), out["up"], th) for s in S]; Lmax = max(raw); rho = F(Thi - Tlo) / (Lmax - Tlo)
fix = [Tlo + rho * (r - Tlo) for r in raw]
assert all(f <= t for f, t in zip(fix, T)) and any(r > t for r, t in zip(raw, T))
print("case1", T, [float(r) for r in raw], [float(f) for f in fix], tlo, thi, float(rho))
a = ax[0, 0]; s0 = 5; x = np.linspace(tlo, 5.2, 50)
a.axvspan(thi + 0.5, 5.4, color=SHADE, lw=0)
A_, al, B_ = out["up"]; a.plot(x, float(A_) * x - float(al[0]) * s0 + float(B_), color=UP, lw=2)
a.axhline(float(th), color=SEC, lw=1.2, ls=(0, (4, 3)))
taus = np.arange(0, N - 1); a.scatter(taus, [0] * len(taus), color=INK, **dot)
tc = float((th - B_ + al[0] * s0) / A_); a.scatter([tc], [float(th)], color=BAD, **dot)
a.text(0.05, 0.93, "문턱 θ = 0.9", color=SEC, fontsize=10)
a.text(0.05, 0.05, "실제 전위: 끝까지 0 (입력이 안 옴)", color=INK, fontsize=10)
a.text(4.45, 0.5, "종료 뒤\n(시각 없음)", color=SEC, fontsize=10, ha="center")
a.annotate(f"전위 상한이 θ에 닿는 곳\nτ = {tc:.1f}, 마지막 시각 3을 넘음", (tc, float(th)), (2.0, 0.62), color=INK, fontsize=10,
           arrowprops=dict(arrowstyle="-", color=SEC, lw=0.8))
a.set_xlim(-0.2, 5.4); a.set_ylim(-0.12, 1.15); a.set_xlabel("τ  (시각, 입력 s = 5 인 경우)", color=SEC)
a.set_title("하한 쪽 ①  직선이 종료 시각 뒤에서 문턱에 닿음", loc="left", color=INK, fontsize=12)
a = ax[0, 1]; xs = np.array(list(S), float)
a.plot(xs, [float(r) for r in raw], color=LO, lw=2, ls=(0, (2, 2))); a.plot(xs, [float(f) for f in fix], color=LO, lw=2)
a.scatter(xs, T, color=INK, **dot); a.scatter([5], [float(raw[-1])], color=BAD, **dot)
a.axhline(Thi, color=SEC, lw=1, ls=(0, (1, 3)))
a.text(2.05, 5.07, "종료 시각 N = 5", color=SEC, fontsize=10)
a.annotate("푼 식 그대로: 5.7\n실제 5보다 큼 → 틀림", (5, float(raw[-1])), (3.55, 5.75), color=INK, fontsize=10,
           arrowprops=dict(arrowstyle="-", color=SEC, lw=0.8))
a.text(2.9, 4.45, "푼 식  s + 0.7 (점선)", color=INK, fontsize=10, ha="right")
a.text(4.05, 3.2, f"보정한 하한 (실선)\n기울기를 {float(rho):.2f}배로 눌러\n끝점이 5에 닿게 함", color=INK, fontsize=10)
a.text(2.1, 3.25, "실제 T", color=INK, fontsize=10)
a.set_xticks(list(S)); a.set_ylim(2.4, 6.2); a.set_xlabel("s  (입력 시각)", color=SEC); a.set_ylabel("T  (발화 시각)", color=SEC)
a.set_title("하한 쪽 ②  입력 시각에 대한 평면", loc="left", color=INK, fontsize=12)

# ---- case 2: upper bound, below window start
w, lo, hi, th, N = [F(5, 10), F(2, 10)], [2, 1], [2, 3], F(5, 10), 6
Tlo, Thi, tlo, thi, out = planes(w, lo, hi, th, N)
S = range(lo[1], hi[1] + 1); T = [true_T(w, (2, s), th, N) for s in S]
raw = [L((2, s), out["low"], th) + 1 for s in S]; Umin = min(raw); rho = F(Thi - Tlo) / (Thi - Umin)
fix = [Thi - rho * (Thi - r) for r in raw]
assert all(f >= t for f, t in zip(fix, T)) and any(r < t for r, t in zip(raw, T))
print("case2", T, [float(r) for r in raw], [float(f) for f in fix], tlo, thi, float(rho))
a = ax[1, 0]; s0 = 1; x = np.linspace(-0.2, thi, 50)
a.axvspan(-0.4, tlo - 0.5, color=SHADE, lw=0)
A_, al, B_ = out["low"]; a.plot(x, float(A_) * x - float(al[1]) * s0 + float(B_), color=LO, lw=2)
a.axhline(float(th), color=SEC, lw=1.2, ls=(0, (4, 3)))
taus = np.arange(0, thi + 1); V = [float(sum(wi for wi, si in zip(w, (2, s0)) if si <= t)) for t in taus]
a.scatter(taus, V, color=INK, **dot)
tc = float((th - B_ + al[1] * s0) / A_); a.scatter([tc], [float(th)], color=BAD, **dot)
a.text(2.35, 0.455, "문턱 θ = 0.5", color=SEC, fontsize=10)
a.text(0.55, 0.3, "창 앞\n(직선이 성립 안 함)", color=SEC, fontsize=10, ha="center")
a.text(2.5, 0.73, "실제 전위", color=INK, fontsize=10, ha="center")
a.annotate(f"전위 하한이 θ에 닿는 곳\nτ = {tc:.0f}, 창 시작 2보다 앞", (tc, float(th)), (0.1, 0.62), color=INK, fontsize=10,
           arrowprops=dict(arrowstyle="-", color=SEC, lw=0.8))
a.set_xticks(taus); a.set_xlim(-0.4, 3.3); a.set_ylim(-0.08, 0.85); a.set_xlabel("τ  (시각, 입력 s_B = 1 인 경우)", color=SEC)
a.set_title("상한 쪽 ①  직선이 창 시작 전에서 문턱에 닿음", loc="left", color=INK, fontsize=12)
a = ax[1, 1]; xs = np.array(list(S), float)
a.plot(xs, [float(r) for r in raw], color=UP, lw=2, ls=(0, (2, 2))); a.plot(xs, [float(f) for f in fix], color=UP, lw=2)
a.scatter(xs, T, color=INK, **dot); a.scatter([1], [float(raw[0])], color=BAD, **dot)
a.annotate("푼 식 그대로: 2\n실제 3보다 작음 → 틀림", (1, float(raw[0])), (1.25, 1.95), color=INK, fontsize=10,
           arrowprops=dict(arrowstyle="-", color=SEC, lw=0.8))
a.text(2.45, 3.2, "푼 식  s_B + 1 (점선)", color=INK, fontsize=10)
a.text(1.05, 3.75, f"보정한 상한 (실선)\n기울기를 {float(rho):.2f}배로 눌러\n끝점 4에서 만나게 함", color=INK, fontsize=10)
a.text(2.04, 2.8, "실제 T", color=INK, fontsize=10)
a.set_xticks(list(S)); a.set_ylim(1.7, 4.4); a.set_xlabel("s_B  (입력 B의 시각)", color=SEC); a.set_ylabel("T  (발화 시각)", color=SEC)
a.set_title("상한 쪽 ②  입력 시각에 대한 평면", loc="left", color=INK, fontsize=12)
fig.text(0.012, 0.975, "위: 입력 1개, s ∈ [2, 5], w = 1, θ = 0.9, 종료 N = 5", color=INK, fontsize=12)
fig.text(0.012, 0.487, "아래: 입력 A (시각 2 고정, w = 0.5) + 입력 B (s_B ∈ [1, 3], w = 0.2), θ = 0.5", color=INK, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=4.5)
fig.savefig("if_window_clip.png", facecolor="white")
