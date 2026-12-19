import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "NotoSansCJK-Regular" in f: fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "Noto Sans CJK KR"; plt.rcParams["axes.unicode_minus"] = False
INK, SEC, UP, LO, GRID, FAM = "#191919", "#666666", "#f47230", "#257de0", "#e6e6e6", "#9c9c9c"
w, l, u, N, tlo, thi = 1.0, 3, 5, 8, 2, 6
step = lambda t, s: w * (np.asarray(t) >= s)
ti = np.arange(0, N + 1)
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), dpi=150)
for a in ax:
    a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    for s in ("left", "bottom"): a.spines[s].set_color(SEC)
    a.tick_params(colors=SEC); a.set_xticks(ti); a.set_xlim(-0.3, N + 0.3); a.set_ylim(-0.45, 1.6)
    a.set_yticks([0, 1]); a.set_yticklabels(["0", "w"]); a.set_xlabel("τ  (시각)", color=SEC)
def family(a, ss, styles):
    for s, ls in zip(ss, styles):
        x = np.array([0, s, s, N]); a.plot(x, [0, 0, w, w], color=INK if len(ss) < 3 else FAM, lw=1.6, ls=ls)
def seg(a, p, q, color, x0, x1, ls="-"):
    m = (q[1] - p[1]) / (q[0] - p[0]); x = np.array([x0, x1]); a.plot(x, p[1] + m * (x - p[0]), color=color, lw=2.2, ls=ls)
    return lambda t: p[1] + m * (np.asarray(t, float) - p[0])
dot = dict(s=55, zorder=4, edgecolor="white", linewidth=2)

a = ax[0]; family(a, (3, 4, 5), ("-", "-", "-"))
fu = seg(a, (0, 0), (l, w), UP, 0, 4.6); fl = seg(a, (u, 0), (N, w), LO, 3.7, N)
for s in (3, 4, 5): assert all(fu(ti) >= step(ti, s) - 1e-12) and all(fl(ti) <= step(ti, s) + 1e-12)
a.scatter([0, l], [0, w], color=UP, **dot); a.scatter([u, N], [0, w], color=LO, **dot)
a.text(0.1, 1.1, "상한\n(0, 0) → (T_lo, w)", color=INK, fontsize=10)
a.text(6.15, 0.12, "하한\n(T_hi, 0) → (T, w)", color=INK, fontsize=10)
a.text(5.3, 1.25, "회색: 입력이 3, 4, 5 에\n올 때의 기여", color=SEC, fontsize=10)
a.set_title("① 말씀하신 직선\n시간축 전체에서 성립", loc="left", color=INK, fontsize=12)

a = ax[1]; a.axvspan(tlo, thi, color="#f6f6f6", lw=0, zorder=0); family(a, (3, 4, 5), ("-", "-", "-"))
fu = seg(a, (tlo, 0), (l, w), UP, tlo, 3.55); fl = seg(a, (u, 0), (thi, w), LO, 4.6, thi)
tw = np.arange(tlo, thi + 1)
for s in (3, 4, 5): assert all(fu(tw) >= step(tw, s) - 1e-12) and all(fl(tw) <= step(tw, s) + 1e-12)
a.scatter([tlo, l], [0, w], color=UP, **dot); a.scatter([u, thi], [0, w], color=LO, **dot)
a.text(0.05, 1.15, "상한\n(τ_lo, 0) → (T_lo, w)", color=INK, fontsize=10)
a.text(6.2, 0.3, "하한\n(T_hi, 0) → (τ_hi, w)", color=INK, fontsize=10)
a.text(6.2, 1.2, "음영: 창 (τ = 2 … 6)\n이 안에서만 성립", color=SEC, fontsize=10)
a.set_title("② 고정점을 뒤 뉴런의 창 끝으로 옮김\n기울기가 가팔라져 더 붙음", loc="left", color=INK, fontsize=12)

a = ax[2]; a.axvspan(tlo, thi, color="#f6f6f6", lw=0, zorder=0)
c, c2 = u - tlo, thi - l
for s, ls in ((3, "-"), (5, (0, (5, 2)))):
    family(a, (s,), (ls,))
    fu = seg(a, (s - c, 0), (s, w), UP, max(tlo, s - c), min(thi, s + 1.6), ls)
    fl = seg(a, (s, 0), (s + c2, w), LO, max(tlo, s - 1.2), thi, ls)
    for s2 in (s,): assert all(fu(tw) >= step(tw, s2) - 1e-12) and all(fl(tw) <= step(tw, s2) + 1e-12)
for s in (3, 4, 5):   # validity for every admissible input time
    assert all(w * (tw - s + c) / c >= step(tw, s) - 1e-12) and all(w * (tw - s) / c2 <= step(tw, s) + 1e-12)
a.text(0.0, 1.22, "실선: 입력이 3 에 올 때\n파선: 입력이 5 에 올 때", color=INK, fontsize=10)
a.text(6.25, 1.25, "상한 (주황)\n기울기 w / (u − τ_lo)", color=INK, fontsize=10)
a.text(6.25, 0.1, "하한 (파랑)\n기울기 w / (τ_hi − l)", color=INK, fontsize=10)
a.text(0.0, 0.42, "입력 시각을 따라\n옆으로 밀림", color=SEC, fontsize=10)
a.set_title("③ 평행 이동형 (CROWN용)\n기울기 고정, 입력 시각 s 가 식에 남음", loc="left", color=INK, fontsize=12)
fig.text(0.01, 0.955, "입력 하나의 기여  w·𝟙[s ≤ τ],   입력 구간 [T_lo, T_hi] = [3, 5],   종료 T = 8,   뒤 뉴런의 창 [τ_lo, τ_hi] = [2, 6]".replace("𝟙", "1"), color=INK, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig("three_lines.png", facecolor="white")
