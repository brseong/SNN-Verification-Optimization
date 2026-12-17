import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "NotoSansCJK-Regular" in f: fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "Noto Sans CJK KR"
plt.rcParams["axes.unicode_minus"] = False
INK, SEC, UP, LO, GRID = "#191919", "#666666", "#f47230", "#257de0", "#e6e6e6"
l, u, tlo, thi, w, th, delta = 2, 4, 2, 4, 1.0, 0.5, 1
dlo, dhi = tlo - u, thi - l
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150)
for a in ax:
    a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    for s in ("left", "bottom"): a.spines[s].set_color(SEC)
    a.tick_params(colors=SEC)

# (a) step sandwiched in d
a = ax[0]; d = np.arange(dlo, dhi + 1); x = np.linspace(dlo, dhi, 100)
a.plot(x, (x - dlo) / (-dlo), color=UP, lw=2); a.plot(x, (x + 1) / (dhi + 1), color=LO, lw=2)
a.scatter(d, (d >= 0).astype(float), color=INK, s=60, zorder=3, edgecolor="white", linewidth=2)
a.text(-1.95, 1.22, "위쪽 직선\n(d − d_lo) / (−d_lo)", color=INK, fontsize=10)
a.text(0.75, 0.12, "아래쪽 직선\n(d + 1) / (d_hi + 1)", color=INK, fontsize=10)
a.text(1.0, 0.82, "계단 (정수점)", color=INK, ha="center", fontsize=10)
a.set_xticks(d); a.set_ylim(-0.45, 1.6); a.set_xlabel("d = τ − s  (시각 차이)", color=SEC)
a.set_title("① 계단을 직선 둘 사이에 끼움", loc="left", color=INK, fontsize=12)

# (b) voltage over time for s = 3
a = ax[1]; s = 3; tau = np.arange(tlo, thi + 1); x = np.linspace(tlo, thi, 100)
Vu = w * (x - s - dlo) / (-dlo); Vl = w * (x - s + 1) / (dhi + 1)
a.plot(x, Vu, color=UP, lw=2); a.plot(x, Vl, color=LO, lw=2)
a.axhline(th, color=SEC, lw=1.2, ls=(0, (4, 3)))
a.scatter(tau, w * (tau >= s), color=INK, s=60, zorder=3, edgecolor="white", linewidth=2)
tu = s + dlo + (-dlo) * th / w; tl = s - 1 + (dhi + 1) * th / w
a.scatter([tu], [th], color=UP, s=70, zorder=4, edgecolor="white", linewidth=2)
a.scatter([tl], [th], color=LO, s=70, zorder=4, edgecolor="white", linewidth=2)
a.text(2.22, th + 0.03, "문턱 θ = 0.5", color=SEC, fontsize=10)
a.annotate("전위 상한이 θ에 닿음\nτ = 2  →  T ≥ 3", (tu, th), (2.02, -0.33), color=INK, fontsize=10,
           arrowprops=dict(arrowstyle="-", color=SEC, lw=0.8))
a.annotate("전위 하한이 θ에 닿음\nτ = 3.5  →  T ≤ 5.5", (tl, th), (3.15, -0.33), color=INK, fontsize=10,
           arrowprops=dict(arrowstyle="-", color=SEC, lw=0.8))
a.text(3.5, 1.05, "실제 전위 V(τ)", color=INK, ha="center", fontsize=10)
a.set_xticks(tau); a.set_ylim(-0.4, 1.3); a.set_xlabel("τ  (시각, 입력 s = 3 인 경우)", color=SEC)
a.set_title("② 전위 직선이 문턱에 닿는 시각을 품", loc="left", color=INK, fontsize=12)

# (c) firing time vs input time
a = ax[2]; ss = np.arange(l, u + 1); x = np.linspace(l, u, 50)
a.plot(x, delta + x + dlo + (-dlo) * th / w, color=LO, lw=2)
a.plot(x, delta + x - 1 + (dhi + 1) * th / w + 1, color=UP, lw=2)
a.scatter(ss, ss + delta, color=INK, s=60, zorder=3, edgecolor="white", linewidth=2)
a.text(u + 0.06, u + 2.5, "상한  s + 2.5", color=INK, va="center", fontsize=10)
a.text(u + 0.06, u + 1, "실제  T = s + 1", color=INK, va="center", fontsize=10)
a.text(u + 0.06, u, "하한  s", color=INK, va="center", fontsize=10)
a.set_xticks(ss); a.set_xlim(l - 0.15, u + 1.0); a.set_xlabel("s  (입력 시각)", color=SEC)
a.set_ylabel("T  (발화 시각)", color=SEC)
a.set_title("③ 입력 시각에 대한 발화 시각 평면", loc="left", color=INK, fontsize=12)

fig.suptitle("입력 1개 예시:  s ∈ [2, 4],  창 τ ∈ [2, 4],  w = 1,  θ = 0.5,  δ = 1", x=0.012, ha="left",
             color=INK, fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig("if_plane_example.png", facecolor="white")
