import itertools, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "NotoSansCJK-Regular" in f: fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "Noto Sans CJK KR"; plt.rcParams["axes.unicode_minus"] = False
INK, SEC, UP, LO, GRID, FAM = "#191919", "#666666", "#f47230", "#257de0", "#e6e6e6", "#9c9c9c"
w, lo, hi, th = (0.4, 0.4), (1, 2), (3, 4), 0.5
taus = np.arange(0, 7)
V = lambda s: np.array([sum(wi for wi, si in zip(w, s) if si <= t) for t in taus])
fam = [V(s) for s in itertools.product(range(1, 4), range(2, 5))]
env_up, env_lo = np.max(fam, 0), np.min(fam, 0)
assert np.allclose(env_up, V(lo)) and np.allclose(env_lo, V(hi))
fig, ax = plt.subplots(1, 2, figsize=(14, 5.4), dpi=150)
for a in ax:
    a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    for s in ("left", "bottom"): a.spines[s].set_color(SEC)
    a.tick_params(colors=SEC); a.axhline(th, color=SEC, lw=1.2, ls=(0, (4, 3)))
    a.set_xticks(taus[:-1]); a.set_xlim(-0.2, 5.6); a.set_ylim(-0.12, 1.3); a.set_xlabel("τ  (시각)", color=SEC)
    a.set_ylabel("막전위 V", color=SEC); a.text(0.0, th + 0.025, "문턱 θ = 0.5", color=SEC, fontsize=10)
a = ax[0]
for v in fam: a.step(taus, v, where="post", color=FAM, lw=1, alpha=0.6)
a.step(taus, env_up + 0.012, where="post", color=UP, lw=2.2); a.step(taus, env_lo - 0.012, where="post", color=LO, lw=2.2)
a.scatter([2], [0.8], color=UP, s=70, zorder=4, edgecolor="white", linewidth=2)
a.scatter([4], [0.8], color=LO, s=70, zorder=4, edgecolor="white", linewidth=2)
a.text(1.0, 0.95, "상한 함수: τ = 2 에서 처음 넘음\n→ T ≥ 3", color=INK, fontsize=10)
a.text(4.1, 0.56, "하한 함수: τ = 4 에서\n처음 넘음 → T ≤ 5", color=INK, fontsize=10)
a.text(4.15, 0.18, "회색: 가능한 입력\n9가지의 V(τ)", color=SEC, fontsize=10)
a.set_title("생각하신 것: 함수족 전체를 덮는 상한·하한 함수\n결과는 숫자 구간  3 ≤ T ≤ 5  (입력에 무관)", loc="left", color=INK, fontsize=12)
a = ax[1]; x = np.linspace(2, 4, 50); a.set_ylim(-0.12, 1.75)
line = lambda t, s: 0.6 * t - 0.4 * s[0] - 0.2 * s[1] + 0.8
for s, ls in (((3, 2), "-"), ((3, 4), (0, (5, 2)))):
    a.step(taus, V(s), where="post", color=INK, lw=1.6, ls=ls)
    a.plot(x, line(x, s), color=UP, lw=2.2, ls=ls)
    assert all(line(t, s) >= V(s)[t] - 1e-12 for t in (2, 3, 4))
    tc = (th - 0.8 + 0.4 * s[0] + 0.2 * s[1]) / 0.6
    a.scatter([tc], [th], color=UP, s=70, zorder=4, edgecolor="white", linewidth=2)
a.axvspan(2, 4, color="#f6f6f6", lw=0, zorder=0)
a.text(4.08, 1.58, "입력 (3, 2) 의 상한 직선", color=INK, fontsize=10)
a.text(4.08, 1.18, "입력 (3, 4) 의 상한 직선", color=INK, fontsize=10)
a.text(0.0, 1.42, "검은 실선: 입력 (s_A, s_B) = (3, 2) 의 실제 V\n검은 파선: 입력 (3, 4) 의 실제 V", color=INK, fontsize=10)
a.annotate("(3, 2): τ = 2.17 에서 닿음\n→ T ≥ 3.17  (실제 4)", (2.167, th), (0.15, 0.2), color=INK, fontsize=10,
           arrowprops=dict(arrowstyle="-", color=SEC, lw=0.8))
a.annotate("(3, 4): τ = 2.83 에서 닿음\n→ T ≥ 3.83  (실제 5)", (2.833, th), (4.12, 0.2), color=INK, fontsize=10,
           arrowprops=dict(arrowstyle="-", color=SEC, lw=0.8))
a.text(3.0, -0.09, "창 (τ = 2 … 4)", color=SEC, fontsize=10, ha="center")
a.set_title("제가 그린 것: 입력마다 따로 있는 상한 직선 (입력이 바뀌면 평행 이동)\n결과는 입력의 식  T ≥ 1 + (0.4·s_A + 0.2·s_B − 0.3) / 0.6", loc="left", color=INK, fontsize=12)
fig.text(0.012, 0.955, "입력 A: s_A ∈ [1, 3], w = 0.4    입력 B: s_B ∈ [2, 4], w = 0.4    θ = 0.5    (둘 다 와야 발화)", color=INK, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig("envelope_vs_plane.png", facecolor="white")
