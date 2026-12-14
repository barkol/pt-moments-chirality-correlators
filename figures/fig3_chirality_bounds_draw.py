"""Figure 3 (drawing layer only): reads figures/data/fig3_chirality_bounds.npz (created by fig3_chirality_bounds_data.py if missing)
and writes figures/fig3_chirality_bounds.pdf."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "code"))
from repo_paths import fig_out
import figstyle as F
import fig3_chirality_bounds_data as figdata
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
F.apply()
d = figdata.main()
BL, OR, BK = F.C3, F.C4, F.INK            # BL: colour of C3, OR: colour of C4
fig = plt.figure(figsize=(F.W_MAIN, 3.25), layout="constrained")
fig.get_layout_engine().set(h_pad=0.10, w_pad=0.05)
gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 0.62])
YL = (2e-3, 4.0)   # head room for the legend of (b) and the Bell label of (a)
ROWS = {0: [], 1: []}
def logticks(ax):
    ax.set_yticks([0.01, 0.1, 1]); F.plain(ax, "y"); ax.minorticks_off(); ax.set_yticks([0.01, 0.1, 1])
# (a) pure states
ax = fig.add_subplot(gs[0, 0]); ROWS[0].append((ax, "(a)"))
ax.plot(d["N"], -d["C4_pure"], color=OR, ls="--", label=r"$|C_4| = 4\mathcal{N}^2(1-\mathcal{N}^2)$")
ax.plot(d["N"], -d["C3_pure"], color=BL, label=r"$|C_3| = 3\mathcal{N}^2$")
ax.axhline(float(d["bound4"]), color=OR, ls=":", lw=1.0); ax.axhline(float(d["bound3"]), color=BL, ls=":", lw=1.0)
ax.text(0.01, float(d["bound4"]) * 1.12, r"$1/27$", color=OR, ha="left", va="bottom")
ax.text(0.01, float(d["bound3"]) * 0.88, r"$1/36$", color=BL, ha="left", va="top")
ax.plot([0.5], [0.75], "o", color=BK, ms=3); ax.annotate(r"Bell: $3/4$", (0.5, 0.75), xytext=(0.27, 1.6), ha="center", arrowprops=dict(arrowstyle="-", lw=0.6, color=BK))
ax.set_yscale("log"); ax.set_xlim(0, 0.5); ax.set_ylim(*YL); logticks(ax)
ax.set_xlabel(r"negativity $\mathcal{N}$ (pure two-qubit)"); ax.set_ylabel(r"chirality correction")
ax.legend(loc="lower right")
# (b) Werner
ax = fig.add_subplot(gs[0, 1]); ROWS[0].append((ax, "(b)"))
ax.axvspan(float(d["p_ent"]), 1, color=F.SHADE, zorder=0)
ax.plot(d["p"], -d["C_werner"], color=BK, label=r"$|C_3| = |C_4| = \tfrac{3}{4}p^3$")
ax.axhline(float(d["bound4"]), color=OR, ls=":", lw=1.0); ax.axhline(float(d["bound3"]), color=BL, ls=":", lw=1.0)
ax.plot([float(d["p_thr3"])], [float(d["bound3"])], "o", color=BL, ms=4.5, mec=BK, mew=0.5, label=r"$|C_3|>1/36$: $p>1/3$")
ax.plot([float(d["p_thr4"])], [float(d["bound4"])], "s", color=OR, ms=4.5, mec=BK, mew=0.5, label=r"$|C_4|>1/27$: $p>{:.2f}$".format(float(d['p_thr4'])))
ax.text(0.97, 2.6e-3, r"entangled", ha="right", va="bottom", color="#555555")
ax.set_yscale("log"); ax.set_xlim(0, 1); ax.set_ylim(*YL); logticks(ax); ax.set_yticklabels([])
ax.set_xlabel(r"Werner mixing $p$"); ax.legend(loc="upper left")
# (c) status of the bounds
ax = fig.add_subplot(gs[1, :]); ROWS[1].append((ax, "(c)"))
cols = [r"$2{\times}2$", r"$2{\times}3$", r"$3{\times}3$", r"$2{\times}d,\ d\geq 4$", r"$d{\times}d,\ d\geq 4$"]
rows = [r"$|C_3|\leq 1/36$", r"$|C_4|\leq 1/27$"]
P, C, K = "p", "c", "k"
stat = [[(P, r"proved"), (C, r"$\delta<1.0004{\times}10^{-6}$"), (C, r"$\delta<{:.2f}{{\times}}10^{{-5}}$".format(float(d['delta_C3_33']) * 1e5)), (K, r"numerics to $2{\times}8$"), (K, r"numerics to $5{\times}5$")],
        [(P, r"proved"), (C, r"$\delta<{:.2f}{{\times}}10^{{-8}}$".format(float(d['delta_C4_23']) * 1e8)), (K, r"numerics"), (K, r"numerics to $2{\times}8$"), (K, r"numerics to $5{\times}5$")]]
fc = {P: F.T(0.12), C: F.T(0.50), K: "white"}; tc = {P: "white", C: BK, K: BK}
for i in range(2):
    for j in range(5):
        s, t = stat[i][j]; y0 = 1 - i
        ax.add_patch(Rectangle((j + 0.03, y0 + 0.04), 0.94, 0.92, fc=fc[s], ec=(BK if s == K else "none"), lw=1.0, hatch=("////" if s == K else None)))
        ax.text(j + 0.5, y0 + 0.5, t, ha="center", va="center", fontsize=8, color=tc[s], bbox=(dict(fc="white", ec="none", pad=1.2) if s == K else None), linespacing=1.05)
ax.set_xlim(0, 5); ax.set_ylim(0, 2); ax.set_xticks(np.arange(5) + 0.5); ax.set_xticklabels(cols, fontsize=8); ax.xaxis.tick_top()
ax.set_yticks([1.5, 0.5]); ax.set_yticklabels(rows, fontsize=8); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xlabel("separable states: \\textbf{blue}: proved, \\textbf{green}: computer-assisted certificate with excess $\\delta$,\n\\textbf{hatched}: conjecture supported only by numerical optimization")
F.place_rows(fig, [ROWS[0], ROWS[1]])
fig.savefig(fig_out("fig3_chirality_bounds.pdf")); print("wrote", fig_out("fig3_chirality_bounds.pdf"))
