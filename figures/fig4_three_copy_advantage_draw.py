"""Figure 4 (drawing layer only): reads figures/data/fig4_three_copy_advantage.npz (created by fig4_three_copy_advantage_data.py
if missing) and writes figures/fig4_three_copy_advantage.pdf."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "code"))
from repo_paths import fig_out
import figstyle as F
F.apply()
import matplotlib.pyplot as plt
import fig4_three_copy_advantage_data as figdata
D = figdata.main()
fig = plt.figure(figsize=(F.W_MAIN, 4.6), layout="constrained")
fig.get_layout_engine().set(h_pad=0.10, w_pad=0.05)
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.95])
g1 = gs[0].subgridspec(1, 2, width_ratios=[1, 1.25]); g2 = gs[1].subgridspec(1, 3)
a, b = [fig.add_subplot(g1[0, i]) for i in range(2)]
c, d, e = [fig.add_subplot(g2[0, i]) for i in range(3)]
x = D["sin_theta"]; g = lambda n: D["thr_" + n]
a.fill_between(x, g("C3"), g("OPPT3"), where=g("OPPT3") > g("C3"), color=F.SHADE, lw=0, label=r"only $C_3<-1/36$")
a.plot(x, g("ENT"), color=F.INK, lw=1.0, label="entangled")
a.plot(x, g("P3PPT"), color=F.PPT3, ls=":", lw=1.8, label=r"$p_3$-PPT")
a.plot(x, g("OPPT3"), color=F.OPPT, ls="--", lw=1.6, label=r"$p_3$-OPPT")
a.plot(x, g("C3"), color=F.C3, lw=1.5, label=r"$C_3<-1/36$")
a.set_xlabel(r"$\sin\theta$"); a.set_ylabel(r"threshold $q^*$"); a.set_xlim(0.15, 1); a.set_ylim(0.3, 1.22)
a.legend(loc="upper right", ncol=1, borderaxespad=0.2)
ens = list(D["ens"]); lab = ["HS", "Bures", "rank 3", "pure+sep.", "X", "pure+white", "Bell-diag.", "rank 2"]
crit = [("P3PPT", F.PPT3, "...."), ("OPPT3", F.OPPT, "////"), ("C3", F.C3, ""), ("OPPT3|C3", F.COMB, "xxx")]
leg = [r"$p_3$-PPT", r"$p_3$-OPPT", r"$C_3<-1/36$", r"$p_3$-OPPT or $C_3$"]; w = 0.2
for j, (k, col, h) in enumerate(crit):
    b.bar(np.arange(8) + (j - 1.5) * w, D["frac_" + k], w, color=col, hatch=h, edgecolor=F.INK, lw=0.3, label=leg[j])
b.errorbar(D["lj_idx"] + 0.42, D["lj_est"], yerr=D["lj_2sd"], fmt="D", ms=3.4, color=F.INK, mfc="white", mew=0.8, elinewidth=0.7,
           capsize=1.5, ls="none")
b.plot([], [], "D", ms=3.4, color=F.INK, mfc="white", mew=0.8, label=r"optimal $(\mu_2,\mu_3,I_3)$")   # error bars (+-2 sigma) are smaller than the markers; stated in the caption
b.set_xticks(np.arange(8)); b.set_xticklabels(lab, rotation=35, ha="right"); b.set_ylabel(r"detected / entangled (\%)")
b.set_ylim(0, 158); b.set_yticks([0, 20, 40, 60, 80, 100])
b.legend(ncol=2, loc="upper center", columnspacing=0.8, borderaxespad=0.1)
q = D["22_45__q"]; z22 = D["22_45__zC3"]; zp22 = D["22_45__zPP"]; zo22 = D["22_45__zO"]
ok = (z22 >= 5) & (zo22 > -1)
assert ok.any() and np.all(np.diff(np.where(ok)[0]) == 1)
for ax in (c, d, e):
    ax.axvspan(q[ok].min() - 0.005, q[ok].max() + 0.005, color=F.SHADE, lw=0, zorder=0)
s = D["22_45__sC3"]; C3 = D["22_45__C3"]
c.fill_between(q, C3 - s, C3 + s, color=F.C3, alpha=0.3, lw=0)
c.plot(q, C3, color=F.C3, marker="o", ms=2.2, lw=1.1, label="hardware")
c.plot(q, D["22_45__C3_ideal"], color=F.INK, ls=":", lw=1.2, label="ideal")
c.axhline(-1 / 36, color=F.C3, ls="--", lw=1.1, label=r"$-1/36$")
c.plot(q, -3 * q * (1 - q) ** 2 / 16, color=F.GREY, ls="-.", lw=1.2, label=r"$-3q(1-q)^2/16$")
c.set_xlabel(r"$q$"); c.set_ylabel(r"$C_3(\rho_q)$, $2\times2$"); c.set_ylim(-0.105, 0.034)
c.set_xticks([0.4, 0.5, 0.6]); c.set_yticks([-0.1, -0.05, 0]); c.set_yticklabels([r"$-0.1$", r"$-0.05$", r"$0$"])
c.legend(loc="upper left", borderaxespad=0.15, ncol=1, handlelength=1.3)
for ax, z, zp, zo, ttl in ((d, z22, zp22, zo22, r"$2\times2$"), (e, D["23_45__zC3"], D["23_45__zPP"], D["23_45__zO"], r"$2\times3$")):
    ax.plot(q, z, color=F.C3, lw=1.6, label=r"$C_3$, $-1/36$")
    ax.plot(q, zp, color=F.C3, lw=1.4, ls="-.", label=r"$C_3$, pseudo-pure bound")
    ax.plot(q, -zo, color=F.OPPT, lw=1.6, ls="--", label=r"$p_3$-OPPT")
    ax.axhline(5, color=F.INK, lw=0.6, ls=":"); ax.axhline(0, color=F.GREY, lw=0.5)
    ax.set_xlabel(r"$q$"); ax.set_ylim(-5, 21); ax.set_xlim(q[0], q[-1]); ax.set_title(ttl, pad=2)
    ax.set_xticks([0.4, 0.5, 0.6]); ax.set_yticks([-5, 0, 5, 10]); ax.set_yticklabels([r"$-5$", r"$0$", r"$5$", r"$10$"])
d.set_ylabel(r"significance ($\sigma$)")
d.legend(loc="upper left", borderaxespad=0.15, handlelength=1.3)
F.place_rows(fig, [[(a, "(a)"), (b, "(b)")], [(c, "(c)"), (d, "(d)"), (e, "(e)")]])
fig.savefig(fig_out("fig4_three_copy_advantage.pdf")); print("wrote", fig_out("fig4_three_copy_advantage.pdf"))
