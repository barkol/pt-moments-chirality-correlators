"""Figure 5 (drawing layer only): reads figures/data/fig5_hardware.npz (created by fig5_hardware_data.py if missing) and writes
figures/fig5_hardware.pdf. Layout 2x3: (a) N(theta), (b) C3, C4 for 2x2, (c) Werner | (d) control states,
(e) Werner thresholds, (f) A/B test of DD."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "code"))
from repo_paths import fig_out
import figstyle as F
F.apply()
import matplotlib.pyplot as plt
import fig5_hardware_data as figdata
D = figdata.main()
fig = plt.figure(figsize=(F.W_MAIN, 4.6), layout="constrained")
fig.get_layout_engine().set(h_pad=0.12, w_pad=0.06)
gs = fig.add_gridspec(3, 1, height_ratios=[0.09, 1, 1.45])
aL = fig.add_subplot(gs[0]); aL.axis("off")
g1 = gs[1].subgridspec(1, 3); g2 = gs[2].subgridspec(1, 3, width_ratios=[1.45, 1.2, 1.0])
a, b, c = [fig.add_subplot(g1[0, i]) for i in range(3)]
d, e, f = [fig.add_subplot(g2[0, i]) for i in range(3)]
C22, C23, CC3, CC4, BK = F.SYS22, F.SYS23, F.C3, F.C4, F.INK
ms = 3.2; ebk = dict(elinewidth=0.7, capsize=1.3, capthick=0.6, lw=0)
th = np.linspace(0, 90, 400)
# (a)
a.plot(th, np.sin(np.radians(th)) / 2, color=BK, lw=1.0, zorder=1, label="theory")
for sysn, col, mk, dx, lab in (("22", C22, "o", -2.2, r"$2\times2$"), ("23", C23, "s", 0.0, r"$2\times3$")):
    t = D[f"n{sysn}_theta"]; y = D[f"n{sysn}_N"]
    a.errorbar(t + dx, y, yerr=np.vstack([y - D[f"n{sysn}_lo"], D[f"n{sysn}_hi"] - y]), fmt=mk, ms=ms, color=col, mec=BK, mew=0.4, zorder=4, label=lab, **ebk)
    cc = D[f"n{sysn}_ctl"]
    a.errorbar([cc[0] + dx], [cc[1]], yerr=[[cc[1] - cc[2]], [cc[3] - cc[1]]], fmt="D", ms=ms - 0.4, color=col, mec=BK, mew=0.8, zorder=5, **ebk)
a.plot(np.r_[D["lb_23_theta"], D["n23_ctl"][0]] + 2.4, np.r_[D["lb_23_N"], D["lb_23_ctl"]], "^", ms=ms + 0.3, mfc="white", mec=BK, mew=1.0, ls="none", zorder=5)
a.plot([], [], "^", ms=ms + 0.3, mfc="white", mec=BK, mew=1.0, label="95\\% lower bound")
a.plot([], [], "D", ms=ms - 0.4, mfc=F.GREY, mec=BK, mew=0.5, label="control")
a.set_xlim(-5, 97); a.set_ylim(-0.04, 0.6); a.set_xticks([0, 30, 60, 90]); a.set_yticks([0, 0.25, 0.5])
a.set_xlabel(r"$\theta$ (deg)"); a.set_ylabel(r"$\mathcal{N}(\hat\rho)$")
hA, lA = a.get_legend_handles_labels(); aL.legend(hA, lA, loc="center", ncol=5, frameon=False, columnspacing=1.1, handletextpad=0.3, borderaxespad=0)
# (b)
s2 = np.sin(np.radians(th)) ** 2
b.plot(th, -0.75 * s2, color=CC3, lw=1.0); b.plot(th, -s2 * (1 - s2 / 4), color=CC4, lw=1.0, ls="--")
t = D["c34_dd_theta"]
b.errorbar(t - 1, D["c34_dd_C3"], yerr=D["c34_dd_C3err"], fmt="o", ms=ms, color=CC3, mec=BK, mew=0.4, zorder=4, label=r"$C_3$", **ebk)
b.errorbar(t + 1, D["c34_dd_C4"], yerr=D["c34_dd_C4err"], fmt="s", ms=ms, color=CC4, mec=BK, mew=0.4, zorder=4, label=r"$C_4$", **ebk)
b.axhline(0, color=F.GREY, lw=0.5); b.set_xlim(-4, 94); b.set_ylim(-0.85, 0.08)
b.set_xticks([0, 30, 60, 90]); b.set_yticks([-0.75, -0.5, -0.25, 0]); b.set_yticklabels([r"$-0.75$", r"$-0.5$", r"$-0.25$", r"$0$"])
b.set_xlabel(r"$\theta$ (deg)"); b.set_ylabel(r"$C_k$, $2\times2$"); b.legend(loc="lower left", borderaxespad=0.1, labelspacing=0.15)
# (c)
p = D["W_dd_C3_p"]
c.plot(p, -0.75 * p ** 3, color=BK, lw=1.0, ls=":", label="theory")
c.plot(D["W_nodd_C3_p"], D["W_nodd_C3"], color=F.GREY, lw=1.1, ls=(0, (4, 1.5, 1, 1.5, 1, 1.5)), label=r"$C_3$, no DD")
for q, col, ls, lab in (("C3", CC3, "-", r"$C_3$"), ("C4", CC4, "--", r"$C_4$")):
    c.fill_between(p, D[f"W_dd_{q}_lo"], D[f"W_dd_{q}_hi"], color=col, alpha=0.25, lw=0)
    c.plot(p, D[f"W_dd_{q}"], color=col, lw=1.4, ls=ls, label=lab)
c.axhline(-1 / 36, color=CC3, lw=0.8, ls="-."); c.axhline(-1 / 27, color=CC4, lw=0.9, ls=(0, (1, 1.2)))
c.axvline(1 / 3, color=F.GREY, lw=0.5); c.set_xlim(0, 0.6); c.set_ylim(-0.32, 0.06)
c.set_xticks([0, 0.2, 0.4, 0.6]); c.set_yticks([-0.2, -0.1, 0]); c.set_yticklabels([r"$-0.2$", r"$-0.1$", r"$0$"])
c.set_xlabel(r"$p$"); c.set_ylabel(r"$C_k$, Werner")
h, l = c.get_legend_handles_labels(); o = [l.index(x) for x in ("theory", r"$C_3$", r"$C_4$", r"$C_3$, no DD")]
c.legend([h[i] for i in o], [l[i] for i in o], loc="lower left", borderaxespad=0.1, labelspacing=0.15, handlelength=1.6, ncol=2, columnspacing=0.8)
# (d) controls
S = lambda k: D["s_" + k]
n = len(S("ctl_N")); y = np.arange(n)[::-1]
short = []
for s_, chi, dof in zip(S("ctl_label"), S("ctl_chi2"), S("ctl_dof")):
    s_ = str(s_).replace("without DD", "no DD").replace("with DD", "DD").replace("family CNOT", "CNOT").replace("2x2", r"2$\times$2").replace("2x3", r"2$\times$3").replace(", ", " ", 1)
    short.append(s_ + "\n" + rf"$\chi^2\!/\nu={chi:.1f}/{int(dof)}$")
IN, OUT = F.T(0.50), F.T(0.70)
d.axvline(float(S("N_ideal_ctl")), color=BK, ls=":", lw=1.0)
for i in range(n):
    col = IN if bool(S("ctl_crit95")[i]) else OUT
    d.errorbar(S("ctl_N")[i], y[i], xerr=[[S("ctl_N")[i] - S("ctl_lo")[i]], [S("ctl_hi")[i] - S("ctl_N")[i]]], fmt="none", ecolor=BK, elinewidth=0.9, capsize=1.8)
    d.plot(S("ctl_N")[i], y[i], "o", ms=4.6, mfc=(col if bool(S("ctl_crit_test")[i]) else "white"), mec=BK, mew=0.9, zorder=5)
d.set_yticks(y); d.set_yticklabels(short, linespacing=1.0, fontsize=8); d.set_xlim(0.40, 0.50); d.set_xticks([0.4, 0.45, 0.5]); d.set_xticklabels([r"$0.40$", r"$0.45$", r"$0.50$"])
d.set_ylim(-0.6, n + 1.1); d.set_xlabel(r"$\mathcal{N}(\hat\rho)$, 95\%")
d.plot([], [], "o", mfc=IN, mec=BK, ms=4.6, label="ideal inside"); d.plot([], [], "o", mfc=OUT, mec=BK, ms=4.6, label="outside")
d.plot([], [], "o", mfc="white", mec=BK, ms=4.6, label="fails test crit.")
d.legend(loc="upper left", borderaxespad=0.1, ncol=3, columnspacing=0.5, handletextpad=0.2, bbox_to_anchor=(-0.04, 1.0))
# (e) Werner thresholds
x = np.arange(3)
nm = [t_ + "\n" + rf"${100 * S('wer_fa3')[i]:.0f}$/${100 * S('wer_fa4')[i]:.0f}$" for i, t_ in enumerate(["prod.", "Bell", "tomo."])]
e.axhline(float(S("wer_ideal_p3")), color=CC3, ls=":", lw=1.1); e.axhline(float(S("wer_ideal_p4")), color=CC4, ls=":", lw=1.1)
e.errorbar(x - 0.12, S("wer_p3"), yerr=S("wer_p3_sd"), fmt="o", color=CC3, mec=BK, mew=0.4, ms=4.2, capsize=1.8, label=r"$|C_3|>1/36$")
e.errorbar(x + 0.12, S("wer_p4"), yerr=S("wer_p4_sd"), fmt="s", color=CC4, mec=BK, mew=0.4, ms=4.0, capsize=1.8, label=r"$|C_4|>1/27$")
e.set_xticks(x); e.set_xticklabels(nm); e.set_xlim(-0.55, 2.55); e.set_ylim(0.2, 0.84); e.set_ylabel(r"threshold $p$")
e.set_xlabel("calibr.; false alarm (\\%) $C_3$/$C_4$"); e.legend(loc="upper right", borderaxespad=0.1, labelspacing=0.15)
# (f) A/B test of DD
xs = [0, 1, 3, 4]; vals = [S("ab_G3_A"), S("ab_G3_B"), S("ab_S3_A"), S("ab_S3_B")]; sdB = float(S("ab_G3_B")[1])
f.axhspan(-2 * sdB, 2 * sdB, color=F.FAINT, zorder=0); f.axhline(0, color=BK, lw=0.6)
for xx, v, cl, mk in zip(xs, vals, [F.GREY, F.T(0.30), F.GREY, F.T(0.30)], ["o", "s", "o", "s"]):
    f.errorbar(xx, v[0], yerr=v[1], fmt=mk, color=cl, ms=4.4, capsize=1.8, mec=BK, mew=0.5)
f.set_xticks(xs); f.set_xticklabels(["A", "B", "A", "B"]); f.set_xlim(-0.7, 4.7); f.set_ylim(-0.04, 0.30)
f.text(0.5, 0.272, r"$G$", ha="center"); f.text(3.5, 0.272, r"$S$", ha="center")
f.set_xlabel("A: no DD\nB: DD"); f.set_ylabel(r"$\mu_3$ ratio stat. ($\pm1\sigma$)")
F.place_rows(fig, [[(a, "(a)"), (b, "(b)"), (c, "(c)")], [(d, "(d)"), (e, "(e)"), (f, "(f)")]])
fig.savefig(fig_out("fig5_hardware.pdf")); print("wrote", fig_out("fig5_hardware.pdf"))
