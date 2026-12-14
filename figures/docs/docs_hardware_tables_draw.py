"""Figures of docs/additional_results.pdf that display hardware tables: pseudo-pure MLE (no DD and DD), chirality corrections,
calibration transfer, Werner thresholds, three-copy demonstration scan. Width = text width, scale 1:1, fonts >= 7 pt.
Drawing layer only: reads figures/data/docs_hardware_tables.npz (docs_tables_data.py builds it from data/tables/*.csv).
Usage: python figures/docs/docs_hardware_tables_draw.py [pseudopure c3c4 transfer werner demoscan]  (no argument: all).
Output: docs/figures/<name>.pdf (or /docs/figures/ when REPRO_OUTPUT is set)."""
import os, sys, re
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "code"))
from repo_paths import REPO
import figstyle as F, paneltags_rows as pt
import docs_tables_data
import matplotlib.pyplot as plt
F.apply()
import matplotlib.pyplot as plt
plt.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8})   # labels with subscripts: 8 pt, so that the subscripts are 6 pt
W = F.W_SI
d = docs_tables_data.hardware()
OUTDIR = Path(os.environ["REPRO_OUTPUT"]) / "docs" / "figures" if os.environ.get("REPRO_OUTPUT") else REPO / "docs" / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)
BL, OR, GR, SK, PU, YE, BK, GY = F.T(0.30), F.T(0.70), F.INK, F.T(0.50), F.T(0.88), F.T(0.12), F.INK, F.GREY   # BL: family / 2x2, OR: products / control, GR: no transfer term / predicted (black)
FS = 8
def save(fig, name):
    pt.place(fig, fontsize=8); fig.savefig(OUTDIR / (name + ".pdf")); plt.close(fig); print("wrote", OUTDIR / (name + ".pdf"))
def short(s):
    m = re.search(r"theta = (\d+)", s)
    if m: return m.group(1)
    if "CNOT" in s: return "C$_1$"
    if "routed" in s: return "C$_2$"
    if "control" in s: return "C"
    return s
def xpos(sysm):
    x = np.zeros(len(sysm)); a = b = 0
    for i, s in enumerate(sysm):
        if s: x[i] = a; a += 1
        else: x[i] = b + a + 1.0; b += 1
    return x

# ---------------- pseudo-pure MLE, without and with DD
def resid(ax, p, dd, mae):
    sysm = np.array(["2{\\times}2" in s for s in d[p + "_system"]]); st = d[p + "_state"]; x = xpos(sysm)
    Ni, Nf, sd, lo, hi = d[p + "_N_ideal"], d[p + "_N_fit"], d[p + "_N_fit_2"], d[p + "_ci68"], d[p + "_ci68_2"]
    ax.axhline(0, color=BK, lw=0.6)
    for i in range(len(st)):
        c = F.T(0.88) if "control" in st[i] else BL
        ax.plot([x[i]] * 2, [lo[i] - Ni[i], hi[i] - Ni[i]], color=c, lw=4.5, alpha=0.30, solid_capstyle="butt")
        ax.errorbar(x[i], Nf[i] - Ni[i], yerr=sd[i], fmt="o", color=c, mec=BK, mew=0.5, ms=3.7, capsize=1.5, lw=1.1)
        if "control" in st[i]: ax.annotate(f"${Nf[i]-Ni[i]:+.3f}$".replace("-", "{-}"), (x[i], Nf[i] - Ni[i]), xytext=(0, -7.5), textcoords="offset points", fontsize=7, va="top", ha=("center" if sum("control" in s_ for s_ in st) < 3 or "{\\times}3" not in d[p + "_system"][i] else ("right" if st[i] == [s_ for s_ in st if "control" in s_][-2] else "left")), color=F.dk(c, 4.0))   # label below the marker (clear of the no-transfer marker and of the group line)
    if dd:
        nt, nts = d[p + "_N_no_transfer"], d[p + "_N_no_transfer_2"]; m = np.isfinite(nt)
        ax.errorbar(x[m] + 0.25, nt[m] - Ni[m], yerr=nts[m], fmt="s", mfc="white", color=BK, ms=3.3, capsize=1.6, lw=1.0)
    ax.set_xticks(x); ax.set_xticklabels([short(s) for s in st]); ax.set_xlim(-0.6, x.max() + 1.6)
    ax.axvline(x[sysm].max() + 0.5, color=GY, lw=0.5, ls=":")
    ax.set_ylabel(r"$\mathcal{N}(\hat\rho)-\mathcal{N}_{\mathrm{ideal}}$", fontsize=FS)
    ax.text(x[sysm].mean(), 0.97, r"$2{\times}2$, MAE " + mae[0], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color=GY)
    ax.text(x[~sysm].mean(), 0.97, r"$2{\times}3$, MAE " + mae[1], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color=GY)
if "pseudopure" in sys.argv or len(sys.argv) == 1:
    fig = plt.figure(figsize=(W, 3.0), layout="constrained"); fig.get_layout_engine().set(h_pad=0.1, w_pad=0.02)
    gs = fig.add_gridspec(2, 1)
    ax = fig.add_subplot(gs[0]); pt.tag(ax, "(a) no DD"); resid(ax, "pp", False, ("0.004", "0.010")); ax.set_ylim(-0.17, 0.17)
    ax2 = fig.add_subplot(gs[1]); pt.tag(ax2, "(b) DD"); resid(ax2, "dp", True, ("0.011", "0.004; 0.016 w/o transfer")); ax2.set_ylim(-0.34, 0.14)
    ax2.set_xlabel(r"state: $\theta$ (deg), Bell states, C control (C$_1$ CNOT, C$_2$ routed)", fontsize=FS)
    ax2.plot([], [], "o", color=BL, mec=BK, mew=0.5, ms=3.7, label=r"$\pm$ s.d."); ax2.plot([], [], lw=4.5, alpha=0.30, color=BL, solid_capstyle="butt", label="68\\% interval"); ax2.plot([], [], "s", mfc="white", color=BK, ms=3.3, label="no transfer term"); ax2.plot([], [], "o", color=F.T(0.88), mec=BK, mew=0.5, ms=3.7, label="control")
    ax2.legend(loc="lower left", ncol=2, fontsize=FS, columnspacing=0.8, handletextpad=0.6, handlelength=1.8, borderaxespad=0.1)
    save(fig, "pseudo_pure_mle")

# ---------------- chirality corrections
if "c3c4" in sys.argv or len(sys.argv) == 1:
    sysm = np.array(["2{\\times}2" in s for s in d["c34_system"]]); st = d["c34_state"]; x = xpos(sysm)
    fig = plt.figure(figsize=(W, 2.7), layout="constrained"); fig.get_layout_engine().set(h_pad=0.1)
    for r_, k in enumerate(("C3", "C4")):
        ax = fig.add_subplot(2, 1, r_ + 1); pt.tag(ax, "(a)" if k == "C3" else "(b)")
        ide = d[f"c34_{k}_ideal"]; ax.axhline(0, color=BK, lw=0.6)
        ax.errorbar(x - 0.1, d[f"c34_{k}_fam"] - ide, yerr=d[f"c34_{k}_fam_2"], fmt="o", color=BL, mec=BK, mew=0.5, ms=3.7, capsize=1.5, lw=1.0, label="in-family")
        ax.errorbar(x + 0.1, d[f"c34_{k}_prod"] - ide, yerr=d[f"c34_{k}_prod_2"], fmt="s", color=OR, mec=BK, mew=0.5, ms=3.5, capsize=1.5, lw=1.0, label="products")
        ax.set_xticks(x); ax.set_xticklabels([short(s) for s in st]); ax.set_xlim(-0.6, x.max() + 0.6)
        ax.axvline(x[sysm].max() + 0.5, color=GY, lw=0.5, ls=":")
        ax.set_ylabel(rf"${k[0]}_{k[1]}$ $-$ ideal", fontsize=FS); ax.set_ylim(-0.22, 0.26)
        if r_ == 0:
            ax.legend(loc="lower left", ncol=2, fontsize=FS, handletextpad=0.2, borderaxespad=0.1)
            ax.text(x[sysm].mean(), 0.97, r"$2{\times}2$", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color=GY)
            ax.text(x[~sysm].mean(), 0.97, r"$2{\times}3$", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color=GY)
        else: ax.set_xlabel(r"state: $\theta$ (deg), Bell states, C control", fontsize=FS)
    save(fig, "chirality_corrections")

# ---------------- calibration transfer
if "transfer" in sys.argv or len(sys.argv) == 1:
    sysm = np.array(["2{\\times}2" in s for s in d["tr_system"]]); X = d["tr_X"]; n = len(X); x = np.array([i if sysm[i] else i + 1.0 for i in range(n)], float)
    fig = plt.figure(figsize=(W, 2.2), layout="constrained"); gs = fig.add_gridspec(1, 2)
    ax = fig.add_subplot(gs[0]); pt.tag(ax, "(a)")
    for i in range(n): ax.plot([x[i]] * 2, [d["tr_f_family"][i], d["tr_f_products"][i]], color=GY, lw=0.7)
    ax.plot(x, d["tr_f_family"], "o", color=BL, mec=BK, mew=0.5, ms=3.9, label="family"); ax.plot(x, d["tr_f_products"], "s", color=OR, mec=BK, mew=0.5, ms=3.6, label="products")
    ax.set_yscale("log"); ax.set_ylabel(r"$f_X$"); ax.set_yticks([0.1, 0.2, 0.3, 0.5, 0.7]); ax.set_yticklabels([r"$0.1$", r"$0.2$", r"$0.3$", r"$0.5$", r"$0.7$"]); ax.minorticks_off(); ax.legend(loc="lower left", fontsize=FS, handletextpad=0.2, borderaxespad=0.1)
    ax2 = fig.add_subplot(gs[1]); pt.tag(ax2, "(b)")
    pred = d["tr_pred_CZ"] + d["tr_pred_errors"] + d["tr_pred_idle"]
    ax2.errorbar(x, d["tr_ln_ratio"], yerr=d["tr_ln_ratio_2"], fmt="o", color=BK, ms=3.9, capsize=1.5, lw=1.0, label="measured")
    ax2.plot(x, pred, "D", mfc="white", color=BK, ms=3.6, label="predicted")
    ax2.set_yscale("symlog", linthresh=0.05); ax2.set_yticks([0, 0.01, 0.1, 1]); ax2.set_yticklabels([r"$0$", r"$0.01$", r"$0.1$", r"$1$"]); ax2.minorticks_off(); ax2.axhline(0, color=BK, lw=0.5); ax2.set_ylabel(r"$\ln(f_{\mathrm{prod}}/f_{\mathrm{fam}})$"); ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), fontsize=FS, handletextpad=0.2, borderaxespad=0.1)
    for a_ in (ax, ax2):
        a_.set_xticks(x); a_.set_xticklabels([f"${t.strip('$')}$" for t in X], fontsize=8, rotation=0); a_.axvline(x[sysm].max() + 0.5, color=GY, lw=0.5, ls=":"); a_.set_xlim(-0.6, x.max() + 0.6)
        a_.text(x[sysm].mean(), 0.97, r"$2{\times}2$", transform=a_.get_xaxis_transform(), ha="center", va="top", fontsize=7, color=GY); a_.text(x[~sysm].mean(), 0.97, r"$2{\times}3$", transform=a_.get_xaxis_transform(), ha="center", va="top", fontsize=7, color=GY)
    save(fig, "calibration_transfer")

# ---------------- Werner thresholds, without and with DD
if "werner" in sys.argv or len(sys.argv) == 1:
    cal = ["product", "Bell", "tomogr."]
    rows = [(i, run) for i in range(3) for run in ("n", "d")]
    y = np.array([-(1.0 * i + (0.0 if run == "n" else 0.42)) for i, run in rows]); col = {"n": F.GREY, "d": F.T(0.30)}
    fig = plt.figure(figsize=(W, 2.1), layout="constrained"); gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0])
    val = lambda key, i, run, sec=False: d[f"w{run}_{key}" + ("_2" if sec else "")][i]
    def yt(ax):
        ax.set_yticks([(y[2 * i] + y[2 * i + 1]) / 2 for i in range(3)]); ax.set_yticklabels(cal); ax.set_ylim(y.min() - 0.4, 0.55)
    ax = fig.add_subplot(gs[0]); pt.tag(ax, "(a)")
    ax.axvline(0, color=GY, ls=":", lw=0.8)
    for (i, run), yy in zip(rows, y):
        v, s = val("C3_p0", i, run), val("C3_p0", i, run, True)
        ax.errorbar(v, yy, xerr=s, fmt="o", color=col[run], ms=3.7, capsize=1.5, lw=1.1)
        ax.text(0.99, yy, rf"${v:+.3f}\pm{s:.3f}$".replace("-", "{-}").replace("+", "{+}") if False else rf"${v:.3f}\pm{s:.3f}$", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7, color=col[run])
    ax.set_xlim(-0.12, 0.2); yt(ax); ax.set_xlabel(r"$C_3$ at $p=0$", fontsize=FS)
    ax.plot([], [], "o", color=F.GREY, ms=3.6, label="no DD"); ax.plot([], [], "o", color=F.T(0.30), ms=3.6, label="DD"); ax.legend(loc="lower left", fontsize=FS, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.15)
    ax = fig.add_subplot(gs[1]); pt.tag(ax, "(b)")
    ax.axvline(1 / 3, color=GY, ls=":", lw=0.8)
    for (i, run), yy in zip(rows, y):
        ax.errorbar(val("p_C3", i, run), yy + 0.1, xerr=val("p_C3", i, run, True), fmt="o", color=F.C3, mec=col[run], mew=0.9, ms=3.9, capsize=1.5, lw=1.0)
        ax.errorbar(val("p_C4", i, run), yy - 0.1, xerr=val("p_C4", i, run, True), fmt="s", color=F.C4, mec=col[run], mew=0.9, ms=3.6, capsize=1.5, lw=1.0)
    ax.set_xlim(-0.05, 0.6); yt(ax); plt.setp(ax.get_yticklabels(), visible=False); ax.set_xlabel(r"$p$ at threshold: $\circ$ $C_3$, $\square$ $C_4$", fontsize=FS)
    ax = fig.add_subplot(gs[2]); pt.tag(ax, "(c)")
    for (i, run), yy in zip(rows, y):
        a3, a4 = 100 * val("fa_C3", i, run), 100 * val("fa_C4", i, run)
        ax.plot(a3, yy + 0.1, "o", color=F.C3, mec=col[run], mew=0.9, ms=3.9); ax.plot(a4, yy - 0.1, "s", color=F.C4, mec=col[run], mew=0.9, ms=3.6)
        ax.text(0.99, yy, rf"${a3:.0f}\,/\,{a4:.0f}$", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7, color=col[run])
    ax.set_xlim(-8, 205); ax.set_xticks([0, 50, 100]); yt(ax); plt.setp(ax.get_yticklabels(), visible=False)
    ax.set_xlabel(r"false alarm (\%): $C_3\,/\,C_4$", fontsize=FS)
    save(fig, "werner_thresholds")

# ---------------- three-copy demonstration scan
if "demoscan" in sys.argv or len(sys.argv) == 1:
    q = d["ds_q"]
    fig = plt.figure(figsize=(W, 1.95), layout="constrained"); gs = fig.add_gridspec(1, 3)
    ax = fig.add_subplot(gs[0]); pt.tag(ax, "(a)")
    ax.axhspan(-1 / 36, 1 / 36, color="#dcdcdc", zorder=0); ax.plot(q, d["ds_ideal_C3"], color=GY, lw=1.0)
    ax.errorbar(q, d["ds_C3"], yerr=d["ds_sigma"], fmt="o", color=F.C3, mec=BK, mew=0.5, ms=3.3, capsize=1.5, lw=1.0); ax.set_ylabel(r"$C_3(\rho_q)$"); ax.set_ylim(-0.11, 0.032)
    ax = fig.add_subplot(gs[1]); pt.tag(ax, "(b)")
    ax.axhline(0, color=BK, lw=0.5); ax.plot(q, d["ds_ideal_margin"], color=GY, lw=1.0)
    ax.errorbar(q, d["ds_margin"], yerr=d["ds_margin_2"], fmt="o", color=F.OPPT, mec=BK, mew=0.5, ms=3.3, capsize=1.5, lw=1.0); ax.set_ylabel(r"$\mu_3-\mu_3^{\min}$")
    ax = fig.add_subplot(gs[2]); pt.tag(ax, "(c)")
    ax.axhline(5, color=GY, ls=":", lw=0.8); ax.axhline(0, color=BK, lw=0.5)
    for key, m, c, lab in (("ds_z_C3", "o", F.C3, r"$z_{C3}$"), ("ds_z_pp", "s", F.C3, r"$z_{\mathrm{pp}}$"), ("ds_z_OPPT", "^", F.OPPT, r"$z_{\mathrm{OPPT}}$")):
        ax.plot(q, d[key], m + ("-." if key == "ds_z_pp" else "-"), color=c, mec=BK, mew=0.4, ms=2.6, lw=1.2, label=lab)
    ax.set_ylabel("significance"); ax.legend(loc="upper left", fontsize=FS, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.2)
    for a_ in fig.axes: a_.set_xlabel("$q$", fontsize=FS)
    save(fig, "three_copy_demo_scan")
