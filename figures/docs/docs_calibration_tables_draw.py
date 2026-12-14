#!/usr/bin/env python3
"""Figures of docs/additional_results.pdf that display calibration tables (degradation factors, model-free bounds, 2x2 moments,
DD factors and bounds, control states, A/B test of DD, interval coverage, damping).
Drawing layer only: reads figures/data/docs_calibration_tables.npz (docs_tables_data.py builds it from data/tables/*.csv).
Usage: python figures/docs/docs_calibration_tables_draw.py [name ...]  (no argument: all).
Output: docs/figures/<name>.pdf (or /docs/figures/ when REPRO_OUTPUT is set)."""
import sys
from pathlib import Path
import numpy as np
import os
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "code"))
from repo_paths import REPO
import figstyle as F, paneltags as pt
import docs_tables_data
OUTDIR = Path(os.environ["REPRO_OUTPUT"]) / "docs" / "figures" if os.environ.get("REPRO_OUTPUT") else REPO / "docs" / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)
F.apply()
import matplotlib.pyplot as plt
plt.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8})   # labels with subscripts: 8 pt, so that the subscripts are 6 pt
import matplotlib.pyplot as plt
# roles of the turbo palette (figstyle.py)
BLUE, VERM, GREEN, PINK, SKY, ORG, INK, GREY = F.T(0.30), F.T(0.70), F.T(0.50), F.T(0.88), F.SHADE, F.T(0.70), F.INK, F.GREY
W = F.W_SI
D = docs_tables_data.calibration()
EB = dict(elinewidth=0.8, capsize=1.6, capthick=0.6, lw=0)
S22, S23 = r"$2{\times}2$", r"$2{\times}3$"


def tex(s):
    return (s.replace("Phi", r"\Phi").replace("Psi", r"\Psi").replace("mu", r"\mu"))


def xlab(name):
    """state labels of the CSV tables -> LaTeX"""
    n = str(name)
    if n.startswith("theta = "): return r"$%s^\circ$" % n.split("= ")[1].replace("deg", "")
    if n.startswith("|"): return r"$|%s\rangle$" % n[1:-1].replace("Phi", r"\Phi").replace("Psi", r"\Psi").replace("-", "^-").replace("+", "^+")
    return n


def mathX(x):
    return r"$\mu_{%s}$" % x[3:] if x.startswith("mu_") else (r"$I_{%s}$" % x[2:] if x.startswith("I_") else x)


def place_rows(fig, pad_pt=2.0, fontsize=8):
    """paneltags.place for multi-row figures: tags aligned separately in every row (same height within a row, left edge = panel box)."""
    items = pt._REG.pop(id(fig), [])
    eng = fig.get_layout_engine(); Hin = fig.get_size_inches()[1]
    eng.set(rect=(0, 0, 1, 1 - (pad_pt + fontsize * 1.35) / 72.0 / Hin))
    fig.canvas.draw(); r = fig.canvas.get_renderer(); Wp, Hp = fig.get_size_inches() * fig.dpi
    rows = {}
    for ax, lab in items:
        rows.setdefault(round(ax.get_subplotspec().rowspan.start), []).append((ax, lab, ax.get_tightbbox(r)))
    for k, its in rows.items():
        ytop = max(b.y1 for _, _, b in its) / Hp + pad_pt / 72.0 / Hin
        for ax, lab, b in its:
            fig.text(b.x0 / Wp, ytop, r"\textbf{" + lab + "}", ha="left", va="bottom", fontsize=fontsize)


NAMES = dict(fk="degradation_factors_noDD", modelfree="model_free_bounds_noDD", moments22="moments_2x2_noDD",
             dd_fk="degradation_factors_DD", dd_modelfree="model_free_bounds_DD", dd_controls="control_states_DD",
             dd_ab="dd_ab_test", dd_coverage="interval_coverage", damping="damping_thresholds")


def save(fig, name, rows=False):
    place_rows(fig) if rows else pt.place(fig, fontsize=8)
    fig.savefig(OUTDIR / f"{NAMES[name]}.pdf")
    plt.close(fig); print("wrote", OUTDIR / f"{NAMES[name]}.pdf")


def newfig(h, hp=0.03):
    fig = plt.figure(figsize=(W, h), layout="constrained")
    fig.get_layout_engine().set(h_pad=hp, w_pad=0.03)
    return fig


# ---------------------------------------------------------------- compact figures (>= 7 pt in print, width = text width)
LEG = dict(handletextpad=0.3, labelspacing=0.2, borderaxespad=0.2)


def fk():
    fig = newfig(1.66); gs = fig.add_gridspec(1, 2, width_ratios=[5, 7])
    for i, (sysn, lab) in enumerate(((1, S22), (2, S23))):
        ax = fig.add_subplot(gs[0, i]); m = D["fk_sys"] == sysn; X = D["fk_X"][m]; x = np.arange(m.sum())
        for k, col, mk, dx, nm in (("fam", BLUE, "o", -0.14, "family"), ("prod", VERM, "s", 0.14, "products")):
            lo, hi = D[f"fk_r_{k}"][m].T
            ax.vlines(x + dx, lo, hi, color=col, lw=3.6, alpha=0.28)
            ax.errorbar(x + dx, D[f"fk_f_{k}"][m], yerr=D[f"fk_f_{k}_err"][m], fmt=mk, ms=3.5, color=col, label=nm, **EB)
        ax.set_xticks(x); ax.set_xticklabels([mathX(v) for v in X]); ax.set_ylim(-0.12, 1.02); ax.axhline(0, color=GREY, lw=0.5)
        ax.text(0.97, 0.95, lab, transform=ax.transAxes, ha="right", va="top")
        if i == 0: ax.set_ylabel(r"$f_X$"); ax.legend(loc="lower left", **LEG)
        pt.tag(ax, "(a)" if i == 0 else "(b)")
    save(fig, "fk")


def modelfree():
    fig = newfig(1.85); gs = fig.add_gridspec(1, 2, width_ratios=[11, 7])
    for i, (sysn, lab) in enumerate(((1, S22), (2, S23))):
        ax = fig.add_subplot(gs[0, i]); m = D["mf_sys"] == sysn; x = np.arange(m.sum()); st = D["mf_state"][m]
        ax.plot(x, D["mf_ideal"][m], "_", color=INK, ms=9.8, mew=1.3, label="ideal", zorder=5)
        ax.errorbar(x - 0.15, D["mf_ng"][m], yerr=D["mf_ng_err"][m], fmt="s", ms=3.0, color=PINK, label="Newton--Girard", **EB)
        ax.errorbar(x + 0.15, D["mf_prod"][m], yerr=D["mf_prod_err"][m], fmt="o", ms=3.0, color=GREEN, label="product calib.", **EB)
        ax.plot(x, D["mf_lb"][m], "^", ms=3.9, mfc="white", mec=INK, mew=1.2, label="95\\% lower bound", zorder=6)
        ax.set_xticks(x); ax.set_xticklabels([xlab(s) if s != "control" else "ctrl" for s in st], rotation=65, ha="right")
        ax.text(0.03, 0.95, lab, transform=ax.transAxes, va="top"); ax.set_ylim(-0.08, 1.45 if sysn == 2 else 0.8)
        if i == 0: ax.set_ylabel(r"$\mathcal{N}$"); ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.06), **LEG)
        pt.tag(ax, "(a)" if i == 0 else "(b)")
    save(fig, "modelfree")


def moments22():
    fig = newfig(1.76); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1])
    st = D["m22_state"]; x = np.arange(len(st))
    lab = [xlab(s).replace(r"\rangle", "").replace("|", "") if s.startswith("|") else (xlab(s) if s != "control" else "c") for s in st]
    th = {"theta = %d deg" % t: t for t in (0, 15, 30, 45, 60, 90)}
    s2 = np.array([np.sin(np.radians(th[s])) ** 2 if s in th else (1.0 if s.startswith("|") else np.nan) for s in st])
    ax = fig.add_subplot(gs[0, 0])
    for k, col, mk, dx, tl in (("mu2", BLUE, "o", -0.2, r"$\mu_2$"), ("I3", GREEN, "s", 0.0, r"$I_3$"), ("I4", PINK, "^", 0.2, r"$I_4$")):
        ax.errorbar(x + dx, D[f"m22_{k}"], yerr=D[f"m22_{k}_err"], fmt=mk, ms=2.8, color=col, label=tl, **EB)
    ax.axhline(1, color=INK, lw=0.6, ls=":"); ax.set_ylabel(r"measured/ideal"); ax.set_ylim(0.88, 1.09); ax.legend(loc="upper right", ncol=3, handletextpad=0.1, columnspacing=0.4, borderaxespad=0.1); pt.tag(ax, "(a)")
    for j, (k, ideal, tl, col) in enumerate((("mu3", 1 - 0.75 * s2, r"$\mu_3$", ORG), ("mu4", 1 - s2 * (1 - s2 / 4), r"$\mu_4$", VERM)), start=1):
        ax = fig.add_subplot(gs[0, j])
        ax.errorbar(x, D[f"m22_{k}"], yerr=D[f"m22_{k}_err"], fmt="o", ms=2.8, color=col, **EB)
        ax.plot(x, ideal, "_", color=INK, ms=7.6, mew=1.1, zorder=5); ax.set_ylabel(tl); ax.set_ylim(0.1, 1.1); pt.tag(ax, "(b)" if j == 1 else "(c)")
    for ax in fig.axes: ax.set_xticks(x); ax.set_xticklabels(lab, rotation=90)
    save(fig, "moments22")


def dd_fk():
    fig = newfig(1.66); gs = fig.add_gridspec(1, 3, width_ratios=[5, 7, 5])
    for i, (sysn, lab) in enumerate(((1, S22), (2, S23))):
        ax = fig.add_subplot(gs[0, i]); m = D["df_sys"] == sysn; x = np.arange(m.sum())
        ax.errorbar(x - 0.12, D["df_f_nodd"][m], yerr=D["df_f_nodd_err"][m], fmt="o", ms=3.3, mfc="white", mec=GREY, color=GREY, label="no DD", **EB)
        ax.errorbar(x + 0.12, D["df_f_dd"][m], yerr=D["df_f_dd_err"][m], fmt="o", ms=3.3, color=BLUE, label="DD", **EB)
        ax.set_xticks(x); ax.set_xticklabels([mathX(v) for v in D["df_X"][m]]); ax.set_ylim(0, 1.0); ax.text(0.97, 0.95, lab, transform=ax.transAxes, ha="right", va="top")
        if i == 0: ax.set_ylabel(r"$f_X$"); ax.legend(loc="lower left", **LEG)
        pt.tag(ax, "(a)" if i == 0 else "(b)")
    ax = fig.add_subplot(gs[0, 2]); m = np.isfinite(D["df_gap_nodd"]); x = np.arange(m.sum())
    ax.bar(x - 0.19, D["df_gap_nodd"][m], width=0.36, color=GREY, alpha=0.55); ax.bar(x + 0.19, D["df_gap_dd"][m], width=0.36, color=BLUE)
    ax.axhline(0, color=INK, lw=0.5); ax.set_xticks(x); ax.set_xticklabels([mathX(v) for v in D["df_X"][m]]); ax.set_ylabel("transfer gap"); pt.tag(ax, "(c)")
    save(fig, "dd_fk")


def dd_modelfree():
    fig = newfig(1.90); gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1])
    st = D["dm_state"]; x = np.arange(len(st)); lab = [r"$%s^\circ$" % s.split("= ")[1].replace("deg", "") if s.startswith("theta") else ("CNOT" if "family" in s else "routed") for s in st]
    a = fig.add_subplot(gs[0, 0]); lo, hi = D["dm_int"].T
    a.plot(x, D["dm_ideal"], "_", color=INK, ms=10.8, mew=1.3, label="ideal", zorder=6)
    a.vlines(x, lo, hi, color=GREEN, lw=3.6, alpha=0.30)
    a.errorbar(x, D["dm_sp"], yerr=D["dm_sp_err"], fmt="o", ms=3.3, color=GREEN, label="spectral, 68\\%", **EB)
    a.plot(x - 0.2, D["dm_lb5"], "^", ms=3.9, mfc="white", mec=INK, mew=1.2, label=r"bound $\mu_{2..5}$", zorder=5)
    a.plot(x + 0.2, D["dm_lb6"], "v", ms=3.7, mfc="white", mec=F.T(0.12), mew=1.2, label=r"bound $\mu_{2..6}$", zorder=5)
    for i_, dx_, dy_ in ((0, 14, 4), (len(x) - 1, 0, -12)):
        a.annotate(f"{D['dm_lb5'][i_]:.3f}", (x[i_] - 0.2, D["dm_lb5"][i_]), xytext=(dx_, dy_), textcoords="offset points", fontsize=7, ha="center", color=INK, arrowprops=dict(arrowstyle="-", lw=0.6, color=INK))
    a.set_xticks(x); a.set_xticklabels(lab, rotation=50, ha="right"); a.set_ylim(-0.08, 0.95); a.set_ylabel(r"$\mathcal{N}$, $2{\times}3$"); a.legend(loc="upper left", ncol=2, columnspacing=0.6, **LEG); pt.tag(a, "(a)")
    b = fig.add_subplot(gs[0, 1]); b.plot(x, D["dm_ideal"], "_", color=INK, ms=10.8, mew=1.3, zorder=6)
    b.errorbar(x, D["dm_ng"], yerr=D["dm_ng_err"], fmt="s", ms=3.3, color=PINK, **EB)
    b.set_xticks(x); b.set_xticklabels(lab, rotation=50, ha="right"); b.set_ylim(-0.05, 1.0); b.set_ylabel(r"$\mathcal{N}_{\rm NG}$"); pt.tag(b, "(b)")
    save(fig, "dd_modelfree")


def dd_controls():
    fig = newfig(1.24); ax = fig.add_subplot(111); n = len(D["dc_N"]); y = -np.arange(n, dtype=float)
    ax.axvline(0.483, color=INK, lw=0.8, ls="--")
    for i in range(n):
        co = BLUE if D["dc_sys"][i] == "2x2" else VERM
        ax.hlines(y[i], *D["dc_int"][i], color=co, lw=1.0, alpha=0.6)
        ax.errorbar([D["dc_N"][i]], [y[i]], xerr=[D["dc_N_err"][i]], fmt="o", ms=3.7, color=co, **EB)
        ax.text(0.497, y[i], r"$%.1f/%d$\ \ %s\ %s" % (D["dc_chi2"][i][0], D["dc_chi2"][i][1], r"$\checkmark$" if D["dc_crit95"][i] else r"$\times$", r"$\checkmark$" if D["dc_crit_test"][i] else r"$\times$"), va="center")
    ax.text(0.497, 0.85, r"$\chi^2/$dof  95\% test", va="bottom", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([r"%s, %s, %s" % (str(D["dc_run"][i]).replace("without", "no"), (S22 if D["dc_sys"][i] == "2x2" else S23), str(D["dc_prep"][i]).replace("family ", "")) for i in range(n)])
    ax.set_xlim(0.41, 0.56); ax.set_xticks([0.42, 0.44, 0.46, 0.48]); ax.spines["bottom"].set_bounds(0.42, 0.50); ax.set_ylim(-n + 0.4, 1.5); ax.set_xlabel(r"control $\hat{\mathcal{N}}$ (ideal 0.483)")
    save(fig, "dd_controls")


def dd_ab():
    fig = newfig(1.66); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1])
    def panel(ax, idx, labels, tg):
        y = -np.arange(len(idx), dtype=float)
        for yi, i in zip(y, idx):
            ax.errorbar([D["ab_A"][i]], [yi + 0.14], xerr=[D["ab_A_err"][i]], fmt="o", ms=3.3, mfc="white", mec=GREY, color=GREY, **EB)
            ax.errorbar([D["ab_B"][i]], [yi - 0.14], xerr=[D["ab_B_err"][i]], fmt="o", ms=3.3, color=BLUE, **EB)
        ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_ylim(y.min() - 0.6, 0.6); pt.tag(ax, tg)
    a = fig.add_subplot(gs[0, 0]); panel(a, [0, 1], [r"$R_{\rm fam}$", r"$R_{\rm prod}$"], "(a)"); a.set_xlabel(r"$R(\mu_3)$"); a.set_xlim(0.38, 0.8)
    a.errorbar([], [], fmt="o", mfc="white", mec=GREY, color=GREY, ms=3.3, label="A: no DD"); a.errorbar([], [], fmt="o", color=BLUE, ms=3.3, label="B: DD"); a.legend(loc="upper right", **LEG)
    b = fig.add_subplot(gs[0, 1]); panel(b, [2, 3, 4, 5], [r"$G(\mu_3)$", r"$G(\mu_4)$", r"$S(\mu_3)$", r"$S(\mu_4)$"], "(b)"); b.axvline(0, color=GREY, lw=0.5); b.set_xlabel(r"$G$, $S$"); b.set_xlim(-0.06, 0.25)
    c = fig.add_subplot(gs[0, 2]); panel(c, [6, 7], [r"ctrl", r"family"], "(c)"); c.axvline(0, color=GREY, lw=0.5); c.set_xlabel(r"$\hat{\mathcal{N}}-\mathcal{N}$"); c.set_xlim(-0.05, 0.05); c.set_xticks([-0.04, 0, 0.04])
    save(fig, "dd_ab")


def dd_coverage():
    fig = newfig(1.61); ax = fig.add_subplot(111); n = len(D["cv_label"]); y = -np.arange(n, dtype=float)
    f0 = D["cv_nodd"][:, 0] / D["cv_nodd"][:, 1]; f1 = D["cv_dd"][:, 0] / D["cv_dd"][:, 1]
    ax.hlines(y, np.minimum(f0, f1), np.maximum(f0, f1), color=GREY, lw=1.2)
    ax.plot(f0, y, "o", ms=4.3, mfc="white", mec=GREY, mew=1.0, label="no DD"); ax.plot(f1, y, "o", ms=4.3, color=BLUE, label="DD")
    for yi, a, b in zip(y, D["cv_nodd"], D["cv_dd"]): ax.text(1.04, yi, f"{a[0]}/{a[1]}, {b[0]}/{b[1]}", va="center")
    short = ["pseudo-pure, 68\\%", "K0 + factor unc., 95\\%", "pseudo-pure, no transfer, 68\\%", "K3, 68\\%", "K3, 95\\%", "spectral, 68\\%", r"bound $\mu_{2..5}$, 95\%", r"bound $\mu_{2..6}$, 95\%"]
    pre = [S22, S22, S23, S23, S23, S23, S23, S23]
    ax.set_yticks(y); ax.set_yticklabels([f"{p} {s}" for p, s in zip(pre, short)]); ax.set_xlim(0, 1.0); ax.set_xticks([0, 0.5, 1.0]); ax.set_xlabel("fraction of six family states covered")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), **LEG); ax.set_ylim(y.min() - 0.6, 0.6)
    save(fig, "dd_coverage")


def damping():
    fig = newfig(1.52); gs = fig.add_gridspec(1, 2); g = D["dp_gamma"]; x = np.arange(len(g)); lab = [f"{v:g}" for v in g]
    a = fig.add_subplot(gs[0, 0])
    a.plot(x, D["dp_ent"], "o-", ms=3.3, color=INK, label="entangled"); a.plot(x, D["dp_c3"], "s-", ms=3.3, color=F.C3, label=r"$|C_3|$"); a.plot(x, D["dp_oppt"], "^--", ms=3.3, color=F.OPPT, label="OPPT")
    a.fill_between(x, D["dp_c3"], D["dp_oppt"], color=SKY, alpha=0.25)
    a.set_xticks(x); a.set_xticklabels(lab); a.set_xlabel(r"$\gamma$"); a.set_ylabel(r"threshold in $q$"); a.set_ylim(0.38, 0.78); a.legend(loc="upper left", ncol=3, columnspacing=0.6, handletextpad=0.2, borderaxespad=0.1); pt.tag(a, "(a)")
    b = fig.add_subplot(gs[0, 1]); lo, hi = D["dp_range"].T
    b.vlines(x, lo, hi, color=F.SHADE, lw=6, alpha=1.0); b.plot(x, D["dp_sin"], "o", color=F.C3, mec=INK, mew=0.5, ms=3.9)
    b.set_xticks(x); b.set_xticklabels(lab); b.set_xlabel(r"$\gamma$"); b.set_ylabel(r"$\sin\theta$"); b.set_ylim(0.2, 1.05); pt.tag(b, "(b)")
    save(fig, "damping")


ALL = dict(fk=fk, modelfree=modelfree, moments22=moments22, dd_fk=dd_fk, dd_modelfree=dd_modelfree, dd_controls=dd_controls, dd_ab=dd_ab, dd_coverage=dd_coverage, damping=damping)
if __name__ == "__main__":
    for k in (sys.argv[1:] or ALL): ALL[k]()
