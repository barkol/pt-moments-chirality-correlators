"""Data layer of figure 5 (hardware results with dynamical decoupling): joins two existing result sets, computes nothing new.
Compute-if-missing: writes figures/data/fig5_hardware.npz (``--recompute`` forces).
Panels (a)-(c): data/processed/hardware_figure_layer/hardware_results_dd.npz (code/hardware/hardware_figure_numbers.py).
Panels (d)-(f): the tables of docs/additional_results.pdf stored as CSV in data/tables/ (control states tab_dd_controls.csv,
Werner thresholds werner_DD.csv, A/B test of DD tab_dd_ab.csv, model-free bounds tab_dd_modelfree.csv); keys prefixed with 's_'."""
import csv, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from repo_paths import inp, fig_inp, fig_out
NAME = ("data", "fig5_hardware.npz")
def rows(name):
    with open(inp("tables", name), newline="") as f:
        return list(csv.reader(f))[1:]
pm = lambda s: tuple(float(x) for x in re.fullmatch(r"\s*(-?\d+\.\d+)\s*\+-\s*(\d+\.\d+)\s*", s).groups())
ivl = lambda s: tuple(float(x) for x in re.fullmatch(r"\[(-?\d+\.\d+),\s*(-?\d+\.\d+)\]", s).groups())
def summary():
    d = {}
    C = rows("tab_dd_controls.csv")          # run, system, preparation, N, 95% interval, chi2/dof, 95% criterion, test criterion
    d["ctl_label"] = np.array([f"{r[0]}, {r[1]}, {r[2]}" for r in C])
    d["ctl_N"] = np.array([pm(r[3])[0] for r in C]); d["ctl_sd"] = np.array([pm(r[3])[1] for r in C])
    d["ctl_lo"] = np.array([ivl(r[4])[0] for r in C]); d["ctl_hi"] = np.array([ivl(r[4])[1] for r in C])
    d["ctl_chi2"] = np.array([float(r[5].split("/")[0]) for r in C]); d["ctl_dof"] = np.array([float(r[5].split("/")[1]) for r in C])
    d["ctl_crit95"] = np.array([r[6].strip() == "yes" for r in C]); d["ctl_crit_test"] = np.array([r[7].strip() == "yes" for r in C])
    d["N_ideal_ctl"] = np.array(0.483)
    W = rows("werner_DD.csv")                # calibration, C3(p=0), sd, p(C3), sd, p(C4), sd, false-alarm C3, C4
    d["wer_label"] = np.array([r[0] for r in W])
    d["wer_p3"] = np.array([float(r[3]) for r in W]); d["wer_p3_sd"] = np.array([float(r[4]) for r in W])
    d["wer_p4"] = np.array([float(r[5]) for r in W]); d["wer_p4_sd"] = np.array([float(r[6]) for r in W])
    d["wer_fa3"] = np.array([float(r[7]) for r in W]); d["wer_fa4"] = np.array([float(r[8]) for r in W])
    d["wer_ideal_p3"] = np.array(1 / 3); d["wer_ideal_p4"] = np.array((4 / 81) ** (1 / 3))
    A = {r[0]: r for r in rows("tab_dd_ab.csv")}
    gA, sA = A["G_prod = R_prod - R_fam, mu_3"], A["spread of products S_prod, mu_3"]
    d["ab_G3_A"] = np.array(pm(gA[1])); d["ab_G3_B"] = np.array(pm(gA[2])); d["ab_G3_diff"] = np.array(pm(gA[3]))
    d["ab_S3_A"] = np.array(pm(sA[1])); d["ab_S3_B"] = np.array(pm(sA[2]))
    M = rows("tab_dd_modelfree.csv")         # state, N_ideal, bound (mu_2..mu_5), ...
    d["mf_label"] = np.array([r[0].replace("theta = ", "").replace("deg", "^") for r in M])
    d["mf_ideal"] = np.array([float(r[1]) for r in M]); d["mf_bound25"] = np.array([float(r[2]) for r in M])
    return d
def build():
    A = np.load(inp("processed", "hardware_figure_layer", "hardware_results_dd.npz"))
    d = {k: A[k] for k in A.files}
    d.update({"s_" + k: v for k, v in summary().items()})
    return d
def main():
    p = fig_inp(*NAME)
    if p.exists() and "--recompute" not in sys.argv:
        return np.load(p)
    d = build(); np.savez(fig_out(*NAME), **d); print("wrote", fig_out(*NAME), len(d))
    return np.load(fig_out(*NAME))
if __name__ == "__main__": main()
