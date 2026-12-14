"""Data layer of figure 4 (advantage of three-copy chirality detection): collects existing results, computes nothing new.
Compute-if-missing: writes figures/data/fig4_three_copy_advantage.npz (``--recompute`` forces).
Inputs (read only): data/criteria_comparison/{family.npz, tables_mc2x2.json, joint_summary.json} (code/criteria_comparison/)
and data/three_copy_demo/window_C3.npz (code/three_copy_demo/)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from repo_paths import inp, fig_inp, fig_out
NAME = ("data", "fig4_three_copy_advantage.npz")
# ensemble keys of the archived Monte Carlo tables (order of the bars) and their labels in this file
ENSEMBLES = [("HS", "HS"), ("Bures", "Bures"), ("rank3", "rank3"), ("pure+sep", "pure+sep"), ("X", "X"),
             ("pure+white", "pure+white"), ("Bell-diag", "Bell-diag"), ("rank2", "rank2")]
THRESHOLD_KEY = "threshold_g0.0"     # thresholds q* without damping (gamma = 0) in family.npz
JOINT_EST, JOINT_SD = "joint_estimate", "joint_sd"
IDEAL = "C3_ideal"
def build():
    R = np.load(inp("criteria_comparison", "family.npz")); names = list(R["names"]); th = R["ths"]; T = R[THRESHOLD_KEY]
    tab = json.load(open(inp("criteria_comparison", "tables_mc2x2.json")))
    LJ = json.load(open(inp("criteria_comparison", "joint_summary.json")))
    d = {"sin_theta": np.sin(2 * th)}
    for n in ("ENT", "P3PPT", "OPPT3", "C3", "C4"):
        d["thr_" + n] = T[:, names.index(n)]
    ens = [k for k, _ in ENSEMBLES]
    d["ens"] = np.array([lab for _, lab in ENSEMBLES])
    for c in ("P3PPT", "OPPT3", "C3", "OPPT3|C3"):
        d["frac_" + c] = np.array([100 * tab[e][c] for e in ens])
    d["lj_idx"] = np.array([i for i, e in enumerate(ens) if e in LJ])
    d["lj_est"] = np.array([100 * LJ[ens[i]][JOINT_EST] for i in d["lj_idx"]])
    d["lj_2sd"] = np.array([100 * 2 * LJ[ens[i]][JOINT_SD] for i in d["lj_idx"]])
    HW = np.load(inp("three_copy_demo", "window_C3.npz"))
    for s in ("22_45", "23_45"):
        for f in ("q", "C3", "sC3", "zC3", "zPP", "zO"):
            d[f"{s}__{f}"] = HW[f"{s}__{f}"]
        d[f"{s}__C3_ideal"] = HW[f"{s}__{IDEAL}"]
    return d
def main():
    p = fig_inp(*NAME)
    if p.exists() and "--recompute" not in sys.argv:
        return np.load(p)
    d = build(); np.savez(fig_out(*NAME), **d); print("wrote", fig_out(*NAME), len(d))
    return np.load(fig_out(*NAME))
if __name__ == "__main__": main()
