"""k = 3 showcase: shot-optimal fixed witness from L3[Y] (3 copies) where p3-OPPT is silent.
Output: data/localizing_matrices/observable_2x3/witness3.json.
Usage: python code/localizing_matrices/observable_2x3/witness3.py"""
import json, numpy as np
from scipy.optimize import minimize
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import ncl, criteria as K  # noqa: E402
import best_witness as NB  # noqa: E402
from family_scan import family  # noqa: E402
A3, _ = NB.coefficients("Y", None)
rows = []
for th, q in ((0.26, 0.55), (0.26, 0.60), (0.26, 0.65), (np.pi / 4, 0.28), (np.pi / 4, 0.30), (np.pi / 4, 0.32)):
    rho = family(th, q)
    mu, lam = K.spectra(rho, 2, 3); m = K.moments(mu, lam, 4)
    o3 = bool(K.criteria_k3(m, 1e-12)["OPPT3"][0])
    L = ncl.matrices(rho)["L3[Y]"][0]
    w, V = np.linalg.eigh(L)
    r = minimize(lambda c: NB.n5(c / np.linalg.norm(c), L, A3), V[:, 0], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-6, "maxiter": 20000})
    c = r.x / np.linalg.norm(r.x)
    row = {"theta": th, "q": q, "OPPT3": o3, "W": float(c @ L @ c), "N5": float(NB.n5(c, L, A3)), "c": c.tolist(),
           "C3": float(m["p3"][0] - m["I3"][0])}
    rows.append(row); print(row, flush=True)
json.dump(rows, open(out("localizing_matrices", "observable_2x3", "witness3.json"), "w"), indent=1)
