"""p3-OPPT and p4-OPPT thresholds in q for the family of family_sym.py at theta = 0.26 and pi/4
(independent check of the observable_2x3 values 0.6944/0.4803 and 0.3207/0.2575)
-> data/localizing_matrices/chiral_advantage/family_oppt.json.
Usage: python code/localizing_matrices/chiral_advantage/family_oppt.py"""
import json
import numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import criteria as K  # noqa: E402
def rho_fam(t, q):   # same as family_sym.py
    psi = np.zeros(6); psi[0] = np.cos(t); psi[4] = np.sin(t)
    return q[:, None, None] * np.outer(psi, psi)[None] + (1 - q)[:, None, None] * np.eye(6)[None] / 6
d, dA, dB = 6, 2, 3
def det(t, q, k):
    r = rho_fam(t, np.array([q])).astype(complex); mu, lam = K.spectra(r, dA, dB); m = K.moments(mu, lam, 4)
    if k == 3: return bool(K.criteria_k3(m, 1e-10)["OPPT3"][0])
    return bool(K.oppt4_detects(m["p2"][0], m["p3"][0], m["p4"][0], d, 1e-10))
res = {}
for t in (0.26, np.pi / 4):
    for k in (3, 4):
        qs = np.linspace(0.2, 1, 801); v = np.array([det(t, q, k) for q in qs])
        i = np.where(~v)[0].max() + 1; lo, hi = qs[i - 1], qs[i]
        for _ in range(40):
            mid = (lo + hi) / 2
            if det(t, mid, k): hi = mid
            else: lo = mid
        res[f"{t:.4f}_OPPT{k}"] = hi; res[f"{t:.4f}_OPPT{k}_monotone"] = bool(v[i:].all())
        print(t, k, hi, bool(v[i:].all()), flush=True)
json.dump(res, open(out("localizing_matrices", "chiral_advantage", "family_oppt.json"), "w"), indent=1)
