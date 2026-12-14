"""Maximum of C3 = (3/4) det T and of C4 over ALL two-qubit states (does a positive branch C3 > 1/36 exist at all?)
-> data/criteria_comparison/max_C3_C4.json. Usage: python code/criteria_comparison/max_C3_C4.py"""
import json
import numpy as np
from scipy.optimize import minimize
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_paths import inp, out  # noqa: E402
import criteria as K  # noqa: E402
rng = np.random.default_rng(7)
def rho_of(x):
    A = (x[:16] + 1j * x[16:]).reshape(4, 4); r = A @ A.conj().T; return r / np.trace(r).real
def C(x, k):
    r = rho_of(x); mu, lam = K.spectra(r); return np.sum(lam**k) - np.sum(mu**k)
res = {}
for k in (3, 4):
    best = -1
    for s in range(200):
        r = minimize(lambda x: -C(x, k), rng.normal(size=32), method="BFGS", options={"gtol": 1e-12})
        best = max(best, -r.fun)
    res[f"maxC{k}"] = best
    print(k, best, "bound", 1/36 if k == 3 else 1/27)
json.dump(res, open(out("criteria_comparison", "max_C3_C4.json"), "w"))
