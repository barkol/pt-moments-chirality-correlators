"""Family rho(theta,q) = q|psi_theta><psi_theta| + (1-q) 1/6, psi_theta = cos t|00> + sin t|11> (2x3):
thresholds in q for full (F), PT-symmetrized (S) and PT-image (T) localizing matrices, k = 3 and k = 4.
Output: data/localizing_matrices/chiral_advantage/family_sym.json. Threshold = smallest q on a grid of 4001 points (then bisection, 50 steps)
above which the criterion detects up to q = 1 (we also record whether detection is monotone on the grid).
Usage: python code/localizing_matrices/chiral_advantage/family_sym.py"""
import json
import numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import criteria as K  # noqa: E402
import ncl  # noqa: E402
dA, dB, d = 2, 3, 6; TOLL = 1e-9
def rho_fam(t, q):
    psi = np.zeros(d); psi[0] = np.cos(t); psi[4] = np.sin(t)       # |00>, |11> (index a*3+b)
    return q[:, None, None] * np.outer(psi, psi)[None] + (1 - q)[:, None, None] * np.eye(d)[None] / d
def flags(t, q):
    r = rho_fam(t, np.atleast_1d(q)).astype(complex)
    MF = ncl.matrices(r, dA, dB); MT = ncl.matrices(K.pt_A(r, dA, dB), dA, dB)
    out = {}
    for tag in ("F", "S", "T"):
        det3 = np.zeros(len(r), bool); det4 = np.zeros(len(r), bool)
        for n in MF:
            X = MF[n] if tag == "F" else MT[n] if tag == "T" else (MF[n] + MT[n]) / 2
            v = ncl.lmin(X) < -TOLL
            det4 |= v
            if n.startswith("L3"): det3 |= v
        out[f"{tag}3"] = det3; out[f"{tag}4"] = det4
    mu, lam = K.spectra(r, dA, dB); out["ENT"] = lam[:, -1] < -1e-10
    return out
res = []
for t in (0.138, 0.197, 0.26, 0.30, 0.393, np.pi / 4):
    qs = np.linspace(0, 1, 4001); f = flags(t, qs); row = {"theta": t, "sin2t": float(np.sin(2 * t))}
    for k, v in f.items():
        if not v.any(): row[k] = None; continue
        i = np.where(~v)[0].max() + 1 if (~v).any() else 0
        mono = bool(v[i:].all())
        lo, hi = qs[i - 1], qs[i]
        for _ in range(50):
            mid = (lo + hi) / 2
            if flags(t, mid)[k][0]: hi = mid
            else: lo = mid
        row[k] = hi; row[k + "_monotone"] = mono
    res.append(row); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
json.dump(res, open(out("localizing_matrices", "chiral_advantage", "family_sym.json"), "w"), indent=1)
