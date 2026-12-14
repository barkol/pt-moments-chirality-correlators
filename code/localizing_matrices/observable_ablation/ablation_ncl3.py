"""Ablation of NCL3 against the matrices of Scala and Sarbicki: how much of the advantage over p3-OPPT comes from
L3[Y], L3[Z] (= their M_B, M_A with the exact Tr rho^3), from their PT-symmetrized version (M-bar), and from L3[Q] (R x R).
Qubit-qutrit states, n states per ensemble (default 20000). Output (stdout):
data/localizing_matrices/observable_ablation/ablation_ncl3.log.
Usage: python code/localizing_matrices/observable_ablation/ablation_ncl3.py [n]"""
import numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
import criteria as K, ncl  # noqa: E402
dA, dB, d, TOL = 2, 3, 6, 1e-9
rng = np.random.default_rng(20261004)
ENS = {"HS": lambda n: K.ens_hs(n, rng, d), "Bures": lambda n: K.ens_bures(n, rng, d),
       "pure+white": lambda n: K.ens_pure_white(n, rng, dA, dB)}
def lmin(L):
    nrm = np.linalg.norm(L, axis=(1, 2)); return np.linalg.eigvalsh(L)[:, 0] / np.where(nrm > 0, nrm, 1)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
for name, f in ENS.items():
    rho = f(n)
    mu, lam = K.spectra(rho, dA, dB); m = K.moments(mu, lam, 3)
    ent = lam[:, -1] < -TOL; o3 = K.criteria_k3(m, TOL)["OPPT3"]
    M = ncl.matrices(rho, dA, dB)
    det = {k: lmin(M[f"L3[{k}]"]) < -TOL for k in ("Y", "Z", "Q")}
    # PT symmetrization of Scala and Sarbicki: in the (rho,rho) entry Tr rho^3 -> (Tr rho^3 + Tr (rho^TA)^3)/2
    dT = (np.sum(mu**3, -1) - np.sum(lam**3, -1)) / 2      # M33(sym) = M33 + dT
    sym = {}
    for k in ("Y", "Z"):
        L = M[f"L3[{k}]"].copy(); L[:, 1, 1] += dT  # ncl basis: [1, rho, Om, La], rho has index 1
        sym[k] = lmin(L) < -TOL
    rows = {"L3[Y]|L3[Z] (=SS, exact Tr rho^3)": det["Y"] | det["Z"],
            "SS PT-sym (M-bar_A|M-bar_B)": sym["Y"] | sym["Z"],
            "L3[Q] (R x R)": det["Q"], "NCL3 (Y|Z|Q)": det["Y"] | det["Z"] | det["Q"]}
    ne = ent.sum()
    print(f"== {name}: n={n}, entangled {100*ne/n:.1f}%, p3-OPPT {100*(o3&ent).sum()/ne:.2f}% of the entangled")
    for k, v in rows.items():
        if (v & ~ent).any(): print("  FALSE ALARM", k, (v & ~ent).sum())
        print(f"  {k:36s} detects {100*(v&ent).sum()/ne:6.2f}%   beyond p3-OPPT {100*(v&ent&~o3).sum()/ne:6.2f}%")
    q_only = det["Q"] & ~(det["Y"] | det["Z"]) & ~o3 & ent
    print(f"  only L3[Q] (beyond SS and p3-OPPT)     {100*q_only.sum()/ne:6.2f}%")
