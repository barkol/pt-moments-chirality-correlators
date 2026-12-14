"""Sanity tests for mc_chiral.py (run before the long Monte Carlo); output (stdout):
data/localizing_matrices/chiral_advantage/tests.log. Usage: python code/localizing_matrices/chiral_advantage/tests.py"""
import numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import criteria as K  # noqa: E402
import ncl  # noqa: E402
rng = np.random.default_rng(7)
ok = True
for dA, dB in ((2, 3), (2, 2)):
    d = dA * dB
    rho = K.ens_hs(3000, rng, d)
    mu, lam = K.spectra(rho, dA, dB); m = K.moments(mu, lam, 4)
    C3 = m["p3"] - m["I3"]
    MF = ncl.matrices(rho, dA, dB); MT = ncl.matrices(K.pt_A(rho, dA, dB), dA, dB)
    # (1) S for L3[Y], L3[Z] = Scala-Sarbicki M-bar: Tr rho^3 -> (Tr rho^3 + Tr (rho^Gamma)^3)/2 in the (rho,rho) entry
    for k in ("Y", "Z"):
        S = (MF[f"L3[{k}]"] + MT[f"L3[{k}]"]) / 2
        SS = MF[f"L3[{k}]"].copy(); SS[:, 1, 1] += (m["I3"] - m["p3"]) / 2
        e = np.abs(S - SS).max(); print(f"{dA}x{dB} (1) S(L3[{k}]) vs Scala-Sarbicki M-bar: max diff {e:.1e}"); ok &= e < 1e-14
        # (3) F - S = (C3/2) E_11 exactly
        D = MF[f"L3[{k}]"] - S; E = np.zeros_like(D); E[:, 1, 1] = C3 / 2
        e = np.abs(D - E).max(); print(f"{dA}x{dB} (3) F-S = (C3/2) E_rho,rho for L3[{k}]: max diff {e:.1e}"); ok &= e < 1e-14
    # (2) S is PT-even: S(rho) = S(rho^Gamma)
    rT = K.pt_A(rho, dA, dB); MTT = ncl.matrices(K.pt_A(rT, dA, dB), dA, dB)
    e = max(np.abs((MF[n] + MT[n]) / 2 - (MT[n] + MTT[n]) / 2).max() for n in MF)
    print(f"{dA}x{dB} (2) S(rho) = S(rho^Gamma): max diff {e:.1e}"); ok &= e < 1e-14
    # (4) at k = 4 the odd part F-S is not confined to C4: rank / content diagnostic
    D = MF["L4[Y,rho]"] - (MF["L4[Y,rho]"] + MT["L4[Y,rho]"]) / 2
    print(f"{dA}x{dB} (4) L4[Y,rho] odd part: nonzero entries (|.|>1e-12) per matrix, median",
          np.median((np.abs(D) > 1e-12).sum((1, 2))))
    # (5) separable states: every F, S, T >= 0
    sep = K.separable_mixture(3000, rng, 4, dA, dB)
    A = ncl.matrices(sep, dA, dB); B = ncl.matrices(K.pt_A(sep, dA, dB), dA, dB)
    w = min(min(ncl.lmin(A[n]).min(), ncl.lmin(B[n]).min(), ncl.lmin((A[n] + B[n]) / 2).min()) for n in A)
    print(f"{dA}x{dB} (5) separable mixtures: min normalized lambda_min over F,S,T = {w:.2e}"); ok &= w > -1e-12
print("ALL OK" if ok else "FAILED")
