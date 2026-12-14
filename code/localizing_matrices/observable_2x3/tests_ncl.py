"""Gates for ncl.py: (1) Y = Om - rho is unitarily equivalent to rho^Gamma (2xN); (2) every matrix entry equals
its expansion into permutation invariants; (3) no false alarms on separable / PPT states (2x2, 2x3);
(4) 2x2: NCL never fires on PPT states. Output (stdout): data/localizing_matrices/observable_2x3/tests_ncl.log.
Usage: python code/localizing_matrices/observable_2x3/tests_ncl.py"""
import numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import criteria as K, ncl, invariants as N  # noqa: E402
rng = np.random.default_rng(5)
for dA, dB in ((2, 2), (2, 3)):
    d = dA * dB
    rho = K.ens_hs(50, rng, d)
    B = ncl.ops(rho, dA, dB)
    Y = B[2] - B[1]
    sy = np.kron(np.array([[0, -1j], [1j, 0]]), np.eye(dB))
    G = sy @ K.pt_A(rho, dA, dB) @ sy
    assert np.abs(G - Y).max() < 1e-13
    # (2) entries vs permutation invariants
    M = ncl.matrices(rho, dA, dB)
    names = ncl.S_NAMES
    err = 0
    nword = set()
    for P in ncl.L3_KEYS:
        for i in range(4):
            for j in range(4):
                t = ncl.expand(ncl.RAYS[P], names[i], names[j])
                val = sum(c * ncl.word_value(rho, w, dA, dB) for w, c in t.items())
                err = max(err, np.abs(val - M[f"L3[{P}]"][:, i, j]).max()); nword |= set(t)
    for (P, Q) in ncl.L4_KEYS:
        for i in range(4):
            for j in range(4):
                t = ncl.expand(ncl.RAYS[P], names[i], names[j], ncl.RAYS[Q])
                val = sum(c * ncl.word_value(rho, w, dA, dB) for w, c in t.items())
                Ms = M[f"L4[{P},{Q}]"]
                t2 = ncl.expand(ncl.RAYS[P], names[j], names[i], ncl.RAYS[Q])
                val2 = sum(c * ncl.word_value(rho, w, dA, dB) for w, c in t2.items())
                err = max(err, np.abs((val + val2) / 2 - Ms[:, i, j]).max()); nword |= set(t)
    print(f"{dA}x{dB}: Y ~ rho^Gamma OK; max |entry - permutation expansion| = {err:.1e}; distinct words {len(nword)}")
    assert err < 1e-12
    # (3) separable / PPT false alarms
    sep = K.separable_mixture(20000, rng, 6, dA, dB)
    det, _ = ncl.detect(sep, dA, dB)
    fa = {k: int(v.sum()) for k, v in det.items() if v.any()}
    hs = K.ens_hs(50000, rng, d)
    lam = np.linalg.eigvalsh(K.pt_A(hs, dA, dB))[:, 0]
    deth, Mh = ncl.detect(hs, dA, dB)
    fa2 = {k: int((v & (lam >= 0)).sum()) for k, v in deth.items() if (v & (lam >= 0)).any()}
    mins = {k: float(ncl.lmin(v[lam >= 0]).min()) for k, v in Mh.items()}
    print(f"   FA separable mixtures: {fa}; FA on {int((lam>=0).sum())} PPT HS states: {fa2}")
    print("   min normalised eigenvalue on PPT states:", {k: f"{v:.2e}" for k, v in mins.items()})
    assert not fa and not fa2
print("OK")
