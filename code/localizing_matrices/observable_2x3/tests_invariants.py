"""Sanity tests for invariants.py + enumeration table + Jacobian rank of the k-copy invariant map.
Output: data/localizing_matrices/observable_2x3/invariants_table.json (stdout: tests_invariants.log).
Usage: python code/localizing_matrices/observable_2x3/tests_invariants.py"""
import json
import numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import invariants as N  # noqa: E402
import criteria as K  # noqa: E402

rng = np.random.default_rng(1)
res = {}
for k in (2, 3, 4):
    reps = N.orbits(k)
    con = [r for r in reps if N.connected(*r)]
    res[f"k{k}"] = {"orbits": len(reps), "connected": len(con)}
    print(f"k={k}: orbits {len(reps)}, connected {len(con)}")
assert [res[f"k{k}"]["orbits"] for k in (2, 3, 4)] == [4, 11, 43]

for (dA, dB) in ((2, 2), (2, 3)):
    d = dA * dB
    rho = K.ens_hs(5, rng, d)
    mu, lam = K.spectra(rho, dA, dB)
    rA = np.einsum("nabcb->nac", rho.reshape(5, dA, dB, dA, dB))
    rB = np.einsum("nabad->nbd", rho.reshape(5, dA, dB, dA, dB))
    for k in (2, 3, 4):
        nm = N.named(k)
        chk = {f"I{k}": (mu ** k).sum(1), f"mu{k}": (lam ** k).sum(1),
               f"A{k}": np.trace(np.linalg.matrix_power(rA, k), axis1=1, axis2=2).real,
               f"B{k}": np.trace(np.linalg.matrix_power(rB, k), axis1=1, axis2=2).real}
        for key, (s, t) in nm.items():
            v = N.value(rho, s, t, dA, dB)
            err = np.abs(v - chk[key]).max()
            assert err < 1e-12, (key, err)
    print(f"{dA}x{dB}: named invariants OK")


def herm_basis(d):
    B = []
    for i in range(d):
        for j in range(i, d):
            if i == j:
                if i < d - 1:
                    M = np.zeros((d, d), complex); M[i, i] = 1; M[d - 1, d - 1] = -1; B.append(M)
            else:
                M = np.zeros((d, d), complex); M[i, j] = M[j, i] = 1; B.append(M)
                M = np.zeros((d, d), complex); M[i, j] = -1j; M[j, i] = 1j; B.append(M)
    return B


def jac_rank(dA, dB, kmax, rho):
    d = dA * dB
    B = herm_basis(d)
    h = 1e-5
    cols = []
    for M in B:
        Fp, _ = N.features((rho + h * M)[None], dA, dB, kmax)
        Fm, _ = N.features((rho - h * M)[None], dA, dB, kmax)
        cols.append((Fp - Fm)[0] / (2 * h))
    J = np.array(cols).T
    s = np.linalg.svd(J, compute_uv=False)
    return s


rk = {}
for (dA, dB) in ((2, 2), (2, 3)):
    d = dA * dB
    rho = K.ens_hs(1, rng, d)[0]
    for kmax in (2, 3, 4):
        s = jac_rank(dA, dB, kmax, rho)
        r = int((s > 1e-7 * s[0]).sum())
        F, labs = N.features(rho[None], dA, dB, kmax)
        rk[f"{dA}x{dB}_k{kmax}"] = {"features": len(labs), "rank": r, "sv_tail": s[max(r - 2, 0):r + 2].tolist()}
        print(f"{dA}x{dB} k<={kmax}: {len(labs)} real features, Jacobian rank {r}; orbit-space dim "
              f"{d*d-1-(dA*dA-1)-(dB*dB-1)}; sv around gap {s[max(r-2,0):r+2]}")
res["jacobian"] = rk

# enumeration table (k=3,4 connected orbits) with cycle types and names
tab = []
for k in (3, 4):
    nm = {v: kk for kk, v in N.named(k).items()}
    for (s, t) in N.orbits(k):
        if not N.connected(s, t):
            continue
        key = N.canon(s, t)
        ik = N.canon(N.inverse(s), N.inverse(t))
        tab.append({"k": k, "perm": N.label(*key), "ct_A": N.cycle_type(s), "ct_B": N.cycle_type(t),
                    "name": nm.get(key, ""), "self_conj": ik == key,
                    "conj_partner": N.label(*ik)})
res["table"] = tab
json.dump(res, open(out("localizing_matrices", "observable_2x3", "invariants_table.json"), "w"), indent=1)
print("OK")
