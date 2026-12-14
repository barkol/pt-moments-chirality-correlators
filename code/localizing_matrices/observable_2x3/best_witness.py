"""Experimental friendliness of the NCL4 advantage: for each L4 matrix and target state, choose the fixed
vector c minimising N_5sigma = (5 sum_o |a_o(c)| / W_c)^2 (W_c = c^T L c < 0, a_o = coefficient of the
permutation expectation value o; worst-case independent +-1 estimators). Targets: showcase centre and
all sampled NCL4 & ~OPPT4 states from the Monte Carlo of mc_ncl.py (mc_2x3/*/part_*.npz: rho_ncl4; parts not
stored in the repository). Output: data/localizing_matrices/observable_2x3/best.json.
Usage: python code/localizing_matrices/observable_2x3/best_witness.py"""
import glob, json
from multiprocessing import Pool
import numpy as np
from scipy.optimize import minimize
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import ncl, invariants as N  # noqa: E402
from family_scan import family  # noqa: E402

names = ncl.S_NAMES


def coefficients(P, Q):
    """dict orbit -> (4,4) coefficient matrix, and representative word."""
    A, rep = {}, {}
    for i in range(4):
        for j in range(4):
            for w, a in ncl.expand(ncl.RAYS[P], names[i], names[j], None if Q is None else ncl.RAYS[Q]).items():
                if len(w) == 0:
                    continue
                s, t = ncl.word_to_permutations(w)
                o = N.label(*N.canon(s, t))
                A.setdefault(o, np.zeros((4, 4)))[i, j] += a
                rep[o] = w
    return {o: (M + M.T) / 2 for o, M in A.items()}, rep


COEF = {k: coefficients(*k) for k in ncl.L4_KEYS}


def n5(c, L, A):
    W = c @ L @ c
    if W >= 0:
        return np.inf
    S1 = sum(abs(c @ M @ c) for M in A.values())
    return (5 * S1 / W) ** 2


def optimal_witness(rho):
    det, Ms = ncl.detect(rho[None], 2, 3, tol=1e-12)
    best = (np.inf, None, None)
    for (P, Q) in ncl.L4_KEYS:
        L = Ms[f"L4[{P},{Q}]"][0]
        w, V = np.linalg.eigh(L)
        if w[0] >= 0:
            continue
        A, _ = COEF[(P, Q)]
        r = minimize(lambda c: n5(c / np.linalg.norm(c), L, A), V[:, 0], method="Nelder-Mead",
                     options={"xatol": 1e-10, "fatol": 1e-6, "maxiter": 20000})
        c = r.x / np.linalg.norm(r.x)
        val = n5(c, L, A)
        if val < best[0]:
            best = (val, f"L4[{P},{Q}]", c, float(c @ L @ c), float(n5(V[:, 0], L, A)))
    return best


if __name__ == "__main__":
    z = json.load(open(inp("localizing_matrices", "observable_2x3", "family_window.json")))
    th = z["best"]["theta"]
    res = {"showcase": {}}
    for q in (0.445, 0.46, 0.47, 0.478):
        b = optimal_witness(family(th, q)[0])
        res["showcase"][q] = {"N5": b[0], "mat": b[1], "c": b[2].tolist(), "W": b[3], "N5_eigvec": b[4]}
        print("showcase q", q, b[1], f"W={b[3]:.2e} N5={b[0]:.2e} (eigvec {b[4]:.2e})", flush=True)
    for f in sorted(glob.glob(str(inp("localizing_matrices", "observable_2x3", "mc_2x3")) + "/*/")):
        ens = f.split("/")[-2]
        rhos = np.concatenate([np.load(p)["rho_ncl4"] for p in sorted(glob.glob(f + "part_*.npz"))])[:40]
        with Pool(6) as pool:
            bl = pool.map(optimal_witness, list(rhos))
        pairs = list(zip(bl, rhos))
        pairs = [(b, r) for b, r in pairs if b[1] is not None]
        bs = [b for b, _ in pairs]; rhos = [r for _, r in pairs]
        if not bs:
            continue
        i = int(np.argmin([b[0] for b in bs]))
        res[ens] = {"n": len(bs), "N5_best": bs[i][0], "N5_median": float(np.median([b[0] for b in bs])),
                    "mat": bs[i][1], "W": bs[i][3], "rho_best": [rhos[i].real.tolist(), rhos[i].imag.tolist()]}
        print(ens, {k: v for k, v in res[ens].items() if k != "rho_best"}, flush=True)
    json.dump(res, open(out("localizing_matrices", "observable_2x3", "best.json"), "w"), indent=1)
