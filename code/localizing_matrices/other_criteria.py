"""Rigorous k-copy entanglement criteria built from permutation invariants beyond the PT moments.

Every criterion below is a NECESSARY condition for separability with an analytic proof
(references below); 'True' = entanglement detected. All inputs are k-copy permutation
invariants (k given per criterion).

  REN{k}   (k=2,3,4)  Tr rho^k > Tr rho_A^k  or  Tr rho^k > Tr rho_B^k        (Renyi/majorization, Nielsen-Kempe)
  PTM{k}   (k=3,4)    mu_k > Tr rho_A^k or mu_k > Tr rho_B^k                   (rho^Gamma of a separable state is a
                                                                                separable state with marginals rho_A^T, rho_B)
  RED{k}   (k=3,4)    p_k-OPPT test on the spectrum of Z/2, Z = rho_A (x) 1_3 - rho >= 0 for separable states
  CCNRM4   (k=4)      min sum_i s_i over 4 nonnegative s with sum s^2 = I_2, sum s^4 = r_4 exceeds 1
                      (r_4 = Tr[(R R^dag)^2], R = realignment; CCNR: ||R||_1 <= 1 for separable states)
  DV3      (k=3)      Tr[(rho - rho_A x rho_B)^2] > (1 - Tr rho_A^2)(1 - Tr rho_B^2)
                      (||R(rho - rho_A x rho_B)||_1 <= sqrt((1-A2)(1-B2)) for separable states, Zhang et al.
                       PRA 77, 060301 (2008); ||.||_1 >= ||.||_2)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "criteria_comparison"))
import criteria as K  # noqa: E402

dA, dB = 2, 3


def marginals(rho, dA=dA, dB=dB):
    n = rho.shape[0]
    R = rho.reshape(n, dA, dB, dA, dB)
    return np.einsum("nabcb->nac", R), np.einsum("nabad->nbd", R)


def realign(rho, dA=dA, dB=dB):
    n = rho.shape[0]
    R = rho.reshape(n, dA, dB, dA, dB)       # [a,b,a',b']
    return R.transpose(0, 1, 3, 2, 4).reshape(n, dA * dA, dB * dB)   # [(a a'),(b b')]


def ptr(x, k):
    return (x ** k).sum(-1)


def ccnr_moment_min(r2, r4, nmax=4):
    """min sum sqrt(t) over t in R^nmax_{>=0} with sum t = r2, sum t^2 = r4 (KKT: <=2 distinct positive values)."""
    r2 = np.asarray(r2, float); r4 = np.asarray(r4, float)
    best = np.full(r2.shape, np.inf)
    for a in range(1, nmax + 1):
        # one value only: feasible iff r4 == r2^2/a (measure zero) -> treat with tolerance
        u = r2 / a
        ok1 = np.abs(a * u ** 2 - r4) < 1e-13
        best = np.where(ok1, np.minimum(best, a * np.sqrt(u)), best)
        for b in range(1, nmax + 1 - a):
            disc = a * b * (r4 * (a + b) - r2 ** 2)
            ok = disc >= -1e-15
            sd = np.sqrt(np.maximum(disc, 0))
            for sg in (1, -1):
                u = (a * r2 + sg * sd) / (a * (a + b))
                w = (r2 - a * u) / b
                good = ok & (u >= -1e-14) & (w >= -1e-14)
                val = a * np.sqrt(np.maximum(u, 0)) + b * np.sqrt(np.maximum(w, 0))
                best = np.where(good, np.minimum(best, val), best)
    return best


def invariants(rho):
    """All quantities needed by the criteria (vectorised)."""
    rA, rB = marginals(rho)
    mu = np.linalg.eigvalsh(rho)
    lam = np.linalg.eigvalsh(K.pt_A(rho, dA, dB))
    a = np.linalg.eigvalsh(rA)
    b = np.linalg.eigvalsh(rB)
    Z = np.einsum("nac,bd->nabcd", rA, np.eye(dB)).reshape(rho.shape) - rho
    z = np.linalg.eigvalsh(Z) / 2.0
    s = np.linalg.svd(realign(rho), compute_uv=False)
    X = rho - np.einsum("nac,nbd->nabcd", rA, rB).reshape(rho.shape)
    out = {"lam_min": lam[:, 0], "mu": mu, "lam": lam, "a": a, "b": b, "z": z, "s": s,
           "ccnr": s.sum(-1), "trX2": np.einsum("nij,nji->n", X, X).real}
    for k in (2, 3, 4):
        out[f"I{k}"] = ptr(mu, k); out[f"p{k}"] = ptr(lam, k)
        out[f"A{k}"] = ptr(a, k); out[f"B{k}"] = ptr(b, k); out[f"z{k}"] = ptr(z, k)
    out["r4"] = ptr(s ** 2, 2)
    return out


def criteria(v, tol=1e-10, with_red4=True):
    c = {}
    for k in (2, 3, 4):
        c[f"REN{k}"] = (v[f"I{k}"] > v[f"A{k}"] + tol) | (v[f"I{k}"] > v[f"B{k}"] + tol)
    for k in (3, 4):
        c[f"PTM{k}"] = (v[f"p{k}"] > v[f"A{k}"] + tol) | (v[f"p{k}"] > v[f"B{k}"] + tol)
    c["RED3"] = v["z3"] < K.oppt3_min(v["z2"]) - tol
    c["DV3"] = v["trX2"] > (1 - v["A2"]) * (1 - v["B2"]) + tol
    c["CCNRM4"] = ccnr_moment_min(v["I2"], v["r4"]) > 1 + tol
    if with_red4:
        r = c["RED3"].copy()
        for i in np.where(~r)[0]:
            r[i] = K.oppt4_detects(v["z2"][i], v["z3"][i], v["z4"][i], 6, tol)
        c["RED4"] = r
    return c
