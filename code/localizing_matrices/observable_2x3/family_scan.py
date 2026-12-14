"""Scan of rho(theta,q) = q|psi_theta><psi_theta| + (1-q) 1/6 (2x3), psi_theta = cos t|00> + sin t|11>.
Every pure 2x3 state is LU-equivalent to some psi_theta, so this is the full pure+white-noise family.
For each theta: detection thresholds in q of ENT, OPPT3, OPPT4, NCL3, NCL4 (and each L-matrix), C3.
Cache: data/localizing_matrices/observable_2x3/family_scan.npz (compute-if-missing).
Usage: python code/localizing_matrices/observable_2x3/family_scan.py [WORKERS]"""
import os
import numpy as np
from multiprocessing import Pool
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import criteria as K, ncl  # noqa: E402

TH = np.linspace(0.02, np.pi / 4, 40)
Q = np.linspace(0.20, 0.80, 1201)


def family(th, q):
    psi = np.zeros(6, complex); psi[0] = np.cos(th); psi[4] = np.sin(th)
    P = np.outer(psi, psi.conj())
    q = np.atleast_1d(q)[:, None, None]
    return q * P + (1 - q) * np.eye(6)[None] / 6


def one(th):
    rho = family(th, Q)
    mu, lam = K.spectra(rho, 2, 3)
    m = K.moments(mu, lam, 4)
    ent = lam[:, -1] < -1e-12
    k3 = K.criteria_k3(m, 1e-12)
    o4 = np.array([K.oppt4_detects(m["p2"][i], m["p3"][i], m["p4"][i], 6, 1e-12) for i in range(len(Q))])
    det, M = ncl.detect(rho, 2, 3, tol=1e-10)
    out = {"ENT": ent, "OPPT3": k3["OPPT3"], "OPPT4": o4, "C3": np.abs(m["p3"] - m["I3"]) > 1 / 36 + 1e-6}
    out.update(det)
    lmins = {k: ncl.lmin(v) for k, v in M.items()}
    return out, lmins


if __name__ == "__main__":
    FN = inp("localizing_matrices", "observable_2x3", "family_scan.npz")
    if not FN.exists():
        FN = out("localizing_matrices", "observable_2x3", "family_scan.npz")
        with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 20) as P:
            res = P.map(one, TH)
        keys = list(res[0][0])
        F = np.array([[r[0][k] for k in keys] for r in res])      # (th, key, q)
        lk = list(res[0][1])
        Lm = np.array([[r[1][k] for k in lk] for r in res])
        np.savez(FN, TH=TH, Q=Q, keys=np.array(keys), F=F, lkeys=np.array(lk), Lmin=Lm)
    z = np.load(FN)
    keys = list(z["keys"]); F = z["F"]; Qg = z["Q"]
    def threshold(row):
        # smallest q above which the flag stays on for the rest of the grid
        if not row.any():
            return np.nan
        last_off = np.where(~row)[0]
        return Qg[last_off[-1] + 1] if len(last_off) and last_off[-1] + 1 < len(Qg) else Qg[0]
    print("theta  sin2t  q_ENT  q_OPPT3  q_OPPT4  q_NCL3  q_NCL4  q_C3  window(OPPT4 - max(ENT,NCL4))  nonmonotone(NCL4)")
    for it, th in enumerate(z["TH"]):
        row = {k: F[it, keys.index(k)] for k in keys}
        pr = {k: threshold(row[k]) for k in ("ENT", "OPPT3", "OPPT4", "NCL3", "NCL4", "C3")}
        window = pr["OPPT4"] - max(pr["ENT"], pr["NCL4"])
        nm = (row["NCL4"] & ~row["OPPT4"]).sum()
        print(f"{th:.3f} {np.sin(2*th):.3f} " + " ".join(f"{pr[k]:.4f}" for k in pr) + f"  {window:+.4f}  n(NCL4&~OPPT4)={nm}")
