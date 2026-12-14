"""Best showcase window for rho(theta,q) = q|psi_theta><psi_theta| + (1-q) 1/6 (2x3):
precise thresholds (dense grid + bisection at the last switch) of ENT (analytic), OPPT3, OPPT4, NCL3, NCL4.
Also the explicit witness (eigenvector c of the violated L-matrix) at the window centre and its value.
Cache: data/localizing_matrices/observable_2x3/family_window.json (compute-if-missing).
Usage: python code/localizing_matrices/observable_2x3/family_window.py"""
import os, json
import numpy as np
from scipy.optimize import brentq
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import criteria as K, ncl  # noqa: E402
from family_scan import family  # noqa: E402

FN = inp("localizing_matrices", "observable_2x3", "family_window.json")


def flag(name, th, q):
    rho = family(th, q)
    if name == "OPPT4":
        mu, lam = K.spectra(rho, 2, 3); m = K.moments(mu, lam, 4)
        return bool(K.oppt4_detects(m["p2"][0], m["p3"][0], m["p4"][0], 6, 1e-13))
    if name == "OPPT3":
        mu, lam = K.spectra(rho, 2, 3); m = K.moments(mu, lam, 4)
        return bool(K.criteria_k3(m, 1e-13)["OPPT3"][0])
    det, _ = ncl.detect(rho, 2, 3, tol=1e-12)
    return bool(det[name][0])


def threshold(name, th, lo=0.2, hi=0.85, n=651):
    qs = np.linspace(lo, hi, n)
    f = np.array([flag(name, th, q) for q in qs])
    if not f[-1]:
        return np.nan
    off = np.where(~f)[0]
    if len(off) == 0:
        return lo
    a, b = qs[off[-1]], qs[off[-1] + 1]
    for _ in range(40):
        c = (a + b) / 2
        if flag(name, th, c): b = c
        else: a = c
    return b


if __name__ == "__main__":
    if not FN.exists():
        FN = out("localizing_matrices", "observable_2x3", "family_window.json")
        res = []
        for th in np.linspace(0.20, 0.30, 21):
            s, c = np.sin(th), np.cos(th)
            r = {"theta": th, "sin2t": np.sin(2 * th), "ENT": 1 / (1 + 6 * s * c)}
            for nm in ("OPPT3", "OPPT4", "NCL3", "NCL4"):
                r[nm] = threshold(nm, th)
            r["window"] = r["OPPT4"] - r["NCL4"]
            print({k: round(v, 5) for k, v in r.items()}, flush=True)
            res.append(r)
        best = max(res, key=lambda r: r["window"])
        th = best["theta"]; qc = (best["NCL4"] + best["OPPT4"]) / 2
        rho = family(th, qc)
        det, M = ncl.detect(rho, 2, 3, tol=1e-12)
        wit = {}
        for k, L in M.items():
            w, V = np.linalg.eigh(L[0])
            if w[0] < 0:
                wit[k] = {"lam_min": w[0], "c": V[:, 0].tolist(), "rel": w[0] / np.linalg.norm(L[0])}
        mu, lam = K.spectra(rho, 2, 3); m = K.moments(mu, lam, 4)
        lo, hi = K.oppt4_interval(m["p2"][0], m["p3"][0], 6)
        los, his = K.oppt4_slsqp(m["p2"][0], m["p3"][0], 6, starts=200)
        json.dump({"scan": res, "best": best, "q_centre": qc, "witnesses": wit,
                   "centre_moments": [m["p2"][0], m["p3"][0], m["p4"][0]], "oppt4_interval": [lo, hi],
                   "oppt4_interval_slsqp": [los, his], "lam_PT": lam[0].tolist()}, open(FN, "w"), indent=1)
    z = json.load(open(FN))
    b = z["best"]
    print("best:", {k: round(v, 4) for k, v in b.items()})
    print("centre q", z["q_centre"], "PT spectrum", np.round(z["lam_PT"], 5))
    print("p4 =", z["centre_moments"][2], "OPPT4 interval", z["oppt4_interval"], "SLSQP", z["oppt4_interval_slsqp"])
    for k, w in z["witnesses"].items():
        print(k, "lam_min", f"{w['lam_min']:.3e}", "rel", f"{w['rel']:.3e}", "c =", np.round(w["c"], 4))
