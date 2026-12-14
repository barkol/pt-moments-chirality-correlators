"""Advantage family: rho(theta, q) = q |psi_theta><psi_theta| + (1-q) 1/4,  psi_theta = cos th |00> + sin th |11>,
optionally with local amplitude damping gamma on both qubits (nonzero Bloch vectors).
Computes the thresholds q*(theta) of ENT, P3PPT, D3, OPPT3, C3, C4 -> data/criteria_comparison/family.npz
(compute-if-missing; --force recomputes). In addition: the best advantage point, the number of shots for 5 sigma
(ideal and with the degradation factors f_k of the run with DD), and the tolerance to errors of f_k
-> family_results.json. Usage: python code/criteria_comparison/family_2x2.py [--force]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_paths import inp, out  # noqa: E402
import criteria as K  # noqa: E402

QS = np.linspace(0, 1, 20001)
THS = np.linspace(0.02, np.pi / 4, 157)
GAMMAS = [0.0, 0.05, 0.1, 0.2]
TOL = 1e-10
NAMES = ["ENT", "P3PPT", "D3", "OPPT3", "C3", "C4"]
F_K1 = {"I3": 0.768, "p3": 0.770, "I4": 0.626, "p4": 0.679}  # degradation factors f_k, 2x2, run with DD (processed/comparison_noDD_DD/K1)


def ad_kraus(g):
    return [np.array([[1, 0], [0, np.sqrt(1 - g)]]), np.array([[0, np.sqrt(g)], [0, 0]])]


def amplitude_damping(rho, g):
    if g == 0:
        return rho
    Ks = [np.kron(a, b) for a in ad_kraus(g) for b in ad_kraus(g)]
    return sum(Kk @ rho @ Kk.conj().T for Kk in Ks)


def states(th, g, qs=QS):
    psi = np.array([np.cos(th), 0, 0, np.sin(th)])
    R = qs[:, None, None] * np.outer(psi, psi)[None] + (1 - qs[:, None, None]) * np.eye(4) / 4
    if g:
        Ks = [np.kron(a, b) for a in ad_kraus(g) for b in ad_kraus(g)]
        R = sum(Kk @ R @ Kk.conj().T for Kk in Ks)
    return R


def flags(R):
    mu, lam = K.spectra(R)
    m = K.moments(mu, lam, 4)
    k3 = K.criteria_k3(m, TOL)
    k4 = K.criteria_k4(m, tol=TOL, with_oppt4=False)
    return {"ENT": lam[:, -1] < -TOL, **k3, "C4": k4["C4"]}, m, lam


def threshold(v):
    """Smallest q from which the criterion detects (monotonicity assumed and checked)."""
    if not v.any():
        return np.nan
    i = np.argmax(v)
    if not v[i:].all():
        return -np.argmax(v)  # signals non-monotonicity (negative)
    return QS[i]


def compute():
    thr = {}
    nonmono = 0
    for g in GAMMAS:
        T = np.zeros((len(THS), len(NAMES)))
        for it, th in enumerate(THS):
            f, _, _ = flags(states(th, g))
            for j, n in enumerate(NAMES):
                T[it, j] = threshold(f[n])
                if T[it, j] < 0:
                    nonmono += 1
        thr[f"threshold_g{g}"] = T
    thr["nonmono"] = nonmono
    return thr


def shots(m, f=None, sig=5.0):
    """Shots N (for each of the two moments) for significance sig of |C3| > 1/36; model: +-1 per shot, mean f*m."""
    fp = 1.0 if f is None else f["p3"]
    fi = 1.0 if f is None else f["I3"]
    v = (1 - (fp * m["p3"]) ** 2) / fp ** 2 + (1 - (fi * m["I3"]) ** 2) / fi ** 2
    marg = np.abs(m["p3"] - m["I3"]) - K.B3
    return sig ** 2 * v / marg ** 2, marg


if __name__ == "__main__":
    FN = inp("criteria_comparison", "family.npz")
    if not FN.exists() or "--force" in sys.argv:
        res = compute()
        FN = out("criteria_comparison", "family.npz")
        np.savez(FN, ths=THS, gammas=np.array(GAMMAS), names=np.array(NAMES), **res)
    D = np.load(FN)
    print("non-monotone thresholds:", int(D["nonmono"]))
    assert int(D["nonmono"]) == 0, "non-monotone threshold"
    res = {}
    for g in GAMMAS:
        T = D[f"threshold_g{g}"]
        jE, jO, jC = NAMES.index("ENT"), NAMES.index("OPPT3"), NAMES.index("C3")
        window = T[:, jO] - T[:, jC]
        ib = int(np.nanargmax(window))
        res[f"g{g}"] = {"max_window": float(window[ib]), "theta": float(THS[ib]),
                        "q_ENT": float(T[ib, jE]), "q_C3": float(T[ib, jC]), "q_OPPT3": float(T[ib, jO]),
                        "theta_advantage_range": [float(THS[window > 1e-3].min()), float(THS[window > 1e-3].max())] if (window > 1e-3).any() else None}
        print(f"gamma={g}: max window q_OPPT3-q_C3 = {window[ib]:.4f} at theta={THS[ib]:.3f} "
              f"(ENT {T[ib,jE]:.4f}, C3 {T[ib,jC]:.4f}, OPPT3 {T[ib,jO]:.4f}); theta range {res[f'g{g}']['theta_advantage_range']}")
    # best point: largest C3 margin among states missed by OPPT3 (gamma = 0), on the (theta, q) grid
    best = None
    for th in THS:
        f, m, lam = flags(states(th, 0.0))
        ok = f["C3"] & ~f["OPPT3"]
        if ok.any():
            marg = np.abs(m["p3"] - m["I3"]) - K.B3
            i = np.where(ok)[0][np.argmax(marg[ok])]
            if best is None or marg[i] > best[2]:
                best = (th, QS[i], marg[i])
    th, q, mg = best
    R = states(th, 0.0, np.array([q]))
    mu, lam = K.spectra(R)
    m = {k: float(v[0]) for k, v in K.moments(mu, lam, 4).items()}
    N1, _ = shots(m)
    Nf, _ = shots(m, F_K1)
    # "window centre" at the theta of the widest window: more robust against OPPT3 (distance from the OPPT3 boundary)
    ib = res["g0.0"]["theta"]
    qmid = 0.5 * (res["g0.0"]["q_C3"] + res["g0.0"]["q_OPPT3"])
    R2 = states(ib, 0.0, np.array([qmid]))
    mu2, lam2 = K.spectra(R2)
    m2 = {k: float(v[0]) for k, v in K.moments(mu2, lam2, 4).items()}
    N2, mg2 = shots(m2)
    N2f, _ = shots(m2, F_K1)
    # tolerance of the relative calibration error (worst case of opposite signs): delta*(p3+I3) < margin
    tol_best = mg / (m["p3"] + m["I3"])
    tol_mid = float(mg2) / (m2["p3"] + m2["I3"])
    res["best"] = {"theta": float(th), "q": float(q), "margin": float(mg), "C3": m["p3"] - m["I3"],
                        "lam_min": float(lam[0, -1]), "p2": m["p2"], "p3": m["p3"], "I3": m["I3"],
                        "p3min_OPPT3": float(K.oppt3_min(m["p2"])),
                        "N5sigma_ideal": float(N1), "N5sigma_fK1": float(Nf), "tol_delta_f": float(tol_best)}
    res["window_centre"] = {"theta": float(ib), "q": float(qmid), "margin": float(mg2), "C3": m2["p3"] - m2["I3"],
                          "lam_min": float(lam2[0, -1]), "p3_minus_p3min": float(m2["p3"] - K.oppt3_min(m2["p2"])),
                          "N5sigma_ideal": float(N2), "N5sigma_fK1": float(N2f), "tol_delta_f": float(tol_mid)}
    json.dump(res, open(out("criteria_comparison", "family_results.json"), "w"), indent=1)
    print(json.dumps(res["best"], indent=1))
    print(json.dumps(res["window_centre"], indent=1))
