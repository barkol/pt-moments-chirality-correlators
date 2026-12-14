"""Tomographic tests on the Hilbert-Schmidt two-qubit ensemble of the Monte Carlo of criteria (same seeds as mc_2x2.py:
10 parts of 1e5 states): fraction of the entangled states detected by ||T||_1 > 1, by det(T - r s^T) < -1/27 and by
C3 < -1/36, the number of separable states flagged by each test (must be 0), and whether every state detected by C3 is
detected by ||T||_1 > 1. Output: data/criteria_comparison/hs_fractions_detT_T1.json.
Usage: python code/criteria_comparison/hs_fractions_detT_T1.py"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import criteria as K  # noqa: E402
from repo_paths import out  # noqa: E402

name = "HS"
gen = K.ENSEMBLES_2x2[name]
P = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
res = []
for ip in range(10):
    rng = np.random.default_rng([zlib.crc32(name.encode()), ip])
    rho = gen(100000, rng)
    mu, lam = K.spectra(rho)
    m = K.moments(mu, lam, 4)
    ent = lam[:, -1] < -1e-10
    c3 = m["p3"] - m["I3"] < -1 / 36 - 1e-10
    T = np.empty((len(rho), 3, 3)); r = np.empty((len(rho), 3)); s = np.empty((len(rho), 3))
    for i in range(3):
        r[:, i] = np.einsum("nab,ba->n", rho, np.kron(P[i + 1], P[0])).real
        s[:, i] = np.einsum("nab,ba->n", rho, np.kron(P[0], P[i + 1])).real
        for j in range(3):
            T[:, i, j] = np.einsum("nab,ba->n", rho, np.kron(P[i + 1], P[j + 1])).real
    det = np.linalg.det(T - r[:, :, None] * s[:, None, :]) < -1 / 27
    t1 = np.linalg.svd(T, compute_uv=False).sum(1) > 1
    res.append((len(rho), ent.sum(), (det & ent).sum(), (c3 & ent).sum(), (t1 & ent).sum(), (det & ~ent).sum(), (t1 & ~ent).sum(),
                (c3 & ~ent).sum(), (c3 & ~t1).sum()))
n, e, d, c, t, fd, ft, fc, cnt = (int(x) for x in np.array(res).sum(0))
o = dict(ensemble=name, states=n, entangled=e, percent_of_entangled=dict(T1_norm=100 * t / e, det_T_minus_rs=100 * d / e, C3=100 * c / e),
         separable_flagged=dict(T1_norm=ft, det_T_minus_rs=fd, C3=fc), C3_detected_not_detected_by_T1_norm=cnt)
print(json.dumps(o, indent=1))
json.dump(o, open(out("criteria_comparison", "hs_fractions_detT_T1.json"), "w"), indent=1)
