#!/usr/bin/env python
"""C_k = mu_k - I_k (k = 3, 4) for PPT entangled states: why the chirality cannot detect PPT entanglement.

States: P. Horodecki's 3x3 family sigma_a (Phys. Lett. A 232, 333 (1997)), 0 < a < 1 (9981 values of a);
his 2x4 family (same paper), whose partial transpose is isospectral with the state (so C_k = 0 identically);
the Tiles bound entangled state (complement of the Tiles unextendible product basis), also mixed with white noise.
For every state the code checks Tr = 1, rho >= 0 and rho^{T_A} >= 0.
Result: max |C_3| = 8.23e-3 for Horodecki 3x3 (C_3, C_4 < 0), C_3 = C_4 = 0 (to round-off) for 2x4 and Tiles.
Output: data/theory_checks/ppt_states_ck.json (~10 s)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
from repo_paths import out


def pt(r, dA, dB):  # (rho^{T_A})_{ij,kl} = rho_{kj,il}
    return r.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(dA * dB, dA * dB)
def Ck(r, dA, dB, k):
    t = pt(r, dA, dB); return float(np.trace(np.linalg.matrix_power(t, k)).real - np.trace(np.linalg.matrix_power(r, k)).real)
def horo33(a):  # P. Horodecki 1997, sigma_a (3x3)
    M = np.zeros((9, 9))
    for i in (0, 4, 8):
        for j in (0, 4, 8): M[i, j] = a
    for i in (1, 2, 3, 5, 7): M[i, i] = a
    M[6, 6] = M[8, 8] = (1 + a) / 2; M[6, 8] = M[8, 6] = np.sqrt(1 - a * a) / 2
    return M / (8 * a + 1)
def horo24(b):  # P. Horodecki 1997, 2x4
    M = np.eye(8) * b
    for (i, j) in ((0, 5), (1, 6), (2, 7)): M[i, j] = M[j, i] = b
    M[4, 4] = M[7, 7] = (1 + b) / 2; M[4, 7] = M[7, 4] = np.sqrt(1 - b * b) / 2
    return M / (7 * b + 1)
def tiles():    # (1 - P_UPB)/4, Tiles unextendible product basis in 3x3
    upb = []
    for i, j in ((0, 1), (7, 8), (2, 5), (3, 6)):
        v = np.zeros(9); v[i], v[j] = 1 / np.sqrt(2), -1 / np.sqrt(2); upb.append(v)
    upb.append(np.ones(9) / 3.0)
    return (np.eye(9) - sum(np.outer(v, v) for v in upb)) / 4
def chk(r, dA, dB):
    assert abs(np.trace(r) - 1) < 1e-12 and np.linalg.eigvalsh(r).min() > -1e-12 and np.linalg.eigvalsh(pt(r, dA, dB)).min() > -1e-12

res = {}
A = np.linspace(0.001, 0.999, 9981)
T = tiles(); chk(T, 3, 3)
c3 = []; c4 = []
for a in A:
    r = horo33(a); chk(r, 3, 3); c3.append(Ck(r, 3, 3, 3)); c4.append(Ck(r, 3, 3, 4))
c3 = np.array(c3); c4 = np.array(c4)
res["horodecki_3x3"] = {"C3_min": c3.min(), "C3_max": c3.max(), "a_at_max_abs_C3": float(A[np.argmax(abs(c3))]),
                        "C4_min": c4.min(), "C4_max": c4.max(), "a_at_max_abs_C4": float(A[np.argmax(abs(c4))]),
                        "samples_a_C3_C4": {f"{a:.2f}": [Ck(horo33(a), 3, 3, 3), Ck(horo33(a), 3, 3, 4)] for a in (0.1, 0.25, 0.5, 0.75, 0.9)}}
m = 0; iso = True
for b in A:
    r = horo24(b); chk(r, 2, 4); m = max(m, abs(Ck(r, 2, 4, 3)), abs(Ck(r, 2, 4, 4)))
    iso &= np.allclose(np.sort(np.linalg.eigvalsh(r)), np.sort(np.linalg.eigvalsh(pt(r, 2, 4))), atol=1e-12)
res["horodecki_2x4"] = {"max_abs_C3_C4": m, "isospectral_for_all_b": bool(iso)}
res["tiles_3x3"] = {"C3": Ck(T, 3, 3, 3), "C4": Ck(T, 3, 3, 4),
                    "with_white_noise_p_C3_C4": {f"{p:.1f}": [Ck(p * T + (1 - p) * np.eye(9) / 9, 3, 3, 3), Ck(p * T + (1 - p) * np.eye(9) / 9, 3, 3, 4)] for p in (0.2, 0.5, 0.8)}}
json.dump(res, open(out("theory_checks", "ppt_states_ck.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
print(f"Horodecki 3x3: max |C_3| = {max(abs(c3.min()), abs(c3.max())):.3e}, max |C_4| = {max(abs(c4.min()), abs(c4.max())):.3e}; "
      f"2x4: max |C_k| = {m:.1e}; Tiles: C_3 = {res['tiles_3x3']['C3']:.1e}, C_4 = {res['tiles_3x3']['C4']:.1e}")
