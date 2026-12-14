#!/usr/bin/env python
"""Independent check of the proof of |C_3| <= 1/36, |C_4| <= 1/27 for separable two-qubit states.

C_n = Tr[(rho^{T_A})^n] - Tr[rho^n] (convention of the paper). Every step of the proof is checked separately, with exact
sums over index tuples (no Monte Carlo): ensemble identity, Cauchy-Schwarz, qubit lemma, extremal states rho_+-,
random search over 2e4 separable states, mixtures of two product states, steps of the expansion of S_4.
Prints the maximal errors; exit code 1 if any exceeds TOL or an inequality is violated.
Usage: python two_qubit_bounds.py   (~20 s; the console output is the archived data/theory_checks/two_qubit_bounds.log)
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/theory/
from repo_paths import out
from console_log import log_to
log_to(out('theory_checks', 'two_qubit_bounds.log'))

rng = np.random.default_rng(20261002)
TOL = 1e-12
X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1]).astype(complex)
SIG = [X, Y, Z]
bad = []


def rand_state(d, pure=False):
    if pure:
        v = rng.normal(size=d) + 1j * rng.normal(size=d); v /= np.linalg.norm(v); return np.outer(v, v.conj())
    G = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); r = G @ G.conj().T; return r / np.trace(r).real


def ptA(rho, dA, dB):
    return rho.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(dA * dB, dA * dB)


def Cn(rho, dA, dB, n):
    P = ptA(rho, dA, dB)
    return (np.trace(np.linalg.matrix_power(P, n)) - np.trace(np.linalg.matrix_power(rho, n))).real


def trw(Ms, idx):
    M = np.eye(Ms[0].shape[0], dtype=complex)
    for i in idx: M = M @ Ms[i]
    return np.trace(M)


def ens_avg(p, n, f):
    return sum(np.prod([p[i] for i in idx]) * f(idx) for idx in itertools.product(range(len(p)), repeat=n))


def check(name, err, tol=TOL):
    print(f"  {name}: max error {err:.2e}")
    if not err <= tol: bad.append(f"{name}: {err:.2e}")


# --- 1. ensemble identity, arbitrary dimensions ---
print("1. C_n = 2 E[Im Tr(A..) Im Tr(B..)]  (2x2, 2x3, 3x3, 3x4; n = 2..6; mixed and pure states)")
e1 = e1b = 0.0
for (dA, dB) in [(2, 2), (2, 3), (3, 3), (3, 4)]:
    for trial in range(6):
        m = rng.integers(2, 5); p = rng.dirichlet(np.ones(m)); pure = trial % 2 == 0
        A = [rand_state(dA, pure) for _ in range(m)]; B = [rand_state(dB, pure) for _ in range(m)]
        rho = sum(p[k] * np.kron(A[k], B[k]) for k in range(m))
        for n in range(2, 7):
            rhs = 2 * ens_avg(p, n, lambda idx: trw(A, idx).imag * trw(B, idx).imag)
            e1 = max(e1, abs(Cn(rho, dA, dB, n) - rhs))
            # step of the proof: E[Im a * Re b] = 0
            e1b = max(e1b, abs(ens_avg(p, n, lambda idx: trw(A, idx).imag * trw(B, idx).real)))
check("identity (ensemble form)", e1); check("E[Im alpha Re beta] = 0", e1b)

# --- 2. Cauchy-Schwarz ---
print("2. |C_n| <= 2 sqrt(S_n^A S_n^B)")
worst = -1.0
for _ in range(40):
    m = rng.integers(2, 6); p = rng.dirichlet(np.ones(m)); A = [rand_state(2) for _ in range(m)]; B = [rand_state(3) for _ in range(m)]
    rho = sum(p[k] * np.kron(A[k], B[k]) for k in range(m))
    for n in (3, 4):
        SA = ens_avg(p, n, lambda idx: trw(A, idx).imag ** 2); SB = ens_avg(p, n, lambda idx: trw(B, idx).imag ** 2)
        worst = max(worst, abs(Cn(rho, 2, 3, n)) - 2 * np.sqrt(SA * SB))
print(f"  max(|C_n| - 2 sqrt(SA SB)) = {worst:.2e} (must be <= 0)")
if worst > TOL: bad.append("Cauchy-Schwarz")


# --- 3. qubit lemma ---
def qubit(a): return 0.5 * (np.eye(2) + sum(a[i] * SIG[i] for i in range(3)))


def rand_ball(m, surface=False):
    v = rng.normal(size=(m, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
    return v if surface else v * rng.uniform(0, 1, size=(m, 1)) ** (1 / 3)


def adjugate(M):
    """Adjugate of a 3x3 matrix from its cofactors (valid also for singular M)."""
    return np.array([[(-1) ** (i + j) * np.linalg.det(np.delete(np.delete(M, j, 0), i, 1)) for j in range(3)] for i in range(3)])


print("3. qubit lemma")
e3 = e4 = eS3 = eS4 = eadj = 0.0; r3 = r4 = rdet = -1.0
for trial in range(60):
    m = rng.integers(2, 7); p = rng.dirichlet(np.ones(m)); a = rand_ball(m, surface=trial % 3 == 0); A = [qubit(x) for x in a]
    det3 = lambda i, j, k: np.linalg.det(np.array([a[i], a[j], a[k]]))
    for idx in itertools.product(range(m), repeat=3):
        e3 = max(e3, abs(trw(A, idx).imag - det3(*idx) / 4))
    for (k, l, mm, n) in itertools.product(range(m), repeat=4):
        e4 = max(e4, abs(trw(A, (k, l, mm, n)).imag - (det3(l, mm, n) + det3(k, mm, n) + det3(k, l, n) + det3(k, l, mm)) / 8))
    R = sum(p[k] * np.outer(a[k], a[k]) for k in range(m)); s = sum(p[k] * a[k] for k in range(m))
    adj = adjugate(R)   # cofactor form: R is singular for m = 2 product terms
    S3 = ens_avg(p, 3, lambda idx: trw(A, idx).imag ** 2); S4 = ens_avg(p, 4, lambda idx: trw(A, idx).imag ** 2)
    eS3 = max(eS3, abs(S3 - 3 / 8 * np.linalg.det(R))); eS4 = max(eS4, abs(S4 - (3 * np.linalg.det(R) + s @ adj @ s) / 8))
    eadj = max(eadj, abs(np.linalg.det(R - np.outer(s, s)) - (np.linalg.det(R) - s @ adj @ s)))
    assert np.linalg.eigvalsh(R - np.outer(s, s)).min() > -1e-14 and np.trace(R) <= 1 + 1e-14
    r3 = max(r3, S3 - 1 / 72); r4 = max(r4, S4 - np.linalg.det(R) / 2); rdet = max(rdet, np.linalg.det(R) - (np.trace(R) / 3) ** 3)
check("Im Tr(AAA) = det/4", e3); check("Im Tr(AAAA) = (1/8) sum det", e4)
check("S_3 = (3/8) det R", eS3); check("S_4 = (1/8)(3 det R + s^T adj R s)", eS4); check("det(R - ss^T) = det R - s^T adj R s", eadj)
print(f"  max(S_3 - 1/72) = {r3:.2e}, max(S_4 - det R/2) = {r4:.2e}, max(det R - (Tr R/3)^3) = {rdet:.2e} (all <= 0)")
if max(r3, r4, rdet) > TOL: bad.append("inequalities of the lemma")

# --- 4. theorem: extremal states and random search ---
print("4. two-qubit theorem")
ket = {"z+": np.array([1, 0]), "z-": np.array([0, 1]), "x+": np.array([1, 1]) / np.sqrt(2), "x-": np.array([1, -1]) / np.sqrt(2),
       "y+": np.array([1, 1j]) / np.sqrt(2), "y-": np.array([1, -1j]) / np.sqrt(2)}
for sg in "+-":
    rho = sum(np.outer(np.kron(ket[b + "+"], ket[b + sg]), np.kron(ket[b + "+"], ket[b + sg]).conj()) for b in "zxy") / 3
    c3, c4 = Cn(rho, 2, 2, 3), Cn(rho, 2, 2, 4)
    print(f"  rho_{sg}: 36 C_3 = {36 * c3:+.15f}, 27 C_4 = {27 * c4:+.15f}")
    check(f"rho_{sg} extremal", max(abs(abs(36 * c3) - 1), abs(abs(27 * c4) - 1)))
    a = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], float); R = a.T @ a / 3; s = a.mean(0)
    check(f"rho_{sg}: R = 1/3, |s|^2 = 1/3", max(np.abs(R - np.eye(3) / 3).max(), abs(s @ s - 1 / 3)))
mx3 = mx4 = 0.0
for _ in range(20000):
    m = rng.integers(2, 7); p = rng.dirichlet(np.ones(m) * rng.choice([0.3, 1, 3]))
    a = rand_ball(m, True); b = rand_ball(m, True)
    rho = sum(p[k] * np.kron(qubit(a[k]), qubit(b[k])) for k in range(m))
    mx3 = max(mx3, 36 * abs(Cn(rho, 2, 2, 3))); mx4 = max(mx4, 27 * abs(Cn(rho, 2, 2, 4)))
print(f"  2x10^4 random separable states: max 36|C_3| = {mx3:.4f}, max 27|C_4| = {mx4:.4f} (<= 1)")
if max(mx3, mx4) > 1 + TOL: bad.append("random search")

# --- 5. side remark: mixtures of two product states (C_k vanishes) ---
print("5. mixtures of two product states: max |C_k|, k = 3..8")
mk = {k: 0.0 for k in range(3, 9)}
for _ in range(300):
    p = rng.dirichlet([1, 1]); a = rand_ball(2, True); b = rand_ball(2, True)
    rho = sum(p[k] * np.kron(qubit(a[k]), qubit(b[k])) for k in range(2))
    for k in mk: mk[k] = max(mk[k], abs(Cn(rho, 2, 2, k)))
print("  " + ", ".join(f"k={k}: {v:.1e}" for k, v in mk.items()))

# --- 6. steps of the proof: eps eps R R v v = 2 v^T cof(R) v; signs of the mixed products (D_lmn,D_kln) and (D_kmn,D_klm) negative ---
print("6. steps of the expansion of S_4")
eps = np.zeros((3, 3, 3))
for (i, j, k), sg in {(0, 1, 2): 1, (1, 2, 0): 1, (2, 0, 1): 1, (0, 2, 1): -1, (2, 1, 0): -1, (1, 0, 2): -1}.items(): eps[i, j, k] = sg
e6 = 0.0; signs = {}
for _ in range(30):
    m = rng.integers(3, 6); p = rng.dirichlet(np.ones(m)); a = rand_ball(m)
    R = sum(p[k] * np.outer(a[k], a[k]) for k in range(m)); v = sum(p[k] * a[k] for k in range(m)); cof = np.linalg.det(R) * np.linalg.inv(R)
    e6 = max(e6, abs(np.einsum("pqr,PQR,pP,qQ,r,R->", eps, eps, R, R, v, v) - 2 * v @ cof @ v))
    e6 = max(e6, abs(np.einsum("pqr,PQR,pP,qQ,rR->", eps, eps, R, R, R) - 6 * np.linalg.det(R)))
    D = lambda i, j, k: np.linalg.det(np.array([a[i], a[j], a[k]]))
    terms = {"lmn": lambda k, l, mm, n: D(l, mm, n), "kmn": lambda k, l, mm, n: D(k, mm, n), "kln": lambda k, l, mm, n: D(k, l, n), "klm": lambda k, l, mm, n: D(k, l, mm)}
    names = list(terms)
    for x in range(4):
        for y in range(x + 1, 4):
            val = ens_avg(p, 4, lambda idx: terms[names[x]](*idx) * terms[names[y]](*idx))
            signs.setdefault((names[x], names[y]), set()).add(int(np.sign(round(val / (2 * v @ cof @ v), 9))))
            e6 = max(e6, abs(abs(val) - 2 * v @ cof @ v))
check("eps identities and |E[D_i D_j]| = 2 v^T cof v", e6)
print("  signs of pairs:", {"/".join(k): sorted(s) for k, s in signs.items()})
if signs[("lmn", "kln")] != {-1} or signs[("kmn", "klm")] != {-1} or sum(1 for s in signs.values() if s == {1}) != 4: bad.append("signs of pairs")

print("RESULT:", "OK" if not bad else "ERRORS: " + "; ".join(bad))
sys.exit(1 if bad else 0)
