"""Identities used for the 2xN and 3x3 results (fast, a few seconds):
 T1  C_4 = 1/2 Tr[(1 (x) rho_B) D^3],  C_3 = 1/4 Tr D^3   (2xd, D = 1(x)rho_B - 2 rho), d = 2..5
 T2  2x2: C_4 = det T - 1/4 det(T - r s^T) = 3/4 det T + 1/4 r^T cof(T) s
 T3  C_n = 2 E[Im Tr(A..) Im Tr(B..)]  (separable decompositions, n = 3, 4, arbitrary d_A x d_B)
 T4  extremal state: 36 C_3 = 27 C_4 = 1 (embedded in 2xN and 3x3)
Output: data/theory_checks/identities_2x3_2xN.log"""
import numpy as np, itertools
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/theory/
from repo_paths import out
from console_log import log_to
log_to(out('theory_checks', 'identities_2x3_2xN.log'))
rng = np.random.default_rng(1)
def pt(r, dA, dB): return r.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(dA*dB, dA*dB)
def Cn(r, dA, dB, n):
    return (np.trace(np.linalg.matrix_power(pt(r, dA, dB), n)) - np.trace(np.linalg.matrix_power(r, n))).real
def rstate(D, rank=None):
    A = rng.normal(size=(D, rank or D)) + 1j*rng.normal(size=(D, rank or D)); r = A@A.conj().T; return r/np.trace(r).real
mx = 0
for d in range(2, 6):
    for _ in range(20):
        r = rstate(2*d); rb = np.trace(r.reshape(2, d, 2, d), axis1=0, axis2=2)
        N = np.kron(np.eye(2), rb); D = N - 2*r
        mx = max(mx, abs(Cn(r, 2, d, 4) - 0.5*np.trace(N@D@D@D).real), abs(Cn(r, 2, d, 3) - 0.25*np.trace(D@D@D).real))
print(f'T1 max|C4 - 1/2 Tr N D^3|, |C3 - 1/4 Tr D^3| (2xd, d=2..5): {mx:.1e}')
P = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1]).astype(complex)]
mx = 0
for _ in range(50):
    r = rstate(4)
    T = np.array([[np.trace(r@np.kron(a, b)).real for b in P] for a in P])
    ra = np.array([np.trace(r@np.kron(a, np.eye(2))).real for a in P]); sb = np.array([np.trace(r@np.kron(np.eye(2), b)).real for b in P])
    cof = np.linalg.det(T)*np.linalg.inv(T).T
    c4 = Cn(r, 2, 2, 4)
    mx = max(mx, abs(c4 - (np.linalg.det(T) - 0.25*np.linalg.det(T - np.outer(ra, sb)))), abs(c4 - (0.75*np.linalg.det(T) + 0.25*ra@cof@sb)))
print(f'T2 2x2 C4 formulas: {mx:.1e}')
def rpure(d):
    v = rng.normal(size=d) + 1j*rng.normal(size=d); v /= np.linalg.norm(v); return np.outer(v, v.conj())
mx = 0
for dA, dB, K in [(2, 3, 4), (3, 3, 3), (2, 5, 5), (3, 4, 3)]:
    p = rng.random(K); p /= p.sum(); A = [rpure(dA) for _ in range(K)]; B = [rpure(dB) for _ in range(K)]
    r = sum(pk*np.kron(a, b) for pk, a, b in zip(p, A, B))
    for n in (3, 4):
        s = 0
        for ks in itertools.product(range(K), repeat=n):
            w = np.prod(p[list(ks)])
            a = np.trace(np.linalg.multi_dot([A[k] for k in ks])); b = np.trace(np.linalg.multi_dot([B[k] for k in ks]))
            s += w*a.imag*b.imag
        mx = max(mx, abs(Cn(r, dA, dB, n) - 2*s))
print(f'T3 ensemble identity C_n = 2E[Im Im]: {mx:.1e}')
def ext(dA, dB):
    r = 0
    for Pm in P:
        w, v = np.linalg.eigh(Pm); u = v[:, 1]; a = np.zeros(dA, complex); a[:2] = u; b = np.zeros(dB, complex); b[:2] = u
        x = np.kron(a, b); r = r + np.outer(x, x.conj())/3
    return r
for dA, dB in [(2, 2), (2, 3), (2, 6), (3, 3)]:
    r = ext(dA, dB); print(f'T4 {dA}x{dB}: 36 C3 = {36*Cn(r, dA, dB, 3):.12f}, 27 C4 = {27*Cn(r, dA, dB, 4):.12f}')
