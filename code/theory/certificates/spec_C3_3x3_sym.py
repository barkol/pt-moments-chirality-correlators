"""Single-party bound s_3(3) (two-qutrit C_3 certificate) as a polynomial problem: Sigma on Sym^2(C^3),
Sigma = B S B^+, B = [|00>,|11>,|22>,|01>+|10>,|02>+|20>,|12>+|21>] (integer), S >= 0 (6x6) <=> Sigma >= 0.
Target: C_n(Sigma) = Tr[(Sigma^Gamma)^n] - Tr[Sigma^n] (n = 3; n = 4 would additionally need the PPT condition).
Gauge U (x) U: Tr_2 Sigma diagonal (6 variables eliminated through equations with coefficients +-1), two phases:
Im S_{0,3} = Im S_{3,5} = 0. This leaves 28 real variables (entries of S), each |x_a| <= 1."""
import itertools, numpy as np
from hierarchy import *
d = 3
BV = []
for i in range(3):
    v = np.zeros(9); v[i*3+i] = 1; BV.append(v)
for i, j in [(0, 1), (0, 2), (1, 2)]:
    v = np.zeros(9); v[i*3+j] = 1; v[j*3+i] = 1; BV.append(v)
B = np.array(BV).T.astype(complex)            # 9 x 6
def pt(X): return X.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(9, 9)
# all variables of S: (kind, a, b)
FULL = [('d', a, a) for a in range(6)] + [(k, a, b) for a in range(6) for b in range(a+1, 6) for k in ('re', 'im')]
def Emat(kind, a, b):
    E = np.zeros((6, 6), complex)
    if kind == 'd': E[a, a] = 1
    elif kind == 're': E[a, b] = E[b, a] = 1
    else: E[a, b] = 1j; E[b, a] = -1j
    return E
EF = [Emat(*v) for v in FULL]
def red(X): return np.trace(X.reshape(3, 3, 3, 3), axis1=1, axis2=3)
# equations: off-diagonal Tr_2 Sigma = 0 (Re, Im for (0,1), (0,2), (1,2))
rows = []
for i, j in [(0, 1), (0, 2), (1, 2)]:
    for part in ('re', 'im'):
        r = []
        for E in EF:
            v = red(B @ E @ B.conj().T)[i, j]; r.append(v.real if part == 're' else v.imag)
        rows.append(np.array(r))
Aeq = np.array(rows)
assert np.allclose(Aeq, np.rint(Aeq))
# choose the variables to eliminate (coefficient +-1, each appearing in one equation only)
fix0 = [FULL.index(('im', 0, 3)), FULL.index(('im', 3, 5))]
elim = {}
for ri, r in enumerate(Aeq):
    for a in np.nonzero(np.abs(r) == 1)[0]:
        if a not in elim.values() and a not in fix0 and all(Aeq[rj, a] == 0 for rj in range(len(Aeq)) if rj != ri):
            elim[ri] = a; break
assert len(elim) == 6, elim
# phases: Im S_{0,3} and Im S_{3,5} (S_{0,3} ~ <00|..|01>, phase phi_1; S_{3,5} ~ <01|..|12>: phi_2 - phi_0 ...)
fix0 = [FULL.index(('im', 0, 3)), FULL.index(('im', 3, 5))]
assert not set(fix0) & set(elim.values())
KEEP = [a for a in range(len(FULL)) if a not in elim.values() and a not in fix0]
NV = len(KEEP)
# coefficient matrices S(x) = sum_k x_k SM[k] (with the eliminated variables substituted)
SM = []
for a in KEEP:
    M = EF[a].copy()
    for ri, e in elim.items():
        if Aeq[ri, a] != 0: M -= Aeq[ri, a] / Aeq[ri, e] * EF[e]
    SM.append(M)
assert all(np.allclose(M, np.rint(M.real) + 1j*np.rint(M.imag)) for M in SM)
SIG = [B @ M @ B.conj().T for M in SM]                 # 9x9, integer
for M in SIG:
    R = red(M); assert np.allclose(R - np.diag(np.diag(R)), 0)
def realify(H): return np.block([[H.real, -H.imag], [H.imag, H.real]])
FAMS = {'S': [realify(M) for M in SM], 'G': [realify(pt(M)) for M in SIG]}   # G: Sigma^Gamma >= 0 (PPT)
Tlin = {}
for k, M in enumerate(SIG):
    v = np.trace(M).real
    if abs(v) > 1e-12: Tlin[(k,)] = v
SIGD = [{(k,): red(M)[i, i].real for k, M in enumerate(SIG) if abs(red(M)[i, i]) > 1e-12} for i in range(3)]   # sigma_ii >= 0
def cubic(n):
    F = {}
    SG = [pt(M) for M in SIG]
    for ks in itertools.product(range(NV), repeat=n):
        v = np.trace(np.linalg.multi_dot([SG[k] for k in ks])) - np.trace(np.linalg.multi_dot([SIG[k] for k in ks]))
        if abs(v) > 1e-12:
            m = mono_mul(*[(k,) for k in ks]); F[m] = F.get(m, 0.) + v.real
    return {m: c for m, c in F.items() if abs(c) > 1e-12}
# group Z2^k: level signs (U (x) U, U = diag(+-1)) and complex conjugation
def gens():
    out = []
    for U in [np.diag([1, -1, 1.]), np.diag([1, 1, -1.]), 'conj']:
        p = np.zeros(NV)
        if isinstance(U, str):
            V = None
        else:
            V = np.diag([U[i, i]*U[i, i] for i in range(3)] + [U[0, 0]*U[1, 1], U[0, 0]*U[2, 2], U[1, 1]*U[2, 2]])
        for k, M in enumerate(SM):
            M2 = M.conj() if V is None else V @ M @ V
            for s in (1, -1):
                if np.allclose(M2, s*M): p[k] = s
        assert np.all(p != 0)
        u = np.concatenate([np.ones(6), -np.ones(6)]) if V is None else np.concatenate([np.diag(V)]*2)
        uG = np.concatenate([np.ones(9), -np.ones(9)]) if V is None else np.concatenate([np.kron(np.diag(U), np.diag(U))]*2)
        for k in range(NV):   # check: action on the family G
            A = FAMS['G'][k]; assert np.allclose(np.diag(uG) @ A @ np.diag(uG), p[k]*A)
        out.append((p, {'S': u, 'G': uG}))
    return out
FAMS = FAMS
GENS = gens()
LIN = monos(NV, 1); QUAD = monos(NV, 2)
def new(): return Problem(NV, FAMS, GENS)
def x_from_sigma(Sig):
    """Sigma (on Sym^2, in the gauge) -> x"""
    S = np.linalg.pinv(B) @ Sig @ np.linalg.pinv(B).conj().T
    full = [S[a, a].real if k == 'd' else (S[a, b].real if k == 're' else S[a, b].imag) for k, a, b in FULL]
    return np.array([full[a] for a in KEEP]), S
