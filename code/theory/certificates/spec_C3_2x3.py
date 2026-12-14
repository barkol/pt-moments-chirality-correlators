"""Qubit-qutrit (2x3) certificate for C_3: gauge-fixed parametrization (25 real variables) and symmetry group.

Variables: s1, s2, s3 (sigma = rho_B = diag s); M_x: traceless diagonal (2) + 3 Re + 3 Im; M_y: traceless diagonal (2)
+ Re02, Re12 + 3 Im; M_z: diagonal (3) + 3 Re + Im02, with D = 1 (x) sigma - 2 rho = sum_i sigma_i (x) M_i.
Gauge: Tr M_x = Tr M_y = 0, Im (M_z)_01 = Im (M_z)_12 = 0, Re (M_y)_01 = 0 (see README.md).
G_+ = 1 (x) sigma - D >= 0 <=> rho >= 0;  G_- = 1 (x) sigma + D >= 0 <=> rho^Gamma >= 0.
Target: t^d - t^(d-3) Tr D^3 with t = s1 + s2 + s3 (C_3 = Tr D^3 / 4)."""
import itertools, numpy as np
from common import PAULI, realify, sx, sy, sz
from hierarchy import *
OFF = [(0, 1), (0, 2), (1, 2)]
def E(kind, i, j=None):
    A = np.zeros((3, 3), complex)
    if kind == 'd': A[i, i] = 1
    elif kind == 't': A[i, i] = 1; A[i + 1, i + 1] = -1
    elif kind == 're': A[i, j] = A[j, i] = 1
    elif kind == 'im': A[i, j] = 1j; A[j, i] = -1j
    return A
def comp_basis(c):
    if c in (0, 1):
        B = [E('t', 0), E('t', 1)]
        B += [E('re', i, j) for i, j in OFF if not (c == 1 and (i, j) == (0, 1))]
        B += [E('im', i, j) for i, j in OFF]
    else:
        B = [E('d', k) for k in range(3)] + [E('re', i, j) for i, j in OFF] + [E('im', 0, 2)]
    return B
VARDEF = [('s', k, None) for k in range(3)]
for c in range(3):
    for Bm in comp_basis(c): VARDEF.append(('m', c, Bm))
NV = len(VARDEF)
SG = []; DM = []
for kind, c, Bm in VARDEF:
    if kind == 's':
        e = np.zeros((3, 3)); e[c, c] = 1
        SG.append(np.kron(np.eye(2), e).astype(complex)); DM.append(np.zeros((6, 6), complex))
    else:
        SG.append(np.zeros((6, 6), complex)); DM.append(np.kron(PAULI[c], Bm))
GP = [SG[a] - DM[a] for a in range(NV)]; GM = [SG[a] + DM[a] for a in range(NV)]

def gens():
    out = []
    I3 = np.eye(3)
    unit = [np.kron(np.eye(2), np.diag([1, -1, 1.])), np.kron(np.eye(2), np.diag([1, 1, -1.])), np.kron(sz, I3)]
    for U in unit + ['conj']:
        p = np.zeros(NV)
        for a in range(NV):
            for s in (1, -1):
                if U == 'conj' if isinstance(U, str) else False:
                    ok = np.allclose(GP[a].conj(), s * GP[a]) and np.allclose(GM[a].conj(), s * GM[a])
                else:
                    ok = np.allclose(U @ GP[a] @ U.conj().T, s * GP[a]) and np.allclose(U @ GM[a] @ U.conj().T, s * GM[a])
                if ok: p[a] = s
        assert np.all(p != 0), U
        u = np.concatenate([np.ones(6), -np.ones(6)]) if isinstance(U, str) else np.concatenate([np.diag(U).real] * 2)
        rng = np.random.default_rng(3); x = rng.normal(size=NV)
        for Gs in (GP, GM):
            G1 = realify(sum(x[a] * Gs[a] for a in range(NV))); G2 = realify(sum(p[a] * x[a] * Gs[a] for a in range(NV)))
            assert np.allclose(G2, np.diag(u) @ G1 @ np.diag(u))
        out.append((p, {'+': u, '-': u}))
    return out
GENS2 = gens()
FAMS = {'+': [realify(G) for G in GP], '-': [realify(G) for G in GM]}
T = {(0,): 1., (1,): 1., (2,): 1.}
F3 = {}
for a, b, c in itertools.product(range(3, NV), repeat=3):
    v = np.trace(DM[a] @ DM[b] @ DM[c]).real
    if abs(v) > 1e-14:
        m = mono_mul((a,), (b,), (c,)); F3[m] = F3.get(m, 0.) + v
LIN = monos(NV, 1); QUAD = monos(NV, 2)
def new(): return Problem(NV, FAMS, GENS2)
