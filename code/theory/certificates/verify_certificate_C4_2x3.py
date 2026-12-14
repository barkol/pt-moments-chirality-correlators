#!/usr/bin/env python
"""Independent EXACT (integer and rational arithmetic) verification of the qubit-qutrit certificate for C_4
    gamma * t^d - t^(d-4) * Tr[(1 (x) sigma) D^3]  =  sum of blocks  +  r(x),
(C_4 = Tr[(rho^Gamma)^4] - Tr[rho^4] = 1/2 Tr[(1 (x) sigma) D^3], D = 1 (x) sigma - 2 rho; the identity is checked below
on random states directly from the definition of C_4),
where (after bringing sigma = rho_B to diagonal form, t = Tr sigma = 1):
  x = (s1,s2,s3, M_x, M_y, M_z) in the gauge of README.md (25 variables),  sigma = diag(s),  D = sum_i sigma_i (x) M_i,
  Ghat_+ = realify(1 (x) sigma - D) >= 0  <=>  rho >= 0,
  Ghat_- = realify(1 (x) sigma + D) >= 0  <=>  rho^Gamma >= 0,
  sos block:  mult(x) * sum_j (sum_k L_kj m_k(x))^2,               mult in {1, s1, s2, s3}
  mat block:  mult(x) * sum_j u_j(x)^T Ghat_+-(x) u_j(x),  u_j[i] = sum_{k:(m_k,i)} L_kj m_k(x).
Every block is >= 0 on the feasible set, so Tr[N D^3] <= gamma - r(x) <= gamma + sum_a |r_a|,
because |x_a| <= 1 for every variable (|s_i| <= Tr sigma = 1, ||M_i|| <= ||D|| <= ||1 (x) sigma|| <= 1).
Result: C_4 = Tr[N D^3] / 2 <= 1/27 + delta'.
The script does not import the code that built the SDP; it rebuilds the parametrization from the definitions.
Usage: python verify_certificate_C4_2x3.py [CERT.npz]   (default: data/certificate_C4_2x3/cert_C4_g5.npz)
Exit code 0 = PASS, 1 = FAIL. Needs only numpy and python-flint."""
import sys, time, itertools
import numpy as np
from fractions import Fraction
import flint
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
from repo_paths import data

t0 = time.time()
C = np.load(sys.argv[1] if len(sys.argv) > 1 else data('certificate_C4_2x3', 'cert_C4_g5.npz'))
deg = int(C['deg']); KB = int(C['kbits']); nb = int(C['nblocks'])
gamma = Fraction(int(C['gamma'][0]), int(C['gamma'][1]))
ALLOWED_MULT = [[((), 1)]] + [[((i,), 1)] for i in range(3)]

# ---- matrices built from scratch (integer) ----
sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1, -1]).astype(complex)
OFF = [(0, 1), (0, 2), (1, 2)]
HB = []
# variables after gauge fixing (25): s0, s1, s2; then, for i = x, y, z, the basis matrices of M_i
def Eb(kind, i, j=None):
    A = np.zeros((3, 3), complex)
    if kind == 'd': A[i, i] = 1
    elif kind == 't': A[i, i] = 1; A[i + 1, i + 1] = -1
    elif kind == 're': A[i, j] = A[j, i] = 1
    elif kind == 'im': A[i, j] = 1j; A[j, i] = -1j
    return A
BASIS = {0: [Eb('t', 0), Eb('t', 1), Eb('re', 0, 1), Eb('re', 0, 2), Eb('re', 1, 2), Eb('im', 0, 1), Eb('im', 0, 2), Eb('im', 1, 2)],
        1: [Eb('t', 0), Eb('t', 1), Eb('re', 0, 2), Eb('re', 1, 2), Eb('im', 0, 1), Eb('im', 0, 2), Eb('im', 1, 2)],
        2: [Eb('d', 0), Eb('d', 1), Eb('d', 2), Eb('re', 0, 1), Eb('re', 0, 2), Eb('re', 1, 2), Eb('im', 0, 2)]}
SG, DM = [], []
for k in range(3):
    E = np.zeros((3, 3)); E[k, k] = 1; SG.append(np.kron(np.eye(2), E).astype(complex)); DM.append(np.zeros((6, 6), complex))
for i, P in enumerate([sx, sy, sz]):
    for Bm in BASIS[i]: SG.append(np.zeros((6, 6), complex)); DM.append(np.kron(P, Bm))
NV = len(SG); assert NV == 25
def realify(H): return np.block([[H.real, -H.imag], [H.imag, H.real]])
def toint(A):
    Ai = np.rint(A).astype(np.int64); assert np.array_equal(Ai, A); return Ai
GH = {1: [toint(realify(SG[a] - DM[a])) for a in range(NV)], -1: [toint(realify(SG[a] + DM[a])) for a in range(NV)]}

BASE = 32
def enc(cols):
    """cols: (n, deg) variable indices -> monomial key (sorted)."""
    c = np.sort(cols, axis=1)
    key = np.zeros(c.shape[0], dtype=np.int64)
    for j in range(c.shape[1]): key = key * BASE + (c[:, j] + 1)
    return key
def enc1(m):
    return int(enc(np.array([list(m)], dtype=np.int64).reshape(1, -1))[0])

# ---- target polynomial (integer): CS = t^d, F = t^(d-4) Tr[(1 (x) sigma) D^3] ----
def padd(P, m, c): P[m] = P.get(m, 0) + c
F3 = {}
for i in range(3):
  for a, b, c in itertools.product(range(3, NV), repeat=3):
    v = np.trace(SG[i] @ DM[a] @ DM[b] @ DM[c])
    assert float(v.real).is_integer() and float(v.imag).is_integer()
    if v: padd(F3, tuple(sorted((i, a, b, c))), complex(v))
for m in list(F3):
    assert F3[m].imag == 0; F3[m] = int(F3[m].real)
    if F3[m] == 0: del F3[m]
def pmul(P, Q):
    R = {}
    for m1, c1 in P.items():
        for m2, c2 in Q.items(): padd(R, tuple(sorted(m1 + m2)), c1 * c2)
    return R
Tp = {(0,): 1, (1,): 1, (2,): 1}
tk = {(): 1}
for _ in range(deg - 4): tk = pmul(tk, Tp)
F = pmul(tk, F3); CS = {(): 1}
for _ in range(deg): CS = pmul(CS, Tp)

# ---- right-hand side: sum of blocks, exactly, in units of 2^(-2 KB) ----
acc = {}
nterms = 0
for bi in range(nb):
    kind, fam = [int(v) for v in C[f'b{bi}_meta']]
    assert (kind == 0 and fam == 0) or (kind == 1 and fam in (1, -1)), 'unknown block type'
    assert C[f'b{bi}_L'].dtype == np.int64
    lab = C[f'b{bi}_lab']; mult = C[f'b{bi}_mult']; L = C[f'b{bi}_L']
    mlist = [(tuple(int(v) for v in r[:-1]), int(r[-1])) for r in mult]
    assert mlist in ALLOWED_MULT, f'multiplier not allowed: {mlist}'
    K = lab.shape[0]
    Lf = flint.fmpz_mat([[int(v) for v in row] for row in L.tolist()]) if L.shape[1] else None
    if Lf is None: continue
    Zt = Lf * Lf.transpose()                       # exactly PSD (Gram)
    Zo = np.array([int(v) for v in Zt.entries()], dtype=object).reshape(K, K)
    mm, mc = mlist[0]
    keys, vals = [], []
    if kind == 0:
        mon = lab
        k, l = np.meshgrid(np.arange(K), np.arange(K), indexing='ij'); k = k.ravel(); l = l.ravel()
        cols = np.concatenate([mon[k], mon[l], np.tile(np.array(mm, dtype=np.int64), (len(k), 1))], axis=1)
        keys.append(enc(cols)); vals.append(Zo[k, l] * mc)
    else:
        mon = lab[:, :-1]; idx = lab[:, -1]
        for a in range(NV):
            Ga = GH[fam][a][np.ix_(idx, idx)]
            k, l = np.nonzero(Ga)
            if len(k) == 0: continue
            cols = np.concatenate([mon[k], mon[l], np.full((len(k), 1), a, dtype=np.int64),
                                   np.tile(np.array(mm, dtype=np.int64), (len(k), 1))], axis=1)
            keys.append(enc(cols)); vals.append(Zo[k, l] * (Ga[k, l].astype(object) * mc))
    keys = np.concatenate(keys); vals = np.concatenate(vals)
    u, inv = np.unique(keys, return_inverse=True)
    s = np.zeros(len(u), dtype=object); np.add.at(s, inv, vals)
    for kk, vv in zip(u.tolist(), s.tolist()):
        acc[kk] = acc.get(kk, 0) + vv
    nterms += len(keys)
SC = 2 ** (2 * KB)
# r = gamma*CS - F - RHS/SC   (all monomials of degree deg)
res = {}
for m, c in CS.items(): res[enc1(m)] = res.get(enc1(m), Fraction(0)) + gamma * c
for m, c in F.items(): res[enc1(m)] = res.get(enc1(m), Fraction(0)) - c
for kk, vv in acc.items(): res[kk] = res.get(kk, Fraction(0)) - Fraction(vv, SC)
B = sum(abs(v) for v in res.values())
maxr = max(abs(v) for v in res.values())
deltaD = gamma - Fraction(2, 27) + B      # = 2 delta
print(f'degree {deg}, blocks {nb}, terms {nterms}, monomials in r: {len(res)}, max|r_a| = {float(maxr):.3e}')
print(f'gamma = {gamma} ({float(gamma):.13f}),  sum|r_a| = {float(B):.3e}')
print(f'PROVED: Tr[N D^3] <= {float(gamma + B):.13f},  i.e. C_4 <= 1/27 + delta,  delta = {float(deltaD / 2):.3e}')
print(f'(exactly: delta = {deltaD / 2})' if len(str(deltaD)) < 200 else '')
# ---------------- numerical checks (not part of the proof; they test the conventions) ----------------
def pt(r_): return r_.reshape(2, 3, 2, 3).transpose(2, 1, 0, 3).reshape(6, 6)
def to_gauge(rho):
    """2x3 state -> vector x (25) in the fixed gauge (gauge lemma in README.md) and D."""
    rb = np.trace(rho.reshape(2, 3, 2, 3), axis1=0, axis2=2); w, U = np.linalg.eigh(rb)
    rho = np.kron(np.eye(2), U.conj().T) @ rho @ np.kron(np.eye(2), U)
    D = np.kron(np.eye(2), np.diag(w)) - 2 * rho
    Ms = [0.5 * np.trace((np.kron(P, np.eye(3)) @ D).reshape(2, 3, 2, 3), axis1=0, axis2=2) for P in [sx, sy, sz]]
    r = np.array([np.trace(M).real for M in Ms])          # (1) U_A ~ SO(3): r -> z axis
    ez = r / np.linalg.norm(r) if np.linalg.norm(r) > 1e-14 else np.array([0, 0, 1.])
    e1 = np.cross(ez, [1., 0, 0]) if abs(ez[0]) < 0.9 else np.cross(ez, [0, 1., 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ez, e1)
    R = np.array([e1, e2, ez])
    Ms = [sum(R[i, j] * Ms[j] for j in range(3)) for i in range(3)]
    f1 = np.angle(Ms[2][0, 1]); f2 = f1 + np.angle(Ms[2][1, 2])   # (2) phases of U_B
    Ud = np.diag(np.exp(1j * np.array([0, f1, f2]))); Ms = [Ud @ M @ Ud.conj().T for M in Ms]
    th = np.arctan2(-Ms[1][0, 1].real, Ms[0][0, 1].real)          # (3) rotation about z
    Ms = [np.cos(th) * Ms[0] - np.sin(th) * Ms[1], np.sin(th) * Ms[0] + np.cos(th) * Ms[1], Ms[2]]
    D2 = sum(np.kron(P, M) for P, M in zip([sx, sy, sz], Ms))
    x = list(w)
    for c in range(3):
        Bm = np.array([np.concatenate([b_.real.ravel(), b_.imag.ravel()]) for b_ in BASIS[c]]).T
        tgt = np.concatenate([Ms[c].real.ravel(), Ms[c].imag.ravel()])
        co, *_ = np.linalg.lstsq(Bm, tgt, rcond=None); assert np.allclose(Bm @ co, tgt), 'gauge not reached'
        x += list(co)
    x = np.array(x)
    assert np.allclose(sum(x[a] * DM[a] for a in range(NV)), D2) and np.abs(x).max() <= 1 + 1e-12
    return x, D2
def ev(key, x):
    v = 1.0
    while key: v *= x[key % BASE - 1]; key //= BASE
    return v
def blocks_value(x): return sum(float(v) * ev(k, x) for k, v in acc.items()) / SC
def remainder_value(x): return sum(float(v) * ev(k, x) for k, v in res.items())
rng = np.random.default_rng(7)
err = 0
for _ in range(3):
    A = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6)); rho = A @ A.conj().T; rho /= np.trace(rho).real
    x, D = to_gauge(rho)
    N = np.kron(np.eye(2), np.diag(x[:3]))
    lhs = float(gamma) - np.trace(N @ D @ D @ D).real
    err = max(err, abs(lhs - blocks_value(x) - remainder_value(x)))
    c4 = (np.trace(np.linalg.matrix_power(pt(rho), 4)) - np.trace(np.linalg.matrix_power(rho, 4))).real
    err = max(err, abs(c4 - np.trace(N @ D @ D @ D).real / 2))   # identity C_4 = Tr[N D^3]/2 from the definition
print(f'identity check at 3 random points (2x3 states in the gauge): max difference {err:.1e}')
# extremal state (embedded 2x2 state, C_4 = 1/27): the sum of blocks should be ~ 0
rho = np.zeros((6, 6), complex)
for P in [sx, sy, sz]:
    wv, vv = np.linalg.eigh(P); u = vv[:, 1]; aa = np.outer(u, u.conj()); bb = np.zeros((3, 3), complex); bb[:2, :2] = aa
    rho += np.kron(aa, bb) / 3
x, D = to_gauge(rho)
c4 = (np.trace(np.linalg.matrix_power(pt(rho), 4)) - np.trace(np.linalg.matrix_power(rho, 4))).real
N = np.kron(np.eye(2), np.diag(x[:3]))
print(f'extremal state: 27 C_4 = {27 * c4:.12f},  Tr[N D^3] / 2 = {np.trace(N @ D @ D @ D).real / 2:.12f},  sum of blocks = {blocks_value(x):.2e}')
ok = err < 1e-9 and B < 1e-3 and deltaD / 2 < Fraction(1, 10**5) and abs(27 * c4 - 1) < 1e-12
print(('PASS' if ok else 'FAIL') + f'  C_4 <= 1/27 + delta,  delta = {float(deltaD/2):.4e}   ({time.time()-t0:.1f}s)')
sys.exit(0 if ok else 1)
