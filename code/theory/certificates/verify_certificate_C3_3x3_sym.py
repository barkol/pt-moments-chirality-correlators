#!/usr/bin/env python
"""Independent EXACT verification of the certificate for the single-party bound s_3(3) (d = 3, n = 3):
    gamma * t^deg - t^(deg-3) * C_3(Sigma)   (deg = 5; deg = 4 only for testing the pipeline)  =  sum of blocks  +  r(x)
for states Sigma on Sym^2(C^3). It does not import the code that built the SDP: the parametrization is rebuilt from scratch.
  Sigma = B S B^+,  B = [|00>,|11>,|22>,|01>+|10>,|02>+|20>,|12>+|21>]  (integer),  S >= 0 <=> Sigma >= 0,
  gauge U (x) U:  Tr_2 Sigma = diag(sigma_1, sigma_2, sigma_3)  (6 linear equations, 6 variables with coefficient +-1
  eliminated),  Im S_{0,3} = Im S_{3,5} = 0 (phases of a diagonal U);  28 variables x remain, |x_a| <= 1
  (|S_ab| <= ||S|| <= ||B^+||^2 ||Sigma|| <= 1; sharper: sum_a x_a^2 <= ||S||_F^2 <= (Tr S)^2 <= 1).
  t = Tr Sigma (linear form), multipliers: 1 or sigma_i >= 0.
  sos block:  mult * sum_j (sum_k L_kj m_k(x))^2;  mat block:  mult * sum_j u_j^T Shat(x) u_j,  Shat = realify(S(x)) >= 0.
Consequence: C_3(Sigma) <= gamma + sum|r_a|  ==>  S_3 = C_3(E[Pi (x) Pi])/2 <= 1/72 + delta/2 for every ensemble in C^3
and (Cauchy-Schwarz) |C_3| <= 1/36 + delta for all separable 2x3, 3x2 and 3x3 states.
Usage: python verify_certificate_C3_3x3_sym.py [CERT.npz]   (default: data/certificate_C3_3x3_sym/cert_sym3_g5.npz)
Exit code 0 = PASS, 1 = FAIL. Needs only numpy and python-flint."""
import sys, time, itertools
import numpy as np
from fractions import Fraction
import flint
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
from repo_paths import data

t0 = time.time()
C = np.load(sys.argv[1] if len(sys.argv) > 1 else data('certificate_C3_3x3_sym', 'cert_sym3_g5.npz'))
deg = int(C['deg']); KB = int(C['kbits']); nb = int(C['nblocks']); n = int(C['n']); assert n == 3 and deg in (4, 5)
gamma = Fraction(int(C['gamma'][0]), int(C['gamma'][1]))
# ---- parametrization from scratch ----
BV = []
for i in range(3):
    v = np.zeros(9, dtype=np.int64); v[4*i] = 1; BV.append(v)
for i, j in [(0, 1), (0, 2), (1, 2)]:
    v = np.zeros(9, dtype=np.int64); v[3*i+j] = 1; v[3*j+i] = 1; BV.append(v)
B = np.array(BV).T.astype(complex)
FULL = [('d', a, a) for a in range(6)] + [(k, a, b) for a in range(6) for b in range(a+1, 6) for k in ('re', 'im')]
def Emat(kind, a, b):
    E = np.zeros((6, 6), complex)
    if kind == 'd': E[a, a] = 1
    elif kind == 're': E[a, b] = E[b, a] = 1
    else: E[a, b] = 1j; E[b, a] = -1j
    return E
EF = [Emat(*v) for v in FULL]
def red(X): return np.trace(X.reshape(3, 3, 3, 3), axis1=1, axis2=3)
def pt(X): return X.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(9, 9)
Aeq = []
for i, j in [(0, 1), (0, 2), (1, 2)]:
    for part in (0, 1):
        Aeq.append([(red(B @ E @ B.conj().T)[i, j].real, red(B @ E @ B.conj().T)[i, j].imag)[part] for E in EF])
Aeq = np.rint(np.array(Aeq)).astype(np.int64)
fix0 = [FULL.index(('im', 0, 3)), FULL.index(('im', 3, 5))]
elim = {}
for ri in range(6):
    for a in np.nonzero(np.abs(Aeq[ri]) == 1)[0]:
        if a not in elim.values() and a not in fix0 and all(Aeq[rj, a] == 0 for rj in range(6) if rj != ri):
            elim[ri] = int(a); break
assert len(elim) == 6
KEEP = [a for a in range(len(FULL)) if a not in elim.values() and a not in fix0]
NV = len(KEEP); assert NV == 28
SM = []
for a in KEEP:
    M = EF[a].copy()
    for ri, e in elim.items():
        if Aeq[ri, a]: M -= Fraction(int(Aeq[ri, a]), int(Aeq[ri, e])).__float__() * EF[e]
    SM.append(M)
SIG = [B @ M @ B.conj().T for M in SM]
for M in SIG:                                   # gauge: Tr_2 Sigma diagonal for every variable
    R = red(M); assert np.allclose(R - np.diag(np.diag(R)), 0)
def toint(A):
    Ai = np.rint(A).astype(np.int64); assert np.array_equal(Ai, A); return Ai
def realify(H): return np.block([[H.real, -H.imag], [H.imag, H.real]])
SH = [toint(realify(M)) for M in SM]
TL = {(k,): int(toint(np.array([np.trace(M).real]))[0]) for k, M in enumerate(SIG) if np.trace(M).real != 0}
SIGD = [{(k,): int(round(red(M)[i, i].real)) for k, M in enumerate(SIG) if red(M)[i, i].real != 0} for i in range(3)]
ALLOWED = [sorted([((), 1)])] + [sorted(s.items()) for s in SIGD]

BASE = 32
def enc(cols):
    c = np.sort(cols, axis=1); key = np.zeros(c.shape[0], dtype=np.int64)
    for j in range(c.shape[1]): key = key * BASE + (c[:, j] + 1)
    return key
def enc1(m): return int(enc(np.array([list(m)], dtype=np.int64).reshape(1, -1))[0])
def padd(P, m, c): P[m] = P.get(m, 0) + c
def pmul(P, Q):
    R = {}
    for m1, c1 in P.items():
        for m2, c2 in Q.items(): padd(R, tuple(sorted(m1 + m2)), c1 * c2)
    return R
# ---- C_3(Sigma(x)) as an integer polynomial ----
SGT = [pt(M) for M in SIG]
F3 = {}
for a, b, c in itertools.combinations_with_replacement(range(NV), 3):
    tot = 0
    for p in set(itertools.permutations((a, b, c))):
        tot += np.trace(SGT[p[0]] @ SGT[p[1]] @ SGT[p[2]]) - np.trace(SIG[p[0]] @ SIG[p[1]] @ SIG[p[2]])
    assert abs(tot.imag) < 1e-9 and float(tot.real).is_integer()
    if round(tot.real): F3[(a, b, c)] = int(round(tot.real))
tk = {(): 1}
for _ in range(deg - 3): tk = pmul(tk, TL)
F = pmul(tk, F3); CS = {(): 1}
for _ in range(deg): CS = pmul(CS, TL)
# ---- sum of blocks, exactly ----
acc = {}; nterms = 0
for bi in range(nb):
    kind, fam = [int(v) for v in C[f'b{bi}_meta']]
    assert (kind == 0 and fam == 0) or (kind == 1 and fam == 1), 'unknown block type'
    lab = C[f'b{bi}_lab']; mult = C[f'b{bi}_mult']; L = C[f'b{bi}_L']; assert L.dtype == np.int64
    mlist = sorted((tuple(int(v) for v in r[:-1]), int(r[-1])) for r in mult)
    assert mlist in ALLOWED, f'multiplier not allowed: {mlist}'
    if L.shape[1] == 0: continue
    K = lab.shape[0]
    Lf = flint.fmpz_mat([[int(v) for v in row] for row in L.tolist()])
    Zo = np.array([int(v) for v in (Lf * Lf.transpose()).entries()], dtype=object).reshape(K, K)
    keys, vals = [], []
    for mm, mc in mlist:
        if kind == 0:
            k, l = np.meshgrid(np.arange(K), np.arange(K), indexing='ij'); k = k.ravel(); l = l.ravel()
            cols = np.concatenate([lab[k], lab[l], np.full((len(k), len(mm)), 0, dtype=np.int64) + np.array(mm, dtype=np.int64).reshape(1, -1)], axis=1)
            keys.append(enc(cols)); vals.append(Zo[k, l] * mc)
        else:
            mon = lab[:, :-1]; idx = lab[:, -1]
            for a in range(NV):
                Ga = SH[a][np.ix_(idx, idx)]; k, l = np.nonzero(Ga)
                if len(k) == 0: continue
                cols = np.concatenate([mon[k], mon[l], np.full((len(k), 1), a, dtype=np.int64),
                                       np.full((len(k), len(mm)), 0, dtype=np.int64) + np.array(mm, dtype=np.int64).reshape(1, -1)], axis=1)
                keys.append(enc(cols)); vals.append(Zo[k, l] * (Ga[k, l].astype(object) * mc))
    keys = np.concatenate(keys); vals = np.concatenate(vals)
    u, inv = np.unique(keys, return_inverse=True); s = np.zeros(len(u), dtype=object); np.add.at(s, inv, vals)
    for kk, vv in zip(u.tolist(), s.tolist()): acc[kk] = acc.get(kk, 0) + vv
    nterms += len(keys)
SC = 2 ** (2 * KB)
res = {}
for m, c in CS.items(): res[enc1(m)] = res.get(enc1(m), Fraction(0)) + gamma * c
for m, c in F.items(): res[enc1(m)] = res.get(enc1(m), Fraction(0)) - c
for kk, vv in acc.items(): res[kk] = res.get(kk, Fraction(0)) - Fraction(vv, SC)
Bsum = sum(abs(v) for v in res.values()); maxr = max(abs(v) for v in res.values())
# Sharper bound on the remainder: sum_a x_a^2 <= ||S||_F^2 <= (Tr S)^2 <= (Tr Sigma)^2 = 1 (S >= 0, Tr Sigma = sum_a S_aa ||b_a||^2 >= Tr S),
# so |x^alpha| <= m_alpha = prod_i (alpha_i/|alpha|)^(alpha_i/2) (maximum on the unit ball). m_alpha^2 is rational;
# we take a rational upper bound of its square root (isqrt on the scale 10^30, rounded up).
import math, collections
def m_up(key):
    cnt = collections.Counter()
    while key: cnt[key % BASE - 1] += 1; key //= BASE
    tot = sum(cnt.values()); m2 = Fraction(1)
    for e in cnt.values(): m2 *= Fraction(e, tot) ** e
    S_ = 10**30; v = math.isqrt(m2.numerator * S_ * S_ // m2.denominator) + 1
    return Fraction(v, S_)
Bball = sum(abs(v) * m_up(k) for k, v in res.items())
assert Bball <= Bsum
delta_box = gamma + Bsum - Fraction(1, 36)
delta = gamma + Bball - Fraction(1, 36)
print(f'remainder bound: box |x_a|<=1: sum|r_a| = {float(Bsum):.3e} (delta {float(delta_box):.3e});  ball sum x^2<=1: {float(Bball):.3e}')
print(f'degree {deg}, blocks {nb}, terms {nterms}, monomials in r: {len(res)}, max|r_a| = {float(maxr):.3e}')
print(f'gamma = {gamma} ({float(gamma):.13f}),  sum|r_a| = {float(Bsum):.3e}')
print(f'PROVED: C_3(Sigma) <= 1/36 + delta on Sym^2(C^3),  delta = {float(delta):.4e};  s_3(3) <= 1/72 + {float(delta/2):.4e}')
# ---- checks of the conventions (not part of the proof) ----
def ev(key, x):
    v = 1.0
    while key: v *= x[key % BASE - 1]; key //= BASE
    return v
def gauge(Sig):
    w, U = np.linalg.eigh(red(Sig)); W = np.kron(U.conj().T, U.conj().T); Sig = W @ Sig @ W.conj().T
    S = np.linalg.pinv(B) @ Sig @ np.linalg.pinv(B).conj().T
    Ud = np.diag(np.exp(1j * np.array([0, np.angle(S[0, 3]), np.angle(S[3, 5])]))); W = np.kron(Ud, Ud)
    Sig = W @ Sig @ W.conj().T; S = np.linalg.pinv(B) @ Sig @ np.linalg.pinv(B).conj().T
    full = [S[a, a].real if k == 'd' else (S[a, b].real if k == 're' else S[a, b].imag) for k, a, b in FULL]
    x = np.array([full[a] for a in KEEP]); assert np.allclose(sum(x[k]*SIG[k] for k in range(NV)), Sig)
    return x, Sig
rng = np.random.default_rng(11); err = 0
Pn = B / np.linalg.norm(B, axis=0)
for _ in range(3):
    A = rng.normal(size=(6, 6)) + 1j*rng.normal(size=(6, 6)); Sig = Pn @ (A @ A.conj().T) @ Pn.conj().T; Sig /= np.trace(Sig).real
    x, Sig = gauge(Sig)
    c3 = (np.trace(np.linalg.matrix_power(pt(Sig), 3)) - np.trace(np.linalg.matrix_power(Sig, 3))).real
    lhs = float(gamma) - c3
    err = max(err, abs(lhs - sum(float(v)*ev(k, x) for k, v in acc.items())/SC - sum(float(v)*ev(k, x) for k, v in res.items())))
print(f'identity check (3 random states on Sym^2 in the gauge): {err:.1e}')
Sig = 0
for P_ in [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1])]:
    w, v = np.linalg.eigh(P_); u = np.zeros(3, complex); u[:2] = v[:, 1]; uu = np.kron(u, u); Sig = Sig + np.outer(uu, uu.conj())/3
x, Sig = gauge(Sig)
c3 = (np.trace(np.linalg.matrix_power(pt(Sig), 3)) - np.trace(np.linalg.matrix_power(Sig, 3))).real
print(f'extremal state: 36 C_3 = {36*c3:.12f}, sum of blocks = {sum(float(v)*ev(k, x) for k, v in acc.items())/SC:.2e}')
ok = err < 1e-9 and delta < Fraction(1, 10**4) and abs(36*c3 - 1) < 1e-12
print(('PASS' if ok else 'FAIL') + f'  delta = {float(delta):.4e}  ({time.time()-t0:.1f}s)')
sys.exit(0 if ok else 1)
