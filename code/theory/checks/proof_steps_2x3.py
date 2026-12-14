#!/usr/bin/env python
"""Numerical check of the steps of the proof of |C_3| <= 1/36 (and |C_4| <= 1/27) for separable
2x3 states.  C_k = Tr[(rho^{T_A})^k] - Tr[rho^k], T_A on the qubit.

Every test prints PASS/FAIL (or INFO for results that, by design, show the failure of some route of proof).
The results of the expensive optimizations are saved after every test to the cache
data/theory_checks/proof_steps_2x3_cache.json (resume: a test found in the cache is skipped;
--from-scratch ignores the stored cache and recomputes everything, which takes more than 50 min).
Test 11 (the D form, C_3 = 1/4 Tr D^3, used by the certificates) is always computed live.

Run:  python proof_steps_2x3.py [--from-scratch] [--quick]
Output: data/theory_checks/proof_steps_2x3.log (+ the cache), or the same paths under $REPRO_OUTPUT.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/theory/
from repo_paths import inp, out
from console_log import log_to

CACHE = out('theory_checks', 'proof_steps_2x3_cache.json')
QUICK = '--quick' in sys.argv
if '--from-scratch' in sys.argv:
    cache = {}
else:
    src = inp('theory_checks', 'proof_steps_2x3_cache.json')
    cache = json.load(open(src)) if src.exists() else {}
log_to(out('theory_checks', 'proof_steps_2x3.log'))
def save_cache():
    tmp = str(CACHE) + '.tmp'
    json.dump(cache, open(tmp, 'w'), indent=1); os.replace(tmp, CACHE)

results = []
def report(name, ok, info=''):
    tag = ok if isinstance(ok, str) else ('PASS' if bool(ok) else 'FAIL')
    results.append((name, tag)); print(f'[{tag}] {name}  {info}', flush=True)

rng = np.random.default_rng(20261002)
TOL = 1e-12
# ---------------------------------------------------------------- algebra
sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1., -1]).astype(complex)
SIG = [sx, sy, sz]
def gellmann():
    l = np.zeros((8, 3, 3), complex)
    l[0][0, 1] = l[0][1, 0] = 1
    l[1][0, 1] = -1j; l[1][1, 0] = 1j
    l[2][0, 0] = 1; l[2][1, 1] = -1
    l[3][0, 2] = l[3][2, 0] = 1
    l[4][0, 2] = -1j; l[4][2, 0] = 1j
    l[5][1, 2] = l[5][2, 1] = 1
    l[6][1, 2] = -1j; l[6][2, 1] = 1j
    l[7] = np.diag([1, 1, -2]) / np.sqrt(3)
    return l
LAM = gellmann()
# f_abc from Tr(l_a [l_b, l_c]) = 4 i f_abc
FSU3 = (np.einsum('aij,bjk,cki->abc', LAM, LAM, LAM) - np.einsum('aij,cjk,bki->abc', LAM, LAM, LAM)).imag / 4
EPS = np.zeros((3, 3, 3))
for (i, j, k) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]: EPS[i, j, k] = 1; EPS[i, k, j] = -1

def pt_A(r, dA, dB):
    D = dA * dB
    return r.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(D, D)
def Ck(r, dA, dB, k):
    g = pt_A(r, dA, dB)
    return (np.trace(np.linalg.matrix_power(g, k)) - np.trace(np.linalg.matrix_power(r, k))).real
def rand_state(D, rank=None):
    rank = rank or D
    A = rng.normal(size=(D, rank)) + 1j * rng.normal(size=(D, rank)); r = A @ A.conj().T
    return r / np.trace(r).real
def rand_ket(d):
    v = rng.normal(size=d) + 1j * rng.normal(size=d); return v / np.linalg.norm(v)
def proj(v): return np.outer(v, v.conj())
def M_ops(r, dB):
    rr = r.reshape(2, dB, 2, dB)
    return [np.einsum('ij,jaib->ab', S, rr) for S in [np.eye(2)] + SIG]   # M_mu = Tr_A[(s_mu x 1) rho]
def T_23(r):
    return np.array([[np.trace(r @ np.kron(S, L)).real for L in LAM] for S in SIG])
def T_22(r):
    return np.array([[np.trace(r @ np.kron(S, P)).real for P in SIG] for S in SIG])
def F_T(T): return np.einsum('abc,a,b,c->', FSU3, T[0], T[1], T[2])
def fG(u, v, w): return np.einsum('abc,a,b,c->', FSU3, u, v, w)
def bloch3(v): return np.array([np.vdot(v, L @ v).real for L in LAM])
def sep_state(p, a, psi, dB):
    r = 0
    for pk, ak, vk in zip(p, a, psi):
        r = r + pk * np.kron((np.eye(2) + sum(ak[i] * SIG[i] for i in range(3))) / 2, proj(vk))
    return r

# ===================================================================== 1. identities
def test_identities():
    err1 = err2 = err3 = 0
    for _ in range(200):
        r = rand_state(6, rng.integers(1, 7))
        M = M_ops(r, 3)
        c3 = Ck(r, 2, 3, 3)
        err1 = max(err1, abs(c3 - (-1.5j * np.trace(M[1] @ (M[2] @ M[3] - M[3] @ M[2]))).real))
        err2 = max(err2, abs(c3 - 0.75 * F_T(T_23(r))))
        r2 = rand_state(4, rng.integers(1, 5))
        err3 = max(err3, abs(Ck(r2, 2, 2, 3) - 0.75 * np.linalg.det(T_22(r2))))
    report('1a C3 = -(3i/2) Tr(Mx[My,Mz])  (2x3, arbitrary states)', err1 < TOL, f'max err {err1:.1e}')
    report('1b C3 = (3/4) sum f_abc T_xa T_yb T_zc', err2 < TOL, f'max err {err2:.1e}')
    report('1c 2x2: C3 = (3/4) det T', err3 < TOL, f'max err {err3:.1e}')
    # f: antisymmetry, Casimir sum_bc f_abc^2 = 3
    anti = np.max(np.abs(FSU3 + FSU3.transpose(1, 0, 2)))
    cas = np.max(np.abs(np.einsum('abc,dbc->ad', FSU3, FSU3) - 3 * np.eye(8)))
    report('1d f antisymmetric, sum_bc f_abc f_dbc = 3 delta', anti < TOL and cas < TOL, f'{anti:.1e} {cas:.1e}')

# ===================================================================== 2. SVD
def test_svd():
    err = 0
    for _ in range(200):
        T = T_23(rand_state(6))
        E, s, GT = np.linalg.svd(T, full_matrices=False); G = GT.T
        err = max(err, abs(F_T(T) - np.linalg.det(E) * np.prod(s) * fG(G[:, 0], G[:, 1], G[:, 2])))
    report('2  F(T) = det(E) s1 s2 s3 f(g1,g2,g3)', err < TOL, f'max err {err:.1e}')

# ===================================================================== 3. f* = 1, ||T||_1
def test_fstar():
    if 'fstar' not in cache:
        best = 0
        def neg(x):
            Q, _ = np.linalg.qr(x.reshape(8, 3)); return -abs(fG(Q[:, 0], Q[:, 1], Q[:, 2]))
        for _ in range(60 if not QUICK else 10):
            best = max(best, -minimize(neg, rng.normal(size=24), method='BFGS').fun)
        cache['fstar'] = best; save_cache()
    best = cache['fstar']
    e = np.eye(8)
    q = fG(e[0], e[1], e[2]); sp1 = abs(fG(e[1], e[4], e[6]))
    # Bottcher-Wenzel: ||[X,Y]||_F^2 <= 2||X||^2||Y||^2 on random matrices
    bw = max(np.linalg.norm(X @ Y - Y @ X) ** 2 / (2 * np.linalg.norm(X) ** 2 * np.linalg.norm(Y) ** 2)
             for X, Y in [(lambda A: A + A.conj().T)(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))) for _ in range(2)] and
             [((lambda A: A + A.conj().T)(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))),
               (lambda A: A + A.conj().T)(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))) for _ in range(2000)])
    report('3a max |f(g1,g2,g3)| over orthonormal triples = 1 (attained on the qubit su(2))',
           abs(best - 1) < 1e-8 and abs(q - 1) < TOL, f'opt {best:.12f}, f_123={q}, spin-1 f_257={sp1}')
    report('3b Bottcher-Wenzel on random matrices (<=1)', bw <= 1 + 1e-12, f'max ratio {bw:.4f}')
    # ||T||_1 <= 2/sqrt3 for separable states; |beta_psi| = 2/sqrt3
    nb = max(abs(np.linalg.norm(bloch3(rand_ket(3))) - 2 / np.sqrt(3)) for _ in range(100))
    mx = 0
    for _ in range(300):
        n = rng.integers(1, 9); p = rng.dirichlet(np.ones(n))
        a = rng.normal(size=(n, 3)); a /= np.linalg.norm(a, axis=1, keepdims=True)
        T = T_23(sep_state(p, a, [rand_ket(3) for _ in range(n)], 3))
        mx = max(mx, np.linalg.svd(T, compute_uv=False).sum())
    report('3c |beta_psi| = 2/sqrt3, ||T||_1 <= 2/sqrt3 (separable)', nb < TOL and mx <= 2 / np.sqrt(3) + 1e-12,
           f'max ||T||_1 = {mx:.6f} <= {2/np.sqrt(3):.6f}')
    naive = 0.75 * (2 / (3 * np.sqrt(3))) ** 3
    report('3d naive chain (3/4)(B/3)^3 F* = 2/(27 sqrt3) vs 1/36', 'INFO',
           f'{naive:.6f} > {1/36:.6f}  -> the naive chain does NOT give 1/36')

# ===================================================================== 4. case of the qubit subspace
def test_qubit_V():
    # |P_V beta_psi| <= 1 for V = span(l1,l2,l3)  (= |psi0|^2+|psi1|^2)
    worst = max(np.linalg.norm(bloch3(v)[:3]) - (abs(v[0]) ** 2 + abs(v[1]) ** 2) for v in [rand_ket(3) for _ in range(500)])
    report('4a |P_V beta| = |psi_0|^2+|psi_1|^2 <= 1 for the qubit V', abs(worst) < TOL, f'{worst:.1e}')
    # separable states with the rows of T in V (qutrit supported on span{0,1})
    mx = 0; err = 0
    for _ in range(300):
        n = rng.integers(1, 8); p = rng.dirichlet(np.ones(n))
        a = rng.normal(size=(n, 3)); a /= np.linalg.norm(a, axis=1, keepdims=True)
        psi = []
        for _k in range(n):
            v = rand_ket(3); v[2] = 0; psi.append(v / np.linalg.norm(v))
        r = sep_state(p, a, psi, 3); T = T_23(r)
        c3 = Ck(r, 2, 3, 3); err = max(err, abs(c3 - 0.75 * np.linalg.det(T[:, :3])))
        mx = max(mx, abs(c3))
    report('4b qubit V: C3 = (3/4) det(T G), |C3| <= 1/36', err < TOL and mx <= 1 / 36 + 1e-12, f'err {err:.1e}, max|C3|*36={mx*36:.4f}')

# ===================================================================== 5. comparison with 2x2 for other subspaces V
def sep_param(x, n):
    p = x[:n] ** 2; p = p / p.sum()
    a = x[n:4 * n].reshape(n, 3); a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1)  # ball
    v = (x[4 * n:7 * n] + 1j * x[7 * n:10 * n]).reshape(n, 3); v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return p, a, v
def T_from(p, a, v):
    B = np.array([bloch3(vk) for vk in v]); return np.einsum('k,ki,ka->ia', p, a, B)
def test_V_map():
    n = 8
    families = []
    for phi in [0, 10, 20, 30, 45, 60]:
        t = np.deg2rad(phi); g3 = np.zeros(8); g3[2] = np.cos(t); g3[7] = np.sin(t)
        G = np.zeros((8, 3)); G[0, 0] = 1; G[1, 1] = 1; G[:, 2] = g3
        families.append((f'tilt {phi:2d} deg', G))
    G = np.zeros((8, 3)); G[1, 0] = 1; G[4, 1] = 1; G[6, 2] = 1; families.append(('spin-1 (l2,l5,l7)', G))
    for j in range(2):
        Q, _ = np.linalg.qr(rng.normal(size=(8, 3))); families.append((f'random V #{j}', Q))
    for name, G in families:
        key = 'Vmap:' + name
        if key not in cache:
            fV = abs(fG(G[:, 0], G[:, 1], G[:, 2]))
            Pp = np.eye(8) - G @ G.T
            bu = bc = 0
            restarts = 40 if not QUICK else 6
            for _ in range(restarts):
                # (a) unconstrained: |f(V)| * max |det(T G)|  -- upper estimate of the "comparison with 2x2" without the constraint on the rows
                res = minimize(lambda x: -abs(np.linalg.det(T_from(*sep_param(x, n)) @ G)), rng.normal(size=10 * n), method='BFGS')
                bu = max(bu, -res.fun * fV * 27)
                # (b) constrained: rows of T in V (penalty), value = actual |C3|*36
                def ob(x):
                    T = T_from(*sep_param(x, n)); return -abs(0.75 * F_T(T)) * 36 + 1e3 * np.sum((T @ Pp) ** 2)
                res = minimize(ob, rng.normal(size=10 * n), method='BFGS')
                T = T_from(*sep_param(res.x, n))
                if np.sum((T @ Pp) ** 2) < 1e-8: bc = max(bc, abs(0.75 * F_T(T)) * 36)
            cache[key] = dict(f=fV, unconstrained=bu, constrained=bc); save_cache()
        w = cache[key]
        ok = w['constrained'] <= 1 + 1e-6
        report(f'5 map V [{name}]: |f|={w["f"]:.4f}', ok,
               f'27|f|max|det TG| = {w["unconstrained"]:.4f}   max 36|C3| (rows of T in V) = {w["constrained"]:.4f}')

# ===================================================================== 6. ensemble form, Cauchy-Schwarz
def test_ensemble():
    e3 = e4 = 0
    for _ in range(100):
        n = rng.integers(2, 7); p = rng.dirichlet(np.ones(n))
        a = rng.normal(size=(n, 3)); a /= np.linalg.norm(a, axis=1, keepdims=True)
        A = [(np.eye(2) + sum(ak[i] * SIG[i] for i in range(3))) / 2 for ak in a]
        Bv = [rand_ket(3) for _ in range(n)]; Bm = [proj(v) for v in Bv]
        r = sep_state(p, a, Bv, 3)
        ta3 = np.einsum('kab,lbc,mca->klm', A, A, A).imag; tb3 = np.einsum('kab,lbc,mca->klm', Bm, Bm, Bm).imag
        ta4 = np.einsum('kab,lbc,mcd,nda->klmn', A, A, A, A).imag; tb4 = np.einsum('kab,lbc,mcd,nda->klmn', Bm, Bm, Bm, Bm).imag
        e3 = max(e3, abs(Ck(r, 2, 3, 3) - 2 * np.einsum('k,l,m,klm->', p, p, p, ta3 * tb3)))
        e4 = max(e4, abs(Ck(r, 2, 3, 4) - 2 * np.einsum('k,l,m,n,klmn->', p, p, p, p, ta4 * tb4)))
    report('6a C3 = 2 E[Im Tr(AAA) Im Tr(BBB)]', e3 < TOL, f'{e3:.1e}')
    report('6b C4 = 2 E[Im Tr(AAAA) Im Tr(BBBB)]', e4 < TOL, f'{e4:.1e}')
    # qubit: S3 = (3/8) det R, S4 = (1/8)(3 det R + s^T cof R s), s^T cof R s <= det R
    E3 = E4 = 0; viol = 0
    for _ in range(100):
        n = rng.integers(2, 7); p = rng.dirichlet(np.ones(n))
        b = rng.normal(size=(n, 3)); b /= np.linalg.norm(b, axis=1, keepdims=True)
        Pm = [(np.eye(2) + sum(bk[i] * SIG[i] for i in range(3))) / 2 for bk in b]
        S3 = np.einsum('k,l,m,klm->', p, p, p, np.einsum('kab,lbc,mca->klm', Pm, Pm, Pm).imag ** 2)
        S4 = np.einsum('k,l,m,n,klmn->', p, p, p, p, np.einsum('kab,lbc,mcd,nda->klmn', Pm, Pm, Pm, Pm).imag ** 2)
        R = np.einsum('k,ki,kj->ij', p, b, b); s = p @ b
        cof = np.array([[(-1) ** (i + j) * np.linalg.det(np.delete(np.delete(R, i, 0), j, 1)) for j in range(3)] for i in range(3)]).T
        E3 = max(E3, abs(S3 - 3 / 8 * np.linalg.det(R))); E4 = max(E4, abs(S4 - (3 * np.linalg.det(R) + s @ cof @ s) / 8))
        viol = max(viol, s @ cof @ s - np.linalg.det(R))
    report('6c qubit: S3 = (3/8) det R  (=> S3 <= 1/72)', E3 < TOL, f'{E3:.1e}')
    report('6d qubit: S4 = (3 det R + s^T cof R s)/8, s^T cof R s <= det R  (=> S4 <= 1/54)', E4 < TOL and viol < TOL, f'{E4:.1e}, {viol:.1e}')
    # |Im B| <= sqrt(x(1-x))/2 <= 1/4 in any d
    w = 0
    for _ in range(2000):
        d = rng.integers(2, 6); v = [rand_ket(d) for _ in range(3)]
        B = np.vdot(v[0], v[1]) * np.vdot(v[1], v[2]) * np.vdot(v[2], v[0]); x = abs(np.vdot(v[1], v[2])) ** 2
        w = max(w, abs(B.imag) - np.sqrt(x * (1 - x)) / 2)
    report('6e |Im B_klm| <= sqrt(x_lm(1-x_lm))/2 <= 1/4 (d=2..5)', w < TOL, f'{w:.1e}')

def S_ens(x, n, d, k):
    p = x[:n] ** 2; p = p / p.sum()
    v = (x[n:n + n * d] + 1j * x[n + n * d:]).reshape(n, d); v = v / np.linalg.norm(v, axis=1, keepdims=True)
    G = v.conj() @ v.T
    if k == 3:
        return np.einsum('k,l,m,klm->', p, p, p, np.einsum('kl,lm,mk->klm', G, G, G).imag ** 2)
    return np.einsum('k,l,m,n,klmn->', p, p, p, p, np.einsum('kl,lm,mn,nk->klmn', G, G, G, G).imag ** 2)
def test_lemma():
    for d in [3, 4]:
        for k, target in [(3, 1 / 72), (4, 1 / 54)]:
            key = f'lemma d={d} k={k}'
            if key not in cache:
                best = 0
                for n in ([3, 4, 6, 8] if not QUICK else [3, 5]):
                    for _ in range(25 if not QUICK else 4):
                        res = minimize(lambda x: -S_ens(x, n, d, k), rng.normal(size=n + 2 * n * d), method='L-BFGS-B')
                        best = max(best, -res.fun)
                cache[key] = best; save_cache()
            b = cache[key]
            report(f'7 lemma (numerically) d={d}: max S{k} = {"1/72" if k==3 else "1/54"}', b <= target * (1 + 1e-7) and b >= target * (1 - 1e-6), f'max/target = {b/target:.9f}')

# ===================================================================== 8. directly: separable 2x3 states, all states
def test_direct():
    for k, target in [(3, 1 / 36), (4, 1 / 27)]:
        key = f'sep2x3 C{k}'
        if key not in cache:
            best = 0
            for n in ([2, 3, 4, 6, 8] if not QUICK else [3, 6]):
                for _ in range(20 if not QUICK else 4):
                    def ob(x):
                        p, a, v = sep_param(x, n); return -abs(Ck(sep_state(p, a, v, 3), 2, 3, k))
                    best = max(best, -minimize(ob, rng.normal(size=10 * n), method='L-BFGS-B').fun)
            cache[key] = best; save_cache()
        b = cache[key]
        report(f'8 max |C{k}| over separable 2x3 states (2..8 products)', b <= target * (1 + 1e-7), f'max/target = {b/target:.9f}')
    # equality state: rho = (1/3) sum_i P(+e_i) x P(+e_i), e_i in the su(2) of the subspace {0,1}
    kets = [np.array([1, 1, 0]) / np.sqrt(2), np.array([1, 1j, 0]) / np.sqrt(2), np.array([1, 0, 0])]
    r = sep_state(np.ones(3) / 3, np.eye(3), kets, 3)
    report('8c equality state (qubit MUBs in a subspace of the qutrit)', abs(Ck(r, 2, 3, 3) - 1 / 36) < TOL and abs(Ck(r, 2, 3, 4) - 1 / 27) < TOL,
           f'C3*36={Ck(r,2,3,3)*36:.12f}, C4*27={Ck(r,2,3,4)*27:.12f}')
    # PT symmetry: C3(rho^Gamma) = -C3(rho) for separable states
    e = 0
    for _ in range(50):
        n = rng.integers(1, 7); p = rng.dirichlet(np.ones(n)); a = rng.normal(size=(n, 3)); a /= np.linalg.norm(a, axis=1, keepdims=True)
        r = sep_state(p, a, [rand_ket(3) for _ in range(n)], 3); g = pt_A(r, 2, 3)
        e = max(e, abs(Ck(g, 2, 3, 3) + Ck(r, 2, 3, 3)), -np.linalg.eigvalsh(g).min())
    report('8d rho^Gamma of a separable state is a state and C3(rho^Gamma) = -C3(rho)', e < 1e-12, f'{e:.1e}')
    # upper bound for ALL 2x3 states (universal conjecture)
    key = 'all2x3 C3max'
    if key not in cache:
        best = -1
        for _ in range(30 if not QUICK else 5):
            def ob(x):
                A = (x[:36] + 1j * x[36:]).reshape(6, 6); r = A @ A.conj().T; r /= np.trace(r).real; return -Ck(r, 2, 3, 3)
            best = max(best, -minimize(ob, rng.normal(size=72), method='L-BFGS-B').fun)
        cache[key] = best; save_cache()
    report('8e max C3 over ALL 2x3 states (conjecture: 1/36)', cache[key] <= 1 / 36 * (1 + 1e-7), f'max*36 = {cache[key]*36:.9f}')

# ===================================================================== 9. C4 w 2x2
def test_C4_2x2():
    e = 0; e2 = 0
    for _ in range(100):
        r = rand_state(4); T = T_22(r)
        ra = np.array([np.trace(r @ np.kron(S, np.eye(2))).real for S in SIG]); sb = np.array([np.trace(r @ np.kron(np.eye(2), S)).real for S in SIG])
        cof = np.linalg.det(T) * np.linalg.inv(T).T   # cofactor matrix (not the adjugate)
        e = max(e, abs(Ck(r, 2, 2, 4) - (0.75 * np.linalg.det(T) + 0.25 * ra @ cof @ sb)))
    report('9 2x2: C4 = (3/4) det T + (1/4) r^T cof(T) s', e < TOL, f'{e:.1e}')

# ===================================================================== 10. route through two-level compressions
def split_ab(r):
    M = M_ops(r, 3); tot = (-1.5j * np.trace(M[1] @ (M[2] @ M[3] - M[3] @ M[2]))).real
    a = 0
    for (i, j) in [(0, 1), (0, 2), (1, 2)]:
        P = np.zeros((3, 3)); P[i, i] = P[j, j] = 1; Q = np.kron(np.eye(2), P)
        a += Ck(Q @ r @ Q, 2, 3, 3)
    return tot, a, tot - a
def test_compressions():
    # (a) is exactly the sum of C3 of the three compressions (identity), (b) = cyclic terms 0->1->2
    e = 0
    for _ in range(100):
        r = rand_state(6); M = M_ops(r, 3)[1:]
        tot, a, b = split_ab(r)
        bb = 0
        for (i, j, k) in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
            bb += (-1.5j * (M[0][i, j] * M[1][j, k] * M[2][k, i] - M[0][i, j] * M[2][j, k] * M[1][k, i])).real
        e = max(e, abs(b - bb))
    report('10a C3 = (a) sum of C3 of the compressions {ij} + (b) three-level terms', e < TOL, f'{e:.1e}')
    kets = []
    for n_ in np.eye(3):
        th = np.arccos(n_[2]); ph = np.arctan2(n_[1], n_[0])
        kets.append(np.array([np.cos(th / 2) ** 2, np.sqrt(2) * np.cos(th / 2) * np.sin(th / 2) * np.exp(1j * ph), np.sin(th / 2) ** 2 * np.exp(2j * ph)]))
    r = sep_state(np.ones(3) / 3, np.eye(3), kets, 3)
    t0 = split_ab(r)
    U = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]; W = np.kron(np.eye(2), U)
    t1 = split_ab(W @ r @ W.conj().T)
    report('10b spin-1 example (coherent x,y,z): 36*(C3,a,b)', 'INFO',
           f'standard basis {np.round(np.array(t0)*36,4)}, random basis {np.round(np.array(t1)*36,4)}')
    key = 'compressions max a'
    if key not in cache:
        best = 0; rec = None; n = 8
        for _ in range(30 if not QUICK else 5):
            res = minimize(lambda x: -abs(split_ab(sep_state(*sep_param(x, n), 3))[1]), rng.normal(size=10 * n), method='L-BFGS-B')
            if -res.fun > best: best = -res.fun; rec = split_ab(sep_state(*sep_param(res.x, n), 3))
        cache[key] = [best] + list(rec); save_cache()
    b, c3, a, bb = cache[key]
    report('10c max |(a)| over separable states (fixed basis) > 1/36  => part (a) alone is not bounded by 1/36', 'INFO',
           f'36*max|a| = {b*36:.4f}; at this point 36*(C3,a,b) = ({c3*36:.4f},{a*36:.4f},{bb*36:.4f})')

# ===================================================================== 11. PPT form: C3 = (1/4) Tr D^3, D = 1 x rho_B - 2 rho
def test_D_form():
    e1 = e2 = e3 = 0
    for _ in range(300):
        d = int(rng.integers(2, 5)); r = rand_state(2 * d, int(rng.integers(1, 2 * d + 1)))
        rb = np.trace(r.reshape(2, d, 2, d), axis1=0, axis2=2); N = np.kron(np.eye(2), rb); D = N - 2 * r
        c3 = Ck(r, 2, d, 3)
        e1 = max(e1, abs(c3 - 0.25 * np.trace(D @ D @ D).real))
        e2 = max(e2, abs(c3 - (3 * np.trace(N @ r @ r) - 2 * np.trace(r @ r @ r) - np.trace(rb @ rb @ rb)).real))
        # rho^Gamma = (s_y x 1)(N - rho)(s_y x 1): PPT <=> -D <= N  (rho >= 0 <=> D <= N)
        Y = np.kron(sy, np.eye(d)) @ (N - r) @ np.kron(sy, np.eye(d))
        e3 = max(e3, np.max(np.abs(Y - pt_A(r, 2, d))))
    report('11a C3 = (1/4) Tr[(1 x rho_B - 2 rho)^3]  (2xd, d=2..4, arbitrary states)', e1 < TOL, f'{e1:.1e}')
    report('11b C3 = 3 Tr[(1 x rho_B) rho^2] - 2 Tr rho^3 - Tr rho_B^3', e2 < TOL, f'{e2:.1e}')
    report('11c rho^Gamma = (s_y x 1)(1 x rho_B - rho)(s_y x 1)  => PPT <=> -1xrho_B <= D <= 1xrho_B', e3 < TOL, f'{e3:.1e}')
    # rho_B = 1/d: K = d D, -1<=K<=1, Tr K = 0.  Bound h(t) = floor(t) + {t}^3 - t^3/(2d - ceil(t))^2, t = sum of the positive eigenvalues
    for d, target in [(2, 8 / 9), (3, 3 / 2)]:
        ts = np.concatenate([np.linspace(1e-9, d, 200001), np.arange(1, d + 1.0)])
        h = np.floor(ts) + (ts - np.floor(ts)) ** 3 - ts ** 3 / (2 * d - np.ceil(ts)) ** 2
        smp = 0
        for _ in range(20000):
            npos = int(rng.integers(1, 2 * d)); kp = rng.uniform(0, 1, npos); kn = rng.uniform(0, 1, 2 * d - npos)
            kn *= kp.sum() / kn.sum()
            if kn.max() <= 1: smp = max(smp, np.sum(kp ** 3) - np.sum(kn ** 3))
        report(f'11d PPT, rho_B = 1/{d}: max h(t) = {target:.4f} => C3 <= {target:.4f}/(4*{d}^3) = {"1/36" if d==2 else "1/72"}',
               abs(h.max() - target) < 1e-6 and smp <= target + 1e-12, f'max h = {h.max():.8f}, random {smp:.6f}')

for t in [test_identities, test_svd, test_fstar, test_qubit_V, test_V_map, test_ensemble, test_lemma, test_direct, test_C4_2x2, test_compressions, test_D_form]:
    t0 = time.time(); t(); print(f'   ({t.__name__}: {time.time()-t0:.1f}s)', flush=True)
nf = sum(1 for _, tg in results if tg == 'FAIL')
print(f'\nSummary: {len(results)} tests, FAIL: {nf}')
sys.exit(1 if nf else 0)
