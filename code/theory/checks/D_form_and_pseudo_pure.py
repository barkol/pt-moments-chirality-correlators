#!/usr/bin/env python
"""Independent check of (1) C_4 = 1/2 Tr[(1 x rho_B) D^3], C_3 = 1/4 Tr D^3 for 2xd, D = 1 x rho_B - 2 rho;
(2) the pseudo-pure threshold in 2xd: rho = q|psi><psi| + (1-q) 1/(2d) is separable (= PPT) <=> |C_3| <= 3q(1-q)^2/(4d^2),
C_3 = -3/4 q^3 (2cs)^2; (3) adversarial search: max |C_3| over psi under the PPT constraint (SLSQP, many starts) and
max |C_3| over ALL PPT 2xd states with the same I_2, I_3 (exact equality constraints in SLSQP). Negative control:
the bound replaced by 0.99 * 3q(1-q)^2/(4d^2) must produce violations.
Output: data/theory_checks/D_form_and_pseudo_pure.log. Runtime ~25 min (one thread).
Part (3b) is a local SLSQP search with equality constraints met to ~1e-10; its maximal ratio exceeds 1 by ~1e-6 because of
that tolerance and depends in the 7th decimal on the BLAS threading (the archived log: one thread; a run with 13 BLAS threads
on a loaded machine gave 1.0000010 for d = 4, 5, just above the 1 + 1e-6 acceptance threshold of this check)."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/theory/
from repo_paths import out
from console_log import log_to
log_to(out('theory_checks', 'D_form_and_pseudo_pure.log'))
from scipy.optimize import minimize
rng = np.random.default_rng(20261004)
def pt(r, d): return r.reshape(2, d, 2, d).transpose(2, 1, 0, 3).reshape(2*d, 2*d)
def ptr_A(r, d): return np.trace(r.reshape(2, d, 2, d), axis1=0, axis2=2)
def mp(A, n): return np.linalg.matrix_power(A, n)
def Cn(r, d, n): return (np.trace(mp(pt(r, d), n)) - np.trace(mp(r, n))).real
def random_state(d, k=None):
    k = k or rng.integers(1, 2*d+1)
    A = rng.normal(size=(2*d, k)) + 1j*rng.normal(size=(2*d, k)); r = A @ A.conj().T; return r/np.trace(r).real
def random_pure(d):
    v = rng.normal(size=2*d) + 1j*rng.normal(size=2*d); return v/np.linalg.norm(v)
def gr(q, d): return 3*q*(1-q)**2/(4*d**2)
t0 = time.time(); ok = True
print('(1) D form')
for d in range(2, 6):
    e3 = e4 = 0
    for _ in range(200):
        r = random_state(d); N = np.kron(np.eye(2), ptr_A(r, d)); D = N - 2*r
        e3 = max(e3, abs(Cn(r, d, 3) - np.trace(mp(D, 3)).real/4))
        e4 = max(e4, abs(Cn(r, d, 4) - np.trace(N @ mp(D, 3)).real/2))
    print(f'  d={d}: 200 states, max|C3 - TrD^3/4| = {e3:.1e}, max|C4 - Tr[N D^3]/2| = {e4:.1e}')
    ok &= e3 < 1e-13 and e4 < 1e-13
print('(2) pseudo-pure states, random psi, grid in q')
for d in range(2, 6):
    ef = 0; nz = 0; nz_neg = 0; maxpp = -1
    for _ in range(200):
        psi = random_pure(d); sv = np.linalg.svd(psi.reshape(2, d), compute_uv=False); cs2 = 2*sv[0]*sv[1]
        for q in np.linspace(0.02, 1, 50):
            r = q*np.outer(psi, psi.conj()) + (1-q)*np.eye(2*d)/(2*d)
            c3 = Cn(r, d, 3); ef = max(ef, abs(c3 + 0.75*q**3*cs2**2))
            ppt = np.linalg.eigvalsh(pt(r, d)).min() >= -1e-13
            if ppt: maxpp = max(maxpp, abs(c3)/gr(q, d))
            if abs(abs(c3) - gr(q, d)) > 1e-12:
                nz += (ppt != (abs(c3) <= gr(q, d)))
                nz_neg += (ppt != (abs(c3) <= 0.99*gr(q, d)))
    print(f'  d={d}: max|C3 - (-3/4 q^3 (2cs)^2)| = {ef:.1e}, mismatches [PPT <=> |C3|<=bound] = {nz}, '
          f'max |C3|/bound (PPT) = {maxpp:.12f};  negative control (bound*0.99): mismatches = {nz_neg}')
    ok &= ef < 1e-13 and nz == 0 and nz_neg > 0
print('  d=2: 3q(1-q)^2/(4*4) = 3q(1-q)^2/16:', all(abs(gr(q, 2) - 3*q*(1-q)**2/16) < 1e-16 for q in np.linspace(0, 1, 11)),
      '; d=3: = q(1-q)^2/12:', all(abs(gr(q, 3) - q*(1-q)**2/12) < 1e-16 for q in np.linspace(0, 1, 11)))
print('(3a) adversary over psi with the PPT constraint (SLSQP, 20 starts per (d,q))')
def vec2psi(x, d): v = x[:2*d] + 1j*x[2*d:]; return v/np.linalg.norm(v)
for d in range(2, 6):
    worst = 0
    for q in [0.3, 0.48, 0.5, 0.52, 0.7]:
        def rho(x): p = vec2psi(x, d); return q*np.outer(p, p.conj()) + (1-q)*np.eye(2*d)/(2*d)
        best = 0
        for s in range(20):
            res = minimize(lambda x: -abs(Cn(rho(x), d, 3))/gr(q, d), rng.normal(size=4*d), method='SLSQP',
                           constraints=[{'type': 'ineq', 'fun': lambda x: np.linalg.eigvalsh(pt(rho(x), d))}],
                           options={'maxiter': 500, 'ftol': 1e-14})
            r = rho(res.x)
            if np.linalg.eigvalsh(pt(r, d)).min() >= -1e-12: best = max(best, abs(Cn(r, d, 3))/gr(q, d))
        worst = max(worst, best)
    print(f'  d={d}: max |C3|/bound over PPT pseudo-pure states = {worst:.10f}')
    ok &= worst <= 1 + 1e-8
print('(3b) adversary over ALL PPT 2xd states with the same I_2, I_3 (SLSQP, equalities), 8 starts per (d,q)')
for d in range(2, 6):
    worst = 0; nconv = 0; ntot = 0
    for q in [0.3, 0.5, 0.7]:
        y = (1-q)/(2*d); I2 = (q+y)**2 + (2*d-1)*y**2; I3 = (q+y)**3 + (2*d-1)*y**3
        n = 2*d
        def rho(x):
            A = (x[:n*n] + 1j*x[n*n:]).reshape(n, n); r = A @ A.conj().T; return r/np.trace(r).real
        cons = [{'type': 'eq', 'fun': lambda x: [np.trace(mp(rho(x), 2)).real - I2, np.trace(mp(rho(x), 3)).real - I3]},
                {'type': 'ineq', 'fun': lambda x: np.linalg.eigvalsh(pt(rho(x), d))}]
        for s in range(8):
            x0 = rng.normal(size=2*n*n)
            res = minimize(lambda x: -abs(Cn(rho(x), d, 3))/gr(q, d), x0, method='SLSQP', constraints=cons,
                           options={'maxiter': 2000, 'ftol': 1e-14})
            r = rho(res.x); ntot += 1
            viol = max(abs(np.trace(mp(r, 2)).real - I2), abs(np.trace(mp(r, 3)).real - I3), max(0, -np.linalg.eigvalsh(pt(r, d)).min()))
            if viol < 1e-10:
                nconv += 1; worst = max(worst, abs(Cn(r, d, 3))/gr(q, d))
    print(f'  d={d}: converged {nconv}/{ntot}, max |C3|/bound = {worst:.10f}')
    ok &= worst <= 1 + 1e-6 and nconv > 0
print(('PASS' if ok else 'FAIL') + f'  ({time.time()-t0:.0f} s)')
sys.exit(0 if ok else 1)
