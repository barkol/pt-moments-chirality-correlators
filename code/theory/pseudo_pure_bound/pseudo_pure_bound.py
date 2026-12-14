"""Pseudo-pure bound in 2 x d (equation (13) of the paper): rho_q = q|psi><psi| + (1-q) 1/(2d).  Claim: every separable
state with the same I_2, I_3 has |C_3| <= 3 q (1-q)^2 / (4 d^2) (sharp for q >= 1/(d+1)), and rho_q is entangled
<=> |C_3(rho_q)| > 3q(1-q)^2/(4d^2).
(A) grid: the formulas C_3 = -(3/4) q^3 (2cs)^2, PPT <=> 2cs <= (1-q)/(dq), separability -- from the definitions.
(B) adversary: max |C_3| over ALL PPT 2 x d states with a penalty on (I_2 - I_2*)^2 + (I_3 - I_3*)^2 and on negative
    eigenvalues of rho^Gamma; result after admixture to exact PPT feasibility, with the measured deviation of I_2, I_3.
Usage: python pseudo_pure_bound.py grid | adversary d NSTART NPROC
Outputs: data/pseudo_pure_bound/grid.log; data/pseudo_pure_bound/parts_adversarial/<d>_<q>_<block>.json (resumable)."""
import os, sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
from repo_paths import inp, out
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
from scipy.optimize import minimize
def pt(r, dA, dB): return r.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(dA*dB, dA*dB)
def C3(r, d): G = pt(r, 2, d); return (np.trace(G@G@G) - np.trace(r@r@r)).real
def rho_q(q, d, c, s):
    psi = np.zeros(2*d); psi[0] = c; psi[d+1] = s
    return q*np.outer(psi, psi) + (1-q)*np.eye(2*d)/(2*d)
def bound(q, d): return 3*q*(1-q)**2/(4*d*d)
def grid():
    lines = []
    for d in range(2, 7):
        e1 = e2 = e3 = 0; worst = -1
        for q in np.linspace(0.01, 1, 100):
            for x in np.linspace(0, 1, 201):        # x = 2cs
                th = np.arcsin(x)/2; c, s = np.cos(th), np.sin(th); r = rho_q(q, d, c, s)
                c3 = C3(r, d); e1 = max(e1, abs(c3 + 0.75*q**3*x*x))
                ppt = np.linalg.eigvalsh(pt(r, 2, d)).min() >= -1e-13
                e2 += ppt != (x <= (1-q)/(d*q) + 1e-12)
                if ppt: worst = max(worst, abs(c3) - bound(q, d) if q >= 1/(d+1) else abs(c3) - 0.75*q**3)
                ent = not ppt
                if q >= 1/(d+1) and abs(x - (1-q)/(d*q)) > 1e-9: e3 += ent != (abs(c3) > bound(q, d))
        lines.append(f'd={d}: max|C3 - formula| = {e1:.1e}, PPT mismatches {e2}, mismatches (entangled <=> |C3| > bound) {e3}, '
                   f'max(|C3|_PPT - bound) = {worst:+.1e}')
    # equality: q >= 1/(d+1), 2cs = (1-q)/(dq)
    for d in (2, 3, 4):
        q = 0.5; x = (1-q)/(d*q); th = np.arcsin(x)/2; r = rho_q(q, d, np.cos(th), np.sin(th))
        lines.append(f'equality d={d}, q=0.5: |C3| = {abs(C3(r, d)):.15f}, bound = {bound(q, d):.15f}, min eig rho^G = {np.linalg.eigvalsh(pt(r, 2, d)).min():+.1e}')
    print('\n'.join(lines)); open(out('pseudo_pure_bound', 'grid.log'), 'w').write('\n'.join(lines) + '\n')
PD = 'parts_adversarial'
MUS = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11]
def adversary_one(d, q, th, rng):
    tgt = rho_q(q, d, np.cos(th), np.sin(th)); I2 = np.trace(tgt@tgt).real; I3 = np.trace(tgt@tgt@tgt).real
    D = 2*d; nc = D*D
    def unpack(x):
        V = (x[:nc] + 1j*x[nc:]).reshape(D, D); t = np.trace(V@V.conj().T).real; return V, t, V@V.conj().T/t
    sg = rng.choice([-1, 1])
    if rng.random() < 0.5:
        x = rng.normal(size=2*nc)
    else:   # start from a random pseudo-pure state (arbitrary phi) + noise
        ph = rng.normal(size=D) + 1j*rng.normal(size=D); ph /= np.linalg.norm(ph)
        w = np.sqrt(np.full(D, (1-q)/D) + q*(np.arange(D) == 0)); Q, _ = np.linalg.qr(np.column_stack([ph, rng.normal(size=(D, D-1))]))
        V0 = (Q*w) + 1e-3*(rng.normal(size=(D, D)) + 1j*rng.normal(size=(D, D)))
        x = np.concatenate([V0.real.ravel(), V0.imag.ravel()])
    for mu in MUS:
        def fg(x):
            V, t, r = unpack(x); G = pt(r, 2, d); r2 = r@r
            c = (np.trace(G@G@G) - np.trace(r2@r)).real; gc = 3*(pt(G@G, 2, d) - r2)
            a = np.trace(r2).real - I2; b = np.trace(r2@r).real - I3
            w, U = np.linalg.eigh(G); neg = np.minimum(w, 0)
            f = -sg*c + mu*(a*a + b*b + (neg**2).sum())
            Gr = -sg*gc + mu*(2*a*2*r + 2*b*3*r2 + pt((U*(2*neg))@U.conj().T, 2, d))
            Gr = (Gr + Gr.conj().T)/2
            gV = 2*(Gr@V - np.trace(Gr@r).real*V)/t
            return f, np.concatenate([gV.real.ravel(), gV.imag.ravel()])
        x = minimize(fg, x, jac=True, method='L-BFGS-B', options=dict(maxiter=4000, gtol=1e-13, ftol=1e-16)).x
    V, t, r = unpack(x)
    lm = np.linalg.eigvalsh(pt(r, 2, d)).min(); eps = 0 if lm >= 0 else -lm/(1/D - lm)
    r2 = (1-eps)*r + eps*np.eye(D)/D
    # exact projection: spectrum (x, y, ..., y) with the same I_2, I_3, eigenvector of the largest eigenvalue (step of the proof)
    w, U = np.linalg.eigh(r); phi = U[:, -1]; rp = q*np.outer(phi, phi.conj()) + (1-q)*np.eye(D)/D
    return dict(C3=C3(r2, d), dI2=float(np.trace(r2@r2).real - I2), dI3=float(np.trace(r2@r2@r2).real - I3), eps=eps,
                C3proj=C3(rp, d), ppt_proj=float(np.linalg.eigvalsh(pt(rp, 2, d)).min()), dist_proj=float(np.abs(rp - r2).max()))
def adversary(d, NS, NP):
    import multiprocessing as mp
    pdir = out('pseudo_pure_bound', PD, is_dir=True)
    qs = [0.3, 0.4, 0.45, 0.48, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9]
    jobs = [(d, q, b) for q in qs for b in range(NS//5)]
    todo = [j for j in jobs if not os.path.exists(str(pdir) + '/%d_%.2f_%03d.json' % j)]
    print(f'd={d}: packages {len(jobs)}, to do {len(todo)}', flush=True)
    with mp.get_context('fork').Pool(NP) as P:
        for k, _ in enumerate(P.imap_unordered(work, todo)): 
            if (k+1) % 10 == 0: print(k+1, flush=True)
def work(j):
    d, q, b = j; fn = str(out('pseudo_pure_bound', PD, is_dir=True)) + '/%d_%.2f_%03d.json' % j
    rng = np.random.default_rng([d, int(q*100), b]); res = []
    for _ in range(5):
        th = rng.uniform(0, np.pi/4); res.append(dict(th=th, **adversary_one(d, q, th, rng)))
    json.dump(dict(d=d, q=q, block=b, res=res), open(fn + '.tmp', 'w')); os.replace(fn + '.tmp', fn)
if __name__ == '__main__':
    if sys.argv[1] == 'grid': grid()
    else: adversary(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
