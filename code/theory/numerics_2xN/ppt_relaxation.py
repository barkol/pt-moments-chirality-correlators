"""max C_n over PPT d_A x d_B states (relaxation of the separable set; equal to it for 2x2 and 2x3).
Penalty mu*sum(min(0, eig(rho^Gamma))^2) with increasing mu, then admixture of 1/D (or of the projector on Sym^2 for
sym=True) so that rho^Gamma >= 0 exactly.  Usage: python ppt_relaxation.py dA dB n STARTS [sym]"""
import numpy as np, sys
from scipy.optimize import minimize
from opt_lib import Fam, pt, Cn_grad
def solve(dA, dB, n, rng, sym=False):
    f = Fam('symall' if sym else 'all', dA, dB, (dA*(dA+1)//2) if sym else dA*dB, n)
    x = rng.normal(size=f.nx)
    for mu in [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7]:
        def fg(x):
            V, W = f.vecs(x); t = np.trace(V @ V.conj().T).real; rho = V @ V.conj().T / t
            c, G = Cn_grad(rho, dA, dB, n)
            w, U = np.linalg.eigh(pt(rho, dA, dB)); neg = np.minimum(w, 0)
            Gt = -G + pt((U * (2*mu*neg)) @ U.conj().T, dA, dB)
            gV = 2*(Gt @ V - np.trace(Gt @ rho).real*V)/t
            gz = (f.P.conj().T @ gV).ravel() if sym else gV.ravel()
            return -c + mu*(neg**2).sum(), np.concatenate([gz.real, gz.imag])
        x = minimize(fg, x, jac=True, method='L-BFGS-B', options=dict(maxiter=5000, gtol=1e-13, ftol=1e-16)).x
    rho = f.rho(x)
    if sym: P = f.P @ f.P.conj().T
    else: P = np.eye(dA*dB, dtype=complex)
    P = P / np.trace(P).real
    lm = np.linalg.eigvalsh(pt(rho, dA, dB)).min(); lp = np.linalg.eigvalsh(pt(P, dA, dB)).min()
    eps = 0 if lm >= 0 else (-lm)/(lp - lm)
    rho2 = (1-eps)*rho + eps*P
    return Cn_grad(rho2, dA, dB, n)[0], eps, rho2
if __name__ == '__main__':
    dA, dB, n, R = map(int, sys.argv[1:5]); sym = len(sys.argv) > 5 and sys.argv[5] == 'sym'
    rng = np.random.default_rng(1000*dA + 10*dB + n); vals = []
    for i in range(R):
        c, eps, rho = solve(dA, dB, n, rng, sym); vals.append(c)
    s = 36 if n == 3 else 27
    print(f'PPT{" sym" if sym else ""} {dA}x{dB} n={n}: max {s}C_{n} = {s*max(vals):.8f}  ({R} starts; median {s*np.median(vals):.6f})', flush=True)
