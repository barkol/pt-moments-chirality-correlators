"""Optimization of C_n = Tr[(rho^Gamma)^n] - Tr[rho^n] with an analytic gradient.
Families: 'sep' (K pure products a_k (x) b_k, weights from the norms), 'sym' (a_k (x) a_k: symmetric separable,
C_n = 2 S_n, S_n the single-party quantity of the reduction theorem), 'all' (any state rho = V V^+/Tr),
'symall' (any state on Sym^2). Run directly for a finite-difference check of the gradients."""
import numpy as np
from scipy.optimize import minimize
def pt(r, dA, dB): return r.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(dA*dB, dA*dB)
def mpow(X, k):
    R = np.eye(X.shape[0], dtype=X.dtype)
    for _ in range(k): R = R @ X
    return R
def Cn_grad(rho, dA, dB, n):
    G = pt(rho, dA, dB)
    c = (np.trace(mpow(G, n)) - np.trace(mpow(rho, n))).real
    gr = n * (pt(mpow(G, n - 1), dA, dB) - mpow(rho, n - 1))
    return c, (gr + gr.conj().T) / 2
def symproj(d):
    """isometry C^{d(d+1)/2} -> Sym^2(C^d)"""
    cols = []
    for i in range(d):
        for j in range(i, d):
            v = np.zeros(d*d); v[i*d+j] += 1; v[j*d+i] += 1; cols.append(v/np.linalg.norm(v))
    return np.array(cols).T.astype(complex)
class Fam:
    def __init__(s, kind, dA, dB, K, n, sign=+1):
        s.kind, s.dA, s.dB, s.K, s.n, s.sign = kind, dA, dB, K, n, sign
        D = dA*dB
        if kind == 'sep': s.nc = K*(dA+dB)
        elif kind == 'sym': assert dA == dB; s.nc = K*dA
        elif kind == 'all': s.nc = D*K
        elif kind == 'symall': assert dA == dB; s.P = symproj(dA); s.nc = s.P.shape[1]*K
        s.nx = 2*s.nc
    def vecs(s, x):
        z = x[:s.nc] + 1j*x[s.nc:]
        dA, dB, K = s.dA, s.dB, s.K
        if s.kind == 'sep':
            a = z[:K*dA].reshape(K, dA); b = z[K*dA:].reshape(K, dB)
            V = np.einsum('ki,kj->ijk', a, b).reshape(dA*dB, K); return V, (a, b)
        if s.kind == 'sym':
            a = z.reshape(K, dA); V = np.einsum('ki,kj->ijk', a, a).reshape(dA*dA, K); return V, (a,)
        if s.kind == 'all': return z.reshape(dA*dB, K), None
        if s.kind == 'symall': W = z.reshape(s.P.shape[1], K); return s.P @ W, W
    def rho(s, x):
        V, _ = s.vecs(x); return V @ V.conj().T / np.trace(V @ V.conj().T).real
    def fg(s, x):
        V, aux = s.vecs(x); t = np.trace(V @ V.conj().T).real; rho = V @ V.conj().T / t
        c, G = Cn_grad(rho, s.dA, s.dB, s.n)
        gV = 2*(G @ V - np.trace(G @ rho).real*V)/t      # real gradient with respect to (Re V, Im V) in complex form
        dA, dB, K = s.dA, s.dB, s.K
        if s.kind == 'sep':
            a, b = aux; g3 = gV.reshape(dA, dB, K)
            ga = np.einsum('ijk,kj->ki', g3, b.conj()); gb = np.einsum('ijk,ki->kj', g3, a.conj())
            gz = np.concatenate([ga.ravel(), gb.ravel()])
        elif s.kind == 'sym':
            (a,) = aux; g3 = gV.reshape(dA, dA, K)
            gz = (np.einsum('ijk,kj->ki', g3, a.conj()) + np.einsum('ijk,ki->kj', g3, a.conj())).ravel()
        elif s.kind == 'all': gz = gV.ravel()
        else: gz = (s.P.conj().T @ gV).ravel()
        g = np.concatenate([gz.real, gz.imag])
        return -s.sign*c, -s.sign*g
def run(fam, rng, iters=3000):
    x0 = rng.normal(size=fam.nx)
    r = minimize(fam.fg, x0, jac=True, method='L-BFGS-B', options=dict(maxiter=iters, gtol=1e-12, ftol=1e-15))
    return -fam.sign*r.fun, r.x   # C_n at the final point
def gradcheck():
    rng = np.random.default_rng(0)
    for kind, dA, dB in [('sep', 2, 3), ('sym', 3, 3), ('all', 2, 3), ('symall', 3, 3)]:
        for n in (3, 4):
            f = Fam(kind, dA, dB, 4, n); x = rng.normal(size=f.nx); v, g = f.fg(x)
            e = rng.normal(size=f.nx); h = 1e-6
            fd = (f.fg(x + h*e)[0] - f.fg(x - h*e)[0])/(2*h)
            print(kind, n, 'gradcheck', abs(fd - g @ e)/max(1e-12, abs(fd)))
if __name__ == '__main__': gradcheck()
