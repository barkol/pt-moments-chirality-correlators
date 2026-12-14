"""Fibre search: is there a separable sigma with the same k-copy LU invariants as rho?

All LU-invariant k-copy data of rho are the numbers v_{s,t}(rho) (connected orbits, k' <= k).
If a separable sigma reproduces them, NO LU-invariant k-copy criterion can detect rho.
If the minimal mismatch stays clearly > 0 over many restarts, the optimal k-copy LU-invariant
criterion detects rho (numerical statement; not a certificate).

sigma = sum_m (a_m x b_m)(a_m x b_m)^dag / sum_m |a_m|^2 |b_m|^2   (M product terms; in 2x3 sep = PPT).
Solver: Levenberg-Marquardt, minimum-norm steps (underdetermined), finite-difference Jacobian evaluated
in one batched einsum.
"""
import numpy as np
import invariants as N


class Evaluator:
    def __init__(self, dA, dB, kmax, subset=None):
        self.dA, self.dB = dA, dB
        reps = [(k, s, t) for k in range(2, kmax + 1) for (s, t) in N.orbits(k) if N.connected(s, t)]
        self.reps, self.labels = [], []
        for (k, s, t) in reps:
            lab = N.label(*N.canon(s, t))
            if subset is not None and lab not in subset:
                continue
            self.reps.append((s, t)); self.labels.append(lab)
        self.paths = {}

    def __call__(self, rho):
        n = rho.shape[0]
        R = rho.reshape(n, self.dA, self.dB, self.dA, self.dB)
        out = np.empty((n, len(self.reps)))
        for i, (s, t) in enumerate(self.reps):
            es = N.einsum_str(s, t)
            ops = [R] * len(s)
            if (es, n) not in self.paths:
                self.paths[(es, n)] = np.einsum_path(es, *ops, optimize="greedy")[0]
            out[:, i] = np.einsum(es, *ops, optimize=self.paths[(es, n)]).real
        return out


def sigma_from(x, M, dA, dB):
    """x: (..., P) real -> sigma (..., d, d)."""
    sh = x.shape[:-1]
    x = x.reshape(sh + (M, 2 * (dA + dB)))
    a = x[..., :dA] + 1j * x[..., dA:2 * dA]
    b = x[..., 2 * dA:2 * dA + dB] + 1j * x[..., 2 * dA + dB:]
    v = np.einsum("...mi,...mj->...mij", a, b).reshape(sh + (M, dA * dB))
    S = np.einsum("...mi,...mj->...ij", v, v.conj())
    tr = np.einsum("...ii->...", S).real
    return S / tr[..., None, None]


def search(target, ev, M, rng, starts=20, iters=400, x0s=None, tol=1e-13, scale=None):
    """Minimise ||(ev(sigma) - target)/scale||^2. Returns best (cost, x)."""
    dA, dB = ev.dA, ev.dB
    P = M * 2 * (dA + dB)
    if scale is None:
        scale = np.ones_like(target)
    h = 1e-6
    best = (np.inf, None)
    for st in range(starts):
        x = rng.normal(size=P) if (x0s is None or st >= len(x0s)) else x0s[st]
        lamb = 1e-3
        r = (ev(sigma_from(x[None], M, dA, dB))[0] - target) / scale
        c = r @ r
        for it in range(iters):
            E = np.eye(P)
            X = np.concatenate([x + h * E, x - h * E])
            F = ev(sigma_from(X, M, dA, dB))
            J = ((F[:P] - F[P:]) / (2 * h) / scale).T          # (m, P)
            while True:
                A = J @ J.T + lamb * np.eye(J.shape[0])
                dx = -J.T @ np.linalg.solve(A, r)
                xn = x + dx
                rn = (ev(sigma_from(xn[None], M, dA, dB))[0] - target) / scale
                cn = rn @ rn
                if cn < c:
                    x, r, c = xn, rn, cn
                    lamb = max(lamb / 3, 1e-12)
                    break
                lamb *= 5
                if lamb > 1e8:
                    break
            if c < tol or lamb > 1e8:
                break
        if c < best[0]:
            best = (c, x.copy())
        if best[0] < tol:
            break
    return best
