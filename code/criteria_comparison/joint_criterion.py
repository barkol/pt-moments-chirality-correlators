"""Optimal three-copy criterion with the data (p2, p3, I3): does a separable state with the same three numbers exist?

Two qubits: every separable state is a mixture of <= 4 pure product states (Sanpera, Tarrach, Vidal 1998),
so we search  sigma = sum_{i<=4} w_i |a_i b_i><a_i b_i|  minimising ||(p2,p3,I3)(sigma) - target||.
Result: minimal residual norm (multistart). < 1e-7: consistent with a separable state; > 1e-4: detected.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import criteria as K  # noqa: E402


def _ket(t, f):
    return np.array([np.cos(t / 2), np.exp(1j * f) * np.sin(t / 2)])


def sigma_from_params(x, M=4):
    w = np.exp(x[:M]); w = w / w.sum()
    a = x[M:].reshape(M, 4)
    rho = np.zeros((4, 4), complex)
    for i in range(M):
        v = np.kron(_ket(a[i, 0], a[i, 1]), _ket(a[i, 2], a[i, 3]))
        rho += w[i] * np.outer(v, v.conj())
    return rho


def mom3(rho):
    g = K.pt_A(rho)
    r2 = rho @ rho
    g2 = g @ g
    return np.array([np.trace(r2).real, np.trace(g2 @ g).real, np.trace(r2 @ rho).real])


def dist_to_separable(target, rng, starts=40, M=4, stop=1e-9):
    """target = (p2, p3, I3). Returns the minimal residual norm."""
    target = np.asarray(target, float)
    best = np.inf
    for s in range(starts):
        x0 = np.concatenate([rng.normal(size=M), rng.uniform(0, np.pi, (M, 4)).ravel() * np.array([1, 2, 1, 2] * M)])
        r = least_squares(lambda x: mom3(sigma_from_params(x, M)) - target, x0, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=3000)
        v = np.linalg.norm(r.fun)
        best = min(best, v)
        if best < stop:
            break
    return best


def _work(args):
    target, seed, starts = args
    return dist_to_separable(target, np.random.default_rng(seed), starts)


if __name__ == "__main__":
    # controls: (a) random separable states -> ~0, (b) Werner states (entangled for p > 1/3) -> > 0
    rng = np.random.default_rng(3)
    S = K.separable_mixture(5, rng, K=4)
    for s in S:
        print("sep:", dist_to_separable(mom3(s), rng, 20))
    ps = [0.34, 0.4, 0.6]
    for p in ps:
        W = p * np.outer(K.BELL[3], K.BELL[3].conj()) + (1 - p) * np.eye(4) / 4
        print("Werner", p, dist_to_separable(mom3(W), rng, 20))
