"""Maximum of a linear functional of k-copy invariants, f(sigma) = w . v(sigma), over SEPARABLE states.
sigma = mixture of M product states (fibre.sigma_from), L-BFGS-B with batched finite-difference gradient,
many random restarts. Gives a LOWER bound on the true separable maximum (numerical, with restart statistics).
"""
import numpy as np
from scipy.optimize import minimize
import fibre as W


def maks(w, ev, M, rng, starts=50, x0s=None):
    dA, dB = ev.dA, ev.dB
    P = M * 2 * (dA + dB)
    h = 1e-6
    E = np.eye(P)

    def fg(x):
        X = np.concatenate([x[None], x + h * E, x - h * E])
        F = ev(W.sigma_from(X, M, dA, dB)) @ w
        return -F[0], -(F[1:P + 1] - F[P + 1:]) / (2 * h)

    vals, best = [], (-np.inf, None)
    for st in range(starts):
        x = rng.normal(size=P) if (x0s is None or st >= len(x0s)) else x0s[st]
        r = minimize(fg, x, jac=True, method="L-BFGS-B", options={"maxiter": 3000, "gtol": 1e-12, "ftol": 1e-15})
        vals.append(-r.fun)
        if -r.fun > best[0]:
            best = (-r.fun, r.x.copy())
    vals = np.array(vals)
    return best[0], best[1], vals


def _one(args):
    w, dA, dB, kmax, M, seed = args
    ev = W.Evaluator(dA, dB, kmax)
    b, x, vals = maks(w, ev, M, np.random.default_rng(seed), starts=1)
    return b, x


def maximize_parallel(w, dA, dB, kmax, M, starts, pool, seed0=0):
    """Parallel restarts; returns (best, x, all values)."""
    res = pool.map(_one, [(w, dA, dB, kmax, M, seed0 + s) for s in range(starts)])
    vals = np.array([r[0] for r in res])
    i = int(np.argmax(vals))
    return vals[i], res[i][1], vals
