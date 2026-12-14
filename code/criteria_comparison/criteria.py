"""Entanglement criteria from moment data (k copies) for 2x2 and 2x3 systems, and the random-state ensembles.

Data of k equal copies: p_j = Tr[(rho^{T_A})^j] (= mu_j of the paper), I_j = Tr[rho^j], j <= k (p_1 = I_1 = 1, p_2 = I_2).

Criteria (True = entanglement detected):
  k = 3:  P3PPT   p3 < p2^2                       (Elben et al., PRL 125, 200501)
          D3      p3 < (3 p2 - 1)/2  (e3 < 0)     (Neven et al., npj QI 7, 152)
          OPPT3   p3 < alpha x^3 + (1-alpha x)^3   (Yu, Imai, Guehne, PRL 127, 060504, Theorem 3b)
          C3      |p3 - I3| > 1/36                (this paper)
  k = 4:  HANKEL4 B_1 >= 0 violated, equivalent to P3PPT (YIG Theorem 2, n = 4 -> B_{floor(3/2)} = B_1)
          D4      e3 < 0 or e4 < 0                 (Neven; for 2x2, e4 < 0 is det rho^Gamma < 0, necessary and sufficient)
          OPPT4   p4 outside [p4min, p4max] for the given p1..p3 (YIG, equation (11)); for d = 4 the spectrum is fixed
          C4      |p4 - I4| > 1/27
"""
import zlib

import numpy as np
from scipy.optimize import brentq

B3 = 1.0 / 36.0
B4 = 1.0 / 27.0


# ---------------------------------------------------------------- states
def pt_A(rho, dA=2, dB=2):
    """Partial transpose with respect to A; rho has shape (..., d, d)."""
    sh = rho.shape[:-2]
    r = rho.reshape(sh + (dA, dB, dA, dB))
    r = np.swapaxes(r, -4, -2)
    return r.reshape(sh + (dA * dB, dA * dB))


def spectra(rho, dA=2, dB=2):
    """Returns (mu, lam): spectra of rho and of rho^{T_A} (sorted in decreasing order)."""
    mu = np.linalg.eigvalsh(rho)[..., ::-1]
    lam = np.linalg.eigvalsh(pt_A(rho, dA, dB))[..., ::-1]
    return mu, lam


def moments(mu, lam, kmax=4):
    """Dictionary p2..pk, I2..Ik from the spectra (vectorised)."""
    out = {}
    for j in range(2, kmax + 1):
        out[f"p{j}"] = np.sum(lam ** j, axis=-1)
        out[f"I{j}"] = np.sum(mu ** j, axis=-1)
    return out


# ---------------------------------------------------------------- k = 3
def oppt3_min(p2):
    """Smallest p3 of a nonnegative spectrum with p1 = 1, Tr x^2 = p2 (YIG Theorem 3, equations (16)-(17))."""
    p2 = np.asarray(p2, float)
    a = np.floor(1.0 / p2 + 1e-12)
    a = np.maximum(a, 1.0)
    arg = np.maximum(a * (p2 * (a + 1) - 1), 0.0)
    x = (a + np.sqrt(arg)) / (a * (a + 1))
    return a * x ** 3 + (1 - a * x) ** 3


def criteria_k3(m, tol=0.0):
    p2, p3, I3 = m["p2"], m["p3"], m["I3"]
    C3 = p3 - I3
    return {
        "P3PPT": p3 < p2 ** 2 - tol,
        "D3": p3 < (3 * p2 - 1) / 2 - tol,
        "OPPT3": p3 < oppt3_min(p2) - tol,
        "C3": np.abs(C3) > B3 + tol,
    }


# ---------------------------------------------------------------- k = 4
def e_sym(m, d):
    """Elementary symmetric polynomials e1..e4 from the moments (Newton identities), p1 = 1."""
    p1, p2, p3, p4 = 1.0, m["p2"], m["p3"], m["p4"]
    e1 = p1
    e2 = (e1 * p1 - p2) / 2
    e3 = (e2 * p1 - e1 * p2 + p3) / 3
    e4 = (e3 * p1 - e2 * p2 + e1 * p3 - p4) / 4
    return e1, e2, e3, e4


def _nodes_3(a, b, c, q, z):
    """For multiplicities (a,b,c) and fixed z: x, y with a x + b y = q1 - c z, a x^2 + b y^2 = q2 - c z^2 (two branches)."""
    s1 = q[0] - c * z
    s2 = q[1] - c * z ** 2
    # a x + b y = s1, a x^2 + b y^2 = s2  ->  x = (a s1 +- sqrt(a b (s2 (a+b) - s1^2)))/(a (a+b))
    disc = a * b * (s2 * (a + b) - s1 ** 2)
    ok = disc >= -1e-15
    sd = np.sqrt(np.maximum(disc, 0))
    res = []
    for sg in (+1, -1):
        x = (a * s1 + sg * sd) / (a * (a + b))
        y = (s1 - a * x) / b
        res.append((x, y, ok & (x >= -1e-13) & (y >= -1e-13)))
    return res


def oppt4_interval(p2, p3, d, nz=2001):
    """[p4min, p4max] over nonnegative d-dimensional spectra with moments (1, p2, p3) (YIG equation (11), n = 4).

    Critical points have at most 3 distinct positive values (KKT: a cubic polynomial) plus zeros.
    For every multiplicity pattern (a,b,c), a+b+c <= d, we scan z on a grid and locate the zeros of the
    p3 residual (bracketing root search). Returns (nan, nan) if (p2, p3) is infeasible.
    """
    q = (1.0, p2, p3)
    vals = []

    def resid(a, b, c, br, z):
        x, y, ok = _nodes_3(a, b, c, q, z)[br]
        f = a * x ** 3 + b * y ** 3 + c * z ** 3 - p3
        return np.where(ok, f, np.nan), x, y

    for a in range(1, d + 1):
        for b in range(1, d + 1 - a):
            for c in range(1, d + 1 - a - b):
                z = np.linspace(0, 1.0 / c, nz)
                for br in (0, 1):
                    f, _, _ = resid(a, b, c, br, z)
                    fin = np.isfinite(f)
                    idx = np.where(fin[:-1] & fin[1:] & (f[:-1] * f[1:] <= 0))[0]
                    for i in idx:
                        g = lambda zz: float(resid(a, b, c, br, np.array([zz]))[0][0])
                        try:
                            mid = brentq(g, z[i], z[i + 1], xtol=1e-15, rtol=1e-14, maxiter=200)
                        except ValueError:
                            continue
                        fm, xm, ym = resid(a, b, c, br, np.array([mid]))
                        if np.isfinite(fm[0]) and abs(fm[0]) < 1e-9:
                            vals.append(a * xm[0] ** 4 + b * ym[0] ** 4 + c * mid ** 4)
    if not vals:
        return np.nan, np.nan
    return min(vals), max(vals)


def spectrum_from_moments4(m):
    """For d = 4: roots of x^4 - e1 x^3 + e2 x^2 - e3 x + e4 (spectrum of rho^Gamma from p1..p4)."""
    e1, e2, e3, e4 = e_sym(m, 4)
    return np.roots([1, -e1, e2, -e3, e4])


def criteria_k4(m, d=4, tol=0.0, with_oppt4=True):
    p2, p3, p4, I4 = m["p2"], m["p3"], m["p4"], m["I4"]
    e1, e2, e3, e4 = e_sym(m, d)
    out = {
        "HANKEL4": p3 < p2 ** 2 - tol,       # B_1 >= 0 violated (YIG Theorem 2 for n = 4)
        "D4": (e3 < -tol) | (e4 < -1e-15),    # Neven D_n: e_j < 0 for some j <= 4 (e4 ~ product of the spectrum: no relative tolerance)
        "C4": np.abs(p4 - I4) > B4 + tol,
    }
    if with_oppt4:
        p2a, p3a, p4a = np.atleast_1d(p2), np.atleast_1d(p3), np.atleast_1d(p4)
        det = np.zeros(p2a.shape, bool)
        for i in range(p2a.size):
            if p3a[i] < oppt3_min(p2a[i]) - tol:
                det[i] = True
                continue
            lo, hi = oppt4_interval(p2a[i], p3a[i], d)
            if np.isnan(lo):
                det[i] = True
            else:
                det[i] = (p4a[i] < lo - tol) | (p4a[i] > hi + tol)
        out["OPPT4"] = det
    return out


# ---------------------------------------------------------------- state generators
def ginibre(n, d, r, rng):
    return rng.normal(size=(n, d, r)) + 1j * rng.normal(size=(n, d, r))


def norm_rho(G):
    rho = G @ np.conj(np.swapaxes(G, -1, -2))
    return rho / np.trace(rho, axis1=-2, axis2=-1).real[:, None, None]


def haar_u(n, d, rng):
    Z = ginibre(n, d, d, rng) / np.sqrt(2)
    Q, R = np.linalg.qr(Z)
    ph = np.diagonal(R, axis1=-2, axis2=-1)
    return Q * (ph / np.abs(ph))[:, None, :]


def ens_hs(n, rng, d=4):
    return norm_rho(ginibre(n, d, d, rng))


def ens_bures(n, rng, d=4):
    G = ginibre(n, d, d, rng)
    U = haar_u(n, d, rng)
    return norm_rho((np.eye(d) + U) @ G)


def ens_rank(n, rng, r, d=4):
    return norm_rho(ginibre(n, d, r, rng))


def random_pure(n, d, rng):
    v = ginibre(n, d, 1, rng)[..., 0]
    return v / np.linalg.norm(v, axis=1)[:, None]


def proj(v):
    return v[:, :, None] * np.conj(v[:, None, :])


def random_products(n, rng, dA=2, dB=2):
    a = random_pure(n, dA, rng)
    b = random_pure(n, dB, rng)
    return np.einsum("ni,nj->nij", a, b).reshape(n, dA * dB)


def separable_mixture(n, rng, K=6, dA=2, dB=2):
    w = rng.dirichlet(np.ones(K), size=n)
    s = 0
    for k in range(K):
        s = s + w[:, k, None, None] * proj(random_products(n, rng, dA, dB))
    return s


def ens_pure_plus_sep(n, rng, dA=2, dB=2):
    q = rng.uniform(0, 1, n)[:, None, None]
    psi = proj(random_pure(n, dA * dB, rng))
    return q * psi + (1 - q) * separable_mixture(n, rng, rng.integers(1, 9), dA, dB)


def ens_bloch(n, rng, dA=2, dB=2):
    """States with nonzero Bloch vectors: a local filter (A x B) applied to a pure + white-noise state,
    or an admixture of a product state |ab><ab| (colored noise)."""
    d = dA * dB
    q = rng.uniform(0, 1, n)[:, None, None]
    psi = proj(random_pure(n, d, rng))
    rho = q * psi + (1 - q) * np.eye(d) / d
    A = ginibre(n, dA, dA, rng)
    Bm = ginibre(n, dB, dB, rng)
    F = np.einsum("nij,nkl->nikjl", A, Bm).reshape(n, d, d)
    rho = F @ rho @ np.conj(np.swapaxes(F, -1, -2))
    rho = rho / np.trace(rho, axis1=-2, axis2=-1).real[:, None, None]
    s = rng.uniform(0, 1, n)[:, None, None]
    ab = proj(random_products(n, rng, dA, dB))
    mix = rng.uniform(size=n) < 0.5
    rho2 = s * proj(random_pure(n, d, rng)) + (1 - s) * ab
    return np.where(mix[:, None, None], rho, rho2)


BELL = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1, -1, 0]], complex) / np.sqrt(2)


def ens_bell_diag(n, rng):
    w = rng.dirichlet(np.ones(4), size=n)
    rho = np.einsum("nk,ki,kj->nij", w, BELL, BELL.conj())
    return rho


def ens_x(n, rng):
    """Random X states: Dirichlet populations, coherences |c| <= sqrt(p_i p_j) with a random phase."""
    p = rng.dirichlet(np.ones(4), size=n)
    rho = np.zeros((n, 4, 4), complex)
    for i in range(4):
        rho[:, i, i] = p[:, i]
    for (i, j) in [(0, 3), (1, 2)]:
        c = np.sqrt(p[:, i] * p[:, j]) * rng.uniform(0, 1, n) * np.exp(2j * np.pi * rng.uniform(size=n))
        rho[:, i, j] = c
        rho[:, j, i] = np.conj(c)
    return rho


def ens_pure_white(n, rng, dA=2, dB=2):
    d = dA * dB
    q = rng.uniform(0, 1, n)[:, None, None]
    return q * proj(random_pure(n, d, rng)) + (1 - q) * np.eye(d) / d


ENSEMBLES_2x2 = {
    "HS": ens_hs,
    "Bures": ens_bures,
    "rank2": lambda n, rng: ens_rank(n, rng, 2),
    "rank3": lambda n, rng: ens_rank(n, rng, 3),
    "pure+sep": ens_pure_plus_sep,
    "Bloch(filter/color)": ens_bloch,
    "Bell-diag": ens_bell_diag,
    "X": ens_x,
    "pure+white": ens_pure_white,
}


# Random seeds of the Monte Carlo parts are zlib.crc32(prefix + ensemble tag). For the ensembles listed here the
# tag of the stored runs differs from the label used in this code, so their CRC-32 values are given explicitly
# (this reproduces the stored parts bit for bit).
_TAG_CRC = {
    ("", "pure+sep"): 3744596930, ("", "pure+white"): 3409906757, ("", "Bloch(filter/color)"): 3319641856,
    ("2x3", "pure+sep"): 3341266757, ("2x3", "pure+white"): 1620964639, ("2x3", "Bloch(filter/color)"): 4090174873,
    ("2x3", "pure+color"): 4240560554, ("2x3", "PPT_boundary"): 3395197082,
    ("2x2", "pure+sep"): 111767685, ("2x2", "pure+white"): 3171626138, ("2x2", "pure+color"): 559351855,
    ("2x2", "PPT_boundary"): 631042980,
    ("chiral2x3", "pure+sep"): 1029939143, ("chiral2x3", "pure+white"): 1341244734,
    ("chiral2x3", "CONTROL_products"): 3680948837, ("chiral2x3", "CONTROL_PPT_boundary"): 4232482933,
    ("chiral2x2", "pure+sep"): 4243406855, ("chiral2x2", "pure+white"): 2456231099,
    ("chiral2x2", "CONTROL_products"): 875848836, ("chiral2x2", "CONTROL_PPT_boundary"): 732172333,
    ("ceiling", "HS"): 3529881105, ("ceiling", "Bures"): 620259191, ("ceiling", "rank4"): 967163024,
    ("ceiling", "pure+sep"): 3348133829, ("ceiling", "pure+white"): 3541448453, ("ceiling", "Bloch"): 3240632619,
}


def seed_crc(prefix, label):
    """CRC-32 seed component of the Monte Carlo part generator for run prefix and ensemble label."""
    return _TAG_CRC.get((prefix, label), zlib.crc32((prefix + label).encode()))


NFALLBACK = [0]


def oppt4_slsqp(p2, p3, d, starts=40, seed=0):
    """Fallback [p4min, p4max] by SLSQP (for degenerate spectra, where the pattern enumeration fails)."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    lo, hi = np.inf, -np.inf
    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1},
            {"type": "eq", "fun": lambda x: (x ** 2).sum() - p2},
            {"type": "eq", "fun": lambda x: (x ** 3).sum() - p3}]
    for _ in range(starts):
        x0 = rng.dirichlet(np.ones(d))
        for sg in (1, -1):
            r = minimize(lambda x: sg * (x ** 4).sum(), x0, bounds=[(0, 1)] * d, constraints=cons,
                         method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
            if np.max(np.abs([r.x.sum() - 1, (r.x ** 2).sum() - p2, (r.x ** 3).sum() - p3])) < 1e-10 and r.x.min() > -1e-12:
                v = (r.x ** 4).sum()
                lo, hi = min(lo, v), max(hi, v)
    return (np.nan, np.nan) if lo == np.inf else (lo, hi)


def oppt4_detects(p2, p3, p4, d, tol=1e-10):
    """True = p4-OPPT detects entanglement. NaN from the pattern enumeration -> SLSQP; NaN there too = infeasible."""
    if p3 < oppt3_min(p2) - tol:
        return True
    lo, hi = oppt4_interval(p2, p3, d)
    if np.isnan(lo):
        NFALLBACK[0] += 1
        lo, hi = oppt4_slsqp(p2, p3, d)
        if np.isnan(lo):
            return True
    return bool(p4 < lo - tol or p4 > hi + tol)
