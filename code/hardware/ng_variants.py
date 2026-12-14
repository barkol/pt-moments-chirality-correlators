#!/usr/bin/env python
"""Newton-Girard (NG) negativity for 2x3 (and 2x2) from MEASURED PT moments: diagnosis + honest variants.

Usage (from the repository root):
  python code/hardware/ng_variants.py --tests        # cheap synthetic tests (ideal, Gaussian noise, random states, coverage)
  python code/hardware/ng_variants.py --diagnosis    # NG 2x3 error budget -> data/processed/noDD_estimators/ng_diagnosis.json
  python code/hardware/moments_estimators.py --plan data/hardware/davcatil7guc73celmfg/plan_ibm_kingston.json \
      --results data/hardware/davcatil7guc73celmfg --calibration ng_variants -B 1000 \
      --out data/processed/noDD_estimators/results_kingston_ng.json   # hardware; resumable bootstrap (ng_boot_ckpt/)

Variants (all on the moments calibrated in the family, leave-one-out, as --calibration loo_family):
  NG6        : classical NG from mu2..mu6 (d = 6), roots -> N = sum |Re negative roots|      (reference point)
  A_spec     : spectral MLE: 6 real eigenvalues of rho^{T_A}, sum 1, each in [-1/2, 1], at most
               (dA-1)(dB-1) negative (Rana, PRA 87, 054301 (2013); checked numerically: 2x3 -> 2, 2x2 -> 1),
               chi2 = sum_k (mu_k(lambda) - x_k)^2 / sigma_k^2, k = 2..6, sigma_k^2 = s_k^2 (shots) + delta_k^2
               (calibration systematics: RMS of the residuals on the reference states, nested LOO without the tested state).
               N = argmin; profile interval {N : chi2 <= chi2_min + 1} (68 %), lower bound at +2.71 (95 % one-sided).
  A_spec_stat: the same with sigma = s_k (shots only) -> shows that without the systematics the intervals undercover.
  B_NG5, B_NG4: NG truncated to mu2..mu5 / mu2..mu4 ASSUMING rank rho^{T_A} <= 5 / <= 4 (e.g. a pure 2x3 state:
               rho^{T_A} has rank <= 4).  B_spec4: spectral MLE with 4 eigenvalues (same assumption, with constraints).
  C_lo_23, C_lo_234, C_lo_2345: certified lower bound N = min N over spectra (constraints as in A) consistent with
               mu2..mu_k at the level chi2 <= chi2_min + 2.71 (95 % one-sided). No state model.
  C_holder   : analytic bound without any constraints: ||rho^T||_1 >= mu2^{3/2} / mu4^{1/2} (Hoelder), N >= (. - 1)/2.
  C_p3       : p3-PPT criterion (Elben et al., PRL 125, 200501 (2020)): mu3 < mu2^2 => entangled; we report mu2^2 - mu3.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # code/
import moments_estimators as P  # noqa: E402
from repo_paths import inp, out as _out  # noqa: E402

WORKDIR = _out("processed", "noDD_estimators", is_dir=True)   # checkpoints (redirected by compare_noDD_DD.py)

DIMS = {"22": 4, "23": 6}
NNEG = {"22": 1, "23": 2}           # (dA-1)(dB-1), Rana PRA 87, 054301 (2013); numerically verified (--tests)
LMIN, LMAX = -0.5, 1.0
D68, D95_1S = 1.0, 2.71
MOMS = {"22": ("mu2", "mu3", "mu4"), "23": ("mu2", "mu3", "mu4", "mu5", "mu6")}


# ============================================================================ spectral machinery
def _mom(v, m, ks):
    n, p = v[:m], v[m:]
    return np.array([np.sum(p ** k) + (-1) ** k * np.sum(n ** k) for k in ks])


def _jac(v, m, ks):
    n, p = v[:m], v[m:]
    J = np.empty((len(ks), len(v)))
    for a, k in enumerate(ks):
        J[a, :m] = (-1) ** k * k * n ** (k - 1)
        J[a, m:] = k * p ** (k - 1)
    return J


NMAX_PHYS = 0.5     # N <= (min(dA, dB) - 1)/2 = 1/2 for every qubit-qudit state (physical, model-free)


class Prof:
    """Profile chi2 over spectra of rho^{T_A}: d real eigenvalues, sum 1, eigenvalues in [-1/2, 1], at most m negative,
    N = sum |negative| in [0, NMAX_PHYS]. For fixed N0 and a fixed number m' (1..m) of negative eigenvalues:
    negatives = -N0 * simplex(m'), non-negatives = (1 + N0) * simplex(d - m') (stick-breaking, box variables in
    [0, 1]), so trace and N are exact; p_j <= 1 by a penalty residual. N0 = 0 uses m' = 0 (d non-negatives).
    chi2(N0) = min over m' and over multi-start least squares, warm-started along the N0 grid in both directions."""

    def __init__(self, x, s, ks, d, m, seed=0, step=0.0125, n_rand=2):
        self.x, self.s, self.ks, self.d, self.m = np.asarray(x, float), np.asarray(s, float), tuple(ks), d, m
        self.rng = np.random.default_rng(seed)
        self.n_rand = n_rand
        self.grid = np.linspace(0.0, NMAX_PHYS, int(round(NMAX_PHYS / step)) + 1)
        self.cache, self.allq = {}, {}

    def nq(self, mp):
        return max(mp - 1, 0) + (self.d - mp - 1)

    @staticmethod
    def _stick(b, L):
        w = np.empty(L); rest = 1.0
        for j in range(L - 1):
            w[j] = rest * b[j]; rest *= (1 - b[j])
        w[L - 1] = rest
        return w

    @staticmethod
    def _stick_jac(b, L):
        """w (L,) and dw/db (L, L-1) of the stick-breaking map."""
        w = np.empty(L); J = np.zeros((L, L - 1))
        pre = np.ones(L)                                    # prod_{i<j} (1 - b_i)
        for j in range(1, L):
            pre[j] = pre[j - 1] * (1 - b[j - 1])
        for j in range(L - 1):
            w[j] = pre[j] * b[j]
            J[j, j] = pre[j]
            for i in range(j):
                J[j, i] = -b[j] * np.prod([1 - b[t] for t in range(j) if t != i])
        w[L - 1] = pre[L - 1]
        for i in range(L - 1):
            J[L - 1, i] = -np.prod([1 - b[t] for t in range(L - 1) if t != i])
        return w, J

    def jac(self, q, N0, mp, with_N=False):
        na = max(mp - 1, 0)
        ks = self.ks
        if mp > 0:
            wa, Ja = self._stick_jac(q[:na], mp)
        else:
            wa, Ja = np.zeros(0), np.zeros((0, 0))
        wb, Jb = self._stick_jac(q[na:], self.d - mp)
        n, p = N0 * wa, (1 + N0) * wb
        rows = []
        for k, sk in zip(ks, self.s):
            gn = (-1) ** k * k * n ** (k - 1) if mp > 0 else np.zeros(0)
            gp = k * p ** (k - 1)
            row = np.r_[(gn @ (N0 * Ja)) if na else np.zeros(0), gp @ ((1 + N0) * Jb)]
            if with_N:
                row = np.r_[(np.sum(gn * wa) + np.sum(gp * wb)), row]
            rows.append(row / sk)
        pen = (p > 1.0).astype(float)[:, None] * 1e3 * np.c_[np.zeros((len(p), na)), (1 + N0) * Jb]
        if with_N:
            pen = np.c_[1e3 * (p > 1.0) * wb, pen]
        return np.vstack([np.array(rows), pen])

    def lam(self, N0, mp, q):
        na = max(mp - 1, 0)
        n = N0 * self._stick(q[:na], mp) if mp > 0 else np.zeros(0)
        p = (1 + N0) * self._stick(q[na:], self.d - mp)
        return n, p

    def resid(self, q, N0, mp):
        n, p = self.lam(N0, mp, q)
        mom = np.array([np.sum(p ** k) + (-1) ** k * np.sum(n ** k) for k in self.ks])
        return np.r_[(mom - self.x) / self.s, 1e3 * np.clip(p - 1.0, 0, None)]

    def _starts(self, mp, warm):
        st = [warm[mp]] if warm and mp in warm else []
        st += [self.rng.uniform(0, 1, self.nq(mp)) for _ in range(self.n_rand)]
        st.append(np.full(self.nq(mp), 0.5))
        return st

    def prof(self, N0, warm=None):
        key = round(float(N0), 10)
        if key in self.cache:
            return self.cache[key]
        mps = [0] if N0 <= 0 else list(range(1, self.m + 1))
        best, allq = (np.inf, None, None), {}
        for mp in mps:
            bm = (np.inf, None)
            for q0 in self._starts(mp, warm):
                if self.nq(mp) == 0:
                    c = float(np.sum(self.resid(np.zeros(0), N0, mp) ** 2)); qx = np.zeros(0)
                else:
                    r = least_squares(self.resid, np.clip(q0, 0, 1), jac=self.jac, bounds=(0, 1), args=(N0, mp),
                                      method="trf", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=400)
                    c = float(np.sum(r.fun ** 2)); qx = r.x
                if c < bm[0]:
                    bm = (c, qx)
            allq[mp] = bm[1]
            if bm[0] < best[0]:
                best = (bm[0], mp, bm[1])
        self.cache[key], self.allq[key] = best, allq
        return best

    def _warm(self, i):
        return self.allq.get(round(float(self.G[i]), 10), {})

    def profile(self):
        G = self.grid if self.m > 0 else self.grid[:1]
        self.G = G
        warm = {}
        for i, g in enumerate(G):
            self.prof(g, warm=warm)
            warm = self.allq[round(float(g), 10)]
        for i in range(len(G) - 2, 0, -1):                        # backward sweep: escape local minima
            key = round(float(G[i]), 10)
            old, oldq = self.cache.pop(key), self.allq.pop(key)
            new = self.prof(G[i], warm=self._warm(i + 1))
            if old[0] < new[0]:
                self.cache[key], self.allq[key] = old, oldq
        self.C = np.array([self.cache[round(float(g), 10)][0] for g in G])
        return self.G, self.C

    def _warm_near(self, N0):
        return self._warm(int(np.argmin(np.abs(self.G - N0))))

    def fit_free(self, n_seed=(0.05, 0.15, 0.3, 0.45)):
        """Point estimate with N0 as a box variable (min over m' = 1..m) and the N = 0 fit (m' = 0)."""
        c0, _, q0 = self.prof(0.0)
        best = (c0, 0.0, 0, q0)
        for mp in range(1, self.m + 1):
            f = lambda z, mp=mp: self.resid(z[1:], z[0], mp)
            fj = lambda z, mp=mp: self.jac(z[1:], z[0], mp, with_N=True)
            for n0 in n_seed:
                for q in self._starts(mp, None)[: self.n_rand]:
                    r = least_squares(f, np.r_[n0, q], jac=fj, bounds=([1e-12] + [0.0] * self.nq(mp), [NMAX_PHYS] + [1.0] * self.nq(mp)),
                                      method="trf", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=600)
                    c = float(np.sum(r.fun ** 2))
                    if c < best[0]:
                        best = (c, float(r.x[0]), mp, r.x[1:])
        return best

    def minimum(self):
        if not hasattr(self, "C"):
            self.profile()
        cf, Nf, mpf, qf = self.fit_free()
        j = int(np.argmin(self.C))
        if cf < self.C[j] - 1e-9:
            return Nf, cf, mpf, qf
        if len(self.G) > 1:
            lo, hi = self.G[max(j - 1, 0)], self.G[min(j + 1, len(self.G) - 1)]
            r = minimize_scalar(lambda N0: self.prof(N0, warm=self._warm_near(N0))[0], bounds=(lo, hi), method="bounded",
                                options=dict(xatol=1e-5))
            if r.fun < self.C[j]:
                c, mp, q = self.prof(float(r.x))
                return float(r.x), c, mp, q
        c, mp, q = self.prof(float(self.G[j]))
        return float(self.G[j]), c, mp, q

    def crossing(self, thr, side, Nhat):
        """Smallest (side=-1) / largest (side=+1) N0 with chi2(N0) <= thr, contiguous from Nhat (bisection 8 steps)."""
        if len(self.G) == 1:
            return 0.0
        G, C = self.G, self.C
        idx = [i for i in range(len(G)) if G[i] < Nhat][::-1] if side < 0 else [i for i in range(len(G)) if G[i] > Nhat]
        inside = Nhat
        for i in idx:
            if C[i] > thr:
                a, b = inside, G[i]
                for _ in range(8):
                    mid = 0.5 * (a + b)
                    if self.prof(mid, warm=self._warm_near(mid))[0] <= thr:
                        a = mid
                    else:
                        b = mid
                return float(a)
            inside = G[i]
        return float(inside)


def spectral_estimate(x, s, ks, d, m, intervals=True, seed=0):
    pr = Prof(x, s, ks, d, m, seed=seed)
    if not intervals:                                    # bootstrap replicas: point estimate only
        c, Nh, mp, q = pr.fit_free()
        n, p = pr.lam(Nh, mp, q)
        return dict(N=Nh, chi2_min=c, lam=sorted(np.r_[-n, p].tolist()))
    pr.profile()
    Nh, c, mp, q = pr.minimum()
    n, p = pr.lam(Nh, mp, q)
    out = dict(N=Nh, chi2_min=c, lam=sorted(np.r_[-n, p].tolist()))
    out["lo68"] = pr.crossing(c + D68, -1, Nh)
    out["hi68"] = pr.crossing(c + D68, +1, Nh)
    out["lo95"] = pr.crossing(c + D95_1S, -1, Nh)
    out["profile"] = dict(N=pr.G.tolist(), chi2=pr.C.tolist())
    return out


def lower_bound(x, s, ks, d, m, delta=D95_1S, seed=0):
    pr = Prof(x, s, ks, d, m, seed=seed)
    pr.profile()
    Nh, c, _, _ = pr.minimum()
    return dict(lo=pr.crossing(c + delta, -1, Nh), chi2_min=c, N_fit=Nh)


def ng(mus, d):
    """Newton-Girard from mu_2..mu_d (dict k -> value)."""
    return P.newton_girard_negativity({k: mus[k] for k in range(2, d + 1)}, d)[0]


def holder_bound(mu2, mu4):
    if mu2 <= 0 or mu4 <= 0:
        return float("nan")
    return float((mu2 ** 1.5 / math.sqrt(mu4) - 1) / 2)


# ============================================================================ variants on one state
def variants(sysn, x, s, delta, intervals=True):
    """x, s, delta: dicts moment -> calibrated value, shot sigma, systematic sigma. Returns dict variant -> numbers."""
    d, m = DIMS[sysn], NNEG[sysn]
    ms = MOMS[sysn]
    ks = tuple(int(q[2:]) for q in ms)
    xv = np.array([x[q] for q in ms])
    sv = np.array([s[q] for q in ms])
    tv = np.sqrt(sv ** 2 + np.array([delta[q] for q in ms]) ** 2)
    o = {}
    mus = {int(q[2:]): x[q] for q in ms}
    o["NG%d" % d] = dict(N=ng(mus, d))
    o["A_spec"] = spectral_estimate(xv, tv, ks, d, m, intervals=intervals)
    o["A_spec_stat"] = spectral_estimate(xv, sv, ks, d, m, intervals=intervals)
    if sysn == "23":
        o["B_NG5"] = dict(N=ng(mus, 5))
        o["B_NG4"] = dict(N=ng(mus, 4))
        o["B_spec4"] = spectral_estimate(xv[:3], tv[:3], ks[:3], 4, 2, intervals=intervals)   # assumption rank rho^T <= 4
    for kmax in ((3, 4, 5) if sysn == "23" else (3, 4)) if intervals else ():
        j = kmax - 1
        o["C_lo_" + "".join(str(k) for k in range(2, kmax + 1))] = lower_bound(xv[:j], tv[:j], ks[:j], d, m)
    o["C_holder"] = dict(N=holder_bound(x["mu2"], x["mu4"]))
    o["C_p3"] = dict(N=float(x["mu2"] ** 2 - x["mu3"]))
    return o


SCALARS = {"NG4": ["N"], "NG6": ["N"], "A_spec": ["N", "lo68", "hi68", "lo95", "chi2_min"],
           "A_spec_stat": ["N", "lo68", "hi68", "lo95", "chi2_min"], "B_NG5": ["N"], "B_NG4": ["N"],
           "B_spec4": ["N", "lo68", "hi68", "lo95", "chi2_min"], "C_lo_23": ["lo", "chi2_min"], "C_lo_234": ["lo", "chi2_min"],
           "C_lo_2345": ["lo", "chi2_min"], "C_holder": ["N"], "C_p3": ["N"]}


def flatten(o):
    return {f"{v}.{q}": float(o[v][q]) for v in o for q in SCALARS.get(v, []) if q in o[v]}


# ============================================================================ calibrated moment table (LOO, nested LOO)
UNUSABLE = 1e3       # sigma given to a moment whose calibration factor vanished (x/f undefined)


def moment_table(recs, n0, sig, readout=True):
    """Per (system, label) for 2x2/2x3 non-product states: x (LOO in-family, identical to estimate_generic
    loo_rodzina/mle_gauss), s = sig/f, delta = RMS of calibrated residuals on the reference psi(theta) states with
    the tested state removed from both the reference set and every reference f (nested leave-one-out)."""
    z = P.ancilla_z(recs, n0, readout)
    t = np.array([r["theory"] if r.get("theory") is not None else np.nan for r in recs], float)
    fam, oth = {}, {}
    for i, r in enumerate(recs):
        if r["system"] not in DIMS:
            continue
        mom = "mu2" if r["moment"] == "D2" else r["moment"]
        if mom not in MOMS[r["system"]]:
            continue
        if P._is_family(r):
            fam.setdefault((r["system"], mom), {})[r["label"]] = i
        elif r["role"] in ("test", "kal_spl"):
            oth.setdefault((r["system"], mom), {})[r["label"]] = i
    cache = {}

    def f_ex(key, excl):
        ck = (key, frozenset(excl))
        if ck not in cache:
            idx = [i for lab, i in fam[key].items() if lab not in excl]
            cache[ck] = P.fit_f(idx, z, t, sig, None, None, None, None, "mle_gauss")
        return cache[ck]

    FMIN = 1e-3                                          # as estimate_generic: f below this = moment not usable

    def delta(key, excl):
        res = []
        for lab, i in fam[key].items():
            if lab in excl:
                continue
            f = f_ex(key, excl | {lab})
            res.append(z[i] / f - t[i] if f > FMIN else UNUSABLE)
        return float(np.sqrt(np.mean(np.square(res))))

    out = {}
    for key, d in list(fam.items()) + list(oth.items()):
        sysn, mom = key
        for lab, i in d.items():
            excl = {lab} if key in fam and lab in fam[key] else set()
            f = f_ex(key, excl)
            st = out.setdefault((sysn, lab), {"x": {}, "s": {}, "delta": {}, "f": {}, "role": recs[i]["role"],
                                              "theta_deg": recs[i].get("theta_deg")})
            st["f"][mom] = f
            if f > FMIN:
                st["x"][mom] = float(z[i] / f)
                st["s"][mom] = float(sig[i] / f)
            else:                                          # f clipped to 0 in this replica: moment carries no information
                st["x"][mom] = 0.0
                st["s"][mom] = UNUSABLE
            st["delta"][mom] = min(delta(key, excl), UNUSABLE)
    return out


def _var_one(args):
    key, x, s, dl = args
    o = variants(key[0], x, s, dl, intervals=True)
    return key, flatten(o), {v: o[v]["profile"] for v in o if isinstance(o[v], dict) and "profile" in o[v]}


def all_variants_parallel(tab):
    """Data (not replicas): full variants incl. profile intervals, one process per state."""
    import multiprocessing as mpc
    args = [(k, st["x"], st["s"], st["delta"]) for k, st in tab.items() if all(q in st["x"] for q in MOMS[k[0]])]
    with mpc.get_context("fork").Pool(min(len(args), max(1, (os.cpu_count() or 2) - 2))) as pool:
        res = pool.map(_var_one, args)
    return {k: v for k, v, _ in res}, {k: pr for k, _, pr in res}


def all_variants(tab, intervals=True):
    res = {}
    for key, st in tab.items():
        if all(q in st["x"] for q in MOMS[key[0]]):
            res[key] = flatten(variants(key[0], st["x"], st["s"], st["delta"], intervals=intervals))
    return res


# ============================================================================ bootstrap (checkpointed, parallel)
def _boot_chunk(args):
    recs, n0, n, sig, readout, reps, seed, path = args
    rows = {}
    for r in reps:
        nb = np.random.default_rng([seed, r]).binomial(n.astype(int), n0 / n).astype(float)
        tab = moment_table(recs, nb, sig, readout)
        rows[r] = {f"{k[0]}|{k[1]}": v for k, v in all_variants(tab, intervals=False).items()}
        rows[r]["_x"] = {f"{k[0]}|{k[1]}": st["x"] for k, st in tab.items()}
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rows, fh)
    os.replace(tmp, path)
    return len(rows)


def bootstrap(recs, n0, sig, readout, B, ckpt_dir, seed=20261001, chunk=25, workers=None):
    """Replica r always uses rng([seed, r]) -> independent of chunking; chunks saved atomically, resumed."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(exist_ok=True)
    n = np.array([r["n"] for r in recs], float)
    meta = dict(B=B, seed=seed, chunk=chunk, n_recs=len(recs), sum_n0=float(np.sum(n0)))
    mp = ckpt_dir / "meta.json"
    if mp.exists() and json.load(open(mp)) != meta:
        raise SystemExit(f"ERROR: {ckpt_dir} belongs to a different run ({json.load(open(mp))} != {meta}); remove the directory manually")
    json.dump(meta, open(mp, "w"))
    jobs = []
    for c0 in range(0, B, chunk):
        path = ckpt_dir / f"part_{c0:05d}.pkl"
        if not path.exists():
            jobs.append((recs, n0, n, sig, readout, list(range(c0, min(B, c0 + chunk))), seed, path))
    print(f"  NG bootstrap: {B} replicas, {len(jobs)} chunks to compute (the rest from {ckpt_dir})", flush=True)
    if jobs:
        import multiprocessing as mpc
        t0 = time.time()
        with mpc.get_context("fork").Pool(workers or max(1, (os.cpu_count() or 2) - 2)) as pool:
            for k, _ in enumerate(pool.imap_unordered(_boot_chunk, jobs)):
                if (k + 1) % 5 == 0 or k + 1 == len(jobs):
                    print(f"    {k + 1}/{len(jobs)} chunks, {time.time() - t0:.0f} s", flush=True)
    rows = {}
    for c0 in range(0, B, chunk):
        rows.update(pickle.load(open(ckpt_dir / f"part_{c0:05d}.pkl", "rb")))
    if sorted(rows) != list(range(B)):
        raise SystemExit("ERROR: incomplete bootstrap")
    return rows


# ============================================================================ hardware run (called from moments_estimators.py)
def summarize_state(pt, reps, key):
    out = {}
    for q, v in pt.items():
        arr = np.array([r[key][q] for r in reps if key in r and q in r[key]], float)
        fin = arr[np.isfinite(arr)]
        out[q] = dict(value=v, err=float(np.std(fin)) if len(fin) > 1 else float("nan"),
                      ci68=[float(np.percentile(fin, 16)), float(np.percentile(fin, 84))] if len(fin) else [None, None],
                      ci90=[float(np.percentile(fin, 5)), float(np.percentile(fin, 95))] if len(fin) else [None, None],
                      n_nan=int(len(arr) - len(fin)))
    return out


ESTIMATORS = ["NG6", "NG4", "A_spec.N", "A_spec_stat.N", "B_NG5.N", "B_NG4.N", "B_spec4.N"]


def run_hw(a, plan, recs, truth, jobs, missing):
    ro = not a.bez_odczytu
    n0 = np.array([r["n0"] for r in recs], float)
    sig = P.raw_sigma(recs, B=a.B, readout=ro)                       # same seed/recipe as --calibration loo_family
    tab = moment_table(recs, n0, sig, ro)
    # consistency with the existing LOO pipeline (same x)
    _, st_ref = P.estimate_generic(recs, n0, readout=ro, mode="loo_rodzina", how="mle_gauss", sig=sig)
    dmax = max(abs(tab[k]["x"][m] - st_ref[k]["x"]["mu2" if m == "mu2" and "mu2" in st_ref[k]["x"] else m])
               for k in tab for m in tab[k]["x"])
    if dmax > 1e-12:
        raise SystemExit(f"ERROR: moment_table differs from estimate_generic (max |dx| = {dmax:g})")
    print(f"  LOO moments agree with loo_rodzina (max |dx| = {dmax:.1e})")
    t0 = time.time()
    pt, profiles = all_variants_parallel(tab)
    print(f"  variants on the data (with profile intervals): {time.time() - t0:.0f} s", flush=True)
    ckdir = WORKDIR / "ng_boot_ckpt"
    reps = bootstrap(recs, n0, sig, ro, a.B, ckdir)
    reps_l = [reps[r] for r in range(a.B)]
    states = []
    for key in sorted(pt):
        kk = f"{key[0]}|{key[1]}"
        st = tab[key]
        states.append(dict(system=key[0], label=key[1], role=st["role"], theta_deg=st["theta_deg"], truth=truth.get(key),
                           x=st["x"], s=st["s"], delta=st["delta"], f=st["f"],
                           x_err={m: float(np.std([r["_x"][kk][m] for r in reps_l])) for m in st["x"]},
                           est=summarize_state(pt[key], reps_l, kk), profiles=profiles.get(key)))
    # mean |dN| over the six psi(theta) per system and estimator; coverage of the intervals
    summ = {}
    for sysn in ("22", "23"):
        fam = [s_ for s_ in states if s_["system"] == sysn and s_["role"] == "test" and s_["theta_deg"] is not None]
        for q in sorted({q for s_ in fam for q in s_["est"]}):
            if q.endswith(".N") or q in ("NG4.N", "NG6.N"):
                summ[f"{sysn}|{q}|mean_abs_dN"] = float(np.mean([abs(s_["est"][q]["value"] - s_["truth"]["N"]) for s_ in fam]))
        for v in ("A_spec", "A_spec_stat", "B_spec4"):
            if f"{v}.lo68" in fam[0]["est"]:
                summ[f"{sysn}|{v}|cover68"] = int(sum(s_["est"][f"{v}.lo68"]["value"] - 1e-9 <= s_["truth"]["N"]
                                                      <= s_["est"][f"{v}.hi68"]["value"] + 1e-9 for s_ in fam))
        for q in [q for q in fam[0]["est"] if q.endswith((".lo", ".lo95"))]:
            summ[f"{sysn}|{q}|valid_lower"] = int(sum(s_["est"][q]["value"] <= s_["truth"]["N"] + 1e-9 for s_ in fam))
    out = dict(plan_hash=plan["plan_hash"], backend=plan["backend"], jobs=jobs, B=a.B, missing_circuits=missing,
               method=__doc__, nneg_max=NNEG, delta_chi2=dict(interval68=D68, lower95_one_sided=D95_1S),
               states=states, summary=summ)
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print("written", a.out)
    for k, v in sorted(summ.items()):
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}/6")


def _fmt(e, q):
    if q not in e:
        return "–"
    d = e[q]
    return f"{d['value']:.3f} ± {d['err']:.3f}"


def _fam_lam(th):
    c, s = math.cos(th / 2), math.sin(th / 2)
    return np.array([c * c, s * s, c * s, -c * s, 0.0, 0.0])


def diagnosis(loo_json=None, out=None, R=4000, seed=7):
    """NG6 error budget for the six psi(theta) 2x3 states with the MEASURED sigmas (bootstrap x_err of loo_mle)."""
    loo_json = loo_json or inp("processed", "noDD_estimators", "results_kingston_loo.json")
    out = out or _out("processed", "noDD_estimators", "ng_diagnosis.json")
    o = json.load(open(loo_json))
    S = [s for s in o["calibration"]["loo_mle"]["states"] if s["system"] == "23" and s["role"] == "test"]
    rng = np.random.default_rng(seed)
    res = {"per_state": {}, "notes": []}
    allabs = {}
    for s in sorted(S, key=lambda s: s["theta_deg"]):
        th = math.radians(s["theta_deg"])
        lam = _fam_lam(th)
        mu = {k: float(np.sum(lam ** k)) for k in range(2, 7)}
        Ntrue = float(-lam[lam < 0].sum())
        sg = {k: s["x_err"]["D2" if k == 2 else f"mu{k}"] for k in range(2, 7)}
        meas = {k: s["x"]["D2" if k == 2 else f"mu{k}"] for k in range(2, 7)}
        r = dict(theta=s["theta_deg"], N_true=Ntrue, sigma=sg, measured=meas, NG6_measured=ng(meas, 6))
        # finite-difference sensitivity at ideal moments (shows sqrt-type divergence from the double zero eigenvalue)
        sens = {}
        for k in range(2, 7):
            row = {}
            for h in (1e-6, 1e-4, 1e-2):
                mp = dict(mu); mp[k] += h
                mm = dict(mu); mm[k] -= h
                row[f"{h:g}"] = max(abs(ng(mp, 6) - Ntrue), abs(ng(mm, 6) - Ntrue)) / h
            sens[f"mu{k}"] = row
        r["sens_dN_dmu_per_unit"] = sens
        # Monte Carlo: ideal moments + Gaussian noise of the measured sigma, on subsets of moments
        cases = {"all": [2, 3, 4, 5, 6], "all_but_mu6": [2, 3, 4, 5], "only_mu6": [6]}
        for k in range(2, 7):
            cases[f"only_mu{k}"] = [k]
        mc = {}
        for name, kk in cases.items():
            errs = []
            for _ in range(R):
                mp = dict(mu)
                for k in kk:
                    mp[k] += rng.normal(0, sg[k])
                errs.append(abs(ng(mp, 6) - Ntrue))
            mc[name] = dict(mean_abs_dN=float(np.mean(errs)), median=float(np.median(errs)))
            allabs.setdefault(name, []).append(float(np.mean(errs)))
        # scaled mu6 sigma: how good must mu6 be?
        for fac in (0.3, 0.1, 0.03, 0.01):
            errs = []
            for _ in range(R // 2):
                mp = {k: mu[k] + rng.normal(0, sg[k] * (fac if k == 6 else 1.0)) for k in range(2, 7)}
                errs.append(abs(ng(mp, 6) - Ntrue))
            mc[f"all_mu6_sigma_x{fac}"] = dict(mean_abs_dN=float(np.mean(errs)))
            allabs.setdefault(f"all_mu6_sigma_x{fac}", []).append(float(np.mean(errs)))
        # all sigmas scaled down: required overall precision
        for fac in (0.3, 0.1, 0.03):
            errs = []
            for _ in range(R // 2):
                mp = {k: mu[k] + rng.normal(0, sg[k] * fac) for k in range(2, 7)}
                errs.append(abs(ng(mp, 6) - Ntrue))
            mc[f"all_sigma_x{fac}"] = dict(mean_abs_dN=float(np.mean(errs)))
            allabs.setdefault(f"all_sigma_x{fac}", []).append(float(np.mean(errs)))
        r["mc"] = mc
        # measured data with oracle substitutions
        orc = {}
        for k in range(2, 7):
            mp = dict(meas); mp[k] = mu[k]
            orc[f"mu{k}_ideal"] = ng(mp, 6)
        mp = dict(meas); mp[6] = mu[6]; mp[5] = mu[5]
        orc["mu5_mu6_ideal"] = ng(mp, 6)
        r["NG6_measured_with_one_ideal"] = orc
        res["per_state"][s["label"]] = r
    res["mean_over_theta"] = {k: float(np.mean(v)) for k, v in allabs.items()}
    json.dump(res, open(out, "w"), indent=1)
    print("written", out)
    return res


# ============================================================================ cheap synthetic tests
def tests(seed=3):
    rng = np.random.default_rng(seed)
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  OK   " if cond else "  FAIL ") + msg, flush=True)
        ok &= bool(cond)

    # 0. literature constraint (Rana 2013) on random states (cheap repeat of the full check)
    cnt = np.zeros(7, int); mn = 0.0
    for _ in range(20000):
        rk = rng.integers(1, 7)
        G = rng.normal(size=(6, rk)) + 1j * rng.normal(size=(6, rk)); rho = G @ G.conj().T; rho /= np.trace(rho).real
        ev = np.linalg.eigvalsh(P.partial_transpose(rho, 2, 3)); cnt[(ev < -1e-12).sum()] += 1; mn = min(mn, ev.min())
    check(cnt[3:].sum() == 0 and mn >= -0.5, f"2x3 random: number of negative eigenvalues {cnt.tolist()}, min {mn:.4f}")
    # 1. ideal family moments: every estimator exact
    for th in (0, 15, 30, 45, 60, 90):
        lam = _fam_lam(math.radians(th)); Nt = -lam[lam < 0].sum()
        x = {f"mu{k}": float(np.sum(lam ** k)) for k in range(2, 7)}
        s = {q: 1e-3 for q in x}; dl = {q: 0.0 for q in x}
        o = variants("23", x, s, dl)
        check(abs(o["A_spec"]["N"] - Nt) < 1e-2 and abs(o["NG6"]["N"] - Nt) < 1e-6 and abs(o["B_NG4"]["N"] - Nt) < 1e-6
              and abs(o["B_spec4"]["N"] - Nt) < 1e-2 and o["A_spec"]["lo68"] - 1e-3 <= Nt <= o["A_spec"]["hi68"] + 1e-3
              and o["C_lo_234"]["lo"] <= Nt + 1e-3,
              f"ideal theta={th}: NG6 {o['NG6']['N']:.4f} A {o['A_spec']['N']:.4f} [{o['A_spec']['lo68']:.4f},{o['A_spec']['hi68']:.4f}] "
              f"B4 {o['B_NG4']['N']:.4f} Clo234 {o['C_lo_234']['lo']:.4f} Clo2345 {o['C_lo_2345']['lo']:.4f} holder {o['C_holder']['N']:.4f} (N {Nt:.4f})")
    # 2. random MIXED 2x3 states (model-free claim): A_spec with tiny sigma recovers N; lower bounds valid
    bad = 0; errs = []; lows = 0
    for _ in range(20):
        rk = rng.integers(1, 7)
        G = rng.normal(size=(6, rk)) + 1j * rng.normal(size=(6, rk)); rho = G @ G.conj().T; rho /= np.trace(rho).real
        mo = P.moments_of(rho, 2, 3)
        x = {f"mu{k}": mo[f"mu{k}"] for k in range(2, 7)}
        o = variants("23", x, {q: 1e-3 for q in x}, {q: 0.0 for q in x})
        errs.append(abs(o["A_spec"]["N"] - mo["N"]))
        lows += o["C_lo_234"]["lo"] <= mo["N"] + 1e-3 and o["C_lo_2345"]["lo"] <= mo["N"] + 1e-3 and o["C_holder"]["N"] <= mo["N"] + 1e-9
        bad += not (o["A_spec"]["lo68"] - 1e-3 <= mo["N"] <= o["A_spec"]["hi68"] + 1e-3) or errs[-1] > 2e-3
    # truth has chi2 = 0, so it MUST lie in the profile interval: a deterministic check of the optimiser
    check(bad == 0 and lows == 20, f"random mixed states (sigma 1e-3): truth inside the 68% interval {20 - bad}/20, "
          f"max |dN| of the A_spec point = {max(errs):.1e}, valid lower bounds {lows}/20")
    # 3. Gaussian noise of hardware size: coverage of A_spec 68 % interval, validity of 95 % lower bounds, NG6 error
    sg = {"mu2": 0.0056, "mu3": 0.022, "mu4": 0.030, "mu5": 0.068, "mu6": 0.36}
    cov = 0; tot = 0; lo_ok = 0; e_ng = []; e_a = []
    for th in (0, 30, 60, 90):
        lam = _fam_lam(math.radians(th)); Nt = -lam[lam < 0].sum()
        for _ in range(10):
            x = {f"mu{k}": float(np.sum(lam ** k)) + rng.normal(0, sg[f"mu{k}"]) for k in range(2, 7)}
            o = variants("23", x, sg, {q: 0.0 for q in x})
            cov += o["A_spec"]["lo68"] - 1e-9 <= Nt <= o["A_spec"]["hi68"] + 1e-9
            lo_ok += o["A_spec"]["lo95"] <= Nt + 1e-9
            tot += 1; e_ng.append(abs(o["NG6"]["N"] - Nt)); e_a.append(abs(o["A_spec"]["N"] - Nt))
    check(cov / tot > 0.55 and lo_ok / tot > 0.85,
          f"hardware-size noise (Gaussian): 68% coverage = {cov / tot:.2f}, valid 95% lower bound {lo_ok / tot:.2f}; "
          f"mean |dN| NG6 {np.mean(e_ng):.3f}, A_spec {np.mean(e_a):.3f}")
    # 4. brute-force check of the optimiser on one noisy case (random spectra sampling)
    lam = _fam_lam(math.radians(45)); x = np.array([np.sum(lam ** k) for k in range(2, 7)]) + np.array([0.004, -0.02, 0.03, 0.05, 0.3])
    sv = np.array([sg[f"mu{k}"] for k in range(2, 7)])
    o = spectral_estimate(x, sv, (2, 3, 4, 5, 6), 6, 2)
    best = (np.inf, None); Ns = []
    for _ in range(400000 // 4):
        nn = rng.uniform(0, 0.5, (4, 2)); pp = rng.dirichlet(np.ones(4) * 0.5, 4) * (1 + nn.sum(1))[:, None]
        for a_ in range(4):
            if pp[a_].max() > 1:
                continue
            v = np.r_[nn[a_], pp[a_]]
            c = float(np.sum(((_mom(v, 2, (2, 3, 4, 5, 6)) - x) / sv) ** 2))
            if c < best[0]:
                best = (c, v)
            Ns.append((c, v[:2].sum()))
    Ns = np.array(Ns)
    inreg = Ns[Ns[:, 0] <= o["chi2_min"] + 1, 1]
    check(o["chi2_min"] <= best[0] + 1e-6 and (len(inreg) == 0 or (inreg.min() >= o["lo68"] - 2e-3 and inreg.max() <= o["hi68"] + 2e-3)),
          f"optimiser vs random sampling: chi2_min {o['chi2_min']:.3f} <= {best[0]:.3f}; interval [{o['lo68']:.3f},{o['hi68']:.3f}] "
          f"contains the samples of the region [{inreg.min() if len(inreg) else float('nan'):.3f},{inreg.max() if len(inreg) else float('nan'):.3f}]")
    print("TESTS:", "ALL OK" if ok else "FAILURES")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tests", action="store_true", help="cheap synthetic tests")
    ap.add_argument("--diagnosis", action="store_true", help="NG 2x3 error budget (ng_diagnosis.json)")
    a = ap.parse_args()
    if a.tests:
        tests()
    if a.diagnosis:
        r = diagnosis()
        for k, v in r["mean_over_theta"].items():
            print(f"  {k:24s} mean |dN| = {v:.3f}")
    if not (a.tests or a.diagnosis):
        ap.print_help()
