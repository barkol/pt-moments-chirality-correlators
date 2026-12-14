#!/usr/bin/env python
"""Variant D: maximum likelihood on the measured moments with an explicit pseudo-pure state model.

    rho(theta, eps) = (1 - eps) |psi(theta)><psi(theta)| + eps * I / D,      D = 6 (2x3), 4 (2x2)

Justification: every moment used (mu_k = Tr[(rho^{T_A})^k], I_k = Tr[rho^k]) is invariant under local unitaries, and
every pure 2x3 (and 2x2) state has Schmidt rank <= 2, hence is LU-equivalent to some |psi(theta)> = c|00> + s|11>,
theta in [0, 90 deg]. The pure part is therefore fully general; the ONLY assumption is white-noise (pseudo-pure)
mixing. chi2/dof of the fit tests that assumption.

Closed forms (lambda_i = PT spectrum of the pure part: c^2, s^2, cs, -cs [, 0, 0]):
    mu_k = sum_i ((1 - eps) lambda_i + eps / D)^k,   I_k = (1 - eps + eps / D)^k + (D - 1) (eps / D)^k
    N(rho)  = max(0, (1 - eps) c s - eps / D)        (negativity of the fitted mixed state)
    N_pure  = c s = sin(theta) / 2                   (negativity of the pure part)

Data: mu2 (= I2, destructive SWAP D2, counted once), I3, I4, mu3, mu4 (+ mu5, mu6 for 2x3), each x_k = <Z>_k / f_k,
sigma_k = bootstrap sigma of the raw <Z>_k / f_k. Calibration f_k: (i) 'loo' = in-family leave-one-out MLE
(identical to --calibration loo_family, key 'loo_rodzina'), (ii) 'produkty' = product states (role 'kal'), same Gaussian MLE.
Note: with in-family calibration the references are assumed to have the IDEAL (pure) moments, so a common white-noise
admixture of all psi(theta) is absorbed into f_k; eps then measures mixing in EXCESS of the references. Product-state
calibration does not have this degeneracy (but has the transfer problem described in docs/additional_results.pdf).

Point estimate: grid (theta 0.05 deg x eps 0.0005) + bounded least-squares refinement. 68 % profile CI of any
function g(theta, eps): range of g over {chi2 <= chi2_min + 1} on the fine grid. Bootstrap B (shots resampled,
f re-fitted per replica, checkpointed chunks in pp_boot_ckpt/). Binomial check: same model, binomial likelihood of
the raw ancilla (parity) counts with the ancilla readout model.

    python code/hardware/pseudo_pure_mle.py --tests     # synthetic: moment space + count level, known eps, theta
    python code/hardware/moments_estimators.py --plan data/hardware/davcatil7guc73celmfg/plan_ibm_kingston.json \
        --results data/hardware/davcatil7guc73celmfg --calibration pseudo_pure -B 1000 \
        --out data/processed/noDD_estimators/results_kingston_loo.json      # adds key "pseudoczysty" to the json
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # code/
import moments_estimators as P  # noqa: E402
from repo_paths import data, inp, out as _out  # noqa: E402

WORKDIR = _out("processed", "noDD_estimators", is_dir=True)   # checkpoints (redirected by compare_noDD_DD.py)

DTOT = {"22": 4, "23": 6}
MOMS = {"22": ("mu2", "I3", "I4", "mu3", "mu4"), "23": ("mu2", "I3", "I4", "mu3", "mu4", "mu5", "mu6")}
CALIBS = ("loo", "produkty")


# ============================================================================ model
def model(sysn, th, ep, moms):
    """th (rad), ep: broadcastable arrays. Returns dict moment -> array."""
    D = DTOT[sysn]
    th, ep = np.broadcast_arrays(np.asarray(th, float), np.asarray(ep, float))
    c, s = np.cos(th / 2), np.sin(th / 2)
    lam = [c * c, s * s, c * s, -c * s] + ([np.zeros_like(c)] * 2 if sysn == "23" else [])
    e = [(1 - ep) * l + ep / D for l in lam]
    out = {}
    for m in moms:
        k = int(m[-1])
        if m.startswith("mu"):
            out[m] = sum(v ** k for v in e)
        else:
            out[m] = (1 - ep + ep / D) ** k + (D - 1) * (ep / D) ** k
    return out


def n_mixed(sysn, th, ep):
    c, s = np.cos(np.asarray(th) / 2), np.sin(np.asarray(th) / 2)
    return np.maximum(0.0, (1 - ep) * c * s - ep / DTOT[sysn])


def n_pure(th):
    return np.sin(np.asarray(th)) / 2


_GRID = {}


def _grid(fine):
    if fine not in _GRID:
        if fine:
            th = np.radians(np.linspace(0, 90, 1801)); ep = np.linspace(0, 1, 2001)
        else:
            th = np.radians(np.linspace(0, 90, 181)); ep = np.linspace(0, 1, 201)
        T, E = np.meshgrid(th, ep, indexing="ij")
        _GRID[fine] = (T, E)
    return _GRID[fine]


_MTAB = {}


def _mtab(sysn, fine):
    key = (sysn, fine)
    if key not in _MTAB:
        T, E = _grid(fine)
        _MTAB[key] = model(sysn, T, E, MOMS[sysn])
    return _MTAB[key]


def fit(sysn, x, s, fine=False):
    """x, s: dicts moment -> value, sigma (moments in MOMS[sysn] that are present)."""
    ms = [m for m in MOMS[sysn] if m in x]
    T, E = _grid(fine)
    tab = _mtab(sysn, fine)
    chi = np.zeros_like(T)
    for m in ms:
        chi += ((tab[m] - x[m]) / s[m]) ** 2
    j = np.unravel_index(int(np.argmin(chi)), chi.shape)
    z0 = np.array([T[j], E[j]])
    xv = np.array([x[m] for m in ms]); sv = np.array([s[m] for m in ms])
    res = lambda z: (np.array([model(sysn, z[0], z[1], (m,))[m] for m in ms]).ravel() - xv) / sv
    r = least_squares(res, z0, bounds=([0, 0], [math.pi / 2, 1.0]), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    c2 = float(np.sum(r.fun ** 2))
    th, ep = (r.x if c2 <= chi[j] else z0)
    c2 = min(c2, float(chi[j]))
    out = dict(theta_deg=float(np.degrees(th)), eps=float(ep), N_mixed=float(n_mixed(sysn, th, ep)),
               N_pure=float(n_pure(th)), chi2=c2, dof=len(ms) - 2, moments=ms)
    if fine:
        reg = chi <= c2 + 1.0
        Th, Ep = T[reg], E[reg]
        for name, g in (("theta_deg", np.degrees(Th)), ("eps", Ep), ("N_mixed", n_mixed(sysn, Th, Ep)), ("N_pure", n_pure(Th))):
            out[name + "_ci68_profile"] = [float(min(g.min(), out[name])), float(max(g.max(), out[name]))]
        S2 = max(1.0, c2 / max(len(ms) - 2, 1))                  # PDG scale factor^2 when chi2/dof > 1
        out["scale_factor"] = float(math.sqrt(S2))
        regS = chi <= c2 + S2
        for name, g in (("N_mixed", n_mixed(sysn, T[regS], E[regS])), ("N_pure", n_pure(T[regS]))):
            out[name + "_ci68_scaled"] = [float(min(g.min(), out[name])), float(max(g.max(), out[name]))]
        regS95 = chi <= c2 + 2.71 * S2
        out["N_mixed_lo95_scaled"] = float(min(n_mixed(sysn, T[regS95], E[regS95]).min(), out["N_mixed"]))
        reg95 = chi <= c2 + 2.71                                  # one-sided 95 % lower limits
        out["N_mixed_lo95_profile"] = float(min(n_mixed(sysn, T[reg95], E[reg95]).min(), out["N_mixed"]))
        out["N_pure_lo95_profile"] = float(min(n_pure(T[reg95]).min(), out["N_pure"]))
    return out


def fit_binom(sysn, obs, fine=True):
    """obs: moment -> (n0, n, a, b, f) of that circuit; p0 = a + b (1 + f t)/2."""
    T, E = _grid(fine)
    tab = _mtab(sysn, fine)
    nll = np.zeros_like(T)
    for m, (c0, c, a, b, f) in obs.items():
        p = np.clip(a + b * (1 + f * tab[m]) / 2, 1e-9, 1 - 1e-9)
        nll -= c0 * np.log(p) + (c - c0) * np.log(1 - p)
    j = np.unravel_index(int(np.argmin(nll)), nll.shape)
    th, ep = T[j], E[j]
    return dict(theta_deg=float(np.degrees(th)), eps=float(ep), N_mixed=float(n_mixed(sysn, th, ep)), N_pure=float(n_pure(th)))


# ============================================================================ calibrated moments
def tables(recs, n0, sig, readout=True):
    """calib -> (system, label) -> dict(x, s, f, obs, role, theta_deg). 'loo' identical to 'loo_rodzina'."""
    z = P.ancilla_z(recs, n0, readout)
    n = np.array([r["n"] for r in recs], float)
    ra, rb = P.readout_params(recs, n0, readout)
    t = np.array([r["theory"] if r.get("theory") is not None else np.nan for r in recs], float)
    fam, kal, oth = {}, {}, {}
    for i, r in enumerate(recs):
        if r["system"] not in DTOT:
            continue
        mom = "mu2" if r["moment"] == "D2" else r["moment"]
        if mom not in MOMS[r["system"]]:
            continue
        key = (r["system"], mom)
        if P._is_family(r):
            fam.setdefault(key, {})[r["label"]] = i
        elif r["role"] == "kal":
            kal.setdefault(key, {})[r["label"]] = i
        elif r["role"] in ("test", "kal_spl"):
            oth.setdefault(key, {})[r["label"]] = i
    fit_f = lambda idx: P.fit_f(idx, z, t, sig, None, None, None, None, "mle_gauss")
    f_prod = {key: fit_f(list(d.values())) for key, d in kal.items()}
    f_fam_all = {key: fit_f(list(d.values())) for key, d in fam.items()}
    out = {c: {} for c in CALIBS}
    for key, d in list(fam.items()) + list(oth.items()):
        sysn, mom = key
        for lab, i in d.items():
            for cal in CALIBS:
                if cal == "loo":
                    f = fit_f([j for l2, j in fam[key].items() if l2 != lab]) if lab in fam.get(key, {}) else f_fam_all[key]
                else:
                    f = f_prod[key]
                st = out[cal].setdefault((sysn, lab), dict(x={}, s={}, f={}, obs={}, role=recs[i]["role"],
                                                           theta_deg=recs[i].get("theta_deg")))
                st["f"][mom] = float(f)
                if f > 1e-3:
                    st["x"][mom] = float(z[i] / f)
                    st["s"][mom] = float(sig[i] / f)
                else:          # f clipped to 0 (happens for mu6 in a few replicas): moment kept but uninformative
                    st["x"][mom], st["s"][mom] = 0.0, 1e3
                st["obs"][mom] = (float(n0[i]), float(n[i]), float(ra[i]), float(rb[i]), float(f))
    return out


def fit_all(tabs, fine=False, binom=False):
    res = {}
    for cal, T in tabs.items():
        for key, st in T.items():
            if not all(m in st["x"] for m in MOMS[key[0]]):
                continue
            o = fit(key[0], st["x"], st["s"], fine=fine)
            if binom:
                o["binom"] = fit_binom(key[0], st["obs"])
            res[(cal, key)] = o
    return res


# ============================================================================ bootstrap
SCAL = ("theta_deg", "eps", "N_mixed", "N_pure", "chi2")


def _chunk(args):
    recs, n0, n, sig, readout, reps, seed, path = args
    rows = {}
    for r in reps:
        nb = np.random.default_rng([seed, r]).binomial(n.astype(int), n0 / n).astype(float)
        fr = fit_all(tables(recs, nb, sig, readout))
        rows[r] = {f"{c}|{k[0]}|{k[1]}": {q: o[q] for q in SCAL} for (c, k), o in fr.items()}
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rows, fh)
    os.replace(tmp, path)
    return len(rows)


def bootstrap(recs, n0, sig, readout, B, ckdir, seed=20261002, chunk=50):
    ckdir = Path(ckdir); ckdir.mkdir(exist_ok=True)
    n = np.array([r["n"] for r in recs], float)
    meta = dict(B=B, seed=seed, chunk=chunk, n_recs=len(recs), sum_n0=float(np.sum(n0)))
    mp = ckdir / "meta.json"
    if mp.exists() and json.load(open(mp)) != meta:
        raise SystemExit(f"ERROR: {ckdir} belongs to a different run; remove it manually")
    json.dump(meta, open(mp, "w"))
    jobs = [(recs, n0, n, sig, readout, list(range(c0, min(B, c0 + chunk))), seed, ckdir / f"part_{c0:05d}.pkl")
            for c0 in range(0, B, chunk) if not (ckdir / f"part_{c0:05d}.pkl").exists()]
    print(f"  pseudo-pure bootstrap: {B} replicas, {len(jobs)} chunks to compute", flush=True)
    if jobs:
        import multiprocessing as mpc
        with mpc.get_context("fork").Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
            for k, _ in enumerate(pool.imap_unordered(_chunk, jobs)):
                print(f"    {k + 1}/{len(jobs)}", flush=True)
    rows = {}
    for c0 in range(0, B, chunk):
        rows.update(pickle.load(open(ckdir / f"part_{c0:05d}.pkl", "rb")))
    if sorted(rows) != list(range(B)):
        raise SystemExit("ERROR: incomplete pseudo-pure bootstrap")
    return [rows[r] for r in range(B)]


# ============================================================================ run (from moments_estimators.py)
def run_hw(a, plan, recs, truth, jobs, missing):
    ro = not a.bez_odczytu
    n0 = np.array([r["n0"] for r in recs], float)
    sig = P.raw_sigma(recs, B=a.B, readout=ro)
    tabs = tables(recs, n0, sig, ro)
    _, st_ref = P.estimate_generic(recs, n0, readout=ro, mode="loo_rodzina", how="mle_gauss", sig=sig)
    dmax = max(abs(st["x"][m] - st_ref[k]["x"][m]) for k, st in tabs["loo"].items() for m in st["x"] if m in st_ref[k]["x"])
    if dmax > 1e-12:
        raise SystemExit(f"ERROR: 'loo' moments differ from loo_rodzina ({dmax:g})")
    t0 = time.time()
    pt = fit_all(tabs, fine=True, binom=True)
    print(f"  fits to the data: {time.time() - t0:.0f} s; agreement of loo moments with loo_rodzina {dmax:.0e}", flush=True)
    ck = WORKDIR / "pp_boot_ckpt"
    reps = bootstrap(recs, n0, sig, ro, a.B, ck)
    states = []
    for (cal, key), o in sorted(pt.items()):
        kk = f"{cal}|{key[0]}|{key[1]}"
        arr = {q: np.array([r[kk][q] for r in reps if kk in r]) for q in SCAL}
        st = tabs[cal][key]
        row = dict(calibration=cal, system=key[0], label=key[1], role=st["role"], theta_true=st["theta_deg"],
                   truth=truth.get(key), x=st["x"], s=st["s"], f=st["f"], fit=o,
                   boot={q: dict(sd=float(v.std()), ci68=[float(np.percentile(v, 16)), float(np.percentile(v, 84))])
                         for q, v in arr.items()})
        row["binom_minus_gauss_in_sd"] = {q: (o["binom"][q] - o[q]) / row["boot"][q]["sd"] if row["boot"][q]["sd"] > 0 else 0.0
                                          for q in ("theta_deg", "eps", "N_mixed", "N_pure")}
        states.append(row)
    summ = {}
    for cal in CALIBS:
        for sysn in ("22", "23"):
            fam = [s for s in states if s["calibration"] == cal and s["system"] == sysn and s["role"] == "test"
                   and s["theta_true"] is not None]
            if not fam:
                continue
            for q in ("N_mixed", "N_pure"):
                summ[f"{cal}|{sysn}|{q}|mean_abs_dN"] = float(np.mean([abs(s["fit"][q] - s["truth"]["N"]) for s in fam]))
                for ci in ("profile", "scaled"):
                    summ[f"{cal}|{sysn}|{q}|cover68_{ci}"] = int(sum(s["fit"][f"{q}_ci68_{ci}"][0] - 1e-9 <= s["truth"]["N"]
                                                                     <= s["fit"][f"{q}_ci68_{ci}"][1] + 1e-9 for s in fam))
            summ[f"{cal}|{sysn}|mean_chi2_per_dof"] = float(np.mean([s["fit"]["chi2"] / s["fit"]["dof"] for s in fam]))
            summ[f"{cal}|{sysn}|max_binom_minus_gauss_sd"] = float(max(abs(v) for s in fam for v in s["binom_minus_gauss_in_sd"].values()))
    out = dict(model="rho = (1-eps)|psi(theta)><psi(theta)| + eps I/D; LU-invariance => pure part general",
               B=a.B, data_moments={k: list(v) for k, v in MOMS.items()}, states=states, summary=summ,
               delta_chi2_ci68=1.0, plan_hash=plan["plan_hash"], jobs=jobs, missing_circuits=missing)
    path = Path(a.out)
    base = json.load(open(path)) if path.exists() else {}
    if base and base.get("plan_hash") not in (None, plan["plan_hash"]):
        raise SystemExit(f"ERROR: {path} has a different plan_hash")
    base["pseudoczysty"] = out
    tmp = str(path) + ".tmp"
    json.dump(base, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, path)
    print(f"written key 'pseudoczysty' to {path}")
    for k, v in sorted(summ.items()):
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}/6")
    return out


# ============================================================================ synthetic tests
def tests(seed=11):
    rng = np.random.default_rng(seed)
    ok = True

    def check(c, msg):
        nonlocal ok
        print(("  OK   " if c else "  FAIL ") + msg, flush=True)
        ok &= bool(c)

    # 0. closed forms vs density matrix
    for sysn, (dA, dB) in (("22", (2, 2)), ("23", (2, 3))):
        D = DTOT[sysn]
        for th, ep in ((0.3, 0.0), (1.1, 0.07), (math.pi / 2, 0.4)):
            psi = np.zeros(dA * dB); psi[0] = math.cos(th / 2); psi[dB + 1] = math.sin(th / 2)
            rho = (1 - ep) * np.outer(psi, psi) + ep * np.eye(D) / D
            ex = P.moments_of(rho, dA, dB)
            md = model(sysn, th, ep, MOMS[sysn])
            err = max(abs(float(md[m]) - ex[m]) for m in MOMS[sysn])
            check(err < 1e-12 and abs(float(n_mixed(sysn, th, ep)) - ex["N"]) < 1e-12,
                  f"{sysn} closed forms = density matrix (theta={th:.2f}, eps={ep}): max |d| {err:.1e}")
    # 1. moment space: known (theta, eps) + Gaussian noise of hardware size
    sg = {"mu2": 0.005, "I3": 0.016, "I4": 0.030, "mu3": 0.021, "mu4": 0.028, "mu5": 0.065, "mu6": 0.35}
    for sysn in ("23", "22"):
        cov = {"N_mixed": 0, "eps": 0}; errs = []; nrep = 60
        for _ in range(nrep):
            th = math.radians(rng.uniform(0, 90)); ep = rng.uniform(0, 0.15)
            md = model(sysn, th, ep, MOMS[sysn])
            x = {m: float(md[m]) + rng.normal(0, sg[m]) for m in MOMS[sysn]}
            o = fit(sysn, x, {m: sg[m] for m in MOMS[sysn]}, fine=True)
            Nt = float(n_mixed(sysn, th, ep))
            errs.append(abs(o["N_mixed"] - Nt))
            cov["N_mixed"] += o["N_mixed_ci68_profile"][0] - 1e-9 <= Nt <= o["N_mixed_ci68_profile"][1] + 1e-9
            cov["eps"] += o["eps_ci68_profile"][0] - 1e-9 <= ep <= o["eps_ci68_profile"][1] + 1e-9
        check(0.5 <= cov["N_mixed"] / nrep <= 0.9 and 0.5 <= cov["eps"] / nrep <= 0.9 and np.mean(errs) < 0.03,
              f"{sysn} moment space, eps in [0, 0.15]: 68% coverage N(rho) {cov['N_mixed'] / nrep:.2f}, eps {cov['eps'] / nrep:.2f}, "
              f"mean |dN| {np.mean(errs):.4f}")
        th, ep = math.radians(0), 0.08
        md = model(sysn, th, ep, MOMS[sysn])
        fp = 0
        for _ in range(40):
            x = {m: float(md[m]) + rng.normal(0, sg[m]) for m in MOMS[sysn]}
            o = fit(sysn, x, {m: sg[m] for m in MOMS[sysn]}, fine=True)
            fp += o["N_mixed_lo95_profile"] > 0
        check(fp <= 5, f"{sysn} theta=0, eps=0.08: 95% lower bound N(rho) > 0 (false alarm) in {fp}/40 (expected <= ~5%)")
    # 2. count level: hardware-shaped records, family + kalspl + Bell with eps_true, products pure, hardware f
    import moments_estimators as PN
    hw = data("hardware", "davcatil7guc73celmfg")
    plan, recs, tomo, truth, jobs = PN.load_plan_results(str(hw / "plan_ibm_kingston.json"), str(hw))
    fhw = json.load(open(inp("processed", "noDD_estimators", "results_kingston_loo.json")))["calibration"]["loo_mle"]["f"]["f_all"]
    eps_true = 0.06
    n = np.array([r["n"] for r in recs], float)
    p0 = np.empty(len(recs))
    for i, r in enumerate(recs):
        if r["system"] in DTOT and r["role"] != "ro":
            mom = "mu2" if r["moment"] in ("D2", "I2") else r["moment"]
            fk = fhw.get(f"{r['system']}_{r['moment']}", 0.8)
            if r["role"] == "kal":
                tt = 1.0
            else:
                th = math.radians(r["theta_deg"]) if r.get("theta_deg") is not None else math.pi / 2
                tt = float(model(r["system"], th, eps_true, (mom,))[mom]) if mom in MOMS[r["system"]] or mom == "mu2" else r["theory"]
            p0[i] = (1 + fk * tt) / 2
        elif r["role"] == "ro":
            p0[i] = 1.0 if r["moment"] == "ro0" else 0.0
        else:
            p0[i] = r["n0"] / r["n"]
    n0 = rng.binomial(n.astype(int), p0).astype(float)
    sig = PN.raw_sigma(recs, B=200, readout=True)
    res = fit_all(tables(recs, n0, sig, True), fine=True)
    for cal in CALIBS:
        for sysn in ("23", "22"):
            fam = [(k, o) for (c, k), o in res.items() if c == cal and k[0] == sysn and k[1].startswith("psi_th")]
            me = np.mean([o["eps"] for _, o in fam])
            dth = np.mean([abs(o["theta_deg"] - int(k[1][-3:])) for k, o in fam])
            if cal == "produkty":
                check(abs(me - eps_true) < 0.03 and dth < 6,
                      f"counts {sysn} [{cal}]: mean eps {me:.3f} (true {eps_true}), mean |dtheta| {dth:.1f} deg")
            else:
                check(dth < 6, f"counts {sysn} [{cal}]: mean eps {me:.3f} (expected ~0: common noise is absorbed by f), "
                               f"mean |dtheta| {dth:.1f} deg")
    print("pseudo-pure TESTS:", "ALL OK" if ok else "FAILURES")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tests", action="store_true", help="synthetic end-to-end tests")
    a = ap.parse_args()
    if a.tests:
        tests()
    else:
        ap.print_help()
