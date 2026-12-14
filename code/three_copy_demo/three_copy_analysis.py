#!/usr/bin/env python
"""Three-copy advantage window from the Kingston data (section "Hardware demonstration" of the paper): pure-state
invariants measured on hardware, white-noise admixture rho_q = q psi + (1 - q) I/d done in the analysis.

Data (read only):
  K1 = job davrueql7guc73cfdvu0 (with DD; core plan circuits = data/processed/comparison_noDD_DD/K1)
  K0 = job davcatil7guc73celmfg (without DD; data/processed/comparison_noDD_DD/K0)
  family psi(theta) = cos(theta/2)|00> + sin(theta/2)|11> (concurrence sin theta), theta in {0,15,30,45,60,90} deg,
  2x2 and 2x3 (embedded), circuits D2 (destructive SWAP: mu2 = I2), mu3, I3 (3-copy Hadamard tests).
Estimators: moments_estimators.estimate_generic unchanged (in-family leave-one-out calibration, the paper's 'loo_mle';
  variants loo_mean, loo_binom and products for the spread), ancilla readout correction on.
Errors: bootstrap over shots of every circuit (whole pipeline including the calibration, B replicas, joint for mu3, I3, D2),
  + calibration (LOO) spread: RMS over the OTHER family members of (estimate - truth) of the same quantity,
  + job-to-job: RMS over family members of (K1 - K0) / sqrt(2).
Identity admixture (exact, verified symbolically and numerically in identities()):
  mu3(rho_q) = q^3 mu3(psi) + 3 q^2 b P + 3 q b^2 + d b^3,  I3(rho_q) = q^3 I3(psi) + 3 q^2 b P + 3 q b^2 + d b^3,
  mu2(rho_q) = I2(rho_q) = q^2 P + 2 q b + d b^2,  b = (1 - q)/d,  P = Tr psi^2 = mu2(psi) = I2(psi) (D2, measured),
  hence C3(rho_q) = q^3 C3(psi) exactly: the one-identity terms need Tr[(psi^G)^2] = Tr[psi^2] (equal for every operator)
  and Tr psi^G = Tr psi = 1, so they cancel in C3 and no 2-copy input enters C3.

Usage (from the repository root):  python code/three_copy_demo/three_copy_analysis.py [-B 1000]
  The bootstrap replicas are cached in data/three_copy_demo/boot_<run>_<variant>.npz (resumable); with the deposited
  caches the run takes under a minute; --recompute-bootstrap recomputes them (single process, about 20 min).
Outputs: data/three_copy_demo/{results.json, analysis.log, window_C3.npz} (window_C3.npz is read by figure 4);
  with $REPRO_OUTPUT set, all outputs go there.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "hardware"))
sys.path.insert(0, str(CODE / "criteria_comparison"))
from repo_paths import inp, out  # noqa: E402
import moments_estimators as P  # noqa: E402
import criteria as KR  # noqa: E402  (oppt3_min)

RUNS = {"K1": ("processed", "comparison_noDD_DD", "K1"),
        "K0": ("processed", "comparison_noDD_DD", "K0")}
VARIANTS = {"loo_mle": ("loo_rodzina", "mle_gauss"), "loo_mean": ("loo_rodzina", "srednia"),
            "loo_binom": ("loo_rodzina", "mle_binom"), "products": ("produkty", "mle_gauss")}   # (mode, how) of estimate_generic
MAIN_RUN, MAIN_VARIANT = "K1", "loo_mle"
THETAS = [0, 15, 30, 45, 60, 90]
D = {"22": 4, "23": 6}
THRESHOLD_C3 = 1 / 36
Q_GRID = np.round(np.arange(0.40, 0.6201, 0.01), 4)
LOG = None
FRESH = False          # --recompute-bootstrap: ignore the deposited replicas (resume only from this run's own cache)


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG is not None:
        with open(LOG, "a") as f:
            f.write(s + "\n")


# ------------------------------------------------------------------------------------------------ identities
def identities():
    """Symbolic derivation (sympy) of the admixture polynomials + numeric check on random (also mixed) X."""
    import sympy as sp
    q, d, t1, t2, t3, s2, s3 = sp.symbols("q d T1 T2 T3 S2 S3")
    b = (1 - q) / d
    # Tr[(qX + b I)^k] = sum_j C(k, j) q^j b^(k-j) Tr X^j  (X and I commute), Tr I = d
    tr = lambda k, T: sum(sp.binomial(k, j) * q ** j * b ** (k - j) * (T[j] if j else d) for j in range(k + 1))
    mu3 = sp.expand(tr(3, {1: 1, 2: s2, 3: s3}))       # X = psi^G: Tr X = 1, Tr X^2 = S2, Tr X^3 = S3
    I3 = sp.expand(tr(3, {1: 1, 2: t2, 3: t3}))        # X = psi
    C3 = sp.simplify((mu3 - I3).subs(s2, t2))          # Tr[(X^G)^2] = Tr[X^2] for every X
    assert sp.simplify(C3 - q ** 3 * (s3 - t3)) == 0
    mu2 = sp.expand(tr(2, {1: 1, 2: t2}))
    res = dict(mu3=str(sp.factor_terms(mu3)), I3=str(sp.factor_terms(I3)), mu2=str(mu2), C3=str(sp.factor(C3)))
    # numeric: random mixed X (2x2 and 2x3)
    rng = np.random.default_rng(3)
    err = 0.0
    for dA, dB in ((2, 2), (2, 3)):
        dd = dA * dB
        for _ in range(50):
            G = rng.normal(size=(dd, dd)) + 1j * rng.normal(size=(dd, dd))
            X = G @ G.conj().T; X /= np.trace(X).real
            for qq in (0.3, 0.5, 0.7):
                R = qq * X + (1 - qq) * np.eye(dd) / dd
                pt = lambda M: M.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(dd, dd)
                m = lambda M, k: np.trace(np.linalg.matrix_power(M, k)).real
                bb = (1 - qq) / dd
                Pp = m(X, 2)
                err = max(err, abs(m(pt(R), 3) - (qq ** 3 * m(pt(X), 3) + 3 * qq ** 2 * bb * Pp + 3 * qq * bb ** 2 + dd * bb ** 3)),
                          abs(m(R, 3) - (qq ** 3 * m(X, 3) + 3 * qq ** 2 * bb * Pp + 3 * qq * bb ** 2 + dd * bb ** 3)),
                          abs(m(R, 2) - (qq ** 2 * Pp + 2 * qq * bb + dd * bb ** 2)),
                          abs((m(pt(R), 3) - m(R, 3)) - qq ** 3 * (m(pt(X), 3) - m(X, 3))))
    assert err < 1e-12, err
    res["numerical_error"] = float(err)
    return res


def pseudo_pure_bound(q, d):
    """Max |C3| over SEPARABLE pseudo-pure states q phi + (1-q) I/d with phi of Schmidt rank <= 2 (2x2, 2x3):
    sigma^G spectrum (1-q)/d + q (c^2, s^2, cs, -cs, 0...), separable iff q cs <= (1-q)/d, C3 = -3 q^3 (cs)^2
    -> 3 q (1-q)^2 / d^2 (2x2: 3q(1-q)^2/16; 2x3: q(1-q)^2/12). Checked numerically in check_pseudo_pure_bound()."""
    return 3 * q * (1 - q) ** 2 / d ** 2


def check_pseudo_pure_bound(n=20000):
    rng = np.random.default_rng(7)
    worst = {}
    for dA, dB in ((2, 2), (2, 3)):
        dd = dA * dB
        mx = -1.0
        for _ in range(n):
            v = rng.normal(size=dd) + 1j * rng.normal(size=dd); v /= np.linalg.norm(v)
            qq = rng.uniform(0.05, 0.95)
            R = qq * np.outer(v, v.conj()) + (1 - qq) * np.eye(dd) / dd
            pt = R.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(dd, dd)
            ev = np.linalg.eigvalsh(pt)
            if ev.min() < -1e-12:
                continue                                   # PPT = separable for 2x2 and 2x3
            C3 = np.sum(ev ** 3) - np.sum(np.linalg.eigvalsh(R) ** 3)
            mx = max(mx, abs(C3) / pseudo_pure_bound(qq, dd))
        worst[f"{dA}x{dB}"] = float(mx)
    assert all(v <= 1 + 1e-9 for v in worst.values()), worst
    return worst


# ------------------------------------------------------------------------------------------------ theory of the family
def family_state(theta_deg, system):
    th = math.radians(theta_deg)
    c, s = math.cos(th / 2), math.sin(th / 2)
    dA, dB = 2, (2 if system == "22" else 3)
    v = np.zeros(dA * dB); v[0] = c; v[dB + 1] = s       # |00> and |11> (index a*dB + b)
    return np.outer(v, v), dA, dB


def moments_rho_q(q, mu3p, I3p, Pp, d):
    b = (1 - q) / d
    mu3 = q ** 3 * mu3p + 3 * q ** 2 * b * Pp + 3 * q * b ** 2 + d * b ** 3
    I3 = q ** 3 * I3p + 3 * q ** 2 * b * Pp + 3 * q * b ** 2 + d * b ** 3
    mu2 = q ** 2 * Pp + 2 * q * b + d * b ** 2
    return mu2, mu3, I3


def ideal_thresholds(theta_deg, system):
    """Exact thresholds in q for rho_q built from the ideal psi(theta): entanglement, C3 > 1/36, pseudo-pure bound,
    p3-PPT, p3-OPPT (first q from which the criterion detects)."""
    rho, dA, dB = family_state(theta_deg, system)
    d = dA * dB
    pt = lambda M: M.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(d, d)
    m3p = float(np.sum(np.linalg.eigvalsh(pt(rho)) ** 3))
    qs = np.linspace(0.2, 1.0, 80001)
    res = {}
    lam = np.array([np.linalg.eigvalsh(pt(q * rho + (1 - q) * np.eye(d) / d)).min() for q in qs[::100]])
    qq = qs[::100]
    res["entangled"] = float(qq[np.argmax(lam < 0)])
    mu2, mu3, I3 = moments_rho_q(qs, m3p, 1.0, 1.0, d)
    C3 = mu3 - I3
    res["C3"] = float(qs[np.argmax(-C3 > THRESHOLD_C3)])
    res["PP"] = float(qs[np.argmax(-C3 > pseudo_pure_bound(qs, d))])
    res["p3PPT"] = float(qs[np.argmax(mu3 < mu2 ** 2)])
    res["OPPT"] = float(qs[np.argmax(mu3 < KR.oppt3_min(mu2))])
    return res


# ------------------------------------------------------------------------------------------------ hardware
def load_run(run):
    d = RUNS[run]
    plan, recs, tomo, truth, jobs = P.load_plan_results(inp(*d, "plan_core.json"), inp(*d, "results_core"))
    return plan, recs, truth, jobs


def extract(states):
    """(system, theta) -> dict mu3, I3, P (= D2), C3 for the family states."""
    res = {}
    for (sysn, lab), st in states.items():
        if st["role"] != "test" or st.get("theta_deg") is None:
            continue
        x = st["x"]
        if all(k in x for k in ("mu3", "I3", "D2")):
            res[(sysn, int(st["theta_deg"]))] = dict(mu3=x["mu3"], I3=x["I3"], P=x["D2"], C3=x["mu3"] - x["I3"],
                                                     f_mu3=st["f"].get("mu3"), f_I3=st["f"].get("I3"), f_D2=st["f"].get("D2"))
    return res


def estimate(run, variant, B, seed=2026):
    """Point estimate + joint bootstrap replicas (resumable cache data/three_copy_demo/boot_<run>_<variant>.npz)."""
    plan, recs, truth, jobs = load_run(run)
    mode, how = VARIANTS[variant]
    n = np.array([r["n"] for r in recs], int)
    n0 = np.array([r["n0"] for r in recs], float)
    sig = P.raw_sigma(recs, B=200, readout=True)
    _, st = P.estimate_generic(recs, n0, readout=True, mode=mode, how=how, sig=sig)
    pt = extract(st)
    keys = sorted(pt)
    name = f"boot_{run}_{variant}.npz"
    fout = out("three_copy_demo", name)
    fin = fout if FRESH else inp("three_copy_demo", name)
    reps = []
    done = 0
    if fin.exists():
        z = np.load(fin, allow_pickle=True)
        if list(map(tuple, z["keys"])) == [(k[0], str(k[1])) for k in keys] and int(z["seed"]) == seed:
            reps = list(z["reps"]); done = len(reps)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for b in range(B):
        nb = rng.binomial(n, n0 / n).astype(float)        # draw always (keeps the random stream on resume)
        if b < done:
            continue
        _, sb = P.estimate_generic(recs, nb, readout=True, mode=mode, how=how, sig=sig)
        e = extract(sb)
        reps.append([[e[k][v] for v in ("mu3", "I3", "P")] for k in keys])
        if time.time() - t0 > 60 or b == B - 1:
            np.savez(fout, reps=np.array(reps), keys=np.array([(k[0], str(k[1])) for k in keys]), seed=seed)
            t0 = time.time()
    return dict(pt=pt, keys=keys, reps=np.array(reps)[:B], truth=truth, jobs=jobs)


def sigma_loo(pt, sysn, target, quantity, truthf):
    """RMS over the OTHER family members (theta != target) of estimate - truth: empirical calibration-transfer error
    of the in-family LOO calibration."""
    r = [pt[(sysn, t)][quantity] - truthf(sysn, t, quantity) for t in THETAS if t != target and (sysn, t) in pt]
    return float(np.sqrt(np.mean(np.square(r)))), r


def truth(sysn, t, w):
    rho, dA, dB = family_state(t, sysn)
    d = dA * dB
    pt = rho.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(d, d)
    m3 = float(np.sum(np.linalg.eigvalsh(pt) ** 3))
    return {"mu3": m3, "I3": 1.0, "P": 1.0, "C3": m3 - 1.0}[w]


def main():
    global LOG, FRESH
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-B", type=int, default=1000, help="bootstrap replicas (paper: 1000)")
    ap.add_argument("--targets", type=int, nargs="+", default=[30, 45, 60], help="theta (deg) of the scanned states")
    ap.add_argument("--recompute-bootstrap", action="store_true",
                    help="recompute the B replicas instead of reading the deposited caches (about 20 min on 24 cores; "
                         "use with REPRO_OUTPUT so that the deposited caches are not overwritten)")
    a = ap.parse_args()
    FRESH = a.recompute_bootstrap
    LOG = out("three_copy_demo", "analysis.log")
    LOG.write_text("")
    ids = identities()
    log("identities:", ids)
    pp = check_pseudo_pure_bound()
    log("pseudo-pure bound: max |C3| / bound over separable pseudo-pure states:", pp)
    est = {}
    for run in RUNS:
        for var in VARIANTS:
            est[(run, var)] = estimate(run, var, a.B)
            log(f"{run} {var}: B = {len(est[(run, var)]['reps'])}, " + ", ".join(
                f"{s}/{t}: C3 {v['C3']:+.4f}" for (s, t), v in sorted(est[(run, var)]["pt"].items()) if t in a.targets))
    res = dict(identities=ids, pseudo_pure_bound_test=pp, runs={run: est[(run, MAIN_VARIANT)]["jobs"] for run in RUNS},
               targets={}, pure={})
    # pure-state table (all thetas, all variants, both jobs)
    for (run, var), e in est.items():
        for k, v in e["pt"].items():
            i = e["keys"].index(k)
            R = e["reps"][:, i, :]
            res["pure"].setdefault(f"{k[0]}_{k[1]}", {})[f"{run}_{var}"] = dict(
                mu3=v["mu3"], I3=v["I3"], P=v["P"], C3=v["C3"], f_mu3=v["f_mu3"], f_I3=v["f_I3"], f_D2=v["f_D2"],
                sd_mu3=float(R[:, 0].std(ddof=1)), sd_I3=float(R[:, 1].std(ddof=1)), sd_P=float(R[:, 2].std(ddof=1)),
                sd_C3=float((R[:, 0] - R[:, 1]).std(ddof=1)))
    cache = {}
    for sysn in ("22", "23"):
        d = D[sysn]
        for target in a.targets:
            g = est[(MAIN_RUN, MAIN_VARIANT)]
            k = (sysn, target)
            if k not in g["pt"]:
                continue
            i = g["keys"].index(k)
            R = g["reps"][:, i, :]                     # [B, (mu3, I3, P)]
            v = g["pt"][k]
            # systematics on the pure-state quantities
            sl = {w: sigma_loo(g["pt"], sysn, target, w, truth) for w in ("C3", "mu3", "P")}
            k0 = est[("K0", MAIN_VARIANT)]["pt"]
            dj = {w: float(np.sqrt(np.mean([(g["pt"][(sysn, t)][w] - k0[(sysn, t)][w]) ** 2 for t in THETAS
                                             if (sysn, t) in k0 and (sysn, t) in g["pt"]]) / 2)) for w in ("C3", "mu3", "P")}
            spread = {w: float((max(est[(MAIN_RUN, var)]["pt"][k][w] for var in VARIANTS if var != "products")
                                - min(est[(MAIN_RUN, var)]["pt"][k][w] for var in VARIANTS if var != "products")) / 2)
                      for w in ("C3", "mu3", "P")}
            sys_ = {w: math.sqrt(sl[w][0] ** 2 + dj[w] ** 2) for w in ("C3", "mu3", "P")}
            thr = ideal_thresholds(target, sysn)
            rows = []
            arr = {k_: [] for k_ in ("q", "C3", "sC3", "mC3", "zC3", "mPP", "zPP", "mO", "sO", "zO", "mO_P1", "zO_P1",
                                      "C3_ideal", "mO_ideal")}
            for q in Q_GRID:
                mu2, mu3, I3 = moments_rho_q(q, v["mu3"], v["I3"], v["P"], d)
                C3 = mu3 - I3
                bm2, bm3, bI3 = moments_rho_q(q, R[:, 0], R[:, 1], R[:, 2], d)
                sb_C3 = float((bm3 - bI3).std(ddof=1))
                sC3 = math.hypot(sb_C3, q ** 3 * sys_["C3"])
                mC3 = -THRESHOLD_C3 - C3
                mPP = -pseudo_pure_bound(q, d) - C3
                mO = mu3 - float(KR.oppt3_min(mu2))
                bmO = bm3 - KR.oppt3_min(bm2)
                h = 1e-6
                dB = (float(KR.oppt3_min(mu2 + h)) - float(KR.oppt3_min(mu2 - h))) / (2 * h)
                b_ = (1 - q) / d
                # d mu3(rho_q)/d mu3(psi) = q^3; d mu3/dP = 3 q^2 b; d mu2/dP = q^2
                sys_O = math.hypot(q ** 3 * sys_["mu3"], (3 * q ** 2 * b_ - dB * q ** 2) * sys_["P"])
                sO = math.hypot(float(bmO.std(ddof=1)), sys_O)
                mu2_1, mu3_1, _ = moments_rho_q(q, v["mu3"], v["I3"], 1.0, d)
                mO1 = mu3_1 - float(KR.oppt3_min(mu2_1))
                sO1 = math.hypot(float((q ** 3 * R[:, 0]).std(ddof=1)), q ** 3 * sys_["mu3"])
                tm2, tm3, tI3 = moments_rho_q(q, truth(sysn, target, "mu3"), 1.0, 1.0, d)
                r = dict(q=float(q), mu2=mu2, mu3=mu3, I3=I3, C3=C3, sd_boot_C3=sb_C3, sd_C3=sC3,
                         margin_C3=mC3, z_C3=mC3 / sC3, margin_PP=mPP, z_PP=mPP / sC3,
                         margin_OPPT=mO, sd_OPPT=sO, z_OPPT=mO / sO, margin_OPPT_P1=mO1, z_OPPT_P1=mO1 / sO1,
                         C3_ideal=tm3 - tI3, margin_OPPT_ideal=tm3 - float(KR.oppt3_min(tm2)))
                rows.append(r)
                for k_, kk in (("q", "q"), ("C3", "C3"), ("sC3", "sd_C3"), ("mC3", "margin_C3"), ("zC3", "z_C3"),
                               ("mPP", "margin_PP"), ("zPP", "z_PP"), ("mO", "margin_OPPT"), ("sO", "sd_OPPT"),
                               ("zO", "z_OPPT"), ("mO_P1", "margin_OPPT_P1"), ("zO_P1", "z_OPPT_P1"),
                               ("C3_ideal", "C3_ideal"), ("mO_ideal", "margin_OPPT_ideal")):
                    arr[k_].append(r[kk])
            cache[f"{sysn}_{target}"] = {k_: np.array(v_) for k_, v_ in arr.items()}
            # windows from data: q range where C3 fires at 5 sigma and the OPPT point estimate is on the separable side
            win = [r["q"] for r in rows if r["z_C3"] >= 5 and r["margin_OPPT"] >= 0]
            win_pp = [r["q"] for r in rows if r["z_PP"] >= 5 and r["margin_OPPT"] >= 0]
            res["targets"][f"{sysn}_{target}"] = dict(
                system=sysn, theta_deg=target, concurrence=math.sin(math.radians(target)), ideal_thresholds=thr,
                pure=dict(v, sd_boot=dict(mu3=float(R[:, 0].std(ddof=1)), I3=float(R[:, 1].std(ddof=1)),
                                          P=float(R[:, 2].std(ddof=1)), C3=float((R[:, 0] - R[:, 1]).std(ddof=1))),
                          truth=dict(mu3=truth(sysn, target, "mu3"), C3=truth(sysn, target, "C3"))),
                sys=dict(loo={w: sl[w][0] for w in sl}, loo_residuals={w: sl[w][1] for w in sl}, job=dj, variants=spread,
                         total=sys_),
                C3_variants={f"{run}_{var}": est[(run, var)]["pt"][k]["C3"] for run in RUNS for var in VARIANTS},
                rows=rows, window_C3_5sigma_OPPT_fails=[min(win), max(win)] if win else None,
                window_PP_5sigma_OPPT_fails=[min(win_pp), max(win_pp)] if win_pp else None)
            log(f"{sysn} theta={target}: C3(psi) {v['C3']:+.4f} +- {float((R[:, 0] - R[:, 1]).std(ddof=1)):.4f} (boot), "
                f"sys LOO {sl['C3'][0]:.4f}, job {dj['C3']:.4f}; window 5 sigma & OPPT does not detect: "
                f"{res['targets'][f'{sysn}_{target}']['window_C3_5sigma_OPPT_fails']}")
    np.savez(out("three_copy_demo", "window_C3.npz"), **{f"{k}__{kk}": vv for k, d_ in cache.items() for kk, vv in d_.items()})
    json.dump(res, open(out("three_copy_demo", "results.json"), "w"), indent=1, default=float)
    log("written results.json and window_C3.npz")


if __name__ == "__main__":
    main()
