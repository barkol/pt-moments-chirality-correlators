#!/usr/bin/env python
"""Control-state study on the run without DD: candidate calibrations K0..K5 for the pseudo-pure MLE.

The methods, the acceptance criterion (A-D, function criterion) and the selection rule (function choose) were fixed
before the control state was evaluated; the selection is stored in data/processed/noDD_estimators/control_selection_rule.json.
The control state kalspl_th075 is a blind test: phases --tests, --loo and --select never see its records (they are
removed from the record list before anything is computed, checked by assert).

    python code/hardware/control_test.py --tests          # synthetic data with known f, delta, beta
    python code/hardware/control_test.py --loo            # LOO over all non-control states, every candidate -> control_loo.json
    python code/hardware/control_test.py --select         # applies the fixed rule -> control_selection_rule.json (writes once)
    python code/hardware/control_test.py --evaluate       # ONE evaluation of the control state -> control_result.json (writes once)
    python code/hardware/control_test.py --bootstrap -B 1000   # adopted method(s), shot bootstrap, all fits redone
                                          # -> control_bootstrap.json (checkpointed in control_boot_ckpt/, resumes)
Outputs go to data/processed/noDD_estimators/ (or $REPRO_OUTPUT/processed/noDD_estimators/).

Calibration model (per system s, moment m; z raw readout-corrected <Z>, t ideal value, sigma bootstrap sigma of z):
    z_r = f_m(c_r) (1 + eta_r) t_r + noise_r,   eta_r ~ N(0, delta_m^2)   (transfer error between states)
    K0: f_m = WLS over R_fam \\ {j}; delta = 0                         (= pseudo-pure 'loo', method of the paper)
    K1: f_m over R_fam \\ {j}; delta_m by ML on nested-LOO residuals over R_fam \\ {j}
    K2: f_m over R_all \\ {j}; delta_m by ML on nested-LOO residuals over R_all \\ {j}
    K3: f_m over R_fam \\ {j}; delta_m from nested-LOO family-calibrated predictions of every r in R_all \\ {j}
    K4[X]: f(c) = exp(a_m - beta X_c), (a, beta) by weighted NLS over R_all \\ {j}; delta = 0
    K5[X]: K4[X] + delta_m by ML on nested-LOO residuals over R_all \\ {j}
Target moment: x = z/f, s^2 = (sigma/f)^2 + x^2 (delta^2 + var(f)/f^2). Then the pseudo-pure fit of pseudo_pure_mle.py.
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
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # code/
import moments_estimators as P  # noqa: E402
import pseudo_pure_mle as PP  # noqa: E402
from repo_paths import data, inp, out as _out  # noqa: E402

HW = data("hardware", "davcatil7guc73celmfg")                  # run without DD
WORKDIR = _out("processed", "noDD_estimators", is_dir=True)

MOMS = PP.MOMS
FEATS = ("n2q", "esp_log", "idle_T2")
METHODS = ["K0", "K1", "K2", "K3"] + [f"K4[{x}]" for x in FEATS] + [f"K5[{x}]" for x in FEATS]
NPAR = {"K0": 1, "K1": 2, "K2": 2, "K3": 2}            # calibration parameters per moment (f, delta); K4: a_m + shared beta
for x in FEATS:
    NPAR[f"K4[{x}]"] = 1.5
    NPAR[f"K5[{x}]"] = 2.5
P2Q = 1.921992666008121e-3                              # median CZ error of the plan (plan_ibm_kingston.json "p2q")
BETA_DEVICE = {"n2q": P2Q, "esp_log": 1.0, "idle_T2": 1.0}
N_TRUE_CONTROL = None                                   # read from plan truth
DCHI68, DCHI95 = 1.0, 3.84
OUT_LOO = WORKDIR / "control_loo.json"
OUT_WYBOR = WORKDIR / "control_selection_rule.json"
OUT_KONTROLA = WORKDIR / "control_result.json"
OUT_BOOT = WORKDIR / "control_bootstrap.json"


# ============================================================================ data
def load(with_control=False):
    plan, recs, tomo, truth, jobs = P.load_plan_results(str(HW / "plan_ibm_kingston.json"), str(HW))
    feats = json.load(open(inp("processed", "noDD_estimators", "control_circuit_features.json")))
    if feats["source"]["plan_hash"] != plan["plan_hash"]:
        raise SystemExit("ERROR: circuit features belong to a different plan")
    if not with_control:
        recs = [r for r in recs if r["role"] != "kal_spl"]
        assert not any("kalspl" in r["label"] for r in recs)
    return plan, recs, truth, feats["circuits"]


def build(recs, truth, feats):
    """system -> label -> dict(role, kind, theta, idx{mom: record index}, t{mom}, X{mom: {feat}}, truth)."""
    S = {"22": {}, "23": {}}
    for i, r in enumerate(recs):
        if r["system"] not in S:
            continue
        mom = "mu2" if r["moment"] == "D2" else r["moment"]
        if mom not in MOMS[r["system"]]:
            continue
        if P._is_family(r):
            kind = "fam"
        elif r["role"] == "kal":
            kind = "prod"
        elif r["role"] == "test":
            kind = "bell"
        elif r["role"] == "kal_spl":
            kind = "control"
        else:
            continue
        st = S[r["system"]].setdefault(r["label"], dict(role=r["role"], kind=kind, theta=r.get("theta_deg"), idx={}, t={}, X={},
                                                         truth=truth[(r["system"], r["label"])]))
        st["idx"][mom] = i
        st["t"][mom] = float(r["theory"])
        st["X"][mom] = {x: float(feats[r["name"]][x]) for x in FEATS}
    for sysn in S:
        for lab, st in S[sysn].items():
            if set(st["idx"]) != set(MOMS[sysn]):
                raise SystemExit(f"ERROR: {sysn} {lab}: missing moments {set(MOMS[sysn]) - set(st['idx'])}")
    return S


def raw(recs, n0, readout=True):
    return P.ancilla_z(recs, n0, readout)


# ============================================================================ calibration primitives
def wls(z, t, s):
    w = 1 / s ** 2
    den = float(np.sum(w * t * t))
    f = float(np.sum(w * z * t) / den)
    return min(max(f, 1e-3), 1.0), 1.0 / den


def ml_delta(u, v, c):
    """ML of delta >= 0 in u_r ~ N(0, v_r + c_r delta^2)."""
    u, v, c = map(np.asarray, (u, v, c))
    g = np.linspace(0, 1.5, 3001)
    V = v[None, :] + c[None, :] * g[:, None] ** 2
    nll = 0.5 * np.sum(np.log(V) + u[None, :] ** 2 / V, axis=1)
    return float(g[int(np.argmin(nll))])


def _arr(S, sysn, labs, mom, z, sig):
    ii = [S[sysn][l]["idx"][mom] for l in labs]
    return z[ii], np.array([S[sysn][l]["t"][mom] for l in labs]), sig[ii]


def fit_depth(S, sysn, labs, z, sig, feat):
    """Joint weighted NLS: z = exp(a_m - beta X) t over all moments of labs. Returns (a dict, beta, cov, mom order)."""
    moms = list(MOMS[sysn])
    rows = [(moms.index(m), S[sysn][l]["X"][m][feat], S[sysn][l]["t"][m], z[S[sysn][l]["idx"][m]], sig[S[sysn][l]["idx"][m]])
            for l in labs for m in moms]
    mi = np.array([r[0] for r in rows]); X = np.array([r[1] for r in rows]); t = np.array([r[2] for r in rows])
    zz = np.array([r[3] for r in rows]); ss = np.array([r[4] for r in rows])
    a0 = []
    for k, m in enumerate(moms):
        sel = mi == k
        a0.append(math.log(wls(zz[sel], t[sel], ss[sel])[0]))
    xs = float(np.median(X)) or 1.0                   # scale for conditioning

    def res(p):
        a = p[:-1]; b = p[-1] / xs
        return (np.exp(a[mi] - b * X) * t - zz) / ss
    r = least_squares(res, np.array(a0 + [0.0]), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    J = r.jac
    try:
        cov = np.linalg.pinv(J.T @ J)
    except np.linalg.LinAlgError:
        cov = np.full((len(r.x), len(r.x)), np.nan)
    a = {m: float(r.x[k]) for k, m in enumerate(moms)}
    beta = float(r.x[-1] / xs)
    cov = cov.copy(); cov[-1, :] /= xs; cov[:, -1] /= xs
    return a, beta, cov, moms


class Calib:
    """Calibration of one system from reference labels; f(label, mom), var_rel(label, mom), delta[mom]."""

    def __init__(self, S, sysn, method, refs, z, sig):
        self.S, self.sysn, self.method, self.refs, self.z, self.sig = S, sysn, method, list(refs), z, sig
        fam = [l for l in refs if S[sysn][l]["kind"] == "fam"]
        self.delta = {m: 0.0 for m in MOMS[sysn]}
        if method in ("K0", "K1", "K3"):
            base = fam
        elif method == "K2" or method.startswith(("K4", "K5")):
            base = list(refs)
        else:
            raise ValueError(method)
        self.base = base
        if method.startswith(("K4", "K5")):
            self.feat = method[3:-1]
            self.a, self.beta, self.cov, self.moms = fit_depth(S, sysn, base, z, sig, self.feat)
        else:
            self.ff = {m: wls(*_arr(S, sysn, base, m, z, sig)) for m in MOMS[sysn]}
        if method in ("K1", "K2", "K3") or method.startswith("K5"):
            dref = fam if method == "K1" else list(refs)
            sub_m = {"K1": "K0", "K2": "K2nd", "K3": "K0"}.get(method) or f"K4[{self.feat}]"
            subs = {r: Calib(S, sysn, sub_m, [l for l in refs if l != r], z, sig) for r in dref}
            for m in MOMS[sysn]:
                u, v, c = [], [], []
                for r in dref:
                    i = S[sysn][r]["idx"][m]; tr = S[sysn][r]["t"][m]
                    fr, vr = subs[r].f(r, m), subs[r].var_rel(r, m)
                    u.append(z[i] - fr * tr); v.append(sig[i] ** 2 + (fr * tr) ** 2 * vr); c.append((fr * tr) ** 2)
                self.delta[m] = ml_delta(u, v, c)

    def f(self, lab, m):
        if hasattr(self, "ff"):
            return self.ff[m][0]
        X = self.S[self.sysn][lab]["X"][m][self.feat]
        return float(min(max(math.exp(self.a[m] - self.beta * X), 1e-3), 1.0))

    def var_rel(self, lab, m):
        """var(f)/f^2."""
        if hasattr(self, "ff"):
            f, v = self.ff[m]
            return v / f ** 2
        k = self.moms.index(m)
        X = self.S[self.sysn][lab]["X"][m][self.feat]
        g = np.zeros(len(self.moms) + 1); g[k] = 1.0; g[-1] = -X
        return float(g @ self.cov @ g)

    def moments(self, lab, z, sig):
        x, s = {}, {}
        for m in MOMS[self.sysn]:
            i = self.S[self.sysn][lab]["idx"][m]
            f = self.f(lab, m)
            x[m] = float(z[i] / f)
            s[m] = float(math.sqrt((sig[i] / f) ** 2 + x[m] ** 2 * (self.delta[m] ** 2 + self.var_rel(lab, m))))
        return x, s


# K2 nested: same as K2 but without delta (prediction of the left-out reference by WLS over R_all)
_orig_init = Calib.__init__


def _init(self, S, sysn, method, refs, z, sig):
    if method == "K2nd":
        self.S, self.sysn, self.method, self.refs, self.z, self.sig = S, sysn, method, list(refs), z, sig
        self.delta = {m: 0.0 for m in MOMS[sysn]}
        self.base = list(refs)
        self.ff = {m: wls(*_arr(S, sysn, refs, m, z, sig)) for m in MOMS[sysn]}
        return
    _orig_init(self, S, sysn, method, refs, z, sig)


Calib.__init__ = _init


# ============================================================================ pseudo-pure fit with 68 % and 95 % profile CIs
def ppfit(sysn, x, s, fine=True):
    o = PP.fit(sysn, x, s, fine=fine)
    if fine:
        T, E = PP._grid(True)
        tab = PP._mtab(sysn, True)
        chi = np.zeros_like(T)
        for m in o["moments"]:
            chi += ((tab[m] - x[m]) / s[m]) ** 2
        reg = chi <= o["chi2"] + DCHI95
        g = PP.n_mixed(sysn, T[reg], E[reg])
        o["N_mixed_ci95_profile"] = [float(min(g.min(), o["N_mixed"])), float(max(g.max(), o["N_mixed"]))]
        # correlation of theta and eps inside the 68 % region (epsilon-f / epsilon-theta trade-off diagnostic)
        reg68 = chi <= o["chi2"] + DCHI68
        if reg68.sum() > 3:
            o["corr_theta_eps_68"] = float(np.corrcoef(T[reg68], E[reg68])[0, 1])
    return o


# ============================================================================ LOO over all non-control states
def loo_all(S, z, sig, methods=METHODS, fine=True):
    res = {}
    for sysn in ("22", "23"):
        labs = [l for l, st in S[sysn].items() if st["kind"] != "control"]
        fam = [l for l in labs if S[sysn][l]["kind"] == "fam"]
        for meth in methods:
            rows = []
            for j in labs:
                refs = [l for l in labs if l != j]
                cal = Calib(S, sysn, meth, refs, z, sig)
                x, s = cal.moments(j, z, sig)
                tr = S[sysn][j]["truth"]
                r_std = {m: (x[m] - tr[m]) / s[m] for m in MOMS[sysn]}
                o = ppfit(sysn, x, s, fine=fine)
                rows.append(dict(label=j, kind=S[sysn][j]["kind"], N_true=float(tr["N"]), x=x, s=s, r_std=r_std,
                                 delta={m: cal.delta[m] for m in MOMS[sysn]},
                                 f={m: cal.f(j, m) for m in MOMS[sysn]},
                                 beta=getattr(cal, "beta", None), fit=o))
            res[f"{sysn}|{meth}"] = dict(rows=rows, summary=criterion(sysn, meth, rows))
            sm = res[f"{sysn}|{meth}"]["summary"]
            print(f"  {sysn} {meth:13s} chi2/dof {sm['chi2_per_dof']:.2f}  |r|<=1 {sm['frac_r1']:.2f}  |r|<=2 {sm['frac_r2']:.2f}  "
                  f"cov68 {sm['cover68']}/{sm['n_states']}  cov95 {sm['cover95']}/{sm['n_states']}  |dN| {sm['mean_abs_dN']:.3f}  "
                  f"beta {sm.get('beta_median')}  PASS {sm['pass']}", flush=True)
    return res


def criterion(sysn, meth, rows):
    r = np.array([v for row in rows for v in row["r_std"].values()])
    n = len(rows)
    cov68 = sum(row["fit"]["N_mixed_ci68_profile"][0] - 1e-9 <= row["N_true"] <= row["fit"]["N_mixed_ci68_profile"][1] + 1e-9 for row in rows)
    cov95 = sum(row["fit"]["N_mixed_ci95_profile"][0] - 1e-9 <= row["N_true"] <= row["fit"]["N_mixed_ci95_profile"][1] + 1e-9 for row in rows)
    dN = float(np.mean([abs(row["fit"]["N_mixed"] - row["N_true"]) for row in rows]))
    out = dict(n_states=n, n_resid=int(r.size), chi2=float(np.sum(r ** 2)), chi2_per_dof=float(np.mean(r ** 2)),
               frac_r1=float(np.mean(np.abs(r) <= 1)), frac_r2=float(np.mean(np.abs(r) <= 2)),
               cover68=int(cov68), cover95=int(cov95), mean_abs_dN=dN,
               per_kind={k: dict(n=sum(1 for row in rows if row["kind"] == k),
                                 chi2_per_dof=float(np.mean([v ** 2 for row in rows if row["kind"] == k for v in row["r_std"].values()])),
                                 cover95=sum(row["fit"]["N_mixed_ci95_profile"][0] - 1e-9 <= row["N_true"] <= row["fit"]["N_mixed_ci95_profile"][1] + 1e-9
                                             for row in rows if row["kind"] == k))
                         for k in sorted({row["kind"] for row in rows})})
    A = 0.5 <= out["chi2_per_dof"] <= 1.5 and 0.55 <= out["frac_r1"] <= 0.85 and out["frac_r2"] >= 0.90
    B = cov68 >= 0.5 * n and cov95 >= math.ceil(0.85 * n)
    C = dN <= 0.03
    D = True
    if meth.startswith(("K4", "K5")):
        feat = meth[3:-1]
        betas = [row["beta"] for row in rows]
        out["beta_median"] = float(np.median(betas))
        out["beta_range"] = [float(min(betas)), float(max(betas))]
        out["beta_over_device"] = float(np.median(betas) / BETA_DEVICE[feat])
        D = 1 / 3 <= out["beta_over_device"] <= 3
    out.update(A=bool(A), B=bool(B), C=bool(C), D=bool(D), **{"pass": bool(A and B and C and D)})
    return out


def choose(loo):
    """Selection rule: passing A-D, fewest calibration parameters, tie -> lower LOO chi2. Else K0."""
    out = {}
    for sysn in ("22", "23"):
        ok = [m for m in METHODS if loo[f"{sysn}|{m}"]["summary"]["pass"]]
        if ok:
            best = sorted(ok, key=lambda m: (NPAR[m], loo[f"{sysn}|{m}"]["summary"]["chi2"]))[0]
            out[sysn] = dict(adopted=best, passing=ok, reason="passes A-D; fewest parameters, then LOO chi2")
        else:
            out[sysn] = dict(adopted="K0", passing=[], reason="no method passes A-D; K0 (pseudo-pure LOO) is kept")
        feats_ok = {x: loo[f"{sysn}|K4[{x}]"]["summary"] for x in FEATS}
        out[sysn]["depth_feature_ranking"] = sorted(FEATS, key=lambda x: feats_ok[x]["chi2"])
    return out


# ============================================================================ control (ONE evaluation)
def control_eval(S, z, sig, methods=METHODS):
    out = {}
    for sysn in ("22", "23"):
        labs = [l for l, st in S[sysn].items() if st["kind"] != "control"]
        ctl = [l for l, st in S[sysn].items() if st["kind"] == "control"]
        assert len(ctl) == 1
        c = ctl[0]
        tr = S[sysn][c]["truth"]
        for meth in methods:
            cal = Calib(S, sysn, meth, labs, z, sig)
            x, s = cal.moments(c, z, sig)
            o = ppfit(sysn, x, s, fine=True)
            out[f"{sysn}|{meth}"] = dict(label=c, N_true=float(tr["N"]), x=x, s=s,
                                         r_std={m: (x[m] - tr[m]) / s[m] for m in MOMS[sysn]},
                                         delta=dict(cal.delta), f={m: cal.f(c, m) for m in MOMS[sysn]},
                                         beta=getattr(cal, "beta", None), fit=o,
                                         covered95=bool(o["N_mixed_ci95_profile"][0] - 1e-9 <= tr["N"] <= o["N_mixed_ci95_profile"][1] + 1e-9),
                                         covered68=bool(o["N_mixed_ci68_profile"][0] - 1e-9 <= tr["N"] <= o["N_mixed_ci68_profile"][1] + 1e-9))
    return out


# ============================================================================ bootstrap of adopted method(s)
def _boot_chunk(args):
    recs, n0, n, sig, reps, seed, path, meths = args
    plan_truth = _BOOT_CTX["truth"]; feats = _BOOT_CTX["feats"]
    S = build(recs, plan_truth, feats)
    rows = {}
    for rr in reps:
        nb = np.random.default_rng([seed, rr]).binomial(n.astype(int), n0 / n).astype(float)
        zb = raw(recs, nb)
        row = {}
        for sysn, meth in meths:
            labs_all = list(S[sysn])
            nonctl = [l for l in labs_all if S[sysn][l]["kind"] != "control"]
            cal_full = Calib(S, sysn, meth, nonctl, zb, sig)
            for j in labs_all:
                cal = cal_full if S[sysn][j]["kind"] == "control" else Calib(S, sysn, meth, [l for l in nonctl if l != j], zb, sig)
                x, s = cal.moments(j, zb, sig)
                o = PP.fit(sysn, x, s, fine=False)
                row[f"{sysn}|{meth}|{j}"] = {q: o[q] for q in ("theta_deg", "eps", "N_mixed", "N_pure", "chi2")}
        rows[rr] = row
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rows, fh)
    os.replace(tmp, path)
    return len(rows)


_BOOT_CTX = {}


def bootstrap(recs, truth, feats, n0, sig, meths, B, seed=20261003, chunk=25):
    ck = WORKDIR / "control_boot_ckpt"; ck.mkdir(exist_ok=True)
    n = np.array([r["n"] for r in recs], float)
    meta = dict(B=B, seed=seed, chunk=chunk, meths=[list(m) for m in meths], n_recs=len(recs), sum_n0=float(n0.sum()))
    mp = ck / "meta.json"
    if mp.exists() and json.load(open(mp)) != meta:
        raise SystemExit(f"ERROR: {ck} belongs to a different run; remove it manually")
    json.dump(meta, open(mp, "w"))
    _BOOT_CTX.update(truth=truth, feats=feats)
    jobs = [(recs, n0, n, sig, list(range(c0, min(B, c0 + chunk))), seed, ck / f"part_{c0:05d}.pkl", meths)
            for c0 in range(0, B, chunk) if not (ck / f"part_{c0:05d}.pkl").exists()]
    print(f"  control bootstrap: {B} replicas, {len(jobs)} chunks to compute", flush=True)
    if jobs:
        import multiprocessing as mpc
        with mpc.get_context("fork").Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
            for k, _ in enumerate(pool.imap_unordered(_boot_chunk, jobs)):
                print(f"    {k + 1}/{len(jobs)}", flush=True)
    rows = {}
    for c0 in range(0, B, chunk):
        rows.update(pickle.load(open(ck / f"part_{c0:05d}.pkl", "rb")))
    if sorted(rows) != list(range(B)):
        raise SystemExit("ERROR: incomplete bootstrap")
    return [rows[r] for r in range(B)]


# ============================================================================ synthetic tests
def tests(seed=7):
    """Hardware-shaped synthetic counts. Truth: f_m per moment (hardware loo values), state-dependent transfer
    eta ~ N(0, delta_true) independent per (state, moment), pure states, readout as measured. Checks: delta recovered,
    K0 under-covers when delta_true > 0, K1/K2 cover; depth model recovers a planted beta; K0 = pseudo-pure 'loo'."""
    rng = np.random.default_rng(seed)
    ok = True

    def check(c, msg):
        nonlocal ok
        print(("  OK   " if c else "  FAIL ") + msg, flush=True)
        ok &= bool(c)

    plan, recs, truth, feats = load()
    S = build(recs, truth, feats)
    n = np.array([r["n"] for r in recs], float)
    n0d = np.array([r["n0"] for r in recs], float)
    sig = P.raw_sigma(recs, B=200, readout=True)
    z_data = raw(recs, n0d)
    # 0. K0 identical to the pseudo-pure 'loo' moments on the data (family states)
    tabs = PP.tables(recs, n0d, sig, True)
    dmax = 0.0
    for sysn in ("22", "23"):
        fam = [l for l, st in S[sysn].items() if st["kind"] == "fam"]
        for j in fam:
            cal = Calib(S, sysn, "K0", [l for l in S[sysn] if l != j], z_data, sig)
            x, _ = cal.moments(j, z_data, sig)
            dmax = max(dmax, max(abs(x[m] - tabs["loo"][(sysn, j)]["x"][m]) for m in MOMS[sysn]))
    check(dmax < 1e-9, f"K0 = pseudo-pure 'loo' on the family (max |dx| {dmax:.1e})")
    fhw = json.load(open(inp("processed", "noDD_estimators", "results_kingston_loo.json")))["calibration"]["loo_mle"]["f"]["f_all"]

    def synth(delta_true, beta=0.0, feat="esp_log"):
        p0 = n0d / n
        p0 = p0.copy()
        ra, rb = P.readout_params(recs, n0d, True)
        for sysn in ("22", "23"):
            for lab, st in S[sysn].items():
                for m, i in st["idx"].items():
                    r = recs[i]
                    fk = fhw.get(f"{sysn}_{r['moment']}", 0.8)
                    X = st["X"][m][feat]; X0 = np.mean([S[sysn][l]["X"][m][feat] for l in S[sysn] if S[sysn][l]["kind"] == "fam"])
                    fe = fk * math.exp(-beta * (X - X0)) * (1 + rng.normal(0, delta_true))
                    zt = min(max(fe * st["t"][m], -1), 1)
                    p0[i] = ra[i] + rb[i] * (1 + zt) / 2
        return rng.binomial(n.astype(int), np.clip(p0, 0, 1)).astype(float)

    # 1. delta recovery and coverage
    for dtrue in (0.0, 0.05):
        stats = {m: [] for m in ("K0", "K1", "K2")}
        dl = []
        for rep in range(4):
            z = raw(recs, synth(dtrue))
            for meth in ("K0", "K1", "K2"):
                rs = []
                for sysn in ("22", "23"):
                    labs = [l for l in S[sysn] if S[sysn][l]["kind"] != "control"]
                    for j in labs:
                        cal = Calib(S, sysn, meth, [l for l in labs if l != j], z, sig)
                        x, s = cal.moments(j, z, sig)
                        rs += [(x[m] - S[sysn][j]["truth"][m]) / s[m] for m in MOMS[sysn]]
                        if meth == "K2" and sysn == "23":
                            dl += [cal.delta[m] for m in ("mu3", "I3", "mu4")]
                stats[meth].append(float(np.mean(np.square(rs))))
        c = {m: float(np.mean(v)) for m, v in stats.items()}
        if dtrue == 0:
            check(all(0.6 <= c[m] <= 1.5 for m in c), f"delta_true=0: chi2/dof LOO K0 {c['K0']:.2f}, K1 {c['K1']:.2f}, K2 {c['K2']:.2f} (~1)")
        else:
            check(c["K0"] > 2.0 and 0.6 <= c["K2"] <= 1.6,
                  f"delta_true=0.05: chi2/dof K0 {c['K0']:.2f} (>2, no delta term), K1 {c['K1']:.2f}, K2 {c['K2']:.2f} (~1); "
                  f"mean delta K2 (2x3 mu3,I3,mu4) {np.mean(dl):.3f}")
    # 2. depth model: planted beta on esp_log
    btrue = 1.0
    bs = []
    for rep in range(3):
        z = raw(recs, synth(0.0, beta=btrue))
        labs = [l for l in S["23"] if S["23"][l]["kind"] != "control"]
        bs.append(Calib(S, "23", "K4[esp_log]", labs, z, sig).beta)
    check(abs(np.mean(bs) - btrue) < 0.8, f"K4[esp_log] recovers beta = {btrue}: {np.mean(bs):.2f} +- {np.std(bs):.2f} "
                                          f"(small spread of esp_log over the references, so beta is weakly determined)")
    # 3. planted error is caught: shift one product's z by 10 sigma -> its standardized residual under K0 must exceed 5
    z = raw(recs, synth(0.0))
    j = "kal_0_1"; i = S["23"][j]["idx"]["mu3"]
    zp = z.copy(); zp[i] += 10 * sig[i]
    labs = [l for l in S["23"] if S["23"][l]["kind"] != "control"]
    cal = Calib(S, "23", "K0", [l for l in labs if l != j], zp, sig)
    x, s = cal.moments(j, zp, sig)
    rr = (x["mu3"] - 1.0) / s["mu3"]
    check(rr > 5, f"negative control: planted +10 sigma in 23_mu3_{j} -> r = {rr:.1f}")
    print("control TESTS:", "ALL OK" if ok else "FAILURES")
    if not ok:
        raise SystemExit(1)


# ============================================================================ main
def jdump(obj, path):
    tmp = str(path) + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tests", dest="testy", action="store_true")
    ap.add_argument("--loo", action="store_true")
    ap.add_argument("--select", dest="wybor", action="store_true")
    ap.add_argument("--evaluate", dest="kontrola", action="store_true")
    ap.add_argument("--bootstrap", action="store_true")
    ap.add_argument("-B", type=int, default=1000)
    a = ap.parse_args()
    if a.testy:
        tests(); return
    if a.loo:
        plan, recs, truth, feats = load(with_control=False)
        S = build(recs, truth, feats)
        n0 = np.array([r["n0"] for r in recs], float)
        sig = P.raw_sigma(recs, B=1000, readout=True)
        z = raw(recs, n0)
        t0 = time.time()
        res = loo_all(S, z, sig)
        jdump(dict(plan_hash=plan["plan_hash"], methods=METHODS, npar=NPAR, beta_device=BETA_DEVICE,
                   control_records_present=False, results=res, seconds=time.time() - t0), OUT_LOO)
        print("written", OUT_LOO); return
    if a.wybor:
        if OUT_WYBOR.exists():
            raise SystemExit(f"ERROR: {OUT_WYBOR} already exists (the selection is made once)")
        loo = json.load(open(OUT_LOO))["results"]
        w = choose(loo)
        w["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        jdump(w, OUT_WYBOR)
        print(json.dumps(w, indent=1)); return
    if a.kontrola:
        if not OUT_WYBOR.exists():
            raise SystemExit("ERROR: run --select first (the rule is fixed before the evaluation)")
        if OUT_KONTROLA.exists():
            raise SystemExit(f"ERROR: {OUT_KONTROLA} already exists (the control state is evaluated once)")
        plan, recs, truth, feats = load(with_control=True)
        S = build(recs, truth, feats)
        n0 = np.array([r["n0"] for r in recs], float)
        sig = P.raw_sigma(recs, B=1000, readout=True)
        z = raw(recs, n0)
        res = control_eval(S, z, sig)
        w = json.load(open(OUT_WYBOR))
        jdump(dict(plan_hash=plan["plan_hash"], wybor=w, results=res,
                   written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), OUT_KONTROLA)
        for k, v in res.items():
            F = v["fit"]
            print(f"  {k:16s} N = {F['N_mixed']:.3f} [{F['N_mixed_ci68_profile'][0]:.3f}, {F['N_mixed_ci68_profile'][1]:.3f}] "
                  f"95 [{F['N_mixed_ci95_profile'][0]:.3f}, {F['N_mixed_ci95_profile'][1]:.3f}]  true {v['N_true']:.3f}  "
                  f"chi2 {F['chi2']:.1f}/{F['dof']}  covered95 {v['covered95']}")
        return
    if a.bootstrap:
        if not OUT_KONTROLA.exists():
            raise SystemExit("ERROR: run --evaluate first")
        w = json.load(open(OUT_WYBOR))
        meths = sorted({("22", "K0"), ("23", "K0"), ("22", w["22"]["adopted"]), ("23", w["23"]["adopted"])})
        plan, recs, truth, feats = load(with_control=True)
        S = build(recs, truth, feats)
        n0 = np.array([r["n0"] for r in recs], float)
        sig = P.raw_sigma(recs, B=1000, readout=True)
        reps = bootstrap(recs, truth, feats, n0, sig, meths, a.B)
        out = {}
        for key in reps[0]:
            arr = {q: np.array([r[key][q] for r in reps]) for q in reps[0][key]}
            out[key] = {q: dict(sd=float(v.std()), ci68=[float(np.percentile(v, 16)), float(np.percentile(v, 84))],
                                lo95=float(np.percentile(v, 5)), ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])
                        for q, v in arr.items()}
        jdump(dict(plan_hash=plan["plan_hash"], B=a.B, methods=[list(m) for m in meths],
                   note="shot bootstrap; per replica all calibration fits (f, delta, beta) and pseudo-pure fits redone; "
                        "every non-control state LOO (removed from all calibration fits), control calibrated on all non-control states", stats=out), OUT_BOOT)
        print("written", OUT_BOOT); return
    ap.print_help()


if __name__ == "__main__":
    main()
