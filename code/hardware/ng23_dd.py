#!/usr/bin/env python
"""Newton-Girard (NG) for 2x3 on the DD data set (ibm_kingston, job davrueql7guc73cfdvu0).

Question: with f(mu6) = 0.30 (no DD: 0.04), does full model-free NG for 2x3 work?

Everything is computed with the unchanged estimators ng_variants.py and moments_estimators.py.

  data   : core circuits exactly as in data/processed/comparison_noDD_DD/K1/{plan_core.json, results_core/}
           + the new control kalspl01_th075 (7 circuits from the full result file of the job, block 'dodatek' = extra).
  calib. : LOO in-family (two-stage: f_k by Gaussian MLE over the other five psi(theta), then the estimator),
           sigma_k^2 = s_k^2 (shots) + delta_k^2 (systematic, nested LOO), identical to ng_variants.moment_table.
  (a) NG6   : plain Newton-Girard with mu2..mu6.
  (b) A_spec: constrained spectral fit (6 real eigenvalues of rho^T_A, trace 1, in [-1/2, 1], <= 2 negative), profile
              68 % interval (dchi2 = 1) and one-sided 95 % lower bound (dchi2 = 2.71).
  (c) C_lo_2345 / C_lo_23456: certified one-sided 95 % lower bound from mu2..mu5 / mu2..mu6.
  bootstrap B = 1000: core states reuse the K1 checkpoints (same records, same seed; read-only, meta verified);
              the new control gets its own resumable bootstrap (data/processed/ng23_dd/boot_ckpt/).
  budget : (i) ng_variants.diagnosis with the DD bootstrap sigmas (ideal moments + measured sigmas);
           (ii) Monte Carlo of NG6 / A_spec / lower bounds with ideal moments + Gaussian noise of the DD sigmas
               (shot-only and shot+systematic), checkpointed (mc_ckpt_*/).

  python code/hardware/ng23_dd.py --tests      # cheap guards (regression vs K1/ng.json on 2 states)
  python code/hardware/ng23_dd_part.py         # run used for the numbers (MC only for completed scenarios) -> ng23_dd_part.json
  python code/hardware/ng23_dd.py -B 1000      # full run incl. all MC scenarios -> ng23_dd.json (several hours)
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # code/
from repo_paths import data, inp, out as _out  # noqa: E402

HERE = _out("processed", "ng23_dd", is_dir=True)               # outputs and checkpoints of this analysis
K1 = inp("processed", "comparison_noDD_DD", "K1")
K0 = inp("processed", "comparison_noDD_DD", "K0")
JOB = "davrueql7guc73cfdvu0"
PLAN_FULL = data("hardware", JOB, "plan_DD.json")
RES_FULL = data("hardware", JOB, f"counts_{JOB}.json")
NODD_DIAG = inp("processed", "noDD_estimators", "ng_diagnosis.json")

import moments_estimators as P  # noqa: E402
import ng_variants as NG  # noqa: E402

NG.WORKDIR = HERE       # any checkpoint default of the imported modules points here
P.WORKDIR = HERE
CTRL_OLD, CTRL_NEW = "kalspl_th075", "kalspl01_th075"
SEED_NEW = 20261004
LOG = HERE / "ng23_dd.log"


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a") as fh:
        fh.write(s + "\n")


def jdump(obj, path):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)


def fail(msg):
    log("ERROR: " + msg)
    raise SystemExit("ERROR: " + msg)


# ============================================================================ data
def load_core():
    plan, recs, tomo, truth, jobs = P.load_plan_results(str(K1 / "plan_core.json"), str(K1 / "results_core"))
    if list(jobs) != [JOB]:
        fail(f"jobs {list(jobs)} != [{JOB}]")
    return plan, recs, truth


def load_new_control():
    """Records of the 7 kalspl01_th075 circuits (anc + D2) in the moments_estimators format, from the unchanged result file."""
    plan = json.load(open(PLAN_FULL))
    by = {m["name"]: m for m in plan["circuits"]}
    d = json.load(open(RES_FULL))
    if d.get("plan_hash") != plan["plan_hash"] or d.get("job_id") != JOB:
        fail("result file does not match the plan/job")
    out = []
    for c in d["circuits"]:
        m = by[c["name"]]
        if m["label"] != CTRL_NEW or m["kind"] not in ("anc", "D2"):
            continue
        cnt = c["counts"]
        n = sum(cnt.values())
        n0 = P.d2_parity_n0(cnt) if m["kind"] == "D2" else cnt.get("0", 0)
        out.append(dict(name=m["name"], system=m["system"], moment=m["moment"], label=m["label"], role=m["role"],
                        theta_deg=m.get("theta_deg"), n0=n0, n=n, q_meas=m.get("q_meas"),
                        theory=m.get("z_ideal", m.get("theory")), class_id=m.get("class_id"), job_id=JOB))
    if sorted(r["moment"] for r in out) != sorted(["D2", "I3", "mu3", "I4", "mu4", "mu5", "mu6"]):
        fail(f"new control: moments {[r['moment'] for r in out]}")
    truth = next(m["truth"] for m in plan["circuits"] if m["label"] == CTRL_NEW)
    return out, truth


def sigma_ext(core, new, sig_core, B=1000):
    """raw sigma of the new-control records with the same recipe (readout from the core ro records). The core sigma is
    the K1 one (raw_sigma over the core records only), so the family calibration is unchanged."""
    ro = [r for r in core if r["role"] == "ro"]
    s = P.raw_sigma(new + ro, B=B, readout=True)[: len(new)]
    return np.r_[sig_core, s]


# ============================================================================ bootstrap of the new control (resumable)
def _boot_chunk_new(args):
    recs, n0, n, sig, reps, seed, path, keys = args
    rows = {}
    for r in reps:
        nb = np.random.default_rng([seed, r]).binomial(n.astype(int), n0 / n).astype(float)
        tab = NG.moment_table(recs, nb, sig, True)
        rows[r] = {}
        for key in keys:
            st = tab[key]
            o = NG.variants(key[0], st["x"], st["s"], st["delta"], intervals=False)
            rows[r][f"{key[0]}|{key[1]}"] = NG.flatten(o)
            rows[r]["_x|" + key[1]] = dict(st["x"])
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rows, fh)
    os.replace(tmp, path)
    return len(rows)


def boot_new(recs, n0, sig, B, keys, ckdir, chunk=25):
    ckdir.mkdir(exist_ok=True)
    n = np.array([r["n"] for r in recs], float)
    meta = dict(B=B, seed=SEED_NEW, chunk=chunk, n_recs=len(recs), sum_n0=float(n0.sum()), keys=[list(k) for k in keys])
    mp = ckdir / "meta.json"
    if mp.exists() and json.load(open(mp)) != meta:
        fail(f"{ckdir} belongs to a different run; remove it manually")
    json.dump(meta, open(mp, "w"))
    jobs = [(recs, n0, n, sig, list(range(c0, min(B, c0 + chunk))), SEED_NEW, ckdir / f"part_{c0:05d}.pkl", keys)
            for c0 in range(0, B, chunk) if not (ckdir / f"part_{c0:05d}.pkl").exists()]
    log(f"  bootstrap of the new control: {B} replicas, {len(jobs)} chunks to compute")
    if jobs:
        import multiprocessing as mpc
        t0 = time.time()
        with mpc.get_context("fork").Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
            for k, _ in enumerate(pool.imap_unordered(_boot_chunk_new, jobs)):
                if (k + 1) % 10 == 0 or k + 1 == len(jobs):
                    log(f"    {k + 1}/{len(jobs)} chunks, {time.time() - t0:.0f} s")
    rows = {}
    for c0 in range(0, B, chunk):
        rows.update(pickle.load(open(ckdir / f"part_{c0:05d}.pkl", "rb")))
    if sorted(rows) != list(range(B)):
        fail("incomplete bootstrap of the new control")
    return [rows[r] for r in range(B)]


def load_k1_boot(core, n0):
    """K1 NG bootstrap replicas (read-only). Valid only if its meta matches these records exactly."""
    ck = K1 / "ng_boot_ckpt"
    meta = json.load(open(ck / "meta.json"))
    want = dict(B=meta["B"], seed=20261001, chunk=25, n_recs=len(core), sum_n0=float(np.sum(n0)))
    if meta != want:
        fail(f"K1 checkpoint does not match: {meta} != {want}")
    rows = {}
    for f in sorted(glob.glob(str(ck / "part_*.pkl"))):
        rows.update(pickle.load(open(f, "rb")))
    if sorted(rows) != list(range(meta["B"])):
        fail("K1 checkpoint incomplete")
    return [rows[r] for r in range(meta["B"])]


# ============================================================================ data variants (parallel, one state per process)
def _one_state(args):
    key, x, s, dl = args
    o = NG.variants(key[0], x, s, dl, intervals=True)
    ms = NG.MOMS[key[0]]
    ks = tuple(int(q[2:]) for q in ms)
    xv = np.array([x[q] for q in ms]); tv = np.sqrt(np.array([s[q] for q in ms]) ** 2 + np.array([dl[q] for q in ms]) ** 2)
    o["C_lo_23456"] = NG.lower_bound(xv, tv, ks, 6, 2)
    fl = NG.flatten(o)
    fl["C_lo_23456.lo"] = float(o["C_lo_23456"]["lo"])
    fl["C_lo_23456.chi2_min"] = float(o["C_lo_23456"]["chi2_min"])
    roots = P.newton_girard_negativity({int(q[2:]): x[q] for q in ms}, 6)[1]
    return key, fl, o["A_spec"]["profile"], [[float(z.real), float(z.imag)] for z in roots]


def data_variants(tab, keys):
    import multiprocessing as mpc
    args = [(k, tab[k]["x"], tab[k]["s"], tab[k]["delta"]) for k in keys]
    with mpc.get_context("fork").Pool(min(len(args), max(1, (os.cpu_count() or 2) - 2))) as pool:
        res = pool.map(_one_state, args)
    return {k: dict(est=fl, profile=pr, ng6_roots=rt) for k, fl, pr, rt in res}


# ============================================================================ error budget (ideal moments + DD sigmas)
def _fam_moms(th_deg):
    lam = NG._fam_lam(math.radians(th_deg))
    return lam, {k: float(np.sum(lam ** k)) for k in range(2, 7)}, float(-lam[lam < 0].sum())


def _mc_chunk(args):
    th, sg_noise, sg_fit, reps, seed, path = args
    lam, mu, Nt = _fam_moms(th)
    rows = []
    for r in reps:
        rng = np.random.default_rng([seed, int(th), r])
        x = {f"mu{k}": mu[k] + rng.normal(0, sg_noise[f"mu{k}"]) for k in range(2, 7)}
        xv = np.array([x[f"mu{k}"] for k in range(2, 7)]); sv = np.array([sg_fit[f"mu{k}"] for k in range(2, 7)])
        a = NG.spectral_estimate(xv, sv, (2, 3, 4, 5, 6), 6, 2, intervals=True)
        l5 = NG.lower_bound(xv[:4], sv[:4], (2, 3, 4, 5), 6, 2)
        rows.append(dict(NG6=NG.ng({k: x[f"mu{k}"] for k in range(2, 7)}, 6), A=a["N"], lo68=a["lo68"], hi68=a["hi68"],
                         lo95_6=a["lo95"], lo95_5=l5["lo"]))
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rows, fh)
    os.replace(tmp, path)
    return len(rows)


def mc_budget(sig_by_theta, scen, R, ckdir, chunk=10, seed=777):
    """sig_by_theta: theta -> (noise sigma dict, fit sigma dict). Returns per-theta summary."""
    ckdir.mkdir(exist_ok=True)
    meta = dict(R=R, chunk=chunk, seed=seed, scen=scen, sig={str(k): v for k, v in sig_by_theta.items()})
    mp = ckdir / "meta.json"
    if mp.exists() and json.load(open(mp)) != json.loads(json.dumps(meta)):
        fail(f"{ckdir} belongs to a different run; remove it manually")
    json.dump(meta, open(mp, "w"))
    jobs = []
    for th, (sn, sf) in sig_by_theta.items():
        for c0 in range(0, R, chunk):
            p = ckdir / f"th{int(th):03d}_{c0:05d}.pkl"
            if not p.exists():
                jobs.append((th, sn, sf, list(range(c0, min(R, c0 + chunk))), seed, p))
    log(f"  MC of the error budget [{scen}]: {len(sig_by_theta)} x {R} realisations, {len(jobs)} chunks to compute")
    if jobs:
        import multiprocessing as mpc
        t0 = time.time()
        with mpc.get_context("fork").Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
            for k, _ in enumerate(pool.imap_unordered(_mc_chunk, jobs)):
                if (k + 1) % 20 == 0 or k + 1 == len(jobs):
                    log(f"    {k + 1}/{len(jobs)} chunks, {time.time() - t0:.0f} s")
    out = {}
    for th in sig_by_theta:
        rows = []
        for c0 in range(0, R, chunk):
            rows += pickle.load(open(ckdir / f"th{int(th):03d}_{c0:05d}.pkl", "rb"))
        if len(rows) != R:
            fail(f"MC {scen} theta {th}: {len(rows)} != {R}")
        _, _, Nt = _fam_moms(th)
        a = {q: np.array([r[q] for r in rows]) for q in rows[0]}
        out[str(th)] = dict(N_true=Nt, R=R,
                            NG6_mean_abs_dN=float(np.mean(np.abs(a["NG6"] - Nt))), NG6_median_abs_dN=float(np.median(np.abs(a["NG6"] - Nt))),
                            A_mean_abs_dN=float(np.mean(np.abs(a["A"] - Nt))),
                            A_cover68=float(np.mean((a["lo68"] - 1e-9 <= Nt) & (Nt <= a["hi68"] + 1e-9))),
                            lo95_6_valid=float(np.mean(a["lo95_6"] <= Nt + 1e-9)), lo95_5_valid=float(np.mean(a["lo95_5"] <= Nt + 1e-9)),
                            lo95_6_mean=float(np.mean(a["lo95_6"])), lo95_5_mean=float(np.mean(a["lo95_5"])),
                            false_pos_lo95_6=float(np.mean(a["lo95_6"] > 1e-9)) if Nt < 1e-12 else None,
                            false_pos_lo95_5=float(np.mean(a["lo95_5"] > 1e-9)) if Nt < 1e-12 else None)
    tot = {q: float(np.mean([v[q] for v in out.values()])) for q in ("NG6_mean_abs_dN", "A_mean_abs_dN", "A_cover68",
                                                                     "lo95_6_valid", "lo95_5_valid")}
    return dict(per_theta=out, mean_over_theta=tot)


# ============================================================================ main
def summarize_boot(pt, reps, kk):
    return NG.summarize_state(pt, reps, kk)


def run(B, R_mc):
    LOG.write_text("")
    t00 = time.time()
    plan, core, truth = load_core()
    n0c = np.array([r["n0"] for r in core], float)
    sig_core = P.raw_sigma(core, B=1000, readout=True)
    tab_core = NG.moment_table(core, n0c, sig_core, True)
    ref = json.load(open(K1 / "ng.json"))
    # regression 1: calibrated moments identical to K1/ng.json
    dmax = 0.0
    for st in ref["states"]:
        k = (st["system"], st["label"])
        for m, v in st["x"].items():
            dmax = max(dmax, abs(tab_core[k]["x"][m] - v), abs(tab_core[k]["delta"][m] - st["delta"][m]), abs(tab_core[k]["s"][m] - st["s"][m]))
    if dmax > 1e-12:
        fail(f"moments disagree with K1/ng.json (max {dmax:g})")
    log(f"[regression] x, s, delta = K1/ng.json (max |d| = {dmax:.1e})")
    new, truth_new = load_new_control()
    recs = core + new
    n0 = np.array([r["n0"] for r in recs], float)
    sig = sigma_ext(core, new, sig_core)
    tab = NG.moment_table(recs, n0, sig, True)
    for k in tab_core:                     # adding the new control must not change any core state
        for m in tab_core[k]["x"]:
            if abs(tab[k]["x"][m] - tab_core[k]["x"][m]) > 1e-15 or abs(tab[k]["delta"][m] - tab_core[k]["delta"][m]) > 1e-15:
                fail(f"the new control changes {k} {m}")
    truth = dict(truth); truth[("23", CTRL_NEW)] = truth_new
    keys23 = sorted(k for k in tab if k[0] == "23")
    log(f"2x3 states: {[k[1] for k in keys23]}")
    t0 = time.time()
    dv = data_variants(tab, keys23)
    log(f"variants on the data (9 states, profile intervals): {time.time() - t0:.0f} s")
    # regression 2: data variants identical (up to optimiser noise) to K1/ng.json
    drep = {}
    for st in ref["states"]:
        if st["system"] != "23":
            continue
        k = ("23", st["label"])
        for q, e in st["est"].items():
            if q in dv[k]["est"]:
                drep[f"{st['label']}|{q}"] = abs(dv[k]["est"][q] - e["value"])
    dm = max(drep.values())
    log(f"[regression] 2x3 variants vs K1/ng.json: max |d| = {dm:.2e} ({max(drep, key=drep.get)})")
    if dm > 2e-3:
        fail("variants disagree with K1/ng.json")
    for k in keys23:
        e = dv[k]["est"]
        if abs(e["C_lo_23456.lo"] - e["A_spec.lo95"]) > 2e-3:
            fail(f"{k}: C_lo_23456 {e['C_lo_23456.lo']} != A_spec.lo95 {e['A_spec.lo95']}")
    log("[check] C_lo_23456 = A_spec.lo95 (the same procedure) on all states")
    # bootstrap
    reps_core = load_k1_boot(core, n0c)
    reps_new = boot_new(recs, n0, sig, B, [("23", CTRL_NEW)], HERE / "boot_ckpt")
    states = []
    for k in keys23:
        kk = f"{k[0]}|{k[1]}"
        reps = reps_new if k[1] == CTRL_NEW else reps_core
        pt = {q: v for q, v in dv[k]["est"].items() if not q.startswith("C_lo_23456")}
        est = NG.summarize_state(pt, reps, kk)
        for q in ("C_lo_23456.lo", "C_lo_23456.chi2_min"):
            est[q] = dict(value=dv[k]["est"][q])
        st = tab[k]
        if k[1] == CTRL_NEW:
            x_err = {m: float(np.std([r["_x|" + CTRL_NEW][m] for r in reps])) for m in st["x"]}
        else:
            x_err = {m: float(np.std([r["_x"][kk][m] for r in reps])) for m in st["x"]}
        states.append(dict(system="23", label=k[1], role=st["role"], theta_deg=st["theta_deg"], truth=truth.get(k),
                           x=st["x"], s=st["s"], delta=st["delta"], f=st["f"], x_err=x_err, est=est,
                           profile=dv[k]["profile"], ng6_roots=dv[k]["ng6_roots"], B=len(reps),
                           boot_source="K1/ng_boot_ckpt (read-only)" if k[1] != CTRL_NEW else "boot_ckpt"))
    fam = [s for s in states if s["role"] == "test" and s["theta_deg"] is not None]
    summ = {}
    for q in ("NG6.N", "A_spec.N", "A_spec_stat.N", "B_NG5.N", "B_NG4.N", "B_spec4.N"):
        summ[f"{q}|mean_abs_dN"] = float(np.mean([abs(s["est"][q]["value"] - s["truth"]["N"]) for s in fam]))
    summ["A_spec|cover68"] = int(sum(s["est"]["A_spec.lo68"]["value"] - 1e-9 <= s["truth"]["N"] <= s["est"]["A_spec.hi68"]["value"] + 1e-9 for s in fam))
    for q in ("C_lo_2345.lo", "C_lo_23456.lo", "A_spec.lo95", "C_lo_234.lo"):
        summ[f"{q}|valid"] = int(sum(s["est"][q]["value"] <= s["truth"]["N"] + 1e-9 for s in fam))
    summ["n_family"] = len(fam)
    # error budget (i): the diagnosis code of the run without DD with the DD bootstrap sigmas
    t0 = time.time()
    diag = NG.diagnosis(loo_json=K1 / "loo.json", out=HERE / "ng_diagnosis_dd.json")
    log(f"diagnosis (ng_variants.diagnosis, DD sigmas): {time.time() - t0:.0f} s -> ng_diagnosis_dd.json")
    diag_old = json.load(open(NODD_DIAG))
    # error budget (ii): MC of every estimator with ideal moments + DD sigmas
    sig_th = {}
    for s in fam:
        xe = {("mu2" if m == "mu2" else m): s["x_err"][m] for m in NG.MOMS["23"]}
        tv = {m: float(math.hypot(s["s"][m], s["delta"][m])) for m in NG.MOMS["23"]}
        sig_th[int(s["theta_deg"])] = (xe, tv)
    mc_stat = mc_budget({th: (v[0], v[0]) for th, v in sig_th.items()}, "shots", R_mc, HERE / "mc_ckpt_shots")
    mc_sys = mc_budget({th: (v[1], v[1]) for th, v in sig_th.items()}, "shots+systematics", R_mc, HERE / "mc_ckpt_sys")
    # no-DD sigmas for contrast (same MC, sigmas from K0 loo.json bootstrap)
    k0 = json.load(open(K0 / "loo.json"))
    sig0 = {}
    for s in k0["calibration"]["loo_mle"]["states"]:
        if s["system"] == "23" and s["role"] == "test":
            sig0[int(s["theta_deg"])] = ({m: s["x_err"]["D2" if m == "mu2" else m] for m in NG.MOMS["23"]},) * 2
    mc_k0 = mc_budget(sig0, "shots_noDD", R_mc, HERE / "mc_ckpt_shots_noDD")
    out = dict(job=JOB, B=B, method=__doc__, states=states, summary=summ,
               k1_reference=dict(file="processed/comparison_noDD_DD/K1/ng.json", max_abs_diff_variants=dm),
               diagnosis_dd=dict(mean_over_theta=diag["mean_over_theta"]),
               diagnosis_noDD=dict(mean_over_theta=diag_old["mean_over_theta"]),
               mc=dict(shots=mc_stat, shots_sys=mc_sys, shots_noDD=mc_k0),
               sigma_dd={str(k): dict(stat=v[0], stat_sys=v[1]) for k, v in sig_th.items()},
               sigma_noDD={str(k): v[0] for k, v in sig0.items()},
               time_s=time.time() - t00)
    jdump(out, HERE / "ng23_dd.json")
    log(f"written ng23_dd.json ({time.time() - t00:.0f} s)")
    return out


def tests():
    """Cheap guards before the expensive run: data loading, regression of moments, NG on ideal moments."""
    plan, core, truth = load_core()
    n0c = np.array([r["n0"] for r in core], float)
    sig_core = P.raw_sigma(core, B=1000, readout=True)
    tab = NG.moment_table(core, n0c, sig_core, True)
    ref = json.load(open(K1 / "ng.json"))
    st = next(s for s in ref["states"] if s["system"] == "23" and s["label"] == "psi_th045")
    d = max(abs(tab[("23", "psi_th045")]["x"][m] - v) for m, v in st["x"].items())
    print(f"  moments psi_th045 vs K1: {d:.1e}", "OK" if d < 1e-12 else "FAIL")
    new, tn = load_new_control()
    print(f"  new control: {len(new)} circuits, N = {tn['N']:.4f}")
    for th in (0, 45, 90):
        lam, mu, Nt = _fam_moms(th)
        print(f"  ideal theta={th}: NG6 {NG.ng(mu, 6):.6f} vs {Nt:.6f}")
    # planted error: a wrong moment must break the regression guard
    tab[("23", "psi_th045")]["x"]["mu3"] += 1e-6
    d = max(abs(tab[("23", "psi_th045")]["x"][m] - v) for m, v in st["x"].items())
    print(f"  planted error 1e-6 in mu3 detected: {d > 1e-12}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-B", type=int, default=1000)
    ap.add_argument("--mc", type=int, default=200, help="MC realisations per theta and scenario")
    ap.add_argument("--tests", action="store_true", help="cheap guards before the expensive run")
    a = ap.parse_args()
    if a.tests:
        tests()
    else:
        run(a.B, a.mc)
