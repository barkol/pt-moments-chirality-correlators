#!/usr/bin/env python
"""Comparison of the moment measurements without and with dynamical decoupling, analysed by IDENTICAL code:

  K0 = ibm_kingston without DD (job davcatil7guc73celmfg, data/hardware/davcatil7guc73celmfg/)
  K1 = ibm_kingston with staggered XY4 DD (job davrueql7guc73cfdvu0, data/hardware/davrueql7guc73cfdvu0/)

For every data set the CORE circuits (= the logical circuit set of the run without DD; extras removed) are passed
unchanged through the estimators (checkpoints of each estimator redirected to the data-set directory):
  moments_estimators.run_loo  f_k per moment (two-stage MLE, LOO in family), C3/C4, mean |dN| (family model),
                              Werner 'zmierzone' (measured) / 'loo_rodzina' (in-family LOO) / 'tomografia' (tomography)
                              crossings and false alarms
  pseudo_pure_mle.run_hw      pseudo-pure MLE (theta, eps) with LOO in-family calibration, chi2/dof, controls
  ng_variants.run_hw          NG 2x2 (NG4), 2x3 spectral / certified 95 % lower bounds (C_lo_2345, A_spec.lo95)
  control_test (K0, K3)       LOO criterion summary, ONE control evaluation, bootstrap (2x2 K0, 2x3 K0 and K3)
Extras (K1 only): readout-corrected destructive-SWAP parity (roD circuits), raw/ideal ratios of all six 2x3 products
(state dependence), new control kalspl01_th075 with K0/K3 (references = core non-control states only).

  python code/hardware/compare_noDD_DD.py --synthetic -B 100   # end-to-end test on synthetic noisy counts (noise from the target)
  python code/hardware/compare_noDD_DD.py -B 1000              # measured data (the numbers of the paper)
Outputs: data/processed/comparison_noDD_DD/{K0,K1}/{loo,ng,control,additions,summary}.json, COMPARISON.md, comparison.json
(synthetic test: data/processed/comparison_synthetic_test/); with REPRO_OUTPUT=<dir> below <dir>/processed/.
Bootstraps resume from their checkpoints; with B = 1000 and the archived checkpoints the run reproduces the archived
files exactly. Keys of the output JSON keep short Polish labels of the archived files (e.g. 'zbior' = data set,
'opis' = description, 'kontrola' = control state, 'dolna95_23' = 95 % lower bounds for 2x3, 'dodatki' = extras).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import collections  # noqa: E402
import datetime as dt  # noqa: E402
import glob  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))                # code/

import moments_estimators as P  # noqa: E402
import pseudo_pure_mle as PPS  # noqa: E402
import ng_variants as NG  # noqa: E402
import control_test as K  # noqa: E402
from repo_paths import data, out as _out  # noqa: E402

HW0 = data("hardware", "davcatil7guc73celmfg")
HW1 = data("hardware", "davrueql7guc73cfdvu0")
TARGET = HW1 / "backend_target_snapshot_20261002.pkl"
ZBIORY = {   # data sets
    "K0": dict(opis="ibm_kingston without DD", backend="ibm_kingston", plan=HW0 / "plan_ibm_kingston.json",
               qpy=HW0 / "transpiled_circuits_plan_ibm_kingston.qpy", wyniki=HW0, target=TARGET),
    "K1": dict(opis="ibm_kingston with DD (XY4)", backend="ibm_kingston", plan=HW1 / "plan_DD.json",
               qpy=HW1 / "transpiled_circuits_plan_DD.qpy", wyniki=HW1, target=TARGET),
}
KONTROLA_METODY = ["K0", "K3"]
CTRL_OLD, CTRL_NEW = "kalspl_th075", "kalspl01_th075"


def log(*a):
    print(*a, flush=True)


def jdump(obj, path):
    path = Path(path)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)


def _redirect(workdir):
    """Checkpoints/outputs of the imported estimators go to the data-set directory."""
    for mod in (P, PPS, NG, K):
        mod.WORKDIR = workdir
    K.OUT_LOO = workdir / "_unused_control_loo.json"
    K.OUT_WYBOR = workdir / "_unused_control_selection_rule.json"
    K.OUT_KONTROLA = workdir / "_unused_control_result.json"
    K.OUT_BOOT = workdir / "_unused_control_bootstrap.json"


# ============================================================================ data
def is_core(m):
    return m.get("blok", "rdzen") == "rdzen" and m.get("kind") != "roD"


def result_files(wdir, plan_hash):
    out = []
    for fn in sorted(glob.glob(str(Path(wdir) / "*.json"))):
        d = json.load(open(fn))
        if d.get("plan_hash") == plan_hash and "circuits" in d and "job_id" in d:
            out.append(d)
    return out


def prepare(z, mode, workdir, allow_incomplete=False):
    """Writes workdir/plan_core.json + workdir/results_core/ (core circuits only, same plan_hash) and returns
    (full plan, full result dicts)."""
    plan = json.load(open(z["plan"]))
    wdir = z["wyniki"] if mode == "dane" else workdir / "synthetic_counts"
    res = result_files(wdir, plan["plan_hash"])
    if not res:
        return None, None
    names = [c["name"] for d in res for c in d["circuits"]]
    if len(set(names)) != len(names):
        raise SystemExit(f"ERROR: repeated circuits in {wdir}")
    expected = {m["name"] for m in plan["circuits"]}
    missing = sorted(expected - set(names))
    if missing and not allow_incomplete:
        raise SystemExit(f"ERROR: {len(missing)} circuits without results (e.g. {missing[:4]}); --allow-incomplete if intended")
    core_names = {m["name"] for m in plan["circuits"] if is_core(m)}
    cp = dict(plan, circuits=[m for m in plan["circuits"] if m["name"] in core_names])
    jdump(cp, workdir / "plan_core.json")
    wr = workdir / "results_core"
    wr.mkdir(exist_ok=True)
    for f in glob.glob(str(wr / "*.json")):
        os.remove(f)
    for d in res:
        jdump(dict(d, circuits=[c for c in d["circuits"] if c["name"] in core_names]), wr / f"{d['job_id']}.json")
    for f in glob.glob(str(Path(wdir) / "calibration_*.json")):
        jdump(json.load(open(f)), wr / Path(f).name)
    return plan, res


# ============================================================================ estimators (existing code, unchanged)
def run_core(workdir, B, readout=True):
    a = argparse.Namespace(plan=str(workdir / "plan_core.json"), wyniki=str(workdir / "results_core"), B=B,
                           bez_odczytu=not readout, md_dopisz=None, out=str(workdir / "loo.json"))
    plan, recs, tomo, truth, jobs = P.load_plan_results(a.plan, a.wyniki)
    expected = {c["name"] for c in plan["circuits"]}
    got = {r["name"] for r in recs} | {t["name"] for t in tomo}
    missing = sorted(expected - got)
    t0 = time.time()
    if not (workdir / "loo.json").exists() or json.load(open(workdir / "loo.json")).get("B") != B:
        if (workdir / "loo.json").exists():
            os.remove(workdir / "loo.json")
        P.run_loo(a, plan, recs, tomo, truth, jobs, missing)
    lj = json.load(open(workdir / "loo.json"))
    if "pseudoczysty" not in lj or lj["pseudoczysty"].get("B") != B:
        PPS.run_hw(a, plan, recs, truth, jobs, missing)
    log(f"  [{workdir.name}] loo + pseudo-pure: {time.time() - t0:.0f} s")
    t0 = time.time()
    a_ng = argparse.Namespace(**{**vars(a), "out": str(workdir / "ng.json")})
    if not (workdir / "ng.json").exists() or json.load(open(workdir / "ng.json")).get("B") != B:
        NG.run_hw(a_ng, plan, recs, truth, jobs, missing)
    log(f"  [{workdir.name}] ng_variants: {time.time() - t0:.0f} s")
    t0 = time.time()
    kp = workdir / "control.json"
    if not kp.exists() or json.load(open(kp)).get("B") != B:
        jdump(run_kontrola(plan, recs, truth, B, readout, workdir), kp)
    log(f"  [{workdir.name}] control K0/K3: {time.time() - t0:.0f} s")
    return plan, recs, truth


def feats_of(plan):
    """control_test.build needs per-circuit features; K0/K3 do not use them (only K4/K5 do): n2q from the plan, others 0."""
    return {m["name"]: dict(n2q=float(m.get("n2q", 0)), esp_log=0.0, idle_T2=0.0) for m in plan["circuits"]}


def run_kontrola(plan, recs, truth, B, readout, workdir, control_label=CTRL_OLD, refs_filter=None):
    """control_test.py procedure for K0 and K3: LOO criterion over non-control states, ONE control evaluation,
    shot bootstrap (2x2 K0, 2x3 K0, 2x3 K3). raw sigma with B = 1000 as in control_test.py."""
    feats = feats_of(plan)
    keep = [r for r in recs if (refs_filter is None or refs_filter(r))]
    nonctl = [r for r in keep if r["role"] != "kal_spl"]
    with_ctl = [r for r in keep if r["role"] != "kal_spl" or r["label"] == control_label]
    out = dict(B=B, control=control_label, methods=KONTROLA_METODY)
    n0 = np.array([r["n0"] for r in nonctl], float)
    sig = P.raw_sigma(nonctl, B=1000, readout=readout)
    S = K.build(nonctl, truth, feats)
    systems_ref = [s_ for s_ in ("22", "23") if S[s_]]
    if systems_ref == ["22", "23"]:          # control_test.loo_all always loops over both systems
        out["loo"] = {k: v["summary"] for k, v in
                      K.loo_all(S, P.ancilla_z(nonctl, n0, readout), sig, methods=KONTROLA_METODY).items()}
    else:
        out["loo"] = {}                       # new-control evaluation (2x3 only): LOO criterion already in the core run
    n0c = np.array([r["n0"] for r in with_ctl], float)
    sigc = P.raw_sigma(with_ctl, B=1000, readout=readout)
    zc = P.ancilla_z(with_ctl, n0c, readout)
    Sc = K.build(with_ctl, truth, feats)
    systems = [s_ for s_ in ("22", "23") if any(st["kind"] == "control" for st in Sc[s_].values())]
    ce = {}
    for s_ in systems:                        # = control_test.control_eval, one system at a time
        labs = [l for l, st in Sc[s_].items() if st["kind"] != "control"]
        c = [l for l, st in Sc[s_].items() if st["kind"] == "control"]
        if len(c) != 1:
            raise SystemExit(f"ERROR: {s_}: {len(c)} control states")
        c = c[0]
        tr = Sc[s_][c]["truth"]
        for meth in KONTROLA_METODY:
            cal = K.Calib(Sc, s_, meth, labs, zc, sigc)
            x, s = cal.moments(c, zc, sigc)
            o = K.ppfit(s_, x, s, fine=True)
            ce[f"{s_}|{meth}"] = dict(label=c, N_true=float(tr["N"]), N=o["N_mixed"], ci68=o["N_mixed_ci68_profile"],
                                      ci95=o["N_mixed_ci95_profile"], chi2=o["chi2"], dof=o["dof"], theta=o["theta_deg"],
                                      eps=o["eps"], delta=dict(cal.delta), x=x, s=s,
                                      covered95=bool(o["N_mixed_ci95_profile"][0] - 1e-9 <= tr["N"] <= o["N_mixed_ci95_profile"][1] + 1e-9))
    out["kontrola"] = ce
    if B > 0 and systems:
        meths = [m for m in (("22", "K0"), ("23", "K0"), ("23", "K3")) if m[0] in systems]
        reps = _kontrola_bootstrap(with_ctl, truth, feats, n0c, sigc, meths, B, workdir / f"control_boot_ckpt_{control_label.replace('kalspl', 'calsplit')}")
        st = {}
        for key in reps[0]:
            arr = {q: np.array([r[key][q] for r in reps]) for q in reps[0][key]}
            st[key] = {q: dict(sd=float(v.std()), ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])
                       for q, v in arr.items()}
        out["bootstrap"] = st
    return out


def _kontrola_bootstrap(recs, truth, feats, n0, sig, meths, B, ckdir, seed=20261003, chunk=25):
    """control_test.bootstrap with its checkpoint directory chosen here (same replica recipe, same seed)."""
    ckdir.mkdir(exist_ok=True)
    n = np.array([r["n"] for r in recs], float)
    meta = dict(B=B, seed=seed, chunk=chunk, meths=[list(m) for m in meths], n_recs=len(recs), sum_n0=float(n0.sum()))
    mp = ckdir / "meta.json"
    if mp.exists() and json.load(open(mp)) != meta:
        raise SystemExit(f"ERROR: {ckdir} belongs to a different run; remove it manually")
    json.dump(meta, open(mp, "w"))
    K._BOOT_CTX.update(truth=truth, feats=feats)
    jobs = [(recs, n0, n, sig, list(range(c0, min(B, c0 + chunk))), seed, ckdir / f"part_{c0:05d}.pkl", meths)
            for c0 in range(0, B, chunk) if not (ckdir / f"part_{c0:05d}.pkl").exists()]
    if jobs:
        import multiprocessing as mpc
        with mpc.get_context("fork").Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
            list(pool.imap_unordered(K._boot_chunk, jobs))
    rows = {}
    for c0 in range(0, B, chunk):
        rows.update(pickle.load(open(ckdir / f"part_{c0:05d}.pkl", "rb")))
    if sorted(rows) != list(range(B)):
        raise SystemExit("ERROR: incomplete bootstrap of the control state")
    return [rows[r] for r in range(B)]


# ============================================================================ extras
def all_records(plan, res):
    """Records of every circuit (core + extras), moments_estimators format; D2/roD keep full count vectors."""
    by = {m["name"]: m for m in plan["circuits"]}
    recs = []
    for d in res:
        for c in d["circuits"]:
            m = by[c["name"]]
            if m["kind"] == "mux":
                continue
            cnt = c["counts"]
            n = sum(cnt.values())
            n0 = P.d2_parity_n0(cnt) if m["kind"] == "D2" else (cnt.get("0", 0) if m["kind"] == "anc" else 0)
            recs.append(dict(name=m["name"], system=m["system"], moment=m["moment"], label=m["label"],
                             role=m["role"] if m["kind"] != "roD" else "roD", theta_deg=m.get("theta_deg"), n0=n0, n=n,
                             q_meas=m.get("q_meas"), theory=m.get("z_ideal", m.get("theory")), kind=m["kind"],
                             blok=m.get("blok", "rdzen"), counts=cnt, meas_map=m.get("meas_map"), d2_users=m.get("d2_users")))
    return recs


def d2_corrected(recs):
    """Per-clbit assignment matrices from roD_all0/1 of the D2 circuit's measured map, tensor-product inverse
    (same algebra as analyse_dd_ab_test.py d2_corrected). Returns name -> (raw parity, corrected)."""
    out = {}
    rod = {}
    for r in recs:
        if r["kind"] == "roD":
            rod.setdefault(r["label"], {})[r["moment"]] = r
    for lab, d in rod.items():
        nb = len(d["roD0"]["meas_map"])
        e0, e1 = [], []
        for c in range(nb):
            n0_, n1_ = sum(d["roD0"]["counts"].values()), sum(d["roD1"]["counts"].values())
            e0.append(sum(v for k, v in d["roD0"]["counts"].items() if k.replace(" ", "")[-1 - c] == "1") / n0_)
            e1.append(sum(v for k, v in d["roD1"]["counts"].items() if k.replace(" ", "")[-1 - c] == "0") / n1_)
        Minv = None
        for c in range(nb):
            Mi = np.linalg.inv(np.array([[1 - e0[c], e1[c]], [e0[c], 1 - e1[c]]]))
            Minv = Mi if Minv is None else np.kron(Mi, Minv)
        idx = np.arange(2 ** nb)
        par = np.ones(2 ** nb)
        for x in idx:
            for i in range(nb // 2):
                if (x >> i) & 1 and (x >> (nb // 2 + i)) & 1:
                    par[x] = -par[x]
        w = Minv.T @ par
        for u in d["roD0"]["d2_users"]:
            r = next((q for q in recs if q["name"] == u), None)
            if r is None:
                continue
            v = np.zeros(2 ** nb)
            for k, c in r["counts"].items():
                v[int(k.replace(" ", ""), 2)] += c
            out[u] = dict(raw=float(v @ par / v.sum()), corrected=float(v @ w / v.sum()), theory=r["theory"],
                          e0=e0, e1=e1, map=lab)
    return out


def run_extras(plan, res, truth, B, workdir, readout=True):
    recs = all_records(plan, res)
    out = {}
    d2 = d2_corrected(recs)
    out["d2_korekta"] = d2
    for s_ in ("22", "23"):
        v = [x["corrected"] - x["raw"] for nm, x in d2.items() if nm.startswith(s_ + "_")]
        if v:
            out[f"d2_korekta_srednia_{s_}"] = float(np.mean(v))
    n0 = np.array([r["n0"] for r in recs], float)
    z = P.ancilla_z(recs, n0, readout)
    ratios = collections.defaultdict(dict)
    for i, r in enumerate(recs):
        if r["system"] == "23" and r["kind"] == "anc" and r["role"] in ("kal", "kal_spl", "test") and r["theory"]:
            grp = "rodzina" if P._is_family(r) else r["label"]
            ratios[r["moment"]].setdefault(grp, []).append(float(z[i] / r["theory"]))
        if r["system"] == "23" and r["kind"] == "D2" and r["name"] in d2:
            grp = "rodzina" if P._is_family(r) else r["label"]
            ratios["D2_korekta"].setdefault(grp, []).append(d2[r["name"]]["corrected"] / r["theory"])
    rr = {}
    for mom, d in ratios.items():
        rr[mom] = {g: float(np.mean(v)) for g, v in d.items()}
        prods = [rr[mom][g] for g in rr[mom] if g.startswith("kal_")]
        if prods:
            rr[mom]["_rozrzut_iloczynow_sd"] = float(np.std(prods, ddof=1)) if len(prods) > 1 else 0.0
            rr[mom]["_luka_iloczyny_minus_rodzina"] = float(np.mean(prods) - rr[mom].get("rodzina", np.nan))
    out["stosunki_23"] = rr
    if any(r["label"] == CTRL_NEW for r in recs):
        core_or_new = lambda r: r["blok"] == "rdzen" or r["label"] == CTRL_NEW
        rk = [r for r in recs if r["kind"] in ("anc", "D2") or r["role"] == "ro"]
        rk = [dict(r) for r in rk]
        truth_all = dict(truth)
        for m in plan["circuits"]:
            if m["label"] == CTRL_NEW and m.get("truth"):
                truth_all[("23", CTRL_NEW)] = m["truth"]
        sys23 = lambda r: core_or_new(r) and (r["system"] != "22")
        out["kontrola_nowa"] = run_kontrola(plan, rk, truth_all, B, readout, workdir, control_label=CTRL_NEW, refs_filter=sys23)
    return out


# ============================================================================ summary + table
def summarize(name, z, plan, workdir):
    lo = json.load(open(workdir / "loo.json"))
    ng = json.load(open(workdir / "ng.json"))
    ko = json.load(open(workdir / "control.json"))
    ex = json.load(open(workdir / "additions.json")) if (workdir / "additions.json").exists() else None
    cal = lo["calibration"]["loo_mle"]
    S = dict(zbior=name, opis=z["opis"], backend=plan["backend"], plan_hash=plan["plan_hash"][:16], jobs=list(lo["jobs"]),
             hardware=lo.get("hardware"), dd=bool(plan.get("dd")))
    S["f_k"] = cal["f"]["f_all"]
    S["f_k_err"] = cal["f"].get("f_all_err", {})
    S["mean_abs_dN_rodzina"] = {k: v for k, v in cal["mean_abs_error"].items() if k.endswith("N_fam")}
    S["mean_abs_dN_NG"] = {k: v for k, v in cal["mean_abs_error"].items() if k.endswith("N_NG")}
    ps = lo["pseudoczysty"]["summary"]
    S["pseudoczysty"] = {s_: dict(mean_abs_dN=ps[f"loo|{s_}|N_mixed|mean_abs_dN"], chi2_dof=ps[f"loo|{s_}|mean_chi2_per_dof"],
                                  cover68=ps[f"loo|{s_}|N_mixed|cover68_profile"]) for s_ in ("22", "23")}
    for st in lo["pseudoczysty"]["states"]:
        if st["calibration"] == "loo" and st["label"] in (CTRL_OLD, CTRL_NEW):
            S.setdefault("kontrola_pseudoczysty", {})[f"{st['system']}_{st['label']}"] = dict(
                N=st["fit"]["N_mixed"], sd=st["boot"]["N_mixed"]["sd"], chi2=st["fit"]["chi2"], dof=st["fit"]["dof"],
                N_true=(st.get("truth") or {}).get("N"))
    S["ng"] = {k: v for k, v in ng["summary"].items() if k in ("22|NG4.N|mean_abs_dN", "23|NG6.N|mean_abs_dN",
                                                                  "22|A_spec.N|mean_abs_dN", "23|A_spec.N|mean_abs_dN",
                                                                  "23|C_lo_2345.lo|valid_lower", "23|A_spec.lo95|valid_lower")}
    S["dolna95_23"] = {}
    for st in ng["states"]:
        if st["system"] == "23" and (st["theta_deg"] is not None or st["label"] in (CTRL_OLD,)):
            S["dolna95_23"][st["label"]] = dict(C_lo_2345=st["est"]["C_lo_2345.lo"]["value"],
                                                A_spec_lo95=st["est"]["A_spec.lo95"]["value"],
                                                N_true=(st.get("truth") or {}).get("N"))
    S["kontrola_K"] = {k: dict(chi2_dof=v["chi2_per_dof"], cover95=f"{v['cover95']}/{v['n_states']}", mean_abs_dN=v["mean_abs_dN"],
                               przechodzi=v["pass"]) for k, v in ko["loo"].items()}
    S["kontrola_stary"] = {k: dict(N=v["N"], ci95=v["ci95"], chi2=f"{v['chi2']:.1f}/{v['dof']}", pokryte95=v["covered95"])
                           for k, v in ko["kontrola"].items()}
    states = {(s_["system"], s_["label"]): s_ for s_ in cal["states"]}
    c34 = {}
    for (s_, lab), st in states.items():
        t = st.get("truth") or {}
        if st["role"] == "test" and "C3" in st and "C3" in t:
            c34.setdefault(s_, []).append((abs(st["C3"] - t["C3"]), abs(st["C4"] - t["C4"])))
    S["C3C4_sredni_blad"] = {s_: dict(C3=float(np.mean([a for a, _ in v])), C4=float(np.mean([b for _, b in v]))) for s_, v in c34.items()}
    S["werner"] = {m: {q: lo["werner"][m]["summary"].get(q) for q in ("p_cross_C3", "p_cross_C3_err", "p_cross_C4", "p_cross_C4_err",
                                                                       "false_alarm_C3", "P_false_alarm_C3")}
                   for m in ("zmierzone", "loo_rodzina", "tomografia")}
    S["regula_momentow"] = lo["rule"]["choice"]
    core = [m for m in plan["circuits"] if is_core(m) and m["kind"] != "mux" and m["role"] != "ro"]
    g2 = collections.OrderedDict()
    for m in core:
        g = g2.setdefault(f"{m['system']}_{m['moment']}", [0, 0, 0])
        g[0] += 1; g[1] += m["n2q"]; g[2] += m["d2q"]
    S["n2q_rdzen"] = sum(v[1] for v in g2.values())
    S["d2q_rdzen"] = sum(v[2] for v in g2.values())
    S["n2q_grupy"] = {k: v[1] / v[0] for k, v in g2.items()}
    S["target_medians_plan"] = plan.get("target_medians")
    if ex:
        S["dodatki"] = dict(d2_korekta_srednia={k: v for k, v in ex.items() if k.startswith("d2_korekta_srednia")},
                            stosunki_23=ex["stosunki_23"],
                            kontrola_nowa=ex.get("kontrola_nowa", {}).get("kontrola"))
    return S


def fmt(v, n=3):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{n}f}"
    return str(v)


def table_md(SS, mode):
    names = [s["zbior"] for s in SS]
    col = lambda f: [f(s) for s in SS]
    L = [f"# Comparison {' / '.join(names)} ({'measured data' if mode == 'dane' else 'synthetic test'})", "",
         "The same estimator code (code/hardware: moments_estimators, pseudo_pure_mle, ng_variants, control_test), the same "
         "logical circuits (core circuit set of the run without DD); extras separately.", "",
         "| quantity | " + " | ".join(f"{s['zbior']}: {s['opis']}" for s in SS) + " |", "|---|" + "---|" * len(SS)]

    def row(lab, vals):
        L.append(f"| {lab} | " + " | ".join(vals) + " |")
    row("jobs", col(lambda s: ", ".join(s["jobs"])))
    row("QPU s (metrics)", col(lambda s: fmt((s["hardware"] or {}).get("usage_seconds"))))
    row("calibration snapshot", col(lambda s: fmt((s["hardware"] or {}).get("snapshot"))))
    for q, lab in (("cz_error_median", "median CZ error (used pairs, snapshot at submission)"), ("readout_error_median", "median readout error"),
                   ("T1_median_us", "median T1 µs"), ("T2_median_us", "median T2 µs")):
        row(lab, col(lambda s: fmt((s["hardware"] or {}).get(q), 4)))
    row("median CZ error from the target (plan)", col(lambda s: fmt((s["target_medians_plan"] or {}).get("cz_error_median"), 5)))
    row("two-qubit gates of the core (sum n2q / d2q)", col(lambda s: f"{s['n2q_rdzen']} / {s['d2q_rdzen']}"))
    for k in SS[0]["f_k"]:
        row(f"f_k {k}", col(lambda s: f"{fmt(s['f_k'].get(k))} ± {fmt(s['f_k_err'].get(k))}"))
    row("moment rule (ε < 0.25)", col(lambda s: f"2×2 {s['regula_momentow']['22']}, 2×3 {s['regula_momentow']['23']}"))
    for s_ in ("22", "23"):
        row(f"mean abs(ΔN) {s_} family (MLE, f LOO)", col(lambda s: fmt(s["mean_abs_dN_rodzina"].get(f"{s_}_N_fam"))))
        row(f"mean abs(ΔN) {s_} pseudo-pure LOO", col(lambda s: fmt(s["pseudoczysty"][s_]["mean_abs_dN"])))
        row(f"χ²/dof {s_} pseudo-pure LOO", col(lambda s: fmt(s["pseudoczysty"][s_]["chi2_dof"], 2)))
        row(f"mean abs(ΔN) {s_} NG model-free", col(lambda s: fmt(s["mean_abs_dN_NG"].get(f"{s_}_N_NG"))))
        row(f"mean abs(C3 − C3 theory), abs(C4 − C4 theory) {s_}", col(lambda s: f"{fmt(s['C3C4_sredni_blad'].get(s_, {}).get('C3'))}, "
                                                                     f"{fmt(s['C3C4_sredni_blad'].get(s_, {}).get('C4'))}"))
        for meth in KONTROLA_METODY:
            row(f"control_test.py {meth} {s_}: χ²/dof LOO, coverage 95 %, abs(ΔN), A–D",
                col(lambda s: (lambda v: f"{v['chi2_dof']:.2f}, {v['cover95']}, {v['mean_abs_dN']:.3f}, {'YES' if v['przechodzi'] else 'no'}")(
                    s["kontrola_K"][f"{s_}|{meth}"]) if f"{s_}|{meth}" in s["kontrola_K"] else "–"))
    for k in ("22|K0", "23|K0", "23|K3"):
        row(f"control kalspl_th075 {k}: N [95 %], χ², covered (true 0.483)",
            col(lambda s: (lambda v: f"{v['N']:.3f} [{v['ci95'][0]:.3f}; {v['ci95'][1]:.3f}], {v['chi2']}, {'YES' if v['pokryte95'] else 'no'}")(
                s["kontrola_stary"][k]) if k in s["kontrola_stary"] else "–"))
    for k in ("23|K0", "23|K3"):
        row(f"NEW control kalspl01_th075 {k} (extra)",
            col(lambda s: (lambda v: f"{v['N']:.3f} [{v['ci95'][0]:.3f}; {v['ci95'][1]:.3f}], χ² {v['chi2']:.1f}/{v['dof']}, "
                                     f"{'YES' if v['covered95'] else 'no'}")((s.get("dodatki") or {}).get("kontrola_nowa", {}).get(k))
                if (s.get("dodatki") or {}).get("kontrola_nowa", {}) and k in s["dodatki"]["kontrola_nowa"] else "–"))
    labs = sorted({l for s in SS for l in s["dolna95_23"]})
    for l in labs:
        row(f"2×3 95 % lower bound on N: {l} (C_lo_2345 / A_spec.lo95; true)",
            col(lambda s: (lambda v: f"{v['C_lo_2345']:.3f} / {v['A_spec_lo95']:.3f}; {fmt(v['N_true'])}")(s["dolna95_23"][l])
                if l in s["dolna95_23"] else "–"))
    row("2×3 valid lower bounds (C_lo_2345)", col(lambda s: f"{s['ng'].get('23|C_lo_2345.lo|valid_lower')}/6"))
    row("2×2 NG4 mean abs(ΔN)", col(lambda s: fmt(s["ng"].get("22|NG4.N|mean_abs_dN"))))
    for m in ("zmierzone", "loo_rodzina", "tomografia"):
        row(f"Werner [{m}]: p(abs C3 = 1/36), p(abs C4 = 1/27); false alarm C3 (P)",
            col(lambda s: (lambda w: f"{fmt(w['p_cross_C3'])} ± {fmt(w['p_cross_C3_err'])}, {fmt(w['p_cross_C4'])} ± "
                                     f"{fmt(w['p_cross_C4_err'])}; {w['false_alarm_C3']} ({fmt(w['P_false_alarm_C3'], 2)})")(s["werner"][m])))
    row("D2: mean data-qubit readout correction 2×2 / 2×3 (extra)",
        col(lambda s: ", ".join(f"{v:+.4f}" for v in (s.get("dodatki") or {}).get("d2_korekta_srednia", {}).values()) or "–"))
    for mom in ("mu3", "mu4", "D2_korekta"):
        row(f"2×3 {mom}: raw/ideal family; products (6); spread",
            col(lambda s: (lambda d: f"{fmt(d.get('rodzina'))}; " + ", ".join(f"{g[4:]} {v:.3f}" for g, v in sorted(d.items()) if g.startswith("kal_"))
                           + f"; sd {fmt(d.get('_rozrzut_iloczynow_sd'))}")(s["dodatki"]["stosunki_23"].get(mom, {}))
                if s.get("dodatki") else "–"))
    L += ["", "Mean two-qubit gates per core circuit (group):", "", "| group | " + " | ".join(names) + " |", "|---|" + "---|" * len(SS)]
    for g in SS[0]["n2q_grupy"]:
        L.append(f"| {g} | " + " | ".join(fmt(s["n2q_grupy"].get(g), 1) for s in SS) + " |")
    return "\n".join(L) + "\n"


# ============================================================================ synthetic noisy counts
def synth_counts(z, plan, workdir, seed):
    """Noise from the backend target of the dataset: global depolarising factor F = prod(1 - e_gate) over every
    non-virtual gate of the ISA circuit (incl. DD pulses in the DD plan; tile-local for tomography), then independent bit
    flips with the target readout error of each measured qubit. No state-dependent error is planted: the pipeline
    must recover f_k ~ F and N. Writes workdir/synthetic_counts/SYM_<data set>.json + a calibration snapshot from the target."""
    import dd_ab_test as DD
    import build_plan_noDD as Z
    from qiskit import qpy
    import werner_circuits as W  # noqa: F401
    t = pickle.load(open(z["target"], "rb"))
    circs = qpy.load(open(z["qpy"], "rb"))
    if len(circs) != len(plan["circuits"]):
        raise SystemExit("ERROR: plan/qpy")
    rng = np.random.default_rng(seed)

    def err(name, qs):
        if name in ("rz", "delay", "barrier", "measure"):
            return 0.0
        pr = t[name].get(tuple(qs)) if name in t.operation_names else None
        return float(pr.error) if pr is not None and pr.error is not None else 0.0

    def esp(c, only=None):
        F = 1.0
        for ins in c.data:
            qs = [c.find_bit(q).index for q in ins.qubits]
            if only is not None and not set(qs) <= only:
                continue
            F *= 1 - err(ins.operation.name, qs)
        return F

    def ro_e(q):
        pr = t["measure"].get((q,))
        return float(pr.error) if pr is not None and pr.error is not None else 0.0

    def flip_vec(p, qs):                      # p over clbits (bit c = clbit c), independent symmetric flips
        nb = len(qs)
        p = p.reshape([2] * nb)               # axis j <-> bit (nb-1-j)
        for c, q in enumerate(qs):
            e = ro_e(q)
            M = np.array([[1 - e, e], [e, 1 - e]])
            ax = nb - 1 - c
            p = np.moveaxis(np.tensordot(M, np.moveaxis(p, ax, 0), axes=1), 0, ax)
        return p.reshape(-1)

    def sample_vec(p, n, nb):
        p = np.clip(p, 0, None); p = p / p.sum()
        k = rng.multinomial(n, p)
        return {format(i, f"0{nb}b"): int(c) for i, c in enumerate(k) if c}

    out, Fs = [], {}
    n = plan.get("shots", 7500) if isinstance(plan.get("shots"), int) else 7500
    for m, c in zip(plan["circuits"], circs):
        if m["kind"] == "mux":
            cols = []
            for tm, sub in zip(m["tiles"], Z.tile_subcircuits(c, m["tiles"])):
                u, v = tm["phys"]
                p = Z.exact_probs(sub)
                F = esp(c, {u, v})
                p = F * p + (1 - F) / 4
                p = flip_vec(p, [u, v])
                cols.append(rng.choice(4, size=n, p=np.clip(p, 0, None) / np.clip(p, 0, None).sum()))
            cnt = collections.Counter()
            arr = np.stack(cols, axis=1)
            for s in range(n):
                cnt["".join(f"{(arr[s, j] >> 1) & 1}{arr[s, j] & 1}" for j in reversed(range(arr.shape[1])))] += 1
            out.append(dict(name=m["name"], counts=dict(cnt)))
            continue
        mm = {int(k): v for k, v in (m.get("meas_map") or {}).items()}
        if m["role"] == "ro" or m["kind"] == "roD" or m["kind"] == "D2":
            qs = [mm[k] for k in sorted(mm)] if mm else [m["q_meas"]]
            if m["role"] == "ro":
                qs = [m["q_meas"]]
                p = np.array([1.0, 0.0]) if m["moment"] == "ro0" else np.array([0.0, 1.0])
            elif m["kind"] == "roD":
                p = np.zeros(2 ** len(qs)); p[0 if m["moment"] == "roD0" else -1] = 1.0
            else:
                p = DD.exact_probs(c)
                F = esp(c); Fs[m["name"]] = F
                p = F * p + (1 - F) / len(p)
            p = flip_vec(p, qs)
            out.append(dict(name=m["name"], counts=sample_vec(p, n, len(qs))))
            continue
        F = esp(c); Fs[m["name"]] = F
        p0 = (1 + F * m["z_ideal"]) / 2
        e = ro_e(m["q_meas"])
        p0 = p0 * (1 - e) + (1 - p0) * e
        n0 = int(rng.binomial(n, min(max(p0, 0.0), 1.0)))
        out.append(dict(name=m["name"], counts={"0": n0, "1": n - n0}))
    wd = workdir / "synthetic_counts"
    wd.mkdir(parents=True, exist_ok=True)
    jdump(dict(job_id=f"SYM_{z['nazwa']}", backend=plan["backend"], plan_hash=plan["plan_hash"], synthetic=True,
               created=dt.datetime.now().isoformat(), usage_seconds=None, circuits=out, esp=Fs), wd / f"SYM_{z['nazwa']}.json")
    used = sorted({q for c in circs for ins in c.data if ins.operation.name not in ("barrier", "delay")
                   for q in (c.find_bit(x).index for x in ins.qubits)})
    qp = {}
    for q in used:
        prop = t.qubit_properties[q] if t.qubit_properties else None
        qp[q] = dict(T1=(prop.t1 * 1e6 if prop is not None and prop.t1 else None), T2=(prop.t2 * 1e6 if prop is not None and prop.t2 else None),
                     readout_error=ro_e(q))
    gates = [dict(gate="cz", qubits=list(k), params=dict(gate_error=v.error)) for k, v in t["cz"].items()
             if v is not None and v.error is not None and set(k) <= set(used)]
    jdump(dict(taken_utc=dt.datetime.now(dt.timezone.utc).isoformat(), last_update_date="target (sym)", qubits=qp, gates=gates),
          wd / f"calibration_{plan['backend']}_sym.json")
    return Fs


def check_sym(name, S, plan, Fs):
    """Fail loudly unless the synthetic truth is recovered (no state-dependent error planted)."""
    ok = True

    def chk(c, msg):
        nonlocal ok
        log(("  OK   " if c else "  FAIL ") + f"[{name}] " + msg)
        ok &= bool(c)
    fam = collections.defaultdict(list)
    for m in plan["circuits"]:
        if is_core(m) and m["system"] in ("22", "23") and m["role"] == "test" and m.get("theta_deg") is not None and m["name"] in Fs:
            fam[f"{m['system']}_{m['moment']}"].append(Fs[m["name"]])
    worst = max(abs(S["f_k"][k] - float(np.mean(v))) for k, v in fam.items() if k in S["f_k"])
    chk(worst < 0.02, f"f_k = mean F of the family (max |df| = {worst:.4f})")
    chk(S["pseudoczysty"]["22"]["mean_abs_dN"] < 0.02, f"pseudo-pure 2x2 mean |dN| {S['pseudoczysty']['22']['mean_abs_dN']:.3f} < 0.02")
    chk(S["pseudoczysty"]["23"]["mean_abs_dN"] < 0.04, f"pseudo-pure 2x3 mean |dN| {S['pseudoczysty']['23']['mean_abs_dN']:.3f} < 0.04")
    chk(S["mean_abs_dN_rodzina"]["22_N_fam"] < 0.02, f"family 2x2 mean |dN| {S['mean_abs_dN_rodzina']['22_N_fam']:.3f}")
    v = S["kontrola_stary"].get("22|K0")
    chk(v is not None and abs(v["N"] - 0.483) < 0.03, f"control 2x2 K0 N = {v['N']:.3f} (0.483)")
    lb = [v for k, v in S["dolna95_23"].items() if k.startswith("psi_")]
    nok = sum(v["C_lo_2345"] <= v["N_true"] + 1e-4 for v in lb)        # 1e-4 = grid step of the bound's bisection
    chk(nok == len(lb), f"2x3 lower bounds valid {nok}/{len(lb)} with grid tolerance 1e-4 "
                        f"(strict, tolerance 1e-9, from ng_variants: {S['ng'].get('23|C_lo_2345.lo|valid_lower')}/6; "
                        f"max excess {max(v['C_lo_2345'] - v['N_true'] for v in lb):+.1e})")
    w = S["werner"]["zmierzone"]
    chk(w["p_cross_C4"] is not None and abs(w["p_cross_C4"] - 0.367) < 0.08, f"Werner C4 crossing {w['p_cross_C4']} (theory ~0.367)")
    if S.get("dodatki"):
        d = S["dodatki"]["d2_korekta_srednia"]
        chk(all(v > 0 for v in d.values()), f"D2 readout correction raises the parity {d}")
        kn = S["dodatki"]["kontrola_nowa"] or {}
        if "23|K3" in kn:
            chk(abs(kn["23|K3"]["N"] - 0.483) < 0.04, f"new control 2x3 K3 N = {kn['23|K3']['N']:.3f} (0.483)")
        r = S["dodatki"]["stosunki_23"]["mu3"]
        chk(abs(r.get("kal_0_0", 0) - r.get("kal_0_1", 0)) < 0.05, "extra products within the range of the core products (mu3)")
    return ok


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", dest="sym", action="store_true", help="end-to-end test on synthetic counts (noise from the target)")
    ap.add_argument("--datasets", dest="zbiory", default="K0,K1", help="K0 (ibm_kingston without DD), K1 (ibm_kingston with DD)")
    ap.add_argument("-B", type=int, default=1000)
    ap.add_argument("--allow-incomplete", dest="pozwol_niekompletne", action="store_true")
    a = ap.parse_args()
    mode = "sym" if a.sym else "dane"
    base = _out("processed", "comparison_synthetic_test" if a.sym else "comparison_noDD_DD", is_dir=True)
    SS = []
    allok = True
    for name in a.zbiory.split(","):
        z = dict(ZBIORY[name], nazwa=name)
        if not Path(z["plan"]).exists():
            log(f"[{name}] no plan {z['plan']} - skipped")
            continue
        wd = base / name
        wd.mkdir(exist_ok=True)
        _redirect(wd)
        plan_full = json.load(open(z["plan"]))
        Fs = None
        if a.sym:
            if not (wd / "synthetic_counts" / f"SYM_{name}.json").exists() or \
                    json.load(open(wd / "synthetic_counts" / f"SYM_{name}.json")).get("plan_hash") != plan_full["plan_hash"]:
                log(f"[{name}] synthetic counts from the target {Path(z['target']).name} ...")
                synth_counts(z, plan_full, wd, seed={"K0": 1, "K1": 2}[name])
            Fs = json.load(open(wd / "synthetic_counts" / f"SYM_{name}.json"))["esp"]
        plan, res = prepare(z, mode, wd, a.pozwol_niekompletne)
        if plan is None:
            log(f"[{name}] no results in {z['wyniki']} - skipped")
            continue
        log(f"[{name}] {z['opis']}: plan {plan['plan_hash'][:12]}, {sum(len(d['circuits']) for d in res)} circuits with results")
        _, _, truth = run_core(wd, a.B)
        if any(m.get("blok") == "dodatek" for m in plan["circuits"]):
            ep = wd / "additions.json"
            if not ep.exists() or json.load(open(ep)).get("B") != a.B:
                ex = run_extras(plan, res, {(m["system"], m["label"]): m["truth"] for m in plan["circuits"] if m.get("truth")}, a.B, wd)
                ex["B"] = a.B
                jdump(ex, ep)
        S = summarize(name, z, plan, wd)
        jdump(S, wd / "summary.json")
        SS.append(S)
        if a.sym:
            allok &= check_sym(name, S, plan, Fs)
    if not SS:
        raise SystemExit("ERROR: no data set has results")
    md = table_md(SS, mode)
    (base / "COMPARISON.md").write_text(md)
    jdump(dict(created=dt.datetime.now(dt.timezone.utc).isoformat(), mode=mode, B=a.B, zbiory=SS), base / "comparison.json")
    log(f"written {base}/COMPARISON.md, comparison.json")
    if a.sym and not allok:
        raise SystemExit("ERROR: the synthetic test failed")
    if a.sym:
        log("SYNTHETIC TEST: ALL OK")


if __name__ == "__main__":
    main()
