#!/usr/bin/env python
"""Analysis of the DD A/B test job davona84oijs73e7ufdg (plan data/hardware/davona84oijs73e7ufdg/plan_dd_ab.json).
The statistics and the decision rule (verdict()) were fixed before the data were taken.

Per arm (A = no DD, B = staggered XY4):
  1. <Z> per circuit: ancilla with readout correction from the shared ro0/ro1 circuits (moments_estimators.ancilla_z),
     destructive D2 = parity. ratio = <Z>/ideal.
  2. Transfer statistics (gaps(), fixed design weights w = t^2 n, identical in both arms):
       R_fam,k   = weighted mean ratio over the six psi(theta) (2x3), k in D2, I3, mu3, I4, mu4, mu5
       R_prod,k  = weighted mean over the four 2x3 products (k = mu3, mu4); S_prod,k = weighted SD among them
       R_ctrl,k  = ratio of the routing-free control kalspl01_th075; R_ctrlold,k = control of the run without DD
                   (mu3, mu4; its CNOT needs routing)
       G_x,k = R_x,k - R_fam,k ; D_x,k = |G_B| - |G_A| (negative = DD shrinks the gap); DS = S_B - S_A
  3. D2 corrected for data-qubit readout (roD_all0 / roD_all1, tensor-product inverse; --no-d2-correction to compare).
  4. Pseudo-pure MLE (pseudo_pure_mle.fit), leave-one-out in-family f_k (moments_estimators.fit_f 'mle_gauss'),
     moments mu2 (= D2), I3, I4, mu3, mu4, mu5: N(rho_hat) for every psi(theta) (LOO) and for kalspl01_th075
     (f from all six); mean |N_hat - N| over the family, control error and chi2.
  5. Bootstrap B = 1000 (binomial per ancilla circuit, multinomial per D2 / roD circuit; everything recomputed),
     checkpointed in chunks (data/processed/dd_ab_test/boot_ckpt_<tag>/), resumable.

Usage (from the repository root):
  python code/hardware/analyse_dd_ab_test.py [-B 1000]                # measured counts of job davona84oijs73e7ufdg
  python code/hardware/analyse_dd_ab_test.py --synthetic null|effect  # end-to-end test on synthetic counts
                                                                      # (data/processed/dd_ab_test/synthetic/counts_*.json)
Output: data/processed/dd_ab_test/analysis_<tag>.json (or under $REPRO_OUTPUT), printed summary and verdict.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/
from repo_paths import data, inp, out  # noqa: E402
import moments_estimators as P  # noqa: E402
import pseudo_pure_mle as PP  # noqa: E402

JOB = "davona84oijs73e7ufdg"
PLAN = data("hardware", JOB, "plan_dd_ab.json")
COUNTS = data("hardware", JOB, f"counts_{JOB}.json")

FAM_MOM23 = ["D2", "I3", "mu3", "I4", "mu4", "mu5"]
MLE_MOM23 = ["mu2", "I3", "I4", "mu3", "mu4", "mu5"]
MLE_MOM22 = ["mu2", "I3", "I4", "mu3", "mu4"]
N_CTRL = math.sin(math.radians(75)) / 2
CTRL_NEW, CTRL_OLD = "kalspl01_th075", "kalspl_th075"
SIGMA_RULE = 3.0                       # significance threshold for D (|G| change)


def _is_fam(m):
    return m["system"] == "23" and m["role"] == "test" and m.get("theta_deg") is not None


# ============================================================================ transfer statistics
def gaps(C, z):
    """C: plan circuit meta (arms A/B only or all), z: <Z> array aligned with C. Pure function (also used by
    dd_ab_test.py for the dry-run precision Monte Carlo)."""
    acc, per = {}, {}
    for i, m in enumerate(C):
        if m["arm"] not in ("A", "B") or m["system"] != "23":
            continue
        if _is_fam(m):
            grp = "fam"
        elif m["role"] == "kal":
            grp = "prod"
        elif m["label"] == CTRL_NEW:
            grp = "ctrl"
        elif m["label"] == CTRL_OLD:
            grp = "ctrlold"
        else:
            continue
        t = m["theory"]
        w = t * t * m["shots"]
        a = acc.setdefault((m["arm"], grp, m["moment"]), [0.0, 0.0])
        a[0] += w * z[i] / t
        a[1] += w
        if grp == "prod":
            per.setdefault((m["arm"], m["moment"]), []).append((w, z[i] / t))
    R = {k: v[0] / v[1] for k, v in acc.items()}
    out = {}
    for (arm, grp, mom), v in R.items():
        out[f"R_{arm}_{grp}_{mom}"] = v
    for arm in ("A", "B"):
        for mom in FAM_MOM23:
            for grp in ("prod", "ctrl", "ctrlold"):
                if (arm, grp, mom) in R and (arm, "fam", mom) in R:
                    out[f"G_{arm}_{grp}_{mom}"] = R[(arm, grp, mom)] - R[(arm, "fam", mom)]
    for k in list(out):
        if k.startswith("G_A_"):
            kb = "G_B_" + k[4:]
            if kb in out:
                out["D_" + k[4:]] = abs(out[kb]) - abs(out[k])
                out["Dsigned_" + k[4:]] = out[kb] - out[k]
    for (arm, mom), v in per.items():                      # state dependence among products: weighted SD of ratios
        w = np.array([a for a, _ in v]); r = np.array([b for _, b in v])
        mu = np.sum(w * r) / np.sum(w)
        out[f"S_{arm}_prod_{mom}"] = float(np.sqrt(np.sum(w * (r - mu) ** 2) / np.sum(w)))
    for mom in ("mu3", "mu4"):
        if f"S_A_prod_{mom}" in out and f"S_B_prod_{mom}" in out:
            out[f"DS_prod_{mom}"] = out[f"S_B_prod_{mom}"] - out[f"S_A_prod_{mom}"]
    for mom in FAM_MOM23:                                   # overall DD gain on the family (f_B / f_A)
        if f"R_A_fam_{mom}" in out and f"R_B_fam_{mom}" in out:
            out[f"gain_fam_{mom}"] = out[f"R_B_fam_{mom}"] / out[f"R_A_fam_{mom}"]
    return out


# ============================================================================ records
def _vec(cnt, nb):
    v = np.zeros(2 ** nb)
    for k, c in cnt.items():
        v[int(k.replace(" ", ""), 2)] += c
    return v


def records(plan, res):
    by = {c["name"]: c["counts"] for c in res["circuits"]}
    if res.get("plan_hash") != plan["plan_hash"]:
        raise SystemExit("ERROR: counts belong to a different plan")
    recs = []
    for m in plan["circuits"]:
        if m["name"] not in by:
            raise SystemExit(f"ERROR: no counts for {m['name']}")
        cnt = by[m["name"]]
        n = sum(cnt.values())
        if n != m["shots"]:
            raise SystemExit(f"ERROR: {m['name']} {n} != {m['shots']} shots")
        vec = None
        if m["kind"] in ("D2", "roD"):
            nb = 6 if m["kind"] == "D2" else len(m["meas_map"])
            vec = _vec(cnt, nb)
        n0 = P.d2_parity_n0(cnt) if m["kind"] == "D2" else (cnt.get("0", 0) if m["kind"] == "anc" else 0)
        recs.append(dict(name=m["name"], system=m["system"] if m["arm"] != "R" else "ro", moment=m["moment"],
                         label=m["label"], role=m["role"] if m["kind"] != "roD" else "roD", theta_deg=m.get("theta_deg"),
                         n0=n0, n=n, q_meas=m.get("q_meas"), theory=m["theory"] if m["theory"] is not None else np.nan,
                         arm=m["arm"], kind=m["kind"], vec=vec))
    return recs


def _parity(nbits):
    half = nbits // 2
    s = np.ones(2 ** nbits)
    for x in range(2 ** nbits):
        for i in range(half):
            if (x >> i) & 1 and (x >> (half + i)) & 1:
                s[x] = -s[x]
    return s


def d2_corrected(recs, vecs):
    """Readout-corrected destructive-SWAP parity: per-clbit assignment matrices from roD_all0 / roD_all1 (clbit c reads
    the same qubit in every D2 circuit, checked in dd_ab_test.py), tensor-product inverse; corrected <parity> =
    (p_obs . (M^-1)^T s), linear in the observed distribution. vecs: index -> count vector (observed or resampled)."""
    i0 = next(i for i, r in enumerate(recs) if r["kind"] == "roD" and r["moment"] == "roD0")
    i1 = next(i for i, r in enumerate(recs) if r["kind"] == "roD" and r["moment"] == "roD1")
    nb = int(round(math.log2(len(vecs[i0]))))
    idx = np.arange(2 ** nb)
    Minv = None
    for c in range(nb):
        bit = (idx >> c) & 1
        e0 = float(np.sum(vecs[i0][bit == 1]) / np.sum(vecs[i0]))     # P(1|0)
        e1 = float(np.sum(vecs[i1][bit == 0]) / np.sum(vecs[i1]))     # P(0|1)
        Mc = np.array([[1 - e0, e1], [e0, 1 - e1]])
        Mi = np.linalg.inv(Mc)
        Minv = Mi if Minv is None else np.kron(Mi, Minv)              # bit c becomes the more significant factor
    w = Minv.T @ _parity(nb)
    return {i: float(vecs[i] @ w / np.sum(vecs[i])) for i, r in enumerate(recs) if r["kind"] == "D2"}


def estimate(recs, n0, sig, plan_C, d2c=None, fine=False):
    z = P.ancilla_z(recs, n0, True)
    for i, r in enumerate(recs):
        if r["kind"] in ("roD",):
            z[i] = np.nan
    if d2c:
        for i, v in d2c.items():
            z[i] = v
    t = np.array([r["theory"] for r in recs], float)
    out = dict(gaps=gaps(plan_C, z))
    out["ratio"] = {r["name"]: float(z[i] / t[i]) for i, r in enumerate(recs) if r["arm"] in ("A", "B")}
    fitf = lambda idx: P.fit_f(idx, z, t, sig, None, None, None, None, "mle_gauss")
    for arm in ("A", "B"):
        fam = {}
        for i, r in enumerate(recs):
            if r["arm"] == arm and r["system"] == "23" and r["role"] == "test" and r.get("theta_deg") is not None:
                fam.setdefault("mu2" if r["moment"] == "D2" else r["moment"], {})[r["label"]] = i
        states = {}
        for i, r in enumerate(recs):
            if r["arm"] != arm or r["system"] != "23" or r["role"] == "kal":
                continue
            mom = "mu2" if r["moment"] == "D2" else r["moment"]
            if mom not in MLE_MOM23:
                continue
            f = fitf([j for l2, j in fam[mom].items() if l2 != r["label"]])
            st = states.setdefault(r["label"], dict(x={}, s={}, f={}, theta_deg=r.get("theta_deg"), role=r["role"]))
            st["f"][mom] = float(f)
            st["x"][mom] = float(z[i] / f) if f > 1e-3 else 0.0
            st["s"][mom] = float(sig[i] / f) if f > 1e-3 else 1e3
        res = {}
        for lab, st in states.items():
            if set(st["x"]) != set(MLE_MOM23):
                continue                                   # CTRL_OLD has mu3, mu4 only: no MLE
            o = PP.fit("23", st["x"], st["s"], fine=fine)
            o["f"] = st["f"]
            o["N_true"] = float(math.sin(math.radians(st["theta_deg"])) / 2)
            res[lab] = o
        out[f"mle_{arm}"] = res
        out[f"mean_absdN_fam_{arm}"] = float(np.mean([abs(o["N_mixed"] - o["N_true"]) for k, o in res.items() if k.startswith("psi")]))
        out[f"dN_ctrl_{arm}"] = res[CTRL_NEW]["N_mixed"] - N_CTRL
        out[f"chi2_ctrl_{arm}"] = res[CTRL_NEW]["chi2"]
    out["D_absdN_ctrl"] = abs(out["dN_ctrl_B"]) - abs(out["dN_ctrl_A"])
    out["D_mean_absdN_fam"] = out["mean_absdN_fam_B"] - out["mean_absdN_fam_A"]
    return out


def flat(o):
    f = dict(o["gaps"])
    for k in ("mean_absdN_fam_A", "mean_absdN_fam_B", "dN_ctrl_A", "dN_ctrl_B", "chi2_ctrl_A", "chi2_ctrl_B",
              "D_absdN_ctrl", "D_mean_absdN_fam"):
        f[k] = o[k]
    for arm in ("A", "B"):
        for k, v in o[f"mle_{arm}"].items():
            f[f"N_{arm}|{k}"] = v["N_mixed"]
            f[f"eps_{arm}|{k}"] = v["eps"]
    return f


def _replica(recs, n0, n, vecs, correct_d2, rng):
    nb = rng.binomial(n.astype(int), n0 / n).astype(float)
    vb = {i: rng.multinomial(int(v.sum()), v / v.sum()).astype(float) for i, v in vecs.items()}
    return nb, (d2_corrected(recs, vb) if correct_d2 else None)


def _chunk(args):
    recs, n0, n, sig, C, correct_d2, reps, seed, path = args
    vecs = {i: r["vec"] for i, r in enumerate(recs) if r["vec"] is not None}
    rows = {}
    for r in reps:
        nb, d2c = _replica(recs, n0, n, vecs, correct_d2, np.random.default_rng([seed, r]))
        rows[r] = flat(estimate(recs, nb, sig, C, d2c))
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rows, fh)
    os.replace(tmp, path)
    return len(rows)


def bootstrap(recs, n0, sig, C, correct_d2, B, ckdir, seed=20261003, chunk=25):
    ckdir = Path(ckdir); ckdir.mkdir(parents=True, exist_ok=True)
    n = np.array([r["n"] for r in recs], float)
    meta = dict(B=B, seed=seed, chunk=chunk, n_recs=len(recs), sum_n0=float(np.sum(n0)), d2_readout_corrected=bool(correct_d2))
    mp = ckdir / "meta.json"
    if mp.exists() and json.load(open(mp)) != meta:
        raise SystemExit(f"ERROR: {ckdir} belongs to a different run (other B, seed or options); remove it to recompute")
    json.dump(meta, open(mp, "w"))
    jobs = [(recs, n0, n, sig, C, correct_d2, list(range(c0, min(B, c0 + chunk))), seed, ckdir / f"part_{c0:05d}.pkl")
            for c0 in range(0, B, chunk) if not (ckdir / f"part_{c0:05d}.pkl").exists()]
    print(f"  bootstrap: {B} replicas, {len(jobs)} chunks to compute", flush=True)
    if jobs:
        import multiprocessing as mpc
        with mpc.get_context("fork").Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
            for k, _ in enumerate(pool.imap_unordered(_chunk, jobs)):
                if (k + 1) % 5 == 0 or k + 1 == len(jobs):
                    print(f"    {k + 1}/{len(jobs)}", flush=True)
    rows = {}
    for c0 in range(0, B, chunk):
        rows.update(pickle.load(open(ckdir / f"part_{c0:05d}.pkl", "rb")))
    if sorted(rows) != list(range(B)):
        raise SystemExit("ERROR: incomplete bootstrap")
    return [rows[r] for r in range(B)]


# ============================================================================ decision rule (fixed before the data)
def verdict(pt, sd):
    def zs(k):
        return pt[k] / sd[k] if sd.get(k, 0) > 0 else float("nan")
    p1 = zs("D_prod_mu3")
    gB = abs(pt["G_B_prod_mu3"]); sB = sd["G_B_prod_mu3"]
    ctrl_ok = (pt["chi2_ctrl_B"] / 4.0 < 3.0) and (abs(pt["dN_ctrl_B"]) < 2 * sd["dN_ctrl_B"] + 0.01)
    lines = [f"P1  D_prod_mu3 = |G_B| - |G_A| = {pt['D_prod_mu3']:+.4f} +- {sd['D_prod_mu3']:.4f}  (z = {p1:+.2f})",
             f"    |G_B_prod_mu3| = {gB:.4f} +- {sB:.4f}  (|G_A| = {abs(pt['G_A_prod_mu3']):.4f})",
             f"P2  2x3 control without routing ({CTRL_NEW}), arm B: N - 0.483 = {pt['dN_ctrl_B']:+.4f} +- {sd['dN_ctrl_B']:.4f}, "
             f"chi2/dof = {pt['chi2_ctrl_B'] / 4.0:.2f}  (A: {pt['dN_ctrl_A']:+.4f}, chi2/dof {pt['chi2_ctrl_A'] / 4.0:.2f}) -> "
             f"{'passes' if ctrl_ok else 'fails'}"]
    if p1 <= -SIGMA_RULE and gB < 2 * sB and ctrl_ok:
        v = "V1: DD removes the transfer error (mu3 family/product gap in arm B consistent with 0, control passes)"
    elif p1 <= -SIGMA_RULE:
        v = "V2: DD reduces the gap significantly but does not remove it, or the control fails (idle dephasing is one of the causes)"
    elif p1 >= SIGMA_RULE:
        v = "V4: DD increases the gap (harmful)"
    else:
        v = f"V3: no significant effect of DD on the gap (|z| < {SIGMA_RULE:g}); idle dephasing as the cause is rejected at the level of the minimum detectable effect"
    return lines + [v]


def run(a):
    plan = json.load(open(PLAN))
    if a.synthetic:
        res = json.load(open(inp("processed", "dd_ab_test", "synthetic", f"counts_{a.synthetic}.json")))
        tag = f"synthetic_{a.synthetic}"
    else:
        res = json.load(open(a.counts))
        tag = res["job_id"]
        if res.get("synthetic"):
            raise SystemExit("ERROR: these are synthetic counts; use --synthetic")
    C = plan["circuits"]
    recs = records(plan, res)
    n0 = np.array([r["n0"] for r in recs], float)
    sig = P.raw_sigma(recs, B=1000, seed=999, readout=True)
    corr = not a.no_d2_correction
    vecs = {i: r["vec"] for i, r in enumerate(recs) if r["vec"] is not None}
    d2c = d2_corrected(recs, vecs) if corr else None
    pt = estimate(recs, n0, sig, C, d2c, fine=True)
    if not corr:
        tag += "_no_d2_correction"
    rows = bootstrap(recs, n0, sig, C, corr, a.B, out("processed", "dd_ab_test", f"boot_ckpt_{tag}", is_dir=True))
    fp = flat(pt)
    sd = {k: float(np.nanstd([r[k] for r in rows])) for k in fp}
    ci = {k: [float(np.nanpercentile([r[k] for r in rows], 16)), float(np.nanpercentile([r[k] for r in rows], 84))] for k in fp}
    ver = verdict(fp, sd)
    res_out = dict(tag=tag, plan_hash=plan["plan_hash"], B=a.B, point=fp, sigma=sd, ci68=ci, verdict=ver,
               mle={arm: pt[f"mle_{arm}"] for arm in ("A", "B")}, ratio=pt["ratio"], d2_readout_corrected=corr,
               d2_corrected={recs[i]["name"]: v for i, v in (d2c or {}).items()})
    if a.synthetic:
        res_out["planted_ratio_shift"] = res.get("planted_ratio_shift")
    of = out("processed", "dd_ab_test", f"analysis_{tag}.json")
    tmp = str(of) + ".tmp"
    Path(tmp).write_text(json.dumps(res_out, indent=1, default=str)); os.replace(tmp, of)
    print(f"\n== {tag}: transfer gaps (ratio raw/ideal, weights t^2 n) ==")
    for mom in FAM_MOM23:
        for grp in ("prod", "ctrl", "ctrlold"):
            ka, kb = f"G_A_{grp}_{mom}", f"G_B_{grp}_{mom}"
            if ka in fp and kb in fp:
                print(f"  {mom:4} {grp:4}: G_A {fp[ka]:+.4f}+-{sd[ka]:.4f}  G_B {fp[kb]:+.4f}+-{sd[kb]:.4f}  "
                      f"D=|G_B|-|G_A| {fp['D_' + grp + '_' + mom]:+.4f}+-{sd['D_' + grp + '_' + mom]:.4f}")
        print(f"  {mom:4} family gain R_B/R_A = {fp['gain_fam_' + mom]:.3f}+-{sd['gain_fam_' + mom]:.3f}  "
              f"(R_A {fp['R_A_fam_' + mom]:.3f}, R_B {fp['R_B_fam_' + mom]:.3f})")
    print(f"  pseudo-pure MLE (LOO), mean |dN| over the 2x3 family: A {fp['mean_absdN_fam_A']:.4f}+-{sd['mean_absdN_fam_A']:.4f}, "
          f"B {fp['mean_absdN_fam_B']:.4f}+-{sd['mean_absdN_fam_B']:.4f}")
    for arm in ("A", "B"):
        print("   " + arm + ": " + ", ".join(f"{k} {v['N_mixed']:.3f}" for k, v in pt[f"mle_{arm}"].items()))
    for mom in ("mu3", "mu4"):
        print(f"  {mom} product spread (weighted SD of the ratios of the 4 product states): A {fp['S_A_prod_' + mom]:.4f}+-{sd['S_A_prod_' + mom]:.4f}, "
              f"B {fp['S_B_prod_' + mom]:.4f}+-{sd['S_B_prod_' + mom]:.4f}")
        print("     " + ", ".join(f"{lab}: A {pt['ratio'][f'23_{mom}_{lab}__A']:.3f} B {pt['ratio'][f'23_{mom}_{lab}__B']:.3f}"
                                  for lab in ("kal_0_1", "kal_1_2", "kal_p_0", "kal_0_p01", "psi_th000")))
    print("\n".join(ver))
    print(f"-> {of.name}")
    if a.synthetic == "effect":
        sh = res["planted_ratio_shift"]
        exp = {}
        for mom in ("mu3", "mu4"):
            fam = [(m["theory"] ** 2 * m["shots"], sh[m["src_name"]]) for m in C if m["arm"] == "B" and _is_fam(m) and m["moment"] == mom]
            exp[mom] = sum(w * s for w, s in fam) / sum(w for w, _ in fam)
            got = fp[f"R_B_fam_{mom}"] - fp[f"R_A_fam_{mom}"]
            print(f"  test: planted shift of R_fam {mom} {exp[mom]:+.4f}, recovered {got:+.4f} +- {sd['R_B_fam_' + mom]:.4f}")
            if abs(got - exp[mom]) > 4 * math.hypot(sd[f"R_B_fam_{mom}"], sd[f"R_A_fam_{mom}"]):
                raise SystemExit("ERROR: the synthetic test does not recover the planted effect")
    if a.synthetic == "null" and abs(fp["D_prod_mu3"]) > 4 * sd["D_prod_mu3"]:
        raise SystemExit("ERROR: the synthetic 'null' test gives an effect > 4 sigma")
    return res_out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", default=str(COUNTS), help="counts file of the job (default: the measured job)")
    ap.add_argument("--synthetic", choices=["null", "effect"], default=None, help="analyse a synthetic data set instead")
    ap.add_argument("-B", type=int, default=1000, help="bootstrap replicas (paper: 1000)")
    ap.add_argument("--no-d2-correction", action="store_true", help="D2 without data-qubit readout correction (comparison)")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
