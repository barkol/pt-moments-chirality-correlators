#!/usr/bin/env python
"""Diagnosis of the calibration-transfer failure in the run without DD (mechanisms a-d). Non-control data only
(the control records are removed before anything is computed); structural circuit features of the control
(control_circuit_features.json) are used only in section (a2), which reads no measurement result of the control.

    python code/hardware/control_diagnosis.py   # -> data/processed/noDD_estimators/control_diagnosis.json (+ summary), ~1 min

(a)  depth / idle: per (system, moment) WLS f on the family vs on the products, observed log contrast vs the contrast
     predicted from the structural difference with the device budget (beta = 1.92e-3 per CZ, 1 per unit of esp_log,
     1 per unit of idle/T2); homogeneity of the products (identical circuits, different input basis states).
(a2) structural difference control - family per moment and the device-budget factor exp(-d esp_log).
(b)  state noise: tomography of the four Bell and four computational states (same job, 24 tiles, tile readout matrices),
     shared-parameter channel models (ideal, global depolarizing, local dephasing, local depolarizing, amplitude
     damping, damping+dephasing) by likelihood and AIC; eps-hat of the K0 LOO fits vs sin^2(theta) (family + Bell).
(c)  readout: ancilla readout correction per measured qubit; destructive-SWAP (D2) data-qubit readout is NOT corrected:
     forward model with the snapshot readout errors of the D2 qubits vs measured D2 for every non-control state.
(d)  yardstick: negativity of the tomographed Bell states vs the moment-based N(rho-hat) of the Bell states.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2 as chi2dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # code/
import moments_estimators as P  # noqa: E402
import control_test as K  # noqa: E402
from repo_paths import data, inp, out as _out  # noqa: E402

HW = data("hardware", "davcatil7guc73celmfg")

FEAT_BETA = {"n2q": 1.921992666008121e-3, "esp_log": 1.0, "idle_T2": 1.0}
H = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
SDG = np.diag([1, -1j])
ROT = {"Z": np.eye(2), "X": H, "Y": H @ SDG}
X1 = np.array([[0, 1], [1, 0]]); Z1 = np.diag([1, -1]); Y1 = np.array([[0, -1j], [1j, 0]])


# ============================================================================ (a)
def section_a(S, z, sig, feats):
    out = {}
    for sysn in ("22", "23"):
        fam = [l for l, st in S[sysn].items() if st["kind"] == "fam"]
        prod = [l for l, st in S[sysn].items() if st["kind"] == "prod"]
        for m in K.MOMS[sysn]:
            zf, tf, sf = K._arr(S, sysn, fam, m, z, sig)
            zp, tp, sp = K._arr(S, sysn, prod, m, z, sig)
            ff, vf = K.wls(zf, tf, sf); fp, vp = K.wls(zp, tp, sp)
            chi_p = float(np.sum(((zp - fp * tp) / sp) ** 2)); dof = len(prod) - 1
            row = dict(f_fam=ff, f_prod=fp, log_contrast=math.log(fp / ff),
                       log_contrast_sd=math.sqrt(vf / ff ** 2 + vp / fp ** 2),
                       products_chi2=chi_p, products_dof=dof, products_p=float(chi2dist.sf(chi_p, dof)),
                       products_ratio_range=[float(min(zp / tp)), float(max(zp / tp))])
            for x, b in FEAT_BETA.items():
                dX = float(np.mean([S[sysn][l]["X"][m][x] for l in fam]) - np.mean([S[sysn][l]["X"][m][x] for l in prod]))
                row[f"dX_{x}"] = dX
                row[f"pred_contrast_{x}"] = b * dX
                row[f"beta_needed_over_device_{x}"] = (row["log_contrast"] / dX / b) if abs(dX) > 1e-12 else None
            out[f"{sysn}_{m}"] = row
    return out


def section_a2(S_all, feats):
    out = {}
    for sysn in ("22", "23"):
        fam = [l for l, st in S_all[sysn].items() if st["kind"] == "fam"]
        ctl = [l for l, st in S_all[sysn].items() if st["kind"] == "control"][0]
        for m in K.MOMS[sysn]:
            d = {x: S_all[sysn][ctl]["X"][m][x] - float(np.mean([S_all[sysn][l]["X"][m][x] for l in fam])) for x in K.FEATS}
            out[f"{sysn}_{m}"] = dict(d_n2q=d["n2q"], d_esp_log=d["esp_log"], d_idle_T2=d["idle_T2"],
                                      device_factor_esp=math.exp(-d["esp_log"]))
    return out


# ============================================================================ (b) tomography channel models
def _rot_probs(rho, basis):
    U = np.kron(ROT[basis[0]], ROT[basis[1]])
    return np.real(np.diag(U @ rho @ U.conj().T))


def _ideal(prep):
    v = np.zeros(4, complex)
    if prep in ("00", "01", "10", "11"):
        v[2 * int(prep[0]) + int(prep[1])] = 1
    else:
        s = 1 / math.sqrt(2)
        v[:] = {"Phi+": [s, 0, 0, s], "Phi-": [s, 0, 0, -s], "Psi+": [0, s, s, 0], "Psi-": [0, s, -s, 0]}[prep]
    return np.outer(v, v.conj())


def _kraus_1q(kind, p):
    if kind == "deph":
        return [math.sqrt(1 - p) * np.eye(2), math.sqrt(p) * Z1]
    if kind == "depol":
        return [math.sqrt(1 - 3 * p / 4) * np.eye(2)] + [math.sqrt(p / 4) * P_ for P_ in (X1, Y1, Z1)]
    if kind == "ad":
        return [np.array([[1, 0], [0, math.sqrt(1 - p)]]), np.array([[0, math.sqrt(p)], [0, 0]])]
    raise ValueError(kind)


def _apply_local(rho, kind, pA, pB):
    out = np.zeros_like(rho)
    for a in _kraus_1q(kind, pA):
        for b in _kraus_1q(kind, pB):
            k = np.kron(a, b)
            out += k @ rho @ k.conj().T
    return out


MODELS = {
    "ideal": (0, lambda r, p: r),
    "global_depol": (1, lambda r, p: (1 - p[0]) * r + p[0] * np.eye(4) / 4),
    "deph_sym": (1, lambda r, p: _apply_local(r, "deph", p[0], p[0])),
    "deph": (2, lambda r, p: _apply_local(r, "deph", p[0], p[1])),
    "depol_local": (2, lambda r, p: _apply_local(r, "depol", p[0], p[1])),
    "ad": (2, lambda r, p: _apply_local(r, "ad", p[0], p[1])),
    "ad+deph": (4, lambda r, p: _apply_local(_apply_local(r, "ad", p[0], p[1]), "deph", p[2], p[3])),
}


def section_b(tomo):
    M = {}
    for t in tomo:
        if t["role"] == "tomo_ro":
            j = int(t["prep"][0]) * 2 + int(t["prep"][1])
            M.setdefault(t["t"], np.zeros((4, 4)))[:, j] = t["counts4"] / t["counts4"].sum()
    data = [t for t in tomo if t["role"] == "tomo"]
    out = {}
    for group, preps in (("bell", ("Phi+", "Phi-", "Psi+", "Psi-")), ("comp", ("00", "01", "10", "11"))):
        D = [t for t in data if t["prep"] in preps]
        res = {}
        for name, (k, fn) in MODELS.items():
            def nll(p):
                if k and (np.any(np.asarray(p) < 0) or np.any(np.asarray(p) > 1)):
                    return 1e12
                s = 0.0
                for t in D:
                    q = M[t["t"]] @ _rot_probs(fn(_ideal(t["prep"]), p), t["basis"])
                    s -= float(np.sum(t["counts4"] * np.log(np.clip(q, 1e-12, 1))))
                return s
            if k == 0:
                best = (nll([]), [])
            else:
                best = None
                for x0 in ([0.01] * k, [0.05] * k, [0.1] * k):
                    r = minimize(nll, x0, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-6, maxiter=4000))
                    if best is None or r.fun < best[0]:
                        best = (float(r.fun), [float(v) for v in r.x])
            res[name] = dict(k=k, nll=best[0], params=best[1], aic=2 * k + 2 * best[0])
        amin = min(v["aic"] for v in res.values())
        for v in res.values():
            v["d_aic"] = v["aic"] - amin
        out[group] = res
    # negativity of each tomographed state (linear inversion with tile readout matrices, moments_estimators.tomography)
    rhos = P.tomography(tomo)
    out["N_tomo"] = {k: float(P.moments_of(r, 2, 2)["N"]) for k, r in rhos.items()}
    out["purity_tomo"] = {k: float(np.real(np.trace(r @ r))) for k, r in rhos.items()}
    # implied negativity of psi(theta) under the best Bell model (indicative: tiles differ from the moment circuits)
    best = min((v for kk, v in out["bell"].items()), key=lambda v: v["aic"])
    bname = [kk for kk, v in out["bell"].items() if v is best][0]
    imp = {}
    for th in (45, 60, 75, 90):
        c, s = math.cos(math.radians(th) / 2), math.sin(math.radians(th) / 2)
        v = np.array([c, 0, 0, s]); r = np.outer(v, v)
        imp[str(th)] = float(P.moments_of(MODELS[bname][1](r, best["params"]), 2, 2)["N"])
    out["best_bell_model"] = bname
    out["implied_N_psi_theta_under_best_bell_model"] = imp
    return out


def section_b_eps(loo):
    rows = []
    for key in ("22|K0", "23|K0"):
        for r in loo[key]["rows"]:
            if r["kind"] in ("fam", "bell"):
                th = 90.0 if r["kind"] == "bell" else float(r["label"][-3:])
                rows.append(dict(system=key[:2], label=r["label"], sin2=math.sin(math.radians(th)) ** 2, eps=r["fit"]["eps"]))
    out = {}
    for sysn in ("22", "23"):
        R = [r for r in rows if r["system"] == sysn]
        x = np.array([r["sin2"] for r in R]); y = np.array([r["eps"] for r in R])
        kappa = float(np.sum(x * y) / np.sum(x * x))
        out[sysn] = dict(rows=R, kappa=kappa, corr=float(np.corrcoef(x, y)[0, 1]),
                         eps_low=float(np.mean(y[x < 0.3])), eps_high=float(np.mean(y[x > 0.9])))
    return out


# ============================================================================ (c) readout
def _sv_one(sysn, lab):
    """One-copy statevector (qubit c = bit c of the index) from the preparation code in build_plan_noDD.py."""
    n = 2 if sysn == "22" else 3
    v = np.zeros(2 ** n, complex); s2 = 1 / math.sqrt(2)
    if lab.startswith("psi_th"):
        th = math.radians(int(lab[-3:])); c, s = math.cos(th / 2), math.sin(th / 2)
        v[0] = c; v[3 if sysn == "22" else 5] = s
    elif lab.startswith("bell_"):
        v[:] = {"bell_phi_plus": [s2, 0, 0, s2], "bell_phi_minus": [s2, 0, 0, -s2],
                "bell_psi_plus": [0, s2, s2, 0], "bell_psi_minus": [0, -s2, s2, 0]}[lab]
    else:
        idx = {"kal_01": [2], "kal_10": [1], "kal_p0": [0, 1], "kal_0p": [0, 2],
               "kal_0_1": [4], "kal_1_2": [3], "kal_p_0": [0, 1], "kal_0_p01": [0, 4]}[lab]
        for i in idx:
            v[i] = 1 / math.sqrt(len(idx))
    return v


def _d2_probs(v1, n):
    """Exact outcome distribution of the destructive SWAP circuit on two copies (bit c = clbit c)."""
    psi = np.kron(v1, v1)                     # index = copy1 + 2^n copy2  (kron(b, a) puts a in low bits)
    psi = np.kron(v1, v1)
    nq = 2 * n
    psi = psi.reshape([2] * nq)               # axes: most significant first -> axis k = qubit nq-1-k
    ax = lambda q: nq - 1 - q
    for i in range(n):
        c, t = ax(i), ax(n + i)               # CX(i -> n+i)
        psi = psi.copy()
        sl1 = [slice(None)] * nq; sl1[c] = 1
        sub = psi[tuple(sl1)]
        tax = t if t < c else t - 1
        psi[tuple(sl1)] = np.flip(sub, axis=tax)
        psi = np.moveaxis(np.tensordot(H, psi, axes=([1], [ax(i)])), 0, ax(i))
    return np.abs(psi.reshape(-1)) ** 2


def section_c(S, recs, plan, cal, z, sig):
    by_name = {c["name"]: c for c in plan["circuits"]}
    qd = {int(q): v for q, v in cal["qubits"].items()}
    out = {"d2": {}, "ancilla": {}}
    for sysn in ("22", "23"):
        n = 2 if sysn == "22" else 3
        for lab, st in S[sysn].items():
            # sanity: statevector reproduces the plan truth (mu2 of a pure state = 1, PT moments)
            v1 = _sv_one(sysn, lab)
            i = st["idx"]["mu2"]
            meta = by_name[recs[i]["name"]]
            pr = _d2_probs(v1, n)
            pr_noisy = pr.copy()
            for cb in range(2 * n):
                q = meta["meas_map"][str(cb)]
                e01, e10 = qd[q]["prob_meas1_prep0"], qd[q]["prob_meas0_prep1"]
                new = np.zeros_like(pr_noisy)
                for idx, p in enumerate(pr_noisy):
                    b = (idx >> cb) & 1
                    flip = e10 if b else e01
                    new[idx] += p * (1 - flip); new[idx ^ (1 << cb)] += p * flip
                pr_noisy = new
            sign = np.array([K_sign(idx, n) for idx in range(2 ** (2 * n))])
            out["d2"][f"{sysn}|{lab}"] = dict(kind=st["kind"], ideal=float(pr @ sign), readout_model=float(pr_noisy @ sign),
                                               measured=float(z[i]), sigma=float(sig[i]))
        for m in K.MOMS[sysn]:
            if m == "mu2":
                continue
            labs = [l for l in S[sysn]]
            qs = sorted({recs[S[sysn][l]["idx"][m]]["q_meas"] for l in labs})
            out["ancilla"][f"{sysn}_{m}"] = dict(q_meas=qs)
    # ancilla readout (P(0|0), P(0|1)) from the ro circuits of this job
    n0 = np.array([r["n0"] for r in recs], float)
    ro = {}
    for r, c0 in zip(recs, n0):
        if r["role"] == "ro":
            ro.setdefault(r["q_meas"], {})[r["moment"]] = c0 / r["n"]
    out["ancilla_readout"] = {str(q): v for q, v in ro.items()}
    # does the readout model explain the state dependence of D2? compare spread of measured/model per kind
    for sysn in ("22", "23"):
        rows = [v for k, v in out["d2"].items() if k.startswith(sysn)]
        meas = np.array([v["measured"] for v in rows]); mod = np.array([v["readout_model"] for v in rows])
        r_ = meas / mod
        out[f"d2_summary_{sysn}"] = dict(corr_measured_model=float(np.corrcoef(meas, mod)[0, 1]),
                                         ratio_measured_over_model_sd=float(np.std(r_)), ratio_mean=float(np.mean(r_)),
                                         measured_sd=float(np.std(meas)), model_sd=float(np.std(mod)))
    return out


def K_sign(idx, n):
    s = 1
    for i in range(n):
        if (idx >> i) & 1 and (idx >> (n + i)) & 1:
            s = -s
    return s


# ============================================================================ main
def main():
    plan, recs, truth, feats = K.load(with_control=False)
    S = K.build(recs, truth, feats)
    n0 = np.array([r["n0"] for r in recs], float)
    sig = P.raw_sigma(recs, B=1000, readout=True)
    z = K.raw(recs, n0)
    _, _, tomo, _, _ = P.load_plan_results(str(HW / "plan_ibm_kingston.json"), str(HW))
    # structural features of the control circuits only (no results): separate build with control records' metadata
    plan2, recs_all, truth2, _ = K.load(with_control=True)
    S_all = K.build(recs_all, truth2, feats)
    cal = json.load(open(HW / "calibration_ibm_kingston_at_submission.json"))
    loo = json.load(open(inp("processed", "noDD_estimators", "control_loo.json")))["results"]
    # (c) sanity: single-copy vectors give the plan truth for mu2..mu4 / N
    for sysn in ("22", "23"):
        dA, dB = (2, 2) if sysn == "22" else (2, 3)
        for lab, st in S[sysn].items():
            v = _sv_one(sysn, lab)
            if sysn == "23":
                enc = {0: 0, 1: 4, 2: 2}            # qutrit j -> bits (b0 = qubit 1 -> 2, b1 = qubit 2 -> 4)
                w = np.array([v[a + enc[j]] for a in range(2) for j in range(3)])
            else:
                w = np.array([v[a + 2 * b] for a in range(2) for b in range(2)])
            m = P.moments_of(np.outer(w, w.conj()), dA, dB)
            err = max(abs(m[k] - st["truth"][k]) for k in ("mu2", "mu3", "mu4", "N"))
            if err > 1e-9:
                raise SystemExit(f"ERROR: state vector {sysn} {lab} disagrees with the plan ({err:g})")
        for lab in S[sysn]:
            pr = _d2_probs(_sv_one(sysn, lab), 2 if sysn == "22" else 3)
            sgn = np.array([K_sign(i, 2 if sysn == "22" else 3) for i in range(len(pr))])
            if abs(pr @ sgn - 1) > 1e-9:
                raise SystemExit(f"ERROR: D2 simulation {sysn} {lab}: {pr @ sgn} != 1")
    out = dict(a=section_a(S, z, sig, feats), a2_control_structure=section_a2(S_all, feats),
               b=section_b(tomo), b_eps=section_b_eps(loo), c=section_c(S, recs, plan, cal, z, sig),
               note="non-control measurement data only; control enters only through circuit structure (a2)")
    out["d_yardstick"] = dict(
        bell_N_tomo=out["b"]["N_tomo"],
        bell_N_moments_K0={r["label"]: r["fit"]["N_mixed"] for r in loo["22|K0"]["rows"] if r["kind"] == "bell"},
        bell_N_moments_K3={r["label"]: r["fit"]["N_mixed"] for r in loo["22|K3"]["rows"] if r["kind"] == "bell"})
    # depth model comparison: R_all without depth (K2nd = WLS over all) vs K4[X], LOO chi2 on moments
    cmp = {}
    for sysn in ("22", "23"):
        labs = [l for l, st in S[sysn].items() if st["kind"] != "control"]
        for meth in ["K2nd"] + [f"K4[{x}]" for x in K.FEATS]:
            r2 = []
            for j in labs:
                cal_ = K.Calib(S, sysn, meth, [l for l in labs if l != j], z, sig)
                x_, s_ = cal_.moments(j, z, sig)
                r2 += [((x_[m] - S[sysn][j]["truth"][m]) / s_[m]) ** 2 for m in K.MOMS[sysn]]
            cmp[f"{sysn}|{meth}"] = dict(chi2=float(np.sum(r2)), n=len(r2))
    out["a_depth_vs_flat_loo_chi2"] = cmp
    dst = _out("processed", "noDD_estimators", "control_diagnosis.json")
    tmp = Path(str(dst) + ".tmp")
    json.dump(out, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, dst)
    # ---------------------------------------------------------------- summary
    print("(a) contrast products/family (log f_prod/f_fam) vs prediction of the device error budget")
    for k, v in out["a"].items():
        print(f"  {k:8s} obs {v['log_contrast']:+.3f}±{v['log_contrast_sd']:.3f}  pred n2q {v['pred_contrast_n2q']:+.4f} "
              f"esp {v['pred_contrast_esp_log']:+.4f} idle {v['pred_contrast_idle_T2']:+.4f}  "
              f"products chi2 {v['products_chi2']:.1f}/{v['products_dof']} (p={v['products_p']:.1e}) range {v['products_ratio_range'][0]:.3f}-{v['products_ratio_range'][1]:.3f}")
    print("  LOO chi2 without depth vs K4:", {k: round(v["chi2"], 1) for k, v in cmp.items()})
    print("(a2) control - family (structure):")
    for k, v in out["a2_control_structure"].items():
        print(f"  {k:8s} dn2q {v['d_n2q']:+.0f}  desp {v['d_esp_log']:+.3f}  didle/T2 {v['d_idle_T2']:+.3f}  exp(-desp) {v['device_factor_esp']:.3f}")
    print("(b) tomography: dAIC", {g: {m: round(v["d_aic"], 1) for m, v in out["b"][g].items()} for g in ("bell", "comp")})
    print("    parameters:", {g: {m: [round(p, 4) for p in v["params"]] for m, v in out["b"][g].items()} for g in ("bell",)})
    print("    N_tomo", {k: round(v, 3) for k, v in out["b"]["N_tomo"].items()})
    print("    N psi(theta) under the best model", out["b"]["best_bell_model"], out["b"]["implied_N_psi_theta_under_best_bell_model"])
    print("    eps-hat vs sin^2:", {s: (round(v["kappa"], 4), round(v["corr"], 2), round(v["eps_low"], 4), round(v["eps_high"], 4)) for s, v in out["b_eps"].items()})
    print("(c) D2:", {s: out["c"][f"d2_summary_{s}"] for s in ("22", "23")})
    for k, v in out["c"]["d2"].items():
        print(f"    {k:22s} {v['kind']:5s} measured {v['measured']:.4f}+-{v['sigma']:.4f}  readout model {v['readout_model']:.4f}  ratio {v['measured'] / v['readout_model']:.4f}")
    print("(d) Bell: N_tomo vs N(rho-hat) K0", out["d_yardstick"])


if __name__ == "__main__":
    main()
