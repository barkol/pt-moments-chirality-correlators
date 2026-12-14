#!/usr/bin/env python
"""Negativity from MEASURED moments only (no theta prior), honest out-of-sample calibration.

Input: a list of "records", one per measured circuit:
    {name, system ('22'|'23'), moment ('I2','mu2','I3','mu3','I4','mu4','mu5','mu6','M2SS'
     or 'ro0'/'ro1' for readout calibration), label, role ('test'|'kal'|'kal_spl'|'ro'),
     theta_deg (or None), n0, n (shots), q_meas (physical qubit of the ancilla readout or None),
     theory (ideal ancilla <Z>, optional)}

Pipeline (identical for the point estimate and for every bootstrap replica):
  1. <Z> = 2 p0 - 1 per circuit; optional ancilla readout correction from 'ro0'/'ro1'
     circuits on the same physical qubit.
  2. Degradation factor f per (system, moment-circuit), least squares on the CALIBRATION
     states only (role 'kal'; product states, ideal value 1). Test states never enter.
  3. Corrected moments x_k = <Z>_k / f_k.
     (a) Newton-Girard, model free: characteristic polynomial of rho^{T_A} from
         mu_1 = 1, mu_2..mu_d (d = 4 for 2x2, d = 6 for 2x3), N = sum |negative roots|.
     (b) Paper's pure-state family model (appendix "Maximum likelihood calibration"),
         with f fixed from step 2: theta = argmin sum_k (x_k - mu_k(theta))^2 / s_k^2
         over k >= 3, N = sin(theta)/2. No prior on theta, theta in [0, 90 deg].
     (c) C_3 = x_mu3 - x_I3, C_4 = x_mu4 - x_I4 (each circuit with its own f).
  4. Errors: nonparametric bootstrap over shots (each circuit's counts resampled,
     i.e. Binomial(n, p0_hat) -- this IS resampling of the single-shot outcomes),
     calibration and readout circuits included, B = 1000 by default.

Usage (run without DD, job davcatil7guc73celmfg; from the repository root):
  H=data/hardware/davcatil7guc73celmfg; O=data/processed/noDD_estimators
  python code/hardware/moments_estimators.py --plan $H/plan_ibm_kingston.json --results $H --out $O/results_kingston.json
  python code/hardware/moments_estimators.py --plan $H/plan_ibm_kingston.json --results $H --calibration loo_family \
         --out $O/results_kingston_loo.json            # in-family leave-one-out calibration (method of the paper)
  python code/hardware/moments_estimators.py --plan $H/plan_ibm_kingston.json --results $H --calibration ng_variants -B 1000 \
         --out $O/results_kingston_ng.json             # Newton-Girard variants for 2x3 (ng_variants.py)
  python code/hardware/moments_estimators.py --plan $H/plan_ibm_kingston.json --results $H --calibration pseudo_pure -B 1000 \
         --out $O/results_kingston_loo.json            # pseudo-pure MLE (pseudo_pure_mle.py; adds the key 'pseudoczysty')
The in-place default writes into data/; set REPRO_OUTPUT=<dir> and use --out $REPRO_OUTPUT/... to keep the archive intact.
Some keys of the output JSON files are short Polish labels kept for compatibility with the archived outputs:
'rodzina' = psi(theta) family, 'produkty' = product states, 'srednia' = mean, 'zmierzone' = measured class values,
'jak_w_pracy' = zero classes set to their exact value, 'tomografia' = Bell-state tomography, 'pseudoczysty' = pseudo-pure.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # code/
from repo_paths import out as _out  # noqa: E402

# directory for checkpoints written by the estimators (redirected per data set by compare_noDD_DD.py)
WORKDIR = _out("processed", "noDD_estimators", is_dir=True)

DIM = {"22": (2, 2), "23": (2, 3)}
NG_ORDER = {"22": 4, "23": 6}            # number of PT eigenvalues (incl. 0s for 2x3 pure)
FAM_MOMENTS = {"22": ["mu3", "mu4"], "23": ["mu3", "mu4", "mu5", "mu6"]}


# ----------------------------------------------------------------------------- theory
def pt_moments_family(theta, k):
    """mu_k of |psi(theta)> = c|00> + s|11> (2x2 and 2x3 identical)."""
    c, s = np.cos(np.asarray(theta) / 2), np.sin(np.asarray(theta) / 2)
    return c ** (2 * k) + s ** (2 * k) + (c * s) ** k * (1 + (-1) ** k)


def partial_transpose(rho, dA, dB):
    r = rho.reshape(dA, dB, dA, dB)
    return r.transpose(2, 1, 0, 3).reshape(dA * dB, dA * dB)


def moments_of(rho, dA, dB, kmax=6):
    """Exact mu_k = Tr[(rho^T_A)^k], I_k = Tr[rho^k], negativity, for k = 2..kmax."""
    ev_pt = np.linalg.eigvalsh(partial_transpose(rho, dA, dB))
    ev = np.linalg.eigvalsh(rho)
    out = {}
    for k in range(2, kmax + 1):
        out[f"mu{k}"] = float(np.sum(ev_pt ** k))
        out[f"I{k}"] = float(np.sum(ev ** k))
    out["N"] = float(-np.sum(ev_pt[ev_pt < 0]))
    out["C3"] = out["mu3"] - out["I3"]
    out["C4"] = out["mu4"] - out["I4"]
    return out


# ----------------------------------------------------------------------------- estimators
def newton_girard_negativity(mus, d):
    """mus: dict k -> mu_k (k = 2..d), mu_1 = 1. Returns (N, roots)."""
    p = {1: 1.0, **mus}
    e = [1.0]
    for k in range(1, d + 1):
        e.append(sum((-1) ** (i - 1) * e[k - i] * p[i] for i in range(1, k + 1)) / k)
    coeffs = [(-1) ** k * e[k] for k in range(d + 1)]
    roots = np.roots(coeffs)
    re = roots.real
    return float(-np.sum(re[re < 0])), roots


_TH_GRID = np.radians(np.linspace(0.0, 90.0, 9001))
_FAM_TAB = {k: pt_moments_family(_TH_GRID, k) for k in range(2, 7)}


def family_fit(x, s):
    """x, s: dict moment -> corrected value / its sigma. theta grid search (0.01 deg)."""
    chi = np.zeros_like(_TH_GRID)
    for m, v in x.items():
        k = int(m[2:])
        chi += ((v - _FAM_TAB[k]) / s[m]) ** 2
    j = int(np.argmin(chi))
    th = _TH_GRID[j]
    return float(np.sin(th) / 2), float(np.degrees(th)), float(chi[j])


# ----------------------------------------------------------------------------- pipeline
def ancilla_z(records, n0, readout=True):
    """<Z> per record (array), with optional per-physical-qubit readout correction."""
    n = np.array([r["n"] for r in records], float)
    p0 = n0 / n
    if readout:
        ro = {}
        for i, r in enumerate(records):
            if r["role"] == "ro":
                ro.setdefault(r["q_meas"], {})[r["moment"]] = p0[i]
        for i, r in enumerate(records):
            q = r.get("q_meas")
            if r["role"] != "ro" and q in ro and "ro0" in ro[q] and "ro1" in ro[q]:
                p00, p01 = ro[q]["ro0"], ro[q]["ro1"]       # P(0|0), P(0|1)
                den = p00 - p01
                if den > 0.5:
                    p0[i] = (p0[i] - p01) / den
    return 2 * p0 - 1


def estimate(records, n0, readout=True, kal_roles=("kal",), fam_source=None):
    """Full pipeline for one set of counts. Returns (f dict, per-state dict)."""
    z = ancilla_z(records, n0, readout)
    n = np.array([r["n"] for r in records], float)
    # calibration: f = sum(z t)/sum(t^2) per (system, moment), t = ideal value
    num, den = {}, {}
    for i, r in enumerate(records):
        if r["role"] in kal_roles:
            key = (r["system"], r["moment"])
            t = r.get("theory", 1.0)
            num[key] = num.get(key, 0.0) + z[i] * t
            den[key] = den.get(key, 0.0) + t * t
    f = {k: num[k] / den[k] for k in num}
    states = {}
    for i, r in enumerate(records):
        if r["role"] == "ro" or r["system"] not in DIM:
            continue
        key = (r["system"], r["moment"])
        st = states.setdefault((r["system"], r["label"]), {"role": r["role"], "theta_deg": r.get("theta_deg"),
                                                          "raw": {}, "x": {}, "s": {}})
        st["raw"][r["moment"]] = float(z[i])
        if key in f and abs(f[key]) > 1e-3:
            st["x"][r["moment"]] = float(z[i] / f[key])
            st["s"][r["moment"]] = float(math.sqrt(max(1 - z[i] ** 2, 1e-6) / n[i]) / abs(f[key]))
    for (sysn, lab), st in states.items():
        x, s = st["x"], st["s"]
        if "mu2" not in x and "D2" in x:          # destructive SWAP: Tr rho^2 = mu_2 = I_2
            x["mu2"], s["mu2"] = x["D2"], s["D2"]
        d = NG_ORDER[sysn]
        need = [f"mu{k}" for k in range(2, d + 1)]
        if all(m in x for m in need):
            st["N_NG"], _ = newton_girard_negativity({k: x[f"mu{k}"] for k in range(2, d + 1)}, d)
        fam = fam_source(sysn, x) if fam_source else [m for m in FAM_MOMENTS[sysn] if m in x]
        if fam:
            xx = {m if not m.startswith("M2SS") else "mu4": x[m] for m in fam}
            ss = {m if not m.startswith("M2SS") else "mu4": s[m] for m in fam}
            st["N_fam"], st["theta_fit"], st["chi2"] = family_fit(xx, ss)
            st["fam_moments"] = list(fam)
        if "mu3" in x and "I3" in x:
            st["C3"] = x["mu3"] - x["I3"]
        if "mu4" in x and "I4" in x:
            st["C4"] = x["mu4"] - x["I4"]
    return f, states


def bootstrap(records, B=1000, seed=12345, **kw):
    n = np.array([r["n"] for r in records], int)
    n0 = np.array([r["n0"] for r in records], float)
    f0, st0 = estimate(records, n0, **kw)
    rng = np.random.default_rng(seed)
    acc_f = {k: [] for k in f0}
    acc = {k: {q: [] for q in ("N_NG", "N_fam", "theta_fit", "C3", "C4")} for k in st0}
    accx = {k: {m: [] for m in st0[k]["x"]} for k in st0}
    for _ in range(B):
        nb = rng.binomial(n, n0 / n).astype(float)
        fb, sb = estimate(records, nb, **kw)
        for k in f0:
            acc_f[k].append(fb.get(k, np.nan))
        for k in st0:
            for q in acc[k]:
                if q in sb.get(k, {}):
                    acc[k][q].append(sb[k][q])
            for m in accx[k]:
                if m in sb.get(k, {}).get("x", {}):
                    accx[k][m].append(sb[k]["x"][m])
    f_out = {f"{a}_{b}": {"f": float(v), "err": float(np.nanstd(acc_f[(a, b)]))} for (a, b), v in f0.items()}
    for k, st in st0.items():
        for q, arr in acc[k].items():
            if q in st and arr:
                a = np.array(arr)
                st[q + "_err"] = float(np.std(a))
                st[q + "_ci68"] = [float(np.percentile(a, 16)), float(np.percentile(a, 84))]
        st["x_err"] = {m: float(np.std(v)) for m, v in accx[k].items() if v}
    return f_out, st0


# ----------------------------------------------------------------------------- reporting
def summarize(f_out, states, truth, header=""):
    """truth: dict (system,label) -> dict(N=..., C3=..., C4=...)"""
    lines = [header] if header else []
    lines.append("f_k (calibration only): " + ", ".join(f"{k}={v['f']:.3f}+-{v['err']:.3f}" for k, v in sorted(f_out.items())))
    lines.append(f"{'sys':3} {'state':22} {'role':7} {'N_true':>6} {'N_NG':>14} {'N_fam':>14} {'th_fit':>6} {'C3':>14} {'C3_t':>6} {'C4':>14} {'C4_t':>6}")
    errs = {}
    for (sysn, lab), st in sorted(states.items(), key=lambda kv: (kv[0][0], kv[1]["role"], kv[0][1])):
        if st["role"] == "kal":
            continue
        t = truth.get((sysn, lab), {})

        def fm(q):
            return f"{st[q]:.3f}+-{st.get(q + '_err', float('nan')):.3f}" if q in st else "-"
        lines.append(f"{sysn:3} {lab:22} {st['role']:7} {t.get('N', float('nan')):6.3f} {fm('N_NG'):>14} {fm('N_fam'):>14} "
                     f"{st.get('theta_fit', float('nan')):6.1f} {fm('C3'):>14} {t.get('C3', float('nan')):6.3f} {fm('C4'):>14} {t.get('C4', float('nan')):6.3f}")
        if st["role"] == "test" and "N" in t:
            for q in ("N_NG", "N_fam"):
                if q in st:
                    errs.setdefault((sysn, q), []).append(abs(st[q] - t["N"]))
    for (sysn, q), v in sorted(errs.items()):
        lines.append(f"mean |N - N_true| {sysn} {q}: {np.mean(v):.3f} (n={len(v)})")
    return "\n".join(lines), {f"{a}_{b}": float(np.mean(v)) for (a, b), v in errs.items()}


# ----------------------------------------------------------------------------- loaders
def _bit(key, c):
    key = key.replace(" ", "")
    return int(key[-1 - c])


def d2_parity_n0(counts):
    """Number of shots with parity +1 for a destructive SWAP circuit on 2n clbits."""
    n0 = 0
    for key, v in counts.items():
        k = key.replace(" ", "")
        nb = len(k)
        sgn = 1
        for i in range(nb // 2):
            if _bit(k, i) and _bit(k, nb // 2 + i):
                sgn = -sgn
        if sgn > 0:
            n0 += v
    return n0


def tile_counts(counts, t):
    """4-outcome counts of tile t: index = 2*a + b, a = clbit 2t (qubit A), b = clbit 2t+1 (qubit B)."""
    out = np.zeros(4)
    for key, v in counts.items():
        k = key.replace(" ", "")
        a, b = _bit(k, 2 * t), _bit(k, 2 * t + 1)
        out[2 * a + b] += v
    return out


def load_plan_results(plan_path, wyniki_dir):
    plan = json.load(open(plan_path))
    by_name = {c["name"]: c for c in plan["circuits"]}
    recs, tomo, jobs = [], [], {}
    for fn in sorted(glob.glob(str(Path(wyniki_dir) / "*.json"))):
        d = json.load(open(fn))
        if "circuits" not in d or "job_id" not in d or d.get("plan_hash") != plan["plan_hash"]:
            continue                                   # skips the plan file and other metadata in the same directory
        jobs[d["job_id"]] = {k: d.get(k) for k in ("backend", "created", "calibration_date", "variant", "toptoffoli")}
        for c in d["circuits"]:
            meta = by_name[c["name"]]
            cnt = c["counts"]
            n = sum(cnt.values())
            if meta.get("kind") == "mux":
                for tm in meta["tiles"]:
                    tomo.append(dict(name=c["name"], role=meta["role"], t=tm["t"], phys=tm["phys"], prep=tm["prep"],
                                     basis=tm["basis"], counts4=tile_counts(cnt, tm["t"])))
                continue
            n0 = d2_parity_n0(cnt) if meta.get("kind") == "D2" else cnt.get("0", 0)
            recs.append(dict(name=c["name"], system=meta["system"], moment=meta["moment"], label=meta["label"],
                             role=meta["role"], theta_deg=meta.get("theta_deg"), n0=n0, n=n,
                             q_meas=meta.get("q_meas"), theory=meta.get("z_ideal", meta.get("theory")),
                             class_id=meta.get("class_id"), job_id=d["job_id"]))
    names = [r["name"] for r in recs]
    if len(set(names)) != len(names):
        raise SystemExit("ERROR: the same circuit appears in several result files")
    truth = {(c["system"], c["label"]): c["truth"] for c in plan["circuits"] if c.get("truth")}
    return plan, recs, tomo, truth, jobs


# ----------------------------------------------------------------------------- Werner
P_GRID = np.round(np.linspace(0, 1, 1001), 6)
_PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}


def _class_weights(wmeta):
    """W_c(p) on P_GRID for every class: sum over member tuples of prod w_i(p)."""
    import werner_circuits as W
    out = {}
    for c in wmeta["classes"]:
        out[c["id"]] = np.array([W.class_weight(c["members"], p) for p in P_GRID])
    return out


def _intervals(mask):
    iv, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if (not m or i == len(mask) - 1) and start is not None:
            end = i if m else i - 1
            iv.append([float(P_GRID[start]), float(P_GRID[end])])
            start = None
    return iv


def _crossing(absval, bound):
    """Smallest p such that |value| > bound for every p' >= p (nan if never)."""
    above = absval > bound
    if not above[-1]:
        return float("nan")
    i = len(above) - 1
    while i > 0 and above[i - 1]:
        i -= 1
    return float(P_GRID[i])


def werner_curves(z, f, recs, wmeta, CW, mode="zmierzone"):
    """mu_k(p), I_k(p) from calibrated class values. mode 'zmierzone' (measured): every class measured
    (zero classes too, I_k measured); 'jak_w_pracy': zero classes set to 0, I_k analytic."""
    import werner_circuits as W
    vals = {}
    for i, r in enumerate(recs):
        if r["system"] == "W" and r["role"] == "wpat":
            key = ("W", r["moment"])
            if key in f and abs(f[key]) > 1e-3:
                vals.setdefault(r["class_id"], []).append(z[i] / f[key])
    mom = {}
    for k in (2, 3, 4):
        for obs in ("mu", "I"):
            tot = np.zeros_like(P_GRID)
            for c in wmeta["classes"]:
                if c["k"] != k or c["obs"] != obs:
                    continue
                if mode == "jak_w_pracy":
                    if abs(c["value"]) < 1e-9 or obs == "I":
                        v = c["value"]          # exact zero / analytic I_k
                    else:
                        v = np.mean(vals[c["id"]])
                else:
                    if c["id"] not in vals:
                        raise KeyError(f"class {c['id']} not measured")
                    v = np.mean(vals[c["id"]])
                tot = tot + v * CW[c["id"]]
            mom[f"{obs}{k}"] = tot
    C3 = mom["mu3"] - mom["I3"]
    C4 = mom["mu4"] - mom["I4"]
    N = np.array([newton_girard_negativity({2: mom["mu2"][j], 3: mom["mu3"][j], 4: mom["mu4"][j]}, 4)[0]
                  for j in range(len(P_GRID))])
    return dict(C3=C3, C4=C4, N=N, **mom), {cid: float(np.mean(v)) for cid, v in vals.items()}


def tomography(tomo, counts_override=None):
    """Per-tile readout-mitigated linear-inversion tomography of every prepared 2-qubit state."""
    cnts = counts_override if counts_override is not None else [t["counts4"] for t in tomo]
    M = {}
    for t, c in zip(tomo, cnts):
        if t["role"] == "tomo_ro":
            j = int(t["prep"][0]) * 2 + int(t["prep"][1])
            M.setdefault(t["t"], np.zeros((4, 4)))[:, j] = c / c.sum()
    exps = {}
    for t, c in zip(tomo, cnts):
        if t["role"] != "tomo":
            continue
        p = c / c.sum()
        if t["t"] in M and np.linalg.cond(M[t["t"]]) < 1e3:
            p = np.linalg.solve(M[t["t"]], p)
        sA = np.array([1, 1, -1, -1]); sB = np.array([1, -1, 1, -1])
        b0, b1 = t["basis"][0], t["basis"][1]
        e = exps.setdefault(t["prep"], {})
        e.setdefault((b0, "I"), []).append(float(sA @ p))
        e.setdefault(("I", b1), []).append(float(sB @ p))
        e.setdefault((b0, b1), []).append(float((sA * sB) @ p))
    rhos = {}
    for prep, e in exps.items():
        rho = np.eye(4, dtype=complex) / 4
        for (a, b), v in e.items():
            rho = rho + np.mean(v) * np.kron(_PAULI[a], _PAULI[b]) / 4
        rhos[prep] = rho
    return rhos


def werner_tomo_curves(rhos):
    import werner_circuits as W
    out = {q: [] for q in ("C3", "C4", "N")}
    for p in P_GRID:
        w = W.werner_weights(p)
        rho = sum(w[l] * rhos[l] for l in W.BELL)
        m = moments_of(rho, 2, 2)
        for q in out:
            out[q].append(m[q])
    return {q: np.array(v) for q, v in out.items()}


def werner_summary(cur):
    third = P_GRID <= 1 / 3 + 1e-12
    return dict(
        p_cross_C3=_crossing(np.abs(cur["C3"]), 1 / 36),
        p_cross_C4=_crossing(np.abs(cur["C4"]), 1 / 27),
        p_cross_N=_crossing(cur["N"], 0.0),
        false_alarm_C3=_intervals((np.abs(cur["C3"]) > 1 / 36) & third),
        false_alarm_C4=_intervals((np.abs(cur["C4"]) > 1 / 27) & third),
        false_alarm_N=_intervals((cur["N"] > 0) & third),
        miss_C3=_intervals((np.abs(cur["C3"]) <= 1 / 36) & ~third),
    )


def werner_analysis(recs, tomo, plan, B=1000, seed=4321, readout=True):
    import werner_circuits as W
    wmeta = plan["werner"]
    CW = _class_weights(wmeta)
    n = np.array([r["n"] for r in recs], int)
    n0 = np.array([r["n0"] for r in recs], float)
    rng = np.random.default_rng(seed)

    def one(n0x, tcnt):
        f, _ = estimate(recs, n0x, readout=readout)
        z = ancilla_z(recs, n0x, readout)
        res = {}
        for mode in ("zmierzone", "jak_w_pracy"):
            cur, cv = werner_curves(z, f, recs, wmeta, CW, mode)
            res[mode] = (cur, cv)
        rh = tomography(tomo, tcnt) if tomo else None
        if rh is not None and all(l in rh for l in W.BELL):
            res["tomografia"] = (werner_tomo_curves(rh), rh)
        return res

    base = one(n0, None)
    keep_p = [0.0, 0.2, 1 / 3, 0.4, 0.5, 0.75, 1.0]
    idx = [int(np.argmin(np.abs(P_GRID - p))) for p in keep_p]
    boot = {m: {q: [] for q in ("C3", "C4", "N")} for m in base}
    bsum = {m: [] for m in base}
    for _ in range(B):
        nb = rng.binomial(n, n0 / n).astype(float)
        tc = [rng.multinomial(int(t["counts4"].sum()), t["counts4"] / t["counts4"].sum()).astype(float) for t in tomo]
        rb = one(nb, tc)
        for m, (cur, _) in rb.items():
            for q in boot[m]:
                boot[m][q].append(cur[q][idx])
            bsum[m].append(werner_summary(cur))
    truth = {q: np.array([moments_of(W.werner_rho(p), 2, 2)[q] for p in P_GRID]) for q in ("C3", "C4", "N")}
    out = {}
    for m, (cur, extra) in base.items():
        s = werner_summary(cur)
        tab = []
        for j, p in zip(idx, keep_p):
            row = dict(p=round(float(P_GRID[j]), 4))
            for qi, q in enumerate(("C3", "C4", "N")):
                arr = np.array(boot[m][q])[:, keep_p.index(p)]
                row[q] = float(cur[q][j]); row[q + "_err"] = float(np.std(arr)); row[q + "_true"] = float(truth[q][j])
            tab.append(row)
        for key in ("p_cross_C3", "p_cross_C4", "p_cross_N"):
            arr = np.array([b[key] for b in bsum[m]], float)
            s[key + "_err"] = float(np.nanstd(arr))
            s[key + "_ci68"] = [float(np.nanpercentile(arr, 16)), float(np.nanpercentile(arr, 84))] if np.isfinite(arr).any() else None
        fa = [b["false_alarm_C3"] for b in bsum[m]]
        s["P_false_alarm_C3"] = float(np.mean([len(v) > 0 for v in fa]))
        entry = dict(summary=s, table=tab)
        if m == "tomografia":
            entry["fidelity"] = {l: float(np.real(np.trace(extra[l] @ _bell_rho(l)))) for l in extra if l in W.BELL}
        else:
            entry["class_values"] = {str(k): v for k, v in extra.items()}
            entry["class_ideal"] = {str(c["id"]): c["value"] for c in wmeta["classes"]}
        out[m] = entry
    out["truth"] = dict(p_cross_C3=1 / 3, p_cross_C4=(4 / 81) ** (1 / 3), p_cross_N=1 / 3)
    return out


def _bell_rho(label):
    import werner_circuits as W
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    qc = QuantumCircuit(2)
    W.bell_prep(qc, 0, 1, label)
    sv = Statevector(qc).data
    v = np.array([sv[a + 2 * b] for a in range(2) for b in range(2)])  # (A,B) order, A = qubit 0
    return np.outer(v, v.conj())


# ----------------------------------------------------------------------------- in-family (LOO) calibration
# --calibration loo_family ('loo_rodzina'). Product-state f_k do not transfer to states prepared with an
# entangling gate (raw/theory differs between the two preparation circuits). Here every psi(theta) state is
# reconstructed with f_k = mean over the OTHER five psi(theta') states of raw/theory (leave one out); all
# other states (Bell, kalspl_th075, products) use f_k = mean over all six psi(theta). Requirement of the
# method: reference states with known moments, prepared by the same circuit as the unknown state.
FAM_SETS = {"22": [("mu3", "mu4")],
            "23": [("mu3", "mu4"), ("mu3", "mu4", "mu5"), ("mu3", "mu4", "mu5", "mu6")]}
REL_ERR_RULE = 0.25      # use every mu_k (k >= 3) whose calibrated relative error on the references is < 0.25


def _setname(ms):
    return "_".join(ms)


def _is_family(r):
    return r["system"] in DIM and r["role"] == "test" and r.get("theta_deg") is not None


F_GRID = np.linspace(0.0, 1.0, 10001)                  # f_k in [0, 1] (bounds of the paper, app. mle)


def readout_params(records, n0, readout=True):
    """Per record (p01, den): observed p0 = p01 + den * p0_true (ancilla readout model); (0, 1) if none."""
    n = np.array([r["n"] for r in records], float)
    p0 = n0 / n
    ro = {}
    for i, r in enumerate(records):
        if r["role"] == "ro":
            ro.setdefault(r["q_meas"], {})[r["moment"]] = p0[i]
    a = np.zeros(len(records)); b = np.ones(len(records))
    if readout:
        for i, r in enumerate(records):
            q = r.get("q_meas")
            if r["role"] != "ro" and q in ro and "ro0" in ro[q] and "ro1" in ro[q]:
                den = ro[q]["ro0"] - ro[q]["ro1"]
                if den > 0.5:
                    a[i], b[i] = ro[q]["ro1"], den
    return a, b


def fit_f(idx, z, t, sig, n0, n, ra, rb, how):
    """Stage 1 for one circuit type over the reference records idx.
    'srednia'   : mean of raw/theory (quick check, not a likelihood estimator);
    'mle_gauss' : the paper's likelihood (app. mle), -log L = sum_i (z_i - f t_i)^2 / (2 sigma_i^2), sigma_i the
                  bootstrap sigma of the raw <Z> of that circuit; closed form, clipped to [0, 1];
    'mle_binom' : binomial likelihood of the raw ancilla (parity) counts, p0_i = a_i + b_i (1 + f t_i)/2, grid in [0, 1]."""
    idx = list(idx)
    if how == "srednia":
        return float(np.mean([z[i] / t[i] for i in idx]))
    if how == "mle_gauss":
        w = np.array([1 / sig[i] ** 2 for i in idx]); zz = z[idx]; tt = t[idx]
        return float(np.clip(np.sum(w * zz * tt) / np.sum(w * tt * tt), 0.0, 1.0))
    if how == "mle_binom":
        nll = np.zeros_like(F_GRID)
        for i in idx:
            p = np.clip(ra[i] + rb[i] * (1 + F_GRID * t[i]) / 2, 1e-9, 1 - 1e-9)
            nll -= n0[i] * np.log(p) + (n[i] - n0[i]) * np.log(1 - p)
        return float(F_GRID[int(np.argmin(nll))])
    raise ValueError(how)


def family_fit_binom(obs):
    """Stage 2 with the binomial likelihood: obs = list of (k, n0, n, a, b, f)."""
    nll = np.zeros_like(_TH_GRID)
    for k, c0, c, a, b, f in obs:
        p = np.clip(a + b * (1 + f * _FAM_TAB[k]) / 2, 1e-9, 1 - 1e-9)
        nll -= c0 * np.log(p) + (c - c0) * np.log(1 - p)
    j = int(np.argmin(nll))
    return float(np.sin(_TH_GRID[j]) / 2), float(np.degrees(_TH_GRID[j])), float(nll[j])


def raw_sigma(records, B=1000, seed=999, readout=True):
    """Bootstrap sigma of the raw (readout-corrected) <Z> of every circuit; fixed input of 'mle_gauss'."""
    n = np.array([r["n"] for r in records], int)
    n0 = np.array([r["n0"] for r in records], float)
    rng = np.random.default_rng(seed)
    zs = np.array([ancilla_z(records, rng.binomial(n, n0 / n).astype(float), readout) for _ in range(B)])
    return np.maximum(zs.std(axis=0), 1e-4)


def estimate_generic(records, n0, readout=True, mode="loo_rodzina", fam_choice=None, how="mle_gauss", sig=None):
    """Same derived quantities as estimate(). mode: 'loo_rodzina' (references = the other psi(theta) states for a
    family state, all six for any other state) or 'produkty' (references = product states, role 'kal').
    how: stage-1 estimator (fit_f). Stage 2: theta by the matching likelihood ('mle_binom' -> binomial,
    otherwise Gaussian with sigma = sig/f). Returns (f_info, states)."""
    z = ancilla_z(records, n0, readout)
    n = np.array([r["n"] for r in records], float)
    ra, rb = readout_params(records, n0, readout)
    t = np.array([r["theory"] if r.get("theory") is not None else np.nan for r in records], float)
    if sig is None:
        sig = np.sqrt(np.maximum(1 - z ** 2, 1e-6) / n)
    fam_idx, kal_idx = {}, {}
    for i, r in enumerate(records):
        if r["system"] not in DIM:
            continue
        key = (r["system"], r["moment"])
        if _is_family(r):
            fam_idx.setdefault(key, []).append(i)
        elif r["role"] == "kal":
            kal_idx.setdefault(key, []).append(i)
    ref = fam_idx if mode == "loo_rodzina" else kal_idx
    f_all = {k: fit_f(v, z, t, sig, n0, n, ra, rb, how) for k, v in ref.items() if len(v) >= 2}
    ratios = {f"{k[0]}_{k[1]}": {records[i]["label"]: float(z[i] / t[i]) for i in v} for k, v in fam_idx.items()}
    f_loo, states, binobs = {}, {}, {}
    for i, r in enumerate(records):
        if r["role"] == "ro" or r["system"] not in DIM:
            continue
        key = (r["system"], r["moment"])
        if key not in f_all:
            continue                                   # e.g. I2 Hadamard test (one family state only)
        if mode == "loo_rodzina" and _is_family(r):
            fk = fit_f([j for j in fam_idx[key] if j != i], z, t, sig, n0, n, ra, rb, how)
            f_loo.setdefault(r["label"], {})[f"{r['system']}_{r['moment']}"] = fk
        else:
            fk = f_all[key]
        st = states.setdefault((r["system"], r["label"]), {"role": r["role"], "theta_deg": r.get("theta_deg"),
                                                          "raw": {}, "x": {}, "s": {}, "f": {}})
        st["raw"][r["moment"]] = float(z[i])
        st["f"][r["moment"]] = float(fk)
        if abs(fk) > 1e-3:
            st["x"][r["moment"]] = float(z[i] / fk)
            st["s"][r["moment"]] = float(sig[i] / abs(fk))
            binobs.setdefault((r["system"], r["label"]), {})[r["moment"]] = (n0[i], n[i], ra[i], rb[i], fk)
    for (sysn, lab), st in states.items():
        x, s = st["x"], st["s"]
        if "mu2" not in x and "D2" in x:
            x["mu2"], s["mu2"] = x["D2"], s["D2"]
        d = NG_ORDER[sysn]
        if all(f"mu{k}" in x for k in range(2, d + 1)):
            st["N_NG"], _ = newton_girard_negativity({k: x[f"mu{k}"] for k in range(2, d + 1)}, d)
        for ms in FAM_SETS[sysn]:
            if all(m in x for m in ms):
                nm = _setname(ms)
                if how == "mle_binom":
                    bo = binobs[(sysn, lab)]
                    res = family_fit_binom([(int(m[2:]),) + bo[m] for m in ms])
                else:
                    res = family_fit({m: x[m] for m in ms}, {m: s[m] for m in ms})
                st["N_fam__" + nm], st["theta_fit__" + nm], st["chi2__" + nm] = res
        if fam_choice and sysn in fam_choice and "N_fam__" + _setname(fam_choice[sysn]) in st:
            nm = _setname(fam_choice[sysn])
            st["N_fam"], st["theta_fit"] = st["N_fam__" + nm], st["theta_fit__" + nm]
            st["fam_moments"] = list(fam_choice[sysn])
        if "mu3" in x and "I3" in x:
            st["C3"] = x["mu3"] - x["I3"]
        if "mu4" in x and "I4" in x:
            st["C4"] = x["mu4"] - x["I4"]
    f_info = dict(f_all={f"{a}_{b}": v for (a, b), v in f_all.items()}, f_loo=f_loo, ratio_family=ratios)
    return f_info, states


def relative_errors(states):
    """Calibrated relative error of every moment on the reference (family) states:
    eps_k = RMS_j (x_k(theta_j) - mu_k(theta_j)) / mu_k(theta_j). Decides the moment set (REL_ERR_RULE)
    without looking at the negativity."""
    acc = {}
    for (sysn, lab), st in states.items():
        if st["role"] != "test" or st.get("theta_deg") is None:
            continue
        th = math.radians(st["theta_deg"])
        for m, v in st["x"].items():
            if m.startswith("mu") and int(m[2:]) >= 3:
                t = float(pt_moments_family(th, int(m[2:])))
                acc.setdefault(f"{sysn}_{m}", []).append((v - t) / t)
    return {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in acc.items()}


def choose_family_moments(eps):
    out = {}
    for sysn in ("22", "23"):
        ms = tuple(m for m in ("mu3", "mu4", "mu5", "mu6") if eps.get(f"{sysn}_{m}", np.inf) < REL_ERR_RULE)
        out[sysn] = ms
    return out


def bootstrap_generic(records, B=1000, seed=12345, **kw):
    """Shot-level bootstrap: every circuit (incl. readout circuits) redrawn from Bin(n, p0_hat), i.e. the
    single-shot outcomes resampled with replacement; the whole pipeline, calibration included, recomputed."""
    n = np.array([r["n"] for r in records], int)
    n0 = np.array([r["n0"] for r in records], float)
    f0, st0 = estimate_generic(records, n0, **kw)
    rng = np.random.default_rng(seed)
    scal = {k: {q: [] for q, v in st.items() if isinstance(v, float)} for k, st in st0.items()}
    accx = {k: {m: [] for m in st0[k]["x"]} for k in st0}
    accf = {"f_all": {k: [] for k in f0["f_all"]}}
    accfl = {lab: {k: [] for k in d} for lab, d in f0["f_loo"].items()}
    for _ in range(B):
        nb = rng.binomial(n, n0 / n).astype(float)
        fb, sb = estimate_generic(records, nb, **kw)
        for g in accf:
            for k in accf[g]:
                accf[g][k].append(fb[g].get(k, np.nan))
        for lab in accfl:
            for k in accfl[lab]:
                accfl[lab][k].append(fb["f_loo"].get(lab, {}).get(k, np.nan))
        for k in st0:
            for q in scal[k]:
                if q in sb.get(k, {}):
                    scal[k][q].append(sb[k][q])
            for m in accx[k]:
                if m in sb.get(k, {}).get("x", {}):
                    accx[k][m].append(sb[k]["x"][m])
    for g in accf:
        f0[g + "_err"] = {k: float(np.nanstd(v)) for k, v in accf[g].items()}
    f0["f_loo_err"] = {lab: {k: float(np.nanstd(v)) for k, v in d.items()} for lab, d in accfl.items()}
    for k, st in st0.items():
        for q, arr in scal[k].items():
            if arr:
                a = np.array(arr)
                st[q + "_err"] = float(np.std(a))
                st[q + "_ci68"] = [float(np.percentile(a, 16)), float(np.percentile(a, 84))]
        st["x_err"] = {m: float(np.std(v)) for m, v in accx[k].items() if v}
    return f0, st0


def mean_errors(states, truth, keys):
    out = {}
    for (sysn, lab), st in states.items():
        if st["role"] != "test" or st.get("theta_deg") is None:
            continue
        t = truth.get((sysn, lab), {})
        for q in keys:
            if q in st and "N" in t:
                out.setdefault(f"{sysn}_{q}", []).append(abs(st[q] - t["N"]))
    return {k: float(np.mean(v)) for k, v in out.items()}, {k: float(np.max(v)) for k, v in out.items()}


def werner_loo_class_values(z, recs, wmeta):
    """In-family analogue for Werner: the reference states are the Bell k-tuples themselves (same
    preparation circuit, known ideal SWAP value). Circuit of class c is corrected with f = mean of z/ideal over
    the representatives of the OTHER nonzero classes of the same (observable, k) (leave one class out); a class
    that is the only nonzero one (mu2, I2, I3, I4) uses its other representative (leave one representative out).
    Zero classes use the mean over all nonzero representatives. A multiplicative factor cannot remove an
    additive offset of the zero classes."""
    ideal = {c["id"]: c["value"] for c in wmeta["classes"]}
    groups = {}
    for i, r in enumerate(recs):
        if r["system"] == "W" and r["role"] == "wpat":
            groups.setdefault(r["moment"], []).append((i, r["class_id"]))
    vals, rule = {}, {}
    for mom, lst in groups.items():
        nz = [(i, c) for i, c in lst if abs(ideal[c]) > 1e-9]
        for i, c in lst:
            if abs(ideal[c]) > 1e-9:
                refs = [z[j] / ideal[c2] for j, c2 in nz if c2 != c]
                how = "LOCO"
                if not refs:
                    refs = [z[j] / ideal[c2] for j, c2 in nz if c2 == c and j != i]
                    how = "LORO"
            else:
                refs = [z[j] / ideal[c2] for j, c2 in nz]
                how = "all_nonzero"
            fi = float(np.mean(refs))
            vals.setdefault(c, []).append(z[i] / fi)
            rule[c] = how
    return {c: float(np.mean(v)) for c, v in vals.items()}, rule


def werner_curves_from_values(cv, wmeta, CW):
    mom = {}
    for k in (2, 3, 4):
        for obs in ("mu", "I"):
            tot = np.zeros_like(P_GRID)
            for c in wmeta["classes"]:
                if c["k"] == k and c["obs"] == obs:
                    tot = tot + cv[c["id"]] * CW[c["id"]]
            mom[f"{obs}{k}"] = tot
    C3 = mom["mu3"] - mom["I3"]
    C4 = mom["mu4"] - mom["I4"]
    N = np.array([newton_girard_negativity({2: mom["mu2"][j], 3: mom["mu3"][j], 4: mom["mu4"][j]}, 4)[0]
                  for j in range(len(P_GRID))])
    return dict(C3=C3, C4=C4, N=N, **mom)


def werner_analysis_loo(recs, tomo, plan, B=1000, seed=4321, readout=True, ckpt=None):
    """Werner with three routes: 'zmierzone' (f from |00>^k, |01>^k product tuples, every class measured),
    'loo_rodzina' (f from the Bell tuples, werner_loo_class_values), 'tomografia'. Bootstrap over shots and
    tomography counts, resumable: replica summaries are flushed to ckpt every 50 replicas."""
    import pickle
    import werner_circuits as W
    wmeta = plan["werner"]
    CW = _class_weights(wmeta)
    n = np.array([r["n"] for r in recs], int)
    n0 = np.array([r["n0"] for r in recs], float)
    keep_p = [0.0, 0.2, 1 / 3, 0.4, 0.5, 0.75, 1.0]
    idx = [int(np.argmin(np.abs(P_GRID - p))) for p in keep_p]
    band_idx = np.arange(0, len(P_GRID), 10)               # every 0.01 for figure bands

    def one(n0x, tcnt):
        f, _ = estimate(recs, n0x, readout=readout)
        z = ancilla_z(recs, n0x, readout)
        res = {}
        cur, cv = werner_curves(z, f, recs, wmeta, CW, "zmierzone")
        res["zmierzone"] = (cur, cv)
        cvl, rule = werner_loo_class_values(z, recs, wmeta)
        res["loo_rodzina"] = (werner_curves_from_values(cvl, wmeta, CW), cvl)
        rh = tomography(tomo, tcnt)
        res["tomografia"] = (werner_tomo_curves(rh), rh)
        return res, rule

    base, rule = one(n0, None)
    rng = np.random.default_rng(seed)
    done = []
    if ckpt and Path(ckpt).exists():
        st = pickle.load(open(ckpt, "rb"))
        if st.get("key") == (plan["plan_hash"], B, seed):
            done = st["reps"]
            print(f"  Werner bootstrap: resuming from replica {len(done)}")
    for b in range(B):
        nb = rng.binomial(n, n0 / n).astype(float)        # draws always made so the stream is reproducible
        tc = [rng.multinomial(int(t["counts4"].sum()), t["counts4"] / t["counts4"].sum()).astype(float) for t in tomo]
        if b < len(done):
            continue
        rb, _ = one(nb, tc)
        done.append({m: dict(pts={q: cur[q][idx] for q in ("C3", "C4", "N")},
                             band={q: cur[q][band_idx] for q in ("C3", "C4", "N")},
                             cls=(cv if m != "tomografia" else None),
                             summ=werner_summary(cur)) for m, (cur, cv) in rb.items()})
        if ckpt and (len(done) % 50 == 0 or len(done) == B):
            tmp = str(ckpt) + ".tmp"
            pickle.dump({"key": (plan["plan_hash"], B, seed), "reps": done}, open(tmp, "wb"))
            Path(tmp).replace(ckpt)
    truth = {q: np.array([moments_of(W.werner_rho(p), 2, 2)[q] for p in P_GRID]) for q in ("C3", "C4", "N")}
    out = {}
    for m, (cur, extra) in base.items():
        s = werner_summary(cur)
        tab = []
        for j, (jj, p) in enumerate(zip(idx, keep_p)):
            row = dict(p=round(float(P_GRID[jj]), 4))
            for q in ("C3", "C4", "N"):
                arr = np.array([d[m]["pts"][q][j] for d in done])
                row[q] = float(cur[q][jj]); row[q + "_err"] = float(np.std(arr)); row[q + "_true"] = float(truth[q][jj])
            tab.append(row)
        for key in ("p_cross_C3", "p_cross_C4", "p_cross_N"):
            arr = np.array([d[m]["summ"][key] for d in done], float)
            s[key + "_err"] = float(np.nanstd(arr))
            s[key + "_ci68"] = [float(np.nanpercentile(arr, 16)), float(np.nanpercentile(arr, 84))] if np.isfinite(arr).any() else None
        s["P_false_alarm_C3"] = float(np.mean([len(d[m]["summ"]["false_alarm_C3"]) > 0 for d in done]))
        s["P_false_alarm_C4"] = float(np.mean([len(d[m]["summ"]["false_alarm_C4"]) > 0 for d in done]))
        band = {q: dict(p=P_GRID[band_idx].tolist(), val=cur[q][band_idx].tolist(),
                        lo=np.percentile([d[m]["band"][q] for d in done], 16, axis=0).tolist(),
                        hi=np.percentile([d[m]["band"][q] for d in done], 84, axis=0).tolist(),
                        sd=np.std([d[m]["band"][q] for d in done], axis=0).tolist(),
                        true=truth[q][band_idx].tolist()) for q in ("C3", "C4", "N")}
        entry = dict(summary=s, table=tab, band=band)
        if m == "tomografia":
            entry["fidelity"] = {l: float(np.real(np.trace(extra[l] @ _bell_rho(l)))) for l in extra if l in W.BELL}
        else:
            entry["class_values"] = {str(k): v for k, v in extra.items()}
            entry["class_values_err"] = {str(k): float(np.std([d[m]["cls"][k] for d in done])) for k in extra}
        out[m] = entry
    z0 = ancilla_z(recs, n0, readout)
    craw = {}
    for i, r in enumerate(recs):
        if r["system"] == "W":
            craw[r["name"]] = dict(class_id=r["class_id"], role=r["role"], moment=r["moment"], z=float(z0[i]),
                                   z_err=float(math.sqrt(max(1 - z0[i] ** 2, 1e-6) / r["n"])), ideal=r["theory"])
    out["circuits"] = craw
    out["classes"] = [dict(id=c["id"], k=c["k"], obs=c["obs"], ideal=c["value"], members=len(c["members"]),
                           reps=c.get("reps"), loo_rule=rule.get(c["id"])) for c in wmeta["classes"]]
    out["truth"] = dict(p_cross_C3=1 / 3, p_cross_C4=(4 / 81) ** (1 / 3), p_cross_N=1 / 3)
    # contribution of the zero classes to C3 at p = 0 (all tuples weight 4^-k)
    zc = {}
    for mname in ("zmierzone", "loo_rodzina"):
        cv = base[mname][1]
        tot = 0.0
        for c in wmeta["classes"]:
            if c["k"] == 3 and abs(c["value"]) < 1e-9:
                sgn = 1 if c["obs"] == "mu" else -1
                tot += sgn * cv[c["id"]] * len(c["members"]) / 4 ** 3
        zc[mname] = float(tot)
    out["C3_p0_from_zero_classes"] = zc
    return out


VARIANTS = {   # name: (references, stage-1 estimator); the first one is the method of the paper
    "loo_mle": ("loo_rodzina", "mle_gauss"),
    "loo_srednia": ("loo_rodzina", "srednia"),
    "loo_binom": ("loo_rodzina", "mle_binom"),
    "produkty_mle": ("produkty", "mle_gauss"),
}


def run_loo(a, plan, recs, tomo, truth, jobs, missing):
    ro = not a.bez_odczytu
    n0 = np.array([r["n0"] for r in recs], float)
    sig = raw_sigma(recs, B=a.B, readout=ro)
    # 1. moment set for 2x3 from the pre-stated rule (point estimate, references only, paper's estimator)
    _, st_pt = estimate_generic(recs, n0, readout=ro, mode="loo_rodzina", how="mle_gauss", sig=sig)
    eps = relative_errors(st_pt)
    choice = choose_family_moments(eps)
    _, st_ptp = estimate_generic(recs, n0, readout=ro, mode="produkty", how="mle_gauss", sig=sig)
    eps_prod = relative_errors(st_ptp)
    print("eps (LOO):", {k: round(v, 3) for k, v in sorted(eps.items())}, "-> choice:", choice)
    res = {}
    for name, (mode, how) in VARIANTS.items():
        f_info, states = bootstrap_generic(recs, B=a.B, readout=ro, mode=mode, how=how, sig=sig, fam_choice=choice)
        allkeys = sorted({q for st in states.values() for q in st if q.startswith("N_")
                          and not q.endswith(("_err", "_ci68"))})
        me, mx = mean_errors(states, truth, allkeys)
        res[name] = dict(references=mode, estimator=how, f=f_info,
                         states=[dict(system=k[0], label=k[1], truth=truth.get(k), **v) for k, v in states.items()],
                         mean_abs_error=me, max_abs_error=mx)
        print(f"[{name}] mean |dN|:", {k: round(v, 3) for k, v in sorted(me.items())})
    # binomial vs Gaussian likelihood: difference in units of the bootstrap sigma (Gaussian variant)
    g = {(s_["system"], s_["label"]): s_ for s_ in res["loo_mle"]["states"]}
    cmp_ = {}
    for s_ in res["loo_binom"]["states"]:
        k = (s_["system"], s_["label"])
        for q in [q for q in s_ if q.startswith(("N_fam__", "C3", "C4", "N_NG")) and not q.endswith(("_err", "_ci68"))]:
            if q in g[k] and g[k].get(q + "_err", 0) > 0:
                cmp_[f"{k[0]}_{k[1]}_{q}"] = (s_[q] - g[k][q]) / g[k][q + "_err"]
    res["binom_vs_gauss_in_sigma"] = dict(max_abs=float(max(abs(v) for v in cmp_.values())),
                                          n_beyond_1sigma=int(sum(abs(v) > 1 for v in cmp_.values())),
                                          n=len(cmp_), values=cmp_)
    print("binom vs gauss: max |d|/sigma =", round(res["binom_vs_gauss_in_sigma"]["max_abs"], 2),
          ", >1 sigma:", res["binom_vs_gauss_in_sigma"]["n_beyond_1sigma"], "/", len(cmp_))
    # 2. preparation structure (2q gate counts per circuit, from the plan)
    prep = {}
    for c in plan["circuits"]:
        if c.get("system") in DIM:
            prep.setdefault(f"{c['system']}_{c['moment']}", {})[c["label"]] = dict(n2q=c["n2q"], d2q=c["d2q"])
    # 3. raw/theory ratio ranges: family vs product calibration states
    z = ancilla_z(recs, n0, ro)
    rr = {}
    for i, r in enumerate(recs):
        if r["system"] in DIM and r["role"] in ("test", "kal", "kal_spl") and r["theory"]:
            grp = "rodzina" if _is_family(r) else ("produkty" if r["role"] == "kal" else r["label"])
            rr.setdefault(f"{r['system']}_{r['moment']}", {}).setdefault(grp, []).append(float(z[i] / r["theory"]))
    ratio_ranges = {k: {g: [min(v), max(v)] for g, v in d.items()} for k, d in rr.items()}
    wer = werner_analysis_loo(recs, tomo, plan, B=a.B, readout=ro, ckpt=WORKDIR / "werner_boot_ckpt.pkl")
    for m in ("zmierzone", "loo_rodzina", "tomografia"):
        s = wer[m]["summary"]
        print(f"Werner [{m}]: C3 x {s['p_cross_C3']:.3f}+-{s['p_cross_C3_err']:.3f}, C4 x {s['p_cross_C4']:.3f}+-{s['p_cross_C4_err']:.3f}, "
              f"alarm C3 {s['false_alarm_C3']} P={s['P_false_alarm_C3']:.2f}")
    counts = dict(total=len(plan["circuits"]),
                  by_block={b: sum(1 for c in plan["circuits"] if c.get("system") == b) for b in ("22", "23", "W", "ro")},
                  mux=sum(1 for c in plan["circuits"] if c.get("kind") == "mux"),
                  n2q_range={k: [min(v2["n2q"] for v2 in d.values()), max(v2["n2q"] for v2 in d.values())] for k, d in prep.items()},
                  werner_n2q={c["name"]: c["n2q"] for c in plan["circuits"] if c.get("system") == "W"})
    hw = hardware_summary(plan, a.wyniki)
    out = dict(plan_hash=plan["plan_hash"], backend=plan["backend"], jobs=jobs, B=a.B, shots=sorted({r["n"] for r in recs}),
               hardware=hw,
               raw_sigma={r["name"]: float(sig[i]) for i, r in enumerate(recs)},
               readout_correction=ro, rule=dict(threshold=REL_ERR_RULE, eps_loo=eps, eps_products=eps_prod,
                                                  choice={k: list(v) for k, v in choice.items()}),
               calibration=res, prep_2q=prep, ratio_ranges=ratio_ranges, circuit_counts=counts,
               missing_circuits=missing, werner=wer)
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print("written", a.out)


def hardware_summary(plan, wyniki_dir):
    """Medians of the backend calibration snapshot over the physical qubits / CZ pairs used by the plan, QPU usage."""
    used = set()
    for c in plan["circuits"]:
        used |= set(c.get("layout") or [])
        for tm in c.get("tiles") or []:
            used |= set(tm["phys"])
    out = {}
    for fn in glob.glob(str(Path(wyniki_dir) / "calibration_*.json")):
        d = json.load(open(fn))
        q = {int(k): v for k, v in d["qubits"].items() if int(k) in used}
        cz = [g["params"]["gate_error"] for g in d["gates"] if g["gate"] == plan.get("gate_2q", "cz")
              and len(g["qubits"]) == 2 and set(g["qubits"]) <= used and g["params"].get("gate_error") is not None]
        out = dict(snapshot=d["last_update_date"], n_qubits_used=len(q),
                   T1_median_us=float(np.median([v["T1"] for v in q.values() if v.get("T1")])),
                   T2_median_us=float(np.median([v["T2"] for v in q.values() if v.get("T2")])),
                   readout_error_median=float(np.median([v["readout_error"] for v in q.values()])),
                   cz_error_median=float(np.median(cz)), n_cz_pairs=len(cz))
    for fn in glob.glob(str(Path(wyniki_dir) / "*.json")):
        d = json.load(open(fn))
        if d.get("plan_hash") == plan["plan_hash"] and "usage_seconds" in d and "job_id" in d:
            out["usage_seconds"] = d["usage_seconds"]; out["created"] = d["created"]
    return out


# ----------------------------------------------------------------------------- main
CALIBRATIONS = {"products": "produkty", "loo_family": "loo_rodzina", "ng_variants": "ng_warianty", "pseudo_pure": "pseudoczysty"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", help="plan JSON of the job (data/hardware/<job>/plan_*.json)")
    ap.add_argument("--results", dest="wyniki", help="directory with the counts_<job>.json and calibration_*.json files")
    ap.add_argument("--out")
    ap.add_argument("-B", type=int, default=1000)
    ap.add_argument("--no-readout-correction", dest="bez_odczytu", action="store_true", help="no ancilla readout correction")
    ap.add_argument("--with-entangled-calibration", dest="kal_spl", action="store_true",
                    help="also use the entangled calibration state (role kal_spl) to fit f (default: products only)")
    ap.add_argument("--calibration", choices=list(CALIBRATIONS), default="products",
                    help="products (default, f_k from product states) or loo_family (in-family leave-one-out f_k, "
                         "plus product contrast and Werner LOO; needs --out) or ng_variants (model-free Newton-Girard "
                         "variants on the loo_family moments: spectral MLE with certified interval, truncated NG, "
                         "moment lower bounds; see ng_variants.py; needs --out) or pseudo_pure (joint MLE of "
                         "(theta, eps) of (1-eps)|psi(theta)><psi(theta)| + eps I/D to mu_k and I_k, LOO and product "
                         "calibration; adds key 'pseudoczysty' to --out; see pseudo_pure_mle.py)")
    a = ap.parse_args()
    a.kalibracja = CALIBRATIONS[a.calibration]
    a.md_dopisz = None
    if not (a.plan and a.wyniki):
        ap.error("--plan and --results required")
    plan, recs, tomo, truth, jobs = load_plan_results(a.plan, a.wyniki)
    if not recs:
        raise SystemExit("ERROR: no results matching the plan (plan_hash)")
    expected = {c["name"] for c in plan["circuits"]}
    got = {r["name"] for r in recs} | {t["name"] for t in tomo}
    missing = sorted(expected - got)
    print(f"circuits: {len(got)}/{len(expected)} measured; missing: {len(missing)}")
    if missing:
        print("  WARNING incomplete: " + ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else ""))
    if a.kalibracja == "pseudoczysty":
        if not a.out:
            ap.error("--calibration pseudo_pure needs --out (the key 'pseudoczysty' is added to that json)")
        import pseudo_pure_mle
        pseudo_pure_mle.run_hw(a, plan, recs, truth, jobs, missing)
        return
    if a.kalibracja == "ng_warianty":
        if not a.out:
            ap.error("--calibration ng_variants needs --out")
        import ng_variants
        ng_variants.run_hw(a, plan, recs, truth, jobs, missing)
        return
    if a.kalibracja == "loo_rodzina":
        if not a.out:
            ap.error("--calibration loo_family needs --out")
        run_loo(a, plan, recs, tomo, truth, jobs, missing)
        return
    roles = ("kal", "kal_spl") if a.kal_spl else ("kal",)
    f_out, states = bootstrap(recs, B=a.B, readout=not a.bez_odczytu, kal_roles=roles)
    txt, mean_err = summarize(f_out, states, truth, header=f"plan {plan['plan_hash'][:12]} backend {plan['backend']}")
    print(txt)
    wer = None
    if plan.get("werner") and any(r["system"] == "W" for r in recs):
        wer = werner_analysis(recs, tomo, plan, B=a.B, readout=not a.bez_odczytu)
        for m in ("zmierzone", "jak_w_pracy", "tomografia"):
            if m in wer:
                s = wer[m]["summary"]
                print(f"Werner [{m}]: p_cross C3 = {s['p_cross_C3']:.3f} +- {s['p_cross_C3_err']:.3f} (theory 1/3), "
                      f"C4 = {s['p_cross_C4']:.3f} +- {s['p_cross_C4_err']:.3f} (0.367), N>0 from {s['p_cross_N']:.3f}; "
                      f"false alarms of C3 for p<=1/3: {s['false_alarm_C3']} (P_boot={s['P_false_alarm_C3']:.2f})")
                for row in wer[m]["table"]:
                    print("   p={p:.3f}  C3={C3:+.4f}+-{C3_err:.4f} ({C3_true:+.4f})  C4={C4:+.4f}+-{C4_err:.4f} ({C4_true:+.4f})  "
                          "N={N:.4f}+-{N_err:.4f} ({N_true:.4f})".format(**row))
    if a.out:
        shots = {r["name"]: r["n"] for r in recs}
        out = dict(plan_hash=plan["plan_hash"], backend=plan["backend"], jobs=jobs, B=a.B,
                   readout_correction=not a.bez_odczytu, calibration_roles=list(roles),
                   calibration_states=plan.get("calibration_set"), f=f_out, mean_abs_error=mean_err,
                   missing_circuits=missing, werner=wer,
                   states=[dict(system=k[0], label=k[1], truth=truth.get(k), **v) for k, v in states.items()],
                   shots=shots)
        json.dump(out, open(a.out, "w"), indent=1, default=float)
        print("written", a.out)


if __name__ == "__main__":
    main()
