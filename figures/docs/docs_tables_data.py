#!/usr/bin/env python3
"""Data layer of the figures of docs/additional_results.pdf that display tables of the hardware analysis.
Reads the CSV tables in data/tables/ and writes (compute-if-missing; ``--recompute`` forces):
  figures/data/docs_hardware_tables.npz     pseudo-pure MLE (no DD / DD), chirality corrections, calibration transfer,
                                            Werner thresholds (no DD / DD), three-copy demonstration scan;
  figures/data/docs_calibration_tables.npz  degradation factors, model-free bounds, 2x2 moments, DD factors and bounds,
                                            control states, A/B test of DD, interval coverage, damping.
The CSV files hold the numbers exactly as printed in the document."""
import csv, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from repo_paths import inp, fig_inp, fig_out
NAN = float("nan")


def read(name):
    with open(inp("tables", name), newline="") as f:
        r = list(csv.reader(f))
    return r[0], r[1:]


# ------------------------------------------------------------------ hardware tables (labels in LaTeX form)
def tex_system(s):
    return r"$2{\times}%s$" % s.split("x")[1]


def tex_state(s):
    m = re.fullmatch(r"theta = (\d+) deg", s)
    if m:
        return r"$\theta = %s^\circ$" % m.group(1)
    m = re.fullmatch(r"\|(Phi|Psi)\^([+-])>", s)
    if m:
        return r"$|\%s^%s\rangle$" % (m.group(1), m.group(2))
    return s


def tex_X(s):
    return r"$\mu_%s$" % s[3:] if s.startswith("mu_") else r"$%s$" % s


def table(D, key, csvname, labels):
    """labels: {column: converter}; every other base column becomes key_<name> (and key_<name>_2 for the second number
    of a pair: +- s.d., interval, chi2/dof)."""
    hdr, rows = read(csvname)
    num = lambda c: float(c) if c.strip() != "" else NAN
    cols = list(hdr); i = 0
    while i < len(cols):
        n = cols[i]
        if n in labels:
            D[f"{key}_{n}"] = np.array([labels[n](r[i]) for r in rows]); i += 1; continue
        for a, b in (("", "_sd"), ("_lo", "_hi"), ("_chi2", "_dof")):
            base = n[:len(n) - len(a)] if a else n
            if n.endswith(a) and i + 1 < len(cols) and cols[i + 1] == base + b:
                D[f"{key}_{base}"] = np.array([num(r[i]) for r in rows]); D[f"{key}_{base}_2"] = np.array([num(r[i + 1]) for r in rows])
                i += 2; break
        else:
            D[f"{key}_{n}"] = np.array([num(r[i]) for r in rows]); i += 1


def hardware_tables():
    D = {}
    L2 = {"system": tex_system, "state": tex_state}
    table(D, "pp", "pseudo_pure_mle_noDD.csv", L2)
    table(D, "c34", "chirality_corrections_noDD.csv", L2)
    table(D, "tr", "calibration_transfer_noDD.csv", {"system": tex_system, "X": tex_X})
    table(D, "wn", "werner_noDD.csv", {"calib": str})
    table(D, "wd", "werner_DD.csv", {"calib": str})
    table(D, "dp", "pseudo_pure_mle_DD.csv", L2)
    table(D, "ds", "three_copy_demo_scan.csv", {})
    return D


# ------------------------------------------------------------------ calibration tables (plain-text labels)
def num(s):
    m = re.match(r"^(-?[\d.]+)", s.strip())
    return float(m.group(1)) if m else NAN


def pm(s):
    m = re.match(r"^(-?[\d.]+)\s*\+-\s*([\d.]+)$", s.strip())
    return (float(m.group(1)), float(m.group(2))) if m else (num(s), NAN)


def rng(s):
    m = re.match(r"^(-?[\d.]+)--(-?[\d.]+)$", s.strip())
    return (float(m.group(1)), float(m.group(2))) if m else (NAN, NAN)


def frac(s):
    m = re.match(r"^(\d+)/(\d+)$", s.strip())
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def interval(s):
    m = re.match(r"^\[(-?[\d.]+),\s*(-?[\d.]+)\]$", s.strip())
    return (float(m.group(1)), float(m.group(2))) if m else (NAN, NAN)


def calibration_tables():
    D = {}
    s12 = lambda c: 1 if "2x2" in c else 2
    get = lambda name: read(name)[1]
    r = get("tab_fk.csv")
    D["fk_sys"] = np.array([s12(c[0]) for c in r]); D["fk_X"] = np.array([c[1] for c in r])
    for i, k in ((2, "fam"), (3, "prod")):
        v = np.array([pm(c[i]) for c in r]); D[f"fk_f_{k}"] = v[:, 0]; D[f"fk_f_{k}_err"] = v[:, 1]
    for i, k in ((4, "fam"), (5, "prod")):
        D[f"fk_r_{k}"] = np.array([rng(c[i]) for c in r])
    D["fk_eps"] = np.array([num(c[6]) for c in r])
    r = get("tab_modelfree.csv")
    D["mf_sys"] = np.array([s12(c[0]) for c in r]); D["mf_state"] = np.array([c[1] for c in r])
    D["mf_ideal"] = np.array([num(c[2]) for c in r]); D["mf_lb"] = np.array([num(c[3]) for c in r])
    v = np.array([pm(c[4]) for c in r]); D["mf_ng"], D["mf_ng_err"] = v[:, 0], v[:, 1]
    v = np.array([pm(c[5]) for c in r]); D["mf_prod"], D["mf_prod_err"] = v[:, 0], v[:, 1]
    r = get("tab_moments22.csv")
    D["m22_state"] = np.array([c[0] for c in r])
    for j, k in enumerate(("mu2", "mu3", "mu4", "I3", "I4"), start=1):
        v = np.array([pm(c[j]) for c in r]); D[f"m22_{k}"], D[f"m22_{k}_err"] = v[:, 0], v[:, 1]
    r = get("tab_dd_fk.csv")
    D["df_sys"] = np.array([s12(c[0]) for c in r]); D["df_X"] = np.array([c[1] for c in r])
    for i, k in ((2, "nodd"), (3, "dd")):
        v = np.array([pm(c[i]) for c in r]); D[f"df_f_{k}"], D[f"df_f_{k}_err"] = v[:, 0], v[:, 1]
    D["df_gap_nodd"] = np.array([num(c[4]) for c in r]); D["df_gap_dd"] = np.array([num(c[5]) for c in r])
    r = get("tab_dd_modelfree.csv")
    D["dm_state"] = np.array([c[0] for c in r]); D["dm_ideal"] = np.array([num(c[1]) for c in r])
    D["dm_lb5"] = np.array([num(c[2]) for c in r]); D["dm_lb6"] = np.array([num(c[3]) for c in r])
    v = np.array([pm(c[4]) for c in r]); D["dm_sp"], D["dm_sp_err"] = v[:, 0], v[:, 1]
    D["dm_int"] = np.array([interval(c[5]) for c in r])
    v = np.array([pm(c[6]) for c in r]); D["dm_ng"], D["dm_ng_err"] = v[:, 0], v[:, 1]
    r = get("tab_dd_controls.csv")
    D["dc_run"] = np.array([c[0] for c in r]); D["dc_sys"] = np.array([c[1] for c in r]); D["dc_prep"] = np.array([c[2] for c in r])
    v = np.array([pm(c[3]) for c in r]); D["dc_N"], D["dc_N_err"] = v[:, 0], v[:, 1]
    D["dc_int"] = np.array([interval(c[4]) for c in r])
    D["dc_chi2"] = np.array([[float(x) for x in c[5].split("/")] for c in r])
    D["dc_crit95"] = np.array([c[6] == "yes" for c in r]); D["dc_crit_test"] = np.array([c[7] == "yes" for c in r])
    r = get("tab_dd_ab.csv")
    D["ab_stat"] = np.array([c[0] for c in r])
    for i, k in ((1, "A"), (2, "B"), (3, "diff")):
        v = np.array([pm(c[i]) for c in r]); D[f"ab_{k}"], D[f"ab_{k}_err"] = v[:, 0], v[:, 1]
    r = get("tab_dd_coverage.csv")
    D["cv_label"] = np.array([c[0] for c in r])
    D["cv_nodd"] = np.array([frac(c[1]) for c in r]); D["cv_dd"] = np.array([frac(c[2]) for c in r])
    r = get("tab_damping.csv")
    D["dp_gamma"] = np.array([num(c[0]) for c in r]); D["dp_sin"] = np.array([num(c[1]) for c in r])
    D["dp_ent"] = np.array([num(c[2]) for c in r]); D["dp_c3"] = np.array([num(c[3]) for c in r]); D["dp_oppt"] = np.array([num(c[4]) for c in r])
    D["dp_width"] = np.array([num(c[5]) for c in r]); D["dp_range"] = np.array([rng(c[6]) for c in r])
    return D


def load(name, builder):
    p = fig_inp("data", name)
    if p.exists() and "--recompute" not in sys.argv:
        return np.load(p)
    np.savez(fig_out("data", name), **builder()); print("wrote", fig_out("data", name))
    return np.load(fig_out("data", name))


def hardware():
    return load("docs_hardware_tables.npz", hardware_tables)


def calibration():
    return load("docs_calibration_tables.npz", calibration_tables)


if __name__ == "__main__":
    hardware(); calibration()
