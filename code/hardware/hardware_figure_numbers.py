#!/usr/bin/env python
"""Data layer of the hardware results: collects every number of the hardware section (run with DD, K1, and run without
DD, K0) from the processed outputs and recomputes the per-state rows of the control-calibration fits (K0/K3 leave-one-out
on the data with DD) with control_test.py.

Inputs (read only): data/processed/comparison_noDD_DD/{K0,K1}/{loo,ng,control,additions,summary}.json, details.json,
  reproducibility_dd_ab.json, {K0,K1}/plan_core.json + results_core/; data/hardware/davrueql7guc73cfdvu0/plan_DD.json;
  data/processed/dd_ab_test/analysis_davona84oijs73e7ufdg.json; data/processed/ng23_dd/ng23_dd_part.json;
  data/processed/noDD_estimators/control_selection_rule.json (selection rule fixed before the run with DD).
Outputs: data/processed/hardware_figure_layer/dd_numbers.json (values + per-state rows) and hardware_results_dd.npz
  (input of figure 5, panels a-c). With $REPRO_OUTPUT set, both go there.
Checks (an error stops the script): the per-state LOO K0/K3 fits reproduce the summaries in K1/control.json; the DD
coverage computed from the plan is 93 %.
Usage (from the repository root): python code/hardware/hardware_figure_numbers.py   (~25 s)
"""
import sys

sys.dont_write_bytecode = True
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/
from repo_paths import data, inp, out as out_path  # noqa: E402
import moments_estimators as P  # noqa: E402
import control_test as K  # noqa: E402

JOB_DD, JOB_NODD, JOB_AB = "davrueql7guc73cfdvu0", "davcatil7guc73celmfg", "davona84oijs73e7ufdg"
COMP = ("processed", "comparison_noDD_DD")


def por(*p):
    return inp(*COMP, *p)


def fail(m):
    raise SystemExit("ERROR: " + m)


def jl(p):
    return json.load(open(p))


def loo_rows(Z):
    """K.loo_all (K0, K3) per state, exactly the recipe of compare_noDD_DD.run_kontrola."""
    plan, recs, tomo, truth, jobs = P.load_plan_results(str(por(Z, "plan_core.json")), str(por(Z, "results_core")))
    feats = {m["name"]: dict(n2q=float(m.get("n2q", 0)), esp_log=0.0, idle_T2=0.0) for m in plan["circuits"]}
    nonctl = [r for r in recs if r["role"] != "kal_spl"]
    n0 = np.array([r["n0"] for r in nonctl], float)
    sig = P.raw_sigma(nonctl, B=1000, readout=True)
    S = K.build(nonctl, truth, feats)
    res = K.loo_all(S, P.ancilla_z(nonctl, n0, True), sig, methods=["K0", "K3"])
    ref = jl(por(Z, "control.json"))["loo"]
    for k, v in res.items():
        for q in ("chi2", "mean_abs_dN", "cover68", "cover95"):
            if abs(v["summary"][q] - ref[k][q]) > 1e-9:
                fail(f"{Z} {k} {q}: {v['summary'][q]} != {ref[k][q]}")
    return {k: v["rows"] for k, v in res.items()}, {k: v["summary"] for k, v in res.items()}


def main():
    V = {}
    L = {Z: jl(por(Z, "loo.json")) for Z in ("K0", "K1")}
    NGJ = {Z: jl(por(Z, "ng.json")) for Z in ("K0", "K1")}
    KO = {Z: jl(por(Z, "control.json")) for Z in ("K0", "K1")}
    SUM = {Z: jl(por(Z, "summary.json")) for Z in ("K0", "K1")}
    DOD = jl(por("K1", "additions.json"))
    SZ = jl(por("details.json"))
    REP = jl(por("reproducibility_dd_ab.json"))
    AB = jl(inp("processed", "dd_ab_test", f"analysis_{JOB_AB}.json"))
    NG23P = inp("processed", "ng23_dd", "ng23_dd_part.json")    # Newton-Girard 2x3 with DD, part 1 (used by the paper)
    NG23 = jl(NG23P)
    V["ng23_source"] = NG23P.name
    WYB = jl(inp("processed", "noDD_estimators", "control_selection_rule.json"))
    PLAN = jl(data("hardware", JOB_DD, "plan_DD.json"))
    if (WYB["22"]["adopted"], WYB["23"]["adopted"]) != ("K0", "K3"):
        fail("selection rule: expected 2x2 K0, 2x3 K3")
    if list(L["K1"]["jobs"]) != [JOB_DD] or list(L["K0"]["jobs"]) != [JOB_NODD]:
        fail("job ids")
    # ---------------------------------------------------------------- job and DD protocol
    hw = {Z: SUM[Z]["hardware"] for Z in ("K0", "K1")}
    V["job"] = dict(dd=JOB_DD, nodd=JOB_NODD, ab=JOB_AB, n_dd=PLAN["n_circuits"], shots=PLAN["shots"], qpu_dd=hw["K1"]["usage_seconds"],
                    qpu_nodd=hw["K0"]["usage_seconds"], n_nodd=L["K0"]["circuit_counts"]["total"], hw=hw)
    A = sum(m.get("idle_A_dt", 0) for m in PLAN["circuits"]); B = sum(m.get("idle_B_dt", 0) for m in PLAN["circuits"])
    V["dd"] = dict(coverage=1 - B / A, idle_us=A * PLAN["dd"]["dt"] * 1e6, idle_left_us=B * PLAN["dd"]["dt"] * 1e6,
                   blocks=sum(m.get("n_dd_blocks", 0) for m in PLAN["circuits"]), tau_min_ns=PLAN["dd"]["tau_min_dt"] * PLAN["dd"]["dt"] * 1e9,
                   n_core=sum(1 for m in PLAN["circuits"] if m.get("blok", "rdzen") == "rdzen"),
                   n_extra=sum(1 for m in PLAN["circuits"] if m.get("blok", "rdzen") != "rdzen"),
                   n_extra_ctrl=sum(1 for m in PLAN["circuits"] if m["label"] == "kalspl01_th075"),
                   n_extra_roD=sum(1 for m in PLAN["circuits"] if m["kind"] == "roD"),
                   n_extra_prod=sum(1 for m in PLAN["circuits"] if m.get("blok") == "dodatek" and m["label"] in ("kal_0_0", "kal_1_0")),
                   runtime_dd=PLAN["runtime_options"]["dynamical_decoupling"], twirl=PLAN["runtime_options"]["twirling_gates"])
    if not (0.925 < V["dd"]["coverage"] < 0.935 and V["dd"]["tau_min_ns"] == 256.0):
        fail(f"DD coverage {V['dd']}")
    # ---------------------------------------------------------------- f_k, transfer gap
    V["f"] = {Z: dict(f=SUM[Z]["f_k"], err=SUM[Z]["f_k_err"], rule=SUM[Z]["regula_momentow"]) for Z in ("K0", "K1")}
    V["gap"] = {Z: SZ[Z]["luka_przenoszenia_23"] for Z in ("K0", "K1")}
    V["ratio_ranges"] = {Z: {k: L[Z]["ratio_ranges"][k] for k in ("23_mu3", "22_D2")} for Z in ("K0", "K1")}
    # ---------------------------------------------------------------- pseudo-pure (2x2: pseudo-pure MLE 'loo'; 2x3 plain and K3)
    rows, summ = {}, {}
    for Z in ("K0", "K1"):
        rows[Z], summ[Z] = loo_rows(Z)
    pp = {}
    for Z in ("K0", "K1"):
        pp[Z] = {}
        for st in L[Z]["pseudoczysty"]["states"]:
            pp[Z][(st["calibration"], st["system"], st["label"])] = st
    V["pp"] = {}
    for Z in ("K0", "K1"):
        d = {}
        for cal in ("loo", "produkty"):
            for sysn in ("22", "23"):
                fam = sorted([s for k, s in pp[Z].items() if k[0] == cal and k[1] == sysn and k[2].startswith("psi_th")], key=lambda s: s["theta_true"])
                d[f"{cal}|{sysn}"] = [dict(label=s["label"], theta=s["theta_true"], N_true=s["truth"]["N"], N=s["fit"]["N_mixed"],
                                           sd=s["boot"]["N_mixed"]["sd"], ci68=s["fit"]["N_mixed_ci68_profile"], th=s["fit"]["theta_deg"],
                                           eps=s["fit"]["eps"], chi2=s["fit"]["chi2"], dof=s["fit"]["dof"], Npure=s["fit"]["N_pure"],
                                           lo95_scaled=s["fit"]["N_mixed_lo95_scaled"], lo95_profile=s["fit"]["N_mixed_lo95_profile"],
                                           ci68_scaled=s["fit"]["N_mixed_ci68_scaled"]) for s in fam]
        bell = [pp[Z][("loo", "22", "bell_" + b)] for b in ("phi_plus", "phi_minus", "psi_plus", "psi_minus")]
        d["bell"] = [dict(label=b["label"], N=b["fit"]["N_mixed"], sd=b["boot"]["N_mixed"]["sd"], eps=b["fit"]["eps"], th=b["fit"]["theta_deg"],
                          ci68=b["fit"]["N_mixed_ci68_profile"], chi2=b["fit"]["chi2"], dof=b["fit"]["dof"]) for b in bell]
        c = pp[Z][("loo", "22", "kalspl_th075")]
        d["ctl22"] = dict(N=c["fit"]["N_mixed"], sd=c["boot"]["N_mixed"]["sd"], th=c["fit"]["theta_deg"], eps=c["fit"]["eps"],
                          chi2=c["fit"]["chi2"], dof=c["fit"]["dof"], N_true=c["truth"]["N"], ci68=c["fit"]["N_mixed_ci68_profile"])
        c = pp[Z][("loo", "23", "kalspl_th075")]
        d["ctl23_plain"] = dict(N=c["fit"]["N_mixed"], sd=c["boot"]["N_mixed"]["sd"], chi2=c["fit"]["chi2"], dof=c["fit"]["dof"])
        d["summary"] = L[Z]["pseudoczysty"]["summary"]
        V["pp"][Z] = d
    # K3 (2x3) and K0 rows, bootstrap sd from control.json 'bootstrap'
    V["K"] = {}
    for Z in ("K0", "K1"):
        bs = KO[Z]["bootstrap"]
        out = {}
        for key in ("22|K0", "23|K0", "23|K3"):
            rr = []
            for r in rows[Z][key]:
                fit = r["fit"]
                th = int(r["label"][-3:]) if r["label"].startswith("psi_th") else None
                rr.append(dict(label=r["label"], kind=r["kind"], theta=th, N_true=r["N_true"], N=fit["N_mixed"], ci68=fit["N_mixed_ci68_profile"],
                               ci95=fit["N_mixed_ci95_profile"], lo95=fit["N_mixed_lo95_profile"], th=fit["theta_deg"], eps=fit["eps"],
                               chi2=fit["chi2"], dof=fit["dof"], Npure=fit["N_pure"],
                               sd=bs.get(f"{key}|{r['label']}", {}).get("N_mixed", {}).get("sd")))
            out[key] = dict(rows=rr, summary=summ[Z][key])
        V["K"][Z] = out
    # ---------------------------------------------------------------- controls
    V["ctl"] = {}
    for Z in ("K0", "K1"):
        V["ctl"][Z] = {k: dict(N=v["N"], ci95=v["ci95"], ci68=v["ci68"], chi2=v["chi2"], dof=v["dof"], th=v["theta"], eps=v["eps"],
                               covered95=v["covered95"], sd=KO[Z]["bootstrap"].get(f"{k}|kalspl_th075", {}).get("N_mixed", {}).get("sd"))
                       for k, v in KO[Z]["kontrola"].items()}
    kn = DOD["kontrola_nowa"]
    V["ctl_new"] = {k: dict(N=v["N"], ci95=v["ci95"], ci68=v["ci68"], chi2=v["chi2"], dof=v["dof"], th=v["theta"], eps=v["eps"],
                            covered95=v["covered95"], N_true=v["N_true"], sd=kn["bootstrap"][f"{k}|kalspl01_th075"]["N_mixed"]["sd"])
                    for k, v in kn["kontrola"].items()}
    c = V["ctl_new"]["23|K3"]
    V["ctl_new_P2"] = dict(dN=abs(c["N"] - c["N_true"]), thr=2 * c["sd"] + 0.01, chi2dof=c["chi2"] / c["dof"],
                           passes=bool(abs(c["N"] - c["N_true"]) < 2 * c["sd"] + 0.01 and c["chi2"] / c["dof"] < 3))
    V["ctl_new_main"] = dict(covered95=c["covered95"], miss=c["N_true"] - c["ci95"][1])
    # ---------------------------------------------------------------- model-free (part 1) and NG
    st = {s["label"]: s for s in NG23["states"]}
    V["mf"] = dict(states={lab: dict(theta=s["theta_deg"], N_true=s["truth"]["N"], role=s["role"],
                                     **{q: s["est"][q]["value"] for q in ("NG6.N", "A_spec.N", "A_spec.lo68", "A_spec.hi68", "A_spec.lo95",
                                                                          "C_lo_2345.lo", "C_lo_23456.lo", "C_lo_234.lo", "B_spec4.N", "A_spec.chi2_min")},
                                     NG6_err=s["est"]["NG6.N"]["err"], A_err=s["est"]["A_spec.N"]["err"]) for lab, s in st.items()},
                   summary=NG23["summary"], mc=NG23["mc"], diag_dd=NG23["diagnosis_dd"], diag_nodd=NG23["diagnosis_noDD"])
    V["ng"] = {Z: NGJ[Z]["summary"] for Z in ("K0", "K1")}
    V["ng22"] = {Z: {s["label"]: {q: s["est"][q]["value"] for q in ("NG4.N", "C_lo_234.lo", "A_spec.N") if q in s["est"]}
                     for s in NGJ[Z]["states"] if s["system"] == "22"} for Z in ("K0", "K1")}
    V["ng_nodd_23"] = {s["label"]: {q: s["est"][q]["value"] for q in ("NG6.N", "C_lo_2345.lo", "A_spec.N", "A_spec.lo95")}
                       for s in NGJ["K0"]["states"] if s["system"] == "23"}
    # ---------------------------------------------------------------- C3/C4 (2x2, loo_mle), Werner
    V["c34"] = {}
    for Z in ("K0", "K1"):
        S_ = L[Z]["calibration"]["loo_mle"]["states"]
        fam = sorted([s for s in S_ if s["system"] == "22" and s["role"] == "test" and s.get("theta_deg") is not None], key=lambda s: s["theta_deg"])
        bell = [s for s in S_ if s["system"] == "22" and s["label"].startswith("bell_")]
        V["c34"][Z] = dict(theta=[s["theta_deg"] for s in fam], C3=[s["C3"] for s in fam], C4=[s["C4"] for s in fam],
                           C3err=[s["C3_err"] for s in fam], C4err=[s["C4_err"] for s in fam],
                           mad3=float(np.mean([abs(s["C3"] - s["truth"]["C3"]) for s in fam])),
                           mad4=float(np.mean([abs(s["C4"] - s["truth"]["C4"]) for s in fam])),
                           bellC3=[min(b["C3"] for b in bell), max(b["C3"] for b in bell)],
                           bellC4=[min(b["C4"] for b in bell), max(b["C4"] for b in bell)])
    V["werner"] = {}
    for Z in ("K0", "K1"):
        Wr = L[Z]["werner"]
        wc = Wr["circuits"]
        V["werner"][Z] = {m: dict(summary={q: Wr[m]["summary"][q] for q in ("p_cross_C3", "p_cross_C3_err", "p_cross_C4", "p_cross_C4_err",
                                                                         "false_alarm_C3", "P_false_alarm_C3", "P_false_alarm_C4")},
                                  C3_0=Wr[m]["table"][0]["C3"], C3_0_err=Wr[m]["table"][0]["C3_err"])
                          for m in ("zmierzone", "loo_rodzina", "tomografia")}
        if Wr["zmierzone"]["table"][0]["p"] != 0:
            fail("Werner table[0] p != 0")
        V["werner"][Z]["zero_offset"] = Wr["C3_p0_from_zero_classes"]["zmierzone"]
        V["werner"][Z]["zero_max"] = max(abs(c["z"]) for c in wc.values() if c["role"] == "wpat" and abs(c["ideal"]) < 1e-9)
        V["werner"][Z]["fid"] = [min(Wr["tomografia"]["fidelity"].values()), max(Wr["tomografia"]["fidelity"].values())]
        V["werner"][Z]["band"] = {q: Wr["zmierzone"]["band"][q] for q in ("C3", "C4")}
    # ---------------------------------------------------------------- A/B test, reproducibility, D2 readout
    V["ab"] = dict(point={k: AB["point"][k] for k in AB["point"]}, sigma={k: AB["sigma"][k] for k in AB["sigma"]}, verdict=AB["verdict"])
    V["rep"] = {k: dict({q: REP[k][q] for q in ("n", "chi2_dof", "mean_dz", "sd_dz")},
                        after_family_normalisation=REP[k]["po_normalizacji_rodzina"]) for k in ("A", "B")}
    V["d2ro"] = dict(m22=DOD["d2_korekta_srednia_22"], m23=DOD["d2_korekta_srednia_23"])
    V["prod_extra_mu3"] = {k: v for k, v in DOD["stosunki_23"]["mu3"].items()}
    V["control_K_summary"] = {Z: SUM[Z]["kontrola_K"] for Z in ("K0", "K1")}
    OUT = out_path("processed", "hardware_figure_layer", "dd_numbers.json")
    json.dump(V, open(OUT, "w"), indent=1, default=float)
    print("written", OUT)
    # ---------------------------------------------------------------- figure npz (panel a: 2x2 pp loo, 2x3 K3; lower bounds; b; c)
    d = {}
    f22 = V["pp"]["K1"]["loo|22"]
    d["n22_theta"] = np.array([s["theta"] for s in f22], float); d["n22_N"] = np.array([s["N"] for s in f22])
    d["n22_lo"] = np.array([s["ci68"][0] for s in f22]); d["n22_hi"] = np.array([s["ci68"][1] for s in f22])
    th_ctl = math.degrees(math.asin(2 * V["pp"]["K1"]["ctl22"]["N_true"]))
    c = V["pp"]["K1"]["ctl22"]
    d["n22_ctl"] = np.array([th_ctl, c["N"], *c["ci68"], c["N_true"]])
    k3 = sorted([r for r in V["K"]["K1"]["23|K3"]["rows"] if r["kind"] == "fam"], key=lambda r: r["theta"])
    d["n23_theta"] = np.array([r["theta"] for r in k3], float); d["n23_N"] = np.array([r["N"] for r in k3])
    d["n23_lo"] = np.array([r["ci68"][0] for r in k3]); d["n23_hi"] = np.array([r["ci68"][1] for r in k3])
    cn = V["ctl_new"]["23|K3"]
    d["n23_ctl"] = np.array([th_ctl, cn["N"], *cn["ci68"], cn["N_true"]])
    fam = sorted([s for s in V["mf"]["states"].values() if s["role"] == "test" and s["theta"] is not None], key=lambda s: s["theta"])
    d["lb_23_theta"] = np.array([s["theta"] for s in fam], float)
    d["lb_23_N"] = np.array([s["C_lo_2345.lo"] for s in fam])
    d["lb_23_ctl"] = np.array([V["mf"]["states"]["kalspl01_th075"]["C_lo_2345.lo"]])
    for Z, tag in (("K1", "dd"), ("K0", "nodd")):
        c34 = V["c34"][Z]
        d[f"c34_{tag}_theta"] = np.array(c34["theta"], float)
        for q in ("C3", "C4", "C3err", "C4err"):
            d[f"c34_{tag}_{q}"] = np.array(c34[q])
        for q in ("C3", "C4"):
            b = V["werner"][Z]["band"][q]
            d[f"W_{tag}_{q}_p"] = np.array(b["p"]); d[f"W_{tag}_{q}"] = np.array(b["val"])
            d[f"W_{tag}_{q}_lo"] = np.array(b["lo"]); d[f"W_{tag}_{q}_hi"] = np.array(b["hi"])
    NPZ = out_path("processed", "hardware_figure_layer", "hardware_results_dd.npz")
    np.savez(NPZ, **d)
    print("written", NPZ, len(d), "arrays")


if __name__ == "__main__":
    main()
