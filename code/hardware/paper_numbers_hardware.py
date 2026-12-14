#!/usr/bin/env python
"""Print the hardware numbers quoted in the paper (abstract, table 1, sections 5 and 6, figure 5), each with the file
and field it comes from, next to the value printed in the paper. Read only; no recomputation (< 2 s).

Inputs (run the producing scripts first to check them from scratch; see README):
  data/processed/hardware_figure_layer/dd_numbers.json   (hardware_figure_numbers.py)
  data/processed/comparison_noDD_DD/{K0,K1}/loo.json      (compare_noDD_DD.py)
  data/processed/comparison_noDD_DD/werner_false_alarm_sign.json (werner_false_alarm_sign.py)
  data/processed/dd_ab_test/analysis_davona84oijs73e7ufdg.json   (analyse_dd_ab_test.py)
  data/three_copy_demo/results.json                        (three_copy_analysis.py)
Usage (from the repository root):  python code/hardware/paper_numbers_hardware.py [--check]
With --check the script exits with status 1 if a value, rounded as in the paper, differs from the paper.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/
from repo_paths import inp  # noqa: E402

ROWS = []


def row(item, value, paper, fmt, source):
    shown = fmt.format(value) if not isinstance(value, str) else value
    ok = shown == paper
    ROWS.append((ok, item, shown, paper, source))


def main():
    j = lambda *p: json.load(open(inp(*p)))
    V = j("processed", "hardware_figure_layer", "dd_numbers.json")
    AB = j("processed", "dd_ab_test", "analysis_davona84oijs73e7ufdg.json")
    WS = j("processed", "comparison_noDD_DD", "werner_false_alarm_sign.json")
    TC = j("three_copy_demo", "results.json")
    L1 = j("processed", "comparison_noDD_DD", "K1", "loo.json")
    dd = "dd_numbers.json"

    # ------------------------------------------------------------------ runs
    row("circuits in the run with DD", V["job"]["n_dd"], "253", "{}", dd + " job.n_dd")
    row("shots per circuit", V["job"]["shots"], "7500", "{}", dd + " job.shots")
    row("QPU time with DD (s)", V["job"]["qpu_dd"], "512", "{}", dd + " job.qpu_dd")
    row("QPU time without DD (s)", V["job"]["qpu_nodd"], "457", "{}", dd + " job.qpu_nodd")
    row("idle time of active qubits covered by DD (%)", 100 * V["dd"]["coverage"], "93", "{:.0f}", dd + " dd.coverage")
    row("minimum DD window (ns)", V["dd"]["tau_min_ns"], "256", "{:.0f}", dd + " dd.tau_min_ns")

    # ------------------------------------------------------------------ reconstruction (section 6, table 1, abstract)
    fam = lambda Z, key: [r for r in V["K"][Z][key]["rows"] if r["kind"] == "fam"]
    mae = lambda rows: sum(abs(r["N"] - r["N_true"]) for r in rows) / len(rows)
    row("MAE N, two qubits, with DD", V["pp"]["K1"]["summary"]["loo|22|N_mixed|mean_abs_dN"], "0.011", "{:.3f}",
        dd + " pp.K1.summary['loo|22|N_mixed|mean_abs_dN'] (pseudo-pure MLE, in-family LOO)")
    row("max |dN|, two qubits, with DD", max(abs(s["N"] - s["N_true"]) for s in V["pp"]["K1"]["loo|22"]), "0.017", "{:.3f}",
        dd + " pp.K1['loo|22']")
    row("MAE N, qubit-qutrit, with DD", mae(fam("K1", "23|K3")), "0.004", "{:.3f}", dd + " K.K1['23|K3'] family rows (control rule K3)")
    m = max(fam("K1", "23|K3"), key=lambda r: abs(r["N"] - r["N_true"]))
    row("max |dN|, qubit-qutrit, with DD (theta)", f"{abs(m['N'] - m['N_true']):.3f} ({m['theta']})", "0.023 (90)", "{}",
        dd + " K.K1['23|K3']")
    row("MAE N, two qubits, without DD", V["pp"]["K0"]["summary"]["loo|22|N_mixed|mean_abs_dN"], "0.004", "{:.3f}",
        dd + " pp.K0.summary")
    row("MAE N, qubit-qutrit, without DD", mae(fam("K0", "23|K3")), "0.010", "{:.3f}", dd + " K.K0['23|K3'] family rows")
    p0 = [r for r in V["K"]["K1"]["23|K3"]["rows"] if r["label"] == "psi_th000"][0]
    row("qubit-qutrit psi(0): N, 68% interval", f"{p0['N']:.3f} [{p0['ci68'][0]:.3f}, {p0['ci68'][1]:.3f}]",
        "0.000 [0.000, 0.056]", "{}", dd + " K.K1['23|K3'] psi_th000")
    row("qubit-qutrit psi(0): 95% lower limit", p0["lo95"], "0.000", "{:.3f}", dd + " K.K1['23|K3'] psi_th000.lo95")
    p0b = [s for s in V["pp"]["K1"]["loo|22"] if s["label"] == "psi_th000"][0]
    row("two-qubit psi(0): 95% lower limit", p0b["lo95_profile"], "0.000", "{:.3f}", dd + " pp.K1['loo|22'] psi_th000")
    row("two qubits: 68% intervals containing the ideal value (of 6)", V["pp"]["K1"]["summary"]["loo|22|N_mixed|cover68_profile"],
        "2", "{}", dd + " pp.K1.summary")
    c22 = V["ctl"]["K1"]["22|K0"]
    row("two-qubit control: chi2 (dof)", f"{c22['chi2']:.1f} ({c22['dof']})", "34.8 (3)", "{}", dd + " ctl.K1['22|K0']")
    row("two-qubit control: ideal 0.483 inside the 95% interval", str(c22["covered95"]), "True", "{}", dd + " ctl.K1['22|K0'].covered95")
    row("qubit-qutrit control (family CNOT pair): ideal inside 95% interval", str(V["ctl_new_main"]["covered95"]), "False", "{}",
        dd + " ctl_new_main (misses by {:.4f})".format(V["ctl_new_main"]["miss"]))
    row("qubit-qutrit control passes the weaker rule fixed in advance", str(V["ctl_new_P2"]["passes"]), "True", "{}", dd + " ctl_new_P2")
    row("control N ideal", V["ctl_new"]["23|K3"]["N_true"], "0.483", "{:.3f}", dd + " ctl_new['23|K3'].N_true")

    # ------------------------------------------------------------------ model-free lower bound
    mf = V["mf"]["states"]
    row("model-free 95% lower bound, routed control", mf["kalspl_th075"]["C_lo_2345.lo"], "0.385", "{:.3f}", dd + " mf.states.kalspl_th075")
    row("model-free 95% lower bound, psi(0)", mf["psi_th000"]["C_lo_2345.lo"], "0.009", "{:.3f}", dd + " mf.states.psi_th000")
    fp = V["mf"]["mc"]["shots"]["per_theta"]["0"]["false_pos_lo95_5"]
    row("simulations: bound for psi(0) positive (%)", 100 * fp, "6", "{:.0f}", dd + " mf.mc (shot-noise simulation, 200 realizations)")
    row("C3 mean absolute deviation from -3N^2 (with DD)", V["c34"]["K1"]["mad3"], "0.019", "{:.3f}", dd + " c34.K1.mad3")
    row("C4 mean absolute deviation from -4N^2(1-N^2) (with DD)", V["c34"]["K1"]["mad4"], "0.031", "{:.3f}", dd + " c34.K1.mad4")

    # ------------------------------------------------------------------ Werner states
    wc = L1["werner"]["circuits"]
    row("Werner circuits (patterns with nonzero SWAP value)", sum(c["role"] == "wpat" for c in wc.values()), "35", "{}", "K1/loo.json werner.circuits")
    row("product-tuple calibration circuits", sum(c["role"] == "kal" for c in wc.values()), "12", "{}", "K1/loo.json werner.circuits")
    row("classes of Bell k-tuples", len(L1["werner"]["classes"]), "24", "{}", "K1/loo.json werner.classes")
    row("Bell k-tuples k = 2, 3, 4 for mu_k and I_k", 2 * sum(4 ** k for k in (2, 3, 4)), "672", "{}", "2 (mu, I) x (4^2 + 4^3 + 4^4)")
    w1, w0 = V["werner"]["K1"]["zmierzone"], V["werner"]["K0"]["zmierzone"]     # product-tuple calibration
    s = w1["summary"]
    row("|C4| > 1/27 for p >", f"{s['p_cross_C4']:.3f} +- {s['p_cross_C4_err']:.3f}", "0.379 +- 0.058", "{}", dd + " werner.K1.zmierzone")
    row("|C3| > 1/36 for p >", f"{s['p_cross_C3']:.3f} +- {s['p_cross_C3_err']:.3f}", "0.421 +- 0.041", "{}", dd + " werner.K1.zmierzone")
    row("replicas with a C3 false alarm for p <= 1/3 (%)", 100 * s["P_false_alarm_C3"], "40", "{:.0f}", dd + " werner.K1.zmierzone.summary")
    w = WS["K1"]["zmierzone/C3"]
    row("replicas with C3 > 1/36 only (%)", 100 * w["P_only_positive"], "36", "{:.0f}", "werner_false_alarm_sign.json K1")
    row("replicas with C3 < -1/36 only (%)", 100 * w["P_only_negative"], "3", "{:.0f}", "werner_false_alarm_sign.json K1")
    row("C3(0) with DD", f"{w1['C3_0']:.3f} +- {w1['C3_0_err']:.3f}", "0.023 +- 0.014", "{}", dd + " werner.K1.zmierzone")
    row("C3(0) without DD", f"{w0['C3_0']:.3f} +- {w0['C3_0_err']:.3f}", "-0.056 +- 0.014", "{}", dd + " werner.K0.zmierzone")
    row("contribution of classes with vanishing ideal value, without DD", V["werner"]["K0"]["zero_offset"], "-0.047", "{:.3f}", dd + " werner.K0.zero_offset")
    row("largest raw value of those classes, with DD", V["werner"]["K1"]["zero_max"], "0.049", "{:.3f}", dd + " werner.K1.zero_max")
    row("largest raw value of those classes, without DD", V["werner"]["K0"]["zero_max"], "0.048", "{:.3f}", dd + " werner.K0.zero_max")

    # ------------------------------------------------------------------ test of DD
    z = AB["point"]["D_prod_mu3"] / AB["sigma"]["D_prod_mu3"]
    row("DD test: reduction of the mu3 transfer gap (standard deviations)", -z, "11", "{:.0f}", "analysis_davona84oijs73e7ufdg.json point/sigma D_prod_mu3")
    row("DD test: verdict", AB["verdict"][-1][:2], "V2", "{}", "analysis_davona84oijs73e7ufdg.json verdict (reduces, does not remove)")

    # ------------------------------------------------------------------ three-copy hardware demonstration (section 5)
    t = TC["targets"]["22_45"]
    c = t["pure"]
    row("C3(psi(45)) +- boot +- cal +- job", f"{c['C3']:.3f} +- {c['sd_boot']['C3']:.3f} +- {t['sys']['loo']['C3']:.3f} +- {t['sys']['job']['C3']:.3f}",
        "-0.401 +- 0.017 +- 0.019 +- 0.020", "{}", "three_copy_demo/results.json targets.22_45")
    row("ideal C3(psi(45))", c["truth"]["C3"], "-0.375", "{:.3f}", "three_copy_demo/results.json")
    zq = {f"{r['q']:.2f}": r for r in t["rows"]}
    row("z(C3 < -1/36) at q = 0.50, 0.52, 0.56, 0.58", ", ".join(f"{zq[q]['z_C3']:.1f}" for q in ("0.50", "0.52", "0.56", "0.58")),
        "5.5, 6.3, 7.5, 8.0", "{}", "three_copy_demo/results.json targets.22_45.rows")
    row("z with the pseudo-pure bound at q = 0.48", zq["0.48"]["z_PP"], "5.6", "{:.1f}", "three_copy_demo/results.json")
    zo = [zq[f"{q:.2f}"]["z_OPPT"] for q in (0.48, 0.49, 0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58)]
    row("p3-OPPT margin (sd) for 0.48 <= q <= 0.58", f"{min(zo):.1f} to {max(zo):.1f}", "-0.6 to 0.5", "{}", "three_copy_demo/results.json")
    row("separable control q = 0.40: z(C3)", zq["0.40"]["z_C3"], "-1.0", "{:.1f}", "three_copy_demo/results.json")
    row("q = 0.62: z(C3), -z(OPPT)", f"{zq['0.62']['z_C3']:.1f}, {-zq['0.62']['z_OPPT']:.1f}", "8.8, 4.4", "{}", "three_copy_demo/results.json")
    k0, sysC = TC["pure"]["22_45"]["K0_loo_mle"], t["sys"]["total"]["C3"]
    zk0 = [(-1 / 36 - q ** 3 * k0["C3"]) / math.hypot(q ** 3 * k0["sd_C3"], q ** 3 * sysC) for q in (0.50, 0.52)]
    row("run without DD: z(C3) at q = 0.50, 0.52", ", ".join(f"{x:.1f}" for x in zk0), "4.5, 5.2", "{}",
        "three_copy_demo/results.json pure.22_45.K0_loo_mle (as in three_copy_tables.py)")
    t23 = TC["targets"]["23_45"]
    z23 = {f"{r['q']:.2f}": r for r in t23["rows"]}
    row("qubit-qutrit z(C3) for 0.48 <= q <= 0.52", f"{min(z23[q]['z_C3'] for q in ('0.48', '0.49', '0.50', '0.51', '0.52')):.1f} to "
        f"{max(z23[q]['z_C3'] for q in ('0.48', '0.49', '0.50', '0.51', '0.52')):.1f}", "2.2 to 3.2", "{}", "three_copy_demo/results.json targets.23_45")
    row("qubit-qutrit z with the bound q(1-q)^2/12 at q = 0.48, 0.50, 0.52",
        ", ".join(f"{z23[q]['z_PP']:.2f}" for q in ("0.48", "0.50", "0.52")), "4.95, 5.21, 5.43", "{}", "three_copy_demo/results.json")

    w = max(len(r[1]) for r in ROWS)
    bad = 0
    for ok, item, shown, paper, src in ROWS:
        bad += not ok
        print(f"{'ok ' if ok else 'DIFF'} {item:<{w}}  {shown:<36} paper: {paper:<34} [{src}]")
    print(f"{len(ROWS) - bad} of {len(ROWS)} values agree with the paper")
    if "--check" in sys.argv and bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
