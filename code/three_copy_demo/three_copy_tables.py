#!/usr/bin/env python
"""Tables of the three-copy hardware demonstration from data/three_copy_demo/results.json (no recomputation)
-> data/three_copy_demo/tables.md (or under $REPRO_OUTPUT). Includes the replica of the q scan from the run without DD.

Usage (from the repository root, after three_copy_analysis.py):  python code/three_copy_demo/three_copy_tables.py
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from repo_paths import inp, out  # noqa: E402
import three_copy_analysis as AZ  # noqa: E402  (functions only; main() not run)

W = json.load(open(inp("three_copy_demo", "results.json")))
Q = ("0.40", "0.42", "0.44", "0.46", "0.48", "0.50", "0.52", "0.54", "0.56", "0.58", "0.60", "0.62")
L = []
f = lambda x, n=4: f"{x:+.{n}f}"
L += ["## Pure states (K1 = with DD, calibration loo_mle; K0 = without DD)", "",
      "| system, θ | C₃(ψ) K1 ± boot | ideal | K0 | loo_mean / loo_binom / products (K1) | σ_LOO | σ_job | P = D2 K1 | μ₃(ψ) K1 (ideal) |",
      "|---|---|---|---|---|---|---|---|---|"]
for k, c in W["targets"].items():
    cz = c["pure"]
    v = c["C3_variants"]
    L.append(f"| {c['system'][0]}×{c['system'][1]}, {c['theta_deg']}° | {f(cz['C3'])} ± {cz['sd_boot']['C3']:.4f} | {f(cz['truth']['C3'])} | "
             f"{f(v['K0_loo_mle'])} | {f(v['K1_loo_mean'])} / {f(v['K1_loo_binom'])} / {f(v['K1_products'])} | "
             f"{c['sys']['loo']['C3']:.4f} | {c['sys']['job']['C3']:.4f} | {cz['P']:.4f} ± {cz['sd_boot']['P']:.4f} | "
             f"{cz['mu3']:.4f} ({cz['truth']['mu3']:.4f}) |")
for k, c in W["targets"].items():
    pr = c["ideal_thresholds"]
    L += ["", f"## {c['system'][0]}×{c['system'][1]}, θ = {c['theta_deg']}° (concurrence {c['concurrence']:.3f})", "",
          f"Ideal thresholds (q from which): entanglement {pr['entangled']:.3f}, |C₃| > 1/36 {pr['C3']:.3f}, pseudo-pure bound "
          f"{pr['PP']:.3f}, p₃-PPT {pr['p3PPT']:.3f}, **p₃-OPPT {pr['OPPT']:.3f}**. "
          f"Window from the data (z_C₃ ≥ 5 and OPPT margin ≥ 0): {c['window_C3_5sigma_OPPT_fails']}; "
          f"with the pseudo-pure bound: {c['window_PP_5sigma_OPPT_fails']}.", "",
          "| q | C₃(ρ_q) | σ | z(C₃ < −1/36) | z(C₃ < −PP bound) | OPPT margin ± σ | z_OPPT | OPPT margin (P = 1) | C₃ ideal | OPPT margin ideal |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in c["rows"]:
        if f"{r['q']:.2f}" not in Q:
            continue
        L.append(f"| {r['q']:.2f} | {f(r['C3'])} | {r['sd_C3']:.4f} | {r['z_C3']:+.1f} | {r['z_PP']:+.1f} | "
                 f"{f(r['margin_OPPT'])} ± {r['sd_OPPT']:.4f} | {r['z_OPPT']:+.1f} | {f(r['margin_OPPT_P1'])} | "
                 f"{f(r['C3_ideal'])} | {f(r['margin_OPPT_ideal'])} |")

# replica: the same q scan from K0 (without DD) and from the mean of K0 and K1, 2x2 and 2x3 at theta = 45 deg
L += ["", "## Replica: the same scan from K0 (without DD) and from the mean of K0 and K1 (θ = 45°, σ_sys as above)", "",
      "| system | q | z_C₃ K1 | z_C₃ K0 | z_C₃ mean | z_PP K0 | OPPT margin K0 | z_OPPT K0 |", "|---|---|---|---|---|---|---|---|"]
for key in ("22_45", "23_45"):
    c = W["targets"][key]
    d = AZ.D[c["system"]]
    k1 = W["pure"][key]["K1_loo_mle"]
    k0 = W["pure"][key]["K0_loo_mle"]
    sysC = c["sys"]["total"]["C3"]
    for r in c["rows"]:
        q = r["q"]
        if f"{q:.2f}" not in ("0.44", "0.48", "0.50", "0.52", "0.56", "0.58"):
            continue
        zs = []
        for src in (k1, k0, dict(C3=(k1["C3"] + k0["C3"]) / 2, sd_C3=math.hypot(k1["sd_C3"], k0["sd_C3"]) / 2)):
            s = math.hypot(q ** 3 * src["sd_C3"], q ** 3 * sysC)
            zs.append((-1 / 36 - q ** 3 * src["C3"]) / s)
        s0 = math.hypot(q ** 3 * k0["sd_C3"], q ** 3 * sysC)
        zpp = (-AZ.pseudo_pure_bound(q, d) - q ** 3 * k0["C3"]) / s0
        mu2, mu3, I3 = AZ.moments_rho_q(q, k0["mu3"], k0["I3"], k0["P"], d)
        mO = mu3 - float(AZ.KR.oppt3_min(mu2))
        sO = math.hypot(q ** 3 * k0["sd_mu3"], q ** 3 * c["sys"]["total"]["mu3"])
        L.append(f"| {c['system'][0]}×{c['system'][1]} | {q:.2f} | {zs[0]:+.1f} | {zs[1]:+.1f} | {zs[2]:+.1f} | {zpp:+.1f} | {mO:+.4f} | {mO / sO:+.1f} |")
of = out("three_copy_demo", "tables.md")
of.write_text("\n".join(L) + "\n")
print("\n".join(L))
print("written", of)
