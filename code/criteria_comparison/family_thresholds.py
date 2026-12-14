"""Independent check of the numbers of the family q|psi><psi| + (1-q) 1/4 in the convention of the paper
(|psi(theta)> = cos(theta/2)|00> + sin(theta/2)|11>, s = sin(theta) = 2cs). Exact thresholds (brentq) at s = 0.70 and
at the s of the widest window in family_results.json; checks of the pseudo-pure bound: (i) the spectrum (x,y,y,y) is
the unique maximiser of I3 at fixed I2 (random spectra), (ii) the separable max |C3| at fixed q equals 3q(1-q)^2/16
(grid in cs), with maximum 1/36 at q = 1/3. Output: data/criteria_comparison/family_thresholds.json.
Usage: python code/criteria_comparison/family_thresholds.py"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_paths import inp, out  # noqa: E402
import criteria as K  # noqa: E402

def rho(s, q):
    c = np.sqrt((1 + np.sqrt(1 - s * s)) / 2); sn = np.sqrt(1 - c * c)
    psi = np.array([c, 0, 0, sn])
    return q * np.outer(psi, psi) + (1 - q) * np.eye(4) / 4

def mom(r):
    mu, lam = K.spectra(r[None]); m = K.moments(mu, lam, 4)
    return {k: float(v[0]) for k, v in m.items()}, float(lam[0, -1])

def threshold(s, f):
    return brentq(lambda q: f(s, q), 0.2, 1.0, xtol=1e-14)

F = {
    "ENT": lambda s, q: mom(rho(s, q))[1],
    "C3": lambda s, q: abs(mom(rho(s, q))[0]["p3"] - mom(rho(s, q))[0]["I3"]) - 1 / 36,
    "OPPT3": lambda s, q: mom(rho(s, q))[0]["p3"] - K.oppt3_min(mom(rho(s, q))[0]["p2"]),
    "P3PPT": lambda s, q: mom(rho(s, q))[0]["p3"] - mom(rho(s, q))[0]["p2"] ** 2,
    "D3": lambda s, q: mom(rho(s, q))[0]["p3"] - (3 * mom(rho(s, q))[0]["p2"] - 1) / 2,
    "C4": lambda s, q: abs(mom(rho(s, q))[0]["p4"] - mom(rho(s, q))[0]["I4"]) - 1 / 27,
}
RW = json.load(open(inp("criteria_comparison", "family_results.json")))
res = {}
for lab, s in (("s070", 0.70), ("s_json", float(np.sin(2 * RW["g0.0"]["theta"])))):
    res[lab] = {"s": s, "theta_deg": float(np.degrees(np.arcsin(s))), **{k: threshold(s, f) for k, f in F.items()},
                "ENT_analytic": 1 / (1 + 2 * s), "C3_analytic": 1 / (3 * s ** (2 / 3))}
# (i) maximiser of I3 at fixed I2
rng = np.random.default_rng(1)
violations = 0
for _ in range(200000):
    p = rng.dirichlet(np.ones(4) * rng.uniform(0.2, 3))
    I2, I3 = (p ** 2).sum(), (p ** 3).sum()
    y = (1 - np.sqrt((4 * I2 - 1) / 3)) / 4; x = 1 - 3 * y   # (x,y,y,y) with the same I2, x >= y
    violations += I3 > x ** 3 + 3 * y ** 3 + 1e-14
res["I3_maximiser_violations_of_2e5"] = int(violations)
# (ii) separable max |C3| at fixed q
qs = np.linspace(1 / 3, 1, 2001); best = []
for q in qs:
    cs2 = np.linspace(0, 1, 4001)                      # 2cs
    sep = (1 - q) / 4 - q * cs2 / 2 >= -1e-15         # lambda_min(PT) = (1-q)/4 - q cs
    C3 = 0.75 * q ** 3 * cs2 ** 2
    best.append(C3[sep].max())
best = np.array(best); formula = 3 * qs * (1 - qs) ** 2 / 16
res["sep_maxC3_vs_formula_maxabs"] = float(np.abs(best - formula).max())
res["formula_max"] = float(formula.max()); res["formula_argmax_q"] = float(qs[formula.argmax()])
# C3 = -(3/4) q^3 (2cs)^2 checked on states
dev = 0
for _ in range(2000):
    s, q = rng.uniform(0, 1), rng.uniform(0, 1)
    m, _ = mom(rho(s, q)); dev = max(dev, abs(m["p3"] - m["I3"] + 0.75 * q ** 3 * s ** 2))
    dev = max(dev, abs(m["p2"] - (1 + 3 * q * q) / 4))
res["C3_and_I2_formulas_maxdev"] = dev
json.dump(res, open(out("criteria_comparison", "family_thresholds.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
