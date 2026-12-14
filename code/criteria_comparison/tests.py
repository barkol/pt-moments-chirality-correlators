"""Unit tests of the criteria (failures stop the script with an assertion error).
Output: data/criteria_comparison/tests.log. Usage: python code/criteria_comparison/tests.py"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_paths import out  # noqa: E402
import criteria as K  # noqa: E402

rng = np.random.default_rng(1)
log = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


def mom(rho, dA=2, dB=2):
    mu, lam = K.spectra(rho, dA, dB)
    return mu, lam, K.moments(mu, lam, 4)


# 1. oppt3_min vs brute force on the simplex
for p2 in [0.26, 0.3, 0.4, 0.55, 0.7, 0.9]:
    best = np.inf
    for _ in range(40):
        x0 = rng.dirichlet(np.ones(4))
        cons = [{"type": "eq", "fun": lambda x: x.sum() - 1}, {"type": "eq", "fun": lambda x, p2=p2: (x ** 2).sum() - p2}]
        r = minimize(lambda x: (x ** 3).sum(), x0, bounds=[(0, 1)] * 4, constraints=cons, method="SLSQP")
        if r.success and abs((r.x ** 2).sum() - p2) < 1e-8:
            best = min(best, r.fun)
    a = float(K.oppt3_min(p2))
    say(f"[T1] p2={p2}: oppt3_min={a:.10f} SLSQP={best:.10f}")
    assert abs(a - best) < 1e-7, "oppt3_min disagrees with SLSQP"

# 2. oppt4_interval vs SLSQP for d=4 and d=6
for d in (4, 6):
    for t in range(4):
        x = rng.dirichlet(np.ones(d) * 0.7)
        p2, p3 = (x ** 2).sum(), (x ** 3).sum()
        lo, hi = K.oppt4_interval(p2, p3, d)
        bl, bh = np.inf, -np.inf
        for _ in range(60):
            x0 = rng.dirichlet(np.ones(d))
            cons = [{"type": "eq", "fun": lambda x: x.sum() - 1},
                    {"type": "eq", "fun": lambda x, p2=p2: (x ** 2).sum() - p2},
                    {"type": "eq", "fun": lambda x, p3=p3: (x ** 3).sum() - p3}]
            for sg in (1, -1):
                r = minimize(lambda x, sg=sg: sg * (x ** 4).sum(), x0, bounds=[(0, 1)] * d, constraints=cons,
                             method="SLSQP", options={"ftol": 1e-13, "maxiter": 500})
                if r.success and np.max(np.abs([r.x.sum() - 1, (r.x ** 2).sum() - p2, (r.x ** 3).sum() - p3])) < 1e-9:
                    v = (r.x ** 4).sum()
                    bl, bh = min(bl, v), max(bh, v)
        say(f"[T2] d={d}: p4 in [{lo:.9f},{hi:.9f}]  SLSQP [{bl:.9f},{bh:.9f}]  p4(x)={(x**4).sum():.9f}")
        assert lo <= bl + 1e-8 and hi >= bh - 1e-8, "OPPT4 interval narrower than SLSQP (error)"
        assert abs(lo - bl) < 1e-6 and abs(hi - bh) < 1e-6, "OPPT4 interval wider than SLSQP"
        assert lo - 1e-9 <= (x ** 4).sum() <= hi + 1e-9

# 3. Werner: thresholds
ps = np.linspace(0, 1, 100001)
W = ps[:, None, None] * K.proj(np.repeat(K.BELL[3][None], ps.size, 0)) + (1 - ps[:, None, None]) * np.eye(4) / 4
mu, lam, m = mom(W)
k3 = K.criteria_k3(m, tol=1e-10)
k4 = K.criteria_k4(m, tol=1e-10, with_oppt4=False)
ent = lam[:, -1] < -1e-10
thr = {n: ps[np.argmax(v)] if v.any() else np.nan for n, v in {**k3, **k4, "ENT": ent}.items()}
say("[T3] Werner thresholds p*:", {k: round(float(v), 5) for k, v in thr.items()})
assert abs(thr["ENT"] - 1 / 3) < 1e-4 and abs(thr["C3"] - 1 / 3) < 1e-4
assert abs(thr["C4"] - (4 / 81) ** (1 / 3)) < 1e-4
assert np.allclose(m["p3"] - m["I3"], -0.75 * ps ** 3, atol=1e-12)
assert np.allclose(m["p4"] - m["I4"], -0.75 * ps ** 3, atol=1e-12)
assert (k4["D4"] == ent).all()
assert abs(thr["OPPT3"] - 1 / 3) < 1e-4, "Werner states lie on the OPPT3 boundary"

# 4. pure states: P3PPT detects all entangled ones; C4 = (Tr rhoA^2)^2 - 1
psi = K.random_pure(20000, 4, rng)
rho = K.proj(psi)
mu, lam, m = mom(rho)
ent = lam[:, -1] < -1e-9
k3 = K.criteria_k3(m)
assert (k3["P3PPT"] == ent).all() and (k3["OPPT3"] == ent).all()
rA = np.einsum("nijkj->nik", rho.reshape(-1, 2, 2, 2, 2))
pur = np.einsum("nij,nji->n", rA, rA).real
assert np.allclose(m["p4"] - m["I4"], pur ** 2 - 1, atol=1e-10)
say("[T4] pure states: P3PPT = OPPT3 = entanglement, C4 = (Tr rhoA^2)^2 - 1: OK")

# 5. separable states: no criterion fires
S = K.separable_mixture(200000, rng, K=4)
mu, lam, m = mom(S)
assert lam[:, -1].min() > -1e-12
f3 = K.criteria_k3(m, tol=1e-12)
f4 = K.criteria_k4(m, tol=1e-12, with_oppt4=False)
for n, v in {**f3, **f4}.items():
    assert not v.any(), f"false alarm {n} on a separable state"
say(f"[T5] 2e5 separable states: max|C3|={np.abs(m['p3']-m['I3']).max():.5f} (<{1/36:.5f}), "
    f"max|C4|={np.abs(m['p4']-m['I4']).max():.5f} (<{1/27:.5f}); no alarms")

# 6. d=4: OPPT4 == PPT (spectrum fixed by p1..p4) and D4 == PPT
R = K.ens_hs(3000, rng)
mu, lam, m = mom(R)
ent = lam[:, -1] < 0
k4 = K.criteria_k4(m)
assert (k4["D4"] == ent).all()
mis = (k4["OPPT4"] != ent).sum()
say(f"[T6] HS 3000: D4==PPT, OPPT4 differs from PPT in {mis} cases")
assert mis <= 3

# 7. Reproduction of table I of YIG (HS 2x2: NPT 75.68 %, NPT3 25.53 %, ONPT3 39.97 %)
R = K.ens_hs(1000000, rng)
mu, lam, m = mom(R)
k3 = K.criteria_k3(m)
fr = {"NPT": (lam[:, -1] < 0).mean(), "NPT3": k3["P3PPT"].mean(), "ONPT3": k3["OPPT3"].mean()}
say("[T7] HS 1e6:", {k: f"{100*v:.2f}%" for k, v in fr.items()})
assert abs(fr["NPT"] - 0.7568) < 0.003 and abs(fr["NPT3"] - 0.2553) < 0.003 and abs(fr["ONPT3"] - 0.3997) < 0.003

open(out("criteria_comparison", "tests.log"), "w").write("\n".join(log) + "\nALL TESTS PASSED\n")
print("ALL TESTS PASSED")
