"""Closed-form 3-copy criterion (K3) = 2x2 minor of L3[Y] on u in {1, rho}:
   (Tr rho_B^2 - Tr rho^2)^2 <= Tr[rho^2 (1 x rho_B)] - Tr rho^3  for separable 2xN states.
Detection fractions vs p3-OPPT and full NCL3 (5e4 states per ensemble). Output: data/localizing_matrices/observable_2x3/k3.json.
Usage: python code/localizing_matrices/observable_2x3/k3.py"""
import json, numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import criteria as K, ncl, other_criteria  # noqa: E402
rng = np.random.default_rng(4)
def K3(rho):
    M = ncl.matrices(rho)["L3[Y]"]
    return M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] ** 2 < -1e-12
res = {}
for nm, g in [("HS", lambda: K.ens_hs(50000, rng, 6)), ("pure+white", lambda: K.ens_pure_white(50000, rng, 2, 3)),
              ("Bures", lambda: K.ens_bures(50000, rng, 6))]:
    r = g(); v = other_criteria.invariants(r); ent = v["lam_min"] < -1e-10
    o3 = K.criteria_k3({"p2": v["p2"], "p3": v["p3"], "I3": v["I3"]}, 1e-10)["OPPT3"]
    d, _ = ncl.detect(r); k3 = K3(r)
    C3 = np.abs(v["p3"] - v["I3"]) > 1 / 36 + 1e-6
    res[nm] = {"K3": float(k3[ent].mean()), "NCL3": float(d["NCL3"][ent].mean()),
               "K3&~OPPT3": float((k3 & ent & ~o3).sum() / ent.sum()), "NCL3&~OPPT3": float((d["NCL3"] & ent & ~o3).sum() / ent.sum()),
               "C3&~OPPT3": float((C3 & ent & ~o3).sum() / ent.sum()), "FA": int((k3 & ~ent).sum()), "n_ent": int(ent.sum())}
    print(nm, res[nm], flush=True)
json.dump(res, open(out("localizing_matrices", "observable_2x3", "k3.json"), "w"), indent=1)
