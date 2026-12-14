"""Reproduction gate with cluster-robust errors: per-part (chunk) ratio estimator, sigma from the
between-part spread, comparing the chiral_advantage run with the independent observable_2x3 run (other seeds).
Needed because some generators (pure+sep: number of product terms drawn once per chunk) make chunks heterogeneous,
so the binomial sigma underestimates the error. Needs the Monte Carlo parts of both runs (not stored).
Output: data/localizing_matrices/chiral_advantage/gate_<dim>.json.
Usage: python code/localizing_matrices/chiral_advantage/cluster_gate.py 2x3|2x2"""
import glob, json
import numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
DIM = sys.argv[1]
def parts(path, mapping):
    out = []
    for f in sorted(glob.glob(path)):
        z = np.load(f); keys = list(z["keys"])
        B = np.unpackbits(z["bits"], axis=0, count=int(z["n"])).astype(bool)
        F = {k: B[:, i] for i, k in enumerate(keys)}
        out.append({n: fn(F) for n, fn in mapping.items()} | {"ent": F["ENT"]})
    return out
def anyp(F, pre): return np.any([v for k, v in F.items() if k.startswith(pre)], 0)
THIS = {"OPPT3": lambda F: F["OPPT3"], "NCL3": lambda F: anyp(F, "F:L3"), "NCL3&~OPPT3": lambda F: anyp(F, "F:L3") & ~F["OPPT3"],
       "C3&~OPPT3": lambda F: F["C3"] & ~F["OPPT3"]}
REF = {"OPPT3": lambda F: F["OPPT3"], "NCL3": lambda F: F["NCL3"], "NCL3&~OPPT3": lambda F: F["NCL3"] & ~F["OPPT3"],
       "C3&~OPPT3": lambda F: F["C3"] & ~F["OPPT3"]}
if DIM == "2x3":
    THIS |= {"OPPT4": lambda F: F["OPPT4"], "NCL4": lambda F: anyp(F, "F:"), "NCL4&~OPPT4": lambda F: anyp(F, "F:") & ~F["OPPT4"]}
    REF |= {"OPPT4": lambda F: F["OPPT4"], "NCL4": lambda F: F["NCL4"], "NCL4&~OPPT4": lambda F: F["NCL4"] & ~F["OPPT4"]}
def est(P, q):
    num = np.array([(p[q] & p["ent"]).sum() for p in P], float); den = np.array([p["ent"].sum() for p in P], float)
    R = num.sum() / den.sum(); m = len(P)
    var = m / (m - 1) * np.sum((num - R * den) ** 2) / den.sum() ** 2     # ratio-estimator (cluster) variance
    return 100 * R, 100 * np.sqrt(var)
res = {}; worst = 0
for ens in ("HS", "Bures", "rank4", "pure+sep", "pure+white", "Bloch"):
    Pn = parts(str(inp("localizing_matrices", "chiral_advantage", f"mc_{DIM}", ens, "part_*.npz")), THIS)
    Po = parts(str(inp("localizing_matrices", "observable_2x3", f"mc_{DIM}", ens, "part_*.npz")), REF)
    res[ens] = {}
    for q in THIS:
        a, sa = est(Pn, q); b, sb = est(Po, q); s = np.hypot(sa, sb)
        z = (a - b) / s if s > 0 else 0.0; worst = max(worst, abs(z))
        res[ens][q] = {"chiral_run": a, "s_chiral_run": sa, "reference_run": b, "s_reference_run": sb, "z": z}
        print(f"{DIM} {ens:13s} {q:13s} this run {a:7.3f}+-{sa:.3f}  reference run {b:7.3f}+-{sb:.3f}  z {z:+.2f}")
res["max_abs_z"] = worst; print("max |z| =", round(worst, 2))
json.dump(res, open(out("localizing_matrices", "chiral_advantage", f"gate_{DIM}.json"), "w"), indent=1)
