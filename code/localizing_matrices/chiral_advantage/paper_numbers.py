"""Collects the numbers of the localizing-matrix section of docs/additional_results.pdf into
data/localizing_matrices/chiral_advantage/paper_numbers.json.
Sources: results_*.json, family_sym.json, family_oppt.json, gate_*.json (chiral_advantage) and
observable_2x3/{ceiling_k4_summary,best,witness3,family_window}.json. Also medians of lambda_min/||L|| over the
states detected beyond p_k-OPPT (from the Monte Carlo parts of mc_chiral.py, not stored in the repository).
Usage: python code/localizing_matrices/chiral_advantage/paper_numbers.py"""
import glob, json
import numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
CA = lambda name: open(inp("localizing_matrices", "chiral_advantage", name))
OB = lambda name: open(inp("localizing_matrices", "observable_2x3", name))
res = {"results_2x3": json.load(CA("results_2x3.json")), "results_2x2": json.load(CA("results_2x2.json")),
       "family_sym": json.load(CA("family_sym.json")), "family_oppt": json.load(CA("family_oppt.json")),
       "ceiling": json.load(OB("ceiling_k4_summary.json")), "best_witness": json.load(OB("best.json")),
       "witness3": json.load(OB("witness3.json")),
       "family_window_best": json.load(OB("family_window.json"))["best"],
       "gate_max_z": {d: json.load(CA(f"gate_{d}.json"))["max_abs_z"] for d in ("2x3", "2x2")}}
for k in res["best_witness"]:
    if k != "showcase": res["best_witness"][k].pop("rho_best", None)
med = {}
for k in (3, 4):
    allv = []
    for ens in ("HS", "Bures", "rank4", "pure+sep", "pure+white", "Bloch"):
        v = []
        for f in sorted(glob.glob(str(inp("localizing_matrices", "chiral_advantage", "mc_2x3", ens, "part_*.npz")))):
            z = np.load(f); keys = list(z["keys"]); lk = list(z["lkeys"])
            B = np.unpackbits(z["bits"], axis=0, count=int(z["n"])).astype(bool); F = {kk: B[:, i] for i, kk in enumerate(keys)}
            cols = [i for i, n in enumerate(lk) if n.startswith("F:") and (k == 4 or "L3" in n)]
            m = z["lmin"][:, cols].min(1)
            A = F["ENT"] & ~F[f"OPPT{k}"] & (m < -1e-9)
            v.append(m[A])
        v = np.concatenate(v); allv.append(v); med[f"k{k}_{ens}"] = float(np.median(v))
    med[f"k{k}_all"] = float(np.median(np.concatenate(allv)))
res["median_lmin_A"] = med
json.dump(res, open(out("localizing_matrices", "chiral_advantage", "paper_numbers.json"), "w"), indent=1)
print(json.dumps(med, indent=1))
