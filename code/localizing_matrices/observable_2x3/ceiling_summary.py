"""Summary of the fibre search (ceiling.py): per ensemble, among entangled states missed by p4-OPPT:
 'matched'     cost < 1e-12   -> a separable state has the same 4-copy LU invariants (undetectable by ANY
                                 LU-invariant 4-copy criterion)
 'NCL4'        detected by the localising-matrix criteria (must never be 'matched': consistency check)
 'open'        neither (cost > 1e-12 after all restarts; detectable by some 4-copy function, or optimiser failure)
Reads ceiling_k4.jsonl, ceiling_k4_local.jsonl, ceiling_k4_local2.jsonl (further targets and restarts) and the refinement
ceiling_k4_ref.jsonl; the lowest cost per target counts. Output: ceiling_k4_summary.json.
Usage: python code/localizing_matrices/observable_2x3/ceiling_summary.py"""
import json, os
import numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import ncl  # noqa: E402

z = np.load(inp("localizing_matrices", "observable_2x3", "ceiling_k4_targets.npz"))
rho, ens = z["rho"], z["ens"]
det, _ = ncl.detect(rho)
cost = {}
for name in ("ceiling_k4.jsonl", "ceiling_k4_local.jsonl", "ceiling_k4_local2.jsonl", "ceiling_k4_ref.jsonl"):
    fn = inp("localizing_matrices", "observable_2x3", name)
    if fn.exists():
        for l in open(fn):
            r = json.loads(l)
            cost[r["i"]] = min(cost.get(r["i"], np.inf), r["cost"])
res = {}
bad = [i for i in cost if det["NCL4"][i] and cost[i] < 1e-12]
for e in list(dict.fromkeys(ens)):
    idx = [i for i in range(len(rho)) if ens[i] == e and i in cost]
    if not idx:
        continue
    zg = sum(cost[i] < 1e-12 for i in idx)
    nc = sum(bool(det["NCL4"][i]) for i in idx)
    ot = sum(cost[i] >= 1e-12 and not det["NCL4"][i] for i in idx)
    ncl_costs = [cost[i] for i in idx if det["NCL4"][i]]
    res[e] = {"n": len(idx), "matched": zg, "NCL4": nc, "open": ot,
              "min_cost_NCL4": float(min(ncl_costs)) if ncl_costs else None,
              "open_costs_median": float(np.median([cost[i] for i in idx if cost[i] >= 1e-12 and not det["NCL4"][i]])) if ot else None}
res["CONFLICTS_NCL4_matched"] = bad
json.dump(res, open(out("localizing_matrices", "observable_2x3", "ceiling_k4_summary.json"), "w"), indent=1)
for k, v in res.items():
    print(k, v)
