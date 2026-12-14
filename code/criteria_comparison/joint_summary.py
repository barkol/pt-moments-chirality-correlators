"""Estimate of the fraction of entangled two-qubit states detected by the optimal three-copy criterion with
(p2, p3, I3) -> data/criteria_comparison/joint_summary.json. Usage: python code/criteria_comparison/joint_summary.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_paths import inp, out  # noqa: E402

R = [json.loads(l) for l in open(inp("criteria_comparison", "joint.jsonl"))]
tab = json.load(open(inp("criteria_comparison", "tables_mc2x2.json")))
res = {}
for z in ["HS", "Bures", "X", "pure+sep", "pure+white", "Bloch(filter_color)"]:
    und = np.array([r["res"] for r in R if r["z"] == z and r["typ"] == "und"])
    adv = np.array([r["res"] for r in R if r["z"] == z and r["typ"] == "adv"])
    if len(und) == 0: continue
    tz = tab[z.replace("_", "/")]
    u = tz["OPPT3|C3"]
    sh = (und > 1e-4).mean(); amb = ((und >= 1e-7) & (und <= 1e-4)).mean()
    se = np.sqrt(sh * (1 - sh) / len(und))
    res[z] = {"n_und": len(und), "frac_detected": sh, "frac_ambiguous": amb, "positive_control": f"{(adv>1e-4).sum()}/{len(adv)}",
              "OPPT3": tz["OPPT3"], "C3": tz["C3"], "OPPT3|C3": u,
              "joint_estimate": u + (1 - u) * sh, "joint_sd": (1 - u) * se, "joint_upper_incl_ambiguous": u + (1 - u) * (sh + amb)}
    print(z, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[z].items()})
neg = [r["res"] for r in R if r["typ"] == "neg"]
res["negative_control_max_res"] = max(neg); print("separable: max res", max(neg))
json.dump(res, open(out("criteria_comparison", "joint_summary.json"), "w"), indent=1)
