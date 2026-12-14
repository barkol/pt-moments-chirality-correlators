"""Check of the detections of the joint criterion: repeat the 'detected' (res > 1e-4) missed states with 60 starts
and M = 6 product terms -> data/criteria_comparison/joint_verification.json.
Usage: python code/criteria_comparison/verify_joint.py"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_paths import inp, out  # noqa: E402
import joint_criterion as L  # noqa: E402

R = [json.loads(l) for l in open(inp("criteria_comparison", "joint.jsonl"))]
det = [r for r in R if r["typ"] == "und" and r["res"] > 1e-4 and r["z"] in ("HS", "X", "Bures", "pure+sep")]
rng = np.random.default_rng(5)
sel = [det[i] for i in rng.choice(len(det), size=min(24, len(det)), replace=False)]
def work(r):
    target = (r["p2"], r["p3"], r["I3"])
    rr = np.random.default_rng(r["i"])
    best = np.inf
    for s in range(60):
        best = min(best, L.dist_to_separable(target, rr, starts=1, M=6))
        if best < 1e-9: break
    return {"z": r["z"], "i": r["i"], "res12": r["res"], "res60_M6": float(best)}
if __name__ == "__main__":
    with Pool(24) as P:
        res = P.map(work, sel)
    json.dump(res, open(out("criteria_comparison", "joint_verification.json"), "w"), indent=1)
    for o in res: print(o)
    print("confirmed:", sum(o["res60_M6"] > 1e-4 for o in res), "/", len(res))
