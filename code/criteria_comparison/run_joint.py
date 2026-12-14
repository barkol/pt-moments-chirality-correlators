"""Joint three-copy criterion (p2, p3, I3) on a sample of entangled two-qubit states missed by OPPT3 and C3 (taken from
the first Monte Carlo part of each ensemble), with a positive control (states with C3 & ~OPPT3) and a negative
control (separable states). Checkpoint: data/criteria_comparison/joint.jsonl (appended; a restart skips done tasks).
Usage: python code/criteria_comparison/run_joint.py [N_per_ensemble] [WORKERS]"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_paths import inp, out  # noqa: E402
import criteria as K  # noqa: E402
import joint_criterion as L  # noqa: E402

NPER = int(sys.argv[1]) if len(sys.argv) > 1 else 150
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 24
STARTS = 12
FN = out("criteria_comparison", "joint.jsonl")
ENS = ["HS", "pure+white", "X", "Bloch(filter_color)", "pure+sep", "Bures"]
# label lengths that enter the per-task seeds of the stored run
SEED_LEN = {"pure+white": 12, "Bloch(filter_color)": 18, "pure+sep": 10}

tasks = []
rng = np.random.default_rng(11)
for z in ENS:
    f = np.load(inp("criteria_comparison", "mc2x2", z, "part_0000.npz"))
    for typ, arr in (("und", f["rho_und"]), ("adv", f["rho_adv"])):
        n = NPER if typ == "und" else 20
        idx = rng.choice(len(arr), size=min(n, len(arr)), replace=False) if len(arr) else []
        for i in idx:
            tasks.append((z, typ, int(i), arr[i]))
S = K.separable_mixture(20, rng, K=4)
for i, s in enumerate(S):
    tasks.append(("sep", "neg", i, s))

done = set()
if FN.exists():
    for line in open(FN):
        r = json.loads(line)
        done.add((r["z"], r["typ"], r["i"]))
todo = [t for t in tasks if (t[0], t[1], t[2]) not in done]
print(f"tasks {len(tasks)}, done {len(done)}, to do {len(todo)}", flush=True)


def work(t):
    z, typ, i, rho = t
    target = L.mom3(rho)
    v = L.dist_to_separable(target, np.random.default_rng([i, SEED_LEN.get(z, len(z)), len(typ)]), STARTS)
    mu, lam = K.spectra(rho)
    m = K.moments(mu, lam, 4)
    return {"z": z, "typ": typ, "i": i, "res": float(v), "lam_min": float(lam[-1]),
            "C3": float(m["p3"] - m["I3"]), "p2": float(m["p2"]), "p3": float(m["p3"]), "I3": float(m["I3"])}


if __name__ == "__main__":
    with Pool(WORKERS) as P, open(FN, "a") as fo:
        for k, r in enumerate(P.imap_unordered(work, todo)):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if k % 20 == 0:
                print(k, r["z"], r["typ"], f"{r['res']:.2e}", flush=True)
    print("done")
