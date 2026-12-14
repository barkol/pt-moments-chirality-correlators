"""Refinement pass for 'open' fibre-search targets (cost >= 1e-12, not NCL4): M = 14 product terms,
warm start from the previous best (padded with 4 small random terms) + random restarts.
Resumable: data/localizing_matrices/observable_2x3/ceiling_k4_ref.jsonl.
Usage: python code/localizing_matrices/observable_2x3/ceiling_refine.py starts workers"""
import json, os, time
import numpy as np
from multiprocessing import Pool
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import fibre as W, ncl  # noqa: E402

STARTS = int(sys.argv[1]); NW = int(sys.argv[2]); M = 14
z = np.load(inp("localizing_matrices", "observable_2x3", "ceiling_k4_targets.npz")); rho, ens = z["rho"], z["ens"]
det, _ = ncl.detect(rho)
prev = {}
for l in open(inp("localizing_matrices", "observable_2x3", "ceiling_k4.jsonl")):
    r = json.loads(l); prev[r["i"]] = r
OUT = out("localizing_matrices", "observable_2x3", "ceiling_k4_ref.jsonl")
done = set(json.loads(l)["i"] for l in open(OUT)) if OUT.exists() else set()


def work(i):
    ev = W.Evaluator(2, 3, 4)
    rng = np.random.default_rng([i, 7])
    x0 = np.array(prev[i]["x"]); M0 = prev[i]["M"]
    pad = 1e-2 * rng.normal(size=(M - M0) * 10)
    t0 = time.time()
    c, x = W.search(ev(rho[i][None])[0], ev, M, rng, starts=STARTS, iters=1500, x0s=[np.r_[x0, pad]])
    return {"i": int(i), "cost": float(c), "cost_prev": prev[i]["cost"], "M": M, "starts": STARTS, "t": time.time() - t0}


if __name__ == "__main__":
    todo = [i for i in prev if prev[i]["cost"] >= 1e-12 and not det["NCL4"][i] and i not in done]
    print(len(todo), "to refine", flush=True)
    with Pool(NW) as P, open(OUT, "a") as f:
        for r in P.imap_unordered(work, todo):
            r["ens"] = str(ens[r["i"]]); f.write(json.dumps(r) + "\n"); f.flush()
            print(r, flush=True)
