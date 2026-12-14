"""Ceiling of ALL LU-invariant k-copy criteria on states missed by OPPT_k (2x3).

For each target rho (entangled, not detected by p_k-OPPT) search a separable sigma with identical
connected k'-copy invariants for all k' <= k (fibre search, fibre.py).
  cost < 1e-12  -> 'matched'  : some separable state has the same k-copy data -> undetectable by ANY
                               LU-invariant k-copy criterion
  otherwise     -> best cost recorded (large cost = optimal k-copy criterion detects rho; numerical)
Resumable: results appended to data/localizing_matrices/observable_2x3/ceiling_k{k}{TAG}.jsonl, targets fixed in
ceiling_k{k}{TAG}_targets.npz. Environment: CEILING_TAG (suffix of both file names), CEILING_OUT (other results file
for the same targets, e.g. ceiling_k4_local.jsonl), CEILING_DONE_EXTRA (colon-separated jsonl files whose targets
count as done), CEILING_START (first target index), CEILING_REVERSE (reverse order).
Usage: python code/localizing_matrices/observable_2x3/ceiling.py k n_per_ensemble starts M workers
"""
import os, json, time
import numpy as np
from multiprocessing import Pool
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import criteria as K  # noqa: E402
import fibre as W  # noqa: E402

k = int(sys.argv[1]); NPER = int(sys.argv[2]); STARTS = int(sys.argv[3]); M = int(sys.argv[4]); NW = int(sys.argv[5])
TAG = os.environ.get("CEILING_TAG", "")
TOL = 1e-10
TARGETS = inp("localizing_matrices", "observable_2x3", f"ceiling_k{k}{TAG}_targets.npz")
OUT = out("localizing_matrices", "observable_2x3", os.environ.get("CEILING_OUT", f"ceiling_k{k}{TAG}.jsonl"))
ENS = {
    "HS": lambda n, r: K.ens_hs(n, r, 6), "Bures": lambda n, r: K.ens_bures(n, r, 6),
    "rank4": lambda n, r: K.ens_rank(n, r, 4, 6), "pure+sep": lambda n, r: K.ens_pure_plus_sep(n, r, 2, 3),
    "pure+white": lambda n, r: K.ens_pure_white(n, r, 2, 3), "Bloch": lambda n, r: K.ens_bloch(n, r, 2, 3),
}


def targets():
    if TARGETS.exists():
        z = np.load(TARGETS, allow_pickle=True)
        return z["rho"], list(z["ens"])
    rhos, names = [], []
    for name, g in ENS.items():
        rng = np.random.default_rng([K.seed_crc("ceiling", name), k])
        got = 0
        while got < NPER:
            rho = g(2000, rng)
            mu, lam = K.spectra(rho, 2, 3)
            m = K.moments(mu, lam, 4)
            ent = lam[:, -1] < -TOL
            o3 = K.criteria_k3(m, TOL)["OPPT3"]
            for i in np.where(ent & ~o3)[0]:
                if k == 4 and K.oppt4_detects(m["p2"][i], m["p3"][i], m["p4"][i], 6, TOL):
                    continue
                rhos.append(rho[i]); names.append(name); got += 1
                if got >= NPER:
                    break
    np.savez(out("localizing_matrices", "observable_2x3", f"ceiling_k{k}{TAG}_targets.npz"), rho=np.array(rhos), ens=np.array(names))
    return np.array(rhos), names


def work(args):
    i, rho = args
    ev = W.Evaluator(2, 3, k)
    rng = np.random.default_rng([i, 99])
    t0 = time.time()
    c, x = W.search(ev(rho[None])[0], ev, M, rng, starts=STARTS)
    lam = np.linalg.eigvalsh(K.pt_A(rho[None], 2, 3))[0]
    return {"i": int(i), "cost": float(c), "lam_min": float(lam[0]), "lam2": float(lam[1]),
            "t": time.time() - t0, "x": x.tolist(), "M": M, "starts": STARTS}


if __name__ == "__main__":
    rho, names = targets()
    done = set()
    if OUT.exists():
        for line in open(OUT):
            done.add(json.loads(line)["i"])
    for extra in os.environ.get("CEILING_DONE_EXTRA", "").split(":"):
        if extra and os.path.exists(extra):
            for line in open(extra):
                done.add(json.loads(line)["i"])
    todo = [(i, rho[i]) for i in range(len(rho)) if i not in done]
    todo = [t for t in todo if t[0] >= int(os.environ.get("CEILING_START", "0"))]
    if os.environ.get("CEILING_REVERSE"):
        todo = todo[::-1]
    print(f"k={k}: {len(rho)} targets, {len(done)} done, {len(todo)} to do", flush=True)
    t0 = time.time()
    with Pool(NW) as P, open(OUT, "a") as f:
        for r in P.imap_unordered(work, todo):
            r["ens"] = names[r["i"]]
            f.write(json.dumps(r) + "\n"); f.flush()
            print(f"{r['i']} {r['ens']} cost {r['cost']:.2e} lam_min {r['lam_min']:.4f} t {r['t']:.0f}s total {time.time()-t0:.0f}s", flush=True)
