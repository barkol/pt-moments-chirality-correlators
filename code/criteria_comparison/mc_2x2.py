"""Monte Carlo, two qubits: fraction of the entangled states detected by every criterion with k = 3 and k = 4 copies.

Checkpoints: data/criteria_comparison/mc2x2/<ensemble>/part_XXXX.npz (one part = CHUNK states); a restart skips the
existing parts. Every part has its own seed (ensemble, part number), so the result does not depend on interruptions.
Usage: python code/criteria_comparison/mc_2x2.py [N_per_ensemble] [CHUNK]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_paths import out  # noqa: E402
import criteria as K  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
CHUNK = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
TOL = 1e-10
OUT = out("criteria_comparison", "mc2x2", is_dir=True)
KEYS = ["ENT", "P3PPT", "D3", "OPPT3", "C3", "C3neg", "C4", "C4neg", "C4pos", "D4"]
MAXSAVE = 4000  # number of "advantage" states stored per part


def compute(rho):
    mu, lam = K.spectra(rho)
    m = K.moments(mu, lam, 4)
    k3 = K.criteria_k3(m, TOL)
    k4 = K.criteria_k4(m, tol=TOL, with_oppt4=False)
    C3 = m["p3"] - m["I3"]
    C4 = m["p4"] - m["I4"]
    f = {"ENT": lam[:, -1] < -TOL, **k3, "C3neg": C3 < -K.B3 - TOL,
         "C4": k4["C4"], "C4neg": C4 < -K.B4 - TOL, "C4pos": C4 > K.B4 + TOL, "D4": k4["D4"]}
    # guard: no criterion may fire on a PPT state
    for k in KEYS[1:]:
        bad = f[k] & ~(lam[:, -1] < 0)
        if bad.any():
            raise RuntimeError(f"criterion {k} detected a PPT state ({bad.sum()}x)")
    # D4 (e4 = prod lam < 0) equals PPT for 2x2 exactly; numerically they differ only at the boundary.
    # Nothing is discarded: all mismatches are counted and stored; away from the boundary (|lam_min| > 1e-6
    # and |e4| > 1e-12) a mismatch is an error and stops the run.
    mism = f["D4"] != f["ENT"]
    regular = (np.abs(lam[:, -1]) > 1e-6) & (np.abs(np.prod(lam, 1)) > 1e-12)
    if (mism & regular).any():
        raise RuntimeError(f"D4 != PPT for 2x2 away from the boundary ({(mism & regular).sum()}x)")
    compute.mismatch = {"n_D4_ne_PPT": int(mism.sum()), "max_abs_lammin_mismatch": float(np.abs(lam[mism, -1]).max(initial=0)),
                        "max_abs_e4_mismatch": float(np.abs(np.prod(lam[mism], 1)).max(initial=0))}
    return f, m, lam, mu, C3, C4


def main():
    t0 = time.time()
    for name, gen in K.ENSEMBLES_2x2.items():
        d = OUT / name.replace("/", "_")
        d.mkdir(parents=True, exist_ok=True)
        nparts = N // CHUNK
        for ip in range(nparts):
            fn = d / f"part_{ip:04d}.npz"
            if fn.exists():
                continue
            seed = [K.seed_crc("", name), ip]
            rng = np.random.default_rng(seed)
            rho = gen(CHUNK, rng)
            f, m, lam, mu, C3, C4 = compute(rho)
            bits = np.stack([f[k] for k in KEYS], 1)
            code = (bits * (1 << np.arange(len(KEYS)))).sum(1).astype(np.int32)
            cnt = np.bincount(code, minlength=1 << len(KEYS))
            adv = np.where(f["C3"] & ~f["OPPT3"] | f["C4"] & ~f["OPPT3"])[0][:MAXSAVE]
            und = np.where(f["ENT"] & ~f["OPPT3"] & ~f["C3"])[0][:MAXSAVE]
            tmp = str(fn) + ".tmp.npz"
            np.savez_compressed(tmp, cnt=cnt, keys=np.array(KEYS), **compute.mismatch,
                                rho_adv=rho[adv], rho_und=rho[und],
                                mom=np.stack([m[k] for k in ["p2", "p3", "p4", "I3", "I4"]] + [lam[:, -1]], 1)[:20000])
            os.replace(tmp, fn)
            print(f"{name} part {ip+1}/{nparts}  ent={f['ENT'].mean():.3f}  t={time.time()-t0:.0f}s", flush=True)
    # summary
    summ = {}
    mism = {}
    for name in K.ENSEMBLES_2x2:
        d = OUT / name.replace("/", "_")
        fs = [d / f for f in sorted(os.listdir(d)) if f.startswith("part_") and not f.endswith("tmp.npz")]
        cnt = sum(np.load(f)["cnt"] for f in fs)
        summ[name] = cnt.tolist()
        nz = [np.load(f) for f in fs]
        mism[name] = {"n_D4_ne_PPT": int(sum(int(z["n_D4_ne_PPT"]) for z in nz)),
                      "max_abs_lammin": float(max(float(z["max_abs_lammin_mismatch"]) for z in nz)),
                      "max_abs_e4": float(max(float(z["max_abs_e4_mismatch"]) for z in nz))}
    json.dump({"keys": KEYS, "counts": summ, "N": N, "mismatches_D4_PPT": mism},
              open(out("criteria_comparison", "mc2x2_counts.json"), "w"))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
