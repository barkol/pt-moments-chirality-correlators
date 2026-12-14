"""Independent check of 'NCL4 & ~OPPT4' samples: p4 inside the SLSQP interval [p4min,p4max] (200 restarts,
independent of the KKT enumeration), plus margins. Samples: mc_2x3/*/part_*.npz of mc_ncl.py (not stored in the repository).
Output: data/localizing_matrices/observable_2x3/verification.json.
Usage: python code/localizing_matrices/observable_2x3/verify.py"""
import glob, json, numpy as np
from multiprocessing import Pool
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import criteria as K, ncl  # noqa: E402

def one(rho):
    mu, lam = K.spectra(rho[None], 2, 3); m = K.moments(mu, lam, 4)
    p2, p3, p4 = m["p2"][0], m["p3"][0], m["p4"][0]
    lo, hi = K.oppt4_slsqp(p2, p3, 6, starts=200)
    lo2, hi2 = K.oppt4_interval(p2, p3, 6)
    det, M = ncl.detect(rho[None], 2, 3)
    lm = min(ncl.lmin(v)[0] for k, v in M.items() if k.startswith("L4"))
    return {"inside_slsqp": bool(lo - 1e-10 <= p4 <= hi + 1e-10), "margin_p4": float(min(p4 - lo, hi - p4)),
            "enum_vs_slsqp": float(max(abs(lo - lo2), abs(hi - hi2))), "lmin_rel": float(lm), "lam_min_PT": float(lam[0, -1]),
            "oppt3": bool(p3 < K.oppt3_min(p2))}

if __name__ == "__main__":
    rh = []
    for f in sorted(glob.glob(str(inp("localizing_matrices", "observable_2x3", "mc_2x3")) + "/*/")):
        r = np.concatenate([np.load(p)["rho_ncl4"] for p in sorted(glob.glob(f + "part_*.npz"))])
        rh += list(r[:40])
    with Pool(8) as P:
        res = P.map(one, rh)
    summ = {"n": len(res), "all_inside": all(r["inside_slsqp"] for r in res),
           "n_outside": sum(not r["inside_slsqp"] for r in res), "any_oppt3": any(r["oppt3"] for r in res),
           "max_enum_vs_slsqp": max(r["enum_vs_slsqp"] for r in res),
           "median_margin_p4": float(np.median([r["margin_p4"] for r in res])),
           "median_lmin_rel": float(np.median([r["lmin_rel"] for r in res])),
           "min_lmin_rel": float(min(r["lmin_rel"] for r in res)), "rows": res}
    json.dump(summ, open(out("localizing_matrices", "observable_2x3", "verification.json"), "w"), indent=1)
    print({k: v for k, v in summ.items() if k != "rows"})
