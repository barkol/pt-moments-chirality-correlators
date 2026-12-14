"""Monte Carlo, qubit-qutrit: k = 3 (P3PPT, D3, OPPT3, C3) and k = 4 (HANKEL4, D4, OPPT4 for d = 6, C4).
Separable bounds: |C3| <= 1/36 + 1e-6 (certificate), |C4| <= 1/27 (numerical maximisation).
Checkpoints: data/criteria_comparison/mc2x3/<ensemble>/part_XXXX.npz; a restart skips the existing parts.
Usage: python code/criteria_comparison/mc_2x3.py [N_per_ensemble] [CHUNK] [WORKERS]
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_paths import out  # noqa: E402
import criteria as K  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
CHUNK = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 24
TOL = 1e-10
B3 = 1 / 36 + 1e-6
B4 = 1 / 27
OUT = out("criteria_comparison", "mc2x3", is_dir=True)
dA, dB, d = 2, 3, 6
ENS = {
    "HS": lambda n, r: K.ens_hs(n, r, d),
    "Bures": lambda n, r: K.ens_bures(n, r, d),
    "rank2": lambda n, r: K.ens_rank(n, r, 2, d),
    "rank3": lambda n, r: K.ens_rank(n, r, 3, d),
    "rank4": lambda n, r: K.ens_rank(n, r, 4, d),
    "pure+sep": lambda n, r: K.ens_pure_plus_sep(n, r, dA, dB),
    "Bloch(filter/color)": lambda n, r: K.ens_bloch(n, r, dA, dB),
    "pure+white": lambda n, r: K.ens_pure_white(n, r, dA, dB),
}
KEYS = ["ENT", "P3PPT", "D3", "OPPT3", "C3", "HANKEL4", "D4", "OPPT4", "C4"]


def oppt4_one(args):
    p2, p3, p4 = args
    return K.oppt4_detects(p2, p3, p4, d, TOL)


def main():
    t0 = time.time()
    with Pool(WORKERS) as P:
        for name, gen in ENS.items():
            dd = OUT / name.replace("/", "_")
            dd.mkdir(parents=True, exist_ok=True)
            for ip in range(N // CHUNK):
                fn = dd / f"part_{ip:04d}.npz"
                if fn.exists():
                    continue
                rng = np.random.default_rng([K.seed_crc("2x3", name), ip])
                rho = gen(CHUNK, rng)
                mu, lam = K.spectra(rho, dA, dB)
                m = K.moments(mu, lam, 4)
                C3 = m["p3"] - m["I3"]
                C4 = m["p4"] - m["I4"]
                ent = lam[:, -1] < -TOL
                k3 = K.criteria_k3(m, TOL)
                k3["C3"] = np.abs(C3) > B3 + TOL
                e1, e2, e3, e4 = K.e_sym(m, d)
                f = {"ENT": ent, **k3, "HANKEL4": k3["P3PPT"], "D4": (e3 < -TOL) | (e4 < -TOL),
                     "C4": np.abs(C4) > B4 + TOL}
                # OPPT4: for the entangled states missed by OPPT3, plus 200 PPT states (false-alarm control)
                o4 = f["OPPT3"].copy()
                idx = np.where(ent & ~f["OPPT3"])[0]
                ppt = np.where(~(lam[:, -1] < 0))[0][:200]
                allidx = np.concatenate([idx, ppt])
                r = P.map(oppt4_one, [(m["p2"][i], m["p3"][i], m["p4"][i]) for i in allidx], chunksize=8)
                r = np.array(r, bool)
                o4[idx] = r[:len(idx)]
                if r[len(idx):].any():
                    raise RuntimeError(f"OPPT4 false alarm on a PPT state ({name})")
                f["OPPT4"] = o4
                for k in KEYS[1:]:
                    bad = f[k] & ~(lam[:, -1] < 0)
                    if k != "OPPT4" and bad.any():
                        raise RuntimeError(f"{k} detected a PPT state ({bad.sum()}x) in {name}")
                bits = np.stack([f[k] for k in KEYS], 1)
                code = (bits * (1 << np.arange(len(KEYS)))).sum(1).astype(np.int32)
                cnt = np.bincount(code, minlength=1 << len(KEYS))
                adv4 = np.where(f["C4"] & ~f["OPPT4"])[0][:2000]
                adv3 = np.where(f["C3"] & ~f["OPPT3"])[0][:2000]
                tmp = str(fn) + ".tmp.npz"
                np.savez_compressed(tmp, cnt=cnt, keys=np.array(KEYS), rho_adv4=rho[adv4], rho_adv3=rho[adv3],
                                    maxC3sep=np.abs(C3[~(lam[:, -1] < 0)]).max(initial=0),
                                    maxC4sep=np.abs(C4[~(lam[:, -1] < 0)]).max(initial=0))
                os.replace(tmp, fn)
                print(f"{name} {ip+1}/{N//CHUNK} ent={ent.mean():.3f} oppt4-evaluated={len(allidx)} t={time.time()-t0:.0f}s", flush=True)
    summ = {}
    for name in ENS:
        dd = OUT / name.replace("/", "_")
        fs = [dd / x for x in sorted(os.listdir(dd)) if x.startswith("part_") and not x.endswith("tmp.npz")]
        summ[name] = {"cnt": sum(np.load(x)["cnt"] for x in fs).tolist(),
                      "maxC3sep": float(max(np.load(x)["maxC3sep"] for x in fs)),
                      "maxC4sep": float(max(np.load(x)["maxC4sep"] for x in fs))}
    json.dump({"keys": KEYS, "data": summ, "N": N}, open(out("criteria_comparison", "mc2x3_counts.json"), "w"))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
