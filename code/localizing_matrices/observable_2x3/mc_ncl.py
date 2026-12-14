"""Monte Carlo: localising-matrix criteria (NCL3/NCL4) and other invariant criteria vs optimal PT-moment
criteria (p3-OPPT, p4-OPPT), 2x3 (and 2x2 as a sanity run).

Per chunk we store packed boolean flags for all criteria + lam_min, lam_2 (so any Venn statistic and
'two negative PT eigenvalues' subsets can be computed later), and samples of interesting states.
Checkpoint: data/localizing_matrices/observable_2x3/mc_<dim>/<ens>/part_XXXX.npz (not stored in the repository),
resume skips existing parts (atomic os.replace). Outputs of the stored run: tables_<dim>.json (tables.py).
Usage: python code/localizing_matrices/observable_2x3/mc_ncl.py 2x3|2x2 N CHUNK WORKERS
"""
import os, time
import numpy as np
from multiprocessing import Pool
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import criteria as K  # noqa: E402
import other_criteria, ncl  # noqa: E402

DIM = sys.argv[1]; N = int(sys.argv[2]); CHUNK = int(sys.argv[3]); NW = int(sys.argv[4])
dA, dB = (2, 3) if DIM == "2x3" else (2, 2)
d = dA * dB
TOL = 1e-10
OUT = str(out("localizing_matrices", "observable_2x3", f"mc_{DIM}", is_dir=True))


def ens_near_boundary(n, rng):
    """Entangled states pushed towards the PPT boundary along white noise: rho_t = (1-t) rho + t 1/d with
    lam_min(rho_t^Gamma) = -eps, eps ~ U(0, 0.01) (HS seeds)."""
    rho = K.ens_hs(n, rng, d)
    eps = rng.uniform(0, 0.01, n)
    out = np.empty_like(rho)
    for i in range(n):
        f = lambda t: np.linalg.eigvalsh(K.pt_A((1 - t) * rho[i:i+1] + t * np.eye(d)[None] / d, dA, dB))[0, 0] + eps[i]
        if f(0.0) > 0:
            out[i] = rho[i]; continue
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = (lo + hi) / 2
            if f(mid) < 0: lo = mid
            else: hi = mid
        out[i] = (1 - lo) * rho[i] + lo * np.eye(d) / d
    return out


def ens_pure_colour(n, rng):
    """q|psi><psi| + (1-q)|ab><ab| (coloured, product noise)."""
    q = rng.uniform(0, 1, n)[:, None, None]
    return q * K.proj(K.random_pure(n, d, rng)) + (1 - q) * K.proj(K.random_products(n, rng, dA, dB))


ENS = {
    "HS": lambda n, r: K.ens_hs(n, r, d), "Bures": lambda n, r: K.ens_bures(n, r, d),
    "rank2": lambda n, r: K.ens_rank(n, r, 2, d), "rank3": lambda n, r: K.ens_rank(n, r, 3, d),
    "rank4": lambda n, r: K.ens_rank(n, r, 4, d),
    "pure+sep": lambda n, r: K.ens_pure_plus_sep(n, r, dA, dB),
    "pure+white": lambda n, r: K.ens_pure_white(n, r, dA, dB),
    "pure+color": ens_pure_colour,
    "Bloch": lambda n, r: K.ens_bloch(n, r, dA, dB),
    "PPT_boundary": ens_near_boundary,
}
KEYS = None


def o4(a):
    return K.oppt4_detects(*a, d, TOL)


def flags(rho, P):
    v = other_criteria.invariants(rho) if DIM == "2x3" else None
    mu, lam = K.spectra(rho, dA, dB)
    m = K.moments(mu, lam, 4)
    ent = lam[:, -1] < -TOL
    k3 = K.criteria_k3(m, TOL)
    f = {"ENT": ent, "OPPT3": k3["OPPT3"], "P3PPT": k3["P3PPT"],
         "C3": np.abs(m["p3"] - m["I3"]) > 1 / 36 + 1e-6 + TOL, "C4": np.abs(m["p4"] - m["I4"]) > 1 / 27 + TOL}
    if DIM == "2x3":
        idx = np.where(ent & ~k3["OPPT3"])[0]
        ppt = np.where(~ent)[0][:100]
        allidx = np.concatenate([idx, ppt])
        r = np.array(P.map(o4, [(m["p2"][i], m["p3"][i], m["p4"][i]) for i in allidx], chunksize=8), bool)
        if r[len(idx):].any():
            raise RuntimeError("OPPT4 false alarm on a PPT state")
        O4 = k3["OPPT3"].copy(); O4[idx] = r[:len(idx)]
        c = other_criteria.criteria(v, TOL, with_red4=False)
        for kk in ("REN2", "REN3", "REN4", "PTM3", "PTM4", "DV3", "RED3", "CCNRM4"):
            f[kk] = c[kk]
    else:
        e1, e2, e3, e4 = K.e_sym(m, 4)
        O4 = ent.copy()     # 2x2: p4-OPPT = PPT (spectrum fixed by moments)
    f["OPPT4"] = O4
    det, M = ncl.detect(rho, dA, dB)
    f.update(det)
    for kk, vv in f.items():
        if kk != "ENT" and (vv & ~ent).any():
            raise RuntimeError(f"{kk} fired on a PPT state ({(vv & ~ent).sum()}x)")
    return f, lam, M


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with Pool(NW) as P:
        for name, gen in ENS.items():
            dd = os.path.join(OUT, name); os.makedirs(dd, exist_ok=True)
            for ip in range(N // CHUNK):
                fn = os.path.join(dd, f"part_{ip:04d}.npz")
                if os.path.exists(fn):
                    continue
                rng = np.random.default_rng([K.seed_crc(DIM, name), ip])
                rho = gen(CHUNK, rng)
                f, lam, M = flags(rho, P)
                keys = sorted(f)
                bits = np.packbits(np.stack([f[k] for k in keys], 1), axis=0)
                ent = f["ENT"]
                s4 = np.where(f["NCL4"] & ~f["OPPT4"])[0][:200]
                s3 = np.where(f["NCL3"] & ~f["OPPT3"])[0][:200]
                und = np.where(ent & ~f["OPPT4"] & ~f["NCL4"])[0][:200]
                tmp = fn + ".tmp.npz"
                np.savez_compressed(tmp, keys=np.array(keys), bits=bits, n=len(rho), lam=lam[:, ::-1][:, :2],
                                    rho_ncl4=rho[s4], rho_ncl3=rho[s3], rho_und4=rho[und])
                os.replace(tmp, fn)
                print(f"{DIM} {name} {ip+1}/{N//CHUNK} ent {ent.mean():.3f} OPPT4 {f['OPPT4'][ent].mean():.3f} "
                      f"NCL4&~OPPT4 {(f['NCL4'] & ~f['OPPT4']).sum()} NCL3&~OPPT3 {(f['NCL3'] & ~f['OPPT3']).sum()} "
                      f"t={time.time()-t0:.0f}s", flush=True)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
