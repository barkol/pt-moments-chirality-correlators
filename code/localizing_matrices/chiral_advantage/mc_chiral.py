"""Does the advantage of the localizing (Gram) matrices over the optimal PT-moment criteria
(p_k-OPPT, Yu-Imai-Guehne) come from the PT-odd (chiral) part of the k-copy data?

For every state we evaluate all localizing matrices L (ncl.matrices: L3[Y,Z,Q], L4[P,Q]) in three versions:
  F : L(rho)                         full matrix (all k-copy invariants)
  S : (L(rho) + L(rho^Gamma)) / 2    PT-symmetrized; for k = 3 this is exactly Scala-Sarbicki M-bar
  T : L(rho^Gamma)                   PT-image (also >= 0 on separable states; diagnostic)
Justification of S: entries of L are permutation invariants Tr[(P_s x P_t) rho^{xk}];
L(rho^Gamma) maps every invariant (s|t) to (s^-1|t). rho separable => rho^Gamma separable => L(rho), L(rho^Gamma)
>= 0 => S >= 0. S depends only on PT-even invariants (those accessible with local product randomized
measurements, Wyderka et al. PRL 131, 090201).
Scalars: C3 = mu3 - I3, C4 = mu4 - I4 (|C3| > 1/36, |C4| > 1/27).
Benchmarks: OPPT3, OPPT4 (criteria.py, YIG).

Checkpoints: data/localizing_matrices/chiral_advantage/mc_<dim>/<ens>/part_XXXX.npz (atomic os.replace; these parts
are not stored in the repository); resume skips existing parts. Outputs of the stored run: results_<dim>.json (analysis.py).
Usage: python code/localizing_matrices/chiral_advantage/mc_chiral.py DIM WORKERS [ENS,ENS,...]   (DIM = 2x3 | 2x2)
"""
import os, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import criteria as K  # noqa: E402
import ncl  # noqa: E402

DIM = sys.argv[1]; NW = int(sys.argv[2])
dA, dB = (2, 3) if DIM == "2x3" else (2, 2)
d = dA * dB
TOL = 1e-10          # entanglement / OPPT tolerance (as in observable_2x3/mc_ncl.py)
TOLL = 1e-9          # relative tolerance of lambda_min(L)/||L|| (as in ncl.detect)
CHUNK = int(os.environ.get("MC_CHUNK", 4000))
OUT = str(out("localizing_matrices", "chiral_advantage", f"mc_{DIM}", is_dir=True))
TARGET_ENT = 100_000
# entangled fractions from the observable_2x3 runs (for the number of parts); 6% margin, checked at the end
FRAC = {"2x3": {"HS": .973, "Bures": .999, "rank4": 1.0, "pure+sep": .918, "pure+white": .677, "Bloch": .838},
        "2x2": {"HS": .757, "Bures": .926, "rank4": .760, "pure+sep": .717, "pure+white": .516, "Bloch": .756}}
NCTRL = 5   # control ensembles: 5 x 4000 = 2e4 states each


def ens_ppt_boundary(n, rng):
    """PPT (= separable in 2x2, 2x3) states close to the PPT boundary: HS seed mixed with white noise until
    lam_min(rho^Gamma) = +eps, eps ~ U(0, 0.01)."""
    rho = K.ens_hs(n, rng, d)
    eps = rng.uniform(0, 0.01, n)
    out = np.empty_like(rho)
    I = np.eye(d)[None] / d
    for i in range(n):
        f = lambda t: np.linalg.eigvalsh(K.pt_A((1 - t) * rho[i:i+1] + t * I, dA, dB))[0, 0] - eps[i]
        if f(0.0) >= 0:
            lo, hi = 0.0, 0.0
        else:
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = (lo + hi) / 2
                if f(mid) < 0: lo = mid
                else: hi = mid
        out[i] = (1 - hi) * rho[i] + hi * I[0]
    return out


ENS = {
    "HS": lambda n, r: K.ens_hs(n, r, d), "Bures": lambda n, r: K.ens_bures(n, r, d),
    "rank4": lambda n, r: K.ens_rank(n, r, 4, d),
    "pure+sep": lambda n, r: K.ens_pure_plus_sep(n, r, dA, dB),
    "pure+white": lambda n, r: K.ens_pure_white(n, r, dA, dB),
    "Bloch": lambda n, r: K.ens_bloch(n, r, dA, dB),
    # controls: every criterion must stay silent
    "CONTROL_products": lambda n, r: K.separable_mixture(n, r, int(r.integers(1, 9)), dA, dB),
    "CONTROL_PPT_boundary": ens_ppt_boundary,
}
MATS = None


def nparts(name):
    if name.startswith("CONTROL"):
        return NCTRL
    return int(np.ceil(1.06 * TARGET_ENT / (FRAC[DIM][name] * CHUNK)))


def lmin(L):
    nrm = np.linalg.norm(L, axis=(1, 2))
    return np.linalg.eigvalsh(L)[:, 0] / np.where(nrm > 0, nrm, 1)


def evaluate(rho):
    mu, lam = K.spectra(rho, dA, dB)
    m = K.moments(mu, lam, 4)
    ent = lam[:, -1] < -TOL
    k3 = K.criteria_k3(m, TOL)
    f = {"ENT": ent, "OPPT3": k3["OPPT3"],
         "C3": np.abs(m["p3"] - m["I3"]) > 1 / 36 + 1e-6 + TOL,
         "C4": np.abs(m["p4"] - m["I4"]) > 1 / 27 + TOL}
    if DIM == "2x3":
        O4 = k3["OPPT3"].copy()
        idx = np.where(ent & ~k3["OPPT3"])[0]
        # oppt4_detects: KKT enumeration with SLSQP fallback when the enumeration finds no critical point
        # (criteria_k4 would count such a NaN as a detection; the guard below catches that case)
        for i in idx:
            O4[i] = K.oppt4_detects(m["p2"][i], m["p3"][i], m["p4"][i], d, TOL)
        for i in np.where(~ent)[0][:100]:    # guard: OPPT4 never fires on PPT states
            if K.oppt4_detects(m["p2"][i], m["p3"][i], m["p4"][i], d, TOL):
                raise RuntimeError("OPPT4 false alarm on a PPT state")
    else:
        O4 = ent.copy()                      # 2x2: spectrum of rho^Gamma fixed by mu2..mu4
    f["OPPT4"] = O4
    MF = ncl.matrices(rho, dA, dB)
    MT = ncl.matrices(K.pt_A(rho, dA, dB), dA, dB)
    lm = {}
    for name in MF:
        F, T = MF[name], MT[name]
        S = (F + T) / 2
        for tag, X in (("F", F), ("S", S), ("T", T)):
            v = lmin(X)
            lm[f"{tag}:{name}"] = v.astype(np.float32)
            f[f"{tag}:{name}"] = v < -TOLL
    for kk, vv in f.items():
        if kk != "ENT" and (vv & ~ent).any():
            raise RuntimeError(f"{kk} fired on a PPT state ({(vv & ~ent).sum()}x)")
    return f, lm, m, lam


def task(arg):
    name, ip = arg
    dd = os.path.join(OUT, name)
    fn = os.path.join(dd, f"part_{ip:04d}.npz")
    if os.path.exists(fn):
        return name, ip, None
    t0 = time.time()
    rng = np.random.default_rng([K.seed_crc("chiral" + DIM, name), ip])
    rho = ENS[name](CHUNK, rng)
    f, lm, m, lam = evaluate(rho)
    keys = sorted(f)
    bits = np.packbits(np.stack([f[k] for k in keys], 1), axis=0)
    lkeys = sorted(lm)
    A4 = np.where(f["ENT"] & ~f["OPPT4"] & np.any([f[k] for k in f if k.startswith("F:")], 0))[0][:100]
    tmp = fn + ".tmp.npz"
    np.savez_compressed(tmp, keys=np.array(keys), bits=bits, n=len(rho),
                        lkeys=np.array(lkeys), lmin=np.stack([lm[k] for k in lkeys], 1),
                        mom=np.stack([m[k] for k in ("p2", "p3", "p4", "I2", "I3", "I4")], 1),
                        lam=lam[:, ::-1][:, :2], rho_A4=rho[A4])
    os.replace(tmp, fn)
    return name, ip, (int(f["ENT"].sum()), time.time() - t0)


def main():
    names = sys.argv[3].split(",") if len(sys.argv) > 3 else list(ENS)
    tasks = []
    for name in names:
        os.makedirs(os.path.join(OUT, name), exist_ok=True)
        tasks += [(name, ip) for ip in range(nparts(name))]
    todo = [t for t in tasks if not os.path.exists(os.path.join(OUT, t[0], f"part_{t[1]:04d}.npz"))]
    print(f"{DIM}: {len(tasks)} parts, {len(todo)} to do, workers {NW}", flush=True)
    t0 = time.time(); done = 0
    with Pool(NW) as P:
        for name, ip, info in P.imap_unordered(task, todo):
            done += 1
            print(f"{DIM} {name} part {ip} ent {info[0]} dt {info[1]:.0f}s  [{done}/{len(todo)}, "
                  f"t={time.time()-t0:.0f}s]", flush=True)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
