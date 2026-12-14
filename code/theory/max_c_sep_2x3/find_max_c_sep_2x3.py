#!/usr/bin/env python
"""Numerical maximisation of |C3| and |C4| over separable qubit-qutrit (2x3) states.

Procedure (applied to C4 and C3):
  * separable state = convex mixture of n pure product states |a_i>|b_i>,
    n = 2..6; weights by softmax, qubit by 2 angles, qutrit by 4 angles;
  * for every n: 3000 Nelder-Mead runs (maxiter 15000, xatol 1e-13,
    fatol 1e-15) from x0 = RandomState(trial).randn(n_params), trial = 0..2999;
  * objective -|C_k|, C_k = Tr[(rho^{T_A})^k] - Tr[rho^k].
Total: 3000 x 5 = 1.5e4 local optimisations per k (k = 3 and k = 4).

Output: JSON with max 27|C4| and max 36|C3| per n and overall, the best
parameters, seeds, software versions and wall time.
Checkpoints: one part-file per (k, n, chunk) in --ckpt; a restart skips
finished chunks.

Usage:
  python find_max_c_sep_2x3.py [--out PATH] [--trials 3000] [--workers 24] [--ckpt DIR]
Defaults: --out data/max_c_sep_2x3/max_c_sep_2x3.json, --ckpt data/max_c_sep_2x3/checkpoints (both under $REPRO_OUTPUT
when set). The archived run (3000 trials) took about 2 h on 24 cores; --trials 20 --chunk 5 is a quick check (~4 min on 4 cores).
"""
import argparse, json, os, platform, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import scipy
from scipy.optimize import minimize
from multiprocessing import Pool

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
from repo_paths import out as out_path

DA, DB = 2, 3
D = DA * DB


def pt(rho):
    return rho.reshape(DA, DB, DA, DB).transpose(2, 1, 0, 3).reshape(D, D)


def C_k(rho, k):
    r2 = pt(rho)
    return float(np.real(np.trace(np.linalg.matrix_power(r2, k))
                         - np.trace(np.linalg.matrix_power(rho, k))))


def negativity(rho):
    e = np.linalg.eigvalsh(pt(rho))
    return float(sum(abs(x) for x in e if x < -1e-12))


def qubit(t, p):
    return np.array([np.cos(t / 2), np.sin(t / 2) * np.exp(1j * p)])


def qutrit(t1, p1, t2, p2):
    c1, s1, c2, s2 = np.cos(t1 / 2), np.sin(t1 / 2), np.cos(t2 / 2), np.sin(t2 / 2)
    return np.array([c1, s1 * c2 * np.exp(1j * p1), s1 * s2 * np.exp(1j * p2)])


def params_to_rho(x, n):
    w = np.exp(x[:n] - np.max(x[:n]))
    w /= w.sum()
    rho = np.zeros((D, D), dtype=complex)
    i = n
    for j in range(n):
        a = qubit(x[i], x[i + 1]); i += 2
        b = qutrit(x[i], x[i + 1], x[i + 2], x[i + 3]); i += 4
        psi = np.kron(a, b)
        rho += w[j] * np.outer(psi, psi.conj())
    return rho


def objective(x, n, k):
    return -abs(C_k(params_to_rho(x, n), k))


def run_chunk(args):
    k, n, t0, t1 = args
    npar = n + 6 * n
    best, bx, bt = 0.0, None, -1
    for trial in range(t0, t1):
        x0 = np.random.RandomState(trial).randn(npar) * 1.0
        res = minimize(objective, x0, args=(n, k), method="Nelder-Mead",
                       options={"maxiter": 15000, "xatol": 1e-13, "fatol": 1e-15})
        v = -res.fun
        if v > best:
            best, bx, bt = v, res.x.copy(), trial
    return {"k": k, "n": n, "t0": t0, "t1": t1, "best": best,
            "best_trial": bt, "x": None if bx is None else bx.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--trials", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    a.out = a.out or str(out_path("max_c_sep_2x3", "max_c_sep_2x3.json"))
    a.ckpt = a.ckpt or str(out_path("max_c_sep_2x3", "checkpoints", is_dir=True))
    ck = Path(a.ckpt); ck.mkdir(parents=True, exist_ok=True)
    tasks = []
    for k in (4, 3):
        for n in (2, 3, 4, 5, 6):
            for t0 in range(0, a.trials, a.chunk):
                t1 = min(a.trials, t0 + a.chunk)
                f = ck / f"k{k}_n{n}_{t0:05d}_{t1:05d}.json"
                if not f.exists():
                    tasks.append((k, n, t0, t1))
    print(f"chunks to do: {len(tasks)} (workers {a.workers})", flush=True)
    tstart = time.time()
    done = 0
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(run_chunk, tasks):
            f = ck / f"k{r['k']}_n{r['n']}_{r['t0']:05d}_{r['t1']:05d}.json"
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(r)); tmp.replace(f)
            done += 1
            if done % 20 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} chunks, {time.time()-tstart:.0f} s", flush=True)
    # aggregate (all chunks must be present)
    out = {"description": "max |C_k| over separable 2x3 states (mixtures of n pure product states)",
           "procedure": {"n_terms": [2, 3, 4, 5, 6], "trials_per_n": a.trials,
                         "seed": "x0 = numpy.random.RandomState(trial).randn(7n), trial = 0..trials-1",
                         "optimizer": "scipy Nelder-Mead, maxiter 15000, xatol 1e-13, fatol 1e-15",
                         "total_local_optimisations_per_k": 5 * a.trials},
           "software": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                        "platform": platform.platform()},
           "date": time.strftime("%Y-%m-%d"), "results": {}}
    for k, scale in ((4, 27), (3, 36)):
        per_n = {}
        for n in (2, 3, 4, 5, 6):
            parts = []
            for t0 in range(0, a.trials, a.chunk):
                t1 = min(a.trials, t0 + a.chunk)
                f = ck / f"k{k}_n{n}_{t0:05d}_{t1:05d}.json"
                if not f.exists():
                    sys.exit(f"ERROR: missing checkpoint {f}")
                parts.append(json.loads(f.read_text()))
            b = max(parts, key=lambda p: p["best"])
            x = np.array(b["x"])
            rho = params_to_rho(x, n)
            per_n[str(n)] = {"max_abs_C": b["best"], f"max_{scale}_abs_C": scale * b["best"],
                             "best_trial_seed": b["best_trial"],
                             "C_signed_at_best": C_k(rho, k), "negativity_at_best": negativity(rho),
                             "eigs_at_best": np.sort(np.linalg.eigvalsh(rho))[::-1].tolist(),
                             "params_at_best": b["x"]}
        best_n = max(per_n, key=lambda m: per_n[m]["max_abs_C"])
        out["results"][f"C{k}"] = {"bound": f"1/{scale}", "per_n": per_n,
                                   "overall_max_abs_C": per_n[best_n]["max_abs_C"],
                                   f"overall_max_{scale}_abs_C": per_n[best_n][f"max_{scale}_abs_C"],
                                   "argmax_n": int(best_n),
                                   "exceeds_bound": bool(per_n[best_n]["max_abs_C"] > 1 / scale + 1e-12)}
    out["wall_time_s_this_session"] = time.time() - tstart
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for k, s in ((4, 27), (3, 36)):
        r = out["results"][f"C{k}"]
        print(f"C{k}: max {s}|C{k}| = {r[f'overall_max_{s}_abs_C']:.12f} (n={r['argmax_n']}), "
              f"exceeds 1/{s}: {r['exceeds_bound']}")
    print("saved", a.out)


if __name__ == "__main__":
    main()
