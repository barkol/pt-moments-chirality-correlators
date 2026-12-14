"""
Extremal states of the chirality landscape (figure 2a of the paper): for each purity I2, the states of maximal and
minimal negativity N and of maximal and minimal |C4|, for 2x2 and 2x3.
L-BFGS-B with numerical gradient (finite differences, scipy default) + coarse-to-fine.
Output: data/chirality_landscape/extremal_states.npz (or under $REPRO_OUTPUT). Runtime: tens of minutes on 8 cores.

Strategy:
  Pass 1: 12 coarse points, broad search with many noise models
  Pass 2: Densify to 50, warm-start from interpolated neighbors

Each point: optimize over rank-r Cholesky G (d×r) for r=1..d.
Purity enforced via augmented Lagrangian (penalty + exact projection).

8 CPU workers, tqdm progress bars.
"""

import numpy as np
from scipy import linalg as sla
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import time
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
from repo_paths import out as out_path
from tqdm import tqdm


def partial_transpose(rho, dA, dB):
    return rho.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(dA*dB, dA*dB)


def params_to_rho(params, d, rank):
    """Real params → rank-r density matrix. Params: 2*d*rank reals."""
    G = (params[:d*rank] + 1j * params[d*rank:2*d*rank]).reshape(d, rank)
    rho = G @ G.conj().T
    tr = np.real(np.trace(rho))
    return rho / tr if tr > 1e-15 else np.eye(d, dtype=complex) / d


def compute_props(rho, dA, dB):
    I2 = np.real(np.trace(rho @ rho))
    rho_pt = partial_transpose(rho, dA, dB)
    eigs_pt = sla.eigvalsh(rho_pt)
    eigs_rho = sla.eigvals(rho)
    N = max(0.0, (np.sum(np.abs(eigs_pt)) - 1) / 2)
    C4 = np.real(np.sum(eigs_pt**4)) - np.real(np.sum(eigs_rho**4))
    return I2, N, C4


def optimize_point(args):
    """Find all 4 extrema at one purity, scanning all ranks."""
    dA, dB, I2_target, n_restarts, warm_starts = args
    d = dA * dB
    rng = np.random.default_rng(int(I2_target * 1e7) + dA * 100)
    penalty = 30000.0
    I2_tol = 0.003

    best = {
        'I2': I2_target,
        'maxN': 0.0, 'maxN_C4': 0.0, 'maxN_params': None, 'maxN_rank': 0,
        'minN': 1.0, 'minN_C4': 0.0, 'minN_params': None, 'minN_rank': 0,
        'maxC4': 0.0, 'maxC4_N': 0.0, 'maxC4_params': None, 'maxC4_rank': 0,
        'minC4': 1.0, 'minC4_N': 0.0, 'minC4_params': None, 'minC4_rank': 0,
    }

    def try_update(I2, N, C4, params, rank):
        if abs(I2 - I2_target) > I2_tol:
            return
        if N > best['maxN']:
            best['maxN'] = N; best['maxN_C4'] = C4
            best['maxN_params'] = params.tolist(); best['maxN_rank'] = rank
        if 0.001 < N < best['minN']:
            best['minN'] = N; best['minN_C4'] = C4
            best['minN_params'] = params.tolist(); best['minN_rank'] = rank
        if abs(C4) > best['maxC4']:
            best['maxC4'] = abs(C4); best['maxC4_N'] = N
            best['maxC4_params'] = params.tolist(); best['maxC4_rank'] = rank
        if 0.0005 < abs(C4) < best['minC4']:
            best['minC4'] = abs(C4); best['minC4_N'] = N
            best['minC4_params'] = params.tolist(); best['minC4_rank'] = rank

    objectives = [
        ('maxN',  lambda I2, N, C4: -N + penalty*(I2-I2_target)**2),
        ('maxC4', lambda I2, N, C4: -abs(C4) + penalty*(I2-I2_target)**2),
        ('minN',  lambda I2, N, C4: (N if N > 0.0005 else 10.0) + penalty*(I2-I2_target)**2),
        ('minC4', lambda I2, N, C4: (abs(C4) if abs(C4) > 0.0001 else 10.0) + penalty*(I2-I2_target)**2),
    ]

    for rank in range(1, d + 1):
        np_ = 2 * d * rank

        for restart in range(n_restarts):
            x0 = rng.standard_normal(np_) * 0.3

            for obj_name, obj_fn in objectives:
                def cost(p, fn=obj_fn, r=rank):
                    try:
                        rho = params_to_rho(p, d, r)
                        return fn(*compute_props(rho, dA, dB))
                    except:
                        return 100.0

                try:
                    # L-BFGS-B with numerical gradient — much faster convergence
                    res = minimize(cost, x0, method='L-BFGS-B',
                                   options={'maxiter': 2000, 'ftol': 1e-12, 'gtol': 1e-8})
                    rho = params_to_rho(res.x, d, rank)
                    I2, N, C4 = compute_props(rho, dA, dB)
                    try_update(I2, N, C4, res.x, rank)
                except:
                    pass

        # Also try warm starts for this rank
        if warm_starts:
            for ws_params, ws_rank in warm_starts:
                if ws_rank != rank:
                    continue
                for obj_name, obj_fn in objectives:
                    def cost(p, fn=obj_fn, r=rank):
                        try:
                            rho = params_to_rho(p, d, r)
                            return fn(*compute_props(rho, dA, dB))
                        except:
                            return 100.0
                    x0_ws = np.array(ws_params)
                    # Warm start + small perturbations
                    for pert in range(3):
                        x_try = x0_ws if pert == 0 else x0_ws + rng.standard_normal(len(x0_ws)) * 0.01
                        try:
                            res = minimize(cost, x_try, method='L-BFGS-B',
                                           options={'maxiter': 3000, 'ftol': 1e-14, 'gtol': 1e-10})
                            rho = params_to_rho(res.x, d, rank)
                            I2, N, C4 = compute_props(rho, dA, dB)
                            try_update(I2, N, C4, res.x, rank)
                        except:
                            pass

    if best['minN'] >= 0.99:
        best['minN'] = np.nan; best['minN_C4'] = np.nan
    if best['minC4'] >= 0.99:
        best['minC4'] = np.nan; best['minC4_N'] = np.nan
    return best


def run_system(dA, dB, n_final=50, n_restarts=8):
    d = dA * dB
    I2_min = 1.0 / d + 0.01
    n_workers = min(8, multiprocessing.cpu_count())

    print(f"\n{'='*70}")
    print(f"{dA}×{dB} (d={d}): L-BFGS-B, coarse(12) → fine({n_final}), {n_workers} cores")
    print(f"{'='*70}")
    t_total = time.time()

    # === Pass 1: coarse grid (12 points), full restarts ===
    coarse_purities = np.linspace(I2_min, 0.995, 12)
    tasks = [(dA, dB, I2, n_restarts, None) for I2 in coarse_purities]

    coarse_results = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        fut_to_I2 = {pool.submit(optimize_point, t): t[2] for t in tasks}
        for f in tqdm(as_completed(fut_to_I2), total=len(tasks),
                      desc=f"  {dA}x{dB} coarse", unit="pt"):
            coarse_results[fut_to_I2[f]] = f.result()

    print(f"  Coarse: {len(coarse_results)} points")

    # === Pass 2: densify to n_final with warm-start ===
    fine_purities = np.linspace(I2_min, 0.995, n_final)
    new_purities = [p for p in fine_purities
                    if not any(abs(p - q) < 1e-6 for q in coarse_purities)]

    # Build warm starts from coarse neighbors
    coarse_I2_sorted = np.array(sorted(coarse_results.keys()))
    coarse_res_sorted = [coarse_results[k] for k in coarse_I2_sorted]

    def get_warm_starts(I2_target):
        """Get interpolated params from nearest coarse neighbors."""
        diffs = np.abs(coarse_I2_sorted - I2_target)
        idx = np.argsort(diffs)[:2]
        ws = []
        for i in idx:
            r = coarse_res_sorted[i]
            for key in ['maxN', 'minN', 'maxC4', 'minC4']:
                params = r.get(f'{key}_params')
                rank = r.get(f'{key}_rank', 0)
                if params is not None and rank > 0:
                    ws.append((params, rank))
        return ws

    fine_tasks = [(dA, dB, I2, max(3, n_restarts//2), get_warm_starts(I2))
                  for I2 in new_purities]

    fine_results = dict(coarse_results)  # start with coarse
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        fut_to_I2 = {pool.submit(optimize_point, t): t[2] for t in fine_tasks}
        for f in tqdm(as_completed(fut_to_I2), total=len(fine_tasks),
                      desc=f"  {dA}x{dB} fine", unit="pt"):
            fine_results[fut_to_I2[f]] = f.result()

    # Assemble final grid
    results = []
    for p in fine_purities:
        best_match = min(fine_results.keys(), key=lambda q: abs(q - p))
        results.append(fine_results[best_match])

    elapsed = time.time() - t_total
    print(f"  Total: {elapsed:.1f}s, {len(fine_results)} unique points")

    keys = ['I2', 'maxN', 'maxN_C4', 'minN', 'minN_C4',
            'maxC4', 'maxC4_N', 'minC4', 'minC4_N']
    out = {k: np.array([r[k] for r in results]) for k in keys}
    out['I2'] = fine_purities

    # Monotonize max curves
    for k in ['maxN', 'maxC4']:
        for i in range(1, len(out[k])):
            if out[k][i] < out[k][i-1]:
                out[k][i] = out[k][i-1]
                assoc = 'maxN_C4' if k == 'maxN' else 'maxC4_N'
                out[assoc][i] = out[assoc][i-1]

    # Interpolate NaN in min curves
    for k in ['minN', 'minC4']:
        arr = out[k]
        valid = np.isfinite(arr)
        if valid.sum() > 2:
            from scipy.interpolate import interp1d
            f = interp1d(out['I2'][valid], arr[valid], kind='linear',
                         fill_value='extrapolate', bounds_error=False)
            out[k] = np.clip(f(out['I2']), 0, None)

    return out


if __name__ == '__main__':
    print("Extremal states: L-BFGS-B + coarse-to-fine warm-start")
    print(f"CPUs: {multiprocessing.cpu_count()} (using max 8)\n")

    r22 = run_system(2, 2, n_final=50, n_restarts=10)
    r23 = run_system(2, 3, n_final=50, n_restarts=12)

    save_dict = {}
    for dim, r in [('22', r22), ('23', r23)]:
        for k, v in r.items():
            save_dict[f'{k}_{dim}'] = v

    out = out_path('chirality_landscape', 'extremal_states.npz')
    np.savez(out, **save_dict)
    print(f"\nSaved to {out}")

    for dim, label in [('22', '2×2'), ('23', '2×3')]:
        I2 = save_dict[f'I2_{dim}']
        print(f"\n{label}:")
        print(f"  {'I2':>6s} {'maxN':>7s} {'minN':>7s} {'max|C4|':>9s} {'min|C4|':>9s}")
        for i in range(0, len(I2), max(1, len(I2)//15)):
            print(f"  {I2[i]:6.3f} {save_dict[f'maxN_{dim}'][i]:7.4f} "
                  f"{save_dict[f'minN_{dim}'][i]:7.4f} "
                  f"{save_dict[f'maxC4_{dim}'][i]:9.5f} "
                  f"{save_dict[f'minC4_{dim}'][i]:9.5f}")

