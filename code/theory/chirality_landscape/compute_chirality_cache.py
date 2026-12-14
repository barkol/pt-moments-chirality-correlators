"""
Compute chirality, negativity, and purities for random states
stratified by density matrix rank.

For each system (2x2, 2x3), generates 1M states PER RANK:
  2x2 (d=4): ranks 1,2,3,4 → 4M states
  2x3 (d=6): ranks 1,2,3,4,5,6 → 6M states
  Total: 10M states

Rank-r density matrix: rho = G G† / Tr[G G†], G is d×r complex Gaussian.

Saves: N, C4, I2, I2_A, I2_B, rank (per state) to data/chirality_landscape/chirality_cache.npz (or under $REPRO_OUTPUT).
This is the cloud of random states in figure 2a of the paper. Uses 8 worker processes (fixed, so that the seeds and
hence the result do not depend on the machine). Resumable: every (system, rank) block is saved to
chirality_landscape/cache_parts/ and skipped on restart. Runtime: of the order of an hour on 8 cores.
"""
import numpy as np
from scipy import linalg as sla
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
from repo_paths import out

N_PER_RANK = 1_000_000


def partial_transpose(rho, dA, dB):
    return rho.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(dA*dB, dA*dB)


def worker(args):
    d, dA, dB, rank, n_chunk, seed = args
    rng = np.random.default_rng(seed)
    N_arr = np.empty(n_chunk, dtype=np.float32)
    C4_arr = np.empty(n_chunk, dtype=np.float32)
    I2_arr = np.empty(n_chunk, dtype=np.float32)
    I2A_arr = np.empty(n_chunk, dtype=np.float32)
    I2B_arr = np.empty(n_chunk, dtype=np.float32)

    for j in range(n_chunk):
        # Rank-r density matrix: G is d×rank
        G = rng.standard_normal((d, rank)) + 1j * rng.standard_normal((d, rank))
        rho = G @ G.conj().T
        rho /= np.trace(rho)

        rho_pt = partial_transpose(rho, dA, dB)
        eigs_pt = sla.eigvalsh(rho_pt)
        eigs_rho = sla.eigvals(rho)

        N_arr[j] = (np.sum(np.abs(eigs_pt)) - 1) / 2
        C4_arr[j] = np.real(np.sum(eigs_pt**4)) - np.real(np.sum(eigs_rho**4))
        I2_arr[j] = np.real(np.trace(rho @ rho))

        rho_r = rho.reshape(dA, dB, dA, dB)
        rho_A = np.trace(rho_r, axis1=1, axis2=3)
        rho_B = np.trace(rho_r, axis1=0, axis2=2)
        I2A_arr[j] = np.real(np.trace(rho_A @ rho_A))
        I2B_arr[j] = np.real(np.trace(rho_B @ rho_B))

    return N_arr, C4_arr, I2_arr, I2A_arr, I2B_arr


def run_system(dA, dB):
    d = dA * dB
    # at most 8 workers (the seeds below depend on the worker index)
    n_workers = min(8, multiprocessing.cpu_count())
    all_N, all_C4, all_I2, all_I2A, all_I2B, all_rank = [], [], [], [], [], []

    for rank in range(1, d + 1):
        n_total = N_PER_RANK
        part = out("chirality_landscape", "cache_parts", is_dir=True) / f"{dA}x{dB}_rank{rank}_workers{n_workers}.npz"
        if part.exists():                       # checkpoint: block already computed
            z = np.load(part)
            print(f"  rank {rank}/{d}: loaded {part.name}", flush=True)
            for lst, key in zip((all_N, all_C4, all_I2, all_I2A, all_I2B), ("N", "C4", "I2", "I2A", "I2B")):
                lst.append(z[key])
            all_rank.append(np.full(n_total, rank, dtype=np.int8))
            continue
        chunk = n_total // n_workers
        remainder = n_total % n_workers
        tasks = []
        for i in range(n_workers):
            n_chunk = chunk + (1 if i < remainder else 0)
            seed = rank * 100000 + dA * 10000 + i * 1000
            tasks.append((d, dA, dB, rank, n_chunk, seed))

        print(f"  rank {rank}/{d}: {n_total:,} states on {n_workers} cores...", end='', flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(worker, tasks))
        elapsed = time.time() - t0
        print(f" {elapsed:.1f}s ({n_total/elapsed:.0f} states/s)")

        blk = {key: np.concatenate([r[i] for r in results]) for i, key in enumerate(("N", "C4", "I2", "I2A", "I2B"))}
        tmp = part.with_suffix(".tmp.npz"); np.savez(tmp, **blk); os.replace(tmp, part)
        all_N.append(blk["N"]); all_C4.append(blk["C4"]); all_I2.append(blk["I2"])
        all_I2A.append(blk["I2A"]); all_I2B.append(blk["I2B"])
        all_rank.append(np.full(n_total, rank, dtype=np.int8))

    return (np.concatenate(all_N), np.concatenate(all_C4),
            np.concatenate(all_I2), np.concatenate(all_I2A),
            np.concatenate(all_I2B), np.concatenate(all_rank))


if __name__ == '__main__':
    OUTPUT = str(out('chirality_landscape', 'chirality_cache.npz'))
    print(f"Stratified chirality sampling: {N_PER_RANK:,} states per rank")
    print(f"CPUs: {multiprocessing.cpu_count()}")

    print(f"\n[1/2] 2×2 system (d=4, ranks 1-4, {4*N_PER_RANK:,} total)")
    N_22, C4_22, I2_22, I2A_22, I2B_22, rank_22 = run_system(2, 2)

    print(f"\n[2/2] 2×3 system (d=6, ranks 1-6, {6*N_PER_RANK:,} total)")
    N_23, C4_23, I2_23, I2A_23, I2B_23, rank_23 = run_system(2, 3)

    print(f"\nSaving to {OUTPUT}...")
    np.savez_compressed(OUTPUT,
        N_22=N_22, C4_22=C4_22, I2_22=I2_22, I2A_22=I2A_22, I2B_22=I2B_22, rank_22=rank_22,
        N_23=N_23, C4_23=C4_23, I2_23=I2_23, I2A_23=I2A_23, I2B_23=I2B_23, rank_23=rank_23)
    size_mb = os.path.getsize(OUTPUT) / 1e6
    print(f"Saved {size_mb:.1f} MB")

    # Stats per rank
    for label, N, C4, I2, rank, d in [
        ('2×2', N_22, C4_22, I2_22, rank_22, 4),
        ('2×3', N_23, C4_23, I2_23, rank_23, 6)]:
        print(f"\n{label} ({d*N_PER_RANK:,} states):")
        print(f"  {'rank':>4s}  {'count':>8s}  {'I2 range':>20s}  {'N range':>20s}  {'|C4| range':>22s}")
        for r in range(1, d+1):
            m = rank == r
            print(f"  {r:4d}  {m.sum():8d}  [{I2[m].min():.4f}, {I2[m].max():.4f}]  "
                  f"[{N[m].min():.4f}, {N[m].max():.4f}]  "
                  f"[{np.abs(C4[m]).min():.6f}, {np.abs(C4[m]).max():.4f}]")

