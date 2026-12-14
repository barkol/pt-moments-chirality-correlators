"""Sweep: max/min C_3, C_4 over separable d_A x d_B states and max S_n (single-party bounds, family 'sym').
Resumable: every package (configuration, block of 10 starts) -> data/numerics_2xN/parts/<key>.json; existing packages are
skipped (in place: the archived packages; with REPRO_OUTPUT: those under REPRO_OUTPUT).
Usage: python sweep_separable.py NPROC [RESTARTS] [--test]   (full run: 6540 packages, about 1 h on 24 cores)"""
import os, sys, json, time
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # code/
from repo_paths import inp, out
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np, multiprocessing as mp
from opt_lib import Fam, run
NPROC = int(sys.argv[1]); NR = int(sys.argv[2]) if len(sys.argv) > 2 else 120
TEST = '--test' in sys.argv
OUT = str(out('numerics_2xN', 'parts_test' if TEST else 'parts', is_dir=True))
CFG = []
dims = [(2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (2, 8), (3, 3), (3, 4), (4, 4), (5, 5)] if not TEST else [(2, 3)]
for dA, dB in dims:
    D = dA*dB
    for K in sorted({3, 4, D, 2*D}):
        for n in (3, 4):
            for sg in (1, -1): CFG.append(('sep', dA, dB, K, n, sg))
for d in ([2, 3, 4, 5, 6, 8, 10] if not TEST else [3]):
    for K in sorted({3, 4, d, 2*d, d*d}):
        for n in (3, 4): CFG.append(('sym', d, d, K, n, 1))
BLK = 10
jobs = [(c, b) for c in CFG for b in range(NR // BLK)] if not TEST else [(c, b) for c in CFG for b in range(2)]
def key(c, b): return '%s_%dx%d_K%d_n%d_s%+d_b%03d' % (*c, b)
def work(job):
    c, b = job; fn = os.path.join(OUT, key(c, b) + '.json')
    if os.path.exists(fn): return 'skip'
    kind, dA, dB, K, n, sg = c
    rng = np.random.default_rng([hash(kind) % 1000 if False else (0 if kind == 'sep' else 1), dA, dB, K, n, sg + 1, b])
    f = Fam(kind, dA, dB, K, n, sg); vals = []; best = None
    t0 = time.time()
    for _ in range(BLK):
        v, x = run(f, rng); vals.append(v)
        if best is None or sg*v > sg*best[0]: best = (v, x)
    rec = dict(kind=kind, dA=dA, dB=dB, K=K, n=n, sign=sg, block=b, vals=vals, best=best[0], xbest=best[1].tolist(), sec=time.time()-t0)
    json.dump(rec, open(fn + '.tmp', 'w')); os.replace(fn + '.tmp', fn)
    return 'done'
if __name__ == '__main__':
    todo = [j for j in jobs if not os.path.exists(os.path.join(OUT, key(*j) + '.json'))]
    print(f'packages {len(jobs)}, to do {len(todo)}', flush=True)
    t0 = time.time(); k = 0
    with mp.get_context('fork').Pool(NPROC) as P:
        for r in P.imap_unordered(work, todo):
            k += 1
            if k % 20 == 0 or k == len(todo): print(f'{k}/{len(todo)}  {time.time()-t0:.0f}s', flush=True)
    print('DONE', flush=True)
