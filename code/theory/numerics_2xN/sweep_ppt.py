"""Sweep of the relaxations: (i) max C_n over PPT states (general and symmetric), (ii) max C_n over ALL states.
Resumable: package = (configuration, block of 5 starts) -> data/numerics_2xN/parts_ppt/<key>.json.
Usage: python sweep_ppt.py NPROC NBLK   (archived run: NBLK = 40, i.e. 200 starts per configuration)"""
import os, sys, json, time
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # code/
from repo_paths import inp, out
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np, multiprocessing as mp
from ppt_relaxation import solve
from opt_lib import Fam, run
NPROC, NBLK = int(sys.argv[1]), int(sys.argv[2]); OUT = str(out('numerics_2xN', 'parts_ppt', is_dir=True))
CFG = []
for dA, dB in [(2, 2), (2, 3), (2, 4), (2, 5), (3, 3), (3, 4)]:
    for n in (3, 4): CFG.append(('ppt', dA, dB, n))
for d in (2, 3, 4, 5):
    for n in (3, 4): CFG.append(('pptsym', d, d, n))
for dA, dB in [(2, 2), (2, 3), (2, 4), (2, 6), (3, 3), (3, 4), (4, 4)]:
    for n in (3, 4): CFG.append(('all', dA, dB, n))
for d in (2, 3, 4, 5):
    for n in (3, 4): CFG.append(('symall', d, d, n))
jobs = [(c, b) for c in CFG for b in range(NBLK)]
def key(c, b): return '%s_%dx%d_n%d_b%03d' % (*c, b)
def work(job):
    c, b = job; fn = os.path.join(OUT, key(c, b) + '.json')
    if os.path.exists(fn): return
    kind, dA, dB, n = c; rng = np.random.default_rng([7, dA, dB, n, b, len(kind)]); vals = []; t0 = time.time()
    for _ in range(5):
        if kind in ('ppt', 'pptsym'): v = solve(dA, dB, n, rng, sym=(kind == 'pptsym'))[0]
        else: v = run(Fam(kind, dA, dB, dA*dB if kind == 'all' else dA*(dA+1)//2, n), rng)[0]
        vals.append(float(v))
    json.dump(dict(kind=kind, dA=dA, dB=dB, n=n, block=b, vals=vals, sec=time.time()-t0), open(fn + '.tmp', 'w')); os.replace(fn + '.tmp', fn)
if __name__ == '__main__':
    todo = [j for j in jobs if not os.path.exists(os.path.join(OUT, key(*j) + '.json'))]
    print(f'packages {len(jobs)}, to do {len(todo)}', flush=True); t0 = time.time(); k = 0
    with mp.get_context('fork').Pool(NPROC) as P:
        for _ in P.imap_unordered(work, todo):
            k += 1
            if k % 10 == 0 or k == len(todo): print(f'{k}/{len(todo)}  {time.time()-t0:.0f}s', flush=True)
    print('DONE', flush=True)
