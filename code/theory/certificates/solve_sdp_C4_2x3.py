#!/usr/bin/env python
"""Semidefinite program of the qubit-qutrit certificate for C_4 (needs MOSEK, Fusion API, licence required).

Usage:  python solve_sdp_C4_2x3.py DEGREE [TAG] [TOL] [THREADS]
        python solve_sdp_C4_2x3.py 5 log 1e-11 8    # certificate of the paper: ~13 min on 8 threads, ~20 GB RAM
Degree 4 gives only 27*gamma/2 = 1.164 (data/certificate_C4_2x3/sdp_solution_C4_degree4.pkl).
Output: data/certificate_C4_2x3/sdp_solution_C4_degree<DEGREE>[_TAG].pkl (or the same path under $REPRO_OUTPUT)."""
import sys, time, pickle
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
from repo_paths import out
from spec_C4_2x3 import *
deg = int(sys.argv[1]); tag = sys.argv[2] if len(sys.argv) > 2 else ''
tol = float(sys.argv[3]) if len(sys.argv) > 3 else None
thr = int(sys.argv[4]) if len(sys.argv) > 4 else 8
t0 = time.time(); P = new()
if deg == 4:
    P.add_sos({(): 1.}, QUAD, 'sos')
    for i in range(3):
        for f in '+-': P.add_mat({(i,): 1.}, f, LIN, f'mat{f}s{i}')
elif deg == 5:
    for i in range(3): P.add_sos({(i,): 1.}, QUAD, f'sos*s{i}')
    for f in '+-': P.add_mat({(): 1.}, f, QUAD, f'mat{f}')
print('NV', NV, 'target monomials', len(F4), 'build', f'{time.time()-t0:.1f}s', flush=True)
g = P.solve(ppow(T, deg), pmul(ppow(T, deg - 4), F4), log='log' in tag, tol=tol, threads=thr)
print('RESULT', deg, tag, 'gamma', g, '27*gamma/2', 13.5 * g if g else None, P.status, f'{P.time:.1f}s', flush=True)
fn = out('certificate_C4_2x3', f'sdp_solution_C4_degree{deg}' + (f'_{tag}' if tag else '') + '.pkl')
pickle.dump(dict(gamma=g, deg=deg, Z=P.Z, y=P.y, rows=P.rows, blocks=[{k: v for k, v in b.items() if k != 'ent'} for b in P.blocks]),
            open(fn, 'wb'))
print('saved', fn)
