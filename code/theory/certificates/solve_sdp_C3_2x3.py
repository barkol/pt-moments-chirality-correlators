#!/usr/bin/env python
"""Semidefinite program of the qubit-qutrit certificate for C_3 (needs MOSEK, Fusion API, licence required).

Usage:  python solve_sdp_C3_2x3.py DEGREE [TAG] [TOL]
        python solve_sdp_C3_2x3.py 5 log 1e-11      # certificate of the paper: ~7 min, ~20 GB RAM, 20 threads
TAG containing 'log' prints the solver log. Output: data/certificate_C3_2x3/sdp_solution_degree<DEGREE>[_TAG].pkl
(or the same path under $REPRO_OUTPUT). Degrees 3 and 4 give 9*gamma = 1.275 and 1.1623 (not sufficient).
The interior-point solve is a single solver call and cannot be checkpointed; its result is stored and verified independently."""
import sys, time, pickle
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
from repo_paths import out
from spec_C3_2x3 import *
deg = int(sys.argv[1]); tag = sys.argv[2] if len(sys.argv) > 2 else ''
t0 = time.time(); P = new()
if deg == 3:
    for f in '+-': P.add_mat({(): 1.}, f, LIN, f'mat{f}')
elif deg == 4:
    P.add_sos({(): 1.}, QUAD, 'sos')
    for i in range(3):
        for f in '+-': P.add_mat({(i,): 1.}, f, LIN, f'mat{f}s{i}')
elif deg == 5:
    for i in range(3): P.add_sos({(i,): 1.}, QUAD, f'sos*s{i}')
    for f in '+-': P.add_mat({(): 1.}, f, QUAD, f'mat{f}')
print('NV', NV, 'build', f'{time.time()-t0:.1f}s', flush=True)
tol = float(sys.argv[3]) if len(sys.argv) > 3 else None
g = P.solve(ppow(T, deg), pmul(ppow(T, deg - 3), F3), log='log' in tag, tol=tol)
print('RESULT', deg, tag, 'gamma', g, '9*gamma', 9 * g if g else None, P.status, f'{P.time:.1f}s', flush=True)
fn = out('certificate_C3_2x3', f'sdp_solution_degree{deg}' + (f'_{tag}' if tag else '') + '.pkl')
pickle.dump(dict(gamma=g, deg=deg, Z=P.Z, y=P.y, rows=P.rows, blocks=[{k: v for k, v in b.items() if k != 'ent'} for b in P.blocks]),
            open(fn, 'wb'))
print('saved', fn)
