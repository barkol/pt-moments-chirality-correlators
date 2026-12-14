#!/usr/bin/env python
"""Semidefinite program of the certificate for s_3(3), i.e. C_3 on Sym^2(C^3) (needs MOSEK, Fusion API, licence required).

Usage:  python solve_sdp_C3_3x3_sym.py DEGREE N [TAG] [THREADS]
        python solve_sdp_C3_3x3_sym.py 5 3 log 5     # certificate of the paper: ~3.6 h on 5 threads
Degrees 3 and 4 give 36*gamma = 1.233 and 1.126 (data/reduction_3x3/hierarchy_36gamma.json).
Output: data/certificate_C3_3x3_sym/sdp_solution_sym3_degree<DEGREE>[_n<N>][_TAG].pkl (or under $REPRO_OUTPUT)."""
import sys, time, pickle
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
from repo_paths import out
from spec_C3_3x3_sym import *
deg = int(sys.argv[1]); n = int(sys.argv[2]); tag = sys.argv[3] if len(sys.argv) > 3 else ''
thr = int(sys.argv[4]) if len(sys.argv) > 4 else 8
F = cubic(n)
for m in F:
    for p, u in GENS: assert int(np.prod([p[a] for a in m])) == 1
t0 = time.time(); P = new()
if deg == 3:
    P.add_mat({(): 1.}, 'S', LIN, 'mat')
elif deg == 4:
    P.add_sos({(): 1.}, QUAD, 'sos')
    for i in range(3):
        for fam in (['S', 'G'] if n == 4 else ['S']): P.add_mat(SIGD[i], fam, LIN, f'mat{fam}*s{i}')
elif deg == 5:
    for i in range(3): P.add_sos(SIGD[i], QUAD, f'sos*s{i}')
    for fam in (['S', 'G'] if n == 4 else ['S']): P.add_mat({(): 1.}, fam, QUAD, f'mat{fam}')
print('NV', NV, 'n', n, 'target monomials', len(F), f'{time.time()-t0:.1f}s', flush=True)
g = P.solve(ppow(Tlin, deg), pmul(ppow(Tlin, deg - n), F), log='log' in tag, tol=1e-11 if 'log' in tag else None, threads=thr)
s = 36 if n == 3 else 27
print('RESULT', deg, n, 'gamma', g, f'{s}*gamma', s*g if g else None, P.status, f'{P.time:.1f}s', flush=True)
fn = out('certificate_C3_3x3_sym', f'sdp_solution_sym3_degree{deg}' + ('' if n == 3 else f'_n{n}') + (f'_{tag}' if tag else '') + '.pkl')
pickle.dump(dict(gamma=g, deg=deg, n=n, Z=P.Z, y=P.y, rows=P.rows, blocks=[{k: v for k, v in b.items() if k != 'ent'} for b in P.blocks]), open(fn, 'wb'))
print('saved', fn)
