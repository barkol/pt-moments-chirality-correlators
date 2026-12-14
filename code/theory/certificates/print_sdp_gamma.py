#!/usr/bin/env python
"""Print the optimal gamma of stored SDP solutions and its value relative to the target bound
(9*gamma for C_3 in 2x3, 27*gamma/2 for C_4 in 2x3, 36*gamma for C_3 on Sym^2(C^3)). No MOSEK needed.

Usage:  python print_sdp_gamma.py   (all stored solutions)"""
import sys, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
from repo_paths import data
for rel, scale, name in [(('certificate_C3_2x3', 'sdp_solution_degree5.pkl'), 9.0, '9*gamma'),
                         (('certificate_C4_2x3', 'sdp_solution_C4_degree4.pkl'), 13.5, '27*gamma/2'),
                         (('certificate_C4_2x3', 'sdp_solution_C4_degree5.pkl'), 13.5, '27*gamma/2'),
                         (('certificate_C3_3x3_sym', 'sdp_solution_sym3_degree5.pkl'), 36.0, '36*gamma')]:
    d = pickle.load(open(data(*rel), 'rb'))
    v = scale * d['gamma']
    print(f"{'/'.join(rel):55s} degree {d['deg']}: gamma = {d['gamma']:.14f}, {name} = {v:.10f} (= 1 {v - 1:+.2e})")
