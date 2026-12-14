"""Aggregation of the part files of sweep_separable.py and sweep_ppt.py -> markdown tables data/numerics_2xN/tables.md.
Usage: python make_tables.py   (reads parts/ and parts_ppt/ from REPRO_OUTPUT if present there, else from data/)"""
import json, glob, sys, collections, numpy as np
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # code/
from repo_paths import inp, out
lines = []
R = collections.defaultdict(list)
for f in glob.glob(str(inp('numerics_2xN', 'parts')) + '/*.json'):
    r = json.load(open(f)); R[(r['kind'], r['dA'], r['dB'], r['n'], r['sign'])] += [(r['K'], v) for v in r['vals']]
lines.append('## Separable sweep and single-party bounds (L-BFGS, analytic gradient)\n')
lines.append('| family | dimension | n | sign | starts | K | extremum (36C_3 / 27C_4; for sym: 72S_3 / 54S_4) | median | fraction of starts within 1e-6 of the extremum | abs(extremum) - 1 |')
lines.append('|---|---|---|---|---|---|---|---|---|---|')
for k in sorted(R):
    kind, dA, dB, n, sg = k; v = np.array([x for _, x in R[k]]); Ks = sorted({K for K, _ in R[k]})
    s = 36 if n == 3 else 27
    e = sg*max(sg*v); fr = np.mean(np.abs(v - e) < 1e-6*abs(e) + 1e-12)
    lines.append(f'| {kind} | {dA}x{dB} | {n} | {"max" if sg > 0 else "min"} | {len(v)} | {",".join(map(str, Ks))} | {s*e:+.10f} | {s*np.median(v):+.6f} | {fr:.2f} | {abs(s*e)-1:+.1e} |')
P = collections.defaultdict(list)
for f in glob.glob(str(inp('numerics_2xN', 'parts_ppt')) + '/*.json'):
    r = json.load(open(f)); P[(r['kind'], r['dA'], r['dB'], r['n'])] += r['vals']
if P:
    lines.append('\n## Relaxations: PPT states (penalty + admixture to exact feasibility) and all states\n')
    lines.append('| set | dimension | n | starts | max (36C_3 / 27C_4) | median | max - 1 |')
    lines.append('|---|---|---|---|---|---|---|')
    for k in sorted(P):
        kind, dA, dB, n = k; v = np.array(P[k]); s = 36 if n == 3 else 27
        lines.append(f'| {kind} | {dA}x{dB} | {n} | {len(v)} | {s*v.max():.10f} | {s*np.median(v):.6f} | {s*v.max()-1:+.1e} |')
open(out('numerics_2xN', 'tables.md'), 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
