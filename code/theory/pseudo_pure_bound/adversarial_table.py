"""Table of the pseudo-pure adversary (parts_adversarial): converged starts (residuals of I_2, I_3 < 1e-7), max |C_3|/bound
among them, excess coefficient (max/bound - 1)/sqrt(residual), and the test of the exact projection (state q phi + (1-q) 1/2d
with the eigenvector phi): number of violations of the equivalence  [projection PPT]  <=>  [|C_3| <= bound].
Output: data/pseudo_pure_bound/adversarial_table.md"""
import json, glob, sys, collections, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
from repo_paths import inp, out
from pseudo_pure_bound import bound
PD = str(inp('pseudo_pure_bound', 'parts_adversarial'))
R = collections.defaultdict(list)
for f in glob.glob(PD + '/*.json'):
    r = json.load(open(f))
    for x in r['res']: R[(r['d'], r['q'])].append(x)
L = ['| d | q | starts (converged) | max abs(C_3)/bound (converged) | max (ratio-1)/sqrt(residual) | projection: violations [PPT <=> abs(C_3) <= bound] |',
     '|---|---|---|---|---|---|']
for (d, q) in sorted(R):
    xs = R[(d, q)]; b = bound(q, d)
    conv = [x for x in xs if max(abs(x['dI2']), abs(x['dI3'])) < 1e-7]
    rat = [abs(x['C3'])/b for x in conv]
    coef = [(abs(x['C3'])/b - 1)/np.sqrt(max(abs(x['dI2']), abs(x['dI3']))) for x in conv]
    viol = sum((x['ppt_proj'] >= -1e-12) != (abs(x['C3proj']) <= b*(1 + 1e-9)) for x in xs)
    L.append(f'| {d} | {q:.2f} | {len(xs)} ({len(conv)}) | {max(rat) if rat else float("nan"):.5f} | {max(coef) if coef else float("nan"):+.1f} | {viol} |')
open(out('pseudo_pure_bound', 'adversarial_table.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
