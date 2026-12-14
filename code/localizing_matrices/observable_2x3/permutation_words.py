"""Which permutation invariants (orbits of (sigma,tau), incl. products of lower ones) enter the NCL matrices;
circuit cost of each via a Hadamard test with controlled permutations (qubit A: 1 qubit, qutrit B: 2 qubits).
Output: data/localizing_matrices/observable_2x3/permutation_words.json.
Usage: python code/localizing_matrices/observable_2x3/permutation_words.py"""
import json, numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import ncl, invariants as N  # noqa: E402

def cswap_cost(s, t):
    cA = len(s) - len(N.cycle_type(s)); cB = len(t) - len(N.cycle_type(t))
    return cA + 2 * cB      # number of controlled-SWAPs (Fredkin) on qubit registers

def orbit_set(keys3, keys4):
    names = ncl.S_NAMES; orb = {}
    def add(P, i, j, Q=None):
        for w, c in ncl.expand(ncl.RAYS[P], names[i], names[j], None if Q is None else ncl.RAYS[Q]).items():
            if len(w) == 0 or abs(c) < 1e-15: continue
            s, t = ncl.word_to_permutations(w)
            key = N.canon(s, t)
            orb.setdefault(key, set()).add(w)
    for P in keys3:
        for i in range(4):
            for j in range(4): add(P, i, j)
    for (P, Q) in keys4:
        for i in range(4):
            for j in range(4): add(P, i, j, Q)
    return orb

res = {}
for nm, k3, k4 in (("L3[Y]", ["Y"], []), ("NCL3", ncl.L3_KEYS, []), ("L4[Y,rho]", [], [("Y", "rho")]),
                   ("NCL4", ncl.L3_KEYS, ncl.L4_KEYS)):
    orb = orbit_set(k3, k4)
    rows = []
    for key, ws in sorted(orb.items(), key=lambda kv: (len(kv[0][0]), N.label(*kv[0]))):
        s, t = key
        rows.append({"k": len(s), "perm": N.label(s, t), "connected": N.connected(s, t), "cSWAP": cswap_cost(s, t),
                     "word": " ".join(sorted(ws)[0])})
    nconn = [r for r in rows if r["connected"]]
    print(f"{nm}: {len(rows)} distinct orbits ({len(nconn)} connected); max k {max(r['k'] for r in rows)}; "
          f"max cSWAP {max(r['cSWAP'] for r in rows)}; total cSWAP over connected {sum(r['cSWAP'] for r in nconn)}")
    res[nm] = rows
json.dump(res, open(out("localizing_matrices", "observable_2x3", "permutation_words.json"), "w"), indent=1)
for r in res["L4[Y,rho]"]:
    print(r)
