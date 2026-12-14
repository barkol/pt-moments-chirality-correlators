"""Fixed explicit 4-copy witness for the showcase family:
  W_c(rho) = sum_ij c_i c_j Tr[u_i Y u_j rho],  u = (1, rho, Om, La),  Y = Om - rho;
  W_c >= 0 for every separable 2x3 state (Gram argument), any fixed real c.
c = eigenvector of L4[Y,rho] at the window centre (family_window.json).
Outputs: q-range where W_c < 0, its expansion into permutation expectation values Tr[(P_s x P_t) rho^{x4}],
shot estimate N_5sigma assuming each permutation expectation is estimated from +-1 outcomes (Hadamard test),
independently, with the worst-case error sum_t |a_t| / sqrt(N).
Output: data/localizing_matrices/observable_2x3/witness.json.
Usage: python code/localizing_matrices/observable_2x3/witness.py"""
import json, os
import numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import ncl, invariants as N, criteria as K  # noqa: E402
from family_scan import family  # noqa: E402

z = json.load(open(inp("localizing_matrices", "observable_2x3", "family_window.json")))
th = z["best"]["theta"]
c = np.array(z["witnesses"]["L4[Y,rho]"]["c"])
names = ncl.S_NAMES
coef = {}
for i in range(4):
    for j in range(4):
        for w, a in ncl.expand(ncl.RAYS["Y"], names[i], names[j], ncl.RAYS["rho"]).items():
            s, t = ncl.word_to_permutations(w)
            key = (N.canon(s, t), w.count("Om") == len(w) or False)
            coef[w] = coef.get(w, 0) + c[i] * c[j] * a
# merge words by permutation orbit
orb = {}
for w, a in coef.items():
    s, t = ncl.word_to_permutations(w)
    key = N.label(*N.canon(s, t))
    orb.setdefault(key, [0.0, w])[0] += a
orb = {k: v for k, v in orb.items() if abs(v[0]) > 1e-12}
qs = np.linspace(0.38, 0.52, 1401)
rho = family(th, qs)
B = ncl.ops(rho, 2, 3)
L = ncl.matrices(rho, 2, 3)["L4[Y,rho]"]
W = np.einsum("i,nij,j->n", c, L, c)
# check expansion
val = sum(a * ncl.word_value(rho, w, 2, 3) for k, (a, w) in orb.items())
assert np.abs(val - W).max() < 1e-12, np.abs(val - W).max()
neg = qs[W < 0]
mu, lam = K.spectra(rho, 2, 3)
o4 = np.array([K.oppt4_detects(*[K.moments(mu[i:i+1], lam[i:i+1], 4)[p][0] for p in ("p2", "p3", "p4")], 6, 1e-13) for i in range(len(qs))])
S1 = sum(abs(a) for a, _ in orb.values())
imin = np.argmin(np.where(~o4, W, np.inf))
res = {"theta": th, "c": c.tolist(), "q_neg": [float(neg.min()), float(neg.max())] if len(neg) else None,
       "q_OPPT4": float(qs[np.where(~o4)[0][-1] + 1]),
       "W_min_where_OPPT4_silent": float(W[imin]), "q_at_min": float(qs[imin]),
       "sum_abs_coef": S1, "N5sigma_worst": float((5 * S1 / W[imin]) ** 2),
       "expansion": {k: [a, " ".join(w)] for k, (a, w) in orb.items()}}
json.dump(res, open(out("localizing_matrices", "observable_2x3", "witness.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "expansion"}, indent=1))
for k, (a, w) in sorted(orb.items(), key=lambda kv: -abs(kv[1][0])):
    print(f"{a:+.4f}  Tr[{' '.join(w)}]  perm {k}")
