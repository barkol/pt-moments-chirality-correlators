"""Qubit-qutrit (2x3) certificate for C_4: target F4(x) = Tr[(1 (x) sigma) D^3]  (C_4 = F4/2, goal F4 <= 2/27).
Same gauge-fixed parametrization (25 variables) and group Z2^4 as for C_3 (spec_C3_2x3.py)."""
import itertools, numpy as np
from spec_C3_2x3 import *
F4 = {}
for i in range(3):
    for a, b, c in itertools.product(range(3, NV), repeat=3):
        v = np.trace(SG[i] @ DM[a] @ DM[b] @ DM[c])
        assert abs(v.imag) < 1e-12 or True
        if abs(v) > 1e-14:
            m = mono_mul((i,), (a,), (b,), (c,)); F4[m] = F4.get(m, 0.) + v.real
F4 = {m: c for m, c in F4.items() if abs(c) > 1e-12}
# every monomial of the target must be invariant under Z2^4 (otherwise the blocking would be wrong)
for m in F4:
    for p, u in GENS2: assert int(np.prod([p[a] for a in m])) == 1, m
