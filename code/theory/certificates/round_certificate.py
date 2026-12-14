#!/usr/bin/env python
"""Round a numerical SDP solution to an integer certificate (no MOSEK needed).

Every Gram block Z ~ L L^T (eigendecomposition, eigenvalues below 1e-13*max dropped), L_int = round(2^KBITS * L) (int64);
gamma is rounded up to 12 decimals. The rounded Gram matrices L_int L_int^T / 2^(2 KBITS) are exactly positive semidefinite.

Usage:  python round_certificate.py SOLUTION.pkl OUTPUT.npz [KBITS]
  e.g.  python round_certificate.py data/certificate_C3_2x3/sdp_solution_degree5.pkl cert_g5.npz 56
OUTPUT is written as given (relative paths: relative to the current directory)."""
import sys, pickle, numpy as np
from fractions import Fraction
src, dst = sys.argv[1], sys.argv[2]
KB = int(sys.argv[3]) if len(sys.argv) > 3 else 40
d = pickle.load(open(src, 'rb'))
deg = d.get('deg', 5)
out = {'deg': np.array(deg), 'kbits': np.array(KB)}
if 'n' in d:                                   # certificate on Sym^2(C^3): order n of C_n
    out['n'] = np.array(d['n'])
g = Fraction(d['gamma']).limit_denominator(10**13)
g = Fraction(int(np.ceil(float(g) * 1e12)), 10**12)
out['gamma'] = np.array([g.numerator, g.denominator], dtype=np.int64)
FAM = {'+': 1, '-': -1, 'S': 1, 'G': 2}       # 2x3: G_+ / G_- ; Sym^2: S >= 0 / Sigma^Gamma >= 0
nb = 0; ranks = []
for b, Z in zip(d['blocks'], d['Z']):
    if b['kind'] == 'free':
        raise SystemExit('free blocks are not supported in a certificate')
    K = Z.shape[0]
    Z = (Z + Z.T) / 2
    w, V = np.linalg.eigh(Z)
    keep = w > 1e-13 * max(1.0, w.max())
    L = V[:, keep] * np.sqrt(w[keep])
    assert np.abs(L).max() * 2.0**KB < 2.0**62, "int64 overflow"
    Li = np.rint(L * 2.0**KB).astype(np.int64)
    if b['kind'] == 'sos':
        lab = np.array([list(m) for m in b['labels']], dtype=np.int64).reshape(K, -1)
    else:
        lab = np.array([list(m) + [i] for m, i in b['labels']], dtype=np.int64).reshape(K, -1)
    mult = np.array([list(m) + [int(c)] for m, c in b['mult'].items()], dtype=np.int64)
    assert all(float(c).is_integer() for c in b['mult'].values())
    kind = {'sos': 0, 'mat': 1}[b['kind']]
    fam = 0 if kind == 0 else FAM[b['fam']]
    out[f'b{nb}_meta'] = np.array([kind, fam])
    out[f'b{nb}_lab'] = lab; out[f'b{nb}_mult'] = mult; out[f'b{nb}_L'] = Li
    ranks.append(Li.shape[1]); nb += 1
out['nblocks'] = np.array(nb)
np.savez_compressed(dst, **out)
print(f'saved {dst}: {nb} blocks, gamma = {g} = {float(g):.13f}, total rank {sum(ranks)}')
