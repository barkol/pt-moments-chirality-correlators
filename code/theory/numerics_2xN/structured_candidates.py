"""Structured candidates for the single-party bounds s_n(d): S_n of special ensembles (complete sets of MUBs,
SIC for d = 3, spin coherent states along x, y, z, subsets of MUBs), d = 2..6; comparison with 1/72 and 1/54.
Computes S_n = 1/2 C_n(E[Pi (x) Pi]).  Output: data/numerics_2xN/structured_candidates.log (~1 min)."""
import numpy as np, itertools
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # code/
from repo_paths import inp, out
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # code/theory/
from console_log import log_to
log_to(out('numerics_2xN', 'structured_candidates.log'))
from opt_lib import Cn_grad
from scipy.linalg import expm
def S(vecs, p=None, n=3):
    d = len(vecs[0]); p = np.ones(len(vecs))/len(vecs) if p is None else p
    Sig = sum(pk*np.kron(np.outer(v, v.conj()), np.outer(v, v.conj())) for pk, v in zip(p, vecs))
    return Cn_grad(Sig, d, d, n)[0]/2
def mub(d):   # d prime
    w = np.exp(2j*np.pi/d); B = [list(np.eye(d))]
    for a in range(d):
        B.append([np.array([w**(a*j*j + b*j) for j in range(d)])/np.sqrt(d) for b in range(d)])
    return B
def sic3():
    w = np.exp(2j*np.pi/3); f = np.array([0, 1, -1])/np.sqrt(2); out = []
    X = np.roll(np.eye(3), 1, axis=0); Z = np.diag([1, w, w*w])
    for a in range(3):
        for b in range(3): out.append(np.linalg.matrix_power(X, a) @ np.linalg.matrix_power(Z, b) @ f)
    return out
def spin_coh(d, dirs):
    j = (d-1)/2; m = np.arange(j, -j-1, -1)
    Jp = np.diag(np.sqrt(j*(j+1) - m[1:]*(m[1:]+1)), 1); Jx = (Jp + Jp.T)/2; Jy = (Jp - Jp.T)/(2j); Jz = np.diag(m)
    out = []
    for th, ph in dirs:
        U = expm(-1j*ph*Jz) @ expm(-1j*th*Jy); out.append(U[:, 0])
    return out
xyz = [(np.pi/2, 0), (np.pi/2, np.pi/2), (0, 0)]
rows = []
for d in (3, 5):
    B = mub(d)
    for n in (3, 4):
        rows.append((f'all MUBs d={d}', n, S([v for b in B for v in b], n=n)))
        best = max(S(B[i] + B[j] + B[k], n=n) for i, j, k in itertools.combinations(range(d+1), 3))
        rows.append((f'best 3 MUBs d={d}', n, best))
        best = max(S([B[i][a], B[j][b], B[k][c]], n=n) for i, j, k in itertools.combinations(range(d+1), 3) for a in range(d) for b in range(d) for c in range(d))
        rows.append((f'best triple of vectors from different MUBs d={d}', n, best))
for n in (3, 4): rows.append(('SIC d=3', n, S(sic3(), n=n)))
for d in (2, 3, 4, 5, 6):
    for n in (3, 4): rows.append((f'spin coherent states x,y,z, d={d}', n, S(spin_coh(d, xyz), n=n)))
for name, n, v in rows:
    print(f'{name:50s} n={n}: {"72 S_3" if n == 3 else "54 S_4"} = {(72 if n == 3 else 54)*v:.6f}')
