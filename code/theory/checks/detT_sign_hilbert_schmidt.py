#!/usr/bin/env python
"""Fraction of entangled two-qubit states with det T > 0 (T = correlation matrix), Hilbert-Schmidt measure.

2e5 random states rho = G G^+/Tr (G complex Gaussian 4x4, seed 12345). Result: 75.8 % entangled (PPT test), and among
them 3.83 % have det T > 0 (i.e. C_3 = (3/4) det T > 0).  Output: data/theory_checks/detT_sign_hilbert_schmidt.log (~5 s)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
from repo_paths import out
rng = np.random.default_rng(12345); N = 200000
G = rng.normal(size=(N, 4, 4)) + 1j * rng.normal(size=(N, 4, 4))
R = G @ G.conj().transpose(0, 2, 1); R /= np.trace(R, axis1=1, axis2=2).real[:, None, None]
P = [np.array(m) for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
T = np.zeros((N, 3, 3))
for i in range(3):
    for j in range(3):
        T[:, i, j] = np.einsum('nab,ba->n', R, np.kron(P[i], P[j])).real
pt = R.reshape(N, 2, 2, 2, 2).transpose(0, 3, 2, 1, 4).reshape(N, 4, 4)
ent = np.linalg.eigvalsh(pt)[:, 0] < -1e-12
msg = f"entangled {ent.mean():.4f}; det T > 0 among the entangled states {(np.linalg.det(T)[ent] > 0).mean():.4f}"
print(msg)
out("theory_checks", "detT_sign_hilbert_schmidt.log").write_text(msg + "\n")
