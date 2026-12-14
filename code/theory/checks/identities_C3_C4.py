"""Two-qubit identities on 2000 random states (~1 s):
C3 = 3/4 det T ; C4 = 3/4 det T + 1/4 r^T cof(T) s ; 16(det rho^TA - det rho) = det(T - r s^T)
=> C4 = det T - (1/4) det(T - r s^T)  (James: S = det(T - r s^T), Jevtic: det Theta).
Output: data/theory_checks/identities_C3_C4.log"""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/theory/
from repo_paths import out
from console_log import log_to
log_to(out('theory_checks', 'identities_C3_C4.log'))
rng = np.random.default_rng(1)
P = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]
I = np.eye(2)
pt = lambda r: r.reshape(2, 2, 2, 2).transpose(2, 1, 0, 3).reshape(4, 4)
m = lambda X, n: np.trace(np.linalg.matrix_power(X, n)).real
err = np.zeros(4)
for _ in range(2000):
    G = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)); rho = G @ G.conj().T; rho /= np.trace(rho)
    r = np.array([np.trace(rho @ np.kron(a, I)).real for a in P]); s = np.array([np.trace(rho @ np.kron(I, a)).real for a in P])
    T = np.array([[np.trace(rho @ np.kron(a, b)).real for b in P] for a in P])
    d = np.linalg.det(T); cof = d * np.linalg.inv(T).T; R = pt(rho)
    C3, C4 = m(R, 3) - m(rho, 3), m(R, 4) - m(rho, 4)
    S = np.linalg.det(T - np.outer(r, s))
    err = np.maximum(err, [abs(C3 - .75 * d), abs(C4 - (.75 * d + .25 * r @ cof @ s)),
                           abs(16 * (np.linalg.det(R).real - np.linalg.det(rho).real) - S), abs(C4 - (d - S / 4))])
print("max errors [C3 = 3/4 det T, C4 = 3/4 det T + 1/4 r^T cof(T) s, 16(det rho^TA - det rho) = det(T - r s^T), C4 = det T - det(T - r s^T)/4]:", err)
assert err.max() < 1e-12
