"""Check of the parametrization in spec_C3_3x3_sym.py on random states of Sym^2(C^3) brought to the gauge."""
import numpy as np
from spec_C3_3x3_sym import *
rng = np.random.default_rng(3)
def ev(P, x): return sum(c*np.prod([x[a] for a in m]) for m, c in P.items())
def gauge(Sig):
    s = red(Sig); w, U = np.linalg.eigh(s); W = np.kron(U.conj().T, U.conj().T); Sig = W @ Sig @ W.conj().T
    S = np.linalg.pinv(B) @ Sig @ np.linalg.pinv(B).conj().T
    a = np.angle(S[0, 3]); b = np.angle(S[3, 5])        # phi0-phi1 = -a, phi0-phi2 = -b
    ph = np.array([0, a, b]); Ud = np.diag(np.exp(1j*ph)); W = np.kron(Ud, Ud)
    return W @ Sig @ W.conj().T
F3 = cubic(3); F4 = cubic(4); err = 0
for _ in range(5):
    P = B/np.linalg.norm(B, axis=0); A = rng.normal(size=(6, 6)) + 1j*rng.normal(size=(6, 6)); A = A@A.conj().T
    Sig = P @ A @ P.conj().T; Sig /= np.trace(Sig).real; Sig = gauge(Sig)
    x, S = x_from_sigma(Sig)
    Sx = sum(x[k]*SIG[k] for k in range(NV))
    c3 = (np.trace(np.linalg.matrix_power(pt(Sig), 3)) - np.trace(np.linalg.matrix_power(Sig, 3))).real
    c4 = (np.trace(np.linalg.matrix_power(pt(Sig), 4)) - np.trace(np.linalg.matrix_power(Sig, 4))).real
    err = max(err, np.abs(Sx - Sig).max(), abs(ev(F3, x) - c3), abs(ev(F4, x) - c4), abs(ev(Tlin, x) - 1), np.abs(x).max() > 1)
print('max error', err, 'NV', NV, 'monomials C3', len(F3), 'C4', len(F4))
