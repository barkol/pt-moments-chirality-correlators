"""Check: the matrix M_A/B of Scala and Sarbicki (arXiv:2604.13165, Eq. (3)) equals our L3[P]
(u in {1, rho_A x 1, 1 x rho_B, rho}); K3 = minor {1,rho} of L3[Y]. Random qubit-qutrit states.
Output (stdout): data/localizing_matrices/observable_ablation/comparison_scala_sarbicki.log.
Usage: python code/localizing_matrices/observable_ablation/comparison_scala_sarbicki.py"""
import numpy as np
rng=np.random.default_rng(7)
dA,dB=2,3
def rnd(r=6):
    G=rng.normal(size=(6,r))+1j*rng.normal(size=(6,r)); R=G@G.conj().T; return R/np.trace(R).real
def ptr(r,keep):
    T=r.reshape(dA,dB,dA,dB)
    return np.einsum('ajbj->ab',T) if keep=='A' else np.einsum('iaib->ab',T)
maxd=0; maxim=0; maxk=0; nmin=0
for _ in range(2000):
    r=rnd(rng.integers(1,7)); I=np.eye(6)
    L=np.kron(ptr(r,'A'),np.eye(dB)); O=np.kron(np.eye(dA),ptr(r,'B'))
    V=[I,L,O,r]
    for R in (L-r, O-r):   # R_A (Scala: rho_A x 1 - rho) = our Z;  R_B = our Y
        G=np.array([[np.trace(a@R@b) for b in V] for a in V])          # our L3
        M=np.array([[np.trace((a@b+b@a)/2@R) for b in V] for a in V])  # Scala-Sarbicki
        maxd=max(maxd,np.abs(G-M).max()); maxim=max(maxim,np.abs(G.imag).max())
    # K3 as the minor {1,rho} of the matrix for R_B = 1 x rho_B - rho (= our Y)
    Y=O-r; m=np.array([[np.trace(Y),np.trace(r@Y)],[np.trace(r@Y),np.trace(r@Y@r)]]).real
    k3=(np.trace(ptr(r,'B')@ptr(r,'B'))-np.trace(r@r)).real**2 - ((np.trace(r@r@O)-np.trace(r@r@r)).real)
    maxk=max(maxk,abs(np.linalg.det(m)+k3))   # dA-1=1: det = (M33) - (M03)^2 = -(K3 lhs-rhs)
print("max|L3-M_SS| =",maxd," max|Im L3| =",maxim," max|det(minor)+K3| =",maxk)
