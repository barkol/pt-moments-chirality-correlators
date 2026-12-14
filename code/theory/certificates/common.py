"""Pauli matrices and the real form of a Hermitian matrix, shared by the certificate specifications."""
import numpy as np

sx = np.array([[0, 1], [1, 0]], complex)
sy = np.array([[0, -1j], [1j, 0]])
sz = np.diag([1., -1]).astype(complex)
PAULI = [sx, sy, sz]


def realify(H):
    """Real symmetric 2m x 2m form of a Hermitian m x m matrix (positive semidefinite iff H is)."""
    return np.block([[H.real, -H.imag], [H.imag, H.real]])
