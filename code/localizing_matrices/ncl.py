"""Localising-matrix (Gram) entanglement criteria from k-copy permutation invariants, 2 x N
(NCL3 / NCL4: union of the three-copy / up-to-four-copy matrices; called G in docs/additional_results.pdf).

Degree-1 LU-covariant operators: 1, rho, Om = 1_A (x) rho_B, La = rho_A (x) 1_B.
For a qubit A:  (sigma_y (x) 1) rho^{T_A} (sigma_y (x) 1) = Om - rho =: Y,
so Y >= 0  <=>  rho is PPT  (<=> separable for 2x2, 2x3).
For every separable state the four operators
      rho,  Y = Om - rho,  Z = La - rho,  Q = 1 - La - Om + rho
are positive semidefinite (they are linear in rho; for |ab><ab| they are P_a P_b, (1-P_a) P_b, P_a (1-P_b),
(1-P_a)(1-P_b), so they are PSD on products and hence on mixtures). They span the extreme rays of the cone
{c0 1 + c1 rho + c2 Om + c3 La >= 0 on all separable states}.
Gram argument: for PSD P, Q and Hermitian words u_i,
      G_ij = Tr[u_i P u_j Q] = < P^{1/2} u_i Q^{1/2}, P^{1/2} u_j Q^{1/2} >_HS  is PSD.
With u in S = {1, rho, Om, La} (degree <= 1):
      L3[P]   = Tr[u_i P u_j]       degree <= 3 -> 3 copies
      L4[P,Q] = Tr[u_i P u_j Q]     degree <= 4 -> 4 copies
Every entry is a trace of a word in (rho, Om, La), i.e. a permutation invariant Tr[(P_s (x) P_t) rho^{(x)k}]
(see word_to_permutations). Detection: lambda_min(L) < 0.
"""
import itertools
import numpy as np
import invariants as N

S_NAMES = ["1", "rho", "Om", "La"]
# extreme rays as linear combos of (1, rho, Om, La)
RAYS = {"rho": (0, 1, 0, 0), "Y": (0, -1, 1, 0), "Z": (0, -1, 0, 1), "Q": (1, 1, -1, -1)}
L3_KEYS = ["Y", "Z", "Q"]
L4_KEYS = [("Y", "rho"), ("Z", "rho"), ("Q", "rho"), ("Y", "Y"), ("Z", "Z"), ("Q", "Q"),
           ("Y", "Z"), ("Y", "Q"), ("Z", "Q")]


def ops(rho, dA, dB):
    n = rho.shape[0]
    R = rho.reshape(n, dA, dB, dA, dB)
    rA = np.einsum("nabcb->nac", R)
    rB = np.einsum("nabad->nbd", R)
    Om = np.einsum("ac,nbd->nabcd", np.eye(dA), rB).reshape(rho.shape)
    La = np.einsum("nac,bd->nabcd", rA, np.eye(dB)).reshape(rho.shape)
    I = np.broadcast_to(np.eye(dA * dB), rho.shape)
    return [I, rho, Om, La]


def comb(B, c):
    return sum(ci * Bi for ci, Bi in zip(c, B) if ci != 0)


def matrices(rho, dA=2, dB=3):
    """Returns dict name -> (n, 4, 4) real symmetric matrices."""
    B = ops(rho, dA, dB)
    out = {}
    for P in L3_KEYS:
        X = comb(B, RAYS[P])
        L = np.empty((rho.shape[0], 4, 4))
        for i in range(4):
            for j in range(i, 4):
                L[:, i, j] = L[:, j, i] = np.einsum("nab,nbc,nca->n", B[i], X, B[j]).real
        out[f"L3[{P}]"] = L
    for (P, Q) in L4_KEYS:
        X = comb(B, RAYS[P]); W = comb(B, RAYS[Q])
        L = np.empty((rho.shape[0], 4, 4))
        for i in range(4):
            for j in range(4):
                L[:, i, j] = np.einsum("nab,nbc,ncd,nda->n", B[i], X, B[j], W).real
        out[f"L4[{P},{Q}]"] = (L + np.swapaxes(L, 1, 2)) / 2
    return out


def lmin(L):
    nrm = np.linalg.norm(L, axis=(1, 2))
    return np.linalg.eigvalsh(L)[:, 0] / np.where(nrm > 0, nrm, 1)


def detect(rho, dA=2, dB=3, tol=1e-9):
    """dict name -> bool array (True = entangled), plus 'NCL3', 'NCL4' (union up to k copies)."""
    M = matrices(rho, dA, dB)
    out = {k: lmin(v) < -tol for k, v in M.items()}
    out["NCL3"] = np.any([out[f"L3[{P}]"] for P in L3_KEYS], 0)
    out["NCL4only"] = np.any([out[f"L4[{P},{Q}]"] for (P, Q) in L4_KEYS], 0)
    out["NCL4"] = out["NCL3"] | out["NCL4only"]
    return out, M


# ------------------------------------------------------------- words -> permutations
def word_to_permutations(word):
    """word: sequence over {'rho','Om','La'} read as Tr[X_1 X_2 ... X_k] (each factor = one copy).
    Returns (sigma, tau) such that Tr[word] = v_{sigma,tau}(rho) in niezm convention
    (v = sum prod_j rho[(a_j,b_j),(a_sigma(j), b_tau(j))]), Om / La factors being marginals
    (their A / B index is traced: sigma(j) = j / tau(j) = j)."""
    k = len(word)
    sA = [j for j in range(k) if word[j] in ("rho", "La")]
    sB = [j for j in range(k) if word[j] in ("rho", "Om")]
    sigma = list(range(k)); tau = list(range(k))
    for lst, p in ((sA, sigma), (sB, tau)):
        for i, j in enumerate(lst):
            p[j] = lst[(i + 1) % len(lst)]
    return tuple(sigma), tuple(tau)


def expand(Pc, ui, uj, Qc=None):
    """Expand Tr[u_i P u_j (Q)] into a dict word-tuple -> coefficient (identity factors dropped)."""
    names = ["1", "rho", "Om", "La"]
    terms = {}
    facs = [[(1.0, ui)], [(c, names[t]) for t, c in enumerate(Pc) if c != 0], [(1.0, uj)]]
    if Qc is not None:
        facs.append([(c, names[t]) for t, c in enumerate(Qc) if c != 0])
    for combo in itertools.product(*facs):
        coef = np.prod([c for c, _ in combo])
        w = tuple(x for _, x in combo if x != "1")
        terms[w] = terms.get(w, 0) + coef
    return terms


def word_value(rho, w, dA, dB):
    """Tr of word via permutations (k = len(w)); empty word: Tr 1 = dA dB."""
    if len(w) == 0:
        return np.full(rho.shape[0], dA * dB, float)
    s, t = word_to_permutations(w)
    v = N.value(rho, s, t, dA, dB).real
    # a factor 'Om' contributes Tr_A over its own copy -> correct; but if the word has no 'rho'/'La' at all,
    # the A index of the remaining identity is summed -> factor dA, similarly for B.
    if not any(x in ("rho", "La") for x in w):   # A part of the word is 1_A -> factor dA
        v = v * dA
    if not any(x in ("rho", "Om") for x in w):
        v = v * dB
    return v
