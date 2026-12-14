"""Werner-family circuits (Bell-state k-tuples measured with the controlled-SWAP test).

Semantics:
  * Bell prep on (a, b): H(a), CX(a, b); Phi-: Z a; Psi+: X b; Psi-: X b, Z a.
  * rho_W(p) = p |Psi-><Psi-| + (1-p) I/4 = sum_i w_i(p) |B_i><B_i|,
    w = (1-p)/4 for Phi+, Phi-, Psi+ and (1+3p)/4 for Psi-.
  * k-copy SWAP circuit: ancilla q0, copy c on A = 1+2c, B = 2+2c; H(anc);
    'mu': CSWAP(anc, A_s, A_{s+1}) for s = k-2..0, then CSWAP(anc, B_s, B_{s+1}) for s = 0..k-2;
    'I' : for s = k-2..0 CSWAP on the A pair and on the B pair; H(anc); measure anc.
  * 9 QWC bases (b0, b1) in {X, Y, Z}^2; X: H; Y: Sdg, H.
mu_k(p) = sum over Bell k-tuples of prod(w) * <SWAP>_tuple, so one hardware value per class of
tuples with provably equal ideal value gives C_3(p), C_4(p), N(p) for every p.
Classes = orbits of the tuples under (label permutations induced by local unitaries applied to
every copy) x (cyclic shifts and reversal of the copy order); equality inside each orbit is
verified by exact simulation in werner_classes().
"""
from __future__ import annotations

import itertools

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

BELL = ["Phi+", "Phi-", "Psi+", "Psi-"]
BASES = [(a, b) for a in "XYZ" for b in "XYZ"]


def bell_prep(qc, a, b, label):
    qc.h(a)
    qc.cx(a, b)
    if label in ("Psi+", "Psi-"):
        qc.x(b)
    if label in ("Phi-", "Psi-"):
        qc.z(a)


def werner_weights(p):
    w = (1 - p) / 4
    return {"Phi+": w, "Phi-": w, "Psi+": w, "Psi-": (1 + 3 * p) / 4}


def werner_rho(p):
    psi_m = np.array([0, 1, -1, 0]) / np.sqrt(2)          # (A,B) order, index 2a+b
    return p * np.outer(psi_m, psi_m) + (1 - p) * np.eye(4) / 4


def build_kcopy_swap_circuit(k, obs, labels):
    assert len(labels) == k
    A = lambda c: 1 + 2 * c
    B = lambda c: 2 + 2 * c
    qc = QuantumCircuit(2 * k + 1, 1, name=f"W_{obs}{k}_" + "_".join(labels))
    for c, lab in enumerate(labels):
        bell_prep(qc, A(c), B(c), lab)
    qc.h(0)
    if obs == "mu":
        for s in range(k - 2, -1, -1):
            qc.cswap(0, A(s), A(s + 1))
        for s in range(k - 1):
            qc.cswap(0, B(s), B(s + 1))
    elif obs == "I":
        for s in range(k - 2, -1, -1):
            qc.cswap(0, A(s), A(s + 1))
            qc.cswap(0, B(s), B(s + 1))
    else:
        raise ValueError(obs)
    qc.h(0)
    qc.measure(0, 0)
    return qc


def calib_swap_circuit(k, obs, prod):
    """Matched-depth calibration: same SWAP network on k copies of a product state (ideal 1)."""
    qc = build_kcopy_swap_circuit(k, obs, ["Phi+"] * k)      # template
    out = QuantumCircuit(2 * k + 1, 1, name=f"W_{obs}{k}_kal{prod}")
    for c in range(k):
        if prod[0] == "1":
            out.x(1 + 2 * c)
        if prod[1] == "1":
            out.x(2 + 2 * c)
    started = False
    for ins in qc.data:
        if ins.operation.name == "h" and qc.find_bit(ins.qubits[0]).index == 0:
            started = True
        if started:
            out.append(ins.operation, [qc.find_bit(q).index for q in ins.qubits], [qc.find_bit(c).index for c in ins.clbits])
    return out


def tomo_circuit(prep_label, basis):
    """2-qubit state + QWC basis rotation + measure both. prep: Bell label or '00','01','10','11'."""
    qc = QuantumCircuit(2, 2, name=f"T_{prep_label}_{basis[0]}{basis[1]}")
    if prep_label in BELL:
        bell_prep(qc, 0, 1, prep_label)
    else:
        for q, bit in enumerate(prep_label):
            if bit == "1":
                qc.x(q)
    for q, b in enumerate(basis):
        if b == "X":
            qc.h(q)
        elif b == "Y":
            qc.sdg(q)
            qc.h(q)
    qc.measure([0, 1], [0, 1])
    return qc


# ----------------------------------------------------------------------------- classes
def _bell_vectors():
    out = {}
    for lab in BELL:
        qc = QuantumCircuit(2)
        bell_prep(qc, 0, 1, lab)
        out[lab] = Statevector(qc).data
    return out


def induced_permutations():
    """Label permutations induced by U_A (x) U_B (single-qubit Cliffords) mapping Bell->Bell."""
    from qiskit.quantum_info import Clifford, random_clifford  # noqa: F401
    import qiskit.quantum_info as qi
    gens = []
    one = [np.eye(2)]
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    S = np.diag([1, 1j])
    X = np.array([[0, 1], [1, 0]])
    Z = np.diag([1, -1])
    singles = [np.eye(2), H, S, X, Z, H @ S, S @ H]
    vec = _bell_vectors()
    perms = set()
    for UA in singles:
        for UB in singles:
            U = np.kron(UB, UA)                     # qiskit little endian: qubit0 = A
            img = {}
            ok = True
            for lab, v in vec.items():
                w = U @ v
                hit = [l2 for l2, v2 in vec.items() if abs(abs(np.vdot(v2, w)) - 1) < 1e-9]
                if len(hit) != 1:
                    ok = False
                    break
                img[lab] = hit[0]
            if ok:
                perms.add(tuple(img[l] for l in BELL))
    # closure
    perms = set(perms)
    while True:
        new = {tuple(a[BELL.index(b[i])] for i in range(4)) for a in perms for b in perms} | perms
        if new == perms:
            break
        perms = new
    return sorted(perms)


def tuple_orbits(k, perms):
    seen, orbits = set(), []
    for t in itertools.product(BELL, repeat=k):
        if t in seen:
            continue
        orb = set()
        for pm in perms:
            mp = dict(zip(BELL, pm))
            u = tuple(mp[x] for x in t)
            for s in range(k):
                r = u[s:] + u[:s]
                orb.add(r)
                orb.add(tuple(reversed(r)))
        seen |= orb
        orbits.append(sorted(orb))
    return orbits


def exact_value(qc):
    from build_plan_noDD import ideal_z
    return ideal_z(qc)


def werner_classes(ks=(2, 3, 4)):
    """Orbits for k in ks, obs in (mu, I) with exact ideal value of every member; raises if an
    orbit is not constant (then the LU / cyclic argument would be wrong)."""
    perms = induced_permutations()
    res = []
    for k in ks:
        orbs = tuple_orbits(k, perms)
        for obs in ("mu", "I"):
            for o in orbs:
                vals = [exact_value(build_kcopy_swap_circuit(k, obs, list(t))) for t in o]
                if max(vals) - min(vals) > 1e-9:
                    raise AssertionError(f"orbit not constant k={k} {obs} {o[0]}: {min(vals)}..{max(vals)}")
                res.append(dict(k=k, obs=obs, members=[list(t) for t in o], value=float(np.mean(vals)),
                                rep=list(o[0])))
    return res, perms


def class_weight(members, p):
    w = werner_weights(p)
    return sum(np.prod([w[x] for x in t]) for t in members)
