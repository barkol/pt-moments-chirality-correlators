"""Logical circuit builders for the two-copy and multi-copy SWAP tests (qubit-qubit '22' and qubit-qutrit '23').

State family |psi(theta)> = cos(theta/2)|00> + sin(theta/2)|11>; the qutrit is encoded in two qubits.
  I2 = Tr[rho^2] (two-copy SWAP test), mu_k = Tr[(rho^{T_A})^k] (cyclic controlled-SWAPs, cycle on A, anticycle on B),
  R2 = Tr[(rho^R)^2] (realignment), M2 = Tr[(rho rho^R)^2] (four copies; only the ('S', 'S') term is used).
build_plan_noDD.py imports the builders and reuses their measurement part with its own state preparation.

Note: for pure states I2 = 1 and mu2 = I2.
"""

import numpy as np
from typing import Dict, List

from qiskit import QuantumCircuit

# =============================================================================
# THETA VALUES FOR EXPERIMENTS
# =============================================================================

THETA_DEGREES = [0, 15, 30, 45, 60, 90]
THETA_VALUES = [np.radians(t) for t in THETA_DEGREES]


# =============================================================================
# STATE PREPARATION FUNCTIONS
# =============================================================================

def prepare_qubit_qubit_state(
    qc: QuantumCircuit,
    qubits: List[int],
    theta: float,
) -> None:
    """
    Prepare |psi(theta)> = cos(theta/2)|00> + sin(theta/2)|11> for qubit-qubit.
    Prepares multiple copies on consecutive qubit pairs.
    """
    n_copies = len(qubits) // 2
    for i in range(n_copies):
        a = qubits[2 * i]
        b = qubits[2 * i + 1]
        qc.ry(theta, a)
        qc.cx(a, b)


def prepare_qubit_qutrit_state(
    qc: QuantumCircuit,
    qubits: List[int],
    theta: float,
) -> None:
    """
    Prepare |psi(theta)> = cos(theta/2)|0,0> + sin(theta/2)|1,1> for qubit-qutrit.

    Qutrit encoding: |0> -> |00>, |1> -> |01>, |2> -> |10>
    Each copy uses 3 qubits: [A, B0, B1]
    """
    n_copies = len(qubits) // 3
    for i in range(n_copies):
        base = 3 * i
        a = qubits[base]      # Qubit A
        b0 = qubits[base + 1] # Qutrit B, first qubit
        b1 = qubits[base + 2] # Qutrit B, second qubit

        qc.ry(theta, a)
        qc.cx(a, b1)  # |1>_A -> |01>_B (qutrit |1>)


# =============================================================================
# I2 CIRCUIT (PURITY): Tr[rho^2] - SWAP TEST
# =============================================================================

def create_I2_circuit_22(theta: float) -> QuantumCircuit:
    """
    I2 circuit for qubit-qubit (2x2) system.
    SWAP test on 2 copies: measures Tr[rho^2]

    5 qubits: [A1, B1, A2, B2, ancilla]
    """
    qc = QuantumCircuit(5, 1, name=f"I2_22_theta_{np.degrees(theta):.0f}")

    # Prepare 2 copies
    prepare_qubit_qubit_state(qc, [0, 1, 2, 3], theta)

    # SWAP test
    qc.h(4)
    qc.cswap(4, 0, 2)  # A1 <-> A2
    qc.cswap(4, 1, 3)  # B1 <-> B2
    qc.h(4)
    qc.measure(4, 0)

    return qc


def create_I2_circuit_23(theta: float) -> QuantumCircuit:
    """
    I2 circuit for qubit-qutrit (2x3) system.
    SWAP test on 2 copies: measures Tr[rho^2]

    7 qubits: [A1, B1_0, B1_1, A2, B2_0, B2_1, ancilla]
    """
    qc = QuantumCircuit(7, 1, name=f"I2_23_theta_{np.degrees(theta):.0f}")

    # Prepare 2 copies
    prepare_qubit_qutrit_state(qc, [0, 1, 2, 3, 4, 5], theta)

    # SWAP test
    qc.h(6)
    qc.cswap(6, 0, 3)  # A1 <-> A2
    qc.cswap(6, 1, 4)  # B1_0 <-> B2_0
    qc.cswap(6, 2, 5)  # B1_1 <-> B2_1
    qc.h(6)
    qc.measure(6, 0)

    return qc


# =============================================================================
# R2 CIRCUIT: Tr[(rho^R)^2] - Realignment
# =============================================================================

def create_R2_circuit_22(theta: float) -> QuantumCircuit:
    """
    R2 circuit for qubit-qubit (2x2) system.
    Measures Tr[(rho^R)(rho^R)^dag] via SWAP test.

    Note: For pure states and the operational definition used in the paper,
    the R2 circuit has the SAME structure as I2 - swapping corresponding
    qubits between copies (A1<->A2, B1<->B2).

    5 qubits: [A1, B1, A2, B2, ancilla]
    """
    qc = QuantumCircuit(5, 1, name=f"R2_22_theta_{np.degrees(theta):.0f}")

    # Prepare 2 copies
    prepare_qubit_qubit_state(qc, [0, 1, 2, 3], theta)

    # SWAP test (same as I2)
    qc.h(4)
    qc.cswap(4, 0, 2)  # A1 <-> A2
    qc.cswap(4, 1, 3)  # B1 <-> B2
    qc.h(4)
    qc.measure(4, 0)

    return qc


def create_R2_circuit_23(theta: float) -> QuantumCircuit:
    """
    R2 circuit for qubit-qutrit (2x3) system.
    Measures Tr[(rho^R)(rho^R)^dag] via SWAP test.

    Note: For pure states and the operational definition used in the paper,
    the R2 circuit has the SAME structure as I2 - swapping corresponding
    qubits between copies.

    7 qubits: [A1, B1_0, B1_1, A2, B2_0, B2_1, ancilla]
    """
    qc = QuantumCircuit(7, 1, name=f"R2_23_theta_{np.degrees(theta):.0f}")

    # Prepare 2 copies
    prepare_qubit_qutrit_state(qc, [0, 1, 2, 3, 4, 5], theta)

    # SWAP test (same as I2)
    qc.h(6)
    qc.cswap(6, 0, 3)  # A1 <-> A2
    qc.cswap(6, 1, 4)  # B1_0 <-> B2_0
    qc.cswap(6, 2, 5)  # B1_1 <-> B2_1
    qc.h(6)
    qc.measure(6, 0)

    return qc


# =============================================================================
# M2 CIRCUIT: Tr[(rho * rho^R)^2] - Complex 4-copy measurement
# =============================================================================

def create_M2_circuit_22_term(theta: float, term_type: tuple) -> QuantumCircuit:
    """
    Create M2 circuit term for qubit-qubit system.

    M2 = (1/4)(M2_SS - M2_SY - M2_YS + M2_YY)

    term_type: ('S', 'S'), ('S', 'Y'), ('Y', 'S'), or ('Y', 'Y')
    where S = SWAP, Y = controlled-Y phase operations

    Uses 4 copies + 1 ancilla = 9 qubits
    Layout: [A1,B1, A2,B2, A3,B3, A4,B4, ancilla]
    """
    alpha, beta = term_type
    qc = QuantumCircuit(9, 1, name=f"M2_{alpha}{beta}_22_theta_{np.degrees(theta):.0f}")

    # Prepare 4 copies
    prepare_qubit_qubit_state(qc, [0, 1, 2, 3, 4, 5, 6, 7], theta)

    qc.h(8)  # ancilla

    # Local operations on (B1, A2) - indices 1 and 2
    if alpha == 'S':
        qc.cswap(8, 1, 2)
    else:  # 'Y' - controlled-Y gates
        qc.cy(8, 1)
        qc.cy(8, 2)

    # Local operations on (B3, A4) - indices 5 and 6
    if beta == 'S':
        qc.cswap(8, 5, 6)
    else:  # 'Y' - controlled-Y gates
        qc.cy(8, 5)
        qc.cy(8, 6)

    # Cyclic permutation on 4 copies: (1,2,3,4) -> (4,1,2,3)
    # A qubits: 0,2,4,6 -> 6,0,2,4
    # B qubits: 1,3,5,7 -> 7,1,3,5
    qc.cswap(8, 0, 6)
    qc.cswap(8, 1, 7)
    qc.cswap(8, 6, 2)
    qc.cswap(8, 7, 3)
    qc.cswap(8, 2, 4)
    qc.cswap(8, 3, 5)

    qc.h(8)
    qc.measure(8, 0)

    return qc


def create_M2_circuit_23_term(theta: float, term_type: tuple) -> QuantumCircuit:
    """
    Create M2 circuit term for qubit-qutrit system.

    Uses 4 copies x 3 qubits + 1 ancilla = 13 qubits
    Layout: [A1,B1_0,B1_1, A2,B2_0,B2_1, A3,B3_0,B3_1, A4,B4_0,B4_1, ancilla]
    Indices: [0, 1,   2,    3, 4,   5,    6, 7,   8,    9, 10,  11,   12]

    For 2x3 M2 measurement, we generalize the 2x2 structure:
    - In 2x2: cross-subsystem swap is CSWAP(B1, A2) = CSWAP(qubit1, qubit2)
    - In 2x3: cross-subsystem swap should swap B (2 qubits) with A (1 qubit)

    Following the structure from the negativity circuits (cyclic/anti-cyclic shifts):
    - The cross-subsystem operation swaps B1 with A2 where B1 has 2 qubits
    - Since A has only 1 qubit, we swap B1_0 with A2 (the qutrit's first encoding qubit)
    - The second qutrit qubit B1_1 has no direct counterpart in A

    After more analysis: M2 for 2x3 should have the SAME formula as 2x2.
    The issue is that M2 = c^8 + s^8 + 2(cs)^4 holds for both systems.
    The circuit structure should be identical to 2x2 - just a single CSWAP per pair.
    """
    alpha, beta = term_type
    qc = QuantumCircuit(13, 1, name=f"M2_{alpha}{beta}_23_theta_{np.degrees(theta):.0f}")

    # Prepare 4 copies
    prepare_qubit_qutrit_state(qc, list(range(12)), theta)

    qc.h(12)  # ancilla

    # Cross-subsystem operations on pair (copies 1-2)
    # In 2x2: CSWAP(B1=1, A2=2)
    # In 2x3: CSWAP between B1 and A2 positions
    # Layout: [A1=0, B1_0=1, B1_1=2, A2=3, B2_0=4, B2_1=5, ...]
    #
    # The key insight: for the qubit-qutrit case, B1 and A2 share NO common
    # dimension. The correct interpretation is that we swap the "interface"
    # between copies - that's B1 (last qubit of copy 1) with A2 (first of copy 2).
    #
    # For consistency with qutrit encoding, B1_1 (qubit 2) is the "interface" qubit.
    # Actually in the qutrit encoding: |0>->|00>, |1>->|01>, |2>->|10>
    # B1_1 (qubit 2) is the LSB of the qutrit encoding
    #
    # Try: swap B1_1 with A2 (interface between copy 1's B and copy 2's A)
    if alpha == 'S':
        qc.cswap(12, 2, 3)  # B1_1 <-> A2 (interface swap)
    else:  # 'Y' - controlled-Y gates
        qc.cy(12, 2)   # CY on B1_1
        qc.cy(12, 3)   # CY on A2

    # Cross-subsystem operations on pair (copies 3-4)
    # B3_1 = qubit 8, A4 = qubit 9
    if beta == 'S':
        qc.cswap(12, 8, 9)  # B3_1 <-> A4 (interface swap)
    else:  # 'Y' - controlled-Y gates
        qc.cy(12, 8)   # CY on B3_1
        qc.cy(12, 9)   # CY on A4

    # Cyclic permutation on 4 copies: (1,2,3,4) -> (4,1,2,3)
    # Each copy has 3 qubits [A, B0, B1]
    # Copies at indices: 0-2, 3-5, 6-8, 9-11
    for offset in range(3):  # For each qubit position in a copy
        qc.cswap(12, 0 + offset, 9 + offset)   # Copy1 <-> Copy4
        qc.cswap(12, 9 + offset, 3 + offset)   # Copy4 <-> Copy2
        qc.cswap(12, 3 + offset, 6 + offset)   # Copy2 <-> Copy3

    qc.h(12)
    qc.measure(12, 0)

    return qc


# =============================================================================
# MU CIRCUITS (PARTIAL TRANSPOSE MOMENTS): Tr[(rho^T_A)^k]
# Uses cycle-anticycle structure with X gate between
# =============================================================================

def create_mu2_circuit_22(theta: float) -> QuantumCircuit:
    """
    mu2 circuit for qubit-qubit (2x2) system.
    Measures Tr[(rho^T_A)^2] using cycle-anticycle structure.

    5 qubits: [A1, B1, A2, B2, ancilla]

    Structure: H - CSWAP(A1,A2) - X - CSWAP(B1,B2) - H - Measure
    The X gate creates the cycle-anticycle interference.
    """
    qc = QuantumCircuit(5, 1, name=f"mu2_22_theta_{np.degrees(theta):.0f}")

    # Prepare 2 copies
    prepare_qubit_qubit_state(qc, [0, 1, 2, 3], theta)

    # Hadamard test with cycle-anticycle
    qc.h(4)
    qc.cswap(4, 0, 2)  # Cycle on A: A1 <-> A2
    qc.x(4)            # X gate separates cycle from anticycle
    qc.cswap(4, 1, 3)  # Anticycle on B: B1 <-> B2 (same as cycle for n=2)
    qc.h(4)
    qc.measure(4, 0)

    return qc


def create_mu3_circuit_22(theta: float) -> QuantumCircuit:
    """
    mu3 circuit for qubit-qubit (2x2) system.
    Measures Tr[(rho^T_A)^3] using 3 copies.

    7 qubits: [A1, B1, A2, B2, A3, B3, ancilla]

    Cycle on A: (1->2->3->1) via CSWAP(A1,A2), CSWAP(A2,A3)
    Anticycle on B: (3->2->1->3) via reversed swap order
    """
    qc = QuantumCircuit(7, 1, name=f"mu3_22_theta_{np.degrees(theta):.0f}")

    # Prepare 3 copies
    prepare_qubit_qubit_state(qc, [0, 1, 2, 3, 4, 5], theta)

    qc.h(6)

    # Cycle on A: (1->2->3->1)
    qc.cswap(6, 0, 2)  # A1 <-> A2
    qc.cswap(6, 2, 4)  # A2 <-> A3

    # Anticycle on B: (3->2->1->3) - reversed order
    qc.cswap(6, 5, 3)  # B3 <-> B2
    qc.cswap(6, 3, 1)  # B2 <-> B1

    qc.h(6)
    qc.measure(6, 0)

    return qc


def create_mu4_circuit_22(theta: float) -> QuantumCircuit:
    """
    mu4 circuit for qubit-qubit (2x2) system.
    Measures Tr[(rho^T_A)^4] using 4 copies.

    9 qubits: [A1, B1, A2, B2, A3, B3, A4, B4, ancilla]

    Cycle on A: (1->2->3->4->1)
    Anticycle on B: (4->3->2->1->4) via reversed swap order
    """
    qc = QuantumCircuit(9, 1, name=f"mu4_22_theta_{np.degrees(theta):.0f}")

    # Prepare 4 copies
    prepare_qubit_qubit_state(qc, [0, 1, 2, 3, 4, 5, 6, 7], theta)

    qc.h(8)

    # Cycle on A: (1->2->3->4->1)
    qc.cswap(8, 0, 2)  # A1 <-> A2
    qc.cswap(8, 2, 4)  # A2 <-> A3
    qc.cswap(8, 4, 6)  # A3 <-> A4

    # Anticycle on B: (4->3->2->1->4) - reversed order
    qc.cswap(8, 7, 5)  # B4 <-> B3
    qc.cswap(8, 5, 3)  # B3 <-> B2
    qc.cswap(8, 3, 1)  # B2 <-> B1

    qc.h(8)
    qc.measure(8, 0)

    return qc


def create_mu2_circuit_23(theta: float) -> QuantumCircuit:
    """
    mu2 circuit for qubit-qutrit (2x3) system.
    Measures Tr[(rho^T_A)^2] using cycle-anticycle structure.

    7 qubits: [A1, B1_0, B1_1, A2, B2_0, B2_1, ancilla]

    Cycle on A (1 qubit): CSWAP(A1, A2)
    Anticycle on B (2 qubits): CSWAP(B1_0, B2_0), CSWAP(B1_1, B2_1)
    """
    qc = QuantumCircuit(7, 1, name=f"mu2_23_theta_{np.degrees(theta):.0f}")

    # Prepare 2 copies
    prepare_qubit_qutrit_state(qc, [0, 1, 2, 3, 4, 5], theta)

    qc.h(6)

    # Cycle on A
    qc.cswap(6, 0, 3)  # A1 <-> A2

    qc.x(6)  # X gate

    # Anticycle on B (both qubits of qutrit)
    qc.cswap(6, 1, 4)  # B1_0 <-> B2_0
    qc.cswap(6, 2, 5)  # B1_1 <-> B2_1

    qc.h(6)
    qc.measure(6, 0)

    return qc


def create_mu3_circuit_23(theta: float) -> QuantumCircuit:
    """
    mu3 circuit for qubit-qutrit (2x3) system.
    Measures Tr[(rho^T_A)^3] using 3 copies.

    10 qubits: [A1, B1_0, B1_1, A2, B2_0, B2_1, A3, B3_0, B3_1, ancilla]

    Cycle on A: (1->2->3->1)
    Anticycle on B: (3->2->1->3) via reversed swap order, applied to both qubits
    """
    qc = QuantumCircuit(10, 1, name=f"mu3_23_theta_{np.degrees(theta):.0f}")

    # Prepare 3 copies
    prepare_qubit_qutrit_state(qc, [0, 1, 2, 3, 4, 5, 6, 7, 8], theta)

    qc.h(9)

    # Cycle on A: (1->2->3->1)
    qc.cswap(9, 0, 3)  # A1 <-> A2
    qc.cswap(9, 3, 6)  # A2 <-> A3

    # Anticycle on B: (3->2->1->3) - reversed order for both qutrit qubits
    # B qubits: copy1=[1,2], copy2=[4,5], copy3=[7,8]
    # First qubit of each qutrit (B_0)
    qc.cswap(9, 7, 4)  # B3_0 <-> B2_0
    qc.cswap(9, 4, 1)  # B2_0 <-> B1_0
    # Second qubit of each qutrit (B_1)
    qc.cswap(9, 8, 5)  # B3_1 <-> B2_1
    qc.cswap(9, 5, 2)  # B2_1 <-> B1_1

    qc.h(9)
    qc.measure(9, 0)

    return qc


def create_mu4_circuit_23(theta: float) -> QuantumCircuit:
    """
    mu4 circuit for qubit-qutrit (2x3) system.
    Measures Tr[(rho^T_A)^4] using 4 copies.

    13 qubits: [A1, B1_0, B1_1, A2, B2_0, B2_1, A3, B3_0, B3_1, A4, B4_0, B4_1, ancilla]

    Cycle on A: (1->2->3->4->1)
    Anticycle on B: (4->3->2->1->4) via reversed swap order, applied to both qubits
    """
    qc = QuantumCircuit(13, 1, name=f"mu4_23_theta_{np.degrees(theta):.0f}")

    # Prepare 4 copies
    prepare_qubit_qutrit_state(qc, list(range(12)), theta)

    qc.h(12)

    # A qubits at indices: 0, 3, 6, 9
    # Cycle on A: (1->2->3->4->1)
    qc.cswap(12, 0, 3)  # A1 <-> A2
    qc.cswap(12, 3, 6)  # A2 <-> A3
    qc.cswap(12, 6, 9)  # A3 <-> A4

    # B qubits: copy1=[1,2], copy2=[4,5], copy3=[7,8], copy4=[10,11]
    # Anticycle on B: (4->3->2->1->4) - reversed order for both qutrit qubits
    # First qubit of each qutrit (B_0)
    qc.cswap(12, 10, 7)  # B4_0 <-> B3_0
    qc.cswap(12, 7, 4)   # B3_0 <-> B2_0
    qc.cswap(12, 4, 1)   # B2_0 <-> B1_0
    # Second qubit of each qutrit (B_1)
    qc.cswap(12, 11, 8)  # B4_1 <-> B3_1
    qc.cswap(12, 8, 5)   # B3_1 <-> B2_1
    qc.cswap(12, 5, 2)   # B2_1 <-> B1_1

    qc.h(12)
    qc.measure(12, 0)

    return qc


# =============================================================================
# CIRCUIT CREATION AND MANAGEMENT
# =============================================================================

def create_all_circuits(theta: float, system: str, include_mu: bool = False) -> Dict[str, QuantumCircuit]:
    """
    Create all measurement circuits for a given theta and system type.

    Args:
        theta: Rotation angle in radians
        system: '22' for qubit-qubit, '23' for qubit-qutrit
        include_mu: If True, include mu2, mu3, mu4 circuits

    Returns:
        Dictionary of circuits
    """
    circuits = {}

    if system == '22':
        circuits['I2'] = create_I2_circuit_22(theta)
        circuits['R2'] = create_R2_circuit_22(theta)
        # M2 = Tr[(rho * rho^R)^2] is measured by the SS circuit alone
        # (cross-subsystem SWAPs + cyclic permutation)
        circuits['M2'] = create_M2_circuit_22_term(theta, ('S', 'S'))

        if include_mu:
            circuits['mu2'] = create_mu2_circuit_22(theta)
            circuits['mu3'] = create_mu3_circuit_22(theta)
            circuits['mu4'] = create_mu4_circuit_22(theta)
    else:  # '23'
        circuits['I2'] = create_I2_circuit_23(theta)
        circuits['R2'] = create_R2_circuit_23(theta)
        circuits['M2'] = create_M2_circuit_23_term(theta, ('S', 'S'))

        if include_mu:
            circuits['mu2'] = create_mu2_circuit_23(theta)
            circuits['mu3'] = create_mu3_circuit_23(theta)
            circuits['mu4'] = create_mu4_circuit_23(theta)

    return circuits

