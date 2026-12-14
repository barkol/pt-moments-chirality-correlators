#!/usr/bin/env python
"""Plan builder of the run without dynamical decoupling (job davcatil7guc73celmfg): the complete set of
partial-transpose / purity moments on one IBM backend.

Every moment needed by the paper's reconstruction is measured on the SAME backend in as few
jobs as possible, for test states AND for a disjoint calibration set (out-of-sample f_k).

  2x2: D2 (destructive SWAP, = I2 = mu2), I3, mu3, I4, mu4       (+ M2SS with --z-m2ss)
  2x3: D2, I3, mu3, I4, mu4, mu5, mu6; Hadamard-test I2 kept on 2 states per system as cross-check
  Werner (werner_circuits.py): one (two for nonzero classes) representative
       of each of the 24 LU x cyclic classes of Bell k-tuples (k = 2,3,4; obs mu, I), matched-depth
       |00>^k, |01>^k calibration, and 9-basis tomography of the 4 Bell states + 4 computational
       states, multiplexed on disjoint tiles with per-tile readout matrices.
  test states  : |psi(theta)>, theta in {0,15,30,45,60,90} deg (2x2, 2x3) + Phi+, Phi-, Psi+, Psi- (2x2)
  calibration  : product states (ideal value 1 for every circuit), disjoint from the test set
  kal_spl      : one entangled state LU-equivalent to the family at theta=75 deg (not a test
                 angle), held out as a validation point; NOT used for f_k unless asked.
  readout      : |0>,|1> on every physical qubit that carries an ancilla readout.

Circuit builders are imported from moment_circuits.py (I2, mu2, mu3,
mu4, M2_SS). Their measurement part (everything from the first gate on the ancilla) is reused
verbatim and prefixed with a state preparation; for |psi(theta)> the result is checked to be
instruction-identical to the original builder. I3, I4 (cycle on A and B) and mu5, mu6 (2x3,
cycle on A, anticycle on B) are not in moment_circuits.py; they are built here in the same
cyclic-CSWAP style and verified against exact theory in --simulate.

Depth optimisation: every CSWAP is rewritten as CX.CCX.CX and the measurement part goes through the
error-budget selector of toptoffoli (github.com/barkol/toptoffoli, commit 93ef8a43, vendored in code/vendor/toptoffoli;
semantics='subroutine', i.e. WITHOUT condition (U)). The pass is applied to the
STATE-INDEPENDENT measurement part only, so calibration and test states run the same gate
sequence (otherwise f_k would not transfer). Each optimised circuit must reproduce the
ancilla expectation of the exact one on every state (|diff| < 1e-9) or the exact circuit is
kept (fail closed).

Modes (all files are written to --workdir, default data/rebuilt_plans/noDD or $REPRO_OUTPUT/rebuilt_plans/noDD,
so the archived plan of record in data/hardware/davcatil7guc73celmfg/ is never overwritten):
  --dry-run   (default) build, optimise, verify, transpile; write plan_<backend>.{json,qpy};
              print circuits, 2q depth, shots, QPU seconds vs budget. Offline with --fake FakeFez
              (or any fake backend of qiskit_ibm_runtime.fake_provider); without --fake it needs an IBM Quantum account.
  --simulate  exact statevector check of every logical AND every transpiled circuit against
              theory; writes simulated counts (ideal and with synthetic noise) to synthetic/.
  --submit    submit the plan (needs an IBM Quantum account; checks service.usage()); resumable.
  --fetch     fetch results of the jobs listed in submission_state.json.
Values stored in the plan: 'variant' / 'variant_submitted' = 'toptoffoli' or 'dokladny' (= exact circuit, no
toptoffoli pass); role 'kal' = product calibration state, 'kal_spl' = entangled validation state.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))                             # code/
TOPT = HERE.parent / "vendor" / "toptoffoli"                     # vendored toptoffoli, commit 93ef8a43

import moment_circuits as R  # noqa: E402  (circuit builders)
from qiskit import QuantumCircuit, transpile, qpy  # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402

import moments_estimators as P  # noqa: E402
from repo_paths import out as _out  # noqa: E402

US_PER_SHOT = 293.0
THETAS = [0, 15, 30, 45, 60, 90]
SEED = 20261001
OPT_LEVEL = 3
NQ = {"22": 2, "23": 3}
MOMENTS = {"22": ["I2", "mu2", "I3", "mu3", "I4", "mu4"],
           "23": ["I2", "mu2", "I3", "mu3", "I4", "mu4", "mu5", "mu6"]}
# M2SS (the 4-copy circuit M2_SS) equals mu4 only on |psi(theta)> and Bell states; it is
# not local-unitary invariant (product states give 0 or 1/4), so product-state calibration of it
# is impossible. Optional: --z-m2ss.
WORK = None          # set in main() from --workdir
STAN = None          # WORK / "submission_state.json"
WYNIKI = None        # WORK / "results"


def k_of(moment):
    return 4 if moment == "M2SS" else int(moment[-1])


def log(*a):
    print(*a, flush=True)


def atomic_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


# ============================================================================ states
def _psi(theta_deg, system):
    th = math.radians(theta_deg)
    prep = R.prepare_qubit_qubit_state if system == "22" else R.prepare_qubit_qutrit_state
    return lambda qc, q: prep(qc, list(q), th)


def _bell(kind):
    def f(qc, q):
        a, b = q
        qc.h(a)
        qc.cx(a, b)
        if kind in ("psi_plus", "psi_minus"):
            qc.x(b)
        if kind in ("phi_minus", "psi_minus"):
            qc.z(a)
    return f


def _gates(*ops):
    def f(qc, q):
        for g, i in ops:
            getattr(qc, g)(q[i])
    return f


def _ent_cal(system, theta_deg=75):
    th = math.radians(theta_deg)
    if system == "22":      # c|01> + s|10>
        def f(qc, q):
            qc.ry(th, q[0]); qc.cx(q[0], q[1]); qc.x(q[1])
    else:                   # c|0,2> + s|1,0>   (qutrit |2> = (b0,b1) = (1,0))
        def f(qc, q):
            qc.ry(th, q[0]); qc.x(q[0]); qc.cx(q[0], q[1]); qc.x(q[0])
    return f


def state_list():
    S = []
    for sysn in ("22", "23"):
        for t in THETAS:
            S.append(dict(system=sysn, label=f"psi_th{t:03d}", role="test", theta_deg=t, prep=_psi(t, sysn)))
    for b in ("phi_plus", "phi_minus", "psi_plus", "psi_minus"):
        S.append(dict(system="22", label=f"bell_{b}", role="test", theta_deg=None, prep=_bell(b)))
    # calibration: product states, none equal to a test state (|00> = psi(0) is excluded)
    S += [dict(system="22", label="kal_01", role="kal", theta_deg=None, prep=_gates(("x", 1))),
          dict(system="22", label="kal_10", role="kal", theta_deg=None, prep=_gates(("x", 0))),
          dict(system="22", label="kal_p0", role="kal", theta_deg=None, prep=_gates(("h", 0))),
          dict(system="22", label="kal_0p", role="kal", theta_deg=None, prep=_gates(("h", 1))),
          dict(system="22", label="kalspl_th075", role="kal_spl", theta_deg=75, prep=_ent_cal("22"))]
    S += [dict(system="23", label="kal_0_1", role="kal", theta_deg=None, prep=_gates(("x", 2))),
          dict(system="23", label="kal_1_2", role="kal", theta_deg=None, prep=_gates(("x", 0), ("x", 1))),
          dict(system="23", label="kal_p_0", role="kal", theta_deg=None, prep=_gates(("h", 0))),
          dict(system="23", label="kal_0_p01", role="kal", theta_deg=None, prep=_gates(("h", 2))),
          dict(system="23", label="kalspl_th075", role="kal_spl", theta_deg=75, prep=_ent_cal("23"))]
    return S


def one_copy_rho(st):
    """Density matrix of one copy in the (d_A x d_B) basis, from the prep circuit itself."""
    n = NQ[st["system"]]
    qc = QuantumCircuit(n)
    st["prep"](qc, list(range(n)))
    sv = Statevector(qc).data
    if st["system"] == "22":
        psi = np.array([[sv[a + 2 * b] for b in range(2)] for a in range(2)])
    else:
        enc = {0: (0, 0), 1: (0, 1), 2: (1, 0)}       # qutrit j -> (b0, b1)
        psi = np.array([[sv[a + 2 * enc[j][0] + 4 * enc[j][1]] for j in range(3)] for a in range(2)])
        leak = sum(abs(sv[a + 2 + 4]) ** 2 for a in range(2))
        if leak > 1e-12:
            raise AssertionError(f"{st['label']}: leakage to unused qutrit level {leak}")
    v = psi.reshape(-1)
    return np.outer(v, v.conj())


# ============================================================================ circuits
_BUILDERS = {
    ("22", "I2"): R.create_I2_circuit_22, ("22", "mu2"): R.create_mu2_circuit_22,
    ("22", "mu3"): R.create_mu3_circuit_22, ("22", "mu4"): R.create_mu4_circuit_22,
    ("22", "M2SS"): lambda t: R.create_M2_circuit_22_term(t, ("S", "S")),
    ("23", "I2"): R.create_I2_circuit_23, ("23", "mu2"): R.create_mu2_circuit_23,
    ("23", "mu3"): R.create_mu3_circuit_23, ("23", "mu4"): R.create_mu4_circuit_23,
    ("23", "M2SS"): lambda t: R.create_M2_circuit_23_term(t, ("S", "S")),
}


def _split_measurement(qc):
    """Measurement part of a repo builder = all instructions from the first one on the ancilla."""
    anc = qc.num_qubits - 1
    idx = next(i for i, ins in enumerate(qc.data) if any(qc.find_bit(q).index == anc for q in ins.qubits))
    for ins in qc.data[:idx]:
        if ins.operation.name not in ("ry", "cx"):
            raise AssertionError(f"unexpected prep gate {ins.operation.name} in {qc.name}")
    out = QuantumCircuit(qc.num_qubits, 1)
    for ins in qc.data[idx:]:
        out.append(ins.operation, [qc.find_bit(q).index for q in ins.qubits], [qc.find_bit(c).index for c in ins.clbits])
    return out


def _generic_measurement(system, moment):
    """Same cyclic-CSWAP style as moment_circuits.create_mu3/mu4 (cycle A, anticycle B for mu;
    the same cycle on A and B for I)."""
    n, k = NQ[system], k_of(moment)
    anc = n * k
    qc = QuantumCircuit(n * k + 1, 1)
    A = [c * n for c in range(k)]
    Bs = [[c * n + j for c in range(k)] for j in range(1, n)]
    qc.h(anc)
    for c in range(k - 1):
        qc.cswap(anc, A[c], A[c + 1])
    for B in Bs:
        if moment.startswith("mu"):
            for c in range(k - 1, 0, -1):
                qc.cswap(anc, B[c], B[c - 1])
        else:
            for c in range(k - 1):
                qc.cswap(anc, B[c], B[c + 1])
    qc.h(anc)
    qc.measure(anc, 0)
    return qc


def measurement_part(system, moment):
    if (system, moment) in _BUILDERS:
        return _split_measurement(_BUILDERS[(system, moment)](0.0)), "repo:run_M2_I2_R2_experiment"
    return _generic_measurement(system, moment), "local:cyclic-CSWAP"


def full_circuit(st, moment, meas):
    n, k = NQ[st["system"]], k_of(moment)
    qc = QuantumCircuit(n * k + 1, 1, name=f"{st['system']}_{moment}_{st['label']}")
    for c in range(k):
        st["prep"](qc, list(range(c * n, (c + 1) * n)))
    qc.compose(meas, inplace=True)
    return qc


def check_repo_identity(st, moment, qc):
    """For |psi(theta)> the assembled circuit must equal the repo builder instruction by instruction."""
    if st["theta_deg"] is None or st["role"] != "test" or (st["system"], moment) not in _BUILDERS:
        return
    ref = _BUILDERS[(st["system"], moment)](math.radians(st["theta_deg"]))
    sig = lambda c: [(i.operation.name, tuple(float(p) for p in i.operation.params),
                      tuple(c.find_bit(q).index for q in i.qubits)) for i in c.data]
    if sig(ref) != sig(qc):
        raise AssertionError(f"{qc.name}: differs from repo builder {ref.name}")




# ============================================================================ destructive SWAP (k = 2)
def destructive_circuit(st):
    """Garcia-Escartin & Chamorro-Posada, PRA 87, 052330 (2013): no ancilla. For every pair of
    corresponding qubits (copy1_i, copy2_i): CX(copy1_i -> copy2_i), H(copy1_i), measure all.
    Tr(rho^2) = < prod_i (-1)^{a_i b_i} >. mu_2 = I_2 identically, so this replaces both."""
    n = NQ[st["system"]]
    qc = QuantumCircuit(2 * n, 2 * n, name=f"{st['system']}_D2_{st['label']}")
    for c in range(2):
        st["prep"](qc, list(range(c * n, (c + 1) * n)))
    for i in range(n):
        qc.cx(i, n + i)
        qc.h(i)
    qc.measure(list(range(2 * n)), list(range(2 * n)))
    return qc


def d2_sign(idx, n):
    """Parity sign of clbit pattern idx (bit c = clbit c) for a destructive circuit on 2n bits."""
    s = 1
    for i in range(n):
        if (idx >> i) & 1 and (idx >> (n + i)) & 1:
            s = -s
    return s


# ============================================================================ toptoffoli pass
def toptoffoli_commit():
    return "93ef8a43 (vendored)"


def anc_of(qc):
    qs = [qc.find_bit(i.qubits[0]).index for i in qc.data if i.operation.name == "measure"]
    if len(qs) != 1:
        raise AssertionError(f"{qc.name}: ancilla circuit needs exactly one measurement")
    return qs[0]


def split_prep_meas(qc):
    """(prep, meas): meas = every instruction from the first one touching the ancilla."""
    anc = anc_of(qc)
    idx = next(i for i, ins in enumerate(qc.data) if any(qc.find_bit(q).index == anc for q in ins.qubits))
    prep = QuantumCircuit(qc.num_qubits, qc.num_clbits)
    meas = QuantumCircuit(qc.num_qubits, qc.num_clbits)
    for j, ins in enumerate(qc.data):
        (prep if j < idx else meas).append(ins.operation, [qc.find_bit(q).index for q in ins.qubits],
                                           [qc.find_bit(c).index for c in ins.clbits])
    return prep, meas


def _fredkin_to_ccx(qc):
    out = QuantumCircuit(qc.num_qubits)
    for ins in qc.data:
        q = [qc.find_bit(x).index for x in ins.qubits]
        name = ins.operation.name
        if name == "measure":
            continue
        if name == "cswap":
            c, x, y = q
            out.cx(y, x); out.ccx(c, x, y); out.cx(y, x)
        else:
            out.append(ins.operation, q)
    return out


def _run_selector(args):
    meas_qpy, p2q, p1q, out_q = args
    sys.path.insert(0, str(TOPT))
    from qiskit import ClassicalRegister
    from toffoli_optimizer.core.decomposition_selector import ErrorBudgetSelector
    from toffoli_optimizer.core.error_model import HardwareErrorModel
    meas = qpy.load(io.BytesIO(meas_qpy))[0]
    anc = anc_of(meas)
    m = _fredkin_to_ccx(meas)
    sel = ErrorBudgetSelector(error_model=HardwareErrorModel(p2q=p2q, p1q=p1q), semantics="subroutine")
    t0 = time.time()
    res = sel.select(m)  # all data/ancilla inputs: state-independent certificate
    rep = res["report"]
    c = res["circuit"]
    c.add_register(ClassicalRegister(1, "c"))
    c.measure(anc, 0)
    buf = io.BytesIO(); qpy.dump(c, buf)
    keep = {k: rep[k] for k in ("sites_found", "sites_applied", "two_qubit_before", "two_qubit_after",
                                "infidelity_before", "infidelity_after", "certified_error_budget",
                                "verified", "semantics", "fell_back_to_exact")}
    keep["n_rphase_R"] = len(rep.get("rphase_admitted", []))
    keep["n_window_pairs"] = len(rep.get("window_pairs_admitted", []))
    keep["n_control_drop"] = len(rep.get("approx_admitted", []))
    keep["certification"] = rep.get("verify_info", {}).get("certification")
    keep["seconds"] = time.time() - t0
    out_q.put((buf.getvalue(), json.dumps(keep, default=str)))


def optimise_measurement(tag, meas, p2q, p1q, timeout_s=90):
    """Selector in a child process (timeout, fail closed). Cached on disk."""
    cache = (WORK if WORK is not None else _out("rebuilt_plans", "noDD", is_dir=True)) / "opt_cache"
    cache.mkdir(exist_ok=True)
    key = hashlib.sha256((str(meas) + f"{p2q:.3e}{p1q:.3e}" + toptoffoli_commit()).encode()).hexdigest()[:16]
    fq, fj = cache / f"{tag}_{key}.qpy", cache / f"{tag}_{key}.json"
    if fj.exists():
        rep = json.load(open(fj))
        return (qpy.load(open(fq, "rb"))[0] if fq.exists() else None), rep
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    buf = io.BytesIO(); qpy.dump(meas, buf)
    p = ctx.Process(target=_run_selector, args=((buf.getvalue(), p2q, p1q, q),))
    p.start()
    try:
        data, rep = q.get(timeout=timeout_s)
    except Exception:  # noqa: BLE001
        log(f"  [toptoffoli] {tag}: timeout/error -> exact variant")
        p.terminate(); p.join()
        rep = {"error": "timeout_or_failure", "timeout_s": timeout_s}
        json.dump(rep, open(fj, "w"))
        return None, rep
    p.join()
    rep = json.loads(rep)
    fq.write_bytes(data)
    json.dump(rep, open(fj, "w"), indent=1)
    return qpy.load(io.BytesIO(data))[0], rep


# ============================================================================ simulation helpers
def exact_probs(qc):
    """Exact distribution over the classical bits (index bit c = clbit c); measurements at the end."""
    from qiskit_aer import AerSimulator
    body = QuantumCircuit(qc.num_qubits)
    mq = {}
    for ins in qc.data:
        if ins.operation.name in ("barrier", "delay"):
            continue
        if ins.operation.name == "measure":
            mq[qc.find_bit(ins.clbits[0]).index] = qc.find_bit(ins.qubits[0]).index
            continue
        body.append(ins.operation, [qc.find_bit(q).index for q in ins.qubits])
    order = [mq[c] for c in sorted(mq)]
    if sorted(mq) != list(range(len(mq))):
        raise AssertionError(f"{qc.name}: clbits not contiguous")
    body.save_probabilities(order)
    sim = AerSimulator(method="statevector")
    return np.asarray(sim.run(transpile(body, sim, optimization_level=0)).result().data()["probabilities"])


def ideal_z(qc):
    p = exact_probs(qc)
    return float(p[0] - p[1])


def value_from_probs(kind, p, n=None):
    if kind == "anc":
        return float(p[0] - p[1])
    if kind == "D2":
        nb = int(round(math.log2(len(p))))
        return float(sum(p[i] * d2_sign(i, nb // 2) for i in range(len(p))))
    raise ValueError(kind)


def compact(tqc):
    act = sorted({tqc.find_bit(q).index for ins in tqc.data if ins.operation.name not in ("barrier", "delay")
                  for q in ins.qubits})
    mp_ = {q: i for i, q in enumerate(act)}
    out = QuantumCircuit(len(act), tqc.num_clbits)
    for ins in tqc.data:
        if ins.operation.name in ("barrier", "delay"):
            continue
        out.append(ins.operation, [mp_[tqc.find_bit(q).index] for q in ins.qubits],
                   [tqc.find_bit(c).index for c in ins.clbits])
    return out


def measured_map(tqc):
    """clbit -> physical qubit for every measurement."""
    return {tqc.find_bit(i.clbits[0]).index: tqc.find_bit(i.qubits[0]).index
            for i in tqc.data if i.operation.name == "measure"}


def twoq_stats(tqc):
    n2 = sum(1 for ins in tqc.data if len(ins.qubits) == 2 and ins.operation.name not in ("barrier",))
    d2 = tqc.depth(filter_function=lambda ins: len(ins.qubits) == 2 and ins.operation.name != "barrier")
    return n2, d2


# ============================================================================ build
CROSS_I2 = {"22": {"psi_th045", "kal_01"}, "23": {"psi_th045", "kal_0_1"}}
W_SHORT = {"Phi+": "Fp", "Phi-": "Fm", "Psi+": "Pp", "Psi-": "Pm"}


def build_logical(opts):
    """All ancilla-type and destructive circuits (logical). Werner SWAP circuits included."""
    import werner_circuits as W
    items = []
    for st in state_list():
        rho = one_copy_rho(st)
        dA, dB = P.DIM[st["system"]]
        th = P.moments_of(rho, dA, dB)
        truth = {"N": th["N"], "C3": th["C3"], "C4": th["C4"], **{f"mu{k}": th[f"mu{k}"] for k in range(2, 7)},
                 **{f"I{k}": th[f"I{k}"] for k in range(2, 5)}}
        base = dict(system=st["system"], label=st["label"], role=st["role"], theta_deg=st["theta_deg"], truth=truth,
                    prio=0 if st["label"].startswith("bell_") else (1 if st["system"] == "22" else 2))
        moms = list(MOMENTS[st["system"]])
        if opts.destrukcyjny:
            moms = [m for m in moms if m not in ("I2", "mu2")]
            if st["label"] in CROSS_I2[st["system"]]:
                moms = ["I2"] + moms
            qc = destructive_circuit(st)
            items.append(dict(base, name=qc.name, moment="D2", k=2, kind="D2", theory=th["I2"],
                              origin="local:destructive-SWAP", qc=qc))
        for m in moms:
            meas, origin = measurement_part(st["system"], m)
            qc = full_circuit(st, m, meas)
            check_repo_identity(st, m, qc)
            items.append(dict(base, name=qc.name, moment=m, k=k_of(m), kind="anc",
                              theory=th["mu4"] if m == "M2SS" else th[m], origin=origin, qc=qc))
    # ---- Werner (werner_circuits.py)
    classes, perms = W.werner_classes()
    wclasses = []
    for cid, c in enumerate(classes):
        reps = [c["rep"]]
        if abs(c["value"]) > 1e-9 and len(c["members"]) > 1 and opts.werner_druga_reprezentacja:
            reps.append(c["members"][-1])
        wclasses.append(dict(id=cid, k=c["k"], obs=c["obs"], value=c["value"], members=c["members"], reps=reps))
        for r_i, rep in enumerate(reps):
            qc = W.build_kcopy_swap_circuit(c["k"], c["obs"], rep)
            qc.name = f"W_{c['obs']}{c['k']}_" + "_".join(W_SHORT[x] for x in rep)
            items.append(dict(name=qc.name, system="W", moment=f"{c['obs']}{c['k']}", k=c["k"], kind="anc",
                              label="_".join(W_SHORT[x] for x in rep), role="wpat", theta_deg=None,
                              theory=c["value"], class_id=cid, rep_index=r_i, prio=0,
                              origin="werner_circuits", qc=qc))
    for k in (2, 3, 4):
        for obs in ("mu", "I"):
            for prod in ("00", "01"):
                qc = W.calib_swap_circuit(k, obs, prod)
                items.append(dict(name=qc.name, system="W", moment=f"{obs}{k}", k=k, kind="anc", label=f"kal{prod}",
                                  role="kal", theta_deg=None, theory=1.0, prio=0, origin="werner_circuits", qc=qc))
    names = [it["name"] for it in items]
    if len(set(names)) != len(names):
        raise AssertionError("duplicate circuit names")
    return items, dict(classes=wclasses, n_label_permutations=len(perms))


def optimise_items(items, p2q, p1q):
    """toptoffoli on the state-independent measurement part of every ancilla circuit."""
    reps = {}
    for it in items:
        it["qc_opt"] = None
        if it["kind"] != "anc":
            continue
        prep, meas = split_prep_meas(it["qc"])
        key = f"{it['system']}_{it['moment']}"
        if key not in reps:
            log(f"  toptoffoli: {key} ...")
            mo, rep = optimise_measurement(key, meas, p2q, p1q)
            reps[key] = (str(meas), mo, rep)
            log(f"    sites_found={rep.get('sites_found')} 2q {rep.get('two_qubit_before')}->{rep.get('two_qubit_after')} "
                f"cert={rep.get('certification')} fell_back={rep.get('fell_back_to_exact')} {rep.get('error', '')}")
        if reps[key][0] != str(meas):
            raise AssertionError(f"{it['name']}: measurement part differs within group {key}")
        mo = reps[key][1]
        if mo is not None:
            q = prep.copy()
            q.compose(mo, inplace=True)
            q.name = it["name"]
            it["qc_opt"] = q
    return {k: v[2] for k, v in reps.items()}


def verify_optimised(items):
    nfail = 0
    for it in items:
        if it.get("qc_opt") is None:
            it["variant"] = "dokladny"
            continue
        if abs(it["z_ideal"] - ideal_z(it["qc_opt"])) < 1e-9:
            it["variant"] = "toptoffoli"
        else:
            it["variant"], it["qc_opt"] = "dokladny", None
            nfail += 1
            log(f"  VERIFICATION FAILED {it['name']} -> exact (dokladny)")
    return nfail


def add_ideal(items):
    for it in items:
        it["z_ideal"] = value_from_probs(it["kind"], exact_probs(it["qc"]))


def check_logical(items, wmeta):
    bad = []
    for it in items:
        z = it["z_ideal"]
        if it["moment"] == "M2SS":
            if it["theta_deg"] is not None and it["role"] == "test" and abs(z - it["theory"]) > 1e-9:
                bad.append((it["name"], z, it["theory"]))
        elif abs(z - it["theory"]) > 1e-9:
            bad.append((it["name"], z, it["theory"]))
    return bad


def check_werner_chain(wmeta):
    """mu_k(p), I_k(p) from the ideal class values vs the density matrix, on a p grid."""
    import werner_circuits as W
    worst = 0.0
    for p in np.linspace(0, 1, 21):
        th = P.moments_of(W.werner_rho(p), 2, 2)
        for k in (2, 3, 4):
            for obs in ("mu", "I"):
                v = sum(c["value"] * W.class_weight(c["members"], p) for c in wmeta["classes"] if c["k"] == k and c["obs"] == obs)
                worst = max(worst, abs(v - th[f"{obs}{k}"]))
    m = {}
    for k in (2, 3, 4):
        for obs in ("mu", "I"):
            m[f"{obs}{k}"] = sum(c["value"] * W.class_weight(c["members"], 0.5) for c in wmeta["classes"] if c["k"] == k and c["obs"] == obs)
    c3, c4 = m["mu3"] - m["I3"], m["mu4"] - m["I4"]
    n_ng = P.newton_girard_negativity({2: m["mu2"], 3: m["mu3"], 4: m["mu4"]}, 4)[0]
    return worst, c3, c4, n_ng


def get_backend(name, instance, fake):
    if fake:
        from qiskit_ibm_runtime import fake_provider
        return getattr(fake_provider, fake)(), None
    from qiskit_ibm_runtime import QiskitRuntimeService
    svc = QiskitRuntimeService(name=instance)
    return svc.backend(name), svc


def device_p2q(backend):
    t = backend.target
    for g in ("cz", "ecr", "cx"):
        if g in t.operation_names:
            errs = [p.error for p in t[g].values() if p is not None and p.error is not None and p.error < 0.5]
            p1 = [p.error for p in t["sx"].values() if p is not None and p.error is not None and p.error < 0.5]
            return g, float(np.median(errs)), float(np.median(p1))
    raise RuntimeError("no 2q gate in target")


def group_key(m):
    return f"{m['system']}_{m['kind']}_k{m['k']}"


def transpile_group(circs, backend, layouts):
    """Layout chosen once per group (system, kind, k) from the largest circuit of the group."""
    out = [None] * len(circs)
    groups = {}
    for i, (meta, qc) in enumerate(circs):
        groups.setdefault(group_key(meta), []).append(i)
    for g, idx in groups.items():
        if g not in layouts:
            rep_i = max(idx, key=lambda i: (circs[i][0]["label"] in ("psi_th045",), circs[i][1].size()))
            t0 = transpile(circs[rep_i][1], backend, optimization_level=OPT_LEVEL, seed_transpiler=SEED)
            layouts[g] = list(t0.layout.initial_index_layout(filter_ancillas=True))
        tq = transpile([circs[i][1] for i in idx], backend, optimization_level=OPT_LEVEL,
                       seed_transpiler=SEED, initial_layout=layouts[g])
        for i, t in zip(idx, tq):
            out[i] = t
    return out


def readout_circuits(users, backend):
    """users: physical qubit -> lowest priority of circuits whose ancilla is read on it."""
    res = []
    for q in sorted(users):
        for b in (0, 1):
            qc = QuantumCircuit(1, 1, name=f"ro_ro{b}_q{q}")
            if b:
                qc.x(0)
            qc.measure(0, 0)
            t = transpile(qc, backend, optimization_level=1, initial_layout=[q], seed_transpiler=SEED)
            res.append((dict(name=qc.name, system="ro", moment=f"ro{b}", k=0, kind="anc", label=f"q{q}", role="ro",
                             theta_deg=None, theory=1.0 - 2 * b, z_ideal=1.0 - 2 * b, q_meas=q, prio=users[q]), t))
    return res


# ---------------------------------------------------------------------------- multiplexed tomography
def choose_tiles(backend, n_max):
    """Disjoint coupled pairs, >= 1 idle qubit between tiles (no tile qubit adjacent to another tile)."""
    t = backend.target
    cmap = t.build_coupling_map()
    nb = {q: set() for q in range(t.num_qubits)}
    for u, v in cmap.get_edges():
        nb[u].add(v); nb[v].add(u)
    g2 = "cz" if "cz" in t.operation_names else "ecr"
    ro = {q: (t["measure"][(q,)].error if t["measure"].get((q,)) is not None and t["measure"][(q,)].error is not None else 1)
          for q in range(t.num_qubits)}
    cand = []
    for (u, v), prop in t[g2].items():
        if prop is None or prop.error is None or u > v and (v, u) in t[g2]:
            continue
        if prop.error < 0.01 and ro[u] < 0.03 and ro[v] < 0.03:
            cand.append((prop.error + ro[u] + ro[v], u, v))
    cand.sort()
    tiles, blocked = [], set()
    for _, u, v in cand:
        if u in blocked or v in blocked:
            continue
        tiles.append((u, v))
        blocked |= {u, v} | nb[u] | nb[v]
        if len(tiles) >= n_max:
            break
    return tiles


def build_mux(backend, tiles, tomo_items, name):
    """tomo_items: list of (prep, basis) placed on tiles 0..len-1 of one wide circuit."""
    import werner_circuits as W
    nt = len(tomo_items)
    wide = QuantumCircuit(2 * nt, 2 * nt, name=name)
    for t, (prep, basis) in enumerate(tomo_items):
        wide.compose(W.tomo_circuit(prep, basis), qubits=[2 * t, 2 * t + 1], clbits=[2 * t, 2 * t + 1], inplace=True)
    lay = [q for t in range(nt) for q in tiles[t]]
    tq = transpile(wide, backend, optimization_level=1, initial_layout=lay, seed_transpiler=SEED)
    # checks: no routing, readout mapping, gates stay inside tiles
    fil = list(tq.layout.final_index_layout())[:2 * nt]
    if fil != lay:
        raise AssertionError(f"{name}: final_index_layout {fil} != initial {lay}")
    mm = measured_map(tq)
    if mm != {c: lay[c] for c in range(2 * nt)}:
        raise AssertionError(f"{name}: readout mapping differs from tiles")
    tile_of = {q: t for t in range(nt) for q in tiles[t]}
    for ins in tq.data:
        qs = {tq.find_bit(q).index for q in ins.qubits}
        if ins.operation.name in ("barrier", "delay"):
            continue
        ts = {tile_of.get(q, -1) for q in qs}
        if len(ts) != 1 or -1 in ts:
            raise AssertionError(f"{name}: instruction {ins.operation.name} on {qs} crosses tiles")
    tq.name = name
    meta = dict(name=name, system="T", moment="tomo", k=0, kind="mux", label=name, role="tomo", theta_deg=None, prio=0,
                tiles=[dict(t=t, phys=list(tiles[t]), prep=p, basis="".join(b)) for t, (p, b) in enumerate(tomo_items)],
                final_index_layout=fil)
    return meta, tq


def tile_subcircuits(tq, tiles_meta):
    """Per-tile 2-qubit sub-circuits of a transpiled mux circuit (for exact simulation)."""
    out = []
    for tm in tiles_meta:
        u, v = tm["phys"]
        sub = QuantumCircuit(2, 2)
        mp_ = {u: 0, v: 1}
        for ins in tq.data:
            qs = [tq.find_bit(q).index for q in ins.qubits]
            if ins.operation.name in ("barrier", "delay") or not set(qs) <= {u, v}:
                continue
            cl = [tq.find_bit(c).index - 2 * tm["t"] for c in ins.clbits]
            sub.append(ins.operation, [mp_[q] for q in qs], cl)
        out.append(sub)
    return out


# ============================================================================ dry-run / plan
def make_plan(a):
    import werner_circuits as W
    backend, svc = get_backend(a.backend, a.instance, a.fake)
    bname = backend.name if isinstance(backend.name, str) else backend.name()
    g2, p2q, p1q = device_p2q(backend)
    log(f"backend {bname}: median {g2} error p2q={p2q:.2e}, sx p1q={p1q:.2e}")
    items, wmeta = build_logical(a)
    add_ideal(items)
    bad = check_logical(items, wmeta)
    if bad:
        raise SystemExit(f"ERROR: circuits disagree with theory: {bad[:5]}")
    opt_rep = {}
    if not a.bez_optymalizacji:
        opt_rep = optimise_items(items, p2q, p1q)
        log(f"verification of the toptoffoli variant: {verify_optimised(items)} disagreeing")
    else:
        for it in items:
            it["qc_opt"], it["variant"] = None, "dokladny"
    log(f"transpiling {len(items)} circuits ...")
    lay_e, lay_o = {}, {}
    t_exact = transpile_group([(it, it["qc"]) for it in items], backend, lay_e)
    t_opt = transpile_group([(it, it["qc_opt"] if it.get("qc_opt") is not None else it["qc"]) for it in items], backend, lay_o) \
        if not a.bez_optymalizacji else t_exact
    grp = {}
    for it, te, to in zip(items, t_exact, t_opt):
        g = grp.setdefault((it["system"], it["moment"]), dict(ok=True, ne=0, no=0))
        g["ok"] &= it["variant"] == "toptoffoli"
        g["ne"] += twoq_stats(te)[0]
        g["no"] += twoq_stats(to)[0]
    choice = {k: (g["ok"] and g["no"] < g["ne"]) for k, g in grp.items()}
    log("variant per (system, moment): " + ", ".join(
        f"{k[0]}_{k[1]}:{'T' if v else 'D'}({grp[k]['ne']}->{grp[k]['no']})" for k, v in choice.items()))
    final = []
    for it, te, to in zip(items, t_exact, t_opt):
        use_opt = choice[(it["system"], it["moment"])]
        tq = to if use_opt else te
        it["variant_submitted"] = "toptoffoli" if use_opt else "dokladny"
        it["n2q_exact"], it["d2q_exact"] = twoq_stats(te)
        it["n2q_opt"], it["d2q_opt"] = twoq_stats(to)
        mm = measured_map(tq)
        it["meas_map"] = mm
        it["q_meas"] = mm[0] if it["kind"] == "anc" else None
        it["layout"] = (lay_o if use_opt else lay_e)[group_key(it)]
        it["final_index_layout"] = list(tq.layout.final_index_layout()) if tq.layout else None
        tq.name = it["name"]
        final.append((it, tq))
    # multiplexed tomography (Bell states + |00>,|01>,|10>,|11> in 9 bases) and per-tile readout matrices
    preps = W.BELL + ["00", "01", "10", "11"]
    titems = [(pr, b) for pr in preps for b in W.BASES]
    tiles = choose_tiles(backend, a.kafelki)
    log(f"tomography tiles: {len(tiles)} pairs separated by >= 1 free qubit")
    if len(tiles) < 8:
        raise SystemExit("ERROR: too few tiles")
    nt = len(tiles)
    chunks = [titems[i:i + nt] for i in range(0, len(titems), nt)]
    for j, ch in enumerate(chunks):
        final.append(build_mux(backend, tiles, ch, f"MUX_tomo{j + 1}"))
    for prep in ("00", "01", "10", "11"):
        meta, tq = build_mux(backend, tiles, [(prep, ("Z", "Z"))] * nt, f"MUX_ro{prep}")
        meta["role"] = "tomo_ro"
        final.append((meta, tq))
    # ancilla readout circuits
    users = {}
    for m, _ in final:
        if m.get("q_meas") is not None:
            users[m["q_meas"]] = min(users.get(m["q_meas"], 9), m["prio"])
    final += readout_circuits(users, backend)
    # priority order: Bell + Werner + tomography, then 2x2, then 2x3
    final.sort(key=lambda x: x[0]["prio"])
    n_circ = len(final)
    us = US_PER_SHOT * 1e-6
    shots = a.shots or int(a.budzet / (us * n_circ) // 100 * 100)
    parts = {}
    if shots < a.min_strzalow:
        n1 = sum(1 for m, _ in final if m["prio"] <= 1)
        n2 = n_circ - n1
        shots = a.shots or int(a.budzet / (us * max(n1, n2)) // 100 * 100)
        for m, _ in final:
            m["part"] = 1 if m["prio"] <= 1 else 2
    else:
        for m, _ in final:
            m["part"] = 1
    for m, _ in final:
        parts[m["part"]] = parts.get(m["part"], 0) + 1
    circs = [t for _, t in final]
    buf = io.BytesIO(); qpy.dump(circs, buf)
    raw = buf.getvalue()
    h = hashlib.sha256(raw + str(shots).encode()).hexdigest()
    stem = WORK / f"plan_{bname}"
    Path(str(stem) + ".qpy").write_bytes(raw)
    meta_list = []
    for i, (m, t) in enumerate(final):
        mm = {k: v for k, v in m.items() if k not in ("qc", "qc_opt")}
        mm["index"] = i
        mm["n2q"], mm["d2q"] = twoq_stats(t)
        meta_list.append(mm)
    plan = dict(created=dt.datetime.now(dt.timezone.utc).isoformat(), backend=bname, instance=a.instance,
                fake=a.fake, seed_transpiler=SEED, optimization_level=OPT_LEVEL, shots=shots, plan_hash=h,
                us_per_shot=US_PER_SHOT, budget_s=a.budzet,
                parts={str(k): dict(n_circuits=v, est_seconds=v * shots * us) for k, v in sorted(parts.items())},
                p2q=p2q, p1q=p1q, gate_2q=g2, destructive_k2=a.destrukcyjny,
                toptoffoli=None if a.bez_optymalizacji else dict(commit=toptoffoli_commit(), semantics="subroutine (no U)",
                                                                 reports=opt_rep),
                layouts_exact=lay_e, layouts_opt=lay_o, tiles=[list(t) for t in tiles], werner=wmeta,
                calibration_set=sorted({m["label"] + f" ({m['system']})" for m, _ in final if m["role"] == "kal"}),
                kal_spl=sorted({m["label"] + f" ({m['system']})" for m, _ in final if m["role"] == "kal_spl"}),
                test_set=sorted({m["label"] + f" ({m['system']})" for m, _ in final if m["role"] == "test"}),
                circuits=meta_list)
    atomic_json(str(stem) + ".json", plan)
    report_plan(plan, a)
    if svc is not None:
        try:
            u = svc.usage()
            log(f"service.usage(): {u.get('usage_remaining_seconds')} s remaining, period ends {u.get('usage_period', {}).get('end_time')}")
        except Exception as e:  # noqa: BLE001
            log(f"(usage unavailable: {e})")
    stat_error_estimate(plan)
    log(f"plan: {stem}.json / .qpy  hash {h[:16]}")
    return plan


def report_plan(plan, a):
    C = plan["circuits"]
    log(f"\n{'circuit':34} {'var':10} {'2q ex':>6} {'2q op':>6} {'d2q ex':>6} {'d2q op':>6} {'B ex':>6} {'B op':>6} {'cz':>3}")
    p2q = plan["p2q"]
    for m in C:
        if m["kind"] == "mux" or m["role"] == "ro":
            continue
        log(f"{m['name']:34} {m['variant_submitted']:10} {m['n2q_exact']:6d} {m['n2q_opt']:6d} {m['d2q_exact']:6d} "
            f"{m['d2q_opt']:6d} {m['n2q_exact'] * p2q:6.3f} {m['n2q_opt'] * p2q:6.3f} {m['part']:3d}")
    tot_e = sum(m.get("n2q_exact", 0) for m in C if m["kind"] != "mux")
    tot_o = sum(m["n2q"] for m in C if m["kind"] != "mux")
    log(f"\ntotal 2q (without mux): exact {tot_e}, submitted {tot_o} ({100 * (1 - tot_o / max(tot_e, 1)):.1f}% fewer)")
    # destructive SWAP savings vs the Hadamard-test I2 + mu2 it replaces (same states)
    d2 = [m for m in C if m["moment"] == "D2"]
    ht = {(m["system"], m["label"]): m["n2q"] for m in C if m["moment"] == "I2"}
    if d2:
        for sysn in ("22", "23"):
            dd = [m["n2q"] for m in d2 if m["system"] == sysn]
            hh = [v for (s, _), v in ht.items() if s == sysn]
            if dd and hh:
                log(f"destructive SWAP {sysn}: {np.mean(dd):.1f} 2q gates/circuit vs Hadamard-test I2 {np.mean(hh):.1f}; "
                    f"replaced {2 * len(dd) - len(hh)} HT circuits ({len(dd)} D2 instead of {2 * len(dd)} I2+mu2, {len(hh)} I2 HT as a check)")
    n = len(C)
    log(f"circuits: {n} (mux {sum(m['kind'] == 'mux' for m in C)}, readout {sum(m['role'] == 'ro' for m in C)}, "
        f"Werner SWAP {sum(m['system'] == 'W' for m in C)}), shots/circuit {plan['shots']}")
    for k, v in plan["parts"].items():
        log(f"  part {k}: {v['n_circuits']} circuits, {v['est_seconds']:.0f} s")
    log(f"total {n * plan['shots'] * plan['us_per_shot'] * 1e-6:.0f} s at {plan['us_per_shot']} us/shot (budget {plan['budget_s']:.0f} s)")
    log(f"Werner classes: {len(plan['werner']['classes'])} (nonzero: "
        f"{sum(abs(c['value']) > 1e-9 for c in plan['werner']['classes'])}), label permutations from LU: {plan['werner']['n_label_permutations']}")


def stat_error_estimate(plan, n_mc=400):
    shots = plan["shots"]
    f_k = {2: 0.864, 3: 0.818, 4: 0.743, 5: 0.6, 6: 0.5}
    recs = []
    for m in plan["circuits"]:
        if m["kind"] == "mux" or m["role"] == "ro" or not (m["system"] == "22" and (m["role"] == "kal" or m["label"] == "psi_th030")):
            continue
        z = f_k[m["k"]] * m["z_ideal"]
        recs.append(dict(system=m["system"], moment=m["moment"], label=m["label"], role=m["role"], n=shots,
                         n0=round(shots * (1 + z) / 2), q_meas=None, theory=m["z_ideal"], theta_deg=m["theta_deg"]))
    f_out, st = P.bootstrap(recs, B=n_mc, readout=False)
    s = st[("22", "psi_th030")]
    log(f"statistical error (MC, {n_mc} replicas) 2x2 theta=30: N_NG = {s['N_NG']:.3f} +- {s['N_NG_err']:.3f}, "
        f"N_fam = {s['N_fam']:.3f} +- {s['N_fam_err']:.3f}, C3 +- {s.get('C3_err', float('nan')):.3f}, "
        f"C4 +- {s.get('C4_err', float('nan')):.3f} (N_true = 0.250)")


# ============================================================================ simulate
def simulate(a):
    import werner_circuits as W
    items, wmeta = build_logical(a)
    add_ideal(items)
    log(f"[1] logical circuits: {len(items)} (D2 {sum(i['kind'] == 'D2' for i in items)}, Werner {sum(i['system'] == 'W' for i in items)})")
    bad = check_logical(items, wmeta)
    if bad:
        for b in bad:
            log("    DISAGREES:", b)
        raise SystemExit(f"ERROR: {len(bad)} circuits disagree with theory")
    log("    all agree with theory (|diff| < 1e-9); D2 = Tr rho^2 also for 2x3 (two-qubit encoding)")
    for it in items:   # D2 vs Hadamard-test I2 on the cross-check states
        if it["moment"] == "I2" and it["system"] in ("22", "23"):
            d = next(j for j in items if j["moment"] == "D2" and j["system"] == it["system"] and j["label"] == it["label"])
            if abs(d["z_ideal"] - it["z_ideal"]) > 1e-9:
                raise SystemExit(f"ERROR: D2 != I2 HT for {it['name']}")
    worst, c3, c4, n_ng = check_werner_chain(wmeta)
    log(f"[W] Werner from classes: max |mu_k(p),I_k(p) - density matrix| = {worst:.1e} on the p grid; "
        f"p=1/2: C3 = {c3:.6f}, C4 = {c4:.6f}, N(NG) = {n_ng:.6f} (expected -3/32 = -0.09375, -0.09375, 1/8)")
    if worst > 1e-9 or abs(c3 + 3 / 32) > 1e-9 or abs(c4 + 3 / 32) > 1e-9 or abs(n_ng - 0.125) > 1e-9:
        raise SystemExit("ERROR: Werner chain disagrees with theory")
    if not a.bez_optymalizacji:
        optimise_items(items, 1.92e-3, 2.7e-4)
        nfail = verify_optimised(items)
        log(f"[2] toptoffoli variant: {sum(it['variant'] == 'toptoffoli' for it in items)} agree, {nfail} disagree (fail-closed)")
    plan_json = WORK / f"plan_{a.backend}.json"
    if not plan_json.exists():
        log("[3] no plan - run --dry-run first, then --simulate checks the ISA circuits")
        return
    plan = json.load(open(plan_json))
    circs = qpy.load(open(WORK / f"plan_{a.backend}.qpy", "rb"))
    log(f"[3] plan circuits ({len(circs)}) after transpilation: exact simulation")
    nbad = 0
    tomo_ideal = {}
    for m, t in zip(plan["circuits"], circs):
        if t.name != m["name"]:
            raise SystemExit(f"ERROR: plan order {t.name} != {m['name']}")
        if m["kind"] == "mux":
            for tm, sub in zip(m["tiles"], tile_subcircuits(t, m["tiles"])):
                p = exact_probs(sub)
                ref = exact_probs(W.tomo_circuit(tm["prep"], tuple(tm["basis"])))
                if np.max(np.abs(p - ref)) > 1e-6:
                    nbad += 1
                    log(f"    DISAGREES tile {m['name']} t{tm['t']}")
                tomo_ideal[(m["name"], tm["t"])] = p
            continue
        z = value_from_probs(m["kind"], exact_probs(compact(t)))
        if abs(z - m["z_ideal"]) > 1e-6:
            nbad += 1
            log(f"    DISAGREES after transpilation: {m['name']} {z:.8f} vs {m['z_ideal']:.8f}")
    if nbad:
        raise SystemExit(f"ERROR: {nbad} transpiled circuits/tiles disagree")
    log("    all transpiled circuits and tiles agree (|diff| < 1e-6)")
    write_sym_counts(plan, tomo_ideal)


def write_sym_counts(plan, tomo_ideal, f_true=None, ro_err=(0.02, 0.05), seed=7):
    """Simulated counts in hardware format (full bitstrings): ideal and with synthetic
    depth-dependent degradation + asymmetric readout error."""
    rng = np.random.default_rng(seed)
    f_true = f_true or {2: 0.86, 3: 0.80, 4: 0.72, 5: 0.6, 6: 0.5}
    e0, e1 = ro_err
    flip = lambda bit, noisy: bit if not noisy else (bit ^ (rng.random() < (e0 if bit == 0 else e1)))
    for tag in ("ideal", "noisy"):
        noisy = tag == "noisy"
        d = WORK / "synthetic" / tag
        d.mkdir(parents=True, exist_ok=True)
        circ = []
        n = plan["shots"]
        for m in plan["circuits"]:
            if m["kind"] == "mux":
                cols = []
                for tm in m["tiles"]:
                    p = tomo_ideal[(m["name"], tm["t"])]
                    if noisy:   # depolarise 5 % and flip bits independently
                        p = 0.95 * p + 0.05 / 4
                        M1 = lambda e_0, e_1: np.array([[1 - e_0, e_1], [e_0, 1 - e_1]])
                        p = np.kron(M1(e0, e1), M1(e0, e1)) @ p    # index bit0 = clbit 2t (LSB), bit1 = clbit 2t+1
                    cols.append(rng.choice(4, size=n, p=p / p.sum()))
                cnt = {}
                for s in range(n):
                    bits = []
                    for c in reversed(range(len(cols))):
                        v = cols[c][s]
                        bits.append(f"{(v >> 1) & 1}{v & 1}")
                    key = "".join(bits)
                    cnt[key] = cnt.get(key, 0) + 1
                circ.append(dict(name=m["name"], counts=cnt))
                continue
            if m["role"] == "ro":
                p0 = (1 - e0 if m["moment"] == "ro0" else e1) if noisy else (1.0 if m["moment"] == "ro0" else 0.0)
                n0 = int(rng.binomial(n, p0))
                circ.append(dict(name=m["name"], counts={"0": n0, "1": n - n0}))
                continue
            z = m["z_ideal"] * (f_true[m["k"]] if noisy else 1.0)
            p0 = (1 + z) / 2
            if m["kind"] == "anc":
                if noisy:
                    p0 = p0 * (1 - e0) + (1 - p0) * e1
                n0 = int(rng.binomial(n, min(max(p0, 0), 1)))
                circ.append(dict(name=m["name"], counts={"0": n0, "1": n - n0}))
            else:   # D2: synthetic parity outcomes written as representative bitstrings
                nbits = len(m["meas_map"])
                n0 = int(rng.binomial(n, min(max(p0, 0), 1)))
                plus = "0" * nbits
                bl = ["0"] * nbits
                bl[0] = bl[nbits // 2] = "1"                      # clbits 0 and n set -> parity -1
                minus = "".join(reversed(bl))
                circ.append(dict(name=m["name"], counts={plus: n0, minus: n - n0}))
        atomic_json(d / f"sym_{tag}.json", dict(job_id=f"sym_{tag}", backend="simulation", plan_hash=plan["plan_hash"],
                                                created=dt.datetime.now().isoformat(), variant=tag, circuits=circ))
        log(f"    written {d}/sym_{tag}.json")


# ============================================================================ submit / fetch
def load_stan():
    return json.load(open(STAN)) if STAN.exists() else None


def counts_from_pub(pub):
    data = pub.data
    for n in [n for n in dir(data) if not n.startswith("_")]:
        v = getattr(data, n, None)
        if hasattr(v, "get_counts"):
            return v.get_counts()
    raise RuntimeError("no BitArray in pub result")


def save_result(svc, job, part, plan):
    res = job.result()
    names = [plan["circuits"][i]["name"] for i in part["indices"]]
    if len(res) != len(names):
        raise RuntimeError(f"{job.job_id()}: {len(res)} results, expected {len(names)}")
    circ = [dict(name=n, counts=counts_from_pub(p)) for n, p in zip(names, res)]
    meta = dict(job_id=job.job_id(), backend=plan["backend"], plan_hash=plan["plan_hash"], part=part["part"],
                created=str(getattr(job, "creation_date", None)), variant=part.get("variant"),
                toptoffoli=(plan.get("toptoffoli") or {}).get("commit"),
                calibration_date=part.get("calibration_date"), circuits=circ)
    try:
        meta["metrics"] = job.metrics()
        meta["usage_seconds"] = (meta["metrics"].get("usage") or {}).get("quantum_seconds")
    except Exception as e:  # noqa: BLE001
        meta["metrics_error"] = str(e)
    WYNIKI.mkdir(exist_ok=True)
    atomic_json(WYNIKI / f"{job.job_id()}.json", meta)
    log(f"  written results/{job.job_id()}.json ({len(circ)} circuits)")


def calibration_snapshot(backend, qubits):
    snap = {"taken_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    try:
        props = backend.properties()
        snap["last_update_date"] = str(props.last_update_date)
        snap["qubits"] = {q: {p.name: p.value for p in props.qubits[q]} for q in sorted(qubits)}
        snap["gates"] = [dict(gate=g.gate, qubits=g.qubits, params={p.name: p.value for p in g.parameters})
                         for g in props.gates if set(g.qubits) <= set(qubits)]
    except Exception as e:  # noqa: BLE001
        snap["properties_error"] = str(e)
    return snap


def submit(a):
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    stem = WORK / f"plan_{a.backend}"
    if not Path(str(stem) + ".json").exists():
        raise SystemExit("ERROR: no plan - run --dry-run first")
    plan = json.load(open(str(stem) + ".json"))
    raw = Path(str(stem) + ".qpy").read_bytes()
    if hashlib.sha256(raw + str(plan["shots"]).encode()).hexdigest() != plan["plan_hash"]:
        raise SystemExit("ERROR: plan .qpy does not match the hash in the .json")
    if plan.get("fake"):
        raise SystemExit("ERROR: plan made on a fake backend")
    if not a.symulacja_ok:
        raise SystemExit("ERROR: --simulation-ok required (--simulate must pass first)")
    circs = qpy.load(io.BytesIO(raw))
    stan = load_stan() or dict(plan_hash=plan["plan_hash"], backend=plan["backend"], instance=a.instance, parts=[])
    if stan["plan_hash"] != plan["plan_hash"]:
        raise SystemExit("ERROR: submission_state.json belongs to another plan - move it manually if intended")
    svc = QiskitRuntimeService(name=a.instance)
    backend = svc.backend(plan["backend"])
    tag = "pt-" + plan["plan_hash"][:10]
    sent_parts = {p["part"] for p in stan["parts"]}
    try:   # a job submitted before a crash, not in submission_state.json
        for j in svc.jobs(backend_name=plan["backend"], job_tags=[tag], limit=20):
            if j.job_id() not in {p["job_id"] for p in stan["parts"]}:
                raise SystemExit(f"ERROR: orphaned job {j.job_id()} with tag {tag} (tags={getattr(j, 'tags', None)}); "
                                 "add it to submission_state.json by hand before submitting again")
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        log(f"  (could not search the jobs by tag: {e})")
    todo_parts = sorted({m["part"] for m in plan["circuits"]} - sent_parts)
    if a.czesc:
        todo_parts = [p for p in todo_parts if p == a.czesc]
    if not todo_parts:
        log("nothing to submit (all parts in submission_state.json); use --fetch")
        return
    part_no = todo_parts[0]
    part_idx = [m["index"] for m in plan["circuits"] if m["part"] == part_no]
    usage = svc.usage()
    remaining = float(usage.get("usage_remaining_seconds", 0))
    est = len(part_idx) * plan["shots"] * plan["us_per_shot"] * 1e-6
    log(f"remaining budget: {remaining:.0f} s (period ends {usage.get('usage_period', {}).get('end_time')}); "
        f"part {part_no}: {len(part_idx)} circuits, est. {est:.0f} s")
    if est > remaining - a.margines:
        raise SystemExit(f"ERROR: part {part_no} ({est:.0f} s) does not fit the budget ({remaining:.0f} s - margin {a.margines} s); "
                         "wait for the quota to renew")
    qs = {m["q_meas"] for m in plan["circuits"] if m.get("q_meas") is not None}
    qs |= {q for lay in list(plan["layouts_opt"].values()) + list(plan["layouts_exact"].values()) for q in lay}
    qs |= {q for t in plan.get("tiles", []) for q in t}
    snap = calibration_snapshot(backend, qs)
    WYNIKI.mkdir(exist_ok=True)
    calf = WYNIKI / f"calibration_{plan['backend']}_part{part_no}.json"
    atomic_json(calf, snap)
    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = plan["shots"]
    sampler.options.max_execution_time = int(min(remaining - 5, est * 1.3 + 30))
    sampler.options.environment.job_tags = [tag, f"part{part_no}"]
    log(f"submitting part {part_no}: {len(part_idx)} circuits x {plan['shots']} shots, max_execution_time "
        f"{sampler.options.max_execution_time} s")
    job = sampler.run([(circs[i],) for i in part_idx])
    stan["parts"].append(dict(part=part_no, job_id=job.job_id(), indices=part_idx,
                              submitted_utc=dt.datetime.now(dt.timezone.utc).isoformat(), shots=plan["shots"],
                              est_seconds=est, variant="toptoffoli/exact per group (plan)",
                              toptoffoli_commit=(plan.get("toptoffoli") or {}).get("commit"),
                              calibration_file=calf.name, calibration_date=snap.get("last_update_date")))
    atomic_json(STAN, stan)          # BEFORE any waiting
    log(f"JOB ID: {job.job_id()}  (written to submission_state.json)")
    if a.czekaj > 0:
        fetch(a, wait=a.czekaj)


def fetch(a, wait=0):
    from qiskit_ibm_runtime import QiskitRuntimeService
    stan = load_stan()
    if not stan:
        raise SystemExit("ERROR: no submission_state.json")
    plan = json.load(open(WORK / f"plan_{stan['backend']}.json"))
    svc = QiskitRuntimeService(name=stan.get("instance", a.instance))
    t_end = time.time() + wait
    while True:
        pending = 0
        for p in stan["parts"]:
            if (WYNIKI / f"{p['job_id']}.json").exists():
                continue
            job = svc.job(p["job_id"])
            s = str(job.status())
            log(f"  {p['job_id']} part {p['part']}: {s}")
            if s in ("DONE", "JobStatus.DONE"):
                save_result(svc, job, p, plan)
            elif s in ("ERROR", "CANCELLED", "JobStatus.ERROR", "JobStatus.CANCELLED"):
                raise SystemExit(f"ERROR: job {p['job_id']} {s}: {getattr(job, 'error_message', lambda: '')()}")
            else:
                pending += 1
        if pending == 0 or time.time() > t_end:
            log(f"pending: {pending}")
            return pending
        time.sleep(min(30, max(1, t_end - time.time())))


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--simulate", action="store_true")
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--fetch", dest="odbierz", action="store_true")
    ap.add_argument("--workdir", default=None, help="output directory (default data/rebuilt_plans/noDD, or under $REPRO_OUTPUT)")
    ap.add_argument("--backend", default="ibm_kingston")
    ap.add_argument("--instance", default="us-east-open")
    ap.add_argument("--fake", default=None, help="e.g. FakeFez: offline dry-run on a fake backend")
    ap.add_argument("--shots", type=int, default=0, help="0 = largest multiple of 100 within --budget")
    ap.add_argument("--budget", dest="budzet", type=float, default=500.0, help="target QPU seconds (per part if split)")
    ap.add_argument("--min-shots", dest="min_strzalow", type=int, default=4000, help="below this, split into part 1 (Werner+2x2) and part 2 (2x3)")
    ap.add_argument("--margin", dest="margines", type=float, default=20.0, help="seconds kept free when submitting")
    ap.add_argument("--part", dest="czesc", type=int, default=0, help="submit only this part")
    ap.add_argument("--tiles", dest="kafelki", type=int, default=24, help="max tiles for multiplexed tomography")
    ap.add_argument("--no-optimisation", dest="bez_optymalizacji", action="store_true", help="skip the toptoffoli pass")
    ap.add_argument("--no-destructive", dest="destrukcyjny", action="store_false",
                    help="Hadamard-test I2 and mu2 instead of the destructive SWAP test")
    ap.add_argument("--no-second-representative", dest="werner_druga_reprezentacja", action="store_false",
                    help="one representative per Werner class only")
    ap.add_argument("--simulation-ok", dest="symulacja_ok", action="store_true", help="confirm --simulate passed (required by --submit)")
    ap.add_argument("--wait", dest="czekaj", type=float, default=0, help="seconds to poll after --submit/--fetch")
    ap.add_argument("--with-m2ss", dest="z_m2ss", action="store_true", help="also measure the four-copy M2_SS circuit")
    a = ap.parse_args()
    global WORK, STAN, WYNIKI
    WORK = Path(a.workdir) if a.workdir else _out("rebuilt_plans", "noDD", is_dir=True)
    WORK.mkdir(parents=True, exist_ok=True)
    STAN, WYNIKI = WORK / "submission_state.json", WORK / "results"
    if a.z_m2ss:
        for v in MOMENTS.values():
            v.append("M2SS")
    if a.simulate:
        simulate(a)
    elif a.submit:
        submit(a)
    elif a.odbierz:
        fetch(a, wait=a.czekaj)
    else:
        make_plan(a)


if __name__ == "__main__":
    main()
