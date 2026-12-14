#!/usr/bin/env python
"""A/B test of dynamical decoupling (DD) on ibm_kingston (job davona84oijs73e7ufdg).

Arm A = the transpiled ISA circuits of the run without DD (job davcatil7guc73celmfg,
        data/hardware/davcatil7guc73celmfg/transpiled_circuits_plan_ibm_kingston.qpy), bit for bit.
Arm B = the same ISA circuits with staggered XY4 DD inserted by add_dd() (qiskit ALAPScheduleAnalysis + PadDelay, then
        XY4 blocks in idle windows >= 256 ns, Kingston target durations), so the runtime options of both arms are identical
        (no runtime DD, no twirling) and both arms run in ONE job, interleaved pairwise (AB / BA alternating).
add_dd() and check_pair() are also used for the main run with DD (build_plan_DD.py).

Modes (run from the repository root; nothing here contacts IBM Quantum unless stated):
  --dry-run --offline   rebuild the plan from the deposited inputs (plan and circuits of the run without DD, backend
              target snapshot data/hardware/davona84oijs73e7ufdg/backend_target_snapshot_20261002_am.pkl), run all
              structural/logical/timing checks, shot allocation, QPU-time estimate and the Monte Carlo estimate of
              the sigma of the key comparison; writes data/processed/dd_ab_test/plan_rebuild/ and compares the
              canonical plan hash with the submitted plan (identical hash = the submitted circuits are reproduced).
              Without --offline it reads service.usage() of an IBM Quantum account (read only).
  --simulate  on the submitted plan: (1) ideal simulation of every arm-B circuit vs its arm-A twin (delays and DD
              removed by the simulator, distributions must agree to 1e-9); (2) noisy simulation with a Kingston-timed
              diagonal noise model (quasi-static detuning + static ZZ), arm A ALAP-scheduled vs arm B;
              (3) synthetic counts for analyse_dd_ab_test.py --synthetic. Writes data/processed/dd_ab_test/synthetic/.
  --submit --simulation-ok   (IBM Quantum account needed; documentation only) one SamplerV2 job; refuses if
              remaining < estimate + 15 s; the submission state is written right after run(); never resubmits.
  --fetch     (IBM Quantum account needed) fetch the counts of the submitted job.
"""
from __future__ import annotations

import argparse
import collections
import copy
import datetime as dt
import hashlib
import io
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/
from repo_paths import data, inp, out  # noqa: E402

from qiskit import QuantumCircuit, qpy  # noqa: E402
from qiskit.circuit import Parameter  # noqa: E402
from qiskit.circuit.library import XGate, YGate  # noqa: E402
from qiskit.converters import circuit_to_dag  # noqa: E402
from qiskit.transpiler import PassManager  # noqa: E402
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay  # noqa: E402

BACKEND = "ibm_kingston"
INSTANCE = "us-east-open"
US_PER_SHOT = 293.0
MARGIN_PLAN_S = 20.0          # plan target: total <= remaining - 20 s
MARGIN_SUBMIT_S = 15.0        # submit refuses if remaining < estimate + 15 s
SEED_ORDER = 20261002
SRC_JOB = "davcatil7guc73celmfg"                    # run without DD: source of arm A
JOB = "davona84oijs73e7ufdg"                        # the A/B test job
SRC_PLAN = data("hardware", SRC_JOB, "plan_ibm_kingston.json")
SRC_QPY = data("hardware", SRC_JOB, "transpiled_circuits_plan_ibm_kingston.qpy")
SRC_COUNTS = data("hardware", SRC_JOB, f"counts_{SRC_JOB}.json")
TARGET_PKL = data("hardware", JOB, "backend_target_snapshot_20261002_am.pkl")
TARGET_META = data("hardware", JOB, "backend_target_snapshot_20261002_am.meta.json")
PLAN_JSON = data("hardware", JOB, "plan_dd_ab.json")                 # submitted plan (data of record, read only)
PLAN_QPY = data("hardware", JOB, "transpiled_circuits_plan_dd_ab.qpy")
REBUILD = ("processed", "dd_ab_test", "plan_rebuild")                # output of --dry-run
SYN = ("processed", "dd_ab_test", "synthetic")                       # output of --simulate
STATE = ("processed", "dd_ab_test", "submission_state.json")         # written by --submit

# ---------------------------------------------------------------------------- selection (priority: mu3, mu4 transfer)
THETAS = [0, 15, 30, 45, 60, 90]
M23 = ["D2", "I3", "mu3", "I4", "mu4", "mu5"]          # mu6 dropped (degradation factor f ~ 0.05)
# products with different populated levels (A; qutrit): |0,1>, |1,2>, |+,0>, |0,(0+1)/sqrt2>; |0,0> = psi_th000 (family prep)
PRODUCTS_23 = ["kal_0_1", "kal_1_2", "kal_p_0", "kal_0_p01"]
CTRL_OLD = "kalspl_th075"        # control of the run without DD, c|0,2>+s|1,0>: prep CX(A->b0) needs routing SWAPs
CTRL_NEW = "kalspl01_th075"      # added control c|0,1>+s|1,0> (LU-equivalent to psi(75)): ry(A), CX(A->b1), X(b1);
                                 # same CX pair as the family -> same layout, routing and 2q count (verified in build)
SELECTION = ([("23", f"psi_th{t:03d}", M23) for t in THETAS]
             + [("23", CTRL_NEW, M23)]
             + [("23", CTRL_OLD, ["mu3", "mu4"])]
             + [("23", lab, ["mu3", "mu4"]) for lab in PRODUCTS_23])
RO_SHOTS = 1000                  # ancilla readout |0>, |1> per ancilla qubit
ROD_SHOTS = 2000                 # data-qubit readout of the destructive-SWAP qubits: all |0>, all |1>
# relative shot weights (identical in both arms); base shots n = largest multiple of 100 within the budget
W_KEY, W_SIDE, W_CTRL_NEW, W_CTRL_OLD = 1.0, 0.5, 3.0, 1.5


def weight(system, label, moment):
    if moment in ("mu3", "mu4"):
        return {CTRL_NEW: W_CTRL_NEW, CTRL_OLD: W_CTRL_OLD}.get(label, W_KEY)
    return W_SIDE


# ---------------------------------------------------------------------------- DD sequence
# Staggered XY4 (X Y X Y, Y = RZ(pi/2) X RZ(-pi/2): virtual-Z frame change, zero extra duration).
# Heavy-hex coupling graph is bipartite: colour 0 uses the standard XY4 spacing, colour 1 the shifted one, so on
# simultaneously idle neighbours the toggling-frame product s_a(t) s_b(t) averages to zero (ZZ crosstalk refocused).
SPACING = {0: [1 / 8, 1 / 4, 1 / 4, 1 / 4, 1 / 8], 1: [0.0, 1 / 4, 1 / 4, 1 / 4, 1 / 4]}
DD_NAME = "XY4 staggered (bipartite colouring)"
TAU_MIN_DT = 64               # DD only in idle windows >= 256 ns (4 pulses of 32 ns + >= 128 ns free)


def log(*a):
    print(*a, flush=True)


def atomic_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def canon_hash(circs, shots):
    """Canonical plan hash: instruction lists (name, qubits, clbits, params, delay durations), measured map and
    layouts as int lists, + shots. qpy bytes are NOT deterministic across runs (layout register names), so the
    hash is taken over this canonical form; the .qpy file's own sha256 is stored separately."""
    h = hashlib.sha256()
    for c in circs:
        h.update(c.name.encode())
        for ins in c.data:
            op = ins.operation
            h.update(repr((op.name, [c.find_bit(q).index for q in ins.qubits], [c.find_bit(x).index for x in ins.clbits],
                           [round(float(p), 12) for p in op.params] if op.name != "delay" else [int(op.duration), op.unit])).encode())
        lay = c.layout
        if lay is not None:
            h.update(repr((list(lay.initial_index_layout()), list(lay.final_index_layout()))).encode())
    h.update(json.dumps(list(shots)).encode())
    return h.hexdigest()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ============================================================================ source plan (read only)
def load_source():
    plan = json.load(open(SRC_PLAN))
    raw = SRC_QPY.read_bytes()
    if hashlib.sha256(raw + str(plan["shots"]).encode()).hexdigest() != plan["plan_hash"]:
        raise SystemExit("ERROR: the source .qpy does not match the hash in the source plan .json")
    circs = qpy.load(io.BytesIO(raw))
    if len(circs) != len(plan["circuits"]):
        raise SystemExit("ERROR: number of circuits in the source plan")
    return plan, circs


def target_paths(a=None):
    """Backend target snapshot: the deposited one, or a fresh one written by --refresh-target and selected by --target."""
    if a is not None and getattr(a, "target", None):
        p = Path(a.target)
        return p, Path(str(p).replace(".pkl", ".meta.json"))
    return TARGET_PKL, TARGET_META


def load_target(a=None):
    pkl, _ = target_paths(a)
    if not pkl.exists():
        raise SystemExit(f"ERROR: no backend target snapshot {pkl}")
    return pickle.load(open(pkl, "rb"))


def refresh_target():
    """Fetch a fresh Kingston target (IBM Quantum account needed; read only on the IBM side)."""
    from qiskit_ibm_runtime import QiskitRuntimeService
    svc = QiskitRuntimeService(name=INSTANCE)
    b = svc.backend(BACKEND)
    p = out(*REBUILD, "backend_target_snapshot.pkl")
    pickle.dump(b.target, open(p, "wb"))
    props = b.properties()
    atomic_json(Path(str(p).replace(".pkl", ".meta.json")), dict(taken_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                                                                 last_update_date=str(props.last_update_date)))
    log(f"target refreshed (calibration {props.last_update_date}): {p}; use it with --target {p}")


# ============================================================================ DD insertion
def active_qubits(qc):
    return sorted({qc.find_bit(q).index for ins in qc.data if ins.operation.name not in ("barrier", "delay")
                   for q in ins.qubits})


def bipartite_colours(target):
    adj = collections.defaultdict(set)
    for qs in target["cz"]:
        a, b = qs
        adj[a].add(b); adj[b].add(a)
    col = {}
    for s in range(target.num_qubits):
        if s in col:
            continue
        col[s] = 0
        st = [s]
        while st:
            u = st.pop()
            for v in adj[u]:
                if v not in col:
                    col[v] = 1 - col[u]; st.append(v)
                elif col[v] == col[u]:
                    raise SystemExit(f"ERROR: the coupling graph is not bipartite ({u},{v})")
    return col


def durations(target):
    d = target.durations()
    d.update([("y", None, target["x"][(0,)].duration, "s")])
    return d


def dd_sequence():
    return [XGate(), YGate(), XGate(), YGate()]


def add_dd(qcA, target, colours):
    """Arm B from arm A.
    1. qiskit ALAPScheduleAnalysis + PadDelay with the Kingston target durations: the ALAP timeline made explicit.
    2. Every delay of an ACTIVE qubit that lies strictly between two of its instructions (not the leading idle on |0>,
       not the trailing idle after its last instruction) and lasts >= TAU_MIN_DT is replaced by XY4 with the spacing of
       the qubit's colour; Y = RZ(-pi/2) X RZ(pi/2) (virtual Z, zero duration), so the block lasts exactly as long as
       the delay it replaces and no original instruction moves (checked in check_pair).
    Why not qiskit PadDynamicalDecoupling directly: it fills every window >= 128 ns, packing XY4 back to back and
    emitting 1-dt delays (Kingston min_length = 2 dt -> invalid ISA), and has no minimum-window option.
    Delays on qubits the circuit does not use are dropped; the layout is copied from A."""
    act = active_qubits(qcA)
    aset = set(act)
    dur = durations(target)
    pm = PassManager([ALAPScheduleAnalysis(dur), PadDelay(durations=dur)])
    S = pm.run(qcA)
    xd = int(round(target["x"][(act[0],)].duration / target.dt))
    for q in act:
        if int(round(target["x"][(q,)].duration / target.dt)) != xd:
            raise SystemExit("ERROR: different X durations on the qubits")
    # position of first / last non-delay instruction per qubit
    first, last = {}, {}
    for j, ins in enumerate(S.data):
        if ins.operation.name in ("delay", "barrier"):
            continue
        for qb in ins.qubits:
            q = S.find_bit(qb).index
            first.setdefault(q, j); last[q] = j
    B = QuantumCircuit(*qcA.qregs, *qcA.cregs, name=qcA.name, global_phase=S.global_phase)
    for j, ins in enumerate(S.data):
        qi = [S.find_bit(x).index for x in ins.qubits]
        ci = [S.find_bit(c).index for c in ins.clbits]
        if ins.operation.name == "delay":
            q = qi[0]
            if q not in aset:
                continue
            tau = int(ins.operation.duration)
            if ins.operation.unit != "dt":
                raise SystemExit("ERROR: delay not in units of dt")
            if first[q] < j < last[q] and tau >= TAU_MIN_DT:
                free = tau - 4 * xd
                sp = SPACING[colours[q]]
                d = [int(math.floor(f * free)) for f in sp]
                d[2] += free - sum(d)
                for k in range(5):
                    if 0 < d[k] < target.timing_constraints().min_length:
                        raise SystemExit("ERROR: delay in an XY4 block shorter than min_length")
                    if d[k]:
                        B.delay(d[k], q, unit="dt")
                    if k < 4:
                        if k % 2 == 0:
                            B.x(q)
                        else:
                            B.rz(-math.pi / 2, q); B.x(q); B.rz(math.pi / 2, q)
                continue
            if tau < target.timing_constraints().min_length:
                # natural 1-dt ALAP gap (exists implicitly in arm A too); an explicit delay(1) is not valid ISA
                # (min_length = 2); dropped -> at most a 1-dt (4 ns) shift absorbed at the next 2q gate
                continue
        B.append(ins.operation, qi, ci)
    B._layout = copy.deepcopy(qcA.layout)
    return B


# ============================================================================ checks
def schedule_times(qc, target):
    """(name, qubits, start dt) for every instruction, ALAP with target durations."""
    dag = circuit_to_dag(qc)
    pa = ALAPScheduleAnalysis(durations(target))
    pa.run(dag)
    st = pa.property_set["node_start_time"]
    out = []
    for node, t in st.items():
        nm = node.op.name
        if nm in ("delay", "barrier"):
            continue
        out.append((nm, tuple(dag.find_bit(q).index for q in node.qargs), int(t),
                    tuple(round(float(p), 12) for p in getattr(node.op, "params", []) if not hasattr(p, "parameters"))))
    return out


def measured_map(qc):
    return {qc.find_bit(i.clbits[0]).index: qc.find_bit(i.qubits[0]).index for i in qc.data if i.operation.name == "measure"}


def twoq_sequence(qc):
    return [(i.operation.name, tuple(qc.find_bit(q).index for q in i.qubits)) for i in qc.data if len(i.qubits) == 2]


def per_qubit_program(qc, drop_dd=False):
    """Per physical qubit: ordered list of non-delay instructions (name, qubits, params). Topological order of
    independent instructions in qc.data is irrelevant; per-qubit order is what defines the circuit."""
    out = collections.defaultdict(list)
    for i in qc.data:
        if i.operation.name in ("delay", "barrier"):
            continue
        qs = tuple(qc.find_bit(q).index for q in i.qubits)
        key = (i.operation.name, qs, tuple(round(float(p), 12) for p in i.operation.params))
        for q in qs:
            out[q].append(key)
    return out


def check_pair(A, B, target):
    """Structure, layout, timing, ISA. Raises on any failure; returns statistics."""
    if measured_map(A) != measured_map(B):
        raise AssertionError(f"{A.name}: measurement map differs")
    pa_, pb_ = per_qubit_program(A), per_qubit_program(B)
    for q in pa_:
        twoA = [k for k in pa_[q] if len(k[1]) == 2 or k[0] == "measure"]
        twoB = [k for k in pb_[q] if len(k[1]) == 2 or k[0] == "measure"]
        if twoA != twoB:
            raise AssertionError(f"{A.name}: order of 2q gates / measurements on qubit {q} differs")
        # B's program on q = A's program with complete XY4 blocks inserted between instructions
        blk = [("x", (q,), ()), ("rz", (q,), (round(-math.pi / 2, 12),)), ("x", (q,), ()), ("rz", (q,), (round(math.pi / 2, 12),))]
        blk = blk[:1] + blk[1:] + blk[:1] + blk[1:]
        seqB, j, k = pb_[q], 0, 0
        while k < len(seqB):
            if seqB[k:k + 8] == blk and pa_[q][j:j + 8] != blk:
                k += 8
            elif j < len(pa_[q]) and seqB[k] == pa_[q][j]:
                j += 1; k += 1
            else:
                raise AssertionError(f"{A.name}: on qubit {q} the B instruction {seqB[k]} is neither from A nor an XY4 block")
        if j != len(pa_[q]):
            raise AssertionError(f"{A.name}: on qubit {q} B loses instructions of A")
    if set(active_qubits(B)) != set(active_qubits(A)):
        raise AssertionError(f"{A.name}: different active qubits")
    la, lb = A.layout, B.layout
    if (la is None) != (lb is None) or (la is not None and (
            list(la.initial_index_layout()) != list(lb.initial_index_layout())
            or list(la.final_index_layout()) != list(lb.final_index_layout()))):
        raise AssertionError(f"{A.name}: layout changed")
    # every original instruction keeps its ALAP start time; B only ADDS x / rz
    ta = collections.Counter(schedule_times(A, target))
    tb = collections.Counter(schedule_times(B, target))
    miss = ta - tb
    if miss:
        raise AssertionError(f"{A.name}: {sum(miss.values())} instructions of A shifted in time in B, e.g. {list(miss)[:3]}")
    extra = tb - ta
    names = collections.Counter()
    for k, v in extra.items():
        names[k[0]] += v
    if set(names) - {"x", "rz"}:
        raise AssertionError(f"{A.name}: B adds {dict(names)}")
    if names["x"] % 4 or names["rz"] != names["x"]:
        raise AssertionError(f"{A.name}: incomplete XY4 sequences ({dict(names)})")
    # ISA: every instruction supported on its qubits; delays integer dt >= min_length, multiple of granularity
    tc = target.timing_constraints()
    for ins in B.data:
        nm = ins.operation.name
        qi = tuple(B.find_bit(q).index for q in ins.qubits)
        if nm == "barrier":
            continue
        if nm == "delay":
            d = ins.operation.duration
            if ins.operation.unit != "dt" or int(d) != d or d < tc.min_length or d % tc.granularity:
                raise AssertionError(f"{A.name}: invalid delay {d} {ins.operation.unit}")
            continue
        if not target.instruction_supported(nm, qi):
            raise AssertionError(f"{A.name}: {nm} on {qi} not in the target")
    return dict(n_dd_blocks=names["x"] // 4, n_x_added=names["x"])


def _busy(qc, target):
    """Per qubit: sorted (start, end, name) of every non-delay instruction, ALAP with target durations."""
    dag = circuit_to_dag(qc)
    pa = ALAPScheduleAnalysis(durations(target)); pa.run(dag)
    d = durations(target)
    busy = collections.defaultdict(list)
    for node, t in pa.property_set["node_start_time"].items():
        if node.op.name in ("barrier", "delay"):
            continue
        qs = [dag.find_bit(q).index for q in node.qargs]
        du = d.get(node.op, qs) if node.op.name != "measure" else d.get("measure", qs)
        for q in qs:
            busy[q].append((int(t), int(t + du), node.op.name))
    for q in busy:
        busy[q].sort()
    return busy


def idle_coverage(A, B, target):
    """Idle gaps of arm A on active qubits (after the qubit's first instruction); a gap counts as decoupled when arm B
    places >= 1 XY4 block inside it. Returns (total idle dt, idle dt left without DD in B)."""
    ba, bb = _busy(A, target), _busy(B, target)
    tot = left = 0
    for q, iv in ba.items():
        orig = collections.Counter(iv)
        xs = sorted(t0 for (t0, t1, nm), c in (collections.Counter(bb.get(q, [])) - orig).items() if nm == "x" for _ in range(c))
        for (a0, a1, _), (b0, b1, _) in zip(iv, iv[1:]):
            g = b0 - a1
            if g <= 0:
                continue
            tot += g
            if not any(a1 <= x < b0 for x in xs):
                left += g
    return tot, left


def circuit_duration(qc, target):
    dag = circuit_to_dag(qc)
    pa = ALAPScheduleAnalysis(durations(target)); pa.run(dag)
    st = pa.property_set["node_start_time"]
    d = durations(target)
    end = 0
    for node, t in st.items():
        if node.op.name in ("barrier",):
            continue
        q0 = [dag.find_bit(q).index for q in node.qargs]
        dd = node.op.duration if node.op.name == "delay" else d.get(node.op, q0)
        end = max(end, int(t + dd))
    return end


# ============================================================================ plan
def new_control(splan, target):
    """ISA circuits of CTRL_NEW, transpiled exactly like the plan of the run without DD (opt. 3, seed 20261001, initial
    layout of the family group) but on the target snapshot. Must reproduce the family's routing: same 2q count, final
    layout and measured map as psi_th045 of the same moment, else stop."""
    import build_plan_noDD as Z                        # circuit builders
    from qiskit import transpile
    th = math.radians(75)

    def prep(qc, q):
        qc.ry(th, q[0]); qc.cx(q[0], q[2]); qc.x(q[2])
    st = dict(system="23", label=CTRL_NEW, role="kal_spl", theta_deg=75, prep=prep)
    rho = Z.one_copy_rho(st)
    c2, s2 = math.cos(th / 2) ** 2, math.sin(th / 2) ** 2
    if abs(rho[1, 1] - c2) > 1e-12 or abs(rho[3, 3] - s2) > 1e-12:
        raise SystemExit("ERROR: the added control is not c|0,1>+s|1,0>")
    import moments_estimators as P
    rp = P.moments_of(rho, 2, 3)
    if abs(rp["N"] - math.sin(th) / 2) > 1e-12:
        raise SystemExit("ERROR: negativity of the added control")
    fam = {m["name"]: m for m in splan["circuits"]}
    out = []
    for mom in M23:
        if mom == "D2":
            qc = Z.destructive_circuit(st); g = "23_D2_k2"
        else:
            meas, _ = Z.measurement_part("23", mom)
            qc = Z.full_circuit(st, mom, meas); g = f"23_anc_k{Z.k_of(mom)}"
        lay = splan["layouts_exact"][g]
        tq = transpile(qc, target=target, optimization_level=Z.OPT_LEVEL, seed_transpiler=Z.SEED, initial_layout=lay)
        tq.name = f"23_{mom}_{CTRL_NEW}"
        ref = fam[f"23_{mom}_psi_th045"]
        n2q, d2q = Z.twoq_stats(tq)
        mm = Z.measured_map(tq)
        if n2q != ref["n2q"] or list(tq.layout.final_index_layout()) != ref["final_index_layout"] \
                or mm != {int(k): v for k, v in ref["meas_map"].items()}:
            raise SystemExit(f"ERROR: {tq.name} has a different routing than the family ({n2q} vs {ref['n2q']} 2q gates)")
        if mom == "D2":
            zi = 1.0
        else:
            zi = float(rp[mom])
        z_ex = Z.value_from_probs("D2" if mom == "D2" else "anc", Z.exact_probs(Z.compact(tq)))
        if abs(z_ex - zi) > 1e-9:
            raise SystemExit(f"ERROR: {tq.name}: ISA simulation {z_ex} != theory {zi}")
        out.append((dict(name=tq.name, system="23", moment=mom, k=2 if mom == "D2" else int(mom[-1]),
                         kind="D2" if mom == "D2" else "anc", label=CTRL_NEW, role="kal_spl", theta_deg=75,
                         truth=dict(N=math.sin(th) / 2), z_ideal=zi, q_meas=mm[0] if mom != "D2" else None,
                         n2q=n2q, d2q=d2q, index=None, meas_map=mm, layout=lay,
                         final_index_layout=list(tq.layout.final_index_layout()), origin="added control (dd_ab_test.py)"), tq))
    return out


def data_readout(qubits_by_clbit, nq):
    """Two ISA circuits on the destructive-SWAP data qubits: all |0>, all |1>; clbit c reads the same physical
    qubit as clbit c of every D2 circuit (per-qubit assignment matrices for the parity correction)."""
    out = []
    for b in (0, 1):
        qc = QuantumCircuit(nq, len(qubits_by_clbit), name=f"roD_all{b}")
        if b:
            for q in qubits_by_clbit:
                qc.x(q)
        for c, q in enumerate(qubits_by_clbit):
            qc.measure(q, c)
        out.append((dict(name=qc.name, system="roD", moment=f"roD{b}", k=0, kind="roD", label="data", role="roD",
                         theta_deg=None, theory=None, z_ideal=None, q_meas=None, index=None,
                         meas_map={c: q for c, q in enumerate(qubits_by_clbit)}), qc))
    return out


def build(a):
    splan, scircs = load_source()
    target = load_target(a)
    colours = bipartite_colours(target)
    by_name = {m["name"]: m for m in splan["circuits"]}
    pairs = []
    srcA = {}
    newc = {m["name"]: (m, q) for m, q in new_control(splan, target)}
    for system, label, moms in SELECTION:
        for mom in moms:
            nm = f"{system}_{mom}_{label}"
            if nm in newc:
                pairs.append(newc[nm][0]); srcA[nm] = newc[nm][1]
                continue
            if nm not in by_name:
                raise SystemExit(f"ERROR: {nm} missing in the source plan")
            pairs.append(by_name[nm]); srcA[nm] = scircs[by_name[nm]["index"]]
    ro_q = sorted({m["q_meas"] for m in pairs if m.get("q_meas") is not None})
    ro = []
    for q in ro_q:
        for b in (0, 1):
            nm = f"ro_ro{b}_q{q}"
            if nm not in by_name:
                raise SystemExit(f"ERROR: {nm} missing")
            ro.append((by_name[nm], scircs[by_name[nm]["index"]]))
    d2maps = {json.dumps(sorted((int(k), v) for k, v in m["meas_map"].items())) for m in pairs if m["kind"] == "D2"}
    if len(d2maps) != 1:
        raise SystemExit(f"ERROR: the D2 circuits read different qubits: {d2maps}")
    d2q = [q for _, q in json.loads(d2maps.pop())]
    ro += data_readout(d2q, target.num_qubits)
    # build arm B + checks
    items = []
    t0 = time.time()
    for m in pairs:
        A = srcA[m["name"]]
        if A.name != m["name"]:
            raise SystemExit(f"ERROR: circuit name {A.name} != {m['name']}")
        B = add_dd(A, target, colours)
        st = check_pair(A, B, target)
        ia, ib = idle_coverage(A, B, target)
        items.append((m, A, B, dict(st, idle_A_dt=ia, idle_B_dt=ib, dur_dt=circuit_duration(A, target))))
    log(f"arm B built and checked structurally: {len(items)} pairs ({time.time() - t0:.1f} s)")
    # shots
    wsum = 2 * sum(weight(m["system"], m["label"], m["moment"]) for m in pairs)
    remaining = a.remaining
    budget = remaining - MARGIN_PLAN_S if a.budget is None else a.budget
    us = US_PER_SHOT * 1e-6
    ro_tot = sum(ROD_SHOTS if m["kind"] == "roD" else RO_SHOTS for m, _ in ro)
    base = int(((budget / us) - ro_tot) / wsum // 100 * 100) if a.shots == 0 else a.shots
    if base < 1000:
        raise SystemExit(f"ERROR: too few shots ({base}) within the budget of {budget:.0f} s")
    def shots_of(m):
        return int(round(base * weight(m["system"], m["label"], m["moment"]) / 100.0) * 100)
    # interleaved order: deterministic shuffle of pairs, alternating AB / BA; readout circuits spread evenly
    rng = np.random.default_rng(SEED_ORDER)
    perm = rng.permutation(len(items))
    seq = []
    for j, p in enumerate(perm):
        m, A, B, st = items[p]
        arms = ("A", "B") if j % 2 == 0 else ("B", "A")
        for arm in arms:
            seq.append(("pair", m, A if arm == "A" else B, arm, st))
    step = max(1, len(seq) // (len(ro) + 1))
    final = []
    ro_iter = iter(ro)
    for j, s in enumerate(seq):
        if j and j % step == 0:
            r = next(ro_iter, None)
            if r is not None:
                final.append(("ro", r[0], r[1], "R", {}))
        final.append(s)
    for r in ro_iter:
        final.append(("ro", r[0], r[1], "R", {}))
    circs, meta = [], []
    for i, (kind, m, qc, arm, st) in enumerate(final):
        q = qc.copy()
        q.name = f"{m['name']}__{arm}" if kind == "pair" else f"{m['name']}__R"
        circs.append(q)
        n = (ROD_SHOTS if m["kind"] == "roD" else RO_SHOTS) if kind == "ro" else shots_of(m)
        meta.append(dict(index=i, name=q.name, src_name=m["name"], src_index=m["index"], arm=arm, system=m["system"],
                         moment=m["moment"], k=m["k"], kind=m["kind"], label=m["label"], role=m["role"],
                         theta_deg=m.get("theta_deg"), truth=m.get("truth"), z_ideal=m.get("z_ideal"),
                         theory=m.get("z_ideal", m.get("theory")), q_meas=m.get("q_meas"), shots=n,
                         meas_map={str(k): v for k, v in (m.get("meas_map") or {}).items()}, origin=m.get("origin", "plan without DD"),
                         n2q=m.get("n2q"), d2q=m.get("d2q"), **({} if kind == "ro" else st)))
    shots = [x["shots"] for x in meta]
    buf = io.BytesIO(); qpy.dump(circs, buf); raw = buf.getvalue()
    h = canon_hash(circs, shots)
    if canon_hash(qpy.load(io.BytesIO(raw)), shots) != h:
        raise SystemExit("ERROR: the qpy file does not reproduce the circuits (canonical hash)")
    est = sum(shots) * us
    out_json, out_qpy = out(*REBUILD, "plan_dd_ab.json"), out(*REBUILD, "transpiled_circuits_plan_dd_ab.qpy")
    out_qpy.write_bytes(raw)
    _, tmeta = target_paths(a)
    tg = {f"{g}": {str(q): target[g][(q,)].duration for q in sorted({qq for x in circs for qq in active_qubits(x)})}
          for g in ("x", "sx", "measure")}
    tg["cz"] = {f"{a_}-{b_}": target["cz"][(a_, b_)].duration for x in circs for (nm, (a_, b_)) in set(twoq_sequence(x))}
    plan = dict(created=dt.datetime.now(dt.timezone.utc).isoformat(), backend=BACKEND, instance=INSTANCE,
                plan_hash=h, qpy_sha256=hashlib.sha256(raw).hexdigest(), us_per_shot=US_PER_SHOT, est_seconds=est, n_circuits=len(circs), shots_total=sum(shots),
                base_shots=base, weights=dict(key=W_KEY, side=W_SIDE, ctrl_new=W_CTRL_NEW, ctrl_old=W_CTRL_OLD),
                ro_shots=RO_SHOTS, rod_shots=ROD_SHOTS, rod_qubits=d2q,
                remaining_at_plan_s=remaining, budget_s=budget, margin_plan_s=MARGIN_PLAN_S, margin_submit_s=MARGIN_SUBMIT_S,
                source=dict(plan=f"data/hardware/{SRC_JOB}/plan_ibm_kingston.json", plan_hash=splan["plan_hash"],
                            qpy_sha256=sha_file(SRC_QPY), job=SRC_JOB),
                target_snapshot=json.load(open(tmeta)),
                target_sha256=sha_file(target_paths(a)[0]), target_durations_used=tg,
                dd=dict(sequence=DD_NAME, spacing=SPACING, y_as="RZ(-pi/2) X RZ(pi/2)", tau_min_dt=TAU_MIN_DT,
                        windows="between two instructions of the qubit (no leading |0>, no trailing idle)",
                        pulse_alignment=target.pulse_alignment, scheduling="ALAP (qiskit ALAPScheduleAnalysis)",
                        colours={str(q): colours[q] for q in sorted({qq for x in circs for qq in active_qubits(x)})}),
                runtime_options=dict(dynamical_decoupling=False, twirling_gates=False, twirling_measure=False),
                selection=[dict(system=s_, label=l_, moments=ms) for s_, l_, ms in SELECTION], products_23=PRODUCTS_23,
                ctrl_new=CTRL_NEW, ctrl_old=CTRL_OLD,
                circuits=meta)
    atomic_json(out_json, plan)
    sub = json.load(open(PLAN_JSON))
    log(f"canonical plan hash {h[:16]}: {'IDENTICAL to' if h == sub['plan_hash'] else 'DIFFERENT from'} the submitted plan "
        f"({sub['plan_hash'][:16]}); qpy sha256 {plan['qpy_sha256'][:16]} (qpy bytes are not deterministic)")
    plan["_written"] = str(out_json)
    return plan


def report(plan):
    C = plan["circuits"]
    log(f"\n{'circuit (pair)':26} {'n2q':>4} {'time us':>8} {'idle A us':>9} {'idle B us':>9} {'XY4':>5} {'shots':>7}")
    dtq = 4e-9 * 1e6
    seen = set()
    for m in C:
        if m["arm"] != "A":
            continue
        log(f"{m['src_name']:26} {m['n2q']:4d} {m['dur_dt'] * dtq:8.2f} {m['idle_A_dt'] * dtq:9.1f} {m['idle_B_dt'] * dtq:9.1f} "
            f"{m['n_dd_blocks']:5d} {m['shots']:7d}")
    ia = sum(m["idle_A_dt"] for m in C if m["arm"] == "A"); ib = sum(m["idle_B_dt"] for m in C if m["arm"] == "A")
    log(f"\ntotal idle time of the active qubits (after their first gate): A {ia * dtq:.0f} us, left without DD in B "
        f"{ib * dtq:.0f} us; time filled with XY4 sequences (including pulses) {100 * (1 - ib / ia):.1f} %")
    nA = sum(m["arm"] == "A" for m in C); nB = sum(m["arm"] == "B" for m in C); nR = sum(m["arm"] == "R" for m in C)
    log(f"circuits: {len(C)} (A {nA}, B {nB}, readout {nR}); shots {plan['shots_total']} (base {plan['base_shots']}); "
        f"estimate {plan['est_seconds']:.1f} s at {plan['us_per_shot']} us/shot; remaining (at planning) "
        f"{plan['remaining_at_plan_s']:.0f} s, budget {plan['budget_s']:.0f} s")
    log(f"plan written: {plan.get('_written')}  hash {plan['plan_hash'][:16]}")


# ============================================================================ expected precision (Monte Carlo from the run without DD)
def old_z():
    """Raw <Z> (readout NOT corrected) of every circuit of the run without DD: generator of the synthetic counts."""
    import moments_estimators as P
    plan = json.load(open(SRC_PLAN))
    by_name = {c["name"]: c for c in plan["circuits"]}
    res = json.load(open(SRC_COUNTS))
    if res.get("plan_hash") != plan["plan_hash"]:
        raise SystemExit("ERROR: counts of the run without DD belong to a different plan")
    z = {}
    for c in res["circuits"]:
        meta = by_name[c["name"]]
        if meta.get("kind") == "mux":
            continue
        cnt = c["counts"]
        n0 = P.d2_parity_n0(cnt) if meta.get("kind") == "D2" else cnt.get("0", 0)
        z[c["name"]] = float(2 * n0 / sum(cnt.values()) - 1)
    return z, None


def expected_z(plan):
    """Raw <Z> expected per source circuit: value of the run without DD where measured; for CTRL_NEW (not measured
    there) the theory times the family-mean raw ratio of the same moment (i.e. 'control transfers perfectly')."""
    z0, _ = old_z()
    fam = {}
    for m in plan["circuits"]:
        if m["arm"] == "A" and m["role"] == "test" and m["src_name"] in z0:
            fam.setdefault(m["moment"], []).append(z0[m["src_name"]] / m["theory"])
    out = dict(z0)
    for m in plan["circuits"]:
        if m["src_name"] not in out and m["arm"] in ("A", "B"):
            out[m["src_name"]] = float(np.mean(fam[m["moment"]]) * m["theory"])
    return out


def precision_mc(plan, n_mc=2000, seed=5):
    """Sigma of the transfer gaps and of their A-B difference, with arm A = arm B = raw <Z> of the run without DD (no
    effect). Gaps are the statistics fixed in advance in analyse_dd_ab_test.py (same code: gaps())."""
    import analyse_dd_ab_test as AN
    z0 = expected_z(plan)
    rng = np.random.default_rng(seed)
    C = [m for m in plan["circuits"] if m["arm"] in ("A", "B")]
    zt = np.array([z0[m["src_name"]] for m in C])
    n = np.array([m["shots"] for m in C])
    p = (1 + zt) / 2
    rows = []
    for _ in range(n_mc):
        zz = 2 * rng.binomial(n, p) / n - 1
        rows.append(AN.gaps(C, zz))
    keys = rows[0].keys()
    out = {k: float(np.std([r[k] for r in rows])) for k in keys}
    point = AN.gaps(C, zt)
    return out, point


def precision_report(plan):
    sd, pt = precision_mc(plan)
    log("\nExpected precision (Monte Carlo, 2000 replicas, both arms = raw <Z> of the run without DD, no DD effect):")
    for k in sorted(sd):
        if k.startswith(("D_", "DS_")):
            log(f"  {k:34} sigma {sd[k]:.4f}   MDE(3 sigma, power 80 %) {3.84 * sd[k]:.3f}")
    for k in sorted(sd):
        if k.startswith(("G_A", "S_A")):
            log(f"  {k:34} without DD: {pt[k]:+.3f} +- {sd[k]:.3f}")
    plan_extra = dict(sigma=sd, point_noDD=pt)
    atomic_json(out(*REBUILD, "precision_dry_run.json"), plan_extra)
    ref = json.load(open(data("hardware", JOB, "precision_dry_run.json")))
    dmax = max(abs(ref["sigma"][k] - sd[k]) for k in sd)
    log(f"max |sigma - sigma(submitted plan)| = {dmax:.2e}")
    return sd, pt


# ============================================================================ simulation
def compact_body(qc):
    """Logical content on the active qubits: no delays/barriers; returns (circuit, clbit order -> compact qubit)."""
    act = active_qubits(qc)
    mp = {q: i for i, q in enumerate(act)}
    body = QuantumCircuit(len(act))
    mq = {}
    for ins in qc.data:
        nm = ins.operation.name
        if nm in ("barrier", "delay"):
            continue
        if nm == "measure":
            mq[qc.find_bit(ins.clbits[0]).index] = mp[qc.find_bit(ins.qubits[0]).index]
            continue
        body.append(ins.operation, [mp[qc.find_bit(q).index] for q in ins.qubits])
    return body, [mq[c] for c in sorted(mq)]


def exact_probs(qc):
    from qiskit_aer import AerSimulator
    from qiskit import transpile
    body, order = compact_body(qc)
    body.save_probabilities(order)
    sim = AerSimulator(method="statevector")
    return np.asarray(sim.run(transpile(body, sim, optimization_level=0)).result().data()["probabilities"])


def z_from_probs(kind, p):
    if kind == "anc":
        return float(p[0] - p[1])
    nb = int(round(math.log2(len(p))))
    s = 0.0
    for i in range(len(p)):
        sg = 1
        for j in range(nb // 2):
            if (i >> j) & 1 and (i >> (nb // 2 + j)) & 1:
                sg = -sg
        s += sg * p[i]
    return s


def noisy_circuit(qc, target, coupled, scheduled_with_delays):
    """Diagonal noise model on the Kingston timeline (ALAP, target durations):
       H = sum_q pi delta_q Z_q  +  sum_<ab> 2 pi zeta |11><11|_ab   (frame calibrated with neighbours in |0>),
    delta_q quasi-static (one Gaussian draw per realisation, Parameter), zeta static on coupled ACTIVE pairs.
    Gates instantaneous at their midpoint; diagonal noise is flushed (lazily, exact because everything diagonal
    commutes) only before a non-diagonal gate. Returns (parametrised compact circuit, delta params, kind)."""
    dag = circuit_to_dag(qc)
    pa = ALAPScheduleAnalysis(durations(target)); pa.run(dag)
    st = pa.property_set["node_start_time"]
    d = durations(target)
    act = active_qubits(qc)
    mp = {q: i for i, q in enumerate(act)}
    pars = {q: Parameter(f"d{q}") for q in act}
    zeta = Parameter("zeta")
    pairs = [(a, b) for a, b in coupled if a in mp and b in mp]
    ev = []
    for node, t in st.items():
        nm = node.op.name
        if nm in ("delay", "barrier"):
            continue
        qs = [dag.find_bit(q).index for q in node.qargs]
        du = d.get(node.op, qs) if nm != "measure" else d.get("measure", qs)
        ev.append((t + du / 2.0, node, qs))
    ev.sort(key=lambda e: e[0])
    out = QuantumCircuit(len(act))
    lastq = {q: 0.0 for q in act}
    lastp = {p: 0.0 for p in pairs}
    dt_s = target.dt
    mq = {}
    for tm, node, qs in ev:
        nm = node.op.name
        if nm == "measure":
            mq[dag.find_bit(node.cargs[0]).index] = mp[qs[0]]
            continue
        diag = nm in ("rz", "cz")
        if not diag:
            for q in qs:
                Dt = (tm - lastq[q]) * dt_s
                if Dt > 0:
                    out.rz(pars[q] * (2 * math.pi * Dt), mp[q])
                lastq[q] = tm
                for p in pairs:
                    if q in p:
                        Dp = (tm - lastp[p]) * dt_s
                        if Dp > 0:
                            out.cp(zeta * (-2 * math.pi * Dp), mp[p[0]], mp[p[1]])
                        lastp[p] = tm
        out.append(node.op, [mp[q] for q in qs])
    order = [mq[c] for c in sorted(mq)]
    out.save_probabilities(order)
    return out, pars, zeta


def alap_with_delays(qc, target):
    pm = PassManager([ALAPScheduleAnalysis(durations(target)), PadDelay(durations=durations(target))])
    return pm.run(qc)


def run_noisy(qc, target, coupled, sigma_hz, zeta_hz, R, seed):
    """Average outcome distribution over R quasi-static realisations. Parameters are bound by NAME with
    assign_parameters (Aer parameter_binds silently ignored the cp(zeta) expressions in a first version: ZZ had no
    effect even at 500 kHz; caught by the dose test zz_dose_test())."""
    from qiskit_aer import AerSimulator
    from qiskit import transpile
    circ, pars, zeta = noisy_circuit(qc, target, coupled, True)
    rng = np.random.default_rng(seed)
    draws = {f"d{q}": rng.normal(0, sigma_hz, R) for q in sorted(pars)}
    sim = AerSimulator(method="statevector")
    batch = []
    for r in range(R):
        val = {}
        for p in circ.parameters:
            if p.name == "zeta":
                val[p] = zeta_hz
            elif p.name in draws:
                val[p] = float(draws[p.name][r])
            else:
                raise SystemExit(f"ERROR: unknown parameter {p.name}")
        batch.append(circ.assign_parameters(val))
    res = sim.run(transpile(batch, sim, optimization_level=0)).result()
    ps = [np.asarray(res.data(i)["probabilities"]) for i in range(R)]
    return np.mean(ps, axis=0), float(np.std([p[0] for p in ps]) / math.sqrt(R))


def zz_dose_test(qc, target, coupled):
    """Guard against a silently ignored noise term: ZZ = 200 kHz and detuning = 50 kHz must each change <Z>."""
    base, _ = run_noisy(qc, target, coupled, 0.0, 0.0, 1, 1)
    zz, _ = run_noisy(qc, target, coupled, 0.0, 2e5, 1, 1)
    de, _ = run_noisy(qc, target, coupled, 5e4, 0.0, 4, 1)
    if abs(zz[0] - base[0]) < 1e-3 or abs(de[0] - base[0]) < 1e-3:
        raise SystemExit(f"ERROR: the noise model has no effect (ZZ {zz[0] - base[0]:.2e}, detuning {de[0] - base[0]:.2e})")
    return float(zz[0] - base[0]), float(de[0] - base[0])


NOISE_SCEN = {"detuning_10kHz": (10e3, 0.0), "zz_5kHz": (0.0, 5e3), "both": (10e3, 5e3)}


def simulate(a):
    plan, circs, _ = load_plan_checked()
    target = load_target(a)
    C = plan["circuits"]
    by = {(m["src_name"], m["arm"]): i for i, m in enumerate(C)}
    simf = out(*SYN, "simulation.json")
    res = dict(ideal={}, noisy={}, created=dt.datetime.now(dt.timezone.utc).isoformat(), plan_hash=plan["plan_hash"])
    prev = {}
    if simf.exists():                                          # resume noisy part (checkpoint per circuit)
        old = json.load(open(simf))
        if old.get("plan_hash") == plan["plan_hash"]:
            prev = old.get("noisy", {})
    # (1) ideal: B vs A and vs theory
    bad = []
    t0 = time.time()
    for m in C:
        if m["arm"] != "A":
            continue
        iA, iB = by[(m["src_name"], "A")], by[(m["src_name"], "B")]
        pA, pB = exact_probs(circs[iA]), exact_probs(circs[iB])
        dmax = float(np.max(np.abs(pA - pB)))
        zA = z_from_probs(m["kind"], pA)
        dth = abs(zA - m["theory"])
        res["ideal"][m["src_name"]] = dict(max_abs_dp=dmax, z=zA, theory=m["theory"], d_theory=dth)
        if dmax > 1e-9 or dth > 1e-6:
            bad.append((m["src_name"], dmax, dth))
    for m in C:
        if m["arm"] == "R":
            p = exact_probs(circs[m["index"]])
            if m["kind"] == "roD":
                want = 0 if m["moment"] == "roD0" else len(p) - 1
                if abs(p[want] - 1) > 1e-9:
                    bad.append((m["name"], "roD"))
            elif abs(z_from_probs("anc", p) - m["theory"]) > 1e-9:
                bad.append((m["name"], "ro"))
    log(f"(1) ideal simulation: {sum(1 for m in C if m['arm'] == 'A')} A/B pairs, max |dp| = "
        f"{max(v['max_abs_dp'] for v in res['ideal'].values()):.1e}, max |z_A - theory| = "
        f"{max(v['d_theory'] for v in res['ideal'].values()):.1e}, mismatches {len(bad)} ({time.time() - t0:.0f} s)")
    if bad:
        atomic_json(simf, res)
        raise SystemExit(f"ERROR: ideal simulation disagrees: {bad[:5]}")
    # (2) noisy: Kingston timeline, diagonal noise; arm A executed ALAP (assumption), arm B as built
    coupled = sorted({tuple(sorted(q)) for q in target["cz"]})
    sel = [m for m in C if m["arm"] == "A" and m["system"] == "23" and m["moment"] in ("mu3", "mu4")]
    sel.sort(key=lambda m: (m["moment"], m["label"]))
    m0 = sel[0]
    res["dose_test"] = zz_dose_test(alap_with_delays(circs[by[(m0["src_name"], "A")]], target), target, coupled)
    log(f"dose test of the noise model ({m0['src_name']}): d p0 ZZ 200 kHz {res['dose_test'][0]:+.3f}, detuning 50 kHz {res['dose_test'][1]:+.3f}")
    if a.quick:
        sel = [m for m in sel if m["label"] in ("psi_th045", "kal_0_1", "kalspl_th075")]
    for scen, (sg, zt) in NOISE_SCEN.items():
        if a.scenario and scen != a.scenario:
            continue
        po = prev.get(scen, {})
        rat = dict(po.get("ratios", {})) if (po.get("R") == a.R and po.get("sigma_hz") == sg and po.get("zeta_hz") == zt) else {}
        t0 = time.time()
        for m in sel:
            if m["src_name"] in rat:
                continue
            r = {}
            for arm in ("A", "B"):
                qc = circs[by[(m["src_name"], arm)]]
                if arm == "A":
                    qc = alap_with_delays(qc, target)
                p, se = run_noisy(qc, target, coupled, sg, zt, a.R, seed=7)
                z = z_from_probs(m["kind"], p)
                r[arm] = dict(z=z, ratio=z / m["theory"], se=se / abs(m["theory"]) * 2)
            rat[m["src_name"]] = r
            log(f"  [{scen}] {m['src_name']:24} A {r['A']['ratio']:.3f}  B {r['B']['ratio']:.3f}  (+-{r['A']['se']:.3f})")
            res["noisy"][scen] = dict(sigma_hz=sg, zeta_hz=zt, R=a.R, ratios=rat, seconds=time.time() - t0)
            atomic_json(simf, res)                     # checkpoint per circuit
        res["noisy"][scen] = dict(sigma_hz=sg, zeta_hz=zt, R=a.R, ratios=rat, seconds=time.time() - t0)
        for k, o in prev.items():
            res["noisy"].setdefault(k, o)
        atomic_json(simf, res)
    # summary of the transfer gap in the noisy model (unweighted means of the ratios)
    for scen, o in res["noisy"].items():
        for mom in ("mu3", "mu4"):
            for arm in ("A", "B"):
                fam = [v[arm]["ratio"] for k, v in o["ratios"].items() if k.startswith(f"23_{mom}_psi")]
                prod = [v[arm]["ratio"] for k, v in o["ratios"].items() if k.startswith(f"23_{mom}_kal_")]
                ctl = [v[arm]["ratio"] for k, v in o["ratios"].items() if k == f"23_{mom}_kalspl_th075"]
                if fam and prod:
                    o.setdefault("gaps", {})[f"{mom}_{arm}"] = dict(fam=float(np.mean(fam)), prod=float(np.mean(prod)),
                                                                     ctrl=float(np.mean(ctl)) if ctl else None,
                                                                     G_prod=float(np.mean(prod) - np.mean(fam)),
                                                                     G_ctrl=float(np.mean(ctl) - np.mean(fam)) if ctl else None)
        log(f"[{scen}] gaps (unweighted means): " + "; ".join(
            f"{k}: fam {v['fam']:.3f} prod {v['prod']:.3f} G_prod {v['G_prod']:+.3f}" +
            (f" G_ctrl {v['G_ctrl']:+.3f}" if v["G_ctrl"] is not None else "") for k, v in o.get("gaps", {}).items()))
    atomic_json(simf, res)
    # (3) synthetic counts for analyse_dd_ab_test.py --synthetic (A: raw <Z> without DD; B: planted effect, see write_synthetic)
    write_synthetic(plan)
    log(f"simulation OK -> {simf.name}, counts_null.json, counts_effect.json (in {simf.parent.name}/)")


def write_synthetic(plan, seed=11):
    """Two synthetic data sets with the plan's shots: 'null' (B = A = raw <Z> of the run without DD) and 'effect' (B: every
    2x3 family/control circuit's raw/ideal ratio moved halfway towards the product ratio of the same moment, i.e. a
    planted DD effect that halves the transfer gap; products and readout unchanged). analyse_dd_ab_test.py --synthetic
    must find no effect in 'null' and recover the planted one in 'effect'."""
    z0 = expected_z(plan)
    rng = np.random.default_rng(seed)
    C = plan["circuits"]
    prod_ratio = {}
    for m in C:
        if m["arm"] == "A" and m["label"] in PRODUCTS_23:
            prod_ratio.setdefault(m["moment"], []).append(z0[m["src_name"]] / m["theory"])
    prod_ratio = {k: float(np.mean(v)) for k, v in prod_ratio.items()}
    truth_shift = {}
    for case in ("null", "effect"):
        circ = []
        for m in C:
            if m["kind"] == "roD":                      # per-qubit readout errors P(1|0) = 1 %, P(0|1) = 2 %
                nb = len(m["meas_map"]); n = m["shots"]
                flip = 0.01 if m["moment"] == "roD0" else 0.02
                bits = (rng.random((n, nb)) < flip).astype(int)
                if m["moment"] == "roD1":
                    bits = 1 - bits
                keys = ["".join(str(b) for b in row[::-1]) for row in bits]
                circ.append(dict(name=m["name"], counts=dict(collections.Counter(keys))))
                continue
            z = z0[m["src_name"]]
            if case == "effect" and m["arm"] == "B" and m["system"] == "23" and m["role"] in ("test", "kal_spl") \
                    and m["moment"] in prod_ratio:
                r = z / m["theory"]
                z = m["theory"] * (r + 0.5 * (prod_ratio[m["moment"]] - r))
                truth_shift[m["src_name"]] = z / m["theory"] - r
            n = m["shots"]
            if m["kind"] == "D2":
                nb = 2 * {"22": 2, "23": 3}[m["system"]]
                n0 = rng.binomial(n, (1 + z) / 2)
                # parity of "11..1" on 2n bits = (-1)^n ; choose an explicit pattern with parity -1: bits 0 and n set
                neg = ["0"] * nb; neg[-1 - 0] = "1"; neg[-1 - nb // 2] = "1"
                counts = {"0" * nb: int(n0), "".join(neg): int(n - n0)}
            else:
                n0 = rng.binomial(n, (1 + z) / 2)
                counts = {"0": int(n0), "1": int(n - n0)}
            circ.append(dict(name=m["name"], counts=counts))
        atomic_json(out(*SYN, f"counts_{case}.json"), dict(job_id=f"SYNTHETIC_{case}", backend="synthetic", plan_hash=plan["plan_hash"],
                                                           circuits=circ, synthetic=True, planted_ratio_shift=truth_shift))
    # readout circuits use the values of the run without DD: ro_ro0 -> P(0|0), ro_ro1 -> P(0|1)


# ============================================================================ submit / fetch
def load_plan_checked():
    """The submitted plan (data of record) with its qpy file, both hashes checked."""
    plan = json.load(open(PLAN_JSON))
    raw = PLAN_QPY.read_bytes()
    shots = [m["shots"] for m in plan["circuits"]]
    if hashlib.sha256(raw).hexdigest() != plan["qpy_sha256"]:
        raise SystemExit("ERROR: the plan's qpy file changed (sha256)")
    circs = qpy.load(io.BytesIO(raw))
    if canon_hash(circs, shots) != plan["plan_hash"]:
        raise SystemExit("ERROR: the plan's qpy file does not match the canonical hash in the .json")
    return plan, circs, shots


def submit(a):
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    plan, circs, shots = load_plan_checked()
    if not a.simulation_ok:
        raise SystemExit("ERROR: --simulation-ok required (--simulate must pass first)")
    sj = inp(*SYN, "simulation.json")
    if not sj.exists() or json.load(open(sj)).get("plan_hash") != plan["plan_hash"]:
        raise SystemExit("ERROR: no simulation.json for this plan")
    state = out(*STATE)
    if state.exists():
        st = json.load(open(state))
        raise SystemExit(f"ERROR: {state} exists (job {st.get('job_id')}); not submitting again. Use --fetch")
    svc = QiskitRuntimeService(name=INSTANCE)
    backend = svc.backend(plan["backend"])
    tag = "ddab-" + plan["plan_hash"][:10]
    try:
        old = list(svc.jobs(backend_name=plan["backend"], job_tags=[tag], limit=10))
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"ERROR: cannot check jobs by tag ({e}); not submitting")
    if old:
        raise SystemExit(f"ERROR: a job with tag {tag} exists: {[j.job_id() for j in old]}; record it in the state file by hand")
    # DD timing is only valid for the durations it was built with
    t = backend.target
    diff = []
    for g in ("x", "sx", "measure"):
        for q, v in plan["target_durations_used"][g].items():
            if abs(t[g][(int(q),)].duration - v) > 1e-12:
                diff.append((g, q, v, t[g][(int(q),)].duration))
    for k, v in plan["target_durations_used"]["cz"].items():
        a_, b_ = map(int, k.split("-"))
        if abs(t["cz"][(a_, b_)].duration - v) > 1e-12:
            diff.append(("cz", k, v, t["cz"][(a_, b_)].duration))
    if diff or t.dt != 4e-9 or t.pulse_alignment != plan["dd"]["pulse_alignment"]:
        raise SystemExit(f"ERROR: gate durations in the target changed since the plan ({diff[:5]}); build a new plan (--refresh-target)")
    usage = svc.usage()
    remaining = float(usage.get("usage_remaining_seconds", 0))
    est = plan["est_seconds"]
    log(f"remaining budget: {remaining:.0f} s; estimate {est:.1f} s ({plan['n_circuits']} circuits, {plan['shots_total']} shots)")
    if remaining < est + MARGIN_SUBMIT_S:
        raise SystemExit(f"ERROR: remaining {remaining:.0f} s < estimate {est:.1f} + {MARGIN_SUBMIT_S:.0f} s; not submitting")
    sampler = SamplerV2(mode=backend)
    o = sampler.options
    o.default_shots = int(plan["base_shots"])
    o.dynamical_decoupling.enable = False
    o.twirling.enable_gates = False
    o.twirling.enable_measure = False
    o.max_execution_time = int(min(remaining - 5, max(est * 1.25, est + 10)))
    o.environment.job_tags = [tag, "dd-ab", "paper-I"]
    pubs = [(c, None, int(n)) for c, n in zip(circs, shots)]
    log(f"submitting: {len(pubs)} PUBs, max_execution_time {o.max_execution_time} s, tags {o.environment.job_tags}")
    job = sampler.run(pubs)
    state_d = dict(job_id=job.job_id(), plan_hash=plan["plan_hash"], backend=plan["backend"], instance=INSTANCE,
                submitted_utc=dt.datetime.now(dt.timezone.utc).isoformat(), est_seconds=est, remaining_before_s=remaining,
                max_execution_time=o.max_execution_time, tags=o.environment.job_tags)
    atomic_json(state, state_d)                     # immediately, before any waiting
    log(f"JOB ID: {job.job_id()} (written to {state})")
    if a.wait > 0:
        fetch(a, wait=a.wait)


def counts_from_pub(pub):
    data = pub.data
    for n in [n for n in dir(data) if not n.startswith("_")]:
        v = getattr(data, n, None)
        if hasattr(v, "get_counts"):
            return v.get_counts()
    raise RuntimeError("no BitArray in the result")


def fetch(a, wait=0):
    from qiskit_ibm_runtime import QiskitRuntimeService
    state = inp(*STATE)
    if not state.exists():
        raise SystemExit("ERROR: no submission state file")
    state_d = json.load(open(state))
    plan, _, shots = load_plan_checked()
    if state_d["plan_hash"] != plan["plan_hash"]:
        raise SystemExit("ERROR: the submission state belongs to a different plan")
    of = out("processed", "dd_ab_test", f"counts_{state_d['job_id']}.json")
    if of.exists():
        log(f"already fetched: {of}")
        return 0
    svc = QiskitRuntimeService(name=state_d.get("instance", INSTANCE))
    t_end = time.time() + wait
    while True:
        job = svc.job(state_d["job_id"])
        s = str(job.status())
        log(f"  {state_d['job_id']}: {s}")
        if s.endswith("DONE"):
            res = job.result()
            if len(res) != len(plan["circuits"]):
                raise SystemExit(f"ERROR: {len(res)} results, expected {len(plan['circuits'])}")
            circ = []
            for m, p, n in zip(plan["circuits"], res, shots):
                c = counts_from_pub(p)
                if sum(c.values()) != n:
                    raise SystemExit(f"ERROR: {m['name']}: {sum(c.values())} shots != {n}")
                circ.append(dict(name=m["name"], counts=c))
            meta = dict(job_id=state_d["job_id"], backend=plan["backend"], plan_hash=plan["plan_hash"],
                        created=str(getattr(job, "creation_date", None)), circuits=circ)
            try:
                meta["metrics"] = job.metrics()
                meta["usage_seconds"] = (meta["metrics"].get("usage") or {}).get("quantum_seconds")
            except Exception as e:  # noqa: BLE001
                meta["metrics_error"] = str(e)
            atomic_json(of, meta)
            log(f"written {of} ({len(circ)} circuits), QPU {meta.get('usage_seconds')} s")
            return 0
        if s.endswith("ERROR") or s.endswith("CANCELLED"):
            raise SystemExit(f"ERROR: job {s}: {getattr(job, 'error_message', lambda: '')()}")
        if time.time() > t_end:
            return 1
        time.sleep(min(30, max(1, t_end - time.time())))


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--simulate", action="store_true")
    g.add_argument("--submit", action="store_true")
    g.add_argument("--fetch", action="store_true")
    ap.add_argument("--offline", action="store_true", help="dry-run without service.usage(); uses --remaining")
    ap.add_argument("--remaining", type=float, default=125.0, help="remaining QPU s if --offline (125 s at submission)")
    ap.add_argument("--budget", type=float, default=None, help="override target QPU s (default remaining - 20)")
    ap.add_argument("--shots", type=int, default=0, help="override base shots")
    ap.add_argument("--target", default=None, help="backend target snapshot .pkl (default: the deposited snapshot)")
    ap.add_argument("--refresh-target", action="store_true", help="fetch a fresh Kingston target snapshot (IBM account)")
    ap.add_argument("--simulation-ok", action="store_true")
    ap.add_argument("--wait", type=float, default=0, help="seconds to wait for the job after --submit / in --fetch")
    ap.add_argument("-R", dest="R", type=int, default=48, help="noise realisations per circuit in --simulate (deposited run: 32)")
    ap.add_argument("--quick", action="store_true", help="noisy simulation on 3 states only")
    ap.add_argument("--scenario", default=None, choices=list(NOISE_SCEN))
    a = ap.parse_args()
    if a.simulate:
        simulate(a)
    elif a.submit:
        submit(a)
    elif a.fetch:
        sys.exit(fetch(a, wait=a.wait))
    else:
        if a.refresh_target:
            refresh_target()
            return
        if not a.offline:
            from qiskit_ibm_runtime import QiskitRuntimeService
            u = QiskitRuntimeService(name=INSTANCE).usage()
            a.remaining = float(u["usage_remaining_seconds"])
            log(f"service.usage(): remaining {a.remaining:.0f} s (period {u.get('usage_period')})")
        plan = build(a)
        report(plan)
        precision_report(plan)


if __name__ == "__main__":
    main()
