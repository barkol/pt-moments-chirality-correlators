#!/usr/bin/env python
"""Hardware plan with staggered XY4 dynamical decoupling (DD) of the job davrueql7guc73cfdvu0 (ibm_kingston).

Core   = the SAME logical circuit set as the plan of the run without DD (data/hardware/davcatil7guc73celmfg/plan_ibm_kingston.json,
         hash 4d7ca6b8...): 2x2 / 2x3 psi(theta), Bell, products, kalspl_th075, destructive SWAP k = 2, Werner classes +
         calibrations, multiplexed tomography, ancilla readout; 7500 shots per circuit.
           ibm_kingston: the ISA circuits of the run without DD bit for bit (no re-transpilation), so the runs without and
                         with DD differ only by DD.
           other backend: transpiled by the unchanged pipeline build_plan_noDD.make_plan (seed 20261001, opt. 3, one fixed
                         layout per (system, kind, k) chosen on psi_th045, final_index_layout readout, toptoffoli
                         fail-closed step, tiles/readout chosen on that target); prepared, not used in the paper.
Extras = 2x3 products |0,0>, |1,0> (all 7 moment circuits); new control kalspl01_th075 = c|0,1> + s|1,0> (same CX pair
         as the family; must reproduce the family's routing, 2q count and measured map, else stop); ancilla readout for
         any new ancilla qubit; data-qubit readout (all |0>, all |1>) for every distinct destructive-SWAP measured map.
         Extras are transpiled with the core layouts, seed, optimisation level and toptoffoli choice of their group.
Plan variants: noDD = core + extras without DD (reference, dry-run only; written as plan_noDD.json);
DD = noDD with staggered XY4 inserted exactly as in dd_ab_test.py (add_dd, check_pair): ALAP timeline from the target
snapshot, XY4 in every idle window >= 256 ns between two instructions of an active qubit, bipartite colouring, delays
integer dt >= min_length. DD is the submitted plan (data/hardware/davrueql7guc73cfdvu0/plan_DD.json; its metadata
use the equivalent internal variant labels of the submission).

Modes (all write only below --workdir, default data/rebuilt_plans/DD/<backend> or $REPRO_OUTPUT/rebuilt_plans/DD/<backend>):
  --dry-run --offline   build noDD and DD offline from the archived target snapshot (ibm_kingston), all checks, 2q/depth
              table vs the run without DD, QPU seconds at 293 and 270 us/shot (without --offline: read-only
              service.usage() on --instance, needs an IBM Quantum account)
  --simulate  exact ideal simulation of every noDD and DD circuit: = theory, and DD = noDD distribution (1e-9);
              checkpointed per circuit in <workdir>/synthetic/sym_<V>.json (resumes)
  --submit --simulation-ok [--variant DD]  needs an IBM Quantum account; refuses unless remaining >= 1.15*estimate + 20 s
  --fetch     fetch results -> <workdir>/results_<V>/<job_id>.json
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import collections  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))                # code/

import build_plan_noDD as Z  # noqa: E402
import dd_ab_test as DD  # noqa: E402
import moments_estimators as P  # noqa: E402
from repo_paths import data, out as _out  # noqa: E402
from qiskit import QuantumCircuit, qpy, transpile  # noqa: E402
from qiskit.providers import BackendV2, Options  # noqa: E402

# toptoffoli at the commit used for the plan without DD (vendored in code/vendor/toptoffoli)
TOPT_COMMIT = "93ef8a43345e6bfc7ab59c7d9146d373e28039fc"
Z.TOPT = HERE.parent / "vendor" / "toptoffoli"
Z.toptoffoli_commit = lambda: TOPT_COMMIT

HW_NODD = data("hardware", "davcatil7guc73celmfg")
HW_DD = data("hardware", "davrueql7guc73cfdvu0")
SRC_PLAN = HW_NODD / "plan_ibm_kingston.json"
SRC_QPY = HW_NODD / "transpiled_circuits_plan_ibm_kingston.qpy"
SRC_HASH = "4d7ca6b81d5e8ba4"
ARCHIVED_TARGET = {"ibm_kingston": HW_DD / "backend_target_snapshot_20261002.pkl"}   # target used for the DD plan
DEFAULT_INSTANCE = {"ibm_aachen": None, "ibm_kingston": None}                         # IBM Quantum instance: --instance
READ_INSTANCE = dict(DEFAULT_INSTANCE)
SHOTS = 7500
US_PER_SHOT = 293.0                    # planning value (as for the run without DD)
US_MEASURED = 270.0                    # measured on ibm_kingston in the run without DD
MARGIN_REL, MARGIN_ABS = 0.15, 20.0    # required remaining = 1.15 * estimate + 20 s
SAFE_MAX_S = 1200.0                    # split into parts if one job would need more (max_execution_time)
MAX_PUBS = 300                         # backend configuration max_experiments
NATIVE = {"rz", "sx", "x", "cz", "measure", "delay", "barrier"}
M23_ALL = ["D2", "I3", "mu3", "I4", "mu4", "mu5", "mu6"]
EXTRA_PRODUCTS = [("kal_0_0", ()), ("kal_1_0", (("x", 0),))]       # (A, qutrit): |0,0>, |1,0>; q[0] = A
CTRL_NEW = "kalspl01_th075"


def log(*a):
    print(*a, flush=True)


def atomic_json(path, obj):
    path = Path(path)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def need_seconds(est):
    return MARGIN_REL * est + est + MARGIN_ABS


class Paths:
    def __init__(self, backend, workdir=None):
        self.d = Path(workdir) if workdir else _out("rebuilt_plans", "DD", backend, is_dir=True)
        self.backend = backend
        arch = ARCHIVED_TARGET.get(backend)
        self.target = arch if arch is not None and arch.exists() else self.d / f"target_{backend}.pkl"
        self.target_meta = Path(str(self.target)[:-len(".pkl")] + ".meta.json")
        self.rdzen = self.d / "core"
        self.sym = self.d / "synthetic"

    def plan(self, v):
        return self.d / f"plan_{v}.json"

    def qpy(self, v):
        return self.d / f"plan_{v}.qpy"

    def stan(self, v):
        return self.d / f"submission_state_{v}.json"

    def wyniki(self, v):
        return self.d / f"results_{v}"


class SnapBackend(BackendV2):
    """Frozen target snapshot as a backend object (transpilation and timing use exactly the pickled target)."""

    def __init__(self, target, name):
        super().__init__(name=name)
        self._t = target

    @property
    def target(self):
        return self._t

    @property
    def max_circuits(self):
        return None

    @classmethod
    def _default_options(cls):
        return Options()

    def run(self, *a, **k):
        raise RuntimeError("SnapBackend does not execute circuits")


# ============================================================================ service (read only except --submit)
def service(instance, required):
    from qiskit_ibm_runtime import QiskitRuntimeService
    try:
        return QiskitRuntimeService(name=instance)
    except Exception as e:  # noqa: BLE001
        msg = (f"instance/account '{instance}' unavailable ({type(e).__name__}: {e}). Save an account with "
               f"QiskitRuntimeService.save_account(channel='ibm_quantum_platform', token=<API key>, instance=<CRN>, "
               f"name='{instance}')")
        if required:
            raise SystemExit("ERROR: " + msg)
        log("WARNING: " + msg)
        return None


def usage_of(svc):
    if svc is None:
        return None
    u = svc.usage()
    return dict(consumed=float(u.get("usage_consumed_seconds", float("nan"))),
                limit=u.get("usage_limit_seconds"), remaining=float(u.get("usage_remaining_seconds", 0.0)),
                raw={k: v for k, v in u.items() if k != "instance_id"})


def snapshot_target(p, force):
    p.d.mkdir(parents=True, exist_ok=True)
    if p.target.exists() and not force:
        return pickle.load(open(p.target, "rb"))
    p.target = p.d / f"target_{p.backend}.pkl"
    p.target_meta = p.d / f"target_{p.backend}.meta.json"
    svc = service(READ_INSTANCE[p.backend], required=True)
    b = svc.backend(p.backend)
    t = b.target
    props = b.properties()
    pickle.dump(t, open(p.target, "wb"))
    atomic_json(p.target_meta, dict(taken_utc=dt.datetime.now(dt.timezone.utc).isoformat(), backend=p.backend,
                                    read_instance=READ_INSTANCE[p.backend], last_update_date=str(props.last_update_date)))
    log(f"target {p.backend}: new snapshot (calibration {props.last_update_date})")
    return t


def target_medians(t):
    cz = [v.error for v in t["cz"].values() if v is not None and v.error is not None and v.error < 0.5]
    sx = [v.error for v in t["sx"].values() if v is not None and v.error is not None and v.error < 0.5]
    ro = [v.error for v in t["measure"].values() if v is not None and v.error is not None and v.error < 0.5]
    return dict(cz_error_median=float(np.median(cz)), sx_error_median=float(np.median(sx)),
                readout_error_median=float(np.median(ro)), n_cz=len(cz))


# ============================================================================ core
def _point_z(p, target):
    Z.WORK = p.rdzen                                     # opt_cache, core plan files -> <workdir>/core
    Z.STAN = p.rdzen / "_unused_submission_state.json"
    Z.WYNIKI = p.rdzen / "_unused_results"
    Z.get_backend = lambda name, instance, fake: (SnapBackend(target, p.backend), None)


def core_plan(p, target, rebuild=False):
    """(plan dict, ISA circuits). ibm_kingston: plan of the run without DD verbatim. Other backend: build_plan_noDD.make_plan on the snapshot."""
    _point_z(p, target)
    if p.backend == "ibm_kingston":
        plan = json.load(open(SRC_PLAN))
        raw = SRC_QPY.read_bytes()
        if hashlib.sha256(raw + str(plan["shots"]).encode()).hexdigest() != plan["plan_hash"] \
                or not plan["plan_hash"].startswith(SRC_HASH):
            raise SystemExit("ERROR: plan without DD (ibm_kingston) does not match its hash")
        return plan, qpy.load(io.BytesIO(raw)), dict(source="unchanged plan of the run without DD", plan_hash=plan["plan_hash"])
    p.rdzen.mkdir(parents=True, exist_ok=True)
    pj, pq, side = p.rdzen / f"plan_{p.backend}.json", p.rdzen / f"plan_{p.backend}.qpy", p.rdzen / "source.json"
    tsha = sha_file(p.target)
    if rebuild or not (pj.exists() and side.exists() and json.load(open(side)).get("target_sha256") == tsha):
        log(f"[core] build_plan_noDD.make_plan for {p.backend} (target {tsha[:12]}) ...")
        a = argparse.Namespace(backend=p.backend, instance=READ_INSTANCE[p.backend], fake=None, shots=SHOTS, budzet=1e9,
                               min_strzalow=4000, margines=20.0, czesc=0, kafelki=24, bez_optymalizacji=False,
                               destrukcyjny=True, werner_druga_reprezentacja=True, symulacja_ok=False, czekaj=0, z_m2ss=False)
        t0 = time.time()
        Z.make_plan(a)
        atomic_json(side, dict(target_sha256=tsha, built_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                               seconds=time.time() - t0, toptoffoli=TOPT_COMMIT))
    plan = json.load(open(pj))
    raw = pq.read_bytes()
    if hashlib.sha256(raw + str(plan["shots"]).encode()).hexdigest() != plan["plan_hash"]:
        raise SystemExit("ERROR: core .qpy does not match the hash")
    return plan, qpy.load(io.BytesIO(raw)), dict(source="build_plan_noDD.make_plan",
                                                  plan_hash=plan["plan_hash"])


# ============================================================================ extras
def extra_states():
    th = math.radians(75)

    def ctrl(qc, q):               # c|0,1> + s|1,0>: RY(A), CX(A -> b1), X(b1); qutrit 1 = (b0, b1) = (0, 1)
        qc.ry(th, q[0]); qc.cx(q[0], q[2]); qc.x(q[2])
    S = [dict(system="23", label=lab, role="kal", theta_deg=None, prep=Z._gates(*ops)) for lab, ops in EXTRA_PRODUCTS]
    S.append(dict(system="23", label=CTRL_NEW, role="kal_spl", theta_deg=75, prep=ctrl))
    return S


def build_extras(cplan, ccircs, bk):
    choice = {(m["system"], m["moment"]): m["variant_submitted"] for m in cplan["circuits"] if m["system"] in ("22", "23")}
    fam = {m["name"]: m for m in cplan["circuits"]}
    out = []
    for st in extra_states():
        rho = Z.one_copy_rho(st)
        th = P.moments_of(rho, 2, 3)
        truth = {"N": th["N"], "C3": th["C3"], "C4": th["C4"], **{f"mu{k}": th[f"mu{k}"] for k in range(2, 7)},
                 **{f"I{k}": th[f"I{k}"] for k in range(2, 5)}}
        if st["label"] == CTRL_NEW and abs(th["N"] - math.sin(math.radians(75)) / 2) > 1e-12:
            raise SystemExit("ERROR: the new control state has a wrong N")
        for mom in M23_ALL:
            if mom == "D2":
                qc, kind, k, theory = Z.destructive_circuit(st), "D2", 2, th["I2"]
                origin = "local:destructive-SWAP"
            else:
                meas, origin = Z.measurement_part("23", mom)
                qc, kind, k, theory = Z.full_circuit(st, mom, meas), "anc", Z.k_of(mom), th[mom]
            zi = Z.value_from_probs(kind, Z.exact_probs(qc))
            if abs(zi - theory) > 1e-9:
                raise SystemExit(f"ERROR: {qc.name} logical {zi} != theory {theory}")
            var = choice[("23", "D2" if kind == "D2" else mom)]
            src = qc
            if var == "toptoffoli":
                prep, meas_ = Z.split_prep_meas(qc)
                mo, rep = Z.optimise_measurement(f"23_{mom}", meas_, cplan["p2q"], cplan["p1q"])
                if mo is None:
                    raise SystemExit(f"ERROR: group 23_{mom} has the toptoffoli variant but the selector returned no circuit")
                src = prep.copy(); src.compose(mo, inplace=True); src.name = qc.name
                if abs(Z.ideal_z(src) - zi) > 1e-9:
                    raise SystemExit(f"ERROR: {qc.name}: toptoffoli variant disagrees")
            g = Z.group_key(dict(system="23", kind=kind, k=k))
            lay = cplan["layouts_opt" if var == "toptoffoli" else "layouts_exact"][g]
            tq = transpile(src, bk, optimization_level=Z.OPT_LEVEL, seed_transpiler=Z.SEED, initial_layout=lay)
            tq.name = qc.name
            n2q, d2q = Z.twoq_stats(tq)
            mm = Z.measured_map(tq)
            meta = dict(system="23", label=st["label"], role=st["role"], theta_deg=st["theta_deg"], truth=truth, prio=2,
                        name=qc.name, moment=mom, k=k, kind=kind, theory=theory, origin=origin + " (dodatek)",   # 'dodatek' = extra
                        z_ideal=zi, variant_submitted=var, meas_map=mm, q_meas=mm[0] if kind == "anc" else None,
                        layout=lay, final_index_layout=list(tq.layout.final_index_layout()), n2q=n2q, d2q=d2q,
                        blok="dodatek")
            ref = fam[f"23_{mom}_psi_th045"]
            same = (n2q == ref["n2q"] and meta["final_index_layout"] == ref["final_index_layout"]
                    and mm == {int(a): b for a, b in ref["meas_map"].items()})
            meta["routing_jak_rodzina"] = bool(same)
            meta["n2q_rodzina_psi045"] = ref["n2q"]
            if st["label"] == CTRL_NEW and not same:
                raise SystemExit(f"ERROR: {qc.name}: routing differs from the family ({n2q} vs {ref['n2q']} 2q gates, "
                                 f"final {meta['final_index_layout']} vs {ref['final_index_layout']})")
            out.append((meta, tq))
    return out


def data_readout(d2_items, nq):
    """roD_all{0,1}_m{j}: for each distinct destructive-SWAP measured map, all |0> and all |1> on those qubits;
    clbit c reads the same physical qubit as clbit c of every D2 circuit of that map."""
    maps = collections.OrderedDict()
    for m in d2_items:
        key = tuple(m["meas_map"][c] for c in sorted(m["meas_map"], key=int))
        maps.setdefault(key, []).append(m)
    out = []
    for j, (qs, users) in enumerate(maps.items()):
        for b in (0, 1):
            qc = QuantumCircuit(nq, len(qs), name=f"roD_all{b}_m{j}")
            if b:
                for q in qs:
                    qc.x(q)
            for c, q in enumerate(qs):
                qc.measure(q, c)
            out.append((dict(name=qc.name, system="roD", moment=f"roD{b}", k=0, kind="roD", label=f"m{j}", role="roD",
                             theta_deg=None, theory=None, z_ideal=None, q_meas=None, prio=min(u["prio"] for u in users),
                             meas_map={c: q for c, q in enumerate(qs)}, d2_users=[u["name"] for u in users],
                             blok="dodatek", n2q=0, d2q=0), qc))
    return out


# ============================================================================ plan assembly
def canon_hash(circs, shots):
    return DD.canon_hash(circs, shots)


def assign_parts(meta, est_per_circ):
    n = len(meta)
    if need_seconds(n * est_per_circ) <= SAFE_MAX_S and n <= MAX_PUBS:
        for m in meta:
            m["part"] = 1
        return
    for m in meta:                               # as without DD: part 1 = Werner, Bell, tomography, 2x2; part 2 = 2x3
        m["part"] = 1 if m.get("prio", 2) <= 1 else 2
    for k in (1, 2):
        nk = sum(m["part"] == k for m in meta)
        if need_seconds(nk * est_per_circ) > SAFE_MAX_S or nk > MAX_PUBS:
            raise SystemExit(f"ERROR: part {k} ({nk} circuits) still too large; change SAFE_MAX_S / the split")


def check_native(circs):
    bad = collections.Counter()
    for c in circs:
        for ins in c.data:
            if ins.operation.name not in NATIVE:
                bad[ins.operation.name] += 1
    if bad:
        raise SystemExit(f"ERROR: instructions outside the native set {dict(bad)}")


def write_plan(p, v, circs, meta, extra):
    shots = [SHOTS] * len(circs)
    buf = io.BytesIO(); qpy.dump(circs, buf); raw = buf.getvalue()
    h = canon_hash(circs, shots)
    if canon_hash(qpy.load(io.BytesIO(raw)), shots) != h:
        raise SystemExit("ERROR: qpy does not reproduce the circuits (canonical hash)")
    for v_ in ("noDD", "DD"):
        st = p.stan(v_)
        if st.exists() and json.load(open(st)).get("plan_hash") != h and v_ == v:
            raise SystemExit(f"ERROR: {st} exists for another plan - not overwriting")
    old = json.load(open(p.plan(v))) if p.plan(v).exists() else None
    p.qpy(v).write_bytes(raw)
    plan = dict(extra, variant=v, plan_hash=h, qpy_sha256=hashlib.sha256(raw).hexdigest(), shots=SHOTS,
                n_circuits=len(circs), circuits=meta)
    atomic_json(p.plan(v), plan)
    if old and old.get("plan_hash") != h:
        log(f"  WARNING: {p.plan(v).name} replaced (hash {old['plan_hash'][:12]} -> {h[:12]})")
    return plan


def load_plan(p, v):
    if not p.plan(v).exists():
        raise SystemExit(f"ERROR: no {p.plan(v)} - run --dry-run first")
    plan = json.load(open(p.plan(v)))
    raw = p.qpy(v).read_bytes()
    if hashlib.sha256(raw).hexdigest() != plan["qpy_sha256"]:
        raise SystemExit(f"ERROR: {p.qpy(v).name} changed (sha256)")
    circs = qpy.load(io.BytesIO(raw))
    if canon_hash(circs, [SHOTS] * len(circs)) != plan["plan_hash"]:
        raise SystemExit(f"ERROR: {p.qpy(v).name} does not match the canonical hash")
    return plan, circs


def build(a, p):
    target = snapshot_target(p, a.odswiez_target)
    bk = SnapBackend(target, p.backend)
    cplan, ccircs, csrc = core_plan(p, target, rebuild=a.przebuduj_rdzen)
    if len(ccircs) != len(cplan["circuits"]):
        raise SystemExit("ERROR: core: number of circuits")
    core = []
    for i, (m, c) in enumerate(zip(cplan["circuits"], ccircs)):
        if c.name != m["name"]:
            raise SystemExit(f"ERROR: core order {c.name} != {m['name']}")
        mm = {k: v for k, v in m.items() if k not in ("index", "part")}
        mm["blok"] = "rdzen"                       # block label stored in the plan: 'rdzen' = core, 'dodatek' = extra
        mm["core_index"] = i
        core.append((mm, c))
    # identical logical content to the run without DD: same circuit names and roles
    kp = json.load(open(SRC_PLAN))
    kn = {(m["name"]) for m in kp["circuits"] if m["role"] != "ro"}
    cn = {m["name"] for m, _ in core if m["role"] != "ro"}
    if kn != cn:
        raise SystemExit(f"ERROR: core differs from the run without DD: {sorted(kn ^ cn)[:8]}")
    log(f"[core] {len(core)} circuits ({csrc['source']}), logical names = run without DD ({len(kn)} without readout)")
    extras = build_extras(cplan, ccircs, bk)
    log(f"[extras] {len(extras)} 2x3 circuits (|0,0>, |1,0>, {CTRL_NEW}); control routing = family: "
        f"{all(m['routing_jak_rodzina'] for m, _ in extras if m['label'] == CTRL_NEW)}")
    have_ro = {m["q_meas"] for m, _ in core if m["role"] == "ro"}
    users = {}
    for m, _ in extras:
        if m.get("q_meas") is not None and m["q_meas"] not in have_ro:
            users[m["q_meas"]] = min(users.get(m["q_meas"], 9), m["prio"])
    ro_new = Z.readout_circuits(users, bk) if users else []
    for m, _ in ro_new:
        m["blok"] = "dodatek"
    d2 = [m for m, _ in core + extras if m["kind"] == "D2"]
    rod = data_readout(d2, target.num_qubits)
    log(f"[extras] ancilla readout on new qubits: {len(ro_new)}; D2 data readout: {len(rod)} circuits "
        f"({len(rod) // 2} measured maps)")
    final = core + extras + ro_new + rod
    meta = []
    circs = []
    for i, (m, c) in enumerate(final):
        mm = dict(m); mm["index"] = i; mm["shots"] = SHOTS
        q = c.copy(); q.name = m["name"]
        meta.append(mm); circs.append(q)
    if len({m["name"] for m in meta}) != len(meta):
        raise SystemExit("ERROR: repeated circuit names")
    check_native(circs)
    us = US_PER_SHOT * 1e-6 * SHOTS
    assign_parts(meta, us)
    common = dict(created=dt.datetime.now(dt.timezone.utc).isoformat(), backend=p.backend,
                  instance_submit_default=DEFAULT_INSTANCE[p.backend], seed_transpiler=Z.SEED,
                  optimization_level=Z.OPT_LEVEL, us_per_shot=US_PER_SHOT, us_per_shot_measured_kingston=US_MEASURED,
                  core=dict(csrc, n_circuits=len(core)), toptoffoli=cplan.get("toptoffoli"),
                  toptoffoli_choice={f"{m['system']}_{m['moment']}": m["variant_submitted"] for m in cplan["circuits"]
                                     if m.get("variant_submitted")},
                  layouts_exact=cplan["layouts_exact"], layouts_opt=cplan["layouts_opt"], tiles=cplan["tiles"],
                  werner=cplan["werner"], p2q=cplan["p2q"], p1q=cplan["p1q"], gate_2q=cplan["gate_2q"],
                  destructive_k2=True, calibration_set=cplan.get("calibration_set"), kal_spl=cplan.get("kal_spl"),
                  test_set=cplan.get("test_set"), target_snapshot=json.load(open(p.target_meta)),
                  target_sha256=sha_file(p.target), target_medians=target_medians(target),
                  extras=dict(products=[l for l, _ in EXTRA_PRODUCTS], ctrl_new=CTRL_NEW, moments=M23_ALL),
                  parts={str(k): dict(n_circuits=sum(m["part"] == k for m in meta),
                                      est_seconds=sum(m["part"] == k for m in meta) * us)
                         for k in sorted({m["part"] for m in meta})},
                  runtime_options=dict(dynamical_decoupling=False, twirling_gates=False, twirling_measure=False,
                                       default_shots=SHOTS))
    plan0 = write_plan(p, "noDD", circs, meta, dict(common, dd=None))
    log(f"[noDD] {len(circs)} circuits, hash {plan0['plan_hash'][:16]}")
    # ---- DD: staggered XY4 as in dd_ab_test
    colours = DD.bipartite_colours(target)
    circs1, meta1 = [], []
    t0 = time.time()
    for m, A in zip(meta, circs):
        mm = dict(m)
        if m["kind"] == "roD" or m["role"] == "ro":
            B = A.copy()                          # one instruction per qubit: no idle window between instructions
            mm.update(n_dd_blocks=0, idle_A_dt=0, idle_B_dt=0)
        else:
            B = DD.add_dd(A, target, colours)
            B.name = A.name
            stt = DD.check_pair(A, B, target)
            ia, ib = DD.idle_coverage(A, B, target)
            mm.update(stt, idle_A_dt=int(ia), idle_B_dt=int(ib))
        mm["dur_dt_noDD"] = int(DD.circuit_duration(A, target)) if m["kind"] != "roD" else None
        mm["dur_dt_DD"] = int(DD.circuit_duration(B, target)) if m["kind"] != "roD" else None
        if mm["dur_dt_noDD"] is not None and mm["dur_dt_noDD"] != mm["dur_dt_DD"]:
            raise SystemExit(f"ERROR: {m['name']}: DD changes the circuit duration")
        circs1.append(B); meta1.append(mm)
    check_native(circs1)
    log(f"[DD] DD inserted and checked (check_pair: program, ALAP times, ISA) in {time.time() - t0:.0f} s")
    act = sorted({q for c in circs1 for q in DD.active_qubits(c)})
    tg = {g: {str(q): target[g][(q,)].duration for q in act} for g in ("x", "sx", "measure")}
    tg["cz"] = {f"{a_}-{b_}": target["cz"][(a_, b_)].duration for c in circs1 for (nm, (a_, b_)) in set(DD.twoq_sequence(c))}
    tc = target.timing_constraints()
    dd_info = dict(sequence=DD.DD_NAME, spacing=DD.SPACING, y_as="RZ(-pi/2) X RZ(pi/2)", tau_min_dt=DD.TAU_MIN_DT,
                   windows="between two instructions of the qubit (no leading |0>, no trailing idle)",
                   timing_constraints=dict(granularity=tc.granularity, min_length=tc.min_length,
                                           pulse_alignment=tc.pulse_alignment, acquire_alignment=tc.acquire_alignment),
                   dt=target.dt, pulse_alignment=target.pulse_alignment, scheduling="ALAP (qiskit ALAPScheduleAnalysis)",
                   source="dd_ab_test.py add_dd + check_pair (imported, unchanged)",
                   colours={str(q): colours[q] for q in act})
    plan1 = write_plan(p, "DD", circs1, meta1, dict(common, dd=dd_info, noDD_plan_hash=plan0["plan_hash"],
                                                    target_durations_used=tg))
    log(f"[DD] {len(circs1)} circuits, hash {plan1['plan_hash'][:16]}")
    return plan0, plan1


# ============================================================================ reports
def budget_report(plan, usage, instance):
    n = plan["n_circuits"]
    est = n * SHOTS * US_PER_SHOT * 1e-6
    est270 = n * SHOTS * US_MEASURED * 1e-6
    need = need_seconds(est)
    out = dict(n_circuits=n, shots_total=n * SHOTS, est_293=est, est_270=est270, need_remaining=need,
               need_rule="1.15*est(293 us) + 20 s", instance=instance)
    if usage:
        out.update(consumed=usage["consumed"], limit_now=usage["limit"], remaining_now=usage["remaining"],
                   limit_to_set=math.ceil(usage["consumed"] + need))
    else:
        out.update(consumed=None, limit_to_set=math.ceil(need), note="usage unavailable: limit = need of a new instance (nothing consumed)")
    out["parts"] = {k: dict(v, need=need_seconds(v["est_seconds"])) for k, v in plan["parts"].items()}
    return out


def table_2q(p, plan1):
    """Per core circuit: run without DD n2q/d2q vs this backend; DD duration and DD blocks. Writes two_qubit_gate_counts_vs_noDD.md."""
    kp = {m["name"]: m for m in json.load(open(SRC_PLAN))["circuits"]}
    rows, grp = [], collections.OrderedDict()
    for m in plan1["circuits"]:
        if m["kind"] in ("mux", "roD") or m["role"] == "ro":
            continue
        k = kp.get(m["name"])
        dtus = 4e-3
        rows.append((m["name"], k["n2q"] if k else None, k["d2q"] if k else None, m["n2q"], m["d2q"],
                     (m["dur_dt_DD"] or 0) * dtus, m.get("n_dd_blocks", 0), m["blok"]))
        g = grp.setdefault(f"{m['system']}_{m['moment']}" + ("" if m["blok"] == "rdzen" else " (extras)"),
                           dict(n=0, kn=0, kd=0, an=0, ad=0, dur=0.0, dd=0))
        g["n"] += 1; g["an"] += m["n2q"]; g["ad"] += m["d2q"]; g["dur"] += (m["dur_dt_DD"] or 0) * dtus
        g["dd"] += m.get("n_dd_blocks", 0)
        if k:
            g["kn"] += k["n2q"]; g["kd"] += k["d2q"]
    L = [f"# Two-qubit gates: run without DD vs {p.backend} (plan DD, {plan1['plan_hash'][:12]})", "",
         "Groups (sums; mean per circuit in brackets):", "",
         "| group | circuits | n2q without DD | n2q " + p.backend + " | d2q without DD | d2q " + p.backend + " | duration DD µs (mean) | XY4 blocks |",
         "|---|---|---|---|---|---|---|---|"]
    tot = dict(kn=0, an=0)
    for g, v in grp.items():
        n = v["n"]
        kn = f"{v['kn']} ({v['kn'] / n:.1f})" if v["kn"] else "–"
        kd = f"{v['kd']} ({v['kd'] / n:.1f})" if v["kd"] else "–"
        L.append(f"| {g} | {n} | {kn} | {v['an']} ({v['an'] / n:.1f}) | {kd} | {v['ad']} ({v['ad'] / n:.1f}) | "
                 f"{v['dur'] / n:.1f} | {v['dd']} |")
        if "extras" not in g:
            tot["kn"] += v["kn"]; tot["an"] += v["an"]
    L += ["", f"Core total (without mux/readout): without DD **{tot['kn']}**, {p.backend} **{tot['an']}** two-qubit gates "
              f"({100 * (tot['an'] / tot['kn'] - 1):+.1f} %).", "",
          "| circuit | n2q noDD | d2q noDD | n2q | d2q | duration DD µs | XY4 | block |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| " + " | ".join("–" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x)) for x in r) + " |")
    (p.d / "two_qubit_gate_counts_vs_noDD.md").write_text("\n".join(L) + "\n")
    return grp, tot


def dry_run(a, p):
    plan0, plan1 = build(a, p)
    usage = None
    if not a.offline:
        usage = usage_of(service(a.instance, required=False))
    grp, tot = table_2q(p, plan1)
    log(f"\n{'group':22} {'circ':>4} {'n2q noDD':>11} {'n2q ' + p.backend[4:]:>11} {'d2q K':>7} {'d2q':>7} {'XY4':>6}")
    for g, v in grp.items():
        log(f"{g:22} {v['n']:4d} {v['kn']:11d} {v['an']:11d} {v['kd']:7d} {v['ad']:7d} {v['dd']:6d}")
    log(f"core: total n2q without DD {tot['kn']}, {p.backend} {tot['an']} ({100 * (tot['an'] / tot['kn'] - 1):+.1f} %); "
        f"table per circuit: {p.d.name}/two_qubit_gate_counts_vs_noDD.md")
    ia = sum(m.get("idle_A_dt", 0) for m in plan1["circuits"]); ib = sum(m.get("idle_B_dt", 0) for m in plan1["circuits"])
    log(f"idle time of active qubits (after the first gate) noDD {ia * 4e-3:.0f} us, in DD not covered by DD {ib * 4e-3:.0f} us "
        f"({100 * (1 - ib / max(ia, 1)):.1f} % covered by XY4); XY4 blocks {sum(m.get('n_dd_blocks', 0) for m in plan1['circuits'])}")
    res = {}
    for v, pl in (("noDD", plan0), ("DD", plan1)):
        b = budget_report(pl, usage, a.instance)
        res[v] = b
        log(f"[{v}] {b['n_circuits']} circuits x {SHOTS} = {b['shots_total']} shots: {b['est_293']:.0f} s (293 us), "
            f"{b['est_270']:.0f} s (270 us); remaining needed >= {b['need_remaining']:.0f} s; "
            "parts " + ", ".join(f"{k}: {x['n_circuits']} circ." for k, x in b["parts"].items()))
    if usage:
        log(f"service.usage() [{a.instance}]: consumed {usage['consumed']:.0f} s, limit {usage['limit']} s, remaining {usage['remaining']:.0f} s")
    log(f"==> usage limit needed{' for the instance ' + a.instance if a.instance else ''} for DD: {res['DD']['limit_to_set']} s "
        f"(= consumed {res['DD']['consumed'] or 0} + 1.15 x {res['DD']['est_293']:.0f} + 20)")
    atomic_json(p.d / "budget.json", dict(created=dt.datetime.now(dt.timezone.utc).isoformat(), usage=usage, **res))
    log(f"plans: {p.plan('noDD').name} ({plan0['plan_hash'][:16]}), {p.plan('DD').name} ({plan1['plan_hash'][:16]}); budget.json")


# ============================================================================ simulate
def _probs_tiles(circ, tiles_meta):
    return [Z.exact_probs(sub) for sub in Z.tile_subcircuits(circ, tiles_meta)]


def simulate(a, p):
    import werner_circuits as W
    v = a.wariant
    plan, circs = load_plan(p, v)
    base = None
    if v == "DD":
        plan0, circs0 = load_plan(p, "noDD")
        if plan["noDD_plan_hash"] != plan0["plan_hash"]:
            raise SystemExit("ERROR: DD built from a different noDD")
        base = circs0
    p.sym.mkdir(exist_ok=True)
    out_p = p.sym / f"sym_{v}.json"
    out = dict(plan_hash=plan["plan_hash"], variant=v, results={}, status="running")
    if out_p.exists():
        old = json.load(open(out_p))
        if old.get("plan_hash") == plan["plan_hash"]:
            out["results"] = old["results"]
            log(f"resuming: {len(out['results'])} circuits already checked")
    bad = [k for k, r in out["results"].items() if not r["ok"]]
    t0 = time.time(); last = time.time()
    order = sorted(range(len(circs)), key=lambda i: len(DD.active_qubits(circs[i])))
    for j, i in enumerate(order):
        m, c = plan["circuits"][i], circs[i]
        if m["name"] in out["results"]:
            continue
        r = dict(ok=True)
        if c.name != m["name"]:
            raise SystemExit(f"ERROR: plan order {c.name} != {m['name']}")
        if m["kind"] == "mux":
            ps = _probs_tiles(c, m["tiles"])
            ref = [Z.exact_probs(W.tomo_circuit(tm["prep"], tuple(tm["basis"]))) for tm in m["tiles"]]
            r["d_theory"] = float(max(np.max(np.abs(x - y)) for x, y in zip(ps, ref)))
            r["ok"] &= r["d_theory"] < 1e-6
            if base is not None:
                p0 = _probs_tiles(base[i], m["tiles"])
                r["d_noDD"] = float(max(np.max(np.abs(x - y)) for x, y in zip(ps, p0)))
                r["ok"] &= r["d_noDD"] < 1e-9
        elif m["kind"] == "roD":
            pr = DD.exact_probs(c)
            want = 0 if m["moment"] == "roD0" else len(pr) - 1
            r["d_theory"] = float(abs(pr[want] - 1))
            r["ok"] &= r["d_theory"] < 1e-9
        else:
            pr = DD.exact_probs(c)
            kind = "anc" if m["kind"] == "anc" else "D2"
            z = DD.z_from_probs(kind, pr)
            r["z"] = float(z)
            r["d_theory"] = float(abs(z - m["z_ideal"]))
            r["ok"] &= r["d_theory"] < 1e-6
            r["n_active"] = len(DD.active_qubits(c))
            if base is not None:
                p0 = DD.exact_probs(base[i])
                r["d_noDD"] = float(np.max(np.abs(pr - p0)))
                r["ok"] &= r["d_noDD"] < 1e-9
        out["results"][m["name"]] = r
        if not r["ok"]:
            bad.append(m["name"])
            log(f"  DISAGREES {m['name']}: {r}")
        if time.time() - last > 30 or j == len(order) - 1:
            atomic_json(out_p, out); last = time.time()
            log(f"  {len(out['results'])}/{len(circs)} circuits, {time.time() - t0:.0f} s (max active qubits "
                f"{max([x.get('n_active', 0) for x in out['results'].values()])})")
    R = out["results"]
    out["summary"] = dict(n=len(R), n_bad=len(bad), max_d_theory=max(x["d_theory"] for x in R.values()),
                          max_d_noDD=max([x.get("d_noDD", 0.0) for x in R.values()]))
    out["status"] = "ok" if not bad and len(R) == len(circs) else "ERROR"
    out["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    atomic_json(out_p, out)
    log(f"[{v}] ideal simulation: {len(R)} circuits, max |z - theory| = {out['summary']['max_d_theory']:.1e}"
        + (f", max |p_DD - p_noDD| = {out['summary']['max_d_noDD']:.1e}" if base is not None else "")
        + f", disagreeing {len(bad)} -> {out_p}")
    if bad:
        raise SystemExit(f"ERROR: {len(bad)} circuits disagree: {bad[:5]}")


# ============================================================================ submit / fetch
def submit(a, p):
    from qiskit_ibm_runtime import SamplerV2
    v = a.wariant
    plan, circs = load_plan(p, v)
    if not a.symulacja_ok:
        raise SystemExit("ERROR: --simulation-ok required (--simulate must pass first)")
    sj = p.sym / f"sym_{v}.json"
    if not sj.exists() or json.load(open(sj)).get("plan_hash") != plan["plan_hash"] or json.load(open(sj)).get("status") != "ok":
        raise SystemExit(f"ERROR: no finished simulation {sj} for this plan (--simulate --variant {v})")
    svc = service(a.instance, required=True)
    try:
        backend = svc.backend(plan["backend"])
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"ERROR: instance {a.instance} has no {plan['backend']} ({e})")
    stan_p = p.stan(v)
    stan = json.load(open(stan_p)) if stan_p.exists() else dict(plan_hash=plan["plan_hash"], backend=plan["backend"],
                                                                 instance=a.instance, variant=v, parts=[])
    if stan["plan_hash"] != plan["plan_hash"]:
        raise SystemExit(f"ERROR: {stan_p.name} belongs to another plan")
    tag = "pelny-" + plan["plan_hash"][:10]
    try:
        old = list(svc.jobs(backend_name=plan["backend"], job_tags=[tag], limit=20))
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"ERROR: cannot check the jobs by tag ({e}); not submitting")
    known = {x["job_id"] for x in stan["parts"]}
    orphans = [j.job_id() for j in old if j.job_id() not in known]
    if orphans:
        raise SystemExit(f"ERROR: jobs with tag {tag} not in {stan_p.name}: {orphans}; add them by hand")
    # DD (and the whole ISA plan) is only valid for the durations / constraints it was built with
    t = backend.target
    tc = t.timing_constraints()
    if v == "DD":
        diff = []
        for g in ("x", "sx", "measure"):
            for q, val in plan["target_durations_used"][g].items():
                if abs(t[g][(int(q),)].duration - val) > 1e-12:
                    diff.append((g, q, val, t[g][(int(q),)].duration))
        for k, val in plan["target_durations_used"]["cz"].items():
            a_, b_ = map(int, k.split("-"))
            if (a_, b_) not in t["cz"] or abs(t["cz"][(a_, b_)].duration - val) > 1e-12:
                diff.append(("cz", k, val))
        tcp = plan["dd"]["timing_constraints"]
        if diff or t.dt != plan["dd"]["dt"] or tc.min_length != tcp["min_length"] or tc.granularity != tcp["granularity"] \
                or tc.pulse_alignment != tcp["pulse_alignment"]:
            raise SystemExit(f"ERROR: durations/constraints of the target changed since the plan ({diff[:5]}); new plan: "
                             f"--dry-run --refresh-target, then --simulate")
    for c in circs:                                    # every 2q gate still available (no broken coupler)
        for nm, qs in set(DD.twoq_sequence(c)):
            if not t.instruction_supported(nm, qs):
                raise SystemExit(f"ERROR: {c.name}: {nm}{qs} is no longer in the target; new plan needed")
    sent = {x["part"] for x in stan["parts"]}
    todo = sorted({m["part"] for m in plan["circuits"]} - sent)
    if a.czesc:
        todo = [k for k in todo if k == a.czesc]
    if not todo:
        log(f"nothing to submit (all parts in {stan_p.name}); use --fetch")
        return
    part = todo[0]
    idx = [m["index"] for m in plan["circuits"] if m["part"] == part]
    est = len(idx) * SHOTS * US_PER_SHOT * 1e-6
    need = need_seconds(est)
    u = usage_of(svc)
    log(f"usage [{a.instance}]: consumed {u['consumed']:.0f} s, limit {u['limit']} s, remaining {u['remaining']:.0f} s; "
        f"part {part}: {len(idx)} circuits, estimate {est:.0f} s, needed >= {need:.0f} s")
    if u["remaining"] < need:
        raise SystemExit(f"ERROR: remaining {u['remaining']:.0f} s < {need:.0f} s (1.15 x estimate + 20 s); set the instance "
                         f"limit to >= {math.ceil(u['consumed'] + need)} s and try again. Nothing was submitted.")
    used = sorted({q for i in idx for q in DD.active_qubits(circs[i])})
    snap = Z.calibration_snapshot(backend, used)
    wd = p.wyniki(v); wd.mkdir(exist_ok=True)
    calf = wd / f"calibration_{plan['backend']}_{v}_part{part}.json"
    atomic_json(calf, snap)
    sampler = SamplerV2(mode=backend)
    o = sampler.options
    o.default_shots = SHOTS
    o.dynamical_decoupling.enable = False
    o.twirling.enable_gates = False
    o.twirling.enable_measure = False
    o.max_execution_time = int(min(u["remaining"] - 5, need))
    o.environment.job_tags = [tag, v, f"part{part}", plan["backend"]]
    log(f"submitting part {part}: {len(idx)} PUBs x {SHOTS}, max_execution_time {o.max_execution_time} s, tags {o.environment.job_tags}")
    job = sampler.run([(circs[i],) for i in idx])
    stan["parts"].append(dict(part=part, job_id=job.job_id(), indices=idx, shots=SHOTS, est_seconds=est,
                              submitted_utc=dt.datetime.now(dt.timezone.utc).isoformat(), remaining_before_s=u["remaining"],
                              max_execution_time=o.max_execution_time, tags=list(o.environment.job_tags),
                              calibration_file=calf.name, calibration_date=snap.get("last_update_date")))
    atomic_json(stan_p, stan)                          # immediately, before any waiting
    log(f"JOB ID: {job.job_id()} (written to {stan_p})")


def fetch(a, p):
    from qiskit_ibm_runtime import QiskitRuntimeService
    v = a.wariant
    stan_p = p.stan(v)
    if not stan_p.exists():
        raise SystemExit(f"ERROR: no {stan_p.name}")
    stan = json.load(open(stan_p))
    plan, _ = load_plan(p, v)
    if stan["plan_hash"] != plan["plan_hash"]:
        raise SystemExit("ERROR: submission state belongs to another plan")
    svc = QiskitRuntimeService(name=stan["instance"])
    wd = p.wyniki(v); wd.mkdir(exist_ok=True)
    t_end = time.time() + a.czekaj
    while True:
        pending = 0
        for part in stan["parts"]:
            out = wd / f"{part['job_id']}.json"
            if out.exists():
                continue
            job = svc.job(part["job_id"])
            s = str(job.status())
            log(f"  {part['job_id']} part {part['part']}: {s}")
            if s.endswith("DONE"):
                res = job.result()
                names = [plan["circuits"][i]["name"] for i in part["indices"]]
                if len(res) != len(names):
                    raise SystemExit(f"ERROR: {len(res)} results, expected {len(names)}")
                circ = []
                for nm, pub in zip(names, res):
                    c = Z.counts_from_pub(pub)
                    if sum(c.values()) != SHOTS:
                        raise SystemExit(f"ERROR: {nm}: {sum(c.values())} shots")
                    circ.append(dict(name=nm, counts=c))
                meta = dict(job_id=part["job_id"], backend=plan["backend"], plan_hash=plan["plan_hash"], variant=v,
                            part=part["part"], created=str(getattr(job, "creation_date", None)),
                            calibration_date=part.get("calibration_date"), circuits=circ)
                try:
                    meta["metrics"] = job.metrics()
                    meta["usage_seconds"] = (meta["metrics"].get("usage") or {}).get("quantum_seconds")
                except Exception as e:  # noqa: BLE001
                    meta["metrics_error"] = str(e)
                atomic_json(out, meta)
                log(f"  written {out} ({len(circ)} circuits, QPU {meta.get('usage_seconds')} s)")
            elif s.endswith("ERROR") or s.endswith("CANCELLED"):
                raise SystemExit(f"ERROR: job {part['job_id']} {s}")
            else:
                pending += 1
        if pending == 0 or time.time() > t_end:
            log(f"pending: {pending}")
            return pending
        time.sleep(min(30, max(1, t_end - time.time())))


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--simulate", action="store_true")
    g.add_argument("--submit", action="store_true")
    g.add_argument("--fetch", dest="odbierz", action="store_true")
    ap.add_argument("--backend", default="ibm_kingston", choices=sorted(DEFAULT_INSTANCE))
    ap.add_argument("--instance", default=None, help="IBM Quantum instance (account name) for usage() and submission")
    ap.add_argument("--variant", dest="wariant", default="DD", choices=["noDD", "DD"], help="DD = with DD (submitted); noDD = without DD (reference)")
    ap.add_argument("--offline", action="store_true", help="dry-run without service.usage()")
    ap.add_argument("--refresh-target", dest="odswiez_target", action="store_true", help="new target snapshot (read only, needs an account)")
    ap.add_argument("--rebuild-core", dest="przebuduj_rdzen", action="store_true", help="other backend: transpile the core again")
    ap.add_argument("--simulation-ok", dest="symulacja_ok", action="store_true")
    ap.add_argument("--part", dest="czesc", type=int, default=0)
    ap.add_argument("--wait", dest="czekaj", type=float, default=0)
    ap.add_argument("--workdir", default=None, help="output directory (default data/rebuilt_plans/DD/<backend>, or under $REPRO_OUTPUT)")
    a = ap.parse_args()
    a.instance = a.instance or DEFAULT_INSTANCE[a.backend]
    READ_INSTANCE[a.backend] = a.instance
    p = Paths(a.backend, a.workdir)
    p.d.mkdir(parents=True, exist_ok=True)
    if a.simulate:
        simulate(a, p)
    elif a.submit:
        if a.wariant != "DD":
            log("WARNING: submitting noDD (without DD)")
        submit(a, p)
    elif a.odbierz:
        sys.exit(1 if fetch(a, p) else 0)
    else:
        dry_run(a, p)


if __name__ == "__main__":
    main()
