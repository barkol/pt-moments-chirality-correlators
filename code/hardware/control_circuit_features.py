#!/usr/bin/env python
"""Structural features of every submitted (transpiled, ISA) circuit of the run without DD (job davcatil7guc73celmfg),
used by the control-state study (control_test.py).

No measurement results are read here: features are properties of the circuits and of the backend snapshot
calibration_ibm_kingston_at_submission.json (taken at submission). The job ran WITHOUT dynamical decoupling and
WITHOUT twirling (SamplerV2 defaults), so idle qubits dephase freely.

Per circuit:
  n2q          number of CZ gates (also in the plan)
  n2q_prep     CZ gates before the first gate that touches the ancilla (= state preparation incl. routing SWAPs)
  esp_log      sum over all gates of -log(1 - gate_error) (calibration-weighted error budget; rz virtual)
  dur_ns       ASAP schedule length (gate lengths from the snapshot; measurement excluded)
  idle_ns      sum over active qubits of idle time between that qubit's first and last gate (ASAP schedule)
  idle_T2      sum over active qubits of idle_q / T2_q (dephasing exponent of unprotected idling)
  idle_T1      same with T1
  phys_data    physical qubits touched by the circuit other than the measured ancilla
  q_meas       measured qubit(s)

    python code/hardware/control_circuit_features.py   # -> data/processed/noDD_estimators/control_circuit_features.json (~1 min)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # code/
from repo_paths import data, out as _out  # noqa: E402

HW = data("hardware", "davcatil7guc73celmfg")


def main():
    from qiskit import qpy
    plan = json.load(open(HW / "plan_ibm_kingston.json"))
    cal = json.load(open(HW / "calibration_ibm_kingston_at_submission.json"))
    circs = qpy.load(open(HW / "transpiled_circuits_plan_ibm_kingston.qpy", "rb"))
    if len(circs) != len(plan["circuits"]):
        raise SystemExit("ERROR: qpy and plan have different numbers of circuits")
    glen, gerr = {}, {}
    for g in cal["gates"]:
        key = (g["gate"], tuple(g["qubits"]))
        glen[key] = g["params"].get("gate_length")
        gerr[key] = g["params"].get("gate_error")
    T1 = {int(q): v["T1"] for q, v in cal["qubits"].items()}
    T2 = {int(q): v["T2"] for q, v in cal["qubits"].items()}
    import statistics
    T1med, T2med = statistics.median(T1.values()), statistics.median(T2.values())
    noT = set()
    out = {}
    missing = set()
    for qc, meta in zip(circs, plan["circuits"]):
        if qc.name != meta["name"]:
            raise SystemExit(f"ERROR: qpy order != plan ({qc.name} vs {meta['name']})")
        t_q = {}                     # qubit -> time when free
        first, last, busy = {}, {}, {}
        n2q = 0; esp = 0.0; n2q_prep = None
        meas_q = []
        anc = meta.get("q_meas")
        for ins in qc.data:
            name = ins.operation.name
            qs = tuple(qc.find_bit(q).index for q in ins.qubits)
            if name == "barrier":
                continue
            if name == "measure":
                meas_q += list(qs)
                continue
            if anc is not None and anc in qs and n2q_prep is None:
                n2q_prep = n2q
            key = (name, qs)
            if name == "rz":
                d, e = 0, 0.0
            else:
                d = glen.get(key); e = gerr.get(key)
                if d is None and len(qs) == 2:
                    d = glen.get((name, qs[::-1])); e = gerr.get((name, qs[::-1]))
                if d is None:
                    missing.add(key); d, e = (68 if len(qs) == 2 else 32), (2e-3 if len(qs) == 2 else 3e-4)
            if name == "cz":
                n2q += 1
            esp += -math.log(max(1e-12, 1 - (e or 0.0)))
            t0 = max(t_q.get(q, 0.0) for q in qs)
            for q in qs:
                if q not in first:
                    first[q] = t0
                    busy[q] = 0.0
                t_q[q] = t0 + d
                last[q] = t0 + d
                busy[q] += d
        idle = {q: (last[q] - first[q]) - busy[q] for q in first}
        dur = max(t_q.values()) if t_q else 0.0
        out[meta["name"]] = dict(
            system=meta["system"], moment=meta["moment"], label=meta["label"], role=meta["role"],
            n2q=n2q, n2q_plan=meta.get("n2q"), n2q_prep=(n2q_prep if n2q_prep is not None else n2q),
            esp_log=esp, dur_ns=dur, idle_ns=float(sum(idle.values())),
            idle_T2=float(sum(idle[q] / 1000.0 / T2.get(q, T2med) for q in idle)),
            idle_T1=float(sum(idle[q] / 1000.0 / T1.get(q, T1med) for q in idle)),
            qubits_without_T=sorted(q for q in idle if q not in T2),
            n_active=len(first), q_meas=sorted(set(meas_q)),
            phys_data=sorted(q for q in first if q not in meas_q))
        if out[meta["name"]]["n2q_plan"] is not None and n2q != out[meta["name"]]["n2q_plan"]:
            raise SystemExit(f"ERROR: n2q {meta['name']}: {n2q} vs plan {out[meta['name']]['n2q_plan']}")
    res = dict(source=dict(qpy="transpiled_circuits_plan_ibm_kingston.qpy", plan_hash=plan["plan_hash"],
                           calibration="calibration_ibm_kingston_at_submission.json", taken_utc=cal["taken_utc"]),
               dynamical_decoupling=False, twirling=False, missing_gate_data=sorted(map(str, missing)), circuits=out)
    dst = _out("processed", "noDD_estimators", "control_circuit_features.json")
    tmp = Path(str(dst) + ".tmp")
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, dst)
    print(f"written {dst}: {len(out)} circuits; missing gate data: {len(missing)}")


if __name__ == "__main__":
    main()
