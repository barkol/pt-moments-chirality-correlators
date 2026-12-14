"""Medians of T1, T2, readout error and CZ error over the qubits and CZ pairs used by the circuits of the main job
(davrueql7guc73cfdvu0, with DD), from the calibration snapshot stored at its submission; the medians over the whole
device are given for comparison. Read-only with respect to data/hardware.
Output: data/processed/calibration_medians/calibration_medians_davrueql7guc73cfdvu0.json.
Usage: python code/hardware/calibration_medians.py"""
import json
import sys
from pathlib import Path

import numpy as np
from qiskit import qpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_paths import inp, out  # noqa: E402

JOB = "davrueql7guc73cfdvu0"
cal = json.load(open(inp("hardware", JOB, "calibration_ibm_kingston_at_submission.json")))
circs = qpy.load(open(inp("hardware", JOB, "transpiled_circuits_plan_DD.qpy"), "rb"))
used_q, used_cz = set(), set()
for c in circs:
    for ins in c.data:
        qs = tuple(c.find_bit(q).index for q in ins.qubits)
        if ins.operation.name in ("barrier", "delay"):
            continue
        used_q.update(qs)
        if ins.operation.name == "cz":
            used_cz.add(tuple(sorted(qs)))
Q = cal["qubits"]
missing = [q for q in used_q if str(q) not in Q]
def med(key, qs): return float(np.median([Q[str(q)][key] for q in qs if str(q) in Q and Q[str(q)].get(key) is not None]))
cz = {tuple(sorted(g["qubits"])): g["params"]["gate_error"] for g in cal["gates"] if g["gate"] == "cz"}
czu = [cz[p] for p in used_cz if p in cz]
o = dict(job=JOB, circuits=len(circs), T1_us=med("T1", used_q), T2_us=med("T2", used_q), readout=med("readout_error", used_q), cz=float(np.median(czu)),
         device=dict(T1_us=med("T1", map(int, Q)), T2_us=med("T2", map(int, Q)), readout=med("readout_error", map(int, Q)), cz=float(np.median(list(cz.values())))),
         n_qubits_used=len(used_q), n_cz_pairs_used=len(used_cz), n_cz_pairs_with_entry=len(czu), used_qubits_without_entry=missing, snapshot_taken_utc=cal["taken_utc"])
print(json.dumps(o, indent=1))
json.dump(o, open(out("processed", "calibration_medians", f"calibration_medians_{JOB}.json"), "w"), indent=1)
