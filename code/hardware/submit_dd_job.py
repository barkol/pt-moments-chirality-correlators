#!/usr/bin/env python3
"""Submission script of the main run with DD (job davrueql7guc73cfdvu0: 253 circuits x 7500 shots on ibm_kingston).

This is the script with which P. Tulewicz submitted the deposited plan from her IBM Quantum account; it is kept to document
how the job was run. It needs an IBM Quantum account and is never run by reproduce.sh. Nothing is transpiled again: the
circuits in data/hardware/davrueql7guc73cfdvu0/transpiled_circuits_plan_DD.qpy are final ISA circuits (layout and
dynamical decoupling already inserted by build_plan_DD.py).

Usage (qiskit >= 2.0, qiskit-ibm-runtime >= 0.40; from the repository root):
  python code/hardware/submit_dd_job.py --check                 # read only: plan hash, circuits, shots, remaining quota
  python code/hardware/submit_dd_job.py --submit [--account NAME] # submit ONE job to ibm_kingston, writes the state file at once
  python code/hardware/submit_dd_job.py --fetch                 # wait for the job and save its counts
The state file and the raw download of the deposited job are data/hardware/davrueql7guc73cfdvu0/submission_state_by_PT.json
and raw_download_by_PT_davrueql7guc73cfdvu0.json; a new run writes to data/processed/dd_job_submission/ (or $REPRO_OUTPUT).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from qiskit import qpy
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/
from repo_paths import data, out  # noqa: E402

PLAN_QPY = data("hardware", "davrueql7guc73cfdvu0", "transpiled_circuits_plan_DD.qpy")
STATE = ("processed", "dd_job_submission", "submission_state.json")
BACKEND, SHOTS, US_PER_SHOT, MIN_REMAINING = "ibm_kingston", 7500, 270e-6, 545.0


def load():
    h = hashlib.sha256(PLAN_QPY.read_bytes()).hexdigest()
    with open(PLAN_QPY, "rb") as f:
        circs = qpy.load(f)
    return circs, h


def service(name):
    return QiskitRuntimeService(name=name) if name else QiskitRuntimeService()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--submit", action="store_true")
    g.add_argument("--fetch", action="store_true")
    ap.add_argument("--account", default=None, help="saved account name (default: your default account)")
    a = ap.parse_args()
    state = out(*STATE)
    if a.fetch:
        st = json.loads(state.read_text())
        svc = service(st.get("account"))
        job = svc.job(st["job_id"])
        while True:
            s = str(job.status())
            print(time.strftime("%H:%M"), st["job_id"], s, flush=True)
            if s in ("DONE", "JobStatus.DONE"):
                break
            if s in ("ERROR", "CANCELLED", "JobStatus.ERROR", "JobStatus.CANCELLED"):
                sys.exit(f"job ended: {s}")
            time.sleep(60)
        res = job.result()
        circs, h = load()
        rows = []
        for c, r in zip(circs, res):
            rows.append({"name": c.name, "cregs": [cr.name for cr in c.cregs], "counts": r.join_data().get_counts()})
        meta = {"job_id": st["job_id"], "backend": BACKEND, "plan_sha256": h, "shots": SHOTS, "metrics": job.metrics(), "circuits": rows}
        p = out("processed", "dd_job_submission", f"raw_download_{st['job_id']}.json")
        p.write_text(json.dumps(meta, default=str))
        print("saved", p)
        return
    circs, h = load()
    est = len(circs) * SHOTS * US_PER_SHOT
    print(f"plan sha256 {h[:16]}..., circuits {len(circs)}, shots {SHOTS}, estimated QPU {est:.0f} s")
    svc = service(a.account)
    u = svc.usage()
    rem = u.get("usage_remaining_seconds")
    print(f"account usage: consumed {u.get('usage_consumed_seconds')} s, remaining {rem} s (need >= {MIN_REMAINING:.0f} s)")
    bk = svc.backend(BACKEND)
    print("backend", bk.name, "operational", bk.status().operational, "pending", bk.status().pending_jobs)
    if not a.submit:
        return
    if state.exists():
        sys.exit(f"{state} exists: a job was already submitted; use --fetch (never submit twice)")
    if rem is None or rem < MIN_REMAINING:
        sys.exit(f"not enough quota: {rem} s < {MIN_REMAINING:.0f} s; nothing submitted")
    sampler = SamplerV2(mode=bk)
    sampler.options.default_shots = SHOTS
    sampler.options.max_execution_time = int(min(rem - 5, 590))
    sampler.options.environment.job_tags = ["paper-I", "kingston-DD", h[:12]]
    job = sampler.run(circs)
    state.write_text(json.dumps({"job_id": job.job_id(), "account": a.account, "plan_sha256": h,
                                 "submitted": time.strftime("%Y-%m-%d %H:%M:%S")}))
    print("JOB ID:", job.job_id(), f"(saved in {state})")


if __name__ == "__main__":
    main()
