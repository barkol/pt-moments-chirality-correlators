#!/usr/bin/env python
"""Sign of the Werner-state false alarms of C3 and C4 in the bootstrap replicas (section "Werner states" of the paper).

For every bootstrap replica stored by the Werner analysis of compare_noDD_DD.py (moments_estimators.werner_analysis_loo;
file werner_boot_ckpt.pkl, the band C_k(p) on the grid p = 0, 0.01, ..., 1) we ask whether the separable range
p <= 1/3 contains a value above +threshold, below -threshold, or both (threshold 1/36 for C3, 1/27 for C4), and we
summarise C_k(p = 0). Paper numbers (run with DD, product-tuple calibration): 40 % of the replicas show a false alarm
of C3, 36 % with C3 > 1/36 only, 3 % with C3 < -1/36 only; C3(0) = 0.023 +- 0.014 with DD and -0.056 +- 0.014 without.

Usage (from the repository root):  python code/hardware/werner_false_alarm_sign.py
Reads data/processed/comparison_noDD_DD/{K0,K1}/werner_boot_ckpt.pkl (K0 = run without DD, K1 = run with DD), writes
data/processed/comparison_noDD_DD/werner_false_alarm_sign.json (or the same path under $REPRO_OUTPUT). Read only, < 10 s.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/
from repo_paths import inp, out  # noqa: E402

P = np.round(np.linspace(0, 1, 1001), 6)[np.arange(0, 1001, 10)]   # the band grid: every 0.01 in p
SEPARABLE = P <= 1 / 3 + 1e-12
THRESHOLDS = (("C3", 1 / 36), ("C4", 1 / 27))
RUNS = {"K0": "run without DD (davcatil7guc73celmfg)", "K1": "run with DD (davrueql7guc73cfdvu0)"}


def summarise(path):
    reps = pickle.load(open(path, "rb"))["reps"]
    res = {}
    for method in reps[0]:
        for q, thr in THRESHOLDS:
            fa_flag = np.array([len(r[method]["summ"]["false_alarm_" + q]) > 0 for r in reps])
            band = np.array([r[method]["band"][q] for r in reps])[:, SEPARABLE]
            pos = (band > thr).any(1)
            neg = (band < -thr).any(1)
            c0 = np.array([r[method]["band"][q][0] for r in reps])
            res[f"{method}/{q}"] = dict(
                B=len(reps), P_false_alarm_summary=float(fa_flag.mean()), P_false_alarm_band=float((pos | neg).mean()),
                P_only_positive=float((pos & ~neg).mean()), P_only_negative=float((neg & ~pos).mean()),
                P_both=float((pos & neg).mean()), C_p0_mean=float(c0.mean()), C_p0_sd=float(c0.std()),
                P_C_p0_above_threshold=float((c0 > thr).mean()),
                max_band_separable=float(band.max()), min_band_separable=float(band.min()))
    return res


def main():
    result = {}
    for run, desc in RUNS.items():
        f = inp("processed", "comparison_noDD_DD", run, "werner_boot_ckpt.pkl")
        result[run] = dict(description=desc, **summarise(f))
    of = out("processed", "comparison_noDD_DD", "werner_false_alarm_sign.json")
    json.dump(result, open(of, "w"), indent=1)
    print(json.dumps(result, indent=1))
    print("written", of)


if __name__ == "__main__":
    main()
