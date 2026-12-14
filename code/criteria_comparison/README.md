# Comparison of moment-based entanglement criteria

Code of the sections "Criteria", "Monte Carlo protocol", "Two qubits", "Optimal three-copy criterion",
"Pseudo-pure family and robustness", "Qubit-qutrit states" and "Requirements for hardware" of
`docs/additional_results.pdf`, and of the three-copy advantage (gap between `|C3| > 1/36` and `p3-OPPT`) in the paper.
All outputs are in `data/criteria_comparison/`. Run the scripts from the repository root.

| script | output | runtime (28 cores) |
|---|---|---|
| `criteria.py` | criteria (p3-PPT, D3, p3-OPPT, C3, D4, p4-OPPT, C4) and random-state ensembles (module) | |
| `tests.py` | `tests.log` (unit tests, incl. table I of Yu, Imai, Guehne for 1e6 HS states) | ~1 min |
| `mc_2x2.py` | `mc2x2/<ensemble>/part_*.npz`, `mc2x2_counts.json` (9 ensembles x 1e6 two-qubit states; only part 0 of each ensemble is stored, it is used by `run_joint.py`) | ~1 min |
| `tables_2x2.py` | `tables_mc2x2.json`, `tables_mc2x2.md` | seconds |
| `mc_2x3.py` | `mc2x3/<ensemble>/part_*.npz`, `mc2x3_counts.json` (8 ensembles x 1e5 qubit-qutrit states) | ~11 min, resumable |
| `tables_2x3.py` | `tables_mc2x3.json`, `tables_mc2x3.md` | seconds |
| `joint_criterion.py`, `run_joint.py` | `joint.jsonl` (optimal criterion from (mu2, mu3, I3), 6 x 150 states + controls) | ~1 h, resumable |
| `joint_summary.py` | `joint_summary.json` | seconds |
| `verify_joint.py` | `joint_verification.json` (repeat of 24 detections with 60 starts, 6 product terms) | ~10 min |
| `max_C3_C4.py` | `max_C3_C4.json` (max C3, C4 over all two-qubit states) | ~1 min |
| `family_2x2.py` | `family.npz`, `family_results.json` (thresholds q*(theta) with amplitude damping; shot and calibration requirements) | ~5 min |
| `family_2x3.py` | `family23.json` (qubit-qutrit family thresholds) | ~2 min |
| `family_thresholds.py` | `family_thresholds.json` (exact thresholds at sin(theta) = 0.70; checks of the pseudo-pure bound) | ~20 s |

The random seeds are fixed (see `criteria.seed_crc`); a re-run reproduces the stored Monte Carlo parts bit for bit.
