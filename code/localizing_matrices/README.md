# Localizing matrices

Code of the subsection "Localizing matrices" of `docs/additional_results.pdf` (section 5 of the paper, "beyond scalar
invariants"). `ncl.py` builds the Gram (localizing) matrices G[P, Q] = Tr(u_i P u_j Q) with u in {1, rho, Omega, Lambda}
(NCL3 = all three-copy matrices, NCL4 = all matrices up to four copies); `invariants.py` evaluates the permutation
invariants Tr[(P_sigma x P_tau) rho^{xk}]; `fibre.py` and `separable_max.py` search for separable states with given
invariants and maximise linear functionals of the invariants over separable states; `other_criteria.py` contains further
invariant criteria used in the Monte Carlo of `observable_2x3/`. Outputs are in `data/localizing_matrices/`.
Run the scripts from the repository root.

| script | output (data/localizing_matrices/...) | runtime (28 cores) |
|---|---|---|
| `chiral_advantage/tests.py` | `chiral_advantage/tests.log` (equation for G - G-bar = (C3/2) E_22, coincidence with the matrices of Scala and Sarbicki) | ~1 min |
| `chiral_advantage/mc_chiral.py 2x3 24`, `... 2x2 24` | Monte Carlo parts (not stored; ~2 h for 2x3) | resumable |
| `chiral_advantage/analysis.py 2x3`, `... 2x2` | `chiral_advantage/results_<dim>.json`, `tables_<dim>.md` (tables of G, G-bar, C_k beyond p_k-OPPT) | needs the parts |
| `chiral_advantage/cluster_gate.py <dim>` | `chiral_advantage/gate_<dim>.json` (reproduction between two independent runs) | needs both sets of parts |
| `chiral_advantage/threshold_sensitivity.py` | `chiral_advantage/threshold_sensitivity.log` | needs the parts |
| `chiral_advantage/family_sym.py`, `family_oppt.py` | `chiral_advantage/family_sym.json`, `family_oppt.json` (pseudo-pure family thresholds) | minutes |
| `chiral_advantage/paper_numbers.py` | `chiral_advantage/paper_numbers.json` (numbers quoted in the documents) | needs the parts |
| `observable_2x3/mc_ncl.py 2x3 200000 10000 24` | Monte Carlo parts (not stored) | hours, resumable |
| `observable_2x3/tables.py <dim>` | `observable_2x3/tables_<dim>.json`, `.md` | needs the parts |
| `observable_2x3/tests_ncl.py`, `tests_invariants.py` | `tests_ncl.log`, `invariants_table.json` | minutes |
| `observable_2x3/family_scan.py`, `family_window.py` | `family_scan.npz`, `family_window.json` | compute-if-missing |
| `observable_2x3/witness.py`, `witness3.py`, `best_witness.py` | `witness.json`, `witness3.json`, `best.json` (shots for fixed witnesses) | minutes (best: needs the parts) |
| `observable_2x3/ceiling.py 4 40 30 10 24`, `ceiling_refine.py`, `ceiling_summary.py` | `ceiling_k4*.jsonl`, `ceiling_k4_targets.npz`, `ceiling_k4_summary.json` (separable states with the same four-copy invariants) | hours, resumable |
| `observable_2x3/k3.py`, `permutation_words.py`, `test_max.py`, `verify.py`, `test_fibre.py` | `k3.json`, `permutation_words.json`, `test_max.json`, `verification.json` | minutes |
| `observable_ablation/comparison_scala_sarbicki.py`, `ablation_ncl3.py` | `observable_ablation/*.log` | ~1 min |

The Monte Carlo parts of the two runs (about 0.3 GB) are not stored; their summaries (`results_<dim>.json`, `tables_<dim>.json`)
and the sampled states needed by the fibre search (`ceiling_k4_targets.npz`) are.
