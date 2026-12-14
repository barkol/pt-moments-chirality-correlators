# Partial-transpose moments as spin-chirality correlators: data and code

P. Tulewicz, K. Bartkiewicz, F. Nori, "Partial-transpose moments as spin-chirality correlators".
Repository: https://github.com/barkol/pt-moments-chirality-correlators.
Companion paper: K. Bartkiewicz, P. Tulewicz, F. Nori, "Icosahedral symmetry and separability of a bound entangled
two-qutrit family certified on a superconducting processor", submitted (https://github.com/barkol/icosahedral-bound-entanglement).

The repository holds everything needed to check the numbers and figures of the paper:

* the measured counts of the three IBM Quantum jobs, with the transpiled circuits, the circuit plans, the calibration
  snapshots and the backend target snapshots;
* the estimators and their archived outputs;
* the computer-assisted certificates of the separable bounds, each with an independent exact-arithmetic verifier;
* the Monte Carlo data of the criteria comparison and of the localizing-matrix study;
* the code and cached data of every figure;
* two documents with the extended derivations and the additional results that accompany the paper
  (`docs/extended_derivations.pdf`, `docs/additional_results.pdf`).

`reproduce.sh` re-runs the key computations from a fresh copy and compares every output with the archived file.
`VERIFICATION.md` records such a run. `MANIFEST.sha256` lists the SHA-256 checksum of every file
(`sha256sum -c MANIFEST.sha256`).

## Layout

```
code/                         analysis code (MIT)
  repo_paths.py               data locations; every script reads data/ directly (see "Outputs")
  compare_with_archive.py     compares re-run outputs with the archived files
  hardware/                   circuit plans, dynamical decoupling (DD), estimators, comparison of the runs, DD test
  three_copy_demo/            three-copy demonstration on the hardware data
  theory/certificates/        semidefinite programs, rounding, exact verifiers of the separable bounds
  theory/checks/              numerical checks of the derivations (identities, proof steps, PPT states, ...)
  theory/numerics_2xN/        separable 2xN and higher-dimensional maximisations
  theory/pseudo_pure_bound/   pseudo-pure bound and its adversarial test
  theory/reduction_3x3/       checks of the two-qutrit reduction
  theory/max_c_sep_2x3/       numerical maximisation of |C3|, |C4| over separable qubit-qutrit states
  theory/chirality_landscape/ random-state cloud and extremal states of figure 2
  criteria_comparison/        Monte Carlo comparison of three-copy criteria, two-qubit family thresholds
  localizing_matrices/        localizing-matrix study (chiral advantage, 2x3 observables, ablation)
  vendor/toptoffoli/          circuit-optimisation package used to build the circuit plans
data/                         data (CC BY 4.0)
  hardware/<job id>/          counts, transpiled circuits (QPY), plans, calibration and target snapshots
  processed/                  estimator outputs (comparison_noDD_DD, noDD_estimators, dd_ab_test, ng23_dd,
                              hardware_figure_layer, comparison_synthetic_test), incl. bootstrap checkpoints (B = 1000)
  certificate_C3_2x3/, certificate_C4_2x3/, certificate_C3_3x3_sym/   certificates, SDP solutions, logs
  theory_checks/, numerics_2xN/, pseudo_pure_bound/, reduction_3x3/, max_c_sep_2x3/, chirality_landscape/
  criteria_comparison/, localizing_matrices/, three_copy_demo/
  tables/                     CSV data of the figures and tables in docs/
figures/                      figure scripts (data layer *_data.py, drawing *_draw.py), figures/data/*.npz caches,
                              the five paper figures (fig1_landscape.pdf ... fig5_hardware.pdf), figures/docs/ for docs/figures
docs/                         extended_derivations.tex/.pdf, additional_results.tex/.pdf, docs/figures/
reproduce.sh                  quick reproduction and optional heavy paths
```

## Software

`environment.yml` / `requirements.txt`: Python 3.12, numpy 2.2.2, scipy 1.17.1, matplotlib 3.10.9, python-flint 0.9.0,
qiskit 2.4.1, qiskit-aer 0.17.2, qiskit-ibm-runtime 0.46.1. The certificate verifiers need only numpy and python-flint.
Re-solving the semidefinite programs of the certificates needs MOSEK 11 (licence required; free academic licences exist),
up to about 20 GB of RAM; the stored SDP solutions can be rounded again without MOSEK, which reproduces the certificates
bit for bit. The figures need a LaTeX installation (matplotlib `text.usetex`, `dvipng`; `pdflatex` with `quantikz` for the
circuit diagrams). Figure 1 is composed from two stored Blender renders; re-rendering them (Blender 4.5) is optional.
No script contacts IBM Quantum except `code/hardware/submit_dd_job.py` and the online modes of the plan builders, which
are kept to document how the jobs were submitted and are not needed to analyse the data.

## Quick start

```bash
conda env create -f environment.yml && conda activate pt-moments-chirality-correlators
bash reproduce.sh                       # quick path, about 15 min on 24 cores; outputs in reproduce_output/
bash reproduce.sh list                  # list of steps, including the optional heavy_* paths
bash reproduce.sh heavy_compare_B1000   # e.g. the full B = 1000 hardware comparison (about 20 min)
```

## Outputs

Every script reads the archived inputs from `data/` (and `figures/data/`) and writes its results to the same relative
location. With the environment variable `REPRO_OUTPUT=<dir>` all writes go to `<dir>` instead, so the archive is never
overwritten; `reproduce.sh` always sets it (default `reproduce_output/`) and then runs
`python code/compare_with_archive.py <dir>`, which compares every re-run file with the archived one
(JSON leaves, NPZ arrays, numbers in logs and tables). Long computations write checkpoints and resume after an interruption;
`reproduce.sh` also skips steps that already finished (`FORCE=1` repeats them).

Bootstrap and point estimates: the weights of the maximum-likelihood fits of the hardware analysis are bootstrap standard
deviations, so the point estimates (mean |Delta N|, f_k, lower bounds) depend slightly on the number B of bootstrap
replicas, not only the intervals. All numbers of the paper use B = 1000 with the fixed seeds in the code; the stored
replicas reproduce them exactly (`heavy_compare_B1000`). A fresh run with fewer replicas (`heavy_compare_B20`, B = 20) agrees
to about the third decimal. The quick path checks the hardware numbers from the archived B = 1000 outputs.

## Hardware jobs

| job id | backend | date (UTC) | circuits | shots per circuit | QPU time | DD |
|---|---|---|---|---|---|---|
| `davrueql7guc73cfdvu0` | ibm_kingston (Heron, 156 qubits) | 2026-10-02 | 253 | 7500 | 512 s | staggered XY4 in every idle window >= 256 ns (93.0 % of the idle time of the active qubits) |
| `davcatil7guc73celmfg` | ibm_kingston | 2026-10-01 | 226 | 7500 | 457 s | none |
| `davona84oijs73e7ufdg` | ibm_kingston | 2026-10-02 | 114 (52 qubit-qutrit circuits without DD, the same 52 with DD, readout circuits) | 1000-12000 | 99 s | second arm only |

Runtime options: runtime DD off, twirling off; the DD sequences were inserted into the ISA circuits by
`code/hardware/dd_ab_test.py` (`add_dd`). The DD job reuses bit for bit the transpiled circuits, layouts and measurement
maps of the run without DD and adds 27 circuits (two extra product states, a routing-free control state, readout circuits
of the data qubits). It was submitted by P. Tulewicz with `code/hardware/submit_dd_job.py`; her download is
`raw_download_by_PT_davrueql7guc73cfdvu0.json` and the converted file used by the analysis is
`counts_davrueql7guc73cfdvu0.json` (identical counts). IBM Quantum job results can be retrieved only by members of the
submitting instance, so the files in `data/hardware/` are the data of record.

Files per job (`data/hardware/<job id>/`):
* `counts_<job>.json`: `circuits[i] = {name, counts}`, counts keyed by measured bit strings (qiskit order: the rightmost
  character is classical bit 0), header with the plan hash, creation time, usage and software versions;
* `transpiled_circuits_*.qpy`: the ISA circuits as submitted (`qiskit.qpy.load`), in the order of the plan;
* `plan_*.json`: for every circuit its name, role (state, moment, calibration, readout), state label and parameters,
  physical layout, final index layout, measurement map, ideal value and number of two-qubit gates, and the canonical plan
  hash (covers circuits, shots and design); `build_plan_DD.py --dry-run --offline` and `dd_ab_test.py --dry-run --offline`
  rebuild the plans and check the hashes;
* `calibration_ibm_kingston_at_submission.json`: backend properties of the used qubits and pairs at submission;
* `backend_target_snapshot_*.pkl` (+ `.meta.json`): pickled `qiskit.transpiler.Target` used for the DD timing.

Circuit labels and roles inside the plans and counts files (e.g. role `kal` = calibration, block `rdzen` = core circuits,
`dodatek` = added circuits) are part of the hashed records and are kept as submitted.

## Paper item -> command -> output

Commands are run from the repository root with `python` from `environment.yml`. Times are for a 24-core workstation.
"Archived output" is the file under `data/` (or `figures/`) whose numbers are quoted; a re-run with `REPRO_OUTPUT` writes
the same file there.

### Sections 2-4: moments, chirality decomposition, separable bounds; appendices

| paper item | command | archived output | time |
|---|---|---|---|
| C3 = (3/4) det T (equation (10)), C4 = (3/4) det T + (1/4) r^T cof(T) s | `python code/theory/checks/identities_C3_C4.py` | `data/theory_checks/identities_C3_C4.log` | 1 s |
| two-qubit bounds \|C3\| <= 1/36, \|C4\| <= 1/27 (equations (11)-(13)), extremal states rho_+- (36 C3 = 27 C4 = +-1), C_k = 0 on mixtures of two product states, four-copy ensemble sum (appendix B) | `python code/theory/checks/two_qubit_bounds.py` | `data/theory_checks/two_qubit_bounds.log` | 10 s |
| D form C3 = Tr D^3/4, C4 = Tr(P D^3)/2 for 2 x d, ensemble identities, extremal states in 2 x N and 3 x 3 | `python code/theory/checks/identities_2x3_2xN.py` | `data/theory_checks/identities_2x3_2xN.log` | 2 s |
| qubit-qutrit proof steps (43 tests) | `python code/theory/checks/proof_steps_2x3.py` (`--from-scratch` recomputes the cached optimisations, > 50 min) | `data/theory_checks/proof_steps_2x3.log`, `proof_steps_2x3_cache.json` | 2 s |
| qubit-qutrit bound on C3: \|C3\| <= 1/36 + delta, delta = 1.0004e-6 (exact rational) | `python code/theory/certificates/verify_certificate_C3_2x3.py` | `data/certificate_C3_2x3/verify.log`; certificate `cert_g5.npz` | 2 s |
| qubit-qutrit bound on C4: delta' < 9.53e-8 | `python code/theory/certificates/verify_certificate_C4_2x3.py` | `data/certificate_C4_2x3/verify_C4.log` | 2 s |
| two-qutrit bound on C3: delta_3 < 2.25e-5 | `python code/theory/certificates/verify_certificate_C3_3x3_sym.py` | `data/certificate_C3_3x3_sym/verify_sym.log` | 4 s |
| corrupted certificates are rejected (gamma lowered to 0.111, 0.0739, 0.027; negative multiplier) | `python code/theory/certificates/negative_controls.py` | `data/certificate_*/negative_controls.log` | 20 s |
| certificates from the stored SDP solutions (no MOSEK), bit-identical | `python code/theory/certificates/round_certificate.py data/certificate_C3_2x3/sdp_solution_degree5.pkl <out>.npz 56` (likewise for the C4 and 3x3 solutions) | `cert_*.npz` | 10 s each |
| solver values of gamma; lower degrees insufficient | `python code/theory/certificates/print_sdp_gamma.py`; `data/certificate_*/sdp_*degree5.log`, `data/reduction_3x3/hierarchy_36gamma.json` | stdout | 5 s |
| re-solving the semidefinite programs (MOSEK) | `python code/theory/certificates/solve_sdp_C3_2x3.py 5 log 1e-11`; `solve_sdp_C4_2x3.py 5 log 1e-11 8`; `solve_sdp_C3_3x3_sym.py 5 3 log 5` | `data/certificate_*/sdp_solution_*.pkl`, `sdp_*.log` | 7 min / 13 min / 3.6 h |
| two-qutrit reduction, 72 s_3(d) = 54 s_4(d) = 1 | `python code/theory/reduction_3x3/check_reduction.py`; `python code/theory/numerics_2xN/make_tables.py` (full sweeps: `sweep_separable.py 24 300`, `sweep_ppt.py 24 40`, hours, resumable) | `data/reduction_3x3/`, `data/numerics_2xN/tables.md` | 30 s / 3 s |
| structured ensembles (MUB, SIC, spin coherent) stay below the bounds | `python code/theory/numerics_2xN/structured_candidates.py` | `data/numerics_2xN/structured_candidates.log` | 4 s |
| separable qubit-qutrit maximum 27\|C4\| = 1.000000000000005, 36\|C3\| = 1.0000000000000104 (n = 3 product terms; 3000 Nelder-Mead runs per n = 2..6) | `python code/theory/max_c_sep_2x3/find_max_c_sep_2x3.py --workers 24` (resumable, about 2 h); quick: `--trials 20 --chunk 5` | `data/max_c_sep_2x3/max_c_sep_2x3.json`, `max_c_sep_2x3_run.log` | 3 min (quick) |
| PPT entangled states: -8.3e-3 < C3 < 0 and -5.5e-3 < C4 < 0 for the Horodecki 3x3 states, C_k = 0 for the Horodecki 2x4 states and the Tiles state | `python code/theory/checks/ppt_states_ck.py` | `data/theory_checks/ppt_states_ck.json` | 10 s |
| det T > 0 for about 4 % of the entangled Hilbert-Schmidt states (3.83 % of 2e5) | `python code/theory/checks/detT_sign_hilbert_schmidt.py` | `data/theory_checks/detT_sign_hilbert_schmidt.log` | 5 s |
| C_k = mu_k - I_k for an arbitrary d_A x d_B state | `code/hardware/moments_estimators.py: moments_of(rho, dA, dB, kmax)`; `code/theory/max_c_sep_2x3/find_max_c_sep_2x3.py: C_k(rho, k)` | | |

### Section 5: operational advantage at three copies

| paper item | command | archived output | time |
|---|---|---|---|
| pseudo-pure bound (equation (14)), 3q(1-q)^2/(4 d^2), equality states | `python code/theory/pseudo_pure_bound/pseudo_pure_bound.py grid`; `python code/theory/checks/D_form_and_pseudo_pure.py` (about 25 min) | `data/pseudo_pure_bound/grid.log`, `data/theory_checks/D_form_and_pseudo_pure.log` | 10 s |
| adversarial search over PPT states with fixed I2, I3 | `python code/theory/pseudo_pure_bound/adversarial_table.py` (table from stored runs; full run `bash code/theory/pseudo_pure_bound/run_adversary.sh`, resumable) | `data/pseudo_pure_bound/adversarial_table.md` | 1 s |
| Monte Carlo of criteria, 9 ensembles x 1e6 two-qubit states: 7.2 %, 60.2 %, 52.9 %, 13.4 % (figure 4b) | `python code/criteria_comparison/mc_2x2.py && python code/criteria_comparison/tables_2x2.py` | `data/criteria_comparison/tables_mc2x2.json`, `.md` | 1 min |
| 8e5 qubit-qutrit states, no C4 detection outside the four-copy OPPT | `python code/criteria_comparison/mc_2x3.py` (11 min, resumable) + `tables_2x3.py` | `data/criteria_comparison/tables_mc2x3.json` | 11 min |
| optimal criterion from (mu2, mu3, I3): 150 states, about 67 % of Hilbert-Schmidt states | `python code/criteria_comparison/run_joint.py` (about 1 h, resumable) + `joint_summary.py`; check `verify_joint.py` | `data/criteria_comparison/joint.jsonl`, `joint_summary.json`, `joint_verification.json` | 1 s (summary) |
| family thresholds at sin(theta) = 0.70: 0.4167 (entanglement), 0.4228 (C3), 0.5796 (p3-OPPT), 0.5841 (p3-PPT), 0.4540 (C4) | `python code/criteria_comparison/family_thresholds.py` | `data/criteria_comparison/family_thresholds.json` | 20 s |
| tomographic tests on the same 1e6 Hilbert-Schmidt states: \|\|T\|\|_1 > 1 detects 72.1 % of the entangled states and every state detected by C3 < -1/36 (48.7 %) | `python code/criteria_comparison/hs_fractions_detT_T1.py` | `data/criteria_comparison/hs_fractions_detT_T1.json` | 10 s |
| window of q, margin 0.019, 2.4e5 shots, 4 % calibration error (figure 4a) | `python code/criteria_comparison/family_2x2.py` (`family_2x3.py` for 2 x 3) | `data/criteria_comparison/family.npz`, `family_results.json`, `family23.json` | 5 min |
| maxima of C3 and C4, tests of the criteria | `python code/criteria_comparison/max_C3_C4.py`; `python code/criteria_comparison/tests.py` | `data/criteria_comparison/max_C3_C4.json`, `tests.log` | 1 min each |
| three-copy hardware demonstration: C3 = -0.401 +- 0.017 +- 0.019 +- 0.020, z scores 5.5/6.3/7.5/8.0, 8.8/4.4, 4.5/5.2, 2.2-3.2, 4.95/5.21/5.43 (figure 4c-e) | `python code/three_copy_demo/three_copy_analysis.py && python code/three_copy_demo/three_copy_tables.py` (`--recompute-bootstrap`: 20 min) | `data/three_copy_demo/results.json`, `window_C3.npz`, `tables.md` | 30 s |
| beyond scalar invariants (localizing matrices): 30 of 40 states, 94-100 %, 99.7 %, 65-100 % | see `code/localizing_matrices/README.md`; summaries: `python code/localizing_matrices/observable_2x3/ceiling_summary.py`, `chiral_advantage/tests.py`, `observable_2x3/permutation_words.py`, `observable_2x3/witness3.py`, `observable_ablation/comparison_scala_sarbicki.py` | `data/localizing_matrices/**` | 1 min |

### Section 6: experiment

| paper item | command | archived output | time |
|---|---|---|---|
| every hardware number of sections 5-6 and of the abstract, checked against the paper (52 values: mean absolute errors 0.011 / 0.004 with DD and 0.004 / 0.010 without, psi(0) 0.000 [0.000, 0.056], chi2 34.8/3, model-free bounds 0.385 and 0.009, Werner thresholds p > 0.379 +- 0.058 (C4) and 0.421 +- 0.041 (C3), false alarms 40 %, 36 % / 3 %, DD reduction by 11 standard deviations, 253 x 7500 shots, 512 / 457 s, 93 %, 256 ns, ...) | `python code/hardware/paper_numbers_hardware.py --check` | printed table | 1 s |
| comparison of the runs without DD (K0) and with DD (K1): f_k, pseudo-pure MLE with in-family leave-one-out calibration, Newton-Girard and model-free bounds, control states, Werner reconstruction, additions of the DD run | `python code/hardware/compare_noDD_DD.py -B 1000` (reuses the stored bootstrap replicas; `reproduce.sh heavy_compare_B1000`) | `data/processed/comparison_noDD_DD/{K0,K1}/{loo,ng,control,summary,additions}.json`, `COMPARISON.md` | 20 min |
| data layer of figure 5 and of the hardware numbers | `python code/hardware/hardware_figure_numbers.py` | `data/processed/hardware_figure_layer/{dd_numbers.json, hardware_results_dd.npz}` | 30 s |
| medians over the qubits and CZ pairs used by the main job: T1 = 229 us, T2 = 144 us, readout error 0.60 %, CZ error 0.17 % | `python code/hardware/calibration_medians.py` | `data/processed/calibration_medians/calibration_medians_davrueql7guc73cfdvu0.json` | 5 s |
| C3 false alarms on Werner states below p = 1/3: sign split 36 % / 3 %, C3(0) | `python code/hardware/werner_false_alarm_sign.py` | `data/processed/comparison_noDD_DD/werner_false_alarm_sign.json` | 10 s |
| test of DD (figure 5f, verdict V2) | `python code/hardware/analyse_dd_ab_test.py -B 1000`; synthetic end-to-end tests `--synthetic null`, `--synthetic effect` | `data/processed/dd_ab_test/analysis_*.json` | 10 s each |
| DD plan: 253 circuits, 93 % of the idle time covered, same two-qubit gate count as without DD | `python code/hardware/build_plan_DD.py --dry-run --offline` (checks the plan hash); DD test plan `python code/hardware/dd_ab_test.py --dry-run --offline` | `data/hardware/davrueql7guc73cfdvu0/plan_DD.json`, `budget.json` | 10 s |
| Newton-Girard reconstruction 2 x 3 with DD, error budget | `python code/hardware/ng23_dd_part.py` | `data/processed/ng23_dd/ng23_dd_part.json` | 11 min |
| estimators of the run without DD (products, leave-one-out, Newton-Girard variants, pseudo-pure), control-state study | `python code/hardware/moments_estimators.py --plan data/hardware/davcatil7guc73celmfg/plan_ibm_kingston.json --results data/hardware/davcatil7guc73celmfg --calibration {products,loo_family,pseudo_pure,ng_variants} -B 1000 --out ...`; `python code/hardware/control_test.py --loo / --select / --evaluate / --bootstrap`; `control_diagnosis.py`; `ng_variants.py --diagnosis`; `ng_scaling.py` | `data/processed/noDD_estimators/*` | about 1 h in total |
| end-to-end synthetic test of the hardware pipeline | `python code/hardware/compare_noDD_DD.py --synthetic -B 100` | `data/processed/comparison_synthetic_test/` | 30-50 min |
| pre-submission simulations of the DD test | `python code/hardware/dd_ab_test.py --simulate -R 32` | `data/processed/dd_ab_test/synthetic/`, `simulate.log` | 20-45 min |

### Figures

| figure | command | output |
|---|---|---|
| all figures of the paper and of `docs/` from the cached data | `PY=python bash figures/make_figures.sh` (about 1 min) | `figures/fig*.pdf`, `docs/figures/*.pdf` |
| figure 1 (Bell-diagonal slice, correlation ellipsoids, Werner thresholds 0.421 +- 0.041 and 0.379 +- 0.058) | `python figures/fig1_landscape_draw.py` (needs GLE; panels (a), (b) from `figures/data/fig1_panel_{a,b}.json`, panel (c) and the layout from `fig1_landscape_layout.py`); data `python figures/fig1_landscape_data.py --recompute`, `python figures/fig1_panel_a_data.py` (needs shapely), `python figures/fig1_panel_b_data.py`; renders that fix the panel sizes `bash figures/fig1_landscape_build.sh --render` (Blender, optional) | `figures/fig1_landscape.pdf`, `figures/data/fig1_landscape.npz`, `fig1_panel_a.json`, `fig1_panel_b.json`, `fig1_layout.json` |
| figure 2 (10^7 random states, 3 x 10^5 drawn per system; circuit) | `python figures/fig2_protocol_draw.py`; full cloud `python code/theory/chirality_landscape/compute_chirality_cache.py` (about 1 h), then `python figures/fig2_protocol_data.py --recompute` | `figures/fig2_protocol.pdf`, `figures/data/fig2_protocol.npz` |
| figure 3 (separable bounds) | `python figures/fig3_chirality_bounds_draw.py` | `figures/fig3_chirality_bounds.pdf` |
| figure 4 (three-copy advantage) | `python figures/fig4_three_copy_advantage_draw.py` | `figures/fig4_three_copy_advantage.pdf` |
| figure 5 (hardware results with DD, controls, Werner thresholds, DD test) | `python figures/fig5_hardware_draw.py` | `figures/fig5_hardware.pdf` |

Each `figures/*_draw.py` reads only the cached data in `figures/data/` (`<name>.npz`, for figure 1 also three JSON files); the matching `*_data.py` rebuilds that file from `data/`
when it is missing or with `--recompute`.

## Provenance

* In metadata fields and logs, absolute paths of the authors' machines were replaced by paths relative to the repository.
  Logs of console output are in English; their numbers are those of the original runs or of re-runs that give the same
  numbers.
* The figure-2 cloud of 10^7 random states is not stored (98 MB); `figures/data/fig2_protocol.npz` holds the points
  drawn and the counts, and `code/theory/chirality_landscape/compute_chirality_cache.py` regenerates the cloud.
* The raw Monte Carlo parts of the localizing-matrix runs (about 180 MB) are not stored; their summaries are in
  `data/localizing_matrices/`, and the analysis scripts that read the parts need a new Monte Carlo run (several hours).
* No account identifiers, tokens or e-mail addresses (other than the corresponding author's institutional address) are
  contained in the repository.

## Known gaps

* The script that wrote `data/processed/comparison_noDD_DD/reproducibility_dd_ab.json` and `details.json` was not stored;
  the files are kept as outputs.
* The two-qubit maximisation with 250-300 random restarts per number of product terms, quoted in
  `docs/extended_derivations.pdf`, and the lower-degree SDP values for C3 on 2 x 3 (9 gamma = 1.275 at degree 3, 9/8 at
  degree 4) have no stored output.
* The full Newton-Girard 2 x 3 run with DD and systematic errors was not completed; the paper uses `ng23_dd_part.py`.

## Licence

Code: MIT (`LICENSE-CODE-MIT.txt`). Data, figures and documents: CC BY 4.0 (`LICENSE-DATA-CC-BY-4.0.txt`). See `LICENSE`.

## Contact

Karol Bartkiewicz, Institute of Spintronics and Quantum Information, Faculty of Physics and Astronomy, Adam Mickiewicz
University, Poznań, Poland, karol.bartkiewicz@amu.edu.pl.
