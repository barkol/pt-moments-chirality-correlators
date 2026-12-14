# Verification

The repository was copied as an archive to a fresh directory on a Linux workstation (24 cores, 94 GB RAM) that had
never held any of its files. A new conda environment was created there from `environment.yml` (Python 3.12.13,
numpy 2.2.2, scipy 1.17.1, matplotlib 3.10.9, python-flint 0.9.0, qiskit 2.4.1, qiskit-aer 0.17.2, sympy 1.14.0,
MOSEK 11.1.11; OpenBLAS 0.3.28; TeX Live 2022). Every command was run from the repository root with
`REPRO_OUTPUT` set, so no archived file was touched. `code/compare_with_archive.py` compared every output with the
archived file; the numbers below are from its report and from the logs.

## Quick path: `bash reproduce.sh`

All 44 steps finished with exit code 0; total run time about 15 min (913 s, with one heavy job sharing the machine). Four steps failed in the first pass and were fixed before this record: a missing `sympy` in `environment.yml`, a missing output directory in `reproduce.sh`, an exact comparison of a re-rounded certificate that is not portable across BLAS builds (now: verify the new certificate), and `two_qubit_bounds.py`, which inverted a singular matrix for two product terms (the adjugate is now computed from cofactors; the log is unchanged).

| item | result | archived / paper value | status |
|---|---|---|---|
| qubit-qutrit bound on C3 (`verify_certificate_C3_2x3.py`) | PASS, delta = 1.0004e-6 (same exact rational) | 1.0004e-6 | pass |
| qubit-qutrit bound on C4 (`verify_certificate_C4_2x3.py`) | PASS, delta' = 9.528e-8 | < 9.53e-8 | pass |
| two-qutrit bound on C3 (`verify_certificate_C3_3x3_sym.py`) | PASS, delta_3 = 2.2477e-5 | < 2.25e-5 | pass |
| corrupted certificates (`negative_controls.py`) | all rejected (gamma lowered; negative multiplier) | rejected | pass |
| rounding the stored SDP solution again (no MOSEK) | certificate with the same gamma = 22222223513/2e11 and 80 blocks, verification PASS, delta = 1.0004e-6; the integer factors differ from the archived file because they come from floating-point eigendecompositions, which differ between BLAS builds (on the authors' machine the file is bit-identical) | bit-identical on the original machine | pass |
| two-qubit bounds, identities, D form, proof steps 2x3, PPT states, det T sign, reduction 3x3, pseudo-pure grid, 2xN tables, structured ensembles | every number agrees with the archived logs to <= 1.2e-16 (reduction: optimiser values to 1e-10); max \|C3\| = 8.230e-3 (Horodecki 3x3), C_k = 0 (2x4, Tiles); 3.83 % of 2e5 states with det T > 0 | as archived | pass |
| separable 2x3 maximisation, 20 trials per n | 27\|C4\| = 36\|C3\| = 1.000000000000 at n = 3 | 1.000000000000005 / 1.0000000000000104 (3000 trials) | pass |
| criteria Monte Carlo 2x2 (9 ensembles x 1e6) | tables identical: 7.2, 60.2, 52.9, 13.4 % | identical | pass |
| family thresholds, joint criterion summary, 2x3 tables | identical (family thresholds to 2e-16): 0.417, 0.423, 0.580, 0.584, 0.454 | identical | pass |
| localizing-matrix summaries, tests, permutation words, witness | identical; the three-copy witness is returned with the opposite overall sign (an eigenvector), same N | identical | pass |
| DD plan rebuilt offline from the run without DD | plan hashes 3b62770c2e8ef10d (no DD) and 150580f13fadd1d4 (DD, = `plan_DD.json`); 93.0 % of idle time covered | as submitted | pass |
| DD test plan rebuilt offline | identical to the submitted plan | identical | pass |
| test of DD, B = 1000 (`analyse_dd_ab_test.py`) | all reported quantities agree; one maximum-likelihood fit at the boundary theta = 0 (product state, arm B) converged to 0.0 deg instead of 0.99 deg, which moves the arm-B mean \|Delta N\| of the family from 0.0064 to 0.0051 (statistical sigma 0.009) | 0.0064 | pass (optimiser at the boundary) |
| synthetic tests of the DD-test analysis | agree to <= 6.5e-6 deg in fitted angles | | pass |
| hardware numbers of the paper (`paper_numbers_hardware.py --check`) on the re-run data layer | 52 of 52 values agree with the paper | paper | pass |
| three-copy demonstration | `results.json` to 4.6e-15, `tables.md` identical: C3 = -0.401 +- 0.017 +- 0.019 +- 0.020, z = 5.5/6.3/7.5/8.0, 4.95/5.21/5.43 | identical | pass |
| run without DD, leave-one-out estimators with B = 20 | runs | | pass |
| figure data (`*_data.py --recompute`) | `fig4_three_copy_advantage.npz` identical, other caches to <= 1.4e-15 | identical | pass |
| figures | the five paper figures and the 15 data figures of `docs/` rendered at 100 dpi: 0 differing pixels from the files in the repository; the three circuit diagrams (`docs/figures/circuit_mu*.pdf`) differ in size because the older TeX Live has an older `quantikz` | identical | pass (circuits: TeX version) |

## Optional heavy paths

| item | result | archived / paper value | time | status |
|---|---|---|---|---|
| `heavy_compare_B1000`: comparison of the runs without and with DD from the stored bootstrap replicas | every number of `K0`/`K1` `{loo, ng, control, summary, additions}.json` and `comparison.json` agrees to <= 2.1e-9 (optimiser round-off) | archive | 1479 s | pass |
| `heavy_cert_C3_2x3_sdp`: semidefinite program of the qubit-qutrit C3 certificate (MOSEK) | optimal, 9 gamma = 1 + 5.8e-8; rounded and verified: PASS, gamma = 22222223513/2e11, delta = 1.0004e-6 | 9 gamma = 1 + 5.8e-8, delta = 1.0004e-6 | 437 s | pass |
| `heavy_D_form` (single-threaded BLAS): D form and pseudo-pure bound | parts (1)-(3a) identical to the archive; part (3b), a local SLSQP search over all PPT 2 x d states with fixed I2 and I3, reaches max \|C3\|/bound = 1.0000004 (d = 2), 1.0000007 (d = 3), 1.0000010 (d = 4), 1.0000011 (d = 5), above the script's tolerance 1 + 1e-6 for d = 4, 5, so the script reports FAIL | 1.00000083 / 1.00000098 for d = 4, 5 | 4921 s | open: excess of order 1e-6, at the level of the equality-constraint residuals of the local optimiser |

## Checksums

`sha256sum -c MANIFEST.sha256` on the fresh copy: all files OK.
