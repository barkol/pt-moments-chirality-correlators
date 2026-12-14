# Comparison K0 / K1 (measured data)

The same estimator code (code/hardware: moments_estimators, pseudo_pure_mle, ng_variants, control_test), the same logical circuits (core circuit set of the run without DD); extras separately.

| quantity | K0: ibm_kingston without DD | K1: ibm_kingston with DD (XY4) |
|---|---|---|
| jobs | davcatil7guc73celmfg | davrueql7guc73cfdvu0 |
| QPU s (metrics) | 457 | 512 |
| calibration snapshot | 2026-10-01 22:15:52+02:00 | 2026-10-02 15:47:11+02:00 |
| median CZ error (used pairs, snapshot at submission) | 0.0017 | 0.0017 |
| median readout error | 0.0066 | 0.0057 |
| median T1 µs | 230.7556 | 231.0609 |
| median T2 µs | 132.3918 | 144.0512 |
| median CZ error from the target (plan) | – | 0.00180 |
| two-qubit gates of the core (sum n2q / d2q) | 18959 / 14973 | 18959 / 14973 |
| f_k 22_D2 | 0.931 ± 0.002 | 0.933 ± 0.002 |
| f_k 22_I3 | 0.774 ± 0.003 | 0.768 ± 0.003 |
| f_k 22_mu3 | 0.790 ± 0.005 | 0.770 ± 0.005 |
| f_k 22_I4 | 0.631 ± 0.004 | 0.626 ± 0.004 |
| f_k 22_mu4 | 0.699 ± 0.007 | 0.679 ± 0.006 |
| f_k 23_D2 | 0.917 ± 0.002 | 0.931 ± 0.002 |
| f_k 23_I3 | 0.635 ± 0.005 | 0.687 ± 0.005 |
| f_k 23_mu3 | 0.549 ± 0.006 | 0.741 ± 0.008 |
| f_k 23_I4 | 0.383 ± 0.005 | 0.533 ± 0.004 |
| f_k 23_mu4 | 0.416 ± 0.007 | 0.478 ± 0.006 |
| f_k 23_mu5 | 0.189 ± 0.007 | 0.270 ± 0.007 |
| f_k 23_mu6 | 0.036 ± 0.008 | 0.302 ± 0.007 |
| moment rule (ε < 0.25) | 2×2 ['mu3', 'mu4'], 2×3 ['mu3', 'mu4', 'mu5'] | 2×2 ['mu3', 'mu4'], 2×3 ['mu3', 'mu4', 'mu5', 'mu6'] |
| mean abs(ΔN) 22 family (MLE, f LOO) | 0.002 | 0.009 |
| mean abs(ΔN) 22 pseudo-pure LOO | 0.004 | 0.011 |
| χ²/dof 22 pseudo-pure LOO | 3.69 | 2.36 |
| mean abs(ΔN) 22 NG model-free | 0.052 | 0.059 |
| mean abs(C3 − C3 theory), abs(C4 − C4 theory) 22 | 0.026, 0.035 | 0.029, 0.036 |
| control_test.py K0 22: χ²/dof LOO, coverage 95 %, abs(ΔN), A–D | 10.68, 9/14, 0.006, no | 9.16, 8/14, 0.010, no |
| control_test.py K3 22: χ²/dof LOO, coverage 95 %, abs(ΔN), A–D | 1.13, 11/14, 0.007, no | 1.05, 11/14, 0.012, no |
| mean abs(ΔN) 23 family (MLE, f LOO) | 0.014 | 0.015 |
| mean abs(ΔN) 23 pseudo-pure LOO | 0.016 | 0.016 |
| χ²/dof 23 pseudo-pure LOO | 2.29 | 2.83 |
| mean abs(ΔN) 23 NG model-free | 0.586 | 0.358 |
| mean abs(C3 − C3 theory), abs(C4 − C4 theory) 23 | 0.045, 0.034 | 0.031, 0.038 |
| control_test.py K0 23: χ²/dof LOO, coverage 95 %, abs(ΔN), A–D | 19.79, 9/10, 0.010, no | 5.08, 9/10, 0.010, no |
| control_test.py K3 23: χ²/dof LOO, coverage 95 %, abs(ΔN), A–D | 0.98, 10/10, 0.023, YES | 0.97, 9/10, 0.010, YES |
| control kalspl_th075 22|K0: N [95 %], χ², covered (true 0.483) | 0.470 [0.460; 0.480], 6.5/3, no | 0.474 [0.464; 0.484], 34.8/3, YES |
| control kalspl_th075 23|K0: N [95 %], χ², covered (true 0.483) | 0.430 [0.415; 0.445], 69.3/5, no | 0.447 [0.434; 0.459], 80.3/5, no |
| control kalspl_th075 23|K3: N [95 %], χ², covered (true 0.483) | 0.449 [0.414; 0.478], 8.6/5, no | 0.443 [0.425; 0.460], 17.4/5, no |
| NEW control kalspl01_th075 23|K0 (extra) | – | 0.463 [0.451; 0.474], χ² 17.5/5, no |
| NEW control kalspl01_th075 23|K3 (extra) | – | 0.464 [0.447; 0.481], χ² 13.1/5, no |
| 2×3 95 % lower bound on N: kalspl_th075 (C_lo_2345 / A_spec.lo95; true) | 0.378 / 0.378; 0.483 | 0.385 / 0.389; 0.483 |
| 2×3 95 % lower bound on N: psi_th000 (C_lo_2345 / A_spec.lo95; true) | 0.000 / 0.000; -0.000 | 0.009 / 0.000; -0.000 |
| 2×3 95 % lower bound on N: psi_th015 (C_lo_2345 / A_spec.lo95; true) | 0.061 / 0.066; 0.129 | 0.073 / 0.071; 0.129 |
| 2×3 95 % lower bound on N: psi_th030 (C_lo_2345 / A_spec.lo95; true) | 0.207 / 0.207; 0.250 | 0.175 / 0.179; 0.250 |
| 2×3 95 % lower bound on N: psi_th045 (C_lo_2345 / A_spec.lo95; true) | 0.269 / 0.269; 0.354 | 0.286 / 0.286; 0.354 |
| 2×3 95 % lower bound on N: psi_th060 (C_lo_2345 / A_spec.lo95; true) | 0.345 / 0.343; 0.433 | 0.370 / 0.371; 0.433 |
| 2×3 95 % lower bound on N: psi_th090 (C_lo_2345 / A_spec.lo95; true) | 0.460 / 0.460; 0.500 | 0.456 / 0.457; 0.500 |
| 2×3 valid lower bounds (C_lo_2345) | 6/6 | 5/6 |
| 2×2 NG4 mean abs(ΔN) | 0.052 | 0.059 |
| Werner [zmierzone]: p(abs C3 = 1/36), p(abs C4 = 1/27); false alarm C3 (P) | 0.000 ± 0.030, 0.367 ± 0.047; [[0.0, 0.333]] (1.00) | 0.421 ± 0.041, 0.379 ± 0.058; [] (0.40) |
| Werner [loo_rodzina]: p(abs C3 = 1/36), p(abs C4 = 1/27); false alarm C3 (P) | 0.000 ± 0.037, 0.336 ± 0.059; [[0.0, 0.333]] (1.00) | 0.424 ± 0.043, 0.335 ± 0.080; [[0.0, 0.121]] (0.58) |
| Werner [tomografia]: p(abs C3 = 1/36), p(abs C4 = 1/27); false alarm C3 (P) | 0.337 ± 0.001, 0.371 ± 0.001; [] (0.00) | 0.336 ± 0.001, 0.370 ± 0.001; [] (0.03) |
| D2: mean data-qubit readout correction 2×2 / 2×3 (extra) | – | +0.0090, +0.0082 |
| 2×3 mu3: raw/ideal family; products (6); spread | – | 0.761; 0_0 0.763, 0_1 0.789, 0_p01 0.790, 1_0 0.742, 1_2 0.733, p_0 0.772; sd 0.024 |
| 2×3 mu4: raw/ideal family; products (6); spread | – | 0.474; 0_0 0.481, 0_1 0.483, 0_p01 0.462, 1_0 0.479, 1_2 0.491, p_0 0.455; sd 0.014 |
| 2×3 D2_korekta: raw/ideal family; products (6); spread | – | 0.938; 0_0 0.961, 0_1 0.954, 0_p01 0.947, 1_0 0.956, 1_2 0.949, p_0 0.954; sd 0.005 |

Mean two-qubit gates per core circuit (group):

| group | K0 | K1 |
|---|---|---|
| 22_D2 | 6.5 | 6.5 |
| 22_I3 | 58.2 | 58.2 |
| 22_mu3 | 64.2 | 64.2 |
| 22_I4 | 95.9 | 95.9 |
| 22_mu4 | 95.9 | 95.9 |
| W_mu2 | 28.6 | 28.6 |
| W_I2 | 28.6 | 28.6 |
| W_mu3 | 59.8 | 59.8 |
| W_I3 | 58.0 | 58.0 |
| W_mu4 | 101.5 | 101.5 |
| W_I4 | 105.4 | 105.4 |
| 22_I2 | 28.0 | 28.0 |
| 23_D2 | 10.0 | 10.0 |
| 23_I3 | 89.9 | 89.9 |
| 23_mu3 | 106.7 | 106.7 |
| 23_I4 | 143.5 | 143.5 |
| 23_mu4 | 161.0 | 161.0 |
| 23_mu5 | 196.1 | 196.1 |
| 23_mu6 | 250.6 | 250.6 |
| 23_I2 | 35.0 | 35.0 |
