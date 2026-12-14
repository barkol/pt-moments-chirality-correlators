# Comparison K0 / K1 (synthetic test)

The same estimator code (code/hardware: moments_estimators, pseudo_pure_mle, ng_variants, control_test), the same logical circuits (core circuit set of the run without DD); extras separately.

| quantity | K0: ibm_kingston without DD | K1: ibm_kingston with DD (XY4) |
|---|---|---|
| jobs | SYM_K0 | SYM_K1 |
| QPU s (metrics) | – | – |
| calibration snapshot | target (sym) | target (sym) |
| median CZ error (used pairs, snapshot at submission) | 0.0017 | 0.0017 |
| median readout error | 0.0061 | 0.0061 |
| median T1 µs | 231.0609 | 231.0609 |
| median T2 µs | 144.0512 | 144.0512 |
| median CZ error from the target (plan) | – | 0.00180 |
| two-qubit gates of the core (sum n2q / d2q) | 18959 / 14973 | 18959 / 14973 |
| f_k 22_D2 | 0.974 ± 0.001 | 0.972 ± 0.001 |
| f_k 22_I3 | 0.907 ± 0.003 | 0.888 ± 0.003 |
| f_k 22_mu3 | 0.886 ± 0.004 | 0.876 ± 0.004 |
| f_k 22_I4 | 0.836 ± 0.003 | 0.826 ± 0.004 |
| f_k 22_mu4 | 0.841 ± 0.005 | 0.815 ± 0.005 |
| f_k 23_D2 | 0.963 ± 0.001 | 0.961 ± 0.001 |
| f_k 23_I3 | 0.861 ± 0.003 | 0.842 ± 0.003 |
| f_k 23_mu3 | 0.828 ± 0.005 | 0.809 ± 0.006 |
| f_k 23_I4 | 0.759 ± 0.004 | 0.744 ± 0.004 |
| f_k 23_mu4 | 0.739 ± 0.005 | 0.719 ± 0.006 |
| f_k 23_mu5 | 0.657 ± 0.006 | 0.617 ± 0.007 |
| f_k 23_mu6 | 0.584 ± 0.007 | 0.556 ± 0.007 |
| moment rule (ε < 0.25) | 2×2 ['mu3', 'mu4'], 2×3 ['mu3', 'mu4', 'mu5', 'mu6'] | 2×2 ['mu3', 'mu4'], 2×3 ['mu3', 'mu4', 'mu5', 'mu6'] |
| mean abs(ΔN) 22 family (MLE, f LOO) | 0.004 | 0.007 |
| mean abs(ΔN) 22 pseudo-pure LOO | 0.005 | 0.008 |
| χ²/dof 22 pseudo-pure LOO | 2.77 | 1.06 |
| mean abs(ΔN) 22 NG model-free | 0.044 | 0.032 |
| mean abs(C3 − C3 theory), abs(C4 − C4 theory) 22 | 0.010, 0.013 | 0.009, 0.011 |
| control_test.py K0 22: χ²/dof LOO, coverage 95 %, abs(ΔN), A–D | 2.26, 11/14, 0.003, no | 1.67, 11/14, 0.005, no |
| control_test.py K3 22: χ²/dof LOO, coverage 95 %, abs(ΔN), A–D | 0.97, 13/14, 0.003, YES | 0.87, 13/14, 0.004, YES |
| mean abs(ΔN) 23 family (MLE, f LOO) | 0.003 | 0.001 |
| mean abs(ΔN) 23 pseudo-pure LOO | 0.003 | 0.002 |
| χ²/dof 23 pseudo-pure LOO | 1.70 | 1.18 |
| mean abs(ΔN) 23 NG model-free | 0.326 | 0.318 |
| mean abs(C3 − C3 theory), abs(C4 − C4 theory) 23 | 0.014, 0.017 | 0.012, 0.014 |
| control_test.py K0 23: χ²/dof LOO, coverage 95 %, abs(ΔN), A–D | 1.76, 10/10, 0.004, no | 1.55, 10/10, 0.001, no |
| control_test.py K3 23: χ²/dof LOO, coverage 95 %, abs(ΔN), A–D | 0.88, 10/10, 0.003, YES | 0.69, 10/10, 0.002, YES |
| control kalspl_th075 22|K0: N [95 %], χ², covered (true 0.483) | 0.489 [0.481; 0.497], 6.5/3, YES | 0.479 [0.472; 0.487], 4.8/3, YES |
| control kalspl_th075 23|K0: N [95 %], χ², covered (true 0.483) | 0.457 [0.449; 0.465], 35.2/5, no | 0.460 [0.452; 0.469], 27.3/5, no |
| control kalspl_th075 23|K3: N [95 %], χ², covered (true 0.483) | 0.459 [0.451; 0.467], 26.5/5, no | 0.463 [0.454; 0.472], 22.7/5, no |
| NEW control kalspl01_th075 23|K0 (extra) | – | 0.477 [0.470; 0.484], χ² 8.5/5, YES |
| NEW control kalspl01_th075 23|K3 (extra) | – | 0.477 [0.470; 0.484], χ² 8.5/5, YES |
| 2×3 95 % lower bound on N: kalspl_th075 (C_lo_2345 / A_spec.lo95; true) | 0.428 / 0.428; 0.483 | 0.434 / 0.435; 0.483 |
| 2×3 95 % lower bound on N: psi_th000 (C_lo_2345 / A_spec.lo95; true) | 0.000 / 0.000; -0.000 | 0.000 / 0.000; -0.000 |
| 2×3 95 % lower bound on N: psi_th015 (C_lo_2345 / A_spec.lo95; true) | 0.088 / 0.096; 0.129 | 0.103 / 0.106; 0.129 |
| 2×3 95 % lower bound on N: psi_th030 (C_lo_2345 / A_spec.lo95; true) | 0.213 / 0.213; 0.250 | 0.204 / 0.203; 0.250 |
| 2×3 95 % lower bound on N: psi_th045 (C_lo_2345 / A_spec.lo95; true) | 0.305 / 0.312; 0.354 | 0.322 / 0.319; 0.354 |
| 2×3 95 % lower bound on N: psi_th060 (C_lo_2345 / A_spec.lo95; true) | 0.398 / 0.404; 0.433 | 0.425 / 0.423; 0.433 |
| 2×3 95 % lower bound on N: psi_th090 (C_lo_2345 / A_spec.lo95; true) | 0.487 / 0.486; 0.500 | 0.487 / 0.488; 0.500 |
| 2×3 valid lower bounds (C_lo_2345) | 6/6 | 5/6 |
| 2×2 NG4 mean abs(ΔN) | 0.044 | 0.032 |
| Werner [zmierzone]: p(abs C3 = 1/36), p(abs C4 = 1/27); false alarm C3 (P) | 0.337 ± 0.046, 0.339 ± 0.034; [] (0.46) | 0.394 ± 0.034, 0.299 ± 0.049; [] (0.25) |
| Werner [loo_rodzina]: p(abs C3 = 1/36), p(abs C4 = 1/27); false alarm C3 (P) | 0.350 ± 0.060, 0.332 ± 0.036; [] (0.36) | 0.413 ± 0.033, 0.292 ± 0.051; [] (0.36) |
| Werner [tomografia]: p(abs C3 = 1/36), p(abs C4 = 1/27); false alarm C3 (P) | 0.336 ± 0.001, 0.369 ± 0.001; [] (0.02) | 0.336 ± 0.001, 0.370 ± 0.001; [] (0.00) |
| D2: mean data-qubit readout correction 2×2 / 2×3 (extra) | – | +0.0146, +0.0173 |
| 2×3 mu3: raw/ideal family; products (6); spread | – | 0.796; 0_0 0.815, 0_1 0.824, 0_p01 0.823, 1_0 0.807, 1_2 0.825, p_0 0.818; sd 0.007 |
| 2×3 mu4: raw/ideal family; products (6); spread | – | 0.721; 0_0 0.702, 0_1 0.725, 0_p01 0.729, 1_0 0.734, 1_2 0.729, p_0 0.714; sd 0.012 |
| 2×3 D2_korekta: raw/ideal family; products (6); spread | – | 0.979; 0_0 0.986, 0_1 0.986, 0_p01 0.983, 1_0 0.988, 1_2 0.988, p_0 0.987; sd 0.002 |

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
