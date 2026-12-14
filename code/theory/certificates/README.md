# Computer-assisted certificates of the separable bounds

Three certificates, all verified in exact integer/rational arithmetic by scripts that do not import the code which
solved the semidefinite programs (SDPs):

| bound | certificate (data/) | verifier | result |
|---|---|---|---|
| qubit-qutrit: C_3 <= 1/36 + delta | `certificate_C3_2x3/cert_g5.npz` (sha256 `71c15521...`) | `verify_certificate_C3_2x3.py` | delta = 1.0004e-6 |
| qubit-qutrit: C_4 <= 1/27 + delta' | `certificate_C4_2x3/cert_C4_g5.npz` (sha256 `a01d42af...`) | `verify_certificate_C4_2x3.py` | delta' = 9.528e-8 |
| s_3(3) <= 1/72 + delta_3/2, i.e. C_3 <= 1/36 + delta_3 on Sym^2(C^3) and for separable states with d_A, d_B <= 3 | `certificate_C3_3x3_sym/cert_sym3_g5.npz` (sha256 `a7024168...`) | `verify_certificate_C3_3x3_sym.py` | delta_3 = 2.2477e-5 |

The lower bounds follow from C_k(rho^{T_A}) = -C_k(rho) for PPT states. The derivations are in
`docs/extended_derivations.pdf` (qubit-qutrit bounds and two-qutrit bound on C_3).

## Reduction to a polynomial problem (qubit-qutrit)

For sigma = rho_B, P = 1 (x) sigma and D = P - 2 rho one has Tr_A D = 0, C_3 = Tr D^3 / 4, C_4 = Tr(P D^3) / 2,
rho >= 0 <=> P - D >= 0 and rho^Gamma >= 0 <=> P + D >= 0 (because rho^Gamma = (s_y (x) 1)(P - rho)(s_y (x) 1));
these identities are checked numerically by `code/theory/checks/proof_steps_2x3.py` (test 11) and
`code/theory/checks/D_form_and_pseudo_pure.py`. Write D = sum_{i=x,y,z} sigma_i (x) M_i with Hermitian 3x3 matrices M_i.

**Gauge.** Every PPT state is locally unitarily equivalent (U_A (x) U_B preserves PPT and C_k) to a state with
1. sigma = diag(s_1, s_2, s_3) (U_B diagonalizes rho_B);
2. Tr M_x = Tr M_y = 0 (U_A rotates (M_x, M_y, M_z) as a vector by any R in SO(3); the vector of traces is rotated onto z);
3. (M_z)_01 and (M_z)_12 real (diagonal phases of U_B; they change neither sigma nor the traces);
4. Re (M_y)_01 = 0 (rotation about z).

This leaves 25 real variables x: s_1..s_3; M_x: 2 (traceless diagonal) + 3 Re + 3 Im; M_y: 2 + Re_02, Re_12 + 3 Im;
M_z: 3 diagonal + 3 Re + Im_02. G_+- = realify(1 (x) sigma -+ D) are 12x12 real symmetric matrices, linear in x with
coefficients 0, +-1. On the feasible set (t = s_1 + s_2 + s_3 = 1): s_i >= 0, G_+- >= 0 and |x_a| <= 1 for every variable.

**Certificate (degree five).**
gamma t^5 - t^2 Tr D^3 = sum_i s_i v^T Z_i v + sum_+- <G_+-, (v (x) 1_12)^T W_+- (v (x) 1_12)> + r(x),
with v the 325 monomials of degree two, Z_i, W_+- >= 0. Both kinds of terms are >= 0 on the feasible set, so
Tr D^3 <= gamma + sum_alpha |r_alpha|. The group Z_2^4 (sign changes of two qutrit levels, rotation by pi about z on the
qubit, complex conjugation) splits the Gram matrices into 80 blocks (largest 255, total size 8775) with 8285 invariant
monomials of degree five. For C_4 the target is t Tr(P D^3) (91 monomials), with the same blocks.

**Rounding.** `round_certificate.py` writes every block as Z ~ L L^T and replaces L by 2^-56 times an integer matrix;
gamma is rounded up. The rounded Gram matrices are positive semidefinite exactly by construction. The verifier expands all
blocks in integer arithmetic (python-flint), computes the remainder r exactly and prints the bound and the exact rational
delta. The remainder comes from the finite accuracy of the solver, not from the rounding.

**Two-qutrit certificate.** Sigma = B S B^+ on Sym^2(C^3) with the integer matrix
B = [|00>, |11>, |22>, |01>+|10>, |02>+|20>, |12>+|21>], so that Sigma >= 0 <=> S >= 0; gauge U (x) U with
Tr_2 Sigma diagonal and S_{0,3}, S_{3,5} real; 28 variables with sum_a x_a^2 <= 1, so that the remainder is bounded on the
unit ball (|x^alpha| <= prod_a (alpha_a/|alpha|)^(alpha_a/2)). Degree five, 406 quadratic monomials, group Z_2^3,
32 blocks (largest 664), 26488 equations.

## Lower levels of the hierarchy (not sufficient)

| certificate | value (target 1) |
|---|---|
| C_3 2x3, degree 3 | 9 gamma = 1.2750 |
| C_3 2x3, degree 4 (also with ordered s_i, or with <G (x) G, .>) | 9 gamma = 1.1623, at best 9/8 |
| C_3 2x3, degree 5 without gauge fixing (30 variables) | exceeds 90 GB of memory |
| C_3 2x3, degree 5, gauge fixed | 9 gamma = 1 + 5.8e-8 |
| C_4 2x3, degree 4 | 27 gamma / 2 = 1.164 (`data/certificate_C4_2x3/sdp_solution_C4_degree4.pkl`) |
| C_4 2x3, degree 5 | 27 gamma / 2 = 1 + 1.8e-8 |
| C_3 on Sym^2(C^3), degrees 3, 4 | 36 gamma = 1.233, 1.126 (`data/reduction_3x3/hierarchy_36gamma.json`) |
| C_3 on Sym^2(C^3), degree 5 | 36 gamma = 1 + 3.6e-7 |

`print_sdp_gamma.py` prints gamma of the stored solutions (no MOSEK needed).

## Commands (from the repository root; PY = Python of environment.yml)

```bash
PY code/theory/certificates/verify_certificate_C3_2x3.py        # PASS, delta = 1.0004e-6   (~2 s)
PY code/theory/certificates/verify_certificate_C4_2x3.py        # PASS, delta' = 9.528e-8   (~2 s)
PY code/theory/certificates/verify_certificate_C3_3x3_sym.py    # PASS, delta_3 = 2.2477e-5 (~4 s)
PY code/theory/certificates/negative_controls.py                # corrupted certificates are rejected (~20 s)
PY code/theory/certificates/round_certificate.py data/certificate_C3_2x3/sdp_solution_degree5.pkl cert_g5.npz 56
                                                                # bit-identical to data/certificate_C3_2x3/cert_g5.npz
PY code/theory/certificates/test_spec_C3_3x3_sym.py             # check of the Sym^2 parametrization
# re-solving the SDPs needs MOSEK 11 (Fusion API, licence; cvxpy is not used):
PY code/theory/certificates/solve_sdp_C3_2x3.py 5 log 1e-11     # ~7 min, ~20 GB RAM, 20 threads
PY code/theory/certificates/solve_sdp_C4_2x3.py 5 log 1e-11 8   # ~13 min on 8 threads, ~20 GB RAM
PY code/theory/certificates/solve_sdp_C3_3x3_sym.py 5 3 log 5   # ~3.6 h on 5 threads
```
Each solve is a single interior-point call and cannot be checkpointed; its result is stored and verified independently.
The stored solver logs are `data/certificate_*/sdp_*degree5.log`.
