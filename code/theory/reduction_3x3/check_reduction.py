#!/usr/bin/env python
"""Independent check of the reduction theorem and of the two-qutrit certificate (does not import the SDP code).
 (A) exact delta of the certificate for s_3(3): executes certificates/verify_certificate_C3_3x3_sym.py (sha256 of the
     verifier and of the certificate are checked; only the final sys.exit is replaced) and reads its variables
     (delta as a fraction, gamma, numbers of blocks/equations) -> data/reduction_3x3/reduction_result.json;
 (B) random separable d_A x d_B states, d_A, d_B in {2,3,4}, K = 2..9 components (pure products and mixed local components):
     C_n from the definition (n = 3, 4) == 2 E[Im a Im b] (full sum over the K^n tuples), |C_n| <= 2 sqrt(S_n^A S_n^B)
     (Cauchy-Schwarz), and S_n^X <= 1/72, 1/54 (qubit lemma for d = 2, certificate for S_3 and d = 3, conjecture otherwise)
     => |C_n| <= 1/36, 1/27;
 (C) identity for symmetric Sigma = E[Pi (x) Pi]: C_n(Sigma) = 2 S_n (random ensembles, d = 2..4) and extremal states
     (qubit ensemble x, y, z embedded in C^d, d = 2, 3, 4): 36 C_3 = 27 C_4 = 1, i.e. max_sep dxd |C_n| = 2 s_n(d) is attained;
 (D) small adversary: local maximization of S_3, S_4 over ensembles in C^3 and C^4 (L-BFGS, a few starts, < 1 min) <= 1/72, 1/54.
Exit code 1 on failure (all failures are printed). Outputs: data/reduction_3x3/{reduction_result.json, check_reduction.log}."""
import hashlib, itertools, json, sys, time
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parents[1]))  # code/
sys.path.insert(0, str(H.parent))      # code/theory/
from repo_paths import data, out
from console_log import log_to
log_to(out("reduction_3x3", "check_reduction.log"))
CERT = data("certificate_C3_3x3_sym", "cert_sym3_g5.npz")
VER = H.parent / "certificates" / "verify_certificate_C3_3x3_sym.py"
t0 = time.time(); bad = []; res = {}
SHA_CERT = "a7024168a5ffcd48bed60ff5524d13c47bfe2612c8287001219b89e8cb874c1d"
SHA_VER = "7f5d1f5debbaf13e4cf1082278917826e31695482c1bcd1aed319a765c436b4b"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
# ---------------- (A)
if sha(CERT) != SHA_CERT or sha(VER) != SHA_VER:
    bad.append("(A) sha256 of the certificate or of the verifier does not match")
argv0 = sys.argv[:]
src = VER.read_text(); assert src.count("sys.exit(0 if ok else 1)") == 1
src = src.replace("sys.exit(0 if ok else 1)", "pass")      # the verifier variables stay in G; the proof itself is unchanged
sys.argv = [VER.name, str(CERT)]; G = {"__name__": "__main__", "__file__": str(VER)}
exec(compile(src, VER.name, "exec"), G); sys.argv = argv0
d3 = G["delta"]; assert isinstance(d3, Fraction)
res["A"] = {"sha256_cert": sha(CERT), "sha256_verifier": sha(VER),
            "delta_num": str(d3.numerator), "delta_den": str(d3.denominator), "delta": float(d3),
            "delta_box": float(G["delta_box"]), "gamma": [str(G["gamma"].numerator), str(G["gamma"].denominator)],
            "max_r": float(G["maxr"]), "sum_r": float(G["Bsum"]), "sum_r_ball": float(G["Bball"]), "blocks": int(G["nb"]),
            "equations": len(G["res"]), "variables": int(G["NV"]), "degree": int(G["deg"]), "PASS": bool(G["ok"])}
if not (G["ok"] and Fraction(0) < d3 < Fraction(225, 10**7)):
    bad.append(f"(A) delta = {float(d3):.4e} does not satisfy 0 < delta < 2.25e-5")
print(f"(A) verifier PASS={G['ok']}, delta = {float(d3):.6e} < 2.25e-5, s_3(3) <= 1/72 + {float(d3 / 2):.4e}")

# ---------------- tools
def pt(X, dA, dB):
    return X.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(dA * dB, dA * dB)
def Cn(rho, dA, dB, n):
    return float(np.trace(np.linalg.matrix_power(pt(rho, dA, dB), n)).real - np.trace(np.linalg.matrix_power(rho, n)).real)
def rpure(d, rng):
    v = rng.normal(size=d) + 1j * rng.normal(size=d); return v / np.linalg.norm(v)
def rmixed(d, rng):
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); R = A @ A.conj().T; return R / np.trace(R).real
def ens_terms(As, p, n):
    """for all tuples (j_1..j_n): weight and Tr(A_j1...A_jn)"""
    K = len(p); w = np.empty(K ** n); tr = np.empty(K ** n, complex)
    for i, js in enumerate(itertools.product(range(K), repeat=n)):
        M = As[js[0]]
        for j in js[1:]: M = M @ As[j]
        w[i] = np.prod(p[list(js)]); tr[i] = np.trace(M)
    return w, tr
S_BOUND = {3: 1 / 72, 4: 1 / 54}
# ---------------- (B)
rng = np.random.default_rng(20261004)
B = {"states": 0, "max_identity_error": 0.0, "max_CS_violation": -1.0, "max_36C3": 0.0, "max_27C4": 0.0,
     "max_72S3": 0.0, "max_54S4": 0.0, "dimensions": []}
for dA, dB in itertools.product((2, 3, 4), repeat=2):
    if dA > dB: continue
    B["dimensions"].append(f"{dA}x{dB}")
    for trial in range(40):
        K = int(rng.integers(2, 10)); mixed = trial % 4 == 3
        p = rng.dirichlet(np.ones(K) * (0.5 if trial % 2 else 2.0))
        if mixed:
            As = [rmixed(dA, rng) for _ in range(K)]; Bs = [rmixed(dB, rng) for _ in range(K)]
        else:
            As = [np.outer(v, v.conj()) for v in (rpure(dA, rng) for _ in range(K))]
            Bs = [np.outer(v, v.conj()) for v in (rpure(dB, rng) for _ in range(K))]
        rho = sum(pk * np.kron(a, b) for pk, a, b in zip(p, As, Bs))
        for n in (3, 4):
            if K ** n > 7000: continue
            c = Cn(rho, dA, dB, n)
            w, ta = ens_terms(As, p, n); _, tb = ens_terms(Bs, p, n)
            ens = 2 * float(np.sum(w * ta.imag * tb.imag))
            SA, SB = float(np.sum(w * ta.imag ** 2)), float(np.sum(w * tb.imag ** 2))
            B["max_identity_error"] = max(B["max_identity_error"], abs(c - ens))
            B["max_CS_violation"] = max(B["max_CS_violation"], abs(c) - 2 * np.sqrt(SA * SB))
            key = "max_36C3" if n == 3 else "max_27C4"; B[key] = max(B[key], abs(c) * (36 if n == 3 else 27))
            ks = "max_72S3" if n == 3 else "max_54S4"; B[ks] = max(B[ks], max(SA, SB) / S_BOUND[n])
            B["states"] += 1
res["B"] = B
if B["max_identity_error"] > 1e-13: bad.append(f"(B) identity C_n = 2E[Im Im]: error {B['max_identity_error']:.1e}")
if B["max_CS_violation"] > 1e-14: bad.append(f"(B) Cauchy-Schwarz violated by {B['max_CS_violation']:.1e}")
if max(B["max_36C3"], B["max_27C4"], B["max_72S3"], B["max_54S4"]) > 1 + 1e-12: bad.append("(B) 1/36, 1/27 or s_n exceeded")
print(f"(B) {B['states']} cases ({', '.join(B['dimensions'])}): |C_n - 2E[ImIm]| <= {B['max_identity_error']:.1e}, "
      f"max(|C_n| - 2sqrt(S^A S^B)) = {B['max_CS_violation']:.2e}, max 36|C_3| = {B['max_36C3']:.3f}, 27|C_4| = {B['max_27C4']:.3f}, "
      f"72 S_3 = {B['max_72S3']:.3f}, 54 S_4 = {B['max_54S4']:.3f}")
# ---------------- (C)
Cc = {"max_error_C_eq_2S": 0.0, "extremal": {}}
for d in (2, 3, 4):
    for trial in range(10):
        K = int(rng.integers(3, 8)); p = rng.dirichlet(np.ones(K))
        Ps = [np.outer(v, v.conj()) for v in (rpure(d, rng) for _ in range(K))]
        Sig = sum(pk * np.kron(P, P) for pk, P in zip(p, Ps))
        for n in (3, 4):
            w, ta = ens_terms(Ps, p, n)
            Cc["max_error_C_eq_2S"] = max(Cc["max_error_C_eq_2S"], abs(Cn(Sig, d, d, n) - 2 * float(np.sum(w * ta.imag ** 2))))
    # qubit ensemble x, y, z embedded in C^d
    vs = []
    for P_ in (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1])):
        _, U = np.linalg.eigh(P_); u = np.zeros(d, complex); u[:2] = U[:, 1]; vs.append(u)
    Ps = [np.outer(u, u.conj()) for u in vs]; p = np.ones(3) / 3
    Sig = sum(pk * np.kron(P, P) for pk, P in zip(p, Ps))
    e = {}
    for n in (3, 4):
        w, ta = ens_terms(Ps, p, n); e[f"S{n}"] = float(np.sum(w * ta.imag ** 2)); e[f"C{n}"] = Cn(Sig, d, d, n)
    Cc["extremal"][str(d)] = {"36C3": 36 * e["C3"], "27C4": 27 * e["C4"], "72S3": 72 * e["S3"], "54S4": 54 * e["S4"]}
    for k, v in Cc["extremal"][str(d)].items():
        if abs(v - 1) > 1e-12: bad.append(f"(C) d = {d}: {k} = {v}")
res["C"] = Cc
if Cc["max_error_C_eq_2S"] > 1e-13: bad.append(f"(C) C_n(Sigma) != 2 S_n: {Cc['max_error_C_eq_2S']:.1e}")
print(f"(C) C_n(Sigma) = 2 S_n on random symmetric states: error {Cc['max_error_C_eq_2S']:.1e}; extremal d = 2, 3, 4: "
      + "; ".join(f"d={d}: " + ", ".join(f"{k}={v:.12f}" for k, v in x.items()) for d, x in Cc["extremal"].items()))
# ---------------- (D)
def S_of(x, d, K, n):
    z = x[:2 * d * K].reshape(K, d, 2); V = z[..., 0] + 1j * z[..., 1]
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    q = np.exp(x[2 * d * K:]); p = q / q.sum()
    Ps = [np.outer(v, v.conj()) for v in V]
    w, ta = ens_terms(Ps, p, n); return float(np.sum(w * ta.imag ** 2))
Dd = {}
rngD = np.random.default_rng(7)
for d in (3, 4):
    for n in (3, 4):
        best = 0.0
        for st in range(6 if n == 3 else 3):
            K = 4 if n == 4 else 5
            x0 = rngD.normal(size=2 * d * K + K)
            r = minimize(lambda x: -S_of(x, d, K, n), x0, method="L-BFGS-B", options={"maxiter": 300})
            best = max(best, -r.fun)
        Dd[f"d{d}_n{n}"] = best / S_BOUND[n]
        if best > S_BOUND[n] * (1 + 1e-9): bad.append(f"(D) d={d}, n={n}: S_n/s_n(2) = {best / S_BOUND[n]}")
res["D"] = Dd
print("(D) local adversary, max S_n / s_n(2): " + ", ".join(f"{k} = {v:.10f}" for k, v in Dd.items()))
res["time_s"] = round(time.time() - t0, 1)
json.dump(res, open(out("reduction_3x3", "reduction_result.json"), "w"), indent=1)
print("\n".join(bad) if bad else f"OK: all checks of the reduction passed ({res['time_s']} s)")
sys.exit(1 if bad else 0)
