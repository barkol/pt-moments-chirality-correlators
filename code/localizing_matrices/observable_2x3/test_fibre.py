"""Controls for the fibre search: positive (separable LU-rotated targets must be matched) and
negative (2x2 entangled targets: OPPT4 = PPT there, so no separable state may match).
Usage: python code/localizing_matrices/observable_2x3/test_fibre.py"""
import time, numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import criteria as K, fibre as W  # noqa: E402
rng = np.random.default_rng(3)
for (dA, dB, M) in ((2, 2, 4), (2, 3, 8)):
    ev = W.Evaluator(dA, dB, 4)
    d = dA * dB
    for trial in range(3):
        sep = K.separable_mixture(1, rng, 6, dA, dB)
        t0 = time.time()
        c, x = W.search(ev(sep)[0], ev, M, rng, starts=10)
        print(f"{dA}x{dB} sep target: cost {c:.2e} t={time.time()-t0:.1f}s", flush=True)
    for trial in range(3):
        while True:
            rho = K.ens_hs(1, rng, d)
            if K.spectra(rho, dA, dB)[1][0, -1] < -0.01: break
        t0 = time.time()
        c, x = W.search(ev(rho)[0], ev, M, rng, starts=10)
        print(f"{dA}x{dB} entangled target lam_min={K.spectra(rho,dA,dB)[1][0,-1]:.3f}: cost {c:.2e} t={time.time()-t0:.1f}s", flush=True)
