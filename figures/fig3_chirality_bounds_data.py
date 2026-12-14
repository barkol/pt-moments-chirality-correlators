"""Data layer of figure 3 (chirality corrections of pure and Werner states, status of the separable bounds).
Compute-if-missing: writes figures/data/fig3_chirality_bounds.npz (``--recompute`` forces). All curves are analytic
(the formulas of the paper); the certificate excesses delta are those of data/certificate_* (see README)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from repo_paths import fig_inp, fig_out
NAME = ("data", "fig3_chirality_bounds.npz")
def compute():
    N = np.linspace(1e-3, 0.5, 400)
    C4p = -4 * N**2 * (1 - N**2)          # pure states, C_4 as a function of the negativity
    C3p = -3 * N**2                        # C_3 = 3/4 det T = -3 N^2 for pure states
    p = np.linspace(1e-2, 1, 400)
    Cw = -0.75 * p**3                      # Werner: C3 = C4 = -3/4 p^3
    s3, s4 = 1 / 36, 1 / 27
    d = dict(N=N, C4_pure=C4p, C3_pure=C3p, p=p, C_werner=Cw, bound3=s3, bound4=s4,
             N_thr3=np.sqrt(s3 / 3), N_thr4=np.sqrt((1 - np.sqrt(1 - 4 * s4)) / 2),   # |C4| = s4 <=> 4N^2(1-N^2) = s4
             p_ent=1 / 3, p_thr3=(4 * s3 / 3) ** (1 / 3), p_thr4=(4 * s4 / 3) ** (1 / 3),
             bell_C4=0.75, naive4=5 / 108,
             delta_C3_23=1e-6, delta_C4_23=9.53e-8, delta_C3_33=2.25e-5)
    return d
def main():
    p = fig_inp(*NAME)
    if p.exists() and "--recompute" not in sys.argv:
        return dict(np.load(p))
    d = compute(); np.savez(fig_out(*NAME), **d); print("wrote", fig_out(*NAME))
    return d
if __name__ == "__main__": main()
