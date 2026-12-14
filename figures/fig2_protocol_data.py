"""Data layer of figure 2 (chirality landscape and the controlled-SWAP circuit).
Compute-if-missing: writes figures/data/fig2_protocol.npz (``--recompute`` forces) with exactly the arrays drawn in panel (a):
a random subsample of n_plot = 3e5 of the 4e6 (2x2) and 6e6 (2x3) states of the chirality landscape (purity Tr rho^2,
negativity N, C_4; same seeds as the drawing always used), the total numbers of states, and the max-|C_4| envelopes.
The full landscape (10^7 states, ~100 MB) is not stored in the repository; it is regenerated with
code/theory/chirality_landscape/compute_chirality_cache.py into data/chirality_landscape/chirality_cache.npz, which this script then reads.
The envelopes come from data/chirality_landscape/extremal_states.npz."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from repo_paths import inp, fig_inp, fig_out
NAME = ("data", "fig2_protocol.npz")
N_PLOT = 300_000
def build():
    cache = np.load(inp("chirality_landscape", "chirality_cache.npz"))
    ext = np.load(inp("chirality_landscape", "extremal_states.npz"))
    d = {}
    for dim, seed in (("22", 0), ("23", 1)):
        N, C4, I2 = cache[f"N_{dim}"], cache[f"C4_{dim}"], cache[f"I2_{dim}"]
        n_plot = min(N_PLOT, len(cache["N_22"]))
        idx = np.random.default_rng(seed).choice(len(N), n_plot, replace=False)
        d[f"n_states_{dim}"] = np.array(len(N)); d[f"n_plot_{dim}"] = np.array(n_plot)
        d[f"I2_{dim}"], d[f"N_{dim}"], d[f"C4_{dim}"] = I2[idx], N[idx], C4[idx]
        for k in ("I2", "maxC4", "maxC4_N"):
            d[f"ext_{k}_{dim}"] = ext[f"{k}_{dim}"]
    return d
def main():
    p = fig_inp(*NAME)
    if p.exists() and "--recompute" not in sys.argv:
        return np.load(p)
    d = build(); np.savez_compressed(fig_out(*NAME), **d); print("wrote", fig_out(*NAME))
    return np.load(fig_out(*NAME))
if __name__ == "__main__": main()
