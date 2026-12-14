"""Sensitivity of the fractions to the detection threshold lambda_min/||L|| < -tau (tau = 1e-9 in the run).
Uses the lambda_min stored in the Monte Carlo parts of mc_chiral.py (float32; parts not stored in the repository).
Output (stdout): data/localizing_matrices/chiral_advantage/threshold_sensitivity.log.
Usage: python code/localizing_matrices/chiral_advantage/threshold_sensitivity.py"""
import glob
import numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
for DIM, ks in (("2x3", (3, 4)), ("2x2", (3,))):
    for ens in ("HS", "Bures", "rank4", "pure+sep", "pure+white", "Bloch"):
        B, LM = [], []
        for f in sorted(glob.glob(str(inp("localizing_matrices", "chiral_advantage", f"mc_{DIM}", ens, "part_*.npz")))):
            z = np.load(f); keys = list(z["keys"]); lk = list(z["lkeys"])
            B.append(np.unpackbits(z["bits"], axis=0, count=int(z["n"])).astype(bool)); LM.append(z["lmin"])
        B = np.concatenate(B); LM = np.concatenate(LM)
        F = {k: B[:, i] for i, k in enumerate(keys)}; ent = F["ENT"]
        for k in ks:
            sel = lambda tag: [i for i, n in enumerate(lk) if n.startswith(tag + ":") and (k == 4 or "L3" in n)]
            mF = LM[:, sel("F")].min(1); mS = LM[:, sel("S")].min(1); O = F[f"OPPT{k}"]
            row = []
            for tau in (1e-9, 1e-7, 1e-6, 1e-5):
                A = ent & ~O & (mF < -tau); b = mS < -tau
                row.append(f"tau={tau:.0e}: A {100*A.sum()/ent.sum():.3f}% , lost {100*(A&~b).sum()/max(A.sum(),1):.1f}%")
            print(DIM, ens, f"k={k}", " | ".join(row), flush=True)
