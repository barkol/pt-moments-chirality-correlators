"""Width of the profile interval of N (A_spec estimator of ng_variants.py) versus the precision of the moments, for ideal
moments of the 2x3 family psi(theta) (no calibration systematics). sigma = scale x hardware sigma
(mu2..mu6: 0.0056, 0.022, 0.030, 0.068, 0.36). Output: data/processed/noDD_estimators/ng_scaling_precision.json.

    python code/hardware/ng_scaling.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # code/
import ng_variants as W  # noqa: E402
from repo_paths import out as _out  # noqa: E402

sg = np.array([0.0056, 0.022, 0.030, 0.068, 0.36])
out = {}
for th in (0, 45, 90):
    lam = W._fam_lam(math.radians(th)); x = np.array([np.sum(lam**k) for k in range(2, 7)]); Nt = -lam[lam < 0].sum()
    for sc in (1.0, 0.3, 0.1, 0.03):
        for name, s in (('all', sg * sc), ('mu6_dropped', np.r_[sg[:4] * sc, 10.0])):
            o = W.spectral_estimate(x, s, (2, 3, 4, 5, 6), 6, 2)
            out[f'{th}|{sc}|{name}'] = (Nt, o['lo68'], o['hi68'], o['lo95'])
            print(th, sc, name, 'N', round(Nt, 3), '68%', round(o['lo68'], 3), round(o['hi68'], 3), 'lo95', round(o['lo95'], 3), flush=True)
json.dump(out, open(_out("processed", "noDD_estimators", "ng_scaling_precision.json"), 'w'))
