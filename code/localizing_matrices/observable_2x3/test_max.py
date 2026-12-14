"""Sanity gate for the separable maximiser: 2x2 max|C3| = 1/36, max|C4| = 1/27 (proved in the paper);
2x3 max|C3| (1/36, certified) and max|C4|. Output: data/localizing_matrices/observable_2x3/test_max.json.
Usage: python code/localizing_matrices/observable_2x3/test_max.py"""
import json, time, numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402
import fibre as W, separable_max as S, invariants as N  # noqa: E402
rng = np.random.default_rng(2)
res = {}
for (dA, dB, M) in ((2, 2, 4), (2, 3, 6)):
    ev = W.Evaluator(dA, dB, 4)
    lab = ev.labels
    for k in (3, 4):
        nm = N.named(k)
        iI = lab.index(N.label(*nm[f"I{k}"])); im = lab.index(N.label(*nm[f"mu{k}"]))
        for sg in (1, -1):
            w = np.zeros(len(lab)); w[im] = sg; w[iI] = -sg
            t0 = time.time()
            b, x, vals = S.maks(w, ev, M, rng, starts=30)
            key = f"{dA}x{dB} max {'+' if sg>0 else '-'}C{k}"
            res[key] = {"max": b, "top5": np.sort(vals)[-5:].tolist(), "n_within_1e-6": int((vals > b - 1e-6).sum()), "starts": 30}
            print(f"{key} = {b:.7f}  (1/36={1/36:.7f}, 1/27={1/27:.7f}) hits {res[key]['n_within_1e-6']}/30 t={time.time()-t0:.0f}s", flush=True)
json.dump(res, open(out("localizing_matrices", "observable_2x3", "test_max.json"), "w"), indent=1)
