#!/usr/bin/env python
"""Run of ng23_dd.py used for the numbers: the same computation on the data, bootstrap from the stored checkpoints,
Monte Carlo of the error budget only for the scenarios whose checkpoint is complete (no missing chunks are computed;
with the archived checkpoints this is the shot-only scenario). Output: data/processed/ng23_dd/ng23_dd_part.json (+ .log).
The full run (ng23_dd.py) computes all scenarios and writes ng23_dd.json (a superset).

    python code/hardware/ng23_dd_part.py        # about 15 min on 24 cores
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ng23_dd as M  # noqa: E402

M.LOG = M.HERE / "ng23_dd_part.log"
_orig = M.mc_budget


def mc_only_complete(sig_by_theta, scen, R, ckdir, chunk=10, seed=777):
    need = [ckdir / f"th{int(th):03d}_{c0:05d}.pkl" for th in sig_by_theta for c0 in range(0, R, chunk)]
    if not all(p.exists() for p in need):
        M.log(f"  MC [{scen}]: incomplete checkpoint ({sum(p.exists() for p in need)}/{len(need)}), skipped")
        return None
    return _orig(sig_by_theta, scen, R, ckdir, chunk, seed)


M.mc_budget = mc_only_complete
M.jdump_orig = M.jdump
M.jdump = lambda obj, path: M.jdump_orig(obj, M.HERE / "ng23_dd_part.json" if Path(path).name == "ng23_dd.json" else path)
M.run(1000, 200)
