#!/usr/bin/env python
"""Negative controls of the three certificate verifiers: each verifier must REJECT a corrupted certificate.

  (a) gamma lowered below the bound: C_3 2x3 to 111/1000, C_4 2x3 to 739/10000, C_3 on Sym^2(C^3) to 27/1000
      -> the verification fails (exit code 1, large delta);
  (b) a multiplier that is not nonnegative on the feasible set (sign of the first block's multiplier flipped)
      -> rejected by an assertion (nonzero exit code).
The corrupted copies are written to a temporary directory and removed. Output: negative_controls.log in each
certificate directory (data/... or $REPRO_OUTPUT/...). Exit code 0 if every control is rejected. Runtime ~20 s."""
import os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # code/
from repo_paths import data, out
HERE = Path(__file__).resolve().parent
CASES = [('certificate_C3_2x3', 'cert_g5.npz', 'verify_certificate_C3_2x3.py', (111, 1000)),
         ('certificate_C4_2x3', 'cert_C4_g5.npz', 'verify_certificate_C4_2x3.py', (739, 10000)),
         ('certificate_C3_3x3_sym', 'cert_sym3_g5.npz', 'verify_certificate_C3_3x3_sym.py', (27, 1000))]
all_ok = True
with tempfile.TemporaryDirectory() as tmp:
    for d, cert, ver, gam in CASES:
        C = dict(np.load(data(d, cert)))
        lines = []
        for name, mod in [('gamma_%d_%d' % gam, {'gamma': np.array(gam, dtype=np.int64)}),
                          ('negative_multiplier', {'b0_mult': np.concatenate([C['b0_mult'][:, :-1], -C['b0_mult'][:, -1:]], axis=1)})]:
            f = Path(tmp) / f'{d}_{name}.npz'
            np.savez_compressed(f, **{**C, **mod})
            p = subprocess.run([sys.executable, str(HERE / ver), str(f)], capture_output=True, text=True)
            msg = (p.stdout.strip().splitlines() or [''])[-1] if p.returncode == 1 and 'Error' not in p.stderr else \
                  (p.stderr.strip().splitlines() or [''])[-1]
            if 'ModuleNotFoundError' in p.stderr or 'ImportError' in p.stderr:
                sys.exit(f'{ver} could not be run (missing module):\n{p.stderr.strip().splitlines()[-1]}')
            rejected = p.returncode != 0
            all_ok &= rejected
            lines.append(f'== {name}: exit code {p.returncode} ({"rejected" if rejected else "NOT REJECTED"})\n   {msg}')
            print(f'{d}: {lines[-1]}', flush=True)
            f.unlink()
        out(d, 'negative_controls.log').write_text('\n'.join(lines) + '\n')
print('ALL CONTROLS REJECTED' if all_ok else 'SOME CONTROL WAS NOT REJECTED')
sys.exit(0 if all_ok else 1)
