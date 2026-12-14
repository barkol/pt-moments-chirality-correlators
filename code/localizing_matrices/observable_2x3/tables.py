"""Tables from mc_ncl.py checkpoints: % of ENTANGLED states detected, with 1-sigma binomial errors.
Writes data/localizing_matrices/observable_2x3/tables_<dim>.md and tables_<dim>.json.
Usage: python code/localizing_matrices/observable_2x3/tables.py 2x3|2x2"""
import glob, json, os
import numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402

DIM = sys.argv[1] if len(sys.argv) > 1 else "2x3"
root = str(inp("localizing_matrices", "observable_2x3", f"mc_{DIM}"))
res, md = {}, []


def pc(mask, base):
    n = base.sum()
    if n == 0:
        return (float("nan"), float("nan"), 0)
    p = (mask & base).sum() / n
    return (100 * p, 100 * np.sqrt(p * (1 - p) / n), int((mask & base).sum()))


for ens in sorted(os.listdir(root)):
    fs = sorted(glob.glob(f"{root}/{ens}/part_*.npz"))
    if not fs:
        continue
    B, L = [], []
    for f in fs:
        z = np.load(f)
        keys = list(z["keys"])
        B.append(np.unpackbits(z["bits"], axis=0, count=int(z["n"])).astype(bool)); L.append(z["lam"])
    B = np.concatenate(B); L = np.concatenate(L)
    F = {k: B[:, i] for i, k in enumerate(keys)}
    ent = F["ENT"]
    two = L[:, 1] < -1e-10
    r = {"N": int(len(ent)), "ent%": 100 * ent.mean(), "two_neg%_of_ent": 100 * (two & ent).sum() / max(ent.sum(), 1)}
    for k in keys:
        if k != "ENT":
            r[k] = pc(F[k], ent)
    r["NCL3&~OPPT3"] = pc(F["NCL3"] & ~F["OPPT3"], ent)
    r["C3&~OPPT3"] = pc(F["C3"] & ~F["OPPT3"], ent)
    r["OPPT3|NCL3"] = pc(F["OPPT3"] | F["NCL3"], ent)
    r["OPPT3|C3"] = pc(F["OPPT3"] | F["C3"], ent)
    r["C3&~(OPPT3|NCL3)"] = pc(F["C3"] & ~F["OPPT3"] & ~F["NCL3"], ent)
    r["OPPT3|NCL3|C3"] = pc(F["OPPT3"] | F["NCL3"] | F["C3"], ent)
    r["NCL4&~OPPT4"] = pc(F["NCL4"] & ~F["OPPT4"], ent)
    r["OPPT4|NCL4"] = pc(F["OPPT4"] | F["NCL4"], ent)
    r["NCL3&~OPPT4"] = pc(F["NCL3"] & ~F["OPPT4"], ent)
    r["NCL4&~OPPT4 | ~OPPT4"] = pc(F["NCL4"] & ~F["OPPT4"], ent & ~F["OPPT4"])
    r["NCL4&~OPPT4 (two neg)"] = pc(F["NCL4"] & ~F["OPPT4"], ent & two)
    r["NCL4&~OPPT4 (one neg)"] = pc(F["NCL4"] & ~F["OPPT4"], ent & ~two)
    for k in keys:
        if k.startswith("L4"):
            r[f"{k}&~OPPT4"] = pc(F[k] & ~F["OPPT4"], ent)
        if k.startswith("L3"):
            r[f"{k}&~OPPT3"] = pc(F[k] & ~F["OPPT3"], ent)
    for k in ("REN2", "REN3", "DV3", "RED3", "PTM3"):
        if k in F:
            r[f"{k}&~OPPT3"] = pc(F[k] & ~F["OPPT3"], ent)
            r[f"{k}&~(OPPT3|NCL3)"] = pc(F[k] & ~F["OPPT3"] & ~F["NCL3"], ent)
    for k in ("REN4", "PTM4", "CCNRM4", "C4", "C3"):
        if k in F:
            r[f"{k}&~OPPT4"] = pc(F[k] & ~F["OPPT4"], ent)
    res[ens] = r

json.dump(res, open(out("localizing_matrices", "observable_2x3", f"tables_{DIM}.json"), "w"), indent=1)
f = lambda t: f"{t[0]:.2f}±{t[1]:.2f}" if t[1] >= 0.005 else f"{t[0]:.2f}"
cols3 = ["OPPT3", "C3", "NCL3", "C3&~OPPT3", "NCL3&~OPPT3", "C3&~(OPPT3|NCL3)", "OPPT3|C3", "OPPT3|NCL3", "OPPT3|NCL3|C3"]
cols4 = ["OPPT4", "NCL4", "NCL4&~OPPT4", "NCL4&~OPPT4 | ~OPPT4", "NCL3&~OPPT4", "OPPT4|NCL4", "NCL4&~OPPT4 (two neg)", "NCL4&~OPPT4 (one neg)"]
md.append(f"# MC {DIM}: % of the entangled states detected (+-1 sigma)\n")
for title, cols in (("k = 3", cols3), ("k = 4", cols4)):
    md.append(f"\n## {title}\n\n| ensemble | N | entangled % | " + " | ".join(c.replace(" | ~OPPT4", " among ~OPPT4") for c in cols) + " |")
    md.append("|" + "---|" * (len(cols) + 3))
    for ens, r in res.items():
        md.append(f"| {ens} | {r['N']} | {r['ent%']:.1f} | " + " | ".join(f(r[c]) for c in cols) + " |")
extra = [k for k in next(iter(res.values())) if ("&~" in k and (k.startswith("L") or k.split("&")[0] in
         ("REN2", "REN3", "DV3", "RED3", "PTM3", "REN4", "PTM4", "CCNRM4", "C4", "C3")))]
md.append("\n## Single criteria (% of the entangled states, number of states)\n\n| ensemble | " + " | ".join(extra) + " |")
md.append("|" + "---|" * (len(extra) + 1))
for ens, r in res.items():
    md.append(f"| {ens} | " + " | ".join(f"{r[c][0]:.3f} ({r[c][2]})" for c in extra) + " |")
open(out("localizing_matrices", "observable_2x3", f"tables_{DIM}.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
