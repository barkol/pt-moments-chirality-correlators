"""Tables from the qubit-qutrit Monte Carlo counts (mc2x3_counts.json) -> tables_mc2x3.md and tables_mc2x3.json.
Usage: python code/criteria_comparison/tables_2x3.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_paths import inp, out  # noqa: E402

d = json.load(open(inp("criteria_comparison", "mc2x3_counts.json"))); K = d["keys"]; c = np.arange(1 << len(K))
b = lambda k: (c >> K.index(k)) & 1 == 1
cols = ["frac_ent", "P3PPT", "D3", "OPPT3", "C3", "OPPT3|C3", "C3&~OPPT3", "D4", "OPPT4", "C4", "C4&~OPPT4", "OPPT4|C3", "C3&~OPPT4", "maxC3sep", "maxC4sep"]
res = {}; L = ["| ensemble | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
for n, v in d["data"].items():
    cnt = np.array(v["cnt"]); e = b("ENT"); ne = cnt[e].sum(); fr = lambda m: cnt[m & e].sum() / ne
    r = {"frac_ent": ne / cnt.sum(), "P3PPT": fr(b("P3PPT")), "D3": fr(b("D3")), "OPPT3": fr(b("OPPT3")), "C3": fr(b("C3")),
         "OPPT3|C3": fr(b("OPPT3") | b("C3")), "C3&~OPPT3": fr(b("C3") & ~b("OPPT3")), "D4": fr(b("D4")), "OPPT4": fr(b("OPPT4")),
         "C4": fr(b("C4")), "C4&~OPPT4": fr(b("C4") & ~b("OPPT4")), "OPPT4|C3": fr(b("OPPT4") | b("C3")), "C3&~OPPT4": fr(b("C3") & ~b("OPPT4")),
         "maxC3sep": v["maxC3sep"], "maxC4sep": v["maxC4sep"], "N": int(cnt.sum()), "n_C4&~OPPT4": int(cnt[b("C4") & ~b("OPPT4")].sum())}
    res[n] = r
    L.append(f"| {n} | " + " | ".join((f"{100*r[k]:.2f}" if not k.startswith("max") else f"{r[k]:.4f}") for k in cols) + " |")
json.dump(res, open(out("criteria_comparison", "tables_mc2x3.json"), "w"), indent=1)
open(out("criteria_comparison", "tables_mc2x3.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
print({n: r["n_C4&~OPPT4"] for n, r in res.items()})
