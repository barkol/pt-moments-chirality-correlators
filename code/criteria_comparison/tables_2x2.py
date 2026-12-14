"""Tables from the two-qubit Monte Carlo counts (mc2x2_counts.json) -> tables_mc2x2.md and tables_mc2x2.json
(fractions of the entangled states detected by each criterion and their unions/differences).
Usage: python code/criteria_comparison/tables_2x2.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_paths import inp, out  # noqa: E402

d = json.load(open(inp("criteria_comparison", "mc2x2_counts.json")))
KEYS = d["keys"]
B = {k: i for i, k in enumerate(KEYS)}
codes = np.arange(1 << len(KEYS))


def bit(k):
    return (codes >> B[k]) & 1 == 1


rows = []
res = {}
for name, cnt in d["counts"].items():
    cnt = np.array(cnt)
    N = cnt.sum()
    ent = bit("ENT")
    ne = cnt[ent].sum()

    def fr(mask):
        return cnt[mask & ent].sum() / ne

    r = {
        "N": int(N), "frac_ent": ne / N,
        "P3PPT": fr(bit("P3PPT")), "D3": fr(bit("D3")), "OPPT3": fr(bit("OPPT3")), "C3": fr(bit("C3")),
        "OPPT3|C3": fr(bit("OPPT3") | bit("C3")),
        "C3&~OPPT3": fr(bit("C3") & ~bit("OPPT3")), "OPPT3&~C3": fr(bit("OPPT3") & ~bit("C3")),
        "C3&~OPPT3_all": cnt[bit("C3") & ~bit("OPPT3")].sum() / N,
        "C4": fr(bit("C4")), "C4pos": fr(bit("C4pos")), "P3PPT|C4": fr(bit("P3PPT") | bit("C4")),
        "C4&~P3PPT": fr(bit("C4") & ~bit("P3PPT")), "OPPT3|C4": fr(bit("OPPT3") | bit("C4")),
        "OPPT3|C3|C4": fr(bit("OPPT3") | bit("C3") | bit("C4")),
        "C4&~(OPPT3|C3)": fr(bit("C4") & ~bit("OPPT3") & ~bit("C3")),
        "D4=OPPT4": fr(bit("D4")),
    }
    # Venn diagram for k = 3: (P3PPT, OPPT3, C3) as fractions of the entangled states
    venn = {}
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                m = (bit("P3PPT") == a) & (bit("OPPT3") == b) & (bit("C3") == c)
                venn[f"P3PPT={a},OPPT3={b},C3={c}"] = fr(m)
    r["venn3"] = venn
    res[name] = r
json.dump(res, open(out("criteria_comparison", "tables_mc2x2.json"), "w"), indent=1)

cols = ["frac_ent", "P3PPT", "D3", "OPPT3", "C3", "OPPT3|C3", "C3&~OPPT3", "C4", "P3PPT|C4", "OPPT3|C4",
        "OPPT3|C3|C4", "C4&~(OPPT3|C3)", "D4=OPPT4"]
L = ["| ensemble | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
for name, r in res.items():
    L.append(f"| {name} | " + " | ".join(f"{100*r[c]:.2f}" for c in cols) + " |")
L.append("")
L.append("Venn diagram, k = 3 (fraction of the entangled states; P3PPT, OPPT3, C3):")
L.append("| ensemble | " + " | ".join(res["HS"]["venn3"].keys()) + " |")
L.append("|" + "---|" * 9)
for name, r in res.items():
    L.append(f"| {name} | " + " | ".join(f"{100*v:.2f}" for v in r["venn3"].values()) + " |")
open(out("criteria_comparison", "tables_mc2x2.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
