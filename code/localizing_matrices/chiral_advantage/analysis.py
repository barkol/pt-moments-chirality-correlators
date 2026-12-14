"""Tables from the mc_chiral.py checkpoints -> data/localizing_matrices/chiral_advantage/results_<dim>.json and tables_<dim>.md.
Percentages are of ENTANGLED states, +-1 sigma binomial; overlap fractions within A_k = (a) & ~OPPT_k
with Wilson 95% intervals. Also a reproduction gate against the independent run observable_2x3/tables_<dim>.json
(other seeds). (a) = full matrices G, (b) = PT-averaged matrices (G(rho) + G(rho^Gamma))/2, T = G(rho^Gamma).
Usage: python code/localizing_matrices/chiral_advantage/analysis.py 2x3|2x2"""
import glob, json, os
import numpy as np
import sys
from pathlib import Path
_CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_CODE), str(_CODE / "criteria_comparison"), str(_CODE / "localizing_matrices")]
from repo_paths import inp, out  # noqa: E402

DIM = sys.argv[1] if len(sys.argv) > 1 else "2x3"
root = str(inp("localizing_matrices", "chiral_advantage", f"mc_{DIM}"))
REF = json.load(open(inp("localizing_matrices", "observable_2x3", f"tables_{DIM}.json")))


def pc(mask, base):
    n = int(base.sum()); c = int((mask & base).sum())
    p = c / n if n else float("nan")
    return [100 * p, 100 * np.sqrt(p * (1 - p) / n) if n else float("nan"), c]


def wilson(c, n, z=1.96):
    if n == 0:
        return [float("nan")] * 3
    p = c / n; den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [100 * p, 100 * (mid - h), 100 * (mid + h)]


def load_parts(ens):
    fs = sorted(glob.glob(f"{root}/{ens}/part_*.npz"))
    B, LM = [], []
    for f in fs:
        z = np.load(f)
        keys = list(z["keys"]); lkeys = list(z["lkeys"])
        B.append(np.unpackbits(z["bits"], axis=0, count=int(z["n"])).astype(bool)); LM.append(z["lmin"])
    B = np.concatenate(B); LM = np.concatenate(LM)
    return {k: B[:, i] for i, k in enumerate(keys)}, {k: LM[:, i] for i, k in enumerate(lkeys)}, len(fs)


res, md = {}, [f"# {DIM}: advantage of the localizing matrices over p_k-OPPT and the part odd under partial transposition\n",
               "Percentages: % of the entangled states (+-1 sigma). Shares within A_k = (a) & ~OPPT_k: % with 95% Wilson interval.\n"]
for ens in sorted(os.listdir(root)):
    F, LM, nf = load_parts(ens)
    ent = F["ENT"]
    r = {"N": int(len(ent)), "parts": nf, "N_ent": int(ent.sum())}
    if ens.startswith("CONTROL"):
        fired = {k: int(v.sum()) for k, v in F.items() if k != "ENT" and v.any()}
        r["ent"] = int(ent.sum()); r["fired"] = fired
        r["min_lmin_F"] = float(min(v.min() for k, v in LM.items() if k.startswith("F:")))
        r["min_lmin_S"] = float(min(v.min() for k, v in LM.items() if k.startswith("S:")))
        r["min_lmin_T"] = float(min(v.min() for k, v in LM.items() if k.startswith("T:")))
        res[ens] = r; continue
    any_ = lambda tag, pre: np.any([v for k, v in F.items() if k.startswith(tag + ":" + pre)], 0)
    G = {}
    for tag in ("F", "S", "T"):
        G[f"{tag}3"] = any_(tag, "L3")
        G[f"{tag}4"] = G[f"{tag}3"] | any_(tag, "L4")
    for k in (3, 4):
        O = F[f"OPPT{k}"]; C = F[f"C{k}"]
        a, b, t = G[f"F{k}"], G[f"S{k}"], G[f"T{k}"]
        A = ent & a & ~O
        rk = {"ent%": 100 * ent.mean(), f"OPPT{k}": pc(O, ent), "a": pc(a, ent), "b": pc(b, ent),
              "a&~O": pc(a & ~O, ent), "b&~O": pc(b & ~O, ent), "C&~O": pc(C & ~O, ent),
              "(b|C)&~O": pc((b | C) & ~O, ent), "(a|T)&~O": pc((a | t) & ~O, ent),
              "(b|C3|C4)&~O": pc((b | F["C3"] | F["C4"]) & ~O, ent),
              "b&~a&~O": pc(b & ~a & ~O, ent), "C&~a&~O": pc(C & ~a & ~O, ent),
              "nA": int(A.sum())}
        nA = int(A.sum())
        rk["a&~O among ~O"] = pc(a & ~O, ent & ~O)      # fraction of the states missed by OPPT_k
        rk["b&~O among ~O"] = pc(b & ~O, ent & ~O)
        rk["A_in_b"] = wilson(int((A & b).sum()), nA)
        rk["A_in_C"] = wilson(int((A & C).sum()), nA)
        rk["A_in_b|C"] = wilson(int((A & (b | C)).sum()), nA)
        rk["A_in_b|C3|C4"] = wilson(int((A & (b | F["C3"] | F["C4"])).sum()), nA)
        rk["A_in_T"] = wilson(int((A & t).sum()), nA)
        # fraction of (a)&~O lost when the odd part is removed
        rk["lost_%"] = wilson(int((A & ~b).sum()), nA)
        if k == 4:
            # 4-copy part only (exclude states already caught by 3-copy matrices)
            a4 = any_("F", "L4"); b4 = any_("S", "L4")
            A4 = ent & a4 & ~O
            rk["L4only: a&~O"] = pc(a4 & ~O, ent); rk["L4only: b&~O"] = pc(b4 & ~O, ent)
            rk["L4only: A_in_b"] = wilson(int((A4 & b4).sum()), int(A4.sum()))
        r[f"k{k}"] = rk
    res[ens] = r

# reproduction gate
gate = {}
for ens, r in res.items():
    if ens.startswith("CONTROL") or ens not in REF:
        continue
    g = {}
    pairs = [("OPPT3", r["k3"]["OPPT3"], REF[ens]["OPPT3"]), ("NCL3", r["k3"]["a"], REF[ens]["NCL3"]),
             ("NCL3&~OPPT3", r["k3"]["a&~O"], REF[ens]["NCL3&~OPPT3"]), ("C3&~OPPT3", r["k3"]["C&~O"], REF[ens]["C3&~OPPT3"])]
    if DIM == "2x3":
        pairs += [("OPPT4", r["k4"]["OPPT4"], REF[ens]["OPPT4"]), ("NCL4", r["k4"]["a"], REF[ens]["NCL4"]),
                  ("NCL4&~OPPT4", r["k4"]["a&~O"], REF[ens]["NCL4&~OPPT4"]), ("C4&~OPPT4", r["k4"]["C&~O"], REF[ens]["C4&~OPPT4"])]
    for name, this, ref in pairs:
        s = np.hypot(this[1], ref[1])
        z = (this[0] - ref[0]) / s if s > 0 else (0.0 if abs(this[0] - ref[0]) < 1e-9 else float("inf"))
        g[name] = {"chiral_run": this[0], "reference_run": ref[0], "z": z}
    gate[ens] = g
res["_reproduction_gate"] = gate
json.dump(res, open(out("localizing_matrices", "chiral_advantage", f"results_{DIM}.json"), "w"), indent=1)

f = lambda t: f"{t[0]:.2f} ± {t[1]:.2f}" if t[1] >= 0.005 else f"{t[0]:.3f}"
w = lambda t: f"{t[0]:.1f} [{t[1]:.1f}; {t[2]:.1f}]"
ens_list = [e for e in res if not e.startswith("CONTROL") and not e.startswith("_")]
for k in ((3,) if DIM == "2x2" else (3, 4)):
    md.append(f"\n## k = {k}\n")
    md.append(f"| ensemble | N | entangled | p{k}-OPPT | (a) full | **(a)&~OPPT** | (b) PT-averaged &~OPPT | (c) C{k}&~OPPT | "
              f"(d) (b|C{k})&~OPPT | |A| | A in (b) % | A in (b|C{k}) % | A in (b|C3|C4) % | lost by averaging % |")
    md.append("|" + "---|" * 14)
    for e in ens_list:
        r = res[e]; q = r[f"k{k}"]
        md.append(f"| {e} | {r['N']} | {q['ent%']:.1f} | {f(q[f'OPPT{k}'])} | {f(q['a'])} | **{f(q['a&~O'])}** | "
                  f"{f(q['b&~O'])} | {f(q['C&~O'])} | {f(q['(b|C)&~O'])} | {q['nA']} | {w(q['A_in_b'])} | "
                  f"{w(q['A_in_b|C'])} | {w(q['A_in_b|C3|C4'])} | {w(q['lost_%'])} |")
    md.append(f"\nDiagnostics k = {k}: (a|T)&~OPPT [T = L(rho^Gamma)], A in T, b&~a&~OPPT, C&~a&~OPPT\n")
    md.append("| ensemble | (a|T)&~OPPT | A in T % | (b)&~(a)&~OPPT | C&~(a)&~OPPT |" + (" L4: a&~OPPT | L4: b&~OPPT | L4: A in b % |" if k == 4 else ""))
    md.append("|" + "---|" * (5 + (3 if k == 4 else 0)))
    for e in ens_list:
        q = res[e][f"k{k}"]
        extra = f" {f(q['L4only: a&~O'])} | {f(q['L4only: b&~O'])} | {w(q['L4only: A_in_b'])} |" if k == 4 else ""
        md.append(f"| {e} | {f(q['(a|T)&~O'])} | {w(q['A_in_T'])} | {f(q['b&~a&~O'])} | {f(q['C&~a&~O'])} |" + extra)
md.append("\n## Controls (every criterion must stay silent)\n\n| ensemble | N | entangled | alarms | min lambda_min/||L|| F | S | T |\n|---|---|---|---|---|---|---|")
for e in res:
    if e.startswith("CONTROL"):
        r = res[e]
        md.append(f"| {e} | {r['N']} | {r['ent']} | {r['fired'] or 0} | {r['min_lmin_F']:.2e} | {r['min_lmin_S']:.2e} | {r['min_lmin_T']:.2e} |")
md.append("\n## Reproduction gate (observable_2x3 run, other seeds): z = (this run - reference run)/sigma\n\n| ensemble | quantity | this run | reference run | z |\n|---|---|---|---|---|")
for e, g in gate.items():
    for n, v in g.items():
        md.append(f"| {e} | {n} | {v['chiral_run']:.3f} | {v['reference_run']:.3f} | {v['z']:+.2f} |")
open(out("localizing_matrices", "chiral_advantage", f"tables_{DIM}.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
