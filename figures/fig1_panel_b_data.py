"""Figure 1(b), data layer: orthographic projection of the correlation ellipsoids T(Bloch sphere) of four states.
Reads figures/data/fig1_landscape.npz (ell_T, ell_C3, ell_separable) and fig1_turbo.json.
Writes figures/data/fig1_panel_b.json (model units; drawn by fig1_landscape_draw.py)."""
import os, sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from repo_paths import fig_inp, fig_out
HERE = os.path.dirname(os.path.abspath(__file__))
D = np.load(fig_inp("data", "fig1_landscape.npz"), allow_pickle=True)
TURBO = json.load(open(fig_inp("data", "fig1_turbo.json")))["tab"]
AZ, EL = np.radians(35.0), np.radians(20.0)
d = np.array([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)])      # to observer
right = np.array([-np.sin(AZ), np.cos(AZ), 0.0]); up = np.cross(d, right)
P = np.vstack([right, up])
th = np.linspace(0, 2 * np.pi, 361)
ARROW = 1.35            # arrows T e_i extended
out = {"az_deg": 35.0, "el_deg": 20.0, "arrow_factor": ARROW, "ref_radius": 1 / 3, "states": [], "turbo": TURBO,
       "axes2d": [list(P @ np.eye(3)[i]) for i in range(3)]}
for nm, t, c3, sep in zip(D["ell_names"], D["ell_T"], D["ell_C3"], D["ell_separable"]):
    t = np.asarray(t, float); T = np.diag(t); A = P @ T
    w, V = np.linalg.eigh(A @ A.T); L = V @ np.diag(np.sqrt(np.clip(w, 0, None)))
    outline = (L @ np.vstack([np.cos(th), np.sin(th)])).T
    eq = []
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        u = np.zeros((3, th.size)); u[i] = np.cos(th); u[j] = np.sin(th)
        x = T @ u; n = x / (t[:, None] ** 2); vis = (d @ n) > 0
        eq.append({"pts": (P @ x).T.tolist(), "vis": vis.tolist()})
    arrows = [(P @ (ARROW * t[i] * np.eye(3)[i])).tolist() for i in range(3)]
    ratio = abs(c3) / (1 / 36)
    out["states"].append({"name": str(nm), "t": t.tolist(), "detT": float(np.prod(t)), "C3": float(c3), "ratio": float(ratio),
        "separable": bool(sep), "handed": "right-handed" if np.prod(t) > 0 else "left-handed",
        "color": TURBO[int(round(min(ratio / 3, 1) * (len(TURBO) - 1)))], "outline": outline.tolist(), "equators": eq, "arrows": arrows})
    assert abs(c3 - 0.75 * np.prod(t)) < 1e-12
json.dump(out, open(fig_out("data", "fig1_panel_b.json"), "w"))
for s in out["states"]: print(s["name"], s["t"], "C3=%.5f" % s["C3"], "|C3|/(1/36)=%.3f" % s["ratio"], s["handed"], "sep" if s["separable"] else "ent")
