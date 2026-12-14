"""Figure 1(a), data layer: Bell-diagonal slice T = diag(t1,t2,t3) in orthographic projection.
Caps |C3| = 1/36 (t1 t2 t3 = -1/27) and |C4| = 1/27 (t1 t2 t3 = -4/81) at the four Bell states, computed analytically
(parametric mesh; silhouette = union of the projected quadrilaterals, shapely). Needs numpy and shapely.
Writes figures/data/fig1_panel_a.json (model units)."""
import os, sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from repo_paths import fig_inp, fig_out
from shapely.geometry import Polygon
from shapely.ops import unary_union
HERE = os.path.dirname(os.path.abspath(__file__))
D = np.load(fig_inp("data", "fig1_landscape.npz"), allow_pickle=True)
AZ, EL = np.radians(-52.0), np.radians(20.0)              # view as in Blender render (scene A, view 0)
d = np.array([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)])
right = np.array([-np.sin(AZ), np.cos(AZ), 0.0]); up = np.cross(d, right); P = np.vstack([right, up])
pr = lambda X: (np.atleast_2d(X) @ P.T)
TET = np.asarray(D["tetra_V"], float)                     # (-1,-1,-1) Psi-, (-1,1,1) Phi-, (1,-1,1) Phi+, (1,1,-1) Psi+
S = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
margin = lambda X: (1 - X @ S.T).min(-1)                  # >= 0 inside tetrahedron
OV = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
OF = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
out = {"az_deg": -52.0, "el_deg": 20.0}
out["tet"] = pr(TET).tolist()
out["tet_edges"] = [[i, j, float(d @ (TET[i] + TET[j]) / 2)] for i in range(4) for j in range(i + 1, 4)]
out["oct_faces"] = [{"pts": pr(OV[list(f)]).tolist(), "front": bool(d @ np.cross(OV[f[1]] - OV[f[0]], OV[f[2]] - OV[f[0]]) > 0)} for f in OF]
edges = sorted({tuple(sorted((f[k], f[(k + 1) % 3]))) for f in OF for k in range(3)})
fr = {i: [] for i in range(8)}
def edge_front(a, b):   # front edge, if belongs to face facing observer
    return any(out["oct_faces"][k]["front"] for k, f in enumerate(OF) if a in f and b in f)
out["oct_edges"] = [{"pts": pr(OV[[a, b]]).tolist(), "front": edge_front(a, b)} for a, b in edges]
out["axes"] = [{"from": pr(-1.12 * e)[0].tolist(), "to": pr(1.18 * e)[0].tolist(), "tip": pr(1.25 * e)[0].tolist()} for e in np.eye(3)]
pw = float(D["p_ideal_C4"]); one = np.ones(3)
out["werner"] = {"from": pr(0 * one)[0].tolist(), "to": pr(-one)[0].tolist(), "p_third": pr(-one / 3)[0].tolist(), "p_C4": pr(-pw * one)[0].tolist(), "pw": pw}
FLIPS = [np.array(f, float) for f in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]   # singlet -> subsequent vertices
def cap(c, n=260):
    """cap at the singlet: a_i = -t_i > 0, a1 a2 a3 = c, inside the tetrahedron; logarithmic mesh in (a1, a2)"""
    g = np.exp(np.linspace(np.log(c), 0, n))
    A1, A2 = np.meshgrid(g, g, indexing="ij"); A3 = c / (A1 * A2)
    X = -np.stack([A1, A2, A3], -1); ok = (A3 <= 1) & (margin(X) >= -1e-12)
    return X, ok
caps = {}
for key, c in (("C3", 1 / 27), ("C4", 4 / 81)):
    X, ok = cap(c); quads_ok = ok[:-1, :-1] & ok[1:, :-1] & ok[1:, 1:] & ok[:-1, 1:]
    res = []
    for f in FLIPS:
        Y = X * f; Q = pr(Y.reshape(-1, 3)).reshape(Y.shape[0], Y.shape[1], 2)
        polys = [Polygon([Q[i, j], Q[i + 1, j], Q[i + 1, j + 1], Q[i, j + 1]]).buffer(1e-6) for i, j in zip(*np.where(quads_ok))]
        U = unary_union(polys).buffer(0)
        geoms = list(U.geoms) if hasattr(U, "geoms") else [U]
        sil = [np.asarray(gm.exterior.coords).tolist() for gm in geoms if gm.area > 1e-5]
        # lines of constant a3 (and symmetrically a1, a2) on surface, with visibility flag (normal to observer)
        lines = []
        for lev in np.exp(np.linspace(np.log(c) + 0.35 * (0 - np.log(c)), -0.05, 5)):
            for ax in range(3):
                a = np.exp(np.linspace(np.log(c), 0, 900)); b = c / (a * lev)
                tri = np.zeros((a.size, 3)); o = [k for k in range(3) if k != ax]
                tri[:, ax] = lev; tri[:, o[0]] = a; tri[:, o[1]] = b
                Z = -tri * f; good = (b <= 1) & (margin(Z) >= 0)
                n = np.stack([Z[:, 1] * Z[:, 2], Z[:, 0] * Z[:, 2], Z[:, 0] * Z[:, 1]], 1)   # grad(t1 t2 t3)
                vis = (n @ d) * np.sign(-1) > 0          # outer side of cap: direction of decreasing t1t2t3 (towards vertex)
                seg = []
                for p, gd, v in zip(pr(Z), good, vis):
                    if gd: seg.append((p.tolist(), bool(v)))
                    elif len(seg) > 1: lines.append(seg); seg = []
                    else: seg = []
                if len(seg) > 1: lines.append(seg)
        res.append({"vertex": int(len(res)), "sil": sil, "lines": lines, "depth": float(d @ (-f))})
    caps[key] = res
out["caps"] = caps
json.dump(out, open(fig_out("data", "fig1_panel_a.json"), "w"))
print({k: [len(v["sil"]) for v in caps[k]] for k in caps}, "lines:", {k: sum(len(v["lines"]) for v in caps[k]) for k in caps})
