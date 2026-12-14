#!/usr/bin/env python3
"""Data layer of figure 1 (Bell-diagonal section (t1, t2, t3) and correlation ellipsoids).
Compute-if-missing: writes figures/data/fig1_landscape.npz (--recompute forces; checkpoint after every stage in
figures/data/fig1_landscape_part.npz) and the palette samples figures/data/fig1_turbo.json used by the Blender scenes.
Formulas: for T = diag(t1, t2, t3), r = s = 0:  C3 = C4 = (3/4) det T = (3/4) t1 t2 t3.
Tetrahedron of Bell-diagonal states: vertices (-1,-1,-1), (-1,1,1), (1,-1,1), (1,1,-1); octahedron |t1|+|t2|+|t3| <= 1 = separable states.
Thresholds: |C3| > 1/36  <=>  |t1 t2 t3| > 1/27;   |C4| > 1/27  <=>  |t1 t2 t3| > 4/81.
The measured Werner thresholds come from data/processed/comparison_noDD_DD/K1/loo.json (run with DD, code/hardware/).
Grid: N_GRID = 170 points per axis (marching tetrahedra), as used for the rendered scenes."""
import os, json, sys
from pathlib import Path
import numpy as np
import matplotlib
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from repo_paths import inp, fig_inp, fig_out
OUT = str(fig_out("data", "fig1_landscape.npz"))
N = int(os.environ.get("N_GRID", 170))
TET = np.array([[-1, -1, -1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]], float)

def inside_margins(P):
    """margins of the tetrahedron inequalities (>= 0 inside): 1 - (linear form) for the 4 faces"""
    t1, t2, t3 = P[..., 0], P[..., 1], P[..., 2]
    return np.stack([1 - (t1 + t2 + t3), 1 - (t1 - t2 - t3), 1 - (-t1 + t2 - t3), 1 - (-t1 - t2 + t3)], -1)

def h_cap(P, c):
    """>= 0 inside the cap {-t1 t2 t3 >= c} within the tetrahedron (the octants containing a vertex such as (-1,-1,-1))"""
    det = P[..., 0] * P[..., 1] * P[..., 2]
    return np.minimum(-det - c, inside_margins(P).min(-1))

def surface(F, X, Y, Z):
    nx, ny, nz = F.shape
    idx = np.arange(nx * ny * nz).reshape(F.shape)
    pos = np.stack([X, Y, Z], -1).reshape(-1, 3); val = F.reshape(-1)
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    tets = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]
    def cidx(c):
        dx, dy, dz = corners[c]
        return idx[dx:nx - 1 + dx, dy:ny - 1 + dy, dz:nz - 1 + dz].reshape(-1)
    C = [cidx(c) for c in range(8)]
    # triangles as triples of edges (a, b) with a < b
    tri_edges = []
    for t in tets:
        I = np.stack([C[t[k]] for k in range(4)], 1)
        S = val[I] >= 0
        n = S.sum(1)
        m = (n > 0) & (n < 4)
        I, S = I[m], S[m]
        n = n[m]
        # normalisation: for n == 3 flip the signs (one "lone" vertex); n == 1 or 3 -> triangle; n == 2 -> quadrilateral
        flip = n == 3
        S = np.where(flip[:, None], ~S, S)
        n1 = (S.sum(1) == 1)
        # --- triangles: the lone vertex and the three others
        if n1.any():
            Ii, Si = I[n1], S[n1]
            lone = Si.argmax(1)
            rows = np.arange(len(Ii))
            others = np.array([[j for j in range(4) if j != l] for l in range(4)])
            o = others[lone]
            a = Ii[rows, lone]
            e = np.stack([np.stack([a, Ii[rows, o[:, k]]], 1) for k in range(3)], 1)   # (m,3,2)
            tri_edges.append(e)
        # --- quadrilaterals: two vertices "in", two "out"
        n2 = (S.sum(1) == 2)
        if n2.any():
            Ii, Si = I[n2], S[n2]
            ins = np.array([np.where(s)[0] for s in Si]); outs = np.array([np.where(~s)[0] for s in Si])
            rows = np.arange(len(Ii))
            a0, a1 = Ii[rows, ins[:, 0]], Ii[rows, ins[:, 1]]
            b0, b1 = Ii[rows, outs[:, 0]], Ii[rows, outs[:, 1]]
            # cut edges (a0,b0), (a0,b1), (a1,b1), (a1,b0) -> quadrilateral in this order
            q = np.stack([np.stack([a0, b0], 1), np.stack([a0, b1], 1), np.stack([a1, b1], 1), np.stack([a1, b0], 1)], 1)  # (m,4,2)
            tri_edges.append(q[:, [0, 1, 2], :]); tri_edges.append(q[:, [0, 2, 3], :])
    if not tri_edges:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    E = np.concatenate(tri_edges, 0).reshape(-1, 2)                    # (3*ntri,2)
    lo, hi = E.min(1), E.max(1)
    key = lo.astype(np.int64) * pos.shape[0] + hi
    uk, inv = np.unique(key, return_inverse=True)
    ulo, uhi = uk // pos.shape[0], uk % pos.shape[0]
    fa, fb = val[ulo], val[uhi]
    tpar = fa / (fa - fb)
    V = pos[ulo] + (pos[uhi] - pos[ulo]) * tpar[:, None]
    Fc = inv.reshape(-1, 3)
    return V, Fc

def cap_mesh(c, n=N):
    g = np.linspace(-1.02, 1.02, n)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    P = np.stack([X, Y, Z], -1)
    F = h_cap(P, c)
    return surface(F, X, Y, Z)

def main():
    palette()
    if fig_inp("data", "fig1_landscape.npz").exists() and "--recompute" not in sys.argv:
        print("exists:", fig_inp("data", "fig1_landscape.npz")); return
    res = {}
    c3 = 1 / 27          # |t1 t2 t3| = 1/27  <=>  |C3| = 1/36 (C = (3/4) t1 t2 t3)
    c4 = 4 / 81          # |t1 t2 t3| = 4/81  <=>  |C4| = 1/27
    for name, c in (("cap_C3", c3), ("cap_C4", c4)):
        V, Fc = cap_mesh(c)
        res[name + "_V"] = V; res[name + "_F"] = Fc
        print(name, V.shape, Fc.shape)
        np.savez_compressed(OUT.replace(".npz", "_part.npz"), **res)    # checkpoint
    res["tetra_V"] = TET
    res["c3_level"] = c3; res["c4_level"] = c4
    # Werner line t = -p(1,1,1), p in [0,1]
    p = np.linspace(0, 1, 201)
    res["werner_p"] = p; res["werner_T"] = -p[:, None] * np.ones((1, 3))
    res["werner_C"] = 0.75 * (-p) ** 3
    res["p_ideal_ent"] = 1 / 3                       # t = (-1/3,-1/3,-1/3) lies on a face of the octahedron
    res["p_ideal_C3"] = (1 / 27) ** (1 / 3)          # |t1t2t3| = p^3 = 1/27  -> 1/3
    res["p_ideal_C4"] = (4 / 81) ** (1 / 3)          # 0.3669
    # hardware data (Werner family, run with DD): thresholds p for C3 and C4 from the bootstrap; key "zmierzone" of the archived output = calibration on product tuples
    hw = json.load(open(inp("processed", "comparison_noDD_DD", "K1", "loo.json")))["werner"]["zmierzone"]
    s = hw["summary"]
    res["hw_p_C3"] = s["p_cross_C3"]; res["hw_p_C3_err"] = s["p_cross_C3_err"]
    res["hw_p_C4"] = s["p_cross_C4"]; res["hw_p_C4_err"] = s["p_cross_C4_err"]
    tab = hw["table"]
    res["hw_p"] = np.array([r["p"] for r in tab]); res["hw_C3"] = np.array([r["C3"] for r in tab]); res["hw_C3_err"] = np.array([r["C3_err"] for r in tab])
    res["hw_C4"] = np.array([r["C4"] for r in tab]); res["hw_C4_err"] = np.array([r["C4_err"] for r in tab])
    # correlation ellipsoids: T = diag(...) (image of the Bloch sphere); all states checked for physicality and separability
    ELL = {"sep_ext_plus": (1 / 3, 1 / 3, 1 / 3),           # rho_+: C3 = +1/36 (C4 = +1/27 with r = s != 0)
           "sep_ext_minus": (-1 / 3, -1 / 3, -1 / 3),       # rho_-: C3 = -1/36
           "sep_aniso": (0.4, -0.3, 0.2),                    # separable (sum |t_i| = 0.9), left-handed, small volume
           "ent_aniso": (-0.7, -0.5, -0.3)}                  # entangled Bell-diagonal (sum |t_i| = 1.5), detected
    names = list(ELL); Ts = np.array([ELL[k] for k in names])
    res["ell_names"] = np.array(names); res["ell_T"] = Ts
    res["ell_det"] = Ts.prod(1); res["ell_C3"] = 0.75 * Ts.prod(1)
    res["ell_physical"] = (inside_margins(Ts).min(-1) >= -1e-12)
    res["ell_separable"] = np.abs(Ts).sum(1) <= 1 + 1e-12
    np.savez_compressed(OUT, **res)
    print("wrote", OUT)
    for k, T, d, ph, sp in zip(names, Ts, res["ell_C3"], res["ell_physical"], res["ell_separable"]):
        print(f"{k:14s} T={tuple(np.round(T,3))} C3={d:+.4f} physical={ph} separable={sp}")

def palette():
    """Samples of the matplotlib turbo palette for Blender: categories 0.12/0.3/0.5/0.7/0.88 and a 256-entry table + luminance.
    Category 0.5 is the dark green turbo(0.40)*0.65 (#2da055, contrast 3.3:1 against white) instead of the light lime turbo(0.50)."""
    t = matplotlib.colormaps["turbo"]
    tab = [list(map(float, t(x)[:3])) for x in np.linspace(0, 1, 256)]
    cat = {str(x): list(map(float, t(x)[:3])) for x in (0.12, 0.3, 0.5, 0.7, 0.88)}
    cat['0.5'] = [float(v) for v in (np.array(t(0.40)[:3]) * 0.65)]
    def lum(c):
        lin = [(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for v in c]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    L = {k: round(lum(v), 3) for k, v in cat.items()}
    json.dump({"tab": tab, "cat": cat, "lum_cat": L}, open(fig_out("data", "fig1_turbo.json"), "w"))

if __name__ == "__main__":
    main()
