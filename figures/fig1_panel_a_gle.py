"""Figure 1(a), drawing layer: only reads figures/data/fig1_panel_a.json and returns the lines of the GLE script
for the area of panel (a) (0..AW mm, Y_ROW..TOP). Called from fig1_landscape_draw.py (one GLE file, -cairo mode)."""
import json, os, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from repo_paths import fig_inp, fig_out
def lines(HERE, G, cm, rgb, mix, text, col):
    J = json.load(open(fig_inp("data", "fig1_panel_a.json")))
    AW, BY, PH = G["AW"], G["Y_ROW"], G["H1"]
    T = np.array(J["tet"]); lo, hi = T.min(0), T.max(0)
    s = min((AW - 10.0) / (hi[0] - lo[0]), (PH - 9.0) / (hi[1] - lo[1]))
    ox = AW / 2 - s * (lo[0] + hi[0]) / 2; oy = BY + 4.2 - s * lo[1]
    Q = lambda p: (ox + s * p[0], oy + s * p[1])
    L = []
    def poly(pts, close=False):
        pts = [Q(p) for p in pts]
        o = ["amove %s %s" % (cm(pts[0][0]), cm(pts[0][1]))] + ["aline %s %s" % (cm(x), cm(y)) for x, y in pts[1:]]
        return o + (["closepath"] if close else [])
    def fill(pts, c, a):
        L.extend(["begin path fill rgba(%.4f,%.4f,%.4f,%.3f)" % (*c, a)] + poly(pts, True) + ["end path"])
    def stroke(pts, c, lw, ls=1, dash=0.03):
        L.extend(["set color " + rgb(c), "set lwidth %.4f" % lw, "set lstyle %d" % ls, "set dashlen %.3f" % dash] + poly(pts) + ["set lstyle 1"])
    SEPG = (0.62, 0.62, 0.62); RED = col("0.88"); BLUE = col("0.12"); INK = (0.102,) * 3; DK = (0.18,) * 3
    # 1. back faces of the octahedron
    for f in J["oct_faces"]:
        if not f["front"]: fill(f["pts"], SEPG, 0.16)
    # 2. caps from back to front: C3 (red), inside C4 (blue)
    order = sorted(range(4), key=lambda k: J["caps"]["C3"][k]["depth"])
    for k in order:
        for key, c, a in (("C3", RED, 0.30), ("C4", BLUE, 0.42)):
            cp = J["caps"][key][k]
            for sil in cp["sil"]: fill(sil, c, a)
            for ln in cp["lines"][::2]:
                pts = [Q(p) for p, v in ln]
                L.extend(["set color rgba(%.4f,%.4f,%.4f,0.45)" % tuple(c), "set lwidth 0.005", "amove %s %s" % (cm(pts[0][0]), cm(pts[0][1]))] + ["aline %s %s" % (cm(x), cm(y)) for x, y in pts[1:]])
            for sil in cp["sil"]: stroke(sil + [sil[0]], c, 0.010)
    # 3. front faces of octahedron and edges
    for f in J["oct_faces"]:
        if f["front"]: fill(f["pts"], SEPG, 0.12)
    for e in J["oct_edges"]:
        stroke(e["pts"], mix(SEPG, 0.0) if e["front"] else mix(SEPG, 0.3), 0.012 if e["front"] else 0.009, 1 if e["front"] else 3, 0.035)
    # 4. axes <XX>, <YY>, <ZZ>
    L.extend(["set arrowsize 0.10", "set arrowangle 20"])
    for a in J["axes"]:
        (x0, y0), (x1, y1) = Q(a["from"]), Q(a["to"])
        L.extend(["set color " + rgb((0.45,) * 3), "set lwidth 0.012", "amove %s %s" % (cm(x0), cm(y0)), "aline %s %s arrow end" % (cm(x1), cm(y1))])
    # 5. edges of tetrahedron
    for i, j, dep in J["tet_edges"]:
        stroke([J["tet"][i], J["tet"][j]], DK, 0.018)
    # 6. Werner line and markers
    W = J["werner"]; stroke([W["from"], W["to"]], (0.05,) * 3, 0.07)
    x, y = Q(W["p_third"]); L.extend(["set color " + rgb((0.05,) * 3), "amove %s %s" % (cm(x), cm(y)), "circle %s fill %s" % (cm(0.68), rgb((0.05,) * 3))])
    x, y = Q(W["p_C4"]); h = 0.70
    L.extend(["set color " + rgb(INK), "set lwidth 0.018", "amove %s %s" % (cm(x - h), cm(y - h)), "box %s %s fill %s" % (cm(2 * h), cm(2 * h), rgb(BLUE))])
    for v in J["tet"]:
        x, y = Q(v); L.extend(["set color " + rgb(DK), "amove %s %s" % (cm(x), cm(y)), "circle %s fill %s" % (cm(0.75), rgb(DK))])
    # 7. labels: axes and Bell states
    for a, lab, dx, dy in zip(J["axes"], (r"$\langle XX\rangle$", r"$\langle YY\rangle$", r"$\langle ZZ\rangle$"), (1.2, 1.4, 1.6), (1.6, 0.9, 0.0)):
        x, y = Q(a["to"]); text(x + dx, y + dy, lab, "lc")
    for v, lab, dx, dy, j in zip(J["tet"], (r"$\Psi{-}$", r"$\Phi{-}$", r"$\Phi{+}$", r"$\Psi{+}$"), (2.6, 2.0, -1.6, 0.8), (-2.2, 0.3, 2.0, -2.6), ("lc", "lc", "rc", "lc")):
        x, y = Q(v); text(x + dx, y + dy, lab, j)
    # 8. legends (8 pt): left and right upper corner
    FS8 = 8.0 * 0.3528 / 10; L.append("set hei %.4f" % FS8)
    TOP = BY + PH; dy = 3.7; x0 = 0.4; y = TOP - 2.6
    def sw_line(x, y, c, lw): L.extend(["set color " + rgb(c), "set lwidth %.3f" % lw, "amove %s %s" % (cm(x), cm(y)), "aline %s %s" % (cm(x + 5.0), cm(y))])
    L.extend(["amove %s %s" % (cm(x0), cm(y - 1.1)), "begin path fill rgba(%.3f,%.3f,%.3f,0.35)" % SEPG, "box %s %s" % (cm(5.0), cm(2.2)), "end path",
              "set color " + rgb(SEPG), "set lwidth 0.025", "amove %s %s" % (cm(x0), cm(y - 1.1)), "box %s %s" % (cm(5.0), cm(2.2))])
    text(x0 + 6.6, y, "separable", "lc")
    sw_line(x0, y - dy, RED, 0.10); text(x0 + 6.6, y - dy, r"$|$C3$|$ = 1/36", "lc")
    sw_line(x0, y - 2 * dy, BLUE, 0.10); text(x0 + 6.6, y - 2 * dy, r"$|$C4$|$ = 1/27", "lc")
    xr = AW - 24.5
    sw_line(xr, y, (0.05,) * 3, 0.07); text(xr + 6.6, y, "Werner line", "lc")
    L.extend(["set color " + rgb((0.05,) * 3), "amove %s %s" % (cm(xr + 2.5), cm(y - dy)), "circle %s fill %s" % (cm(0.9), rgb((0.05,) * 3))]); text(xr + 6.6, y - dy, "p = 1/3", "lc")
    L.extend(["set color " + rgb(INK), "set lwidth 0.018", "amove %s %s" % (cm(xr + 1.7), cm(y - 2 * dy - 0.8)), "box %s %s fill %s" % (cm(1.6), cm(1.6), rgb(BLUE))]); text(xr + 6.6, y - 2 * dy, "p = %.3f" % W["pw"], "lc")
    L.append("set hei %.4f" % (7.0 * 0.3528 / 10))
    return L
