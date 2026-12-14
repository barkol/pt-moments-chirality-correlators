"""Figure 1, drawing layer: reads only figures/data/fig1_panel_a.json, fig1_panel_b.json and fig1_layout.json
(the two data files are created by fig1_panel_{a,b}_data.py if missing or with --recompute), writes the GLE script of
panels (a) and (b) on a page of the size of the whole figure, runs GLE and overlays the result on the base page with
panel (c) made by fig1_landscape_layout.py. Writes figures/fig1_landscape.pdf. Needs GLE (gle, or GLE=path) and pdflatex."""
import os, sys, json, subprocess, numpy as np
from pathlib import Path
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from repo_paths import fig_inp, fig_out
RE = "--recompute" in sys.argv
for script, name in (("fig1_panel_a_data.py", "fig1_panel_a.json"), ("fig1_panel_b_data.py", "fig1_panel_b.json")):
    if RE or not fig_inp("data", name).exists(): subprocess.run([sys.executable, os.path.join(HERE, script)], check=True)
subprocess.run([sys.executable, os.path.join(HERE, "fig1_landscape_layout.py")], check=True, stdout=subprocess.DEVNULL)   # base page with panel (c)
BUILD = str(fig_out("fig1_build", "x").parent); GLE = os.environ.get("GLE", "gle")
J = json.load(open(fig_inp("data", "fig1_panel_b.json")))
G = json.load(open(fig_inp("data", "fig1_layout.json")))
W, H, BX, BY, PH = G["W_MM"], G["H_MM"], G["BX"], G["Y_ROW"], G["H1"]
PW = W - BX
R = float(os.environ.get("PB_R", "16.0"))          # mm per correlation unit
PT = 0.3528                                         # mm per point
FS = 7.0 * PT / 10                                  # 7 pt in cm
INK = (0.102, 0.102, 0.102); GREY = (0.45, 0.45, 0.45)
cm = lambda v: "%.4f" % (v / 10.0)
L = []
def rgb(c): return "rgb(%.4f,%.4f,%.4f)" % tuple(c)
def mix(c, w): return [w + (1 - w) * x for x in c]
def poly(pts, close=False):
    s = ["amove %s %s" % (cm(pts[0][0]), cm(pts[0][1]))] + ["aline %s %s" % (cm(x), cm(y)) for x, y in pts[1:]]
    return s + (["closepath"] if close else [])
def text(x, y, s, just="tc", col=INK):
    L.extend(["set color " + rgb(col), "set just " + just, "amove %s %s" % (cm(x), cm(y)), 'write "%s"' % s])
L += ["size %s %s" % (cm(W), cm(H)), "set texlabels 1", "set texscale scale", "set font texcmr", "set hei %.4f" % FS,
      "set cap round", "set join round", "set arrowstyle filled", "set arrowangle 22"]
if True:
    import fig1_panel_a_gle as panel_a_gle
    col = lambda k: json.load(open(fig_inp("data", "fig1_turbo.json")))["cat"][k]
    L += panel_a_gle.lines(HERE, G, cm, rgb, mix, text, col)
BASE = "fig1_base.pdf"
# grid 2x2: columns and rows (ellipse centers in mm from lower left corner of panel)
BARW = 11.0
cx = [BX + (PW - BARW) * 0.25, BX + (PW - BARW) * 0.75]
cy = [BY + PH - 22.0, BY + 20.5]
pos = {"sep_ext_plus": (cx[0], cy[0]), "sep_ext_minus": (cx[1], cy[0]), "sep_aniso": (cx[0], cy[1]), "ent_aniso": (cx[1], cy[1])}
for st in J["states"]:
    x0, y0 = pos[st["name"]]; P = lambda p: (x0 + R * p[0], y0 + R * p[1])
    # 2. solid: fill (Turbo brightened) and contour
    L += ["set lstyle 1", "set lwidth 0.022", "set color " + rgb(INK), "begin path stroke fill " + rgb(mix(st["color"], 0.38))]
    L += poly([P(p) for p in st["outline"]], close=True) + ["end path"]
    # 1. back halves of main cross-sections (dots, light - semi-transparent solid)
    L += ["set lwidth 0.010", "set color " + rgb(mix(INK, 0.55)), "set lstyle 2", "set dashlen 0.025"]
    for e in st["equators"]:
        seg = []
        for p, v in zip(e["pts"], e["vis"]):
            if not v: seg.append(P(p))
            elif len(seg) > 1: L.extend(poly(seg)); seg = []
            else: seg = []
        if len(seg) > 1: L.extend(poly(seg))
    # 3. threshold sphere |C3| = 1/36 (r = 1/3), dashed
    L += ["set lwidth 0.012", "set color " + rgb(GREY), "set lstyle 3", "set dashlen 0.035",
          "amove %s %s" % (cm(x0), cm(y0)), "circle %s" % cm(R * J["ref_radius"]), "set lstyle 1"]
    # 4. front halves of main cross-sections
    L += ["set lwidth 0.010", "set color " + rgb(mix(INK, 0.25))]
    for e in st["equators"]:
        seg = []
        for p, v in zip(e["pts"], e["vis"]):
            if v: seg.append(P(p))
            elif len(seg) > 1: L.extend(poly(seg)); seg = []
            else: seg = []
        if len(seg) > 1: L.extend(poly(seg))
    # 5. triad T e_i (white outline under black arrow) + labels x, y, z
    for k, a in enumerate(st["arrows"]):
        ex, ey = P(a)
        for lw, c, sz in ((0.060, (1, 1, 1), 0.15), (0.026, INK, 0.12)):
            L += ["set lwidth %.3f" % lw, "set color " + rgb(c), "set arrowsize %.3f" % sz, "amove %s %s" % (cm(x0), cm(y0)), "aline %s %s arrow end" % (cm(ex), cm(ey))]
        v = np.array(a); v = v / np.linalg.norm(v); text(ex + 1.9 * v[0], ey + 1.9 * v[1], "$%s$" % "xyz"[k], "cc")
    # 6. caption below state
    row = [n for n, (x, y) in pos.items() if y == y0]   # captions in row at same height
    ylow = min(pos[n][1] + R * p[1] for n in row for q in J["states"] if q["name"] == n for p in q["outline"] + q["arrows"])
    c3 = (r"$+1/36$" if st["C3"] > 0 else r"$-1/36$") if st["name"].startswith("sep_ext") else ("$%+.3f$" % st["C3"]).replace("-", "-")
    text(x0, ylow - 3.4, st["handed"])
    text(x0, ylow - 6.2, "C3 = " + c3 + (", separable" if st["separable"] else r", \textbf{entangled}"))
# legend at top: reference triad and threshold sphere
lx, ly = BX + 3.0, BY + PH - 3.2
L += ["set lwidth 0.016", "set color " + rgb(GREY), "set arrowsize 0.09"]
for k, a in enumerate(J["axes2d"]):
    ex, ey = lx + 3.0 + 3.2 * a[0], ly - 1.6 + 3.2 * a[1]
    L += ["amove %s %s" % (cm(lx + 3.0), cm(ly - 1.6)), "aline %s %s arrow end" % (cm(ex), cm(ey))]
    text(ex + 1.1 * np.sign(a[0]) * (abs(a[0]) > 0.3), ey + (0.3 if k == 2 else -0.6), "$%s$" % "xyz"[k], "bc", GREY)
text(lx + 9.5, ly - 1.6, "axes", "lc", GREY)
sx = BX + 0.5 * (PW - BARW) - 2
L += ["set lwidth 0.012", "set color " + rgb(GREY), "set lstyle 3", "set dashlen 0.035", "amove %s %s" % (cm(sx), cm(ly - 1.6)), "circle %s" % cm(1.4), "set lstyle 1"]
text(sx + 2.4, ly - 1.6, r"sphere with $|$C3$|$ = 1/36", "lc", GREY)
# colour bar (vertical, on right)
bx0, bw, by0, bh = BX + PW - BARW + 1.5, 2.6, BY + 12.0, PH - 30.0
tab = J["turbo"]; n = len(tab)
for i, c in enumerate(tab):
    L += ["set color " + rgb(c), "amove %s %s" % (cm(bx0), cm(by0 + bh * i / n)), "box %s %s fill %s noborder" % (cm(bw), cm(bh / n + 0.02), rgb(c))]
L += ["set color " + rgb(INK), "set lwidth 0.025", "amove %s %s" % (cm(bx0), cm(by0)), "box %s %s" % (cm(bw), cm(bh))]
for v in range(4):
    y = by0 + bh * v / 3
    L += ["amove %s %s" % (cm(bx0 + bw), cm(y)), "aline %s %s" % (cm(bx0 + bw + 0.7), cm(y))]; text(bx0 + bw + 1.1, y, "$%d$" % v, "lc")
y1 = by0 + bh / 3
L += ["set color rgb(1,1,1)", "set lwidth 0.05", "amove %s %s" % (cm(bx0), cm(y1)), "aline %s %s" % (cm(bx0 + bw), cm(y1)),
      "set color " + rgb(INK), "set lwidth 0.018", "set lstyle 3", "set dashlen 0.02", "amove %s %s" % (cm(bx0), cm(y1)), "aline %s %s" % (cm(bx0 + bw), cm(y1)), "set lstyle 1"]
L += ["set color " + rgb(INK), "set just tc", "amove %s %s" % (cm(bx0 + bw + 4.2), cm(by0 + bh / 2)), "begin rotate 90", r'write "$|$C3$|$ / (1/36)"', "end rotate"]
open(os.path.join(BUILD, "fig1_panels_ab.gle"), "w").write("\n".join(L) + "\n")
subprocess.run([GLE, "-d", "pdf", "-cairo", "fig1_panels_ab.gle"], cwd=BUILD, check=True, capture_output=True)
tex = r"""\documentclass{standalone}\usepackage{graphicx}\begin{document}\setlength{\unitlength}{1mm}%%
\begin{picture}(%.3f,%.3f)\put(0,0){\includegraphics[width=%.3fmm,height=%.3fmm]{%s}}\put(0,0){\includegraphics[width=%.3fmm,height=%.3fmm]{fig1_panels_ab.pdf}}\end{picture}\end{document}
""" % (W, H, W, H, BASE, W, H)
open(os.path.join(BUILD, "compose.tex"), "w").write(tex)
subprocess.run(["pdflatex", "-interaction=nonstopmode", "compose.tex"], cwd=BUILD, check=True, capture_output=True)
os.replace(os.path.join(BUILD, "compose.pdf"), fig_out("fig1_landscape.pdf")); print("wrote", fig_out("fig1_landscape.pdf"))
