"""Figure 1, layout and panel (c): reads figures/data/fig1_landscape.npz, fig1_turbo.json and the stored renders
figures/fig1_render/scene_{A,B}_view{0,3}.{png,json} (used only to fix the panel sizes), draws panel (c) and the panel tags
with matplotlib and leaves panels (a) and (b) empty; they are drawn with GLE by fig1_landscape_draw.py.
Writes fig1_build/fig1_base.pdf, figures/data/fig1_layout.json (page geometry in mm) and fig1_build/font_check.json.
Fonts 7-8 pt at 1:1 scale (153 mm = text width of the journal class)."""
import os, sys, json, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from repo_paths import fig_inp, fig_out
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
D = np.load(fig_inp("data", "fig1_landscape.npz"), allow_pickle=True)
TURBO = json.load(open(fig_inp("data", "fig1_turbo.json")))
col = lambda x: tuple(TURBO["cat"][str(x)])
SEPG_ = (0.62, 0.62, 0.62)   # separable = grey
FS_AX, FS_TK, FS_AN, FS_LG, FS_TAG = 8.0, 7.0, 7.0, 8.0, 8.0; INK = "#1a1a1a"
plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
    "font.family": "serif", "font.serif": ["Computer Modern Roman"], "font.size": FS_AN, "axes.labelsize": FS_AX,
    "xtick.labelsize": FS_TK, "ytick.labelsize": FS_TK, "legend.fontsize": FS_LG, "legend.frameon": False,
    "axes.linewidth": 0.7, "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "savefig.dpi": 600, "figure.dpi": 150})
MM = 1 / 25.4; W_MM = 153.0

VIEW = {"A": "view0", "B": "view3"}   # view B 3 (-40, 26), surface alpha 0.26
def load(scene):
    im = Image.open(fig_inp("fig1_render", f"scene_{scene}_{VIEW[scene]}.png")).convert("RGBA")
    J = json.load(open(fig_inp("fig1_render", f"scene_{scene}_{VIEW[scene]}.json")))
    a = np.asarray(im)[:, :, 3]; ys, xs = np.where(a > 8); m = 14
    x0, x1, y0, y1 = max(xs.min() - m, 0), min(xs.max() + m, im.width), max(ys.min() - m, 0), min(ys.max() + m, im.height)
    crop = im.crop((x0, y0, x1, y1))
    pts = {k: [v[0] - x0, v[1] - y0] for k, v in J["pts"].items()}
    return np.asarray(crop), pts, crop.width, crop.height
imA, ptsA, wA, hA_px = load("A"); imB, ptsB, wB, hB_px = load("B")

# ------------- page geometry (mm) -------------
AW, BW = 72.0, 75.0                     # widths of panels a, b
BAR = 8.5                              # colour bar below (b)
VERT = VIEW["B"] == "view3"               # view 3 is taller: narrower (b), vertical colour bar on the right
if VERT: AW, BW, BAR = 77.0, 57.0, 0.0
hA = AW * hA_px / wA; hB = BW * hB_px / wB
H1 = max(hA, hB + BAR)                  # height of row 1
C_AX_H = 11.5; C_BOT = 7.6              # panel c: axis height, lower margin for ticks and caption
Y_C = C_BOT; Y_ROW = Y_C + C_AX_H + 5.5          # bottom edge of row 1
TOP = Y_ROW + H1; H_MM = TOP + 4.5      # + row of tags
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
axm = lambda x, y, w, h: fig.add_axes([x / W_MM, y / H_MM, w / W_MM, h / H_MM])
def put(ax, P, key, txt, dx=0, dy=0, ha="center", va="center", **kw):
    x, y = P[key]; return ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=FS_AN, **kw)

# ------------- (a) -------------
axA = axm(0.0, TOP - hA, AW, hA)
axA.imshow(imA, extent=[0, wA, hA_px, 0], interpolation="lanczos"); axA.set_xlim(0, wA); axA.set_ylim(hA_px, 0); axA.axis("off")
put(axA, ptsA, "x_tip", r"$\langle XX\rangle$", 3, 5, ha="left"); put(axA, ptsA, "y_tip", r"$\langle YY\rangle$", 4, 3, ha="left"); put(axA, ptsA, "z_tip", r"$\langle ZZ\rangle$", 5, 0, ha="left")
bell = {"singlet": r"$\Psi{-}$", "bell2": r"$\Phi{-}$", "bell3": r"$\Phi{+}$", "bell4": r"$\Psi{+}$"}
BO = {"singlet": (10, -8, "center"), "bell2": (10, 1, "center"), "bell3": (9, 6, "center"), "bell4": (3, -9, "center")}
for k, lab in bell.items():
    dx, dy, ha = BO[k]
    put(axA, ptsA, k, lab, dx, dy, ha=ha, va="center", bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.6) if k in ("bell3",) else None)
hdl1 = [Rectangle((0, 0), 1, 1, fc=SEPG_ + (0.35,), ec=SEPG_), Line2D([0], [0], color=col(0.88), lw=3.0), Line2D([0], [0], color=col(0.12), lw=3.0)]
lab1 = ["separable", r"$|$C3$|$ = 1/36", r"$|$C4$|$ = 1/27"]
hdl2 = [Line2D([0], [0], color="black", lw=2.0), Line2D([0], [0], marker="o", color="black", ls="", ms=5.0), Line2D([0], [0], marker="s", color="black", mfc=col(0.12), ls="", ms=4.5)]
lab2 = ["Werner line", "p = 1/3", "p = 0.367"]
l1 = axA.legend(hdl1, lab1, loc="upper left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.0, handlelength=1.5, handletextpad=0.5, labelspacing=0.3)
axA.add_artist(l1)
axA.legend(hdl2, lab2, loc="upper right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.0, handlelength=1.5, handletextpad=0.5, labelspacing=0.3)
GLE_A = True   # panel (a) in GLE (fig1_panel_a_gle.py), empty frame here
if GLE_A:
    axA.remove(); axA = axm(0.0, TOP - hA, AW, hA); axA.axis("off")

# ------------- (b) -------------
BX = AW + 3.5
axB = axm(BX, TOP - hB, BW, hB)
axB.imshow(imB, extent=[0, wB, hB_px, 0], interpolation="lanczos"); axB.set_xlim(0, wB); axB.set_ylim(hB_px, 0); axB.axis("off")
T = D["ell_T"]; C3 = D["ell_C3"]; names = [str(n) for n in D["ell_names"]]
hand = lambda t: "right-handed" if np.prod(t) > 0 else "left-handed"
OFF = {"sep_ext_plus": (0, -27, "top", "center"), "sep_ext_minus": (0, -34, "top", "center"), "sep_aniso": (58, 0, "center", "center"), "ent_aniso": (-80, 0, "center", "center")}
if VIEW["B"] == "view3":   # labels next to objects in view 3
    k = BW / 75.0
    OFF = {"sep_ext_plus": (34 * k, 0, "center", "left"), "sep_ext_minus": (0, 33 * k, "bottom", "center"), "sep_aniso": (0, -33 * k, "top", "center"), "ent_aniso": (-54 * k, -6, "center", "right")}
for nm, tt, c in zip(names, T, C3):
    s = (r"$+$1/36" if c > 0 else r"$-$1/36") if nm.startswith("sep_ext") else f"{c:+.3f}".replace("-", r"$-$")
    dx, dy, va, ha = OFF[nm]
    put(axB, ptsB, nm + "_center", f"{hand(tt)}\n" + "C3 = " + s, dx, dy, va=va, ha=ha)
for i, L in enumerate("XYZ"):
    if VIEW["B"] == "view3" and L == "Y": put(axB, ptsB, f"ref_arrow{i}", L, -1, 6, ha="center", va="bottom", color="#555555"); continue   # Y above the arrowhead (no collision with adjacent sphere)
    put(axB, ptsB, f"ref_arrow{i}", L, 4, (0 if i != 2 else 5), ha="left" if i != 2 else "center", color="#555555")
if VIEW["B"] == "view3": put(axB, ptsB, "ref_center", "unit sphere\n(T = 1)", 3, -22, ha="center", va="top", color="#555555")
else: put(axB, ptsB, "ref_center", "unit sphere\n(T = 1)", -9, -2, ha="right", va="center", color="#555555")
if VERT:
    axC = axm(BX + BW + 1.5, TOP - hB + 0.18 * hB, 2.6, 0.62 * hB)
    axC.imshow(np.linspace(0, 1, 512)[::-1, None], aspect="auto", cmap=matplotlib.colormaps["turbo"], extent=[0, 1, 0, 3]); axC.set_xticks([])
    axC.yaxis.tick_right(); axC.yaxis.set_label_position("right")
    axC.set_yticks([0, 1, 2, 3]); axC.set_ylabel(r"$|$C3$|$ / (1/36)", labelpad=1.5); axC.tick_params(length=2.0, width=0.6, pad=1.2)
    axC.axhline(1.0, color="white", lw=1.4); axC.axhline(1.0, color=INK, lw=0.5, ls=(0, (2, 2)))
else:
    axC = axm(BX + 12.0, TOP - hB - 5.6, BW - 24.0, 2.6)
    axC.imshow(np.linspace(0, 1, 512)[None, :], aspect="auto", cmap=matplotlib.colormaps["turbo"], extent=[0, 3, 0, 1]); axC.set_yticks([])
    axC.set_xticks([0, 1, 2, 3]); axC.set_xlabel(r"$|$C3$|$ / (1/36)", labelpad=1.0); axC.tick_params(length=2.0, width=0.6, pad=1.2)
    axC.axvline(1.0, color="white", lw=1.4); axC.axvline(1.0, color=INK, lw=0.5, ls=(0, (2, 2)))
for s in axC.spines.values(): s.set_linewidth(0.7)
GLE_B = True   # panel (b) drawn in GLE (fig1_landscape_draw.py), only empty frame here
if GLE_B:
    axB.remove(); axC.remove(); axB = axm(BX, Y_ROW, W_MM - BX, H1); axB.axis("off")
    json.dump({"AW": AW, "W_MM": W_MM, "H_MM": H_MM, "BX": BX, "Y_ROW": Y_ROW, "H1": H1, "TOP": TOP}, open(fig_out("data", "fig1_layout.json"), "w"), indent=1)

# ------------- (c) -------------
axW = axm(21.0, Y_C, 128.0, C_AX_H)
pI3, pI4 = float(D["p_ideal_C3"]), float(D["p_ideal_C4"])
h3, e3, h4, e4 = float(D["hw_p_C3"]), float(D["hw_p_C3_err"]), float(D["hw_p_C4"]), float(D["hw_p_C4_err"])
axW.axvspan(1 / 3, 0.60, color="0.92", zorder=0, lw=0); axW.axvline(1 / 3, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=1)
y3, y4 = 1.0, 0.0
axW.errorbar([h3], [y3], xerr=[e3], fmt="^", color=col(0.88), mec=INK, mew=0.8, ms=6.5, capsize=2.5, elinewidth=1.3, zorder=3)
axW.errorbar([h4], [y4], xerr=[e4], fmt="s", color=col(0.12), mec=INK, mew=0.8, ms=5.8, capsize=2.5, elinewidth=1.3, zorder=3)
axW.plot([pI3], [y3], marker="^", mfc="white", mec=INK, mew=1.0, ms=6.5, ls="", zorder=4)
axW.plot([pI4], [y4], marker="s", mfc="white", mec=INK, mew=1.0, ms=5.8, ls="", zorder=4)
axW.set_xlim(0.17, 0.60); axW.set_ylim(-0.7, 1.7); axW.set_yticks([y3, y4]); axW.set_yticklabels(["C3", "C4"])
axW.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6]); axW.set_xlabel("Werner parameter p", labelpad=1.0)
axW.text(0.327, 1.12, "separable", fontsize=FS_AN, ha="right", va="bottom", transform=axW.get_xaxis_transform()); axW.text(0.339, 1.12, "entangled", fontsize=FS_AN, ha="left", va="bottom", transform=axW.get_xaxis_transform())
axW.text(h3 + e3 + 0.008, y3, f"{h3:.3f} $\\pm$ {e3:.3f}", fontsize=FS_AN, va="center", ha="left")
axW.text(h4 + e4 + 0.008, y4, f"{h4:.3f} $\\pm$ {e4:.3f}", fontsize=FS_AN, va="center", ha="left")
for s in ("top", "right"): axW.spines[s].set_visible(False)
axW.tick_params(length=2.5, width=0.6, pad=1.5)
# in legend same markers as plot (triangle C3, square C4), no circle
from matplotlib.legend_handler import HandlerTuple
hW = [(Line2D([0], [0], marker="^", mfc="white", mec=INK, mew=1.0, ls="", ms=5.5), Line2D([0], [0], marker="s", mfc="white", mec=INK, mew=1.0, ls="", ms=5.0)),
      (Line2D([0], [0], marker="^", color=col(0.88), mec=INK, mew=0.8, ls="-", ms=5.5, lw=1.3), Line2D([0], [0], marker="s", color=col(0.12), mec=INK, mew=0.8, ls="-", ms=5.0, lw=1.3))]
axW.legend(hW, ["ideal threshold", "hardware, $\\pm 1\\sigma$"], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)}, loc="center left", bbox_to_anchor=(0.0, 0.5), ncol=1, handlelength=2.6, handletextpad=0.5, labelspacing=0.25, borderaxespad=0.2, fontsize=FS_LG)

# ------------- panel tags -------------
fig.canvas.draw(); r = fig.canvas.get_renderer(); Wp, Hp = fig.get_size_inches() * fig.dpi
bbA, bbB, bbW = axA.get_tightbbox(r), axB.get_tightbbox(r), axW.get_tightbbox(r)
ytop = TOP / H_MM
fig.text(0.0 if GLE_A else bbA.x0 / Wp, ytop + 0.003, r"\textbf{(a)}", ha="left", va="bottom", fontsize=FS_TAG)
fig.text((BX / W_MM) if GLE_B else (bbB.x0 / Wp), ytop + 0.003, r"\textbf{(b)}", ha="left", va="bottom", fontsize=FS_TAG)
fig.text(bbW.x0 / Wp, bbW.y1 / Hp + 0.003, r"\textbf{(c)}", ha="left", va="bottom", fontsize=FS_TAG)

# ------------- measurements -------------
fig.canvas.draw(); r = fig.canvas.get_renderer()
texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
fs = [(t.get_text().replace("\n", " ")[:30], round(t.get_fontsize(), 2)) for t in texts]
small = [(s, f) for s, f in fs if f < 6.0 or f > 8.0]
bbs = [(t, t.get_window_extent(r)) for t in texts]; over = []
for (t1, b1), (t2, b2) in itertools.combinations(bbs, 2):
    if b1.overlaps(b2) and t1.get_text() != t2.get_text():
        w = min(b1.x1, b2.x1) - max(b1.x0, b2.x0); h = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        if w > 1 and h > 1: over.append((t1.get_text().replace("\n", " ")[:24], t2.get_text().replace("\n", " ")[:24], round(w / fig.dpi * 25.4, 2), round(h / fig.dpi * 25.4, 2)))
# fraction of non-zero alpha in 3D render under texts and legends of panel (a)
alpha = imA[:, :, 3] > 40; geo = []
inv = axA.transData.inverted()
for t in axA.texts + [l for l in axA.get_children() if isinstance(l, matplotlib.legend.Legend)]:
    bb = t.get_window_extent(r); (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    xs0, xs1 = int(max(min(x0, x1), 0)), int(min(max(x0, x1), wA)); ys0, ys1 = int(max(min(y0, y1), 0)), int(min(max(y0, y1), hA_px))
    if xs1 > xs0 and ys1 > ys0:
        geo.append((t.get_text()[:20] if hasattr(t, "get_text") else "legend", round(float(alpha[ys0:ys1, xs0:xs1].mean()), 3)))
rep = {"width_mm": W_MM, "height_mm": round(H_MM, 1), "min_font_pt": min(f for _, f in fs), "max_font_pt": max(f for _, f in fs), "number_of_texts": len(fs), "outside_6_8pt": small,
       "text_collisions(mm)": over, "geometry_under_text_in_(a)": geo}
json.dump(rep, open(fig_out("fig1_build", "font_check.json"), "w"), indent=1, ensure_ascii=False)
print("height mm:", round(H_MM, 1), "| a:", round(hA, 1), "b:", round(hB, 1), "| fonts min/max:", rep["min_font_pt"], rep["max_font_pt"], "| outside 6-8:", small, "| collisions:", over); print("geometry under text in (a):", geo)
out = str(fig_out("fig1_build", "fig1_base"))
fig.savefig(out + ".pdf"); fig.savefig(out + ".png"); fig.savefig(out + "_transparent.png", transparent=True)
im = Image.open(out + ".png").convert("RGB"); im.convert("L").save(out + "_grey.png")
a = np.asarray(im).astype(float) / 255; lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
M = np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]])
c = np.clip(lin @ M.T, 0, 1); srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
Image.fromarray((np.clip(srgb, 0, 1) * 255).astype(np.uint8)).save(out + "_cvd.png")
