#!/usr/bin/env python3
"""Common style of the paper figures: fonts 6-8 pt at the final size (axis labels and legends 8 pt, ticks and annotations 7 pt,
bold panel tags 8 pt; figsize = \\textwidth, scale 1:1), Turbo palette (matplotlib 'turbo'): categorical series sampled at
0.12, 0.30, 0.50, 0.70, 0.88 (without the darkest ends), continuous values mapped directly through turbo. The same colour
denotes the same quantity throughout the paper (roles below); in addition series differ by marker / line style / hatching
(greyscale and colour-vision-deficiency safe). Panel tags: bold (a), one height per row, at the left edge of the panel box."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
TURBO = matplotlib.colormaps["turbo"]
def _lum(c):
    c = np.array(c[:3], float); c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
def cr(c, bg=(1, 1, 1)):
    la, lb = _lum(c), _lum(bg); return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)
def dk(c, target=4.0):
    """Darken a colour (RGB scaling) to a contrast >= target against white (WCAG; 4.0 gives >= 3.2 on the grey band #e6e6e6)."""
    c = np.array(c[:3], float); k = 1.0
    while cr(c * k) < target and k > 0.2: k -= 0.01
    return tuple(c * k)
# turbo 0.30 (cyan, 1.83:1) and 0.50 (lime, 1.26:1) are poor for lines and text; these roles use darker shades of the
# same hue (>= 4:1 against white), all other samples are unchanged.
GREEN = (0x2d / 255, 0xa0 / 255, 0x55 / 255)      # #2da055, 3.35:1
TEAL = dk(TURBO(0.30), 4.0)
def T(x):
    if abs(x - 0.50) < 1e-9: return GREEN
    if abs(x - 0.30) < 1e-9: return TEAL
    return TURBO(x)
W_MAIN = 483.69684 / 72.0      # \textwidth of the paper (170 mm), scale 1:1 with width=\textwidth
W_SI = 483.69684 / 72.0        # \textwidth of the repository documents (10 pt, 170 mm text block)
# --- roles (fixed throughout the paper) ---------------------------------------------------------------------
C4    = T(0.12)   # |C_4|, four copies              (marker: square, dashed line)
OPPT  = T(0.30)   # p_3-OPPT                        (dashed line)
PPT3  = T(0.50)   # p_3-PPT                         (dotted line)
COMB  = T(0.70)   # "p_3-OPPT or C_3", optimum      (hatching)
C3    = T(0.88)   # |C_3|, three copies             (marker: circle, solid line)
SYS22 = T(0.30)   # 2x2 system in the hardware panels (circle); same turbo sample as OPPT, which those panels do not show
SYS23 = T(0.70)   # 2x3 system (square)
DD    = T(0.30)   # run WITH dynamical decoupling (filled); WITHOUT DD = GREY (open / dashed line)
NODD  = '#6e6e6e'
INK, GREY, FAINT, SHADE = "#1a1a1a", "#6e6e6e", "#d9d9d9", "#e6e6e6"
MAPA = {"C3": 0.88, "C4": 0.12, "p3-OPPT": 0.30, "p3-PPT": 0.50, "p3-OPPT or C3 / optimal": 0.70, "2x2": 0.30, "2x3": 0.70}
def seq(n, lo=0.12, hi=0.88): return [T(x) for x in np.linspace(lo, hi, n)]
def apply(base=7.0):
    """Axis labels and legends 8 pt, ticks and annotations 7 pt, panel tags 8 pt bold;
    nothing below 6 pt (TeX subscripts at 8 pt: 6 pt) and nothing above 8 pt."""
    plt.rcParams.update({
        "text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}\usepackage{xcolor}",
        "font.family": "serif", "font.serif": ["Computer Modern Roman"],
        "font.size": 7, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 8, "legend.frameon": True, "legend.framealpha": 0.85, "legend.edgecolor": "none", "legend.fancybox": False,
        "legend.handlelength": 1.5, "legend.borderpad": 0.2, "legend.labelspacing": 0.2, "legend.handletextpad": 0.4, "legend.columnspacing": 0.8,
        "axes.linewidth": 0.6, "lines.linewidth": 1.2, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK, "figure.dpi": 150, "savefig.dpi": 400,
        "savefig.bbox": "standard", "axes.axisbelow": True,
    })
def plain(ax, axis="y", fmt="{:g}"):
    """Tick labels without exponents (plain numbers), e.g. 0.01, 0.1, 1."""
    f = matplotlib.ticker.FuncFormatter(lambda v, _: fmt.format(v))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)
def place_rows(fig, rows, pad_pt=2.0, fontsize=8.0):
    """Panel tags (a), (b), ...: bold, one height per row, at the left edge of the panel box. Call just before savefig."""
    eng = fig.get_layout_engine(); Hin = fig.get_size_inches()[1]
    if eng is not None: eng.set(rect=(0, 0, 1, 1 - (pad_pt + fontsize * 1.35) / 72.0 / Hin))
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W, H = fig.get_size_inches() * fig.dpi
    for items in rows:
        bbs = [ax.get_tightbbox(r) for ax, _ in items]
        ytop = max(b.y1 for b in bbs) / H + pad_pt / 72.0 / Hin
        for (ax, lab), b in zip(items, bbs):
            fig.text(b.x0 / W, ytop, r"\textbf{" + lab + "}", ha="left", va="bottom", fontsize=fontsize)
