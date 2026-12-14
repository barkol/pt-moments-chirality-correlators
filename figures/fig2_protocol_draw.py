"""Figure 2 (drawing layer only): (a) chirality landscape (3D scatter: purity x negativity x |C_4|, subsample of the
2x2 and 2x3 landscapes with the pure two-qubit curve, the max-|C_4| envelopes and the separable bound 1/27);
(b) controlled-SWAP test circuit for k = 3 copies (cycle on A, anticycle on B; the ancilla measurement gives mu_3).
Reads figures/data/fig2_protocol.npz (created by fig2_protocol_data.py if missing); writes figures/fig2_protocol.pdf."""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Uniform font size for all in-figure text (axis labels, ticks, legend,
# panel annotations). Panel letters (a/b/c) use the larger PANEL_LABEL_FS.
FS = 8

plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'font.size': FS,
    'axes.labelsize': FS,
    'axes.titlesize': FS,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': FS,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.linewidth': 0.7,
    'text.color': 'black',
    'axes.labelcolor': 'black',
    'xtick.color': 'black',
    'ytick.color': 'black',
    'lines.solid_capstyle': 'round',
    'lines.linewidth': 1.1,
})

PANEL_LABEL_FS = 8
import matplotlib.colors as _mc
import sys as _sys
_HERE = os.path.dirname(os.path.abspath(__file__)); _sys.path.insert(0, _HERE); _sys.path.insert(0, os.path.join(os.path.dirname(_HERE), 'code'))
from repo_paths import fig_out
import figstyle as _F9
import fig2_protocol_data as _figdata
CB_BLUE = _mc.to_hex(_F9.TEAL)  # 2x2: dark turbo 0.30 (contrast >= 4:1)
CB_RED = _mc.to_hex(matplotlib.colormaps["turbo"](0.70))  # 2x3: turbo 0.70 (points)
CB_RED_L = _mc.to_hex(_F9.dk(matplotlib.colormaps["turbo"](0.70), 3.0))  # 2x3: darker shade for lines and wires


def panel_label(fig, ax, letter, dx=-0.006, dy=0.010):
    """Bold panel letter at the top-left corner of ax's gridspec slot, in
    figure coordinates. A single uniform (dx, dy) for every panel makes the
    letters auto-align: panels sharing a left margin get the same x, panels
    sharing a row get the same height.

    Anchored to the *slot* via get_subplotspec().get_position(), NOT
    ax.get_position(): a 3D axes shrinks its own drawn position (its x0
    drifts inward to ~0.067), which would knock panel a out of alignment
    with panel c. The slot bbox is un-shrunk and identical for every axes."""
    bb = ax.get_subplotspec().get_position(fig)
    fig.text(bb.x0 + dx, bb.y1 + dy, r'\textbf{' + letter + '}',
             fontsize=PANEL_LABEL_FS, fontweight='bold',
             ha='left', va='top', color='black')


# ---- Single-row layout: a (landscape) | b (circuit), side by side.
# The circuit panel (ax_c) has no fixed aspect and fills its column.
fig = plt.figure(figsize=(6.718, 3.3))   # \textwidth = 483.7 pt
outer = gridspec.GridSpec(
    1, 2, width_ratios=[1.15, 1.0], wspace=0.04,
    left=0.04, right=0.985, top=0.96, bottom=0.17,
)
ax_a = fig.add_subplot(outer[0], projection='3d')
ax_c = fig.add_subplot(outer[1])

# =====================================================================
# Panel a — Chirality landscape (3D)
# =====================================================================
_D = _figdata.main()   # random subsample (n_plot points per system) of the landscape, see fig2_protocol_data.py
print(f"Landscape: {int(_D['n_states_22']):,}+{int(_D['n_states_23']):,} states, {int(_D['n_plot_22']):,} drawn per system")

ax_a.scatter(_D['I2_23'], _D['N_23'], -_D['C4_23'],
             c=CB_RED, s=0.2, alpha=0.08, rasterized=True,
             depthshade=False)
ax_a.scatter(_D['I2_22'], _D['N_22'], -_D['C4_22'],
             c=CB_BLUE, s=0.2, alpha=0.15, rasterized=True,
             depthshade=False)

# Pure 2x2 theory curve
N_th = np.linspace(0, 0.5, 200)
C4_th = 4 * N_th ** 2 * (1 - N_th ** 2)
ax_a.plot(np.ones_like(N_th), N_th, C4_th, 'k-', lw=1.4, zorder=5)

# Max-|C_4| envelopes

for dim, color, lstyle in [('22', CB_BLUE, '--'), ('23', CB_RED_L, (0, (1, 1.2)))]:
    d_sys = 4 if dim == '22' else 6
    _I2 = np.concatenate([[1.0 / d_sys], _D[f'ext_I2_{dim}']])
    _maxC4 = np.concatenate([[0.0], _D[f'ext_maxC4_{dim}']])
    _maxC4_N = np.concatenate([[0.0], _D[f'ext_maxC4_N_{dim}']])
    m = (_maxC4 > 1e-3) & np.isfinite(_maxC4) & (_maxC4_N > 0.01)
    ax_a.plot(_I2[m], _maxC4_N[m], _maxC4[m],
              color=color, ls=lstyle, lw=1.8, zorder=6, alpha=0.95)

# Separable-bound plane
sep = 1 / 27
verts = [[(0.25, 0, sep), (1.0, 0, sep), (1.0, 0.5, sep), (0.25, 0.5, sep)]]
plane = Poly3DCollection(verts, alpha=0.25, facecolor='0.55',
                         edgecolor='0.3', lw=0.4, linestyle='--')
ax_a.add_collection3d(plane)

# Labels, ticks, view
ax_a.set_xlabel(r'Purity $\mathrm{Tr}[\rho^2]$', labelpad=1)
ax_a.set_ylabel(r'Negativity $\mathcal{N}$', labelpad=1)
ax_a.set_zlabel('')
ax_a.text2D(-0.04, 0.62, r'$|C_4|$', transform=ax_a.transAxes,
            fontsize=FS, ha='right', va='center', color='black')
ax_a.set_xlim(0.20, 1.02)
ax_a.set_ylim(0, 0.52)
ax_a.set_zlim(-0.02, 0.80)
ax_a.set_xticks([0.25, 0.5, 0.75, 1.0])
ax_a.set_yticks([0, 0.25, 0.5])
ax_a.tick_params(axis='y', pad=1)
ax_a.set_zticks([0, 0.25, 0.5, 0.75])
ax_a.view_init(elev=20, azim=-130)
ax_a.tick_params(labelsize=7, pad=2, colors='black')
ax_a.set_box_aspect((1.0, 0.7, 0.85), zoom=0.86)

for pane in (ax_a.xaxis.pane, ax_a.yaxis.pane, ax_a.zaxis.pane):
    pane.fill = False
    pane.set_edgecolor((0.85, 0.85, 0.85, 0.3))

from matplotlib.lines import Line2D as _L2D
ax_a.legend(handles=[_L2D([0], [0], color=CB_BLUE, ls='--', lw=1.4, marker='o', ms=2.2, label=r'$2{\times}2$'),
                     _L2D([0], [0], color=CB_RED_L, ls=(0, (1, 1.2)), lw=1.6, marker='s', ms=2.2, label=r'$2{\times}3$')],
            loc='upper left', bbox_to_anchor=(0.0, 0.98), fontsize=7, handlelength=2.2, borderpad=0.25, labelspacing=0.2, framealpha=0.85, edgecolor='none')
# Legend inside the panel; the remaining coding (black pure-2x2 curve, max-|C_4| envelopes,
# grey separable plane) is described in the figure caption.

# Panel letters are placed uniformly at the end via panel_label().
# The qutrit-to-two-qubit encoding is stated in the main text.

# =====================================================================
# Panel b — controlled-SWAP circuit, k = 3 (drawn on ax_c)
# =====================================================================
ax_c.set_xlim(-2.85, 12.0)
ax_c.set_ylim(-2.3, 4.0)
# No set_aspect('equal') — lets the panel fill its gridspec slot
# instead of being shrunk to a near-square.
ax_c.axis('off')

A_COL = CB_BLUE
B_COL = CB_RED_L
COPY_COL = '0.45'  # gray for copy-bracket connectors
WIRE_X0, WIRE_X1 = 0.4, 10.1

# k=3 layout
a_ys = [3.4, 2.7, 2.0]
b_ys = [0.7, 0.0, -0.7]
anc_y = -1.7

# Wires
for i, y in enumerate(a_ys):
    ax_c.plot([WIRE_X0, WIRE_X1], [y, y],
              color=A_COL, lw=1.6, alpha=1.0, zorder=1)
    ax_c.text(WIRE_X0 - 0.15, y, f'$A_{i+1}$', fontsize=FS,
              ha='right', va='center', color='black')
for i, y in enumerate(b_ys):
    ax_c.plot([WIRE_X0, WIRE_X1], [y, y],
              color=B_COL, lw=1.6, alpha=1.0, zorder=1)
    ax_c.text(WIRE_X0 - 0.15, y, f'$B_{i+1}$', fontsize=FS,
              ha='right', va='center', color='black')
ax_c.plot([WIRE_X0, WIRE_X1], [anc_y, anc_y],
          color='black', lw=1.6, zorder=1)
ax_c.text(WIRE_X0 - 0.15, anc_y, r'anc.\ $|0\rangle$', fontsize=FS,
          ha='right', va='center', color='black')

# Copy-pair brackets: vertical |--| connectors on the left, linking
# A_i to B_i for each copy index i. Each bracket symbolises one copy
# of the unknown bipartite state rho. Each label sits immediately to
# the LEFT of its own bracket so the visual association is unambiguous.
copy_xs = [-1.05, -1.75, -2.45]
for i, x in enumerate(copy_xs):
    y_top = a_ys[i]
    y_bot = b_ys[i]
    arr = FancyArrowPatch((x, y_bot), (x, y_top),
                          arrowstyle='|-|', mutation_scale=4,
                          color=COPY_COL, lw=0.9, zorder=2)
    ax_c.add_patch(arr)
    # Label sits directly above each bracket's top tick, centred on the
    # bracket's own x. Keeps it clear of the neighbouring vertical lines
    # (the brackets are a nested staircase only 0.4 apart, so a left-side
    # label would collide with the adjacent bracket).
    ax_c.text(x, y_top + 0.28,
              rf'$\rho_{{{i+1}}}$',
              fontsize=FS, ha='center', va='bottom', color='black')


def _gate_box(ax, x, y, label, w=0.56, h=0.56, fc='white'):
    rect = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                          boxstyle='round,pad=0.07', facecolor=fc,
                          edgecolor='black', lw=0.7, zorder=4)
    ax.add_patch(rect)
    ax.text(x, y, label, fontsize=FS, ha='center', va='center',
            fontweight='bold', color='black', zorder=5)


def draw_cswap(ax, x, y1, y2, color):
    ax.plot(x, y1, 'x', color=color, ms=9, mew=1.8, zorder=5)
    ax.plot(x, y2, 'x', color=color, ms=9, mew=1.8, zorder=5)
    ax.plot([x, x], [min(y1, y2), max(y1, y2)],
            color=color, lw=1.5, zorder=2)
    ax.plot([x, x], [anc_y, min(y1, y2)],
            color=color, ls=':', lw=1.0, alpha=0.9, zorder=1)
    ax.plot(x, anc_y, 'o', color=color, ms=5, zorder=5)


# Gate positions — wider spread between A-cycle and B-anticycle so
# their text headers don't collide.
H_X1 = 1.0
cycle_xs_a = [2.0, 3.2]      # 2 CSWAPs implement A-cycle of length 3
cycle_xs_b = [6.6, 7.8]      # 2 CSWAPs implement B-anticycle of length 3
# H_X2 sits left of M_X with a clear wire gap between the H and M boxes.
H_X2 = 8.5
M_X = 9.7

_gate_box(ax_c, H_X1, anc_y, 'H')
_gate_box(ax_c, H_X2, anc_y, 'H')
_gate_box(ax_c, M_X, anc_y, 'M', w=0.64, fc='#eeeeee')

# A-cycle: A_1<->A_2, A_2<->A_3
for x, (y1, y2) in zip(cycle_xs_a,
                       [(a_ys[0], a_ys[1]), (a_ys[1], a_ys[2])]):
    draw_cswap(ax_c, x, y1, y2, A_COL)
# B-anticycle: B_3<->B_2, B_2<->B_1
for x, (y1, y2) in zip(cycle_xs_b,
                       [(b_ys[2], b_ys[1]), (b_ys[1], b_ys[0])]):
    draw_cswap(ax_c, x, y1, y2, B_COL)

# The cycle-on-A / anti-cycle-on-B structure of the two SWAP groups is
# described in the figure caption rather than labelled in-panel.

# Measurement output: rotated 90 degrees, reading bottom-to-top, so it
# fits in a narrow column just right of M and saves horizontal space.
ax_c.text(M_X + 0.55, anc_y + 0.2,
          r'$\langle Z\rangle = \mu_3$',
          fontsize=FS, ha='left', va='bottom', color='black',
          rotation=90)

# Copy-count and state-preparation details are given in the caption.

# Panel letters: uniform top-left placement anchored to each panel's bbox.
# Done last so every axes position is final. a/c share the left margin (same
# x); a/b share the top row (same height) — alignment is automatic.
panel_label(fig, ax_a, "(a)")
# Circuit is panel b; uniform top-left like a in the single-row layout.
panel_label(fig, ax_c, "(b)")

# Save
fig.savefig(fig_out('fig2_protocol.pdf'),
            dpi=300, bbox_inches='tight')
print('Saved', fig_out('fig2_protocol.pdf'))
