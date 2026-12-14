#!/usr/bin/env bash
# Redraw every figure of the paper (figures/fig*.pdf) and of the documents in docs/ (docs/figures/*.pdf) from the cached
# figure data in figures/data/ (each *_data.py recomputes its npz from data/ only if the npz is missing or with --recompute).
# Usage (from the repository root):  PY=python bash figures/make_figures.sh
# With REPRO_OUTPUT set, all outputs go to $REPRO_OUTPUT/figures/ and $REPRO_OUTPUT/docs/figures/.
# Needs a LaTeX installation (matplotlib text.usetex, pdflatex with the quantikz package for the circuit diagrams).
# Panels (a) and (b) of figure 1 are drawn with GLE (gle on PATH, or GLE=path); the stored Blender renders only fix the
# panel sizes. To re-render them see figures/fig1_landscape_build.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
if command -v "${GLE:-gle}" > /dev/null 2>&1; then
  echo "== fig1_landscape"; "$PY" figures/fig1_landscape_draw.py
else
  echo "== fig1_landscape skipped: GLE (https://glx.sourceforge.io) not found; the stored figures/fig1_landscape.pdf is kept"
fi
for f in fig2_protocol fig3_chirality_bounds fig4_three_copy_advantage fig5_hardware; do
  echo "== $f"; "$PY" "figures/${f}_draw.py"
done
echo "== docs figures"
"$PY" figures/docs/newton_girard_instability_draw.py
"$PY" figures/docs/docs_hardware_tables_draw.py
"$PY" figures/docs/docs_calibration_tables_draw.py
OUTDIR="${REPRO_OUTPUT:+$REPRO_OUTPUT/}docs/figures"; mkdir -p "$OUTDIR"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
for k in 2 3 4; do
  (cd "$TMP" && pdflatex -interaction=nonstopmode -halt-on-error "$OLDPWD/figures/docs/circuit_mu$k.tex" > /dev/null)
  cp "$TMP/circuit_mu$k.pdf" "$OUTDIR/"; echo "wrote $OUTDIR/circuit_mu$k.pdf"
done
