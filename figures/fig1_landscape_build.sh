#!/usr/bin/env bash
# Figure 1 from scratch: data (npz) -> Blender renders (optional, slow; they only fix the panel sizes) -> panel data ->
# drawing (panels (a), (b) with GLE, panel (c) with matplotlib).
# Usage (from the repository root):  bash figures/fig1_landscape_build.sh [--render]
#   without --render the stored renders in figures/fig1_render/ are used (only the composition is redone);
#   --render re-renders both scenes with Blender 4.5 (BLENDER=path/to/blender; tens of minutes on CPU).
# With REPRO_OUTPUT set, all outputs go to $REPRO_OUTPUT/figures/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"; BLENDER="${BLENDER:-blender}"
"$PY" figures/fig1_landscape_data.py
if [ "${1:-}" = "--render" ]; then
  [ -n "${REPRO_OUTPUT:-}" ] && { echo "note: renders go to $REPRO_OUTPUT/figures/fig1_render; copy them to figures/fig1_render to use them"; }
  "$BLENDER" -b -P figures/fig1_landscape_blender.py -- A 0 2400 2400 160
  FIG1_ELL_ALPHA=0.36 FIG1_DENOISE=1 "$BLENDER" -b -P figures/fig1_landscape_blender.py -- B 3 2000 1600 128
fi
"$PY" figures/fig1_landscape_draw.py --recompute   # fig1_panel_a_data.py needs shapely
