"""Locations of the repository data, shared by all scripts.

Scripts read the archived inputs and outputs from ``data/`` and write their results back to the same
relative location. Set the environment variable ``REPRO_OUTPUT`` to a directory to redirect all writes
there instead (``reproduce.sh`` does this, so a re-run never overwrites the archived files); reads then
prefer a file already written to ``REPRO_OUTPUT`` and fall back to ``data/``.

    from repo_paths import data, inp, out
    counts = json.load(open(inp("hardware", "davrueql7guc73cfdvu0", "counts_davrueql7guc73cfdvu0.json")))
    json.dump(result, open(out("processed", "noDD_estimators", "results_kingston.json"), "w"))
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
FIGURES = REPO / "figures"
_o = os.environ.get("REPRO_OUTPUT")
OUT_ROOT = Path(_o).resolve() if _o else DATA


def data(*parts):
    """Archived file or directory under data/ (read only)."""
    return DATA.joinpath(*parts)


def inp(*parts):
    """Input path: the re-run output if it exists, otherwise the archived file under data/."""
    p = OUT_ROOT.joinpath(*parts)
    return p if p.exists() else DATA.joinpath(*parts)


def out(*parts, is_dir=False):
    """Output path under REPRO_OUTPUT (default: data/); parent directories are created."""
    p = OUT_ROOT.joinpath(*parts)
    (p if is_dir else p.parent).mkdir(parents=True, exist_ok=True)
    return p


def fig_inp(*parts):
    """Figure input under figures/ (e.g. figures/data/<name>.npz); a re-run copy under REPRO_OUTPUT/figures wins."""
    if _o:
        p = OUT_ROOT.joinpath("figures", *parts)
        if p.exists():
            return p
    return FIGURES.joinpath(*parts)


def fig_out(*parts):
    """Figure output (PDF/PNG or figures/data/*.npz): figures/ by default, REPRO_OUTPUT/figures/ when set."""
    p = (OUT_ROOT / "figures" if _o else FIGURES).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
