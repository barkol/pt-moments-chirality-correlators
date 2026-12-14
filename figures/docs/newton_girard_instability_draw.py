#!/usr/bin/env python3
"""Newton-Girard instability figure of docs/extended_derivations.pdf (drawing layer only): reads
figures/data/docs_ng_instability.npz (newton_girard_instability_data.py builds it if missing). Logarithmic axes are drawn as
log10 axes (integer tick labels, no exponents). Output: docs/figures/newton_girard_instability.pdf."""
import os, sys, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "code"))
from repo_paths import REPO
import figstyle as F
import newton_girard_instability_data as figdata
F.apply()
import matplotlib.pyplot as plt
plt.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8})   # labels with subscripts: 8 pt, so that the subscripts are 6 pt
import matplotlib.pyplot as plt
z = figdata.main(); h = z["h"]
col = dict(zip((2, 3, 4, 5, 6), F.seq(5))); mkr = {2: "o", 3: "s", 4: "^", 5: "D", 6: "v"}
fig, axs = plt.subplots(1, 2, figsize=(F.W_MAIN, 2.3), layout="constrained")
lh = np.log10(h)
for ax, name, ks, ttl, ref in ((axs[0], "2x2", (2, 3, 4), r"two qubits", 1.0), (axs[1], "2x3", (2, 3, 4, 5, 6), r"qubit--qutrit", 0.5)):
    for k in ks:
        for sn, fc in (("p", None), ("m", "none")):
            y = z[f"dN_{name}_mu{k}_{sn}"]; ok = y > 1e-7
            ax.plot(lh[ok], np.log10(y[ok]), mkr[k], ms=3.4, mfc=(col[k] if fc is None else fc), mec=F.INK if fc is None else col[k], mew=0.5 if fc is None else 0.9, ls="none",
                    label=(rf"$\mu_{k}$" if sn == "p" else None))
    c0 = np.nanmax(np.concatenate([z[f"dN_{name}_mu{k}_{s}"][:1] for k in ks for s in "pm"])) / h[0] ** ref
    hh = np.array([lh[0], lh[-1]]); ax.plot(hh, np.log10(c0) + ref * hh, "-", color=F.GREY, lw=1.0)
    ax.text(0.97, 0.05, "slope 1" if ref == 1.0 else "slope 1/2", transform=ax.transAxes, ha="right", color=F.GREY)
    ax.set_xlabel(r"$\log_{10}$ of the error $h$ of one moment"); ax.set_title(ttl, pad=2)
    ax.legend(loc="upper left", ncol=2 if len(ks) > 3 else 1, columnspacing=0.8, handlelength=1.0, borderaxespad=0.15)
    ax.set_xticks(np.arange(np.ceil(lh[0]), np.floor(lh[-1]) + 1)); ax.set_xticklabels([r"$%d$" % int(v) if v >= 0 else r"$-%d$" % int(-v) for v in ax.get_xticks()])
    yt = ax.get_yticks(); ax.set_yticks([v for v in yt if abs(v - round(v)) < 1e-9]); ax.set_yticklabels([r"$-%d$" % int(-v) if v < 0 else r"$%d$" % int(v) for v in ax.get_yticks()])
axs[0].set_ylabel(r"$\log_{10}\,|\mathcal{N}_{\mathrm{NG}}-\mathcal{N}|$")
F.place_rows(fig, [[(axs[0], "(a)"), (axs[1], "(b)")]])
OUTDIR = Path(os.environ["REPRO_OUTPUT"]) / "docs" / "figures" if os.environ.get("REPRO_OUTPUT") else REPO / "docs" / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTDIR / "newton_girard_instability.pdf"); print("wrote", OUTDIR / "newton_girard_instability.pdf")
