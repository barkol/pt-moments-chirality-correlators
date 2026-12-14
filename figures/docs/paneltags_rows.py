"""Panel tags (a), (b), ... for multi-row figures: one height per grid row (above the highest element of any panel of that row),
left edge of the tag = left edge of the full panel box (with the axis label). Identical to paneltags.py for single-row figures.
Usage: tag(ax, "(a)") while drawing, place(fig) just before savefig."""
_REG = {}
def tag(ax, label):
    _REG.setdefault(id(ax.figure), []).append((ax, label))
def place(fig, pad_pt=3.0, fontsize=8):
    items = _REG.pop(id(fig), [])
    if not items: return
    eng = fig.get_layout_engine(); Hin = fig.get_size_inches()[1]
    if eng is not None: eng.set(rect=(0, 0, 1, 1 - (pad_pt + fontsize * 1.35) / 72.0 / Hin))
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W, H = fig.get_size_inches() * fig.dpi
    bbs = [ax.get_tightbbox(r) for ax, _ in items]
    rows = [ax.get_subplotspec().rowspan.start for ax, _ in items]
    ytop = {}
    for rw, b in zip(rows, bbs): ytop[rw] = max(ytop.get(rw, 0), b.y1 / H + pad_pt / 72.0 / Hin)
    for (ax, lab), b, rw in zip(items, bbs, rows):
        fig.text(b.x0 / W, ytop[rw], r"\textbf{" + lab + "}", ha="left", va="bottom", fontsize=fontsize)
