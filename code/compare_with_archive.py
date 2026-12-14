#!/usr/bin/env python
"""Compare re-run outputs with the archived files in data/ (and figures/).

    python code/compare_with_archive.py <REPRO_OUTPUT dir> [--tol 1e-9] [--only SUBPATH ...]

For every file written under the re-run directory that also exists in the repository
(data/<path> or, for <dir>/figures/<path>, figures/<path>), the numbers are compared:
JSON and JSONL -> every numeric leaf (matched by key path), NPZ -> every array,
text/log/Markdown/CSV -> the sequence of numeric tokens, PDF/PNG and binary files -> byte equality.
One line per file: status (SAME / CLOSE / DIFF / ONLY-NEW), number of compared values, max |difference|.
Exit code 0 always (this is a report; the reproduce script records it in its log).
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import DATA, FIGURES  # noqa: E402

NUM = re.compile(r"(?<![A-Za-z_])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def flatten(x, pre=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flatten(v, f"{pre}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flatten(v, f"{pre}[{i}]")
    elif isinstance(x, bool) or x is None:
        yield pre, x
    elif isinstance(x, (int, float)):
        yield pre, float(x)
    else:
        yield pre, x


def load_json(p):
    if p.suffix == ".jsonl":
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return json.loads(p.read_text())


def cmp_pairs(a, b):
    """a, b: dict path -> value. Returns (n, maxdiff, mismatched_non_numeric)."""
    n, md, bad = 0, 0.0, 0
    for k in set(a) | set(b):
        x, y = a.get(k, "<missing>"), b.get(k, "<missing>")
        if isinstance(x, float) and isinstance(y, float):
            n += 1
            if math.isnan(x) and math.isnan(y):
                continue
            if math.isinf(x) or math.isinf(y):
                bad += x != y
                continue
            md = max(md, abs(x - y))
        elif x != y and not (isinstance(x, str) and isinstance(y, str) and ("created" in k or "time" in k or "date" in k)):
            bad += 1
    return n, md, bad


def compare(new, old):
    s = new.suffix
    if s in (".json", ".jsonl"):
        a, b = dict(flatten(load_json(new))), dict(flatten(load_json(old)))
        return cmp_pairs(a, b)
    if s == ".npz":
        A, B = np.load(new, allow_pickle=True), np.load(old, allow_pickle=True)
        n, md, bad = 0, 0.0, 0
        for k in set(A.files) | set(B.files):
            if k not in A.files or k not in B.files:
                bad += 1
                continue
            x, y = A[k], B[k]
            if x.shape != y.shape:
                bad += 1
                continue
            if x.dtype.kind in "fciu" and y.dtype.kind in "fciu":
                d = np.abs(x.astype(complex) - y.astype(complex))
                d = d[~np.isnan(d)]
                n += x.size
                md = max(md, float(d.max()) if d.size else 0.0)
            else:
                bad += int(not np.array_equal(x, y))
        return n, md, bad
    if s in (".log", ".md", ".txt", ".csv", ".tsv", ".tex"):
        a = [float(t) for t in NUM.findall(new.read_text(errors="replace"))]
        b = [float(t) for t in NUM.findall(old.read_text(errors="replace"))]
        if len(a) != len(b):
            return len(a), float("nan"), abs(len(a) - len(b))
        return len(a), max((abs(x - y) for x, y in zip(a, b)), default=0.0), 0
    same = hashlib.sha256(new.read_bytes()).digest() == hashlib.sha256(old.read_bytes()).digest()
    return 1, 0.0 if same else float("nan"), 0 if same else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these sub-paths of the re-run directory")
    a = ap.parse_args()
    root = Path(a.outdir).resolve()
    rows = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.relative_to(root).parts[0] in ("logs", "B20"):
            continue
        rel = p.relative_to(root)
        if a.only and not any(str(rel).startswith(o) for o in a.only):
            continue
        if any(part.endswith("ckpt") or "ckpt" in part for part in rel.parts) or p.suffix in (".pkl",):
            continue
        old = FIGURES / Path(*rel.parts[1:]) if rel.parts[0] == "figures" else DATA / rel
        if not old.exists():
            rows.append(("ONLY-NEW", str(rel), 0, ""))
            continue
        try:
            n, md, bad = compare(p, old)
        except Exception as e:  # report, do not stop
            rows.append(("ERROR", str(rel), 0, f"{type(e).__name__}: {e}"))
            continue
        st = "SAME" if (bad == 0 and md == 0) else ("CLOSE" if bad == 0 and md <= a.tol else "DIFF")
        rows.append((st, str(rel), n, f"max|diff|={md:.3g}" + (f", {bad} non-numeric/structural differences" if bad else "")))
    for st, rel, n, msg in rows:
        print(f"{st:8s} {rel}  [{n} values] {msg}")
    cnt = {k: sum(r[0] == k for r in rows) for k in ("SAME", "CLOSE", "DIFF", "ONLY-NEW", "ERROR")}
    print("SUMMARY " + ", ".join(f"{k}={v}" for k, v in cnt.items()))


if __name__ == "__main__":
    main()
