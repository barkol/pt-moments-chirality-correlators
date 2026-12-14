#!/usr/bin/env python3
"""Data layer of the Newton-Girard instability figure of docs/extended_derivations.pdf: error of the negativity reconstructed
by Newton-Girard when one moment is perturbed by h (pure state, theta = 45 deg).
Compute-if-missing: writes figures/data/docs_ng_instability.npz (--recompute forces) and prints the log-log slopes.
Drawing: newton_girard_instability_draw.py."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from repo_paths import fig_inp, fig_out

def spectrum(d, theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([c * c, s * s, c * s, -c * s] + [0.0] * (d - 4))

def power_sums(lam, n): return np.array([np.sum(lam ** k) for k in range(1, n + 1)])

def esym(p):                      # Newton-Girard: e_k = (1/k) sum_i (-1)^{i-1} e_{k-i} p_i
    e = [1.0]
    for k in range(1, len(p) + 1):
        e.append(sum((-1) ** (i - 1) * e[k - i] * p[i - 1] for i in range(1, k + 1)) / k)
    return e

def neg_from_moments(p):
    e = esym(p); coef = [(-1) ** k * e[k] for k in range(len(e))]
    r = np.roots(coef)
    return float(np.sum(np.clip(-r.real, 0, None)))

def build():
    theta = np.pi / 4; hs = np.logspace(-6, -2, 17); res = {"h": hs, "theta": theta}
    for d, ks, name in ((4, (2, 3, 4), "2x2"), (6, (2, 3, 4, 5, 6), "2x3")):
        lam = spectrum(d, theta); p0 = power_sums(lam, d); N0 = neg_from_moments(p0)
        assert abs(N0 - 0.5 * np.sin(theta)) < 1e-6
        res[f"N0_{name}"] = N0
        for k in ks:
            for sg, sn in ((1, "p"), (-1, "m")):
                dN = []
                for h in hs:
                    p = p0.copy(); p[k - 1] += sg * h
                    dN.append(abs(neg_from_moments(p) - N0))
                res[f"dN_{name}_mu{k}_{sn}"] = np.array(dN)
    return res

def main():
    p = fig_inp("data", "docs_ng_instability.npz")
    if p.exists() and "--recompute" not in sys.argv:
        return np.load(p)
    np.savez(fig_out("data", "docs_ng_instability.npz"), **build()); print("wrote", fig_out("data", "docs_ng_instability.npz"))
    return np.load(fig_out("data", "docs_ng_instability.npz"))

if __name__ == "__main__":
    z = main()
    for name in ("2x2", "2x3"):
        for key in sorted(k for k in z.files if k.startswith("dN_" + name)):
            y = z[key]; m = y > 1e-9
            sl = np.polyfit(np.log10(z["h"][m]), np.log10(y[m]), 1)[0] if m.sum() > 3 else float("nan")
            print(key, "log-log slope = %.2f, dN(h=1e-4) = %.2e" % (sl, y[np.argmin(abs(z['h'] - 1e-4))]))
