"""Shared helpers for both DMV assignments (IIIT Sonepat).
Author : Kushagra Agrawal | Roll No. 12413032 | B.Tech Data Science & Analytics
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROLL_NO = 12413032          # university roll number used as the RNG seed

# ---- Palette: one accent + muted greys, colour-blind safe (Tufte: ink for data only) ----
C_MAIN, C_ACC, C_GREY, C_RED = "#1f4e79", "#d98324", "#8c8c8c", "#b03a2e"
CAT = ["#1f4e79", "#d98324", "#2e8b57", "#8e44ad", "#b03a2e", "#5d6d7e", "#17a2b8"]

def tufte_style():
    """Minimal-ink matplotlib style: no top/right spines, light grid, no chart-junk."""
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#555555", "axes.labelcolor": "#222222",
        "axes.titleweight": "bold", "axes.titlesize": 10,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False,
        "axes.prop_cycle": matplotlib.cycler(color=CAT),
    })

def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[figure saved] {path}")

def ecdf(x):
    x = np.sort(np.asarray(x)); return x, np.arange(1, len(x) + 1) / len(x)

# ---- Haar wavelet transform (hand-coded, no PyWavelets dependency) ----
def haar_dwt(signal):
    """Full multi-level orthonormal Haar DWT. len(signal) must be a power of two.
    Returns [approx_final, detail_L, ..., detail_1]."""
    a = np.asarray(signal, float); details = []
    while len(a) > 1:
        ev, od = a[0::2], a[1::2]
        details.append((ev - od) / np.sqrt(2))
        a = (ev + od) / np.sqrt(2)
    return [a] + details[::-1]

def haar_idwt(coeffs):
    a = coeffs[0]
    for d in coeffs[1:]:
        out = np.empty(2 * len(a))
        out[0::2] = (a + d) / np.sqrt(2); out[1::2] = (a - d) / np.sqrt(2)
        a = out
    return a

def haar_compress(signal, keep):
    """Keep the `keep` largest-magnitude wavelet coefficients, zero the rest, reconstruct."""
    co = haar_dwt(signal); flat = np.concatenate(co)
    thr = np.sort(np.abs(flat))[::-1][keep - 1]
    co2 = [np.where(np.abs(c) >= thr, c, 0.0) for c in co]
    return haar_idwt(co2), int(sum((c != 0).sum() for c in co2))

def h(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)
