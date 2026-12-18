#!/usr/bin/env python3
"""Figure fig:fd in sec:verteilungsmasse: the two terms of the Fréchet Distance (eq:fd), one at a time.

Illustration only, artificial 2-D points in the look of make_embedding_pca.py (fig:pca-fd shows the same on real data).
Three cases: same clouds, mean shifted only, spread changed only. The numbers under each panel are eq:fd evaluated on the
parameters the points are drawn from (not on the sample), so one term is exactly zero where it should be.

    python make_frechet_distance.py   -> ../images/frechet_distance_de.pdf
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy import linalg

OUT = Path(__file__).resolve().parent.parent / "images" / "frechet_distance_de.pdf"
INK, MUTED, GREY, REAL, BLUE = "#191919", "#666666", "#B9C0BD", "#6B7A74", "#257de0"   # as make_embedding_tsne.py
N = 150
C_R = np.array([[1.0, 0.45], [0.45, 0.6]])
CASES = (("Gleiche Wolken", np.zeros(2), C_R),
         ("Nur verschoben", np.array([2.1, 0.5]), C_R),
         ("Nur anders gestreut", np.zeros(2), 0.16 * C_R))


def de(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def ellipse(ax, m, c, color, ls):
    w, v = np.linalg.eigh(c)
    ax.add_patch(Ellipse(m, *(4 * np.sqrt(w[::-1])), angle=np.degrees(np.arctan2(v[1, 1], v[0, 1])), fc="none", ec=color,
                         lw=0.9, ls=ls, zorder=4))
    ax.plot(*m, marker="X", ms=6, mfc=color, mec="white", mew=0.6, zorder=5)


plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arimo", "Arial", "DejaVu Sans"], "font.size": 7,
                     "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42})
rng = np.random.default_rng(0)
fig, axs = plt.subplots(1, 3, figsize=(15 / 2.54, 5.0 / 2.54), sharex=True, sharey=True)
for ax, (lab, m_g, c_g) in zip(axs, CASES):
    ax.scatter(*rng.multivariate_normal(np.zeros(2), C_R, N).T, s=4, color=GREY, lw=0)
    ax.scatter(*rng.multivariate_normal(m_g, c_g, N).T, s=4, color=BLUE, lw=0, alpha=0.8)
    ellipse(ax, np.zeros(2), C_R, REAL, (0, (3, 2))); ellipse(ax, m_g, c_g, BLUE, "-")
    if m_g.any():
        ax.plot(*zip(np.zeros(2), m_g), color=INK, lw=0.7, zorder=6)
    t1 = float((m_g ** 2).sum()); t2 = float(np.trace(C_R + c_g - 2 * linalg.sqrtm(C_R @ c_g).real))
    ax.set_title(lab, fontsize=7.5, color=INK, pad=3)
    ax.set_xlabel(f"FD = {de(t1)} + {de(abs(t2))} = {de(t1 + abs(t2))}", fontsize=7, color=INK, labelpad=3)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#D4DDD9"); sp.set_linewidth(0.6)
axs[0].set_xlim(-3.2, 5.6); axs[0].set_ylim(-2.7, 3.1)
h = [plt.Line2D([], [], marker="o", ls="", ms=4, color=GREY, label="echte Rufe"),
     plt.Line2D([], [], marker="o", ls="", ms=4, color=BLUE, label="erzeugte Rufe"),
     plt.Line2D([], [], marker="X", ls="", ms=5, mfc=INK, mec="white", label="Mittelpunkt $m$"),
     plt.Line2D([], [], color=INK, lw=0.9, label="Ellipse der Kovarianz $C$")]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.13), labelcolor=MUTED)
fig.subplots_adjust(wspace=0.05)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.03); fig.savefig(OUT.with_suffix(".png"), dpi=170, bbox_inches="tight")
print(OUT)
