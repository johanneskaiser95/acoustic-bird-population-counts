#!/usr/bin/env python3
"""Figure fig:pca-fd: the two parts of the Fréchet Distance on real data, flamingo, one close and one far generator.

Why PCA and not t-SNE: a linear projection keeps means and covariances (projected), so mean and 2-sigma ellipse can be
drawn as in eq:fd; t-SNE keeps neither. One projection per figure, fitted on the raw Perch embeddings of all three sets
(real, multi_conv, TangoFlux without training), so both panels share axes. FD as in make_embedding_tsne.py (64 axes).
Data and loading: make_embedding_tsne.py.

    ~/projects/birds_counting/.venv/bin/python drawings/scripts/make_embedding_pca.py   -> drawings/images/embedding_pca_fd_de.pdf
"""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from make_embedding_tsne import load, fd, de, save, INK, MUTED, GREY, BLUE

ART = "flamingo"
PANELS = (("mc", "multi_conv, g = 1"), ("tf", "TangoFlux ohne Training"))


def ellipse(ax, p: np.ndarray, color: str, ls):
    m, c = p.mean(0), np.cov(p, rowvar=False)
    w, v = np.linalg.eigh(c)
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    ax.add_patch(Ellipse(m, *(4 * np.sqrt(w[::-1])), angle=ang, fc="none", ec=color, lw=0.9, ls=ls, zorder=4))
    ax.plot(*m, marker="X", ms=6, mfc=color, mec="white", mew=0.6, zorder=5)
    return m


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arimo", "Arial", "DejaVu Sans"], "font.size": 7,
                         "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42})
    d = load(); d = d[d.art == ART]
    E = {k: np.stack(d[d.set == k].emb) for k in ("echt", *(k for k, _ in PANELS))}
    allE = np.vstack(list(E.values())); mu = allE.mean(0)
    _, s, Vt = np.linalg.svd(allE - mu, full_matrices=False)
    share = s[:2] ** 2 / (s ** 2).sum()
    P = {k: (e - mu) @ Vt[:2].T for k, e in E.items()}

    fig, axs = plt.subplots(1, 2, figsize=(15 / 2.54, 6.4 / 2.54), sharex=True, sharey=True)
    for ax, (key, lab) in zip(axs, PANELS):
        ax.scatter(*P["echt"].T, s=4, color=GREY, lw=0, rasterized=True)
        ax.scatter(*P[key].T, s=4, color=BLUE, lw=0, alpha=0.8, rasterized=True)
        mr = ellipse(ax, P["echt"], "#6B7A74", (0, (3, 2)))
        mg = ellipse(ax, P[key], BLUE, "-")
        ax.annotate("", mg, mr, arrowprops=dict(arrowstyle="-", color=INK, lw=0.7), zorder=6)
        ax.set_title(f"{lab}: FD {de(fd(E[key], E['echt']))}", fontsize=7.5, color=INK, pad=3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#D4DDD9"); sp.set_linewidth(0.6)
        ax.set_xlabel(f"Hauptachse 1 ({de(100 * share[0])[:-1]} %)", fontsize=6.5, color=MUTED, labelpad=2)
    axs[0].set_ylabel(f"Hauptachse 2 ({de(100 * share[1])[:-1]} %)", fontsize=6.5, color=MUTED, labelpad=2)
    h = [plt.Line2D([], [], marker="o", ls="", ms=4, color=GREY, label="echte Rufe"),
         plt.Line2D([], [], marker="o", ls="", ms=4, color=BLUE, label="erzeugte Rufe"),
         plt.Line2D([], [], marker="X", ls="", ms=5, mfc=INK, mec="white", label="Mittelpunkt"),
         plt.Line2D([], [], color=INK, lw=0.9, label="2σ-Ellipse der Streuung")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.06),
               labelcolor=MUTED)
    fig.subplots_adjust(wspace=0.05, bottom=0.14)
    for k, _ in PANELS:
        print(k, "FD", round(fd(E[k], E["echt"]), 2), "n", len(E[k]), "n_real", len(E["echt"]))
    print("share", share)
    save(fig, "embedding_pca_fd_de")
