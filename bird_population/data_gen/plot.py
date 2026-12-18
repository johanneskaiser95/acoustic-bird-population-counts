#!/usr/bin/env python3
"""WP-E-06 figures from compare.csv / compare_guidance.csv / detector.csv / metrics.csv.

    $PY plot.py                -> results/delta_by_species.pdf/.png (German, thesis)
    The paper's English figures: arbeiten/papers/one_generator_or_eight/scripts/plot_figures.py

delta: detection-rate difference single - multi per species and detector with the paired 95 % bootstrap interval,
species ordered by their number of training calls (the axis of the hypothesis).
guidance: detection rate and diversity against the guidance scale per arm (seeds averaged), real calls as reference.
"""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
import config as C

COL = {"multi": "#7a7a74", "match": "#2a78d6", "full": "#eb6834"}
MARK = {"multi": "D", "match": "o", "full": "s"}
DET = {"aria": "ARIA", "birdnet": "BirdNET 2.4", "perch": "PERCH v2", "birdset": "BirdSet ConvNeXt"}
INK, MUTED, GRID = "#1f1f1e", "#8a8984", "#e6e5e0"
TXT = {"de": dict(match="gleiche Exposition (match)", full="volles Budget (full)", y="Δ Erkennungsrate\n(Einzel − Mehrarten)",
                  title="Einzelmodell minus Mehrarten-Modell · Volierenhintergrund, XC-Test, g = 2, Mittel über Seeds, 95-%-Bootstrap",
                  foot="Arten nach Zahl der Trainingsrufe sortiert (in Klammern). Unter 0: das gemeinsame Modell wird öfter erkannt."),
       "en": dict(match="same exposure (match)", full="full budget (full)", y="Δ detection rate\n(single − multi)", title="", foot="")}
NAME = {"hadada": "Hadada", "hoopoe": "Hoopoe", "quelea": "Quelea", "turtle_dove": "Turtle dove", "wigeon": "Wigeon",
        "oystercatcher": "Oystercatcher", "house_sparrow": "House sparrow", "flamingo": "Flamingo"}


def style(ax, size):
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED); ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=size, width=0.6)


def delta(lang: str, out: list, figsize, fs: float) -> None:
    t = TXT[lang]
    r = pd.read_csv(C.RESULTS / "compare.csv").query("value == 'det' and cond == 'aviary' and source == 'xc'")
    order = r.drop_duplicates("species").sort_values("n_train").species.tolist()
    n = r.drop_duplicates("species").set_index("species").n_train
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True, sharey=True)
    for ax, (d, title) in zip(axes.flat, DET.items()):
        ax.axhline(0, color=MUTED, lw=0.8)
        for k, arm in enumerate(("match", "full")):
            g = r[(r.detector == d) & (r.arm == arm)].set_index("species").reindex(order)
            x = np.arange(len(order)) + (k - 0.5) * 0.26
            ax.errorbar(x, g.delta, yerr=[g.delta - g.lo, g.hi - g.delta], fmt=MARK[arm], ms=fs * 0.55, color=COL[arm],
                        ecolor=COL[arm], elinewidth=1.1, capsize=0, label=t[arm])
        ax.set_title(title, fontsize=fs + 1, color=INK, loc="left", pad=3)
        style(ax, fs)
    lab = [f"{(NAME[s] if lang == 'en' else s.replace('_', ' '))} ({n[s]:,})".replace(",", " " if lang == "de" else ",")
           for s in order]
    for ax in axes[1]:
        ax.set_xticks(range(len(order)), lab, rotation=35, ha="right", rotation_mode="anchor")
    for ax in axes[:, 0]:
        ax.set_ylabel(t["y"], fontsize=fs, color=INK)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=fs, ncol=2, loc="upper right", bbox_to_anchor=(0.995, 1.0))
    if t["title"]:
        fig.suptitle(t["title"], fontsize=fs + 2, color=INK, x=0.01, ha="left")
        fig.text(0.01, 0.005, t["foot"], fontsize=fs, color=MUTED)
    fig.tight_layout(rect=(0, 0.02 if t["foot"] else 0, 1, 0.93 if t["title"] else 0.95), h_pad=0.6, w_pad=0.6)
    for p in out:
        fig.savefig(p, dpi=200)


def guidance(out, figsize, fs: float) -> None:
    det = pd.read_csv(C.RESULTS / "detector.csv").query("detector == 'aria' and cond == 'aviary' and source == 'xc'")
    met = pd.read_csv(C.RESULTS / "metrics.csv").query("source == 'xc'")
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, (df, col, ylab, ref) in zip(axes, ((det, "det_rate", "ARIA detection rate", "real"),
                                               (met, "diversity", "diversity (real = 1)", "real"))):
        for arm in ("multi", "match", "full"):
            q = df[df.version.str.match(rf"^{arm}_s\d_g\d$")].copy()
            q["g"] = q.version.str[-1].astype(int)
            m = q.groupby(["g", "version"])[col].mean().groupby("g")                     # mean over species, then seeds
            ax.plot(m.mean().index, m.mean().values, marker=MARK[arm], ms=fs * 0.5, lw=1.4, color=COL[arm], label=arm)
        ax.axhline(df[df.version == ref][col].mean(), color=MUTED, lw=0.9, ls=(0, (3, 2)), label="real calls")
        ax.set_xticks([1, 2, 4]); ax.set_xlabel("guidance scale g", fontsize=fs, color=INK)
        ax.set_ylabel(ylab, fontsize=fs, color=INK)
        style(ax, fs)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=fs - 0.5, ncol=4, loc="upper center", handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.88))
    fig.savefig(out, dpi=200)


if __name__ == "__main__":
    delta("de", [C.RESULTS / "delta_by_species.pdf", C.RESULTS / "delta_by_species.png"], (10, 6.4), 8)
