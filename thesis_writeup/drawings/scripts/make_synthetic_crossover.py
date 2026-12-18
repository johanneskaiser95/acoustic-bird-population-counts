#!/usr/bin/env python3
"""Figure for sec:synthetic-aviaries: MAE of mean and upper tail by population band and activity contrast.

Taken over from bird_population/approaches/ablation/synthetic/v5.py, function plot_crossover()
(lines 290-307, commit e571101), which wrote results/crossover.pdf, the same figure as
arbeiten/thesis/abbildungen/kapitel_5_ergebnisse/abb_01_crossover.pdf. The data are unchanged:
the flamingo rows of crossover.csv, systems crnn_mean (crnn+plain) and crnn_tail (crnn+tail+plain).
Changed: a first panel with all eval scenes (the values of tab:eb-h1), thesis style, and every
panel spans the same 7 birds on the y axis, so that the gap between the two lines is comparable
across panels instead of vanishing at large N (old: y from 0) or being blown up at small N (autoscale).
The script checks the "all" rows against hypotheses.csv (H1 flamingo, mae_a / mae_b).

    .venv/bin/python writings/thesis/figures/scripts/make_synthetic_crossover.py [--lang {en,de,both}]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent                       # writings/thesis/figures/scripts
ROOT = HERE.parents[1] / "data/ergebnisse/bird_sound_analysis"   # Kopien, siehe data/kopiere_ergebnisse.py
COPIES = ROOT / "results/00_daten/dateien"                    # copies under their original path
RES = COPIES / "approaches/ablation/synthetic/results"
OUT = HERE.parent / "images/synthetic_crossover.pdf"

CM = 1 / 2.54
WIDTH = 15 * CM                                               # text block width
INK, MUTED, SUB, GRID = "#15201B", "#44524C", "#6B7A74", "#D4DDD9"
SP_COL = {"Greater flamingo": "#C2306A", "Red-billed quelea": "#2F6DB5", "Hadada ibis": "#B7791F",
          "Pied avocet": "#6B7A74"}
SPAN = 7.0                                                    # y range of every panel, birds
BANDS = ["all", "small", "medium", "large"]

TXT = {
    "en": dict(mean="Mean (crnn+plain)", tail="Upper tail (crnn+tail+plain)", all="All scenes",
               x="Activity contrast", y="MAE on eval scenes (birds)", scenes="scenes"),
    "de": dict(mean="Mittel (crnn+plain)", tail="Oberer Rand (crnn+tail+plain)", all="Alle Szenen",
               x="Aktivitätskontrast", y="MAE auf den eval-Szenen (Tiere)", scenes="Szenen"),
}


def setup_mpl():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arimo", "Arial", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.edgecolor": SUB, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "axes.formatter.use_locale": False,
    })


def num(x, lang: str) -> str:
    s = f"{x:g}"
    return s.replace(".", ",") if lang == "de" else s


def load() -> pd.DataFrame:
    t = pd.read_csv(RES / "crossover.csv")
    t = t[(t.species == "flamingo") & t.system.isin(["crnn_mean", "crnn_tail"])]
    # the "all" band is the H1 comparison of tab:eb-h1
    h = pd.read_csv(RES / "hypotheses.csv").query("hypothesis == 'H1' and species == 'flamingo' and part != 'overall'")
    for r in h.itertuples():
        c = int(r.part.split("_")[1].rstrip("x"))
        a = t[(t.contrast == c) & (t.n_band == "all")].set_index("system")
        assert np.isclose(a.mae["crnn_mean"], r.mae_a) and np.isclose(a.mae["crnn_tail"], r.mae_b), r.part
        assert a.aviaries.iloc[0] == r.n_aviaries, r.part
    return t


def fig_crossover(t: pd.DataFrame, lang: str):
    tx = TXT[lang]
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 5.6 * CM), sharex=True)
    style = {"crnn_mean": (SUB, "o", tx["mean"]), "crnn_tail": (SP_COL["Greater flamingo"], "s", tx["tail"])}
    for ax, b in zip(axes, BANDS):
        h = t[t.n_band == b]
        for s, (col, mk, lab) in style.items():
            x = h[h.system == s].sort_values("contrast")
            ax.plot(x.contrast, x.mae, color=col, marker=mk, lw=1.3, ms=4, label=lab, zorder=3)
        mid = (h.mae.min() + h.mae.max()) / 2
        lo = max(0.0, np.floor(mid - SPAN / 2))
        ax.set_ylim(lo, lo + SPAN)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: num(v, lang)))
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4], ["1×", "2×", "4×"])
        ax.minorticks_off()
        ax.set_xlim(0.8, 5)
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
        n = h.sort_values("contrast").drop_duplicates("contrast").aviaries.tolist()
        head = tx["all"] if b == "all" else "N = " + ", ".join(h.n_range.iloc[0].split("/"))
        ax.set_title(head, fontsize=8, color=INK, pad=12)
        ax.text(0.5, 1.02, f"{'/'.join(str(int(k)) for k in n)} {tx['scenes']}", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=6.8, color=MUTED)
    axes[0].set_ylabel(tx["y"])
    fig.supxlabel(tx["x"], fontsize=8, color=INK, y=0.09)
    hd, lb = axes[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.2)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", choices=["en", "de", "both"], default="de")
    a = ap.parse_args()
    setup_mpl()
    t = load()
    for lang in (["en", "de"] if a.lang == "both" else [a.lang]):
        out = OUT if lang == "en" else OUT.with_name(OUT.stem + "_de.pdf")
        fig = fig_crossover(t, lang)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()
