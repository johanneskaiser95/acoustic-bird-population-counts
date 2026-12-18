#!/usr/bin/env python3
"""Paper figure (writings/paper_draft): call-level metric against the population error of counters trained on the calls.

Why: the paper's central claim in one picture. The Fréchet distance orders the generators by downstream error, the
detector recognition rate does not. English labels, IEEE column width.
Data: own generators from data_gen/generatoren_masse.csv (means over 8 species and 3 generator seeds, eval MAE over
3 seeds x 10 counters, variant C, pipeline without flock factor), fine-tuned TangoFlux from data_gen/results/
{metrics,detector}.csv and zaehler/runs.csv (both prompts averaged).
    python3 drawings/scripts/make_paper_metric_vs_error.py  ->  drawings/images/paper_metric_vs_error.pdf
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "data_gen/results"
INK, MUTED, GREY, BLUE, ORANGE = "#15201B", "#6B7A74", "#9AA6A1", "#2A6FBB", "#D9822B"
MARKER = {"multi_conv": "o", "one_each_conv": "s", "multi_species": "^", "tangoflux": "D"}
TF = ["tangofluxft_a", "tangofluxft_b"]


def points() -> tuple[pd.DataFrame, pd.Series]:
    d = pd.read_csv(ROOT / "data_gen/generatoren_masse.csv").dropna(subset=["eval_mae"])
    real = d[d.generator == "echt"].iloc[0]
    own = d[d.generator != "echt"].assign(own=True)
    m, det = pd.read_csv(RES / "metrics.csv"), pd.read_csv(RES / "detector.csv")
    runs = pd.read_csv(RES / "zaehler/runs.csv")
    tf = dict(generator="tangoflux", g=float("nan"), own=False,
              fd=m[m.version.isin(TF) & (m.source == "xc")].groupby("version").fd.mean().mean(),
              erkennung=det[det.version.isin(TF) & (det.source == "xc") & (det.detector == "aria")
                            & (det.cond == "aviary")].groupby("version").det_rate.mean().mean(),
              eval_mae=runs[(runs.side == "TangoFlux mit Fine-Tuning") & (runs.flock == "ohne")].eval_mae.mean())
    return pd.concat([own, pd.DataFrame([tf])], ignore_index=True), real


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arimo", "Arial", "DejaVu Sans"], "font.size": 7,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "pdf.fonttype": 42})
    P, real = points()
    fig, axs = plt.subplots(1, 2, figsize=(8.8 / 2.54, 4.9 / 2.54), sharey=True)
    for ax, key, lab in zip(axs, ("fd", "erkennung"), ("Fréchet distance to real calls", "ARIA recognition rate")):
        ax.axhline(real.eval_mae, color=GREY, lw=0.7, ls=(0, (3, 2)), zorder=1)
        if key == "erkennung":
            ax.axvline(real.erkennung, color=GREY, lw=0.7, ls=(0, (3, 2)), zorder=1)
        for r in P.itertuples():
            col = ORANGE if not r.own else BLUE
            filled = r.own and r.g == 1
            ax.scatter(getattr(r, key), r.eval_mae, s=18, marker=MARKER[r.generator], lw=0.9, zorder=3,
                       facecolor=col if filled or not r.own else "white", edgecolor=col)
        own = P[P.own]
        rho = own[key].corr(own.eval_mae, method="spearman")
        ax.set_title(f"Spearman ρ = {rho:+.2f}", fontsize=6.5, color=MUTED, pad=3)
        ax.set_xlabel(lab, labelpad=2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#D4DDD9")
        ax.grid(color="#E6ECE9", lw=0.5); ax.set_axisbelow(True)
    axs[0].set_xscale("log"); axs[0].set_xticks([3, 4, 6, 13]); axs[0].set_xticklabels(["3", "4", "6", "13"])
    axs[0].minorticks_off()
    axs[0].set_ylabel("Flamingo eval MAE (animals)", labelpad=2)
    axs[0].text(13.5, real.eval_mae + 2, "real calls", ha="right", va="bottom", fontsize=6, color=MUTED)
    h = [plt.Line2D([], [], marker=MARKER[k], ls="", ms=4, mfc=c, mec=c, label=n)
         for k, n, c in (("multi_conv", "multi_conv", BLUE), ("one_each_conv", "one_each_conv", BLUE),
                         ("multi_species", "multi_species", BLUE), ("tangoflux", "TangoFlux, fine-tuned", ORANGE))]
    h.append(plt.Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec=BLUE, label="open: g = 2"))
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.09),
               labelcolor=MUTED, handletextpad=0.2, columnspacing=0.8)
    fig.subplots_adjust(wspace=0.08, bottom=0.27, top=0.9, left=0.13, right=0.98)
    print(P[["generator", "g", "fd", "erkennung", "eval_mae"]].round(3).to_string(index=False))
    out = ROOT / "drawings/images/paper_metric_vs_error.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02); fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print("wrote", out)
