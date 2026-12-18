#!/usr/bin/env python3
"""Abbildungen: t-SNE der Perch-Embeddings echter und erzeugter Rufe (Xeno-canto-Testrufe), in 2 und 3 Dimensionen.

Warum: macht sichtbar, was die Fréchet Distance als Zahl sagt – wie weit die Wolke der erzeugten Rufe von der der echten liegt.
t-SNE erhält Nachbarschaften, keine Abstände und keine Wolkengrößen; die Bilder veranschaulichen die Zahl, sie belegen sie nicht.
Daten: Perch-Embeddings aus data_gen/work/det/perch (Vocos, TangoFlux) und bird_population/data_gen/work/det/perch (Griffin-Lim).
    ~/projects/birds_counting/.venv/bin/python drawings/scripts/make_embedding_tsne.py
    ->  drawings/images/embedding_tsne_{arten,generatoren,3d}_de.pdf
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

HERE = Path(__file__).resolve().parent
NEW = HERE.parents[1] / "data_gen/work/det/perch"
OLD = Path.home() / "projects/bird_population/data_gen/work/det/perch"
INK, MUTED, GREY, BLUE = "#191919", "#666666", "#B9C0BD", "#257de0"
ARTEN = {"turtle_dove": "Turteltaube", "hadada": "Hagedasch", "wigeon": "Pfeifente", "oystercatcher": "Austernfischer",
         "house_sparrow": "Haussperling", "flamingo": "Rosaflamingo", "quelea": "Blutschnabelweber", "hoopoe": "Wiedehopf"}
FARBE = dict(zip(ARTEN, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]))
SETS = (("echt", "echte Rufe\n", NEW / "clean__real.npz"),
        ("mc", "multi_conv,\ng = 1", OLD / "clean__multibudget_s0_g1.npz"),
        ("oe", "one_each, g = 2,\nVocos", NEW / "clean__match_s0_g2+vocos.npz"),
        ("tft", "TangoFlux mit\nFine-Tuning", NEW / "clean__tangofluxft_a.npz"),
        ("tf", "TangoFlux ohne\nTraining", NEW / "clean__tangoflux_a.npz"))
DETAIL = ("flamingo", "turtle_dove", "hoopoe")


def load() -> pd.DataFrame:
    out = []
    for key, _, p in SETS:
        z = np.load(p)
        f = pd.Series(z["files"]).str.removesuffix(".wav")
        d = pd.DataFrame({"set": key, "art": f.str.split("__").str[0], "quelle": f.str.split("__").str[1].str.split("_").str[0]})
        d["emb"] = list(z["emb"].astype(np.float32))
        out.append(d[d.quelle == "xc"])
    return pd.concat(out, ignore_index=True)


def fd(a, b, k: int = 64) -> float:                               # wie bird_population/data_gen/metrics.py
    c = np.vstack([a, b]); c = c - c.mean(0)
    V = np.linalg.svd(c, full_matrices=False)[2][:k]
    a, b = a @ V.T, b @ V.T
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca + cb - 2 * linalg.sqrtm(ca @ cb).real))


def tsne(E: np.ndarray, dim: int) -> np.ndarray:
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    E = PCA(50, random_state=0).fit_transform(E)                  # übliche Vorstufe: entrauscht und beschleunigt
    return TSNE(dim, metric="cosine", perplexity=30, init="pca", random_state=0).fit_transform(E)


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#D4DDD9"); s.set_linewidth(0.6)


def de(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def save(fig, name: str):
    out = HERE.parent / f"images/{name}.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03); fig.savefig(out.with_suffix(".png"), dpi=170, bbox_inches="tight")
    plt.close(fig); print("wrote", out)


def fig_arten(d: pd.DataFrame):
    """Ein gemeinsames t-SNE über alle Arten und alle fünf Mengen; ein Feld je Menge, Farbe = Art."""
    xy = tsne(np.stack(d.emb), 2)
    fig, axs = plt.subplots(1, 5, figsize=(17 / 2.54, 4.4 / 2.54), sharex=True, sharey=True)
    real = (d.set == "echt").to_numpy()
    for ax, (key, lab, _) in zip(axs, SETS):
        m = (d.set == key).to_numpy()
        if key != "echt":
            ax.scatter(*xy[real].T, s=1.5, color=GREY, lw=0, rasterized=True)
        ax.scatter(*xy[m].T, s=2.2, c=d.art[m].map(FARBE), lw=0, rasterized=True)
        ax.set_title(lab, fontsize=7, color=INK, pad=3); clean(ax)
    h = [plt.Line2D([], [], marker="o", ls="", ms=3.5, color=FARBE[a], label=ARTEN[a]) for a in ARTEN]
    h.append(plt.Line2D([], [], marker="o", ls="", ms=3.5, color=GREY, label="echte Rufe (Hintergrund)"))
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.17), labelcolor=MUTED)
    fig.subplots_adjust(wspace=0.06); save(fig, "embedding_tsne_arten_de")


def per_art(d: pd.DataFrame, dim: int) -> dict:
    """Je Art ein eigenes t-SNE über echte Rufe und alle vier Generatoren."""
    out = {}
    for a in DETAIL:
        s = d[d.art == a].reset_index(drop=True)
        E = np.stack(s.emb); r = E[(s.set == "echt").to_numpy()]
        out[a] = (s, tsne(E, dim), {k: fd(E[(s.set == k).to_numpy()], r) for k, _, _ in SETS[1:]})
    return out


def fig_generatoren(d: pd.DataFrame):
    P = per_art(d, 2)
    fig, axs = plt.subplots(len(DETAIL), 4, figsize=(16 / 2.54, 11.5 / 2.54))
    for i, a in enumerate(DETAIL):
        s, xy, f = P[a]; real = (s.set == "echt").to_numpy()
        for j, (key, lab, _) in enumerate(SETS[1:]):
            ax = axs[i, j]; m = (s.set == key).to_numpy()
            ax.scatter(*xy[real].T, s=4, color=GREY, lw=0, rasterized=True)
            ax.scatter(*xy[m].T, s=4, color=BLUE, lw=0, alpha=0.8, rasterized=True)
            clean(ax); ax.set_xlabel("FD " + de(f[key]), fontsize=7, color=INK, labelpad=2)
            if i == 0:
                ax.set_title(lab, fontsize=7, color=INK, pad=3)
            if j == 0:
                ax.set_ylabel(ARTEN[a], fontsize=7.5, color=INK)
    h = [plt.Line2D([], [], marker="o", ls="", ms=4, color=GREY, label="echte Rufe"),
         plt.Line2D([], [], marker="o", ls="", ms=4, color=BLUE, label="erzeugte Rufe")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0), labelcolor=MUTED)
    fig.subplots_adjust(wspace=0.06, hspace=0.16); save(fig, "embedding_tsne_generatoren_de")


def fig_3d(d: pd.DataFrame):
    P = per_art(d, 3)
    fig = plt.figure(figsize=(16 / 2.54, 11.5 / 2.54))
    for i, a in enumerate(DETAIL):
        s, xyz, f = P[a]; real = (s.set == "echt").to_numpy()
        for j, (key, lab, _) in enumerate(SETS[1:]):
            ax = fig.add_subplot(len(DETAIL), 4, i * 4 + j + 1, projection="3d"); m = (s.set == key).to_numpy()
            ax.scatter(*xyz[real].T, s=3, color=GREY, lw=0, depthshade=False, rasterized=True)
            ax.scatter(*xyz[m].T, s=3, color=BLUE, lw=0, alpha=0.8, depthshade=False, rasterized=True)
            ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([]); ax.tick_params(length=0)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_pane_color("white"); axis._axinfo["grid"].update(color="#E3E8E6", linewidth=0.4)
            ax.view_init(22, -60)
            ax.text2D(0.03, 0.95, "FD " + de(f[key]), transform=ax.transAxes, va="top", fontsize=7, color=INK)
            if i == 0:
                ax.set_title(lab, fontsize=7, color=INK, pad=0)
            if j == 0:
                ax.text2D(-0.08, 0.5, ARTEN[a], transform=ax.transAxes, rotation=90, va="center", fontsize=7.5, color=INK)
    h = [plt.Line2D([], [], marker="o", ls="", ms=4, color=GREY, label="echte Rufe"),
         plt.Line2D([], [], marker="o", ls="", ms=4, color=BLUE, label="erzeugte Rufe")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.02), labelcolor=MUTED)
    fig.subplots_adjust(wspace=0.0, hspace=0.0); save(fig, "embedding_tsne_3d_de")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arimo", "Arial", "DejaVu Sans"], "font.size": 8,
                         "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42})
    d = load()
    fig_arten(d); fig_generatoren(d); fig_3d(d)
