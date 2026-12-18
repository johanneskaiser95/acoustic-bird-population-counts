#!/usr/bin/env python3
"""Thesis figures for custom_1 (WP-605), from result files only -- nothing is recomputed that
could change a number. Written after the hadada freeze and its one eval run, so
`freeze.py --species hadada --check` lists this file as not frozen; it imports nothing
that count.py uses and cannot change a prediction.

    ./figures.py    -> results/figures/{eer_bars,mae_vs_n,activity,real_calls_tsne}.pdf

A4 text width 16 cm, 9 pt text (LaTeX 11 pt body, figures scaled 1:1). UMAP is not
installed; the real-call map is t-SNE (WP-311).
"""
from __future__ import annotations
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

OUT = C.RESULTS / "figures"
H = C.RESULTS / "hadada"
W = 16 / 2.54
LABEL = "explorativ (Tor 1 grenzwertig)"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
COL = {"agglomerative": "#1b6ca8", "set_counter": "#d1495b", "hdbscan": "#8f8f8f", "eigengap": "#c9a227",
       "activity": "#2e8b57"}


def eer_bars():
    """WP-301/302/304/307/802: val EER (voice) next to ctrl EER (no bird) per encoder; gate lines."""
    ref = pd.read_csv(C.RESULTS / "eer_reference.csv")
    ctl = pd.read_csv(C.RESULTS / "eer_control.csv")
    ctl = ctl[(ctl.condition == "channel") & (ctl.segment == "snippet_len")]
    tr = pd.read_csv(C.RESULTS / "eer_trained.csv")
    tr = tr[tr.eval_trim_s.isna()]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True)
    for ax, sp in zip(axes, ("hadada", "flamingo")):
        rows = [(n.split("_", 1)[1], ref[(ref.species == sp) & (ref.encoder == n)].eer.iloc[0],
                 ctl[(ctl.species == sp) & (ctl.encoder == n)].eer.iloc[0], 0, 0)
                for n in ("A_random", "B_mfcc", "C_perch", "D_descriptors")]
        runs = {"hadada": [("trained", "merge_seed"), ("no descr.", "nodesc_seed"),
                           ("single pool", "regime_encoder/single_seed")],
                "flamingo": [("trained", "seed"), ("trained merge", "merge_seed")]}[sp]
        for name, pre in runs:
            r = tr[tr.run.str.fullmatch(rf"results/{sp}/{pre}[012]")]
            if len(r):
                rows.append((name, r.val_eer.mean(), r.ctrl_eer.mean(), r.val_eer.std(), r.ctrl_eer.std()))
        x = np.arange(len(rows))
        ax.bar(x - 0.2, [r[1] for r in rows], 0.4, yerr=[r[3] for r in rows], color="#1b6ca8", label="val EER (calls)")
        ax.bar(x + 0.2, [r[2] for r in rows], 0.4, yerr=[r[4] for r in rows], color="#bbbbbb", label="ctrl EER (no bird)")
        ax.axhline(0.30, color="#1b6ca8", ls="--", lw=0.8); ax.axhline(0.40, color="#666666", ls=":", lw=0.8)
        ax.set_xticks(x, [r[0] for r in rows], rotation=35, ha="right"); ax.set_ylim(0.2, 0.52)
        ax.set_title(sp)
    axes[0].set_ylabel("EER"); axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle("Gate 1: val EER ≤ 0.30 (dashed), ctrl EER ≥ 0.40 (dotted); mean ± SD over 3 seeds", y=1.02)
    fig.savefig(OUT / "eer_bars.pdf"); plt.close(fig)


def mae_vs_n():
    """WP-402/403: MAE per N on the clean and WP-203-impure test sets, N* tail marked; activity estimator as contrast."""
    g = pd.concat([pd.read_csv(H / "cluster_vs_N.csv"), pd.read_csv(H / "counter_vs_N.csv")])
    est = pd.read_csv(H / "estimates.csv")
    v = est[(est.cond == "val__none0__none") & (est.method == "agglomerative")]
    k = float(np.median(v.n_calls / v.n_true))
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.8), sharey=True)
    for ax, contam in zip(axes, ("none", "wp203")):
        d = g[(g.split == "test") & (g.contam == contam)]
        for m in ("agglomerative", "set_counter", "hdbscan", "eigengap"):
            x = d[d.method == m].sort_values("n_true")
            ax.plot(x.n_true, x.mae, marker="o", ms=3, lw=1.2, color=COL[m], label=m)
            t = x.n_star_tail.iloc[0]
            if t == t:
                ax.plot(t, x[x.n_true == t].mae.iloc[0], marker="v", ms=7, color=COL[m], mfc="none")
        a = est[(est.cond == f"test__none0__{contam}") & (est.method == "agglomerative")]
        a = a.assign(e=(a.n_calls / k - a.n_true).abs()).groupby("n_true").e.mean()
        ax.plot(a.index, a.values, ls="--", lw=1.2, color=COL["activity"], label=f"activity (calls / {k:g})")
        ax.set_xlabel("N (heard individuals)")
        ax.set_title("clean windows" if contam == "none" else "impure windows (WP-203 rate)")
    axes[0].set_ylabel("MAE"); axes[0].set_ylim(0, 20); axes[1].legend(frameon=False, loc="upper left")
    fig.suptitle(f"Hadada synthetic test sets, 20 per N; ▽ = N* tail · {LABEL}", y=1.02)
    fig.savefig(OUT / "mae_vs_n.pdf"); plt.close(fig)


def activity():
    """WP-404: fixed N = 5, estimate vs calls in the set."""
    est = pd.read_csv(H / "estimates.csv")
    a = est[est.split == "activity"]
    rho = pd.read_csv(H / "activity_invariance.csv").set_index("method").rho
    k = float(pd.read_csv(H / "activity_invariance.csv").k.iloc[0])
    fig, ax = plt.subplots(figsize=(W * 0.6, 2.8))
    jit = np.random.default_rng(0).uniform(-0.3, 0.3, a.set_id.nunique())
    for m in ("agglomerative", "set_counter"):
        x = a[a.method == m]
        ax.scatter(x.n_calls + jit, x.estimate, s=9, color=COL[m], label=f"{m} (ρ {rho[m]:+.2f})")
    x = a[a.method == "agglomerative"]
    ax.scatter(x.n_calls + jit, x.n_calls / k, s=9, color=COL["activity"], marker="x", lw=0.8,
               label=f"activity (ρ {rho['activity (calls/k)']:+.2f})")
    ax.axhline(5, color="k", lw=0.7)
    ax.set_xlabel("calls in the set"); ax.set_ylabel("estimate (true N = 5)"); ax.legend(frameon=False, fontsize=7)
    ax.set_title(LABEL)
    fig.savefig(OUT / "activity.pdf"); plt.close(fig)


def real_calls():
    """WP-311: t-SNE of the real isolated ibis calls, colour = day, marker = aviary."""
    from sklearn.manifold import TSNE
    avs = list(C.SPECIES["hadada"]["dev"])
    z = {a: np.load(H / f"real_emb_{a}.npz") for a in avs}
    e = np.concatenate([z[a]["emb"] for a in avs])
    day = np.concatenate([z[a]["day"] for a in avs])
    av = np.concatenate([[a] * len(z[a]["emb"]) for a in avs])
    xy = TSNE(2, metric="cosine", perplexity=15, init="pca", random_state=0).fit_transform(e)
    sil = pd.read_csv(H / "embedding_silhouette.csv").set_index("aviary").silhouette
    fig, ax = plt.subplots(figsize=(W * 0.6, 3.0))
    cols = dict(zip(sorted(set(day)), ("#1b6ca8", "#d1495b", "#2e8b57")))
    for a, mk in zip(avs, ("o", "^")):
        for d, c in cols.items():
            s = (av == a) & (day == d)
            ax.scatter(xy[s, 0], xy[s, 1], s=10, marker=mk, color=c, alpha=0.8,
                       label=f"{a.replace('_aviary_', ' ')} {d}")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"silhouette by day: dev 2 {sil['dev_aviary_2']:+.3f}, dev 4 {sil['dev_aviary_4']:+.3f}")
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower left", bbox_to_anchor=(0, -0.32))
    fig.savefig(OUT / "real_calls_tsne.pdf"); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (eer_bars, mae_vs_n, activity, real_calls):
        f()
        print(f.__name__, "ok")


if __name__ == "__main__":
    main()
