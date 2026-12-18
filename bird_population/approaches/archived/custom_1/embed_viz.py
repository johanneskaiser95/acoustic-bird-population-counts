#!/usr/bin/env python3
"""WP-311: do the real isolated ibis calls of dev_aviary_2 (6 birds) / _4 (4) form a few groups, or
do they group by day? A day is one recording session; if calls separate by day, the encoder reads
the channel (microphone, weather, room state), not the voice -- the warning WP-302 measured on XC.

UMAP is not installed in the shared venv; t-SNE (cosine) and PCA stand in.

    ./embed_viz.py [--run DIR]    reads DIR/real_emb_<aviary>.npz (count.py) -> DIR/tsne_dev.pdf, embedding_silhouette.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import config as C

LABEL = "explorativ (Tor 1 grenzwertig)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(C.RESULTS / "hadada"))
    a = ap.parse_args()
    run = Path(a.run)
    avs = list(C.SPECIES["hadada"]["dev"])
    z = {av: np.load(run / f"real_emb_{av}.npz") for av in avs}
    e = np.concatenate([z[av]["emb"] for av in avs])
    day = np.concatenate([z[av]["day"] for av in avs])
    av = np.concatenate([[v] * len(z[v]["emb"]) for v in avs])
    rows = []
    for v in avs:
        s = av == v
        rows.append(dict(aviary=v, labels="day", n=int(s.sum()), n_days=len(set(day[s])),
                         silhouette=silhouette_score(e[s], day[s], metric="cosine")))
    rows.append(dict(aviary="both", labels="aviary", n=len(e), n_days=len(set(day)), silhouette=silhouette_score(e, av, metric="cosine")))
    rng = np.random.default_rng(311)                                                  # chance level: shuffled days
    for v in avs:
        s = av == v
        null = [silhouette_score(e[s], rng.permutation(day[s]), metric="cosine") for _ in range(200)]
        rows[avs.index(v)].update(null_p95=float(np.percentile(null, 95)))
    t = pd.DataFrame(rows).round(4).assign(label=LABEL)
    t.to_csv(run / "embedding_silhouette.csv", index=False)
    print(t)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ts = TSNE(2, metric="cosine", perplexity=15, init="pca", random_state=0).fit_transform(e)
    pc = PCA(2, random_state=0).fit_transform(e)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    days, marks = sorted(set(day)), {avs[0]: "o", avs[1]: "^"}
    cols = dict(zip(days, plt.cm.tab10.colors))
    for a_, (xy, name) in zip(ax, ((ts, "t-SNE (cosine, perplexity 15)"), (pc, "PCA"))):
        for v in avs:
            for d in days:
                s = (av == v) & (day == d)
                if s.any():
                    a_.scatter(xy[s, 0], xy[s, 1], s=14, marker=marks[v], color=cols[d], alpha=0.75,
                               label=f"{v.replace('_aviary_', ' ')} {d} ({s.sum()})")
        a_.set_title(name, fontsize=9); a_.set_xticks([]); a_.set_yticks([])
    ax[1].legend(fontsize=7, loc="best")
    sil = ", ".join(f"{r.aviary.replace('_aviary_', ' ')} {r.silhouette:+.3f}" for r in t[t.labels == "day"].itertuples())
    fig.suptitle(f"Reale isolierte Ibis-Rufe (Farbe = Tag, Form = Voliere) · Silhouette nach Tag: {sil} · {LABEL}", fontsize=9)
    fig.tight_layout(); fig.savefig(run / "tsne_dev.pdf"); fig.savefig(run / "tsne_dev.png", dpi=120)


if __name__ == "__main__":
    main()
