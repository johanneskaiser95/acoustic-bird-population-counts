#!/usr/bin/env python3
"""Real aviary clips -> Einzel (at most one target voice) or Chor (several overlapping) (WP-805),
and how the Chor share moves with N and with activity (WP-806).

Rule (WP-805): a target clip is Chor if its CRNN call count >= theta_c or it holds >= theta_e
crowded core-band events (count.SEG segmenter, another event within +-0.1 s, flock.crowding).
Thresholds from a fixed grid, picked by balanced accuracy on the WP-201 labels -- synthetic
clips (XC calls mixed into real target-free aviary clips), not hand labels; truth = the clip
holds two overlapping target calls (label class `overlap` with n_target >= 2). Quelea has no
labels: theta_c 2 (WP default), no event criterion (at chance on both label sets).
Target clip = CRNN count >= 0.5 or ARIA confidence of the target (or an alias) >= 0.3; other
clips are Einzel by definition. CRNN count = median of the three new_approach seeds.

Classifying eval clips is data preparation (the per-clip counts exist already); nothing here
estimates a population, and eval shares are never set against eval N.

    ./regime.py labels    -> results/regime_labels.csv, results/regime_threshold.csv
    ./regime.py clips     -> results/regime/<aviary>.csv
    ./regime.py shares    -> results/regime_shares.csv, results/regime_shares_rho.csv, results/regime_shares.png
"""
from __future__ import annotations
import importlib.util, re, sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf

HERE = Path(__file__).resolve().parent
APPR = HERE.parents[1]
RES = HERE / "results"
sys.path.insert(0, str(APPR / "archived/custom_1"))
import config as C, count  # noqa: E402  (custom_1, unchanged)
from flock import crowding  # noqa: E402

CRNN_NAME = {"flamingo": "flamingo", "hadada": "ibis", "quelea": "quelea"}
DEV_N = {sp: C.SPECIES[sp]["dev"] for sp in C.SPECIES}
EVAL = count.EVAL
LABEL_SETS = {"flamingo": ("flamingo", "flamingo_hard"), "hadada": ("hadada", "hadada_hard")}
THETA_C, THETA_E = (1.5, 2.0, 2.5, 3.0), (2, None)                 # fixed before any label was scored
DEFAULT = dict(theta_c=2.0, theta_e=None)            # quelea: WP theta_c; events are at chance on both label sets
TARGET_CRNN, TARGET_ARIA = 0.5, 0.3


def _nets(sp: str):
    import torch
    spec = importlib.util.spec_from_file_location("na_crnn", APPR / "new_approach/crnn.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    nets = []
    for s in range(3):
        n = m.CRNN().eval()
        n.load_state_dict(torch.load(APPR / f"new_approach/models/{CRNN_NAME[sp]}_seed{s}/best.pt", map_location="cpu"))
        nets.append(n)
    return nets


def chor(crnn, crowded, theta_c: float, theta_e: int | None):
    c = np.asarray(crnn) >= theta_c
    return c | (np.asarray(crowded) >= theta_e) if theta_e is not None else c


def balanced_accuracy(pred, truth) -> float:
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    return 0.5 * (pred[truth].mean() + (~pred[~truth]).mean())


def labels() -> pd.DataFrame:
    """CRNN + events on the WP-201 label clips, then the threshold grid."""
    import torch
    import labels as L
    torch.set_num_threads(8)
    rows = []
    for sp, sets in LABEL_SETS.items():
        nets = _nets(sp)
        for name in sets:
            lab = L.load(name)
            ov = set(lab[(lab.cls == "overlap") & (lab.n_target >= 2)]["clip"])
            tsrc = lambda s: {x for x in s.split("+") if ":" not in x}          # non-targets carry "<genus>:<XC>"
            voices = lab[lab.n_target > 0].groupby("clip").src.apply(lambda s: len(set().union(*map(tsrc, s))))
            for clip in L.clips(name):
                x, _ = sf.read(L.audio(name, clip), dtype="float32")
                with torch.no_grad():
                    c = float(np.median([n(torch.from_numpy(x)[None]).item() for n in nets]))
                ne, ncr, _, _ = crowding(x, sp)
                rows.append(dict(species=sp, set=name, clip=clip, crnn_count=round(c, 3), n_events=ne, n_crowded=ncr,
                                 truth_overlap=clip in ov, voices=int(voices.get(clip, 0)),
                                 n_target_calls=int(lab[lab["clip"] == clip].n_target.sum())))
    d = pd.DataFrame(rows)
    d.to_csv(RES / "regime_labels.csv", index=False)
    grid = []
    for sp, g in d.groupby("species"):
        for tc in THETA_C:
            for te in THETA_E:
                p = chor(g.crnn_count, g.n_crowded, tc, te)
                grid.append(dict(species=sp, theta_c=tc, theta_e=te if te else np.nan,
                                 bal_acc=round(balanced_accuracy(p, g.truth_overlap), 4),
                                 tpr=round(p[g.truth_overlap.values].mean(), 3), fpr=round(p[~g.truth_overlap.values].mean(), 3),
                                 bal_acc_voices=round(balanced_accuracy(p, g.voices >= 2), 4),
                                 **{f"bal_acc_{s}": round(balanced_accuracy(p[(g.set == s).values], g.truth_overlap[g.set == s]), 4)
                                    for s in LABEL_SETS[sp]}))
        for f, thr in (("crnn_count", 2.0), ("n_crowded", 2), ("n_events", 2)):              # single features, for the report
            p = g[f] >= thr
            grid.append(dict(species=sp, feature=f"{f}>={thr}", bal_acc=round(balanced_accuracy(p, g.truth_overlap), 4),
                             tpr=round(p[g.truth_overlap].mean(), 3), fpr=round(p[~g.truth_overlap].mean(), 3),
                             bal_acc_voices=round(balanced_accuracy(p, g.voices >= 2), 4)))
    t = pd.DataFrame(grid)
    rule = t[t.feature.isna()].assign(te0=lambda x: x.theta_e.notna(), dc=lambda x: (x.theta_c - 2).abs())
    best = rule.sort_values(["species", "bal_acc", "te0", "dc"], ascending=[True, False, True, True]).groupby("species").head(1)
    t["chosen"] = t.index.isin(best.index)
    t.to_csv(RES / "regime_threshold.csv", index=False)
    return t


def thresholds() -> dict:
    t = pd.read_csv(RES / "regime_threshold.csv")
    t = t[t.chosen].set_index("species")
    out = {sp: dict(theta_c=float(r.theta_c), theta_e=None if pd.isna(r.theta_e) else int(r.theta_e)) for sp, r in t.iterrows()}
    out.setdefault("quelea", DEFAULT)
    return out


def _clip_events(job) -> tuple:
    path, species = job
    x = count.read_clip(path)
    if x is None:
        return (Path(path).name,) + (-1, -1) * len(species)
    return (Path(path).name,) + tuple(v for sp in species for v in crowding(x, sp)[:2])


def aviaries() -> dict:
    """aviary -> species whose target lives there (dev truth + EVAL hosts)."""
    out = {}
    for sp in C.SPECIES:
        for av in [*DEV_N[sp], *EVAL[sp]]:
            out.setdefault(av, []).append(sp)
    return out


def clips(workers: int = 12) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    th, summary = thresholds(), []
    (RES / "regime").mkdir(parents=True, exist_ok=True)
    for av, species in sorted(aviaries().items()):
        paths = {p.name: p for p in (C.CORPUS / av).glob("chunk_*/*.wav")}
        det = count.detections(av)
        parts = []
        for sp in species:
            cr = pd.concat([pd.read_csv(APPR / f"new_approach/models/{CRNN_NAME[sp]}_seed{s}/clips_{av}.csv").set_index("file")["count"]
                            for s in range(3)], axis=1).median(1)
            a = C.SPECIES[sp]
            conf = det[det.Species.isin([a["aria"], *a.get("aria_like", ())])].groupby("File").Confidence.max()
            d = pd.DataFrame(dict(clip=sorted(paths), species=sp))
            d["crnn_count"] = d["clip"].map(cr).round(3)
            d["aria_conf"] = d["clip"].map(conf).fillna(0.0)
            d["target"] = (d.crnn_count >= TARGET_CRNN) | (d.aria_conf >= TARGET_ARIA)
            parts.append(d)
        need = sorted(set().union(*[set(p["clip"][p.target]) for p in parts]))
        with ProcessPoolExecutor(workers) as ex:
            ev = list(ex.map(_clip_events, [(str(paths[f]), species) for f in need], chunksize=64))
        ev = pd.DataFrame(ev, columns=["clip"] + [f"{c}_{sp}" for sp in species for c in ("n_events", "n_crowded")]).set_index("clip")
        out = []
        for d in parts:
            sp = d.species.iloc[0]
            d["n_events"] = d["clip"].map(ev[f"n_events_{sp}"]).where(d.target)
            d["n_crowded"] = d["clip"].map(ev[f"n_crowded_{sp}"]).where(d.target)
            d["unreadable"] = d.n_events < 0 if len(ev) else False
            d["regime"] = np.where(d.target & ~d.unreadable & chor(d.crnn_count.fillna(0), d.n_crowded.fillna(0), **th[sp]),
                                   "chor", "einzel")
            d["day"] = d["clip"].str.extract(r"rec_(d\d+)_")[0]
            out.append(d)
            summary.append(dict(aviary=av, species=sp, clips=len(d), no_crnn=int(d.crnn_count.isna().sum()),
                                target=int(d.target.sum()), chor=int((d.regime == "chor").sum()),
                                chor_share_of_target=round((d.regime == "chor").sum() / max(1, d.target.sum()), 4), **th[sp]))
            print(summary[-1], flush=True)
        pd.concat(out)[["clip", "species", "day", "regime", "target", "crnn_count", "n_events", "n_crowded", "aria_conf"]] \
            .to_csv(RES / "regime" / f"{av}.csv", index=False)
    t = pd.DataFrame(summary)
    t.to_csv(RES / "regime_summary.csv", index=False)
    return t


def shares() -> tuple[pd.DataFrame, pd.DataFrame]:
    """WP-806: Chor share of target clips per aviary x day against N (dev only) and activity
    (target clips per recorded hour). Within-aviary rho (days centred per aviary) is the confound
    test: N is constant inside an aviary, so any day-to-day link there is activity."""
    from scipy.stats import spearmanr
    rows = []
    for f in sorted((RES / "regime").glob("*.csv")):
        d = pd.read_csv(f)
        for (sp, day), g in d.groupby(["species", "day"]):
            t = g[g.target]
            av = f.stem
            rows.append(dict(species=sp, aviary=av, split=av.split("_")[0], day=day, N=DEV_N[sp].get(av, np.nan),
                             clips=len(g), target=len(t), chor=int((t.regime == "chor").sum()),
                             chor_share=round((t.regime == "chor").mean(), 4) if len(t) else np.nan,
                             activity_per_h=round(len(t) / (len(g) * 2.75 / 3600), 1),
                             crnn_mean=round(g.crnn_count.mean(), 4)))
    s = pd.DataFrame(rows)
    s.to_csv(RES / "regime_shares.csv", index=False)
    rho = []
    dev = s[(s.split == "dev") & (s.target >= 20)]                                         # days with too few target clips drop out
    for sp, g in dev.groupby("species"):
        c = g.groupby("aviary")[["chor_share", "activity_per_h"]].transform(lambda v: v - v.mean())
        r = dict(species=sp, aviaries=g.aviary.nunique(), days=len(g),
                 rho_N=spearmanr(g.chor_share, g.N).statistic, rho_activity=spearmanr(g.chor_share, g.activity_per_h).statistic,
                 rho_activity_within=spearmanr(c.chor_share, c.activity_per_h).statistic,
                 rho_N_activity=spearmanr(g.activity_per_h, g.N).statistic)
        a = g.groupby("aviary").agg(N=("N", "first"), share=("chor_share", "mean"), act=("activity_per_h", "mean"))
        r.update(rho_N_aviary=spearmanr(a.share, a.N).statistic, rho_activity_aviary=spearmanr(a.share, a.act).statistic)
        rho.append(r)
    rho = pd.DataFrame(rho).round(3)
    rho.to_csv(RES / "regime_shares_rho.csv", index=False)
    _plot(dev)
    return s, rho


def _plot(dev: pd.DataFrame):
    """Dev days only: activity vs Chor share, one panel per species, colour = N (<= 3 levels), marker = aviary."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors, marks = ["#2a78d6", "#eb6834", "#1baf7a"], ["o", "s"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for a_, (sp, g) in zip(ax, dev.groupby("species")):
        ns = sorted(g.N.unique())
        seen = {}
        for av, h in g.groupby("aviary"):
            n = h.N.iloc[0]
            k = seen.setdefault(n, 0); seen[n] += 1
            a_.scatter(h.activity_per_h, h.chor_share, s=36, color=colors[ns.index(n)], marker=marks[k],
                       edgecolor="white", linewidth=1, label=f"{av.replace('dev_aviary_', 'dev_')} · N {int(n)}", zorder=3)
        a_.set_title(sp, loc="left", fontsize=11)
        a_.set_xlabel("Ziel-Clips pro Stunde")
        a_.grid(alpha=0.25, linewidth=0.6); a_.spines[["top", "right"]].set_visible(False)
        a_.legend(frameon=False, fontsize=8)
    ax[0].set_ylabel("Chor-Anteil der Ziel-Clips")
    fig.suptitle("Chor-Anteil je dev-Tag gegen Aktivität", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(RES / "regime_shares.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    steps = {"labels": labels, "clips": clips, "shares": shares}
    if cmd not in steps:
        sys.exit(__doc__)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 100):
        print(steps[cmd]())
