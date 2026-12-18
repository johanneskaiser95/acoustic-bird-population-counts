#!/usr/bin/env python3
"""Segmenter checks against the synthetic reference labels (labels.py, WP-202/203/205).

Hit = IoU(event, label) >= 0.3 with a label of any class, greedy one-to-one (WP-202 as written:
the segmenter is species-blind, the ARIA pre-filter decides the species). *_tgt: only labels
holding a target count, i.e. an event on another species is a miss too -- that precision is
set mostly by how many non-target calls the synthetic mix contains, so it is reported, not
used for the choice.

    $PY seg_eval.py grid      -> results/segmenter_grid.csv
    $PY seg_eval.py purity    -> results/isolation_purity.csv
    $PY seg_eval.py real      -> results/segmenter_real/<species>_<i>.png (visual check, dev clips only)
    $PY seg_eval.py domain    -> results/domain_gap.csv, domain_gap.pdf (dev clips only)
"""
from __future__ import annotations
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np, pandas as pd, soundfile as sf
import config as C
import labels as L
from count import events, isolated, seg_args

KS, GAPS, IOU = (1.5, 2.0, 2.5, 3.0, 4.0), (50, 100, 200), 0.3
SETS = ("flamingo", "hadada", "flamingo_hard", "hadada_hard")


def read(name: str, clip: str) -> np.ndarray:
    return sf.read(L.audio(name, clip), dtype="float32")[0]


def iou(a, b) -> float:
    i = min(a[1], b[1]) - max(a[0], b[0])
    return max(0.0, i) / (max(a[1], b[1]) - min(a[0], b[0]))


def match(ev: list, lab: pd.DataFrame) -> tuple[dict, dict]:
    """event index -> label row, greedy by IoU."""
    pairs = sorted(((iou(e, (r.t0, r.t1)), i, j) for i, e in enumerate(ev) for j, r in enumerate(lab.itertuples())),
                   reverse=True)
    e2l, l2e = {}, {}
    for v, i, j in pairs:
        if v < IOU:
            break
        if i not in e2l and j not in l2e:
            e2l[i], l2e[j] = j, i
    return e2l, l2e


def seg(x: np.ndarray, band, k: float, gap: float, win_s: float) -> list[tuple[float, float]]:
    return [(s / C.SR, t / C.SR) for s, t in events(x, band, k, gap) if 0.08 * C.SR <= t - s <= win_s * C.SR]


def _grid_clip(job):
    name, clip, lab = job
    sp = C.SPECIES[L.SETS[name][0]]
    x, rows = read(name, clip), []
    tgt = (lab.n_target > 0).to_numpy()
    for (bi, band), k, gap in product(enumerate(sp["bands"][:2]), KS, GAPS):
        ev = seg(x, band, k, gap, sp["win_s"])
        e2l, l2e = match(ev, lab)
        rows.append(dict(band=bi, k=k, gap_ms=gap, n_ev=len(ev), n_lab=len(lab), n_tgt=int(tgt.sum()),
                         tp=len(e2l), tp_tgt=sum(tgt[j] for j in e2l.values()), hit_tgt=sum(tgt[j] for j in l2e),
                         n_iso=int((lab.cls == "target").sum()), hit_iso=sum(lab.cls.iloc[j] == "target" for j in l2e)))
    return rows


def grid() -> pd.DataFrame:
    out = []
    for name in SETS:
        lab = L.load(name)
        jobs = [(name, c, g.reset_index(drop=True)) for c, g in lab.groupby("clip")]
        with ProcessPoolExecutor(16) as ex:
            rows = [r for rs in ex.map(_grid_clip, jobs, chunksize=8) for r in rs]
        t = pd.DataFrame(rows).groupby(["band", "k", "gap_ms"]).sum().reset_index()
        t.insert(0, "set", name)
        out.append(t)
    t = pd.concat(out)
    f1 = lambda p, r: 2 * p * r / (p + r).clip(lower=1e-9)
    t["precision"], t["recall"] = t.tp / t.n_ev.clip(lower=1), t.tp / t.n_lab
    t["f1"] = f1(t.precision, t.recall)
    t["precision_tgt"], t["recall_tgt"] = t.tp_tgt / t.n_ev.clip(lower=1), t.hit_tgt / t.n_tgt
    t["f1_tgt"] = f1(t.precision_tgt, t.recall_tgt)
    t["recall_isolated"] = t.hit_iso / t.n_iso
    t["band"] = [str(C.SPECIES[L.SETS[s][0]]["bands"][b]) for s, b in zip(t.set, t.band)]
    t = t.round(3)
    t.to_csv(C.RESULTS / "segmenter_grid.csv", index=False)
    return t


PAD, TOUCH = 0.1, 0.02                                                               # trim margin; overlap that counts


def windows(x: np.ndarray, species: str, variant: str) -> list[tuple[float, float, float, float]]:
    """(w0, w1, s, t) in seconds. full: isolated() as used; trim: same windows, content cut to the
    event +-PAD (zero-padded to win_s); trim_iso: isolation also judged on that cut span only."""
    sp, (band, k, gap, _) = C.SPECIES[species], seg_args(species)
    win = int(sp["win_s"] * C.SR)
    out = isolated(x, band, win, k, gap, PAD if variant == "trim_iso" else None)
    if variant == "trim":
        out = [(max(a, s - int(PAD * C.SR)), min(b, t + int(PAD * C.SR)), s, t) for a, b, s, t in out]
    return [tuple(v / C.SR for v in w) for w in out]


def _purity_clip(job):
    name, clip, lab = job
    x, rows = read(name, clip), []
    for variant in ("full", "trim", "trim_iso"):
        for w0, w1, s, t in windows(x, L.SETS[name][0], variant):
            inside = lab[(np.minimum(lab.t1, w1) - np.maximum(lab.t0, w0)) >= TOUCH]
            v = [iou((s, t), (r.t0, r.t1)) for r in lab.itertuples()]
            on = lab.cls.iloc[int(np.argmax(v))] if v and max(v) >= IOU else "none"
            rows.append(dict(set=name, variant=variant, clip=clip, on=on, n_labels=len(inside),
                             n_target=int((inside.cls == "target").sum()), n_overlap=int((inside.cls == "overlap").sum())))
    return rows


def purity() -> pd.DataFrame:
    """Per window: which label the event sits on (target / overlap / other / none = noise or an
    unlabelled background sound) and whether anything else lies in the window. pure_wp = the WP
    definition (exactly 1 target, 0 overlap anywhere in the window, event anywhere); pure = event on
    an isolated target label and no other label in the window."""
    rows, n_clips = [], {}
    for name in SETS:
        lab = L.load(name)
        n_clips[name] = lab["clip"].nunique()
        jobs = [(name, c, g.reset_index(drop=True)) for c, g in lab.groupby("clip")]
        with ProcessPoolExecutor(16) as ex:
            rows += [r for rs in ex.map(_purity_clip, jobs, chunksize=8) for r in rs]
    w = pd.DataFrame(rows)
    w["pure_wp"] = (w.n_target == 1) & (w.n_overlap == 0)
    w["pure"] = (w.on == "target") & (w.n_labels == 1)
    for c in ("target", "overlap", "other", "none"):
        w[f"on_{c}"] = w.on == c
    w["crowded"] = w.n_labels > 1
    g = w.groupby(["set", "variant"])
    t = g[["pure_wp", "pure", "on_target", "on_overlap", "on_other", "on_none"]].mean()
    t["crowded_given_on_target"] = w[w.on_target].groupby(["set", "variant"]).crowded.mean()
    t.insert(0, "windows", g.size())
    t = t.reset_index()
    t.insert(1, "species", t.set.str.replace("_hard", ""))
    t["windows_per_clip"] = t.windows / t.set.map(n_clips)
    t = t.round(3)
    t.to_csv(C.RESULTS / "isolation_purity.csv", index=False)
    return t


def overlay(items: list[tuple[str, np.ndarray, pd.DataFrame | None, dict]], png, fmax: int):
    """items: (title, x, labels or None, {name: events in s}); spectrogram with label bars above
    and one row of event bars per segmenter setting below."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram
    fig, axs = plt.subplots(len(items), 1, figsize=(11, 2.3 * len(items)), squeeze=False)
    col = {"target": "tab:green", "overlap": "tab:orange", "other": "tab:gray"}
    for ax, (title, x, lab, evs) in zip(axs[:, 0], items):
        f, t, S = spectrogram(x, C.SR, nperseg=1024, noverlap=1024 - 160)
        S = 10 * np.log10(S[f <= fmax] + 1e-12)
        ax.imshow(S, origin="lower", aspect="auto", extent=(t[0], t[-1], 0, fmax / 1000), cmap="magma",
                  vmin=np.percentile(S, 30), vmax=S.max())
        y = fmax / 1000
        if lab is not None:
            for r in lab.itertuples():
                ax.plot([r.t0, r.t1], [y * 0.97] * 2, color=col[r.cls], lw=5, solid_capstyle="butt")
        for i, (nm, ev) in enumerate(evs.items()):
            for s, e in ev:
                ax.plot([s, e], [y * (0.05 + 0.07 * i)] * 2, color=f"C{i}", lw=4, solid_capstyle="butt")
            ax.text(2.76, y * (0.05 + 0.07 * i), nm, fontsize=7, color=f"C{i}", va="center")
        ax.set_xlim(0, 2.75); ax.set_title(title, fontsize=8, loc="left"); ax.set_ylabel("kHz", fontsize=7)
        ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(png, dpi=80); plt.close(fig)


REAL = {"flamingo": {"dev_aviary_5": 30}, "hadada": {"dev_aviary_2": 15, "dev_aviary_4": 15}}


def real(per_png: int = 5) -> pd.DataFrame:
    """WP-201b: dev clips (ARIA conf >= 0.3, seed 0, spread over days) with the events of the chosen
    setting, the old one (core band, k 3, gap 50) and the isolated spans -- judged by eye."""
    from count import detections, read_clip, target_files
    out, rows = C.RESULTS / "segmenter_real", []
    out.mkdir(exist_ok=True)
    for species, avs in REAL.items():
        sp, (band, k, gap, pad) = C.SPECIES[species], seg_args(species)
        win, items = int(sp["win_s"] * C.SR), []
        for av, n in avs.items():
            det = target_files(av, sp, 0.3)
            det["day"] = det.File.str.extract(r"rec_(d\d+)_")[0]
            pick = det.groupby("day", group_keys=False).apply(lambda g: g.sample(min(len(g), n), random_state=0))
            pick = pick.sample(frac=1, random_state=0).groupby("day").head(-(-n // det.day.nunique())).head(n)
            paths = {p.name: p for p in (C.CORPUS / av).glob("chunk_*/*.wav")}
            for r in pick.itertuples():
                x = read_clip(paths[r.File])
                new = [(s / C.SR, t / C.SR) for s, t in events(x, band, k, gap) if 0.08 * C.SR <= t - s <= win]
                old = seg(x, sp["bands"][0], 3.0, 50, sp["win_s"])
                iso = [(a / C.SR, b / C.SR) for a, b, _, _ in isolated(x, band, win, k, gap, pad)]
                i = len(items)
                items.append((f"#{i} {av} {r.File} conf {r.Confidence:.2f}", x, None,
                              {"new": new, "isolated": iso, "old k3": old}))
                rows.append(dict(species=species, idx=i, aviary=av, file=r.File, conf=r.Confidence,
                                 events_new=len(new), isolated_new=len(iso), events_old=len(old)))
        for j in range(0, len(items), per_png):
            overlay(items[j:j + per_png], out / f"{species}_{j // per_png}.png", 4000 if species == "flamingo" else 8000)
    t = pd.DataFrame(rows)
    t.to_csv(out / "clips.csv", index=False)
    return t


DESC = ["peak_mean", "peak_std", "centroid", "bandwidth", "centroid_std", "fm_slope", "duration", "log_frames"]
_FE = {}


def descriptors(wav: np.ndarray, species: str) -> np.ndarray:
    import torch
    from model import BandFrontend
    torch.set_num_threads(1)
    if species not in _FE:
        _FE[species] = BandFrontend(C.SPECIES[species]["bands"])
    fe = _FE[species]
    with torch.no_grad():
        return fe.descriptors(fe.spec(torch.from_numpy(np.asarray(wav, np.float32)))).numpy()


def _real_desc(job) -> np.ndarray:
    from count import cut, read_clip
    path, species = job
    sp, (band, k, gap, pad) = C.SPECIES[species], seg_args(species)
    win, x = int(sp["win_s"] * C.SR), read_clip(path)
    w = [] if x is None else [cut(x, a, b, win) for a, b, _, _ in isolated(x, band, win, k, gap, pad)]
    return descriptors(np.stack(w), species) if w else np.zeros((0, len(DESC)), np.float32)


def _snip_desc(job) -> np.ndarray:
    from synth import Pool, apply_channel, fit, load, random_channel, trim
    species, paths, seed, variant = job
    rng, n = np.random.default_rng(seed), int(C.SPECIES[species]["win_s"] * C.SR)
    pool = Pool.build(species) if variant != "raw" else None
    w = [fit(load(p), n, rng) for p in paths]
    if variant != "raw":                                                             # = encoder_batch
        pad = seg_args(species)[3] if variant == "train_trim" else None
        w = [trim(apply_channel(x, random_channel(rng), pool.background(n, rng), rng), x, pad) for x in w]
    return descriptors(np.stack(w), species)


def domain(n_snip: int = 2000, min_conf: float = 0.3, max_real: int = 20000) -> pd.DataFrame:
    """WP-205: descriptors of pool snippets as the encoder sees them in training (fit + channel +
    background, = encoder_batch; train_trim = the same with synth.trim at count.SEG pad_s; raw = fit
    only) against the isolated real dev calls (count.SEG)."""
    from scipy.stats import ks_2samp
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from count import target_files
    from synth import Pool
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, D = [], {}
    for species in ("flamingo", "hadada"):
        sp, rng = C.SPECIES[species], np.random.default_rng(0)
        jobs = []
        for av in sp["dev"]:
            paths = {p.name: p for p in (C.CORPUS / av).glob("chunk_*/*.wav")}
            jobs += [(paths[f], species) for f in target_files(av, sp, min_conf).File if f in paths]
        with ProcessPoolExecutor(16) as ex:
            real = np.concatenate(list(ex.map(_real_desc, jobs, chunksize=32)))
        real = real[rng.permutation(len(real))[:max_real]]
        snips = [p for v in Pool.build(species).calls.values() for p in v]
        snips = [snips[i] for i in rng.choice(len(snips), min(n_snip, len(snips)), replace=False)]
        chunks = [snips[i:i + 100] for i in range(0, len(snips), 100)]
        D[species] = {"real": real}
        for variant in ("train_input", "train_trim", "raw"):
            with ProcessPoolExecutor(16) as ex:
                syn = np.concatenate(list(ex.map(_snip_desc, [(species, c, i, variant) for i, c in enumerate(chunks)])))
            D[species][variant] = syn
            X, y = np.concatenate([syn, real]), np.r_[np.zeros(len(syn)), np.ones(len(real))]
            lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
            auc = roc_auc_score(y, cross_val_predict(lr(), X, y, cv=5, method="predict_proba")[:, 1])
            rows.append(dict(species=species, variant=variant, descriptor="all (logreg, 5-fold)", n_snippets=len(syn),
                             n_real=len(real), auc=auc))
            for j, d in enumerate(DESC):
                a = roc_auc_score(y, X[:, j])
                rows.append(dict(species=species, variant=variant, descriptor=d, n_snippets=len(syn), n_real=len(real),
                                 auc=max(a, 1 - a), ks=ks_2samp(syn[:, j], real[:, j]).statistic,
                                 median_snippet=np.median(syn[:, j]), median_real=np.median(real[:, j])))
    t = pd.DataFrame(rows).round(4)
    t.to_csv(C.RESULTS / "domain_gap.csv", index=False)
    fig, axs = plt.subplots(2, len(DESC), figsize=(2.4 * len(DESC), 5))
    for r, species in enumerate(D):
        for j, d in enumerate(DESC):
            ax = axs[r, j]
            v = np.concatenate([D[species][k][:, j] for k in D[species]])
            bins = np.linspace(*np.percentile(v, [1, 99]), 40)
            for k, c in (("train_input", "tab:blue"), ("train_trim", "tab:green"), ("raw", "tab:gray"), ("real", "tab:red")):
                ax.hist(D[species][k][:, j], bins, density=True, histtype="step", color=c, label=k)
            ax.set_title(f"{species} {d}", fontsize=8); ax.tick_params(labelsize=6); ax.set_yticks([])
    axs[0, 0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(C.RESULTS / "domain_gap.pdf"); fig.savefig(C.RESULTS / "domain_gap.png", dpi=70)
    plt.close(fig)
    return t


if __name__ == "__main__":
    steps = {"grid": grid, "purity": purity, "real": real, "domain": domain}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit(__doc__)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        print(steps[sys.argv[1]]())
