#!/usr/bin/env python3
"""One code path for the features of synthetic v3 and real dev aviaries (WP-C7-02).

The shape only transfers if the feature arises the same way on both sides. Same
statistic, same seed median, same day handling; per-clip counts come from the
per-clip CSVs either way. What cannot be the same: the counters. The synthetic
CRNNs (n_max 100, trained on Xeno-Canto mixtures) are different checkpoints from
the real ones (flamingo/quelea n_max 50, ibis 10). Whether one gain maps one onto
the other is what compare() measures. Baseline features come from the baseline's
own feature_builder on both sides (stage-2 CSVs). Eval aviaries are never read.

    ./features.py      -> results/features_synth_real.csv, results/features_overlap.csv
"""
from __future__ import annotations
import re
from functools import lru_cache
from pathlib import Path

import numpy as np, pandas as pd

from curves import SEEDS, SPECIES

HERE = Path(__file__).resolve().parent
APPR = HERE.parents[1]
ROOT = APPR.parent
RES = HERE / "results"
REAL_CLIPS = APPR / "new_approach/models"                          # <key>_seed<k>/clips_<aviary>.csv
REAL_BASE = APPR / "baseline/features/stage2_features_aria.csv"   # dev aviaries only
REAL_DET = APPR / "baseline/detections"
SYN_SPLITS = ("dev", "eval", "test")
syn = lambda split: ROOT / f"data/synthetic_{split}"
PAT = re.compile(r"rec_(d\d+)_")

CLIP = {"p99": lambda d: float(np.percentile(d, 99)), "p90": lambda d: float(np.percentile(d, 90)),
        "top1pct": lambda d: float(np.sort(d)[-max(1, len(d) // 100):].mean()), "mean": lambda d: float(np.mean(d))}
FEATURES = {"p99_aviary": ("p99", "aviary"), "p90_aviary": ("p90", "aviary"), "top1pct_daymean": ("top1pct", "day"),
            "p90_daymean": ("p90", "day"), "mean_aviary": ("mean", "aviary"),
            "fcwr": "flock_corrected_cwr", "cwr": "confidence_weighted_rate", "bout_rate": "bout_rate_per_hour"}
DIAG = ["p99_aviary", "p90_aviary", "mean_aviary"]           # reported for every species, never a candidate


def _days(csv: Path) -> dict[str, np.ndarray]:
    d = pd.read_csv(csv)
    d["day"] = d.file.str.extract(PAT)[0]
    return {k: g["count"].to_numpy(float) for k, g in d.groupby("day")}


class Aviary:
    """Per-seed, per-day clip counts plus the stage-2 baseline row of one aviary."""

    def __init__(self, name, N, source, split, species, clip_dirs, base: dict, det: Path | None, aria: str):
        self.name, self.N, self.source, self.split, self.species = name, int(N), source, split, species
        self.seeds = [_days(d / f"clips_{name}.csv") for d in clip_dirs if (d / f"clips_{name}.csv").exists()]
        self.days = sorted(self.seeds[0]) if self.seeds else []
        self.base, self._det, self._aria = base, det, aria

    def value(self, feat: str, days=None) -> float:
        """Feature on a multiset of days (bootstrap) or all days; seed median as in the reference."""
        days = self.days if days is None else list(days)
        spec = FEATURES[feat]
        if isinstance(spec, str):
            v = self.base.get(spec, np.nan)
            if days == self.days or not np.isfinite(v):
                return float(v)
            if spec != "confidence_weighted_rate":
                return np.nan                                    # only CWR has a per-day decomposition
            sc, nf = self.det_days()                             # CWR on resampled days, anchored to stage 2
            return float(v * (sum(sc[d] for d in days) / sum(nf[d] for d in days)) / (sum(sc.values()) / sum(nf.values())))
        stat, agg = spec
        per = []
        for s in self.seeds:
            if agg == "aviary":
                per.append(CLIP[stat](np.concatenate([s[d] for d in days])))
            else:
                per.append(float(np.mean([CLIP[stat](s[d]) for d in days])))
        return float(np.median(per))

    @lru_cache(maxsize=None)
    def det_days(self):
        """Per day: summed confidence of the target's ARIA detections and number of files."""
        d = pd.read_csv(self._det, usecols=["File", "Species", "Confidence"])
        d["day"] = d.File.str.extract(PAT)[0]
        t = d[d.Species.str.lower() == self._aria]
        sc = t.groupby("day").Confidence.sum().to_dict()
        nf = d.groupby("day").File.nunique().to_dict()
        return {k: sc.get(k, 0.0) for k in nf}, nf


ARIA = {"flamingo": "greater flamingo", "hadada": "hadada ibis", "house_sparrow": "house sparrow",
        "Greater flamingo": "greater flamingo", "Hadada ibis": "hadada ibis", "Red-billed quelea": "red-billed quelea"}


@lru_cache(maxsize=None)
def synthetic(donor: str, split: str) -> tuple[Aviary, ...]:
    root = syn(split)
    gt = pd.read_csv(root / "aviaries_v3/ground_truth.csv")
    f = root / "baseline_v3/features.csv"
    base = pd.read_csv(f).set_index("aviary") if f.exists() else pd.DataFrame()
    dirs = [root / f"crnn_v3/{donor}_seed{k}" for k in SEEDS]
    out = []
    for r in gt[gt.aviary_id.str.startswith(donor + "_N")].itertuples():
        b = base.loc[r.aviary_id].to_dict() if r.aviary_id in base.index else {}
        out.append(Aviary(r.aviary_id, r.count, "synthetic", split, donor, dirs, b,
                          root / f"baseline_v3/detections/{r.aviary_id}_detections.csv", ARIA[donor]))
    return tuple(a for a in out if a.seeds)


@lru_cache(maxsize=None)
def real(species: str) -> tuple[Aviary, ...]:
    gt = pd.read_csv(ROOT / "data/biodcase2026/metadata/ground_truth.csv")
    gt = gt[(gt.common_name == species) & gt.aviary_id.str.startswith("dev_")]
    base = pd.read_csv(REAL_BASE)
    base = base[base.species == species].set_index("aviary")
    key = SPECIES[species]["key"]
    dirs = [REAL_CLIPS / f"{key}_seed{k}" for k in SEEDS]
    return tuple(Aviary(r.aviary_id, r.count, "real", "dev", species, dirs, base.loc[r.aviary_id].to_dict(),
                        REAL_DET / f"{r.aviary_id}_detections.csv", ARIA[species]) for r in gt.itertuples())


def feats(species: str) -> list[str]:
    return [SPECIES[species]["main"], *SPECIES[species]["other"]]


def table() -> pd.DataFrame:
    rows = []
    for sp, cfg in SPECIES.items():
        fl = list(dict.fromkeys(feats(sp) + DIAG))
        avs = [*real(sp), *[a for s in SYN_SPLITS for a in synthetic(cfg["donor"], s)]]
        for a in avs:
            rows.append(dict(target=sp, donor=cfg["donor"], source=a.source, split=a.split, aviary=a.name, N=a.N,
                             n_days=len(a.days), n_clips=sum(len(v) for v in a.seeds[0].values()),
                             **{f: a.value(f) for f in fl}))
    return pd.DataFrame(rows)


def compare(t: pd.DataFrame) -> pd.DataFrame:
    """Overlap N range of the real dev aviaries: location (geometric-mean rate f/N), spread (CV of f/N),
    implied gain real/synthetic, and the gain's constancy at matched N (XC split has 52/107/161 and 4/6)."""
    out = []
    for sp, g in t.groupby("target"):
        r = g[g.source == "real"]; lo, hi = r.N.min(), r.N.max()
        for f in dict.fromkeys(feats(sp) + DIAG):
            rr = (r[f] / r.N).to_numpy()
            for split in SYN_SPLITS:
                s = g[(g.source == "synthetic") & (g.split == split) & g.N.between(lo, hi)]
                if not len(s):
                    continue
                sr = (s[f] / s.N).to_numpy()
                gm = lambda x: float(np.exp(np.mean(np.log(x)))) if (x > 0).all() else np.nan
                m = r.merge(s[["N", f]], on="N", suffixes=("", "_syn"))
                ratio = (m[f] / m[f + "_syn"]).to_numpy()
                shape = lambda d: float(np.median(d.p99_aviary / d.p90_aviary)) if "p99_aviary" in d and "p90_aviary" in d else np.nan
                out.append(dict(target=sp, feature=f, split=split, N_range=f"{lo}-{hi}", n_real=len(r), n_syn=len(s),
                                rate_real=gm(rr), rate_syn=gm(sr), gain=gm(rr) / gm(sr) if gm(sr) else np.nan,
                                cv_real=float(np.std(rr) / np.mean(rr)), cv_syn=float(np.std(sr) / np.mean(sr)),
                                matched_N=";".join(str(n) for n in m.N), matched_gain=";".join(f"{x:.3f}" for x in ratio),
                                matched_gain_maxmin=float(ratio.max() / ratio.min()) if len(ratio) > 1 and ratio.min() > 0 else np.nan,
                                p99_over_p90_real=shape(r), p99_over_p90_syn=shape(s)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    RES.mkdir(parents=True, exist_ok=True)
    t = table(); t.to_csv(RES / "features_synth_real.csv", index=False)
    c = compare(t); c.to_csv(RES / "features_overlap.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(t.round(3).to_string(index=False))
    print(c.drop(columns=["N_range"]).round(3).to_string(index=False))
