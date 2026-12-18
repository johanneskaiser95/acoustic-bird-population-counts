#!/usr/bin/env python3
"""Per-clip count series per aviary and target species (WP-C4-01).

The N-mixture model treats every clip as a repeated count of the same N birds,
so it needs the clips in time order with their hour of day and with the gaps
marked: the recorder does not run continuously (median spacing 3.75-6.25 s,
thousands of gaps > 10 s per aviary), and lag-k autocorrelation is only
meaningful inside a contiguous run.

Counts come from the nine CRNN checkpoints of new_approach (3 seeds per species;
their per-clip outputs exist for dev and eval, no inference needed). ARIA gives
a second, binary series: target label (flamingo-like labels included) >= 0.3.

    ./series.py            -> series/<aviary>_<species>.parquet for all 14 target rows
"""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
APPR = HERE.parents[1]
ROOT = APPR.parent
MODELS = APPR / "new_approach/models"
OUT = HERE / "series"
PAT = re.compile(r"rec_d(\d+)_(\d+)_(\d+)_([\d.]+)\.wav")
ARIA_MIN = 0.3

SPECIES = {"flamingo": dict(common="Greater flamingo", aria=("Greater Flamingo", "American Flamingo", "Chilean Flamingo")),
           "quelea": dict(common="Red-billed quelea", aria=("Red-billed Quelea",)),
           "ibis": dict(common="Hadada ibis", aria=("Hadada Ibis",))}
DEV = {"flamingo": {"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52},
       "quelea": {"dev_aviary_1": 153, "dev_aviary_3": 61},
       "ibis": {"dev_aviary_2": 6, "dev_aviary_4": 4}}
EVAL = {"flamingo": ["eval_aviary_4", "eval_aviary_8"], "quelea": ["eval_aviary_1", "eval_aviary_2"],
        "ibis": ["eval_aviary_6", "eval_aviary_7"]}                    # no truth here on purpose
CLIP_S = lambda aviary: 5.25 if aviary == "dev_aviary_2" else 2.75


def detections(aviary: str) -> pd.DataFrame:
    for d in ("detections", "detections_eval"):
        p = APPR / "baseline" / d / f"{aviary}_detections.csv"
        if p.exists():
            return pd.read_csv(p)
    raise FileNotFoundError(aviary)


def build(aviary: str, sp: str) -> pd.DataFrame:
    seeds = [pd.read_csv(MODELS / f"{sp}_seed{k}" / f"clips_{aviary}.csv").set_index("file")["count"].rename(f"crnn_s{k}")
             for k in (0, 1, 2)]
    d = pd.concat(seeds, axis=1).reset_index()
    m = d.file.str.extract(PAT).astype(float)
    d["day"] = m[0].astype(int)
    d["hour"] = m[1].astype(int)
    d["t"] = (m[0] - 1) * 86400 + m[1] * 3600 + m[2] * 60 + m[3]
    d = d.sort_values("t").reset_index(drop=True)
    d["crnn_count"] = d[["crnn_s0", "crnn_s1", "crnn_s2"]].median(axis=1)
    det = detections(aviary)
    conf = det[det.Species.isin(SPECIES[sp]["aria"])].groupby("File").Confidence.max()
    d["aria_conf"] = d.file.map(conf).fillna(0.0)
    d["aria_det"] = (d.aria_conf >= ARIA_MIN).astype(int)
    d["dt"] = d.t.diff()
    d["gap"] = ~(d.dt < CLIP_S(aviary) + 0.5)                   # first clip of a contiguous run (NaN -> True)
    d["run"] = d.gap.cumsum() - 1
    return d[["file", "t", "day", "hour", "dt", "gap", "run", "crnn_count", "crnn_s0", "crnn_s1", "crnn_s2",
              "aria_conf", "aria_det"]]


def load(aviary: str, sp: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / f"{aviary}_{sp}.parquet")


def rows(split: str = "dev"):
    """(aviary, species key, true N or None) for every target row of a split."""
    if split == "dev":
        return [(a, sp, n) for sp, d in DEV.items() for a, n in d.items()]
    return [(a, sp, None) for sp, avs in EVAL.items() for a in avs]


def main():
    OUT.mkdir(exist_ok=True)
    for split in ("dev", "eval"):
        for a, sp, _ in rows(split):
            d = build(a, sp)
            d.to_parquet(OUT / f"{a}_{sp}.parquet", index=False)
            if split == "dev":                                  # eval: built, never summarised before the freeze
                print(f"{a:14s} {sp:9s} {len(d):6d} clips  days {d.day.nunique()}  runs {d.run.nunique():5d}  "
                      f"contiguous {1 - d.gap.mean():.2f}  aria_det {d.aria_det.mean():.3f}", flush=True)
            else:
                print(f"{a:14s} {sp:9s} built", flush=True)


if __name__ == "__main__":
    main()
