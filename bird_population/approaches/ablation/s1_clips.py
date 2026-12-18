#!/usr/bin/env python3
"""Stage 1 · clip signal: one row per clip and target species, from the ARIA detections or the CRNN counts.

The only switch here is `crnn`, so the two tables are built once and linked into every run (runs/_shared/).
ARIA rows are the detector's segments, parsed and grouped into bouts by the baseline's own feature_builder functions,
so `crnn` off reproduces CWR, bout rate and occupancy of baseline/features exactly (checked in tests/). CRNN rows are
new_approach's per-clip counts of seeds 0-2; their durations and timestamps come from the ARIA segments of the same file.

    value      ARIA: sum of target confidences in the segment · CRNN: predicted calls in the clip
    positive   ARIA: any target detection · CRNN: value >= CRNN_POSITIVE
    bout_start first clip of a bout (positive clips <= BOUT_GAP_S apart), per seed

    $PY s1_clips.py aria|crnn       -> runs/_shared/clips_<source>/<species>/<aviary>.parquet
"""
from __future__ import annotations
import argparse, sys
from collections import defaultdict
from functools import lru_cache
import numpy as np, pandas as pd
import config as C

sys.path.insert(0, str(C.BASE / "repo"))
import feature_builder as FB  # noqa: E402

COLS = ["seed", "file", "segment", "day", "start", "dur_s", "value", "positive", "bout_start"]


def out_path(source: str, sp: str, aviary: str):
    return C.SHARED / f"clips_{source}" / sp / f"{aviary}.parquet"


@lru_cache(maxsize=None)
def aria_parsed(aviary: str):
    return FB.parse_aria_inference_csv(str(C.BASE / "detections" / f"{aviary}_detections.csv"), C.day_mapping(aviary))


def aria(sp: str, aviary: str) -> pd.DataFrame:
    segments, dets = aria_parsed(aviary)
    target = FB.normalize_species_name(C.SPECIES[sp])
    mine = [d for d in dets if d["species_normalized"] in (target, FB.SPECIES_ALIASES.get(target))]
    conf = defaultdict(float)
    for d in mine:
        conf[d["segment_key"]] += d["confidence"]
    seg_map = {s["key"]: s for s in segments}
    starts = {b["segments"][0]["key"] for b in FB.build_bouts(FB.build_species_positive_segments(mine, seg_map), C.BOUT_GAP_S)}
    return pd.DataFrame([dict(seed=-1, file=s["file"], segment=s["segment"], day=s["file"].split("_")[1], start=s["abs_start"],
                              dur_s=s["duration"], value=conf.get(s["key"], 0.0), positive=s["key"] in conf,
                              bout_start=s["key"] in starts) for s in segments], columns=COLS)


def bouts(start: pd.Series, dur: pd.Series, positive: pd.Series) -> np.ndarray:
    """build_bouts on whole clips: a positive clip opens a bout if the previous one ended > BOUT_GAP_S before it"""
    first = np.zeros(len(start), bool)
    end = None
    for i in np.argsort(start.values, kind="stable"):
        if not positive.iat[i]:
            continue
        s, e = start.iat[i], start.iat[i] + pd.Timedelta(seconds=float(dur.iat[i]))
        if end is None or (s - end).total_seconds() > C.BOUT_GAP_S:
            first[i] = True
        end = e if end is None or e > end else end
    return first


def crnn(sp: str, aviary: str) -> pd.DataFrame:
    """Clips ARIA failed on (no 'success' segment) stay in, as in new_approach: start from the file name,
    duration = the aviary's median clip duration. Only bouts use either."""
    segments, _ = aria_parsed(aviary)
    files = pd.DataFrame([(s["file"], s["duration"]) for s in segments], columns=["file", "dur_s"]).groupby("file").dur_s.sum()
    dm, out = C.day_mapping(aviary), []
    for seed in C.SEEDS:
        c = pd.read_csv(C.MODELS / f"{sp}_seed{seed}" / f"clips_{aviary}.csv")
        d = c.assign(seed=seed, segment="", day=lambda x: x.file.str.split("_").str[1],
                     start=lambda x: x.file.map(lambda f: FB.parse_filename_timestamp(f, dm)),
                     dur_s=lambda x: x.file.map(files).fillna(files.median()), value=lambda x: x["count"].astype(float))
        d["positive"] = d.value >= C.CRNN_POSITIVE
        d["bout_start"] = bouts(d.start, d.dur_s, d.positive)
        out.append(d[COLS])
    return pd.concat(out, ignore_index=True)


def build(source: str, force: bool = False) -> None:
    for sp in C.SPECIES:
        for av in C.aviaries(sp):
            p = out_path(source, sp, av)
            if p.exists() and not force:
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            d = (aria if source == "aria" else crnn)(sp, av)
            d.to_parquet(p, index=False)
            print(f"{source} {sp:8s} {av:14s} {len(d):7d} clips  {int(d.positive.sum()):6d} positive  "
                  f"{int(d.bout_start.sum()):5d} bouts", flush=True)


def load(source: str, sp: str, aviary: str) -> pd.DataFrame:
    return pd.read_parquet(out_path(source, sp, aviary))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["aria", "crnn"])
    ap.add_argument("--force", action="store_true", help="rebuild existing tables")
    a = ap.parse_args()
    build(a.source, a.force)
