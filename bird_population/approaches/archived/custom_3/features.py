#!/usr/bin/env python3
"""Baseline features for every counted species, not only the three targets (WP-C3-02).

    ./features.py                -> features_all_species.csv (dev pairs, level aviary + day)
    ./features.py --check        -> same numbers as feature_builder.py run on all species?
    ./features.py --split eval   only after freeze.check("approaches/archived/custom_3", <tag>) (WP-C3-06)

Why not feature_builder.py itself: it matches species by lower-cased common name
(misses the alias rows of pairs.csv, e.g. Grey crowned crane vs Gray Crowned-Crane),
has no day level and cannot merge flamingo-like labels. The four builder features are
therefore recomputed here with its definitions (approaches/baseline/repo/feature_builder.py):
  audio_hours      L523-524  sum of segment durations (End-Start) of all rows with Status success / 3600
  detection_rate   L1740     detection rows of the species / audio_hours
  cwr              L1741     sum of their confidences / audio_hours
  bout_rate        L1745     bouts / audio_hours; bouts L563-587: positive segments sorted by
                             absolute start, new bout when start - running max end > 6 s (L113)
  occupancy        L1656     positive segment seconds / all segment seconds (positive_audio_fraction)
--check runs the builder (FEATURE_ANY_AVIARY, no --audio-root -> no acoustic indices, which need
audio and exist only for the target bands) on a ground truth renamed to the ARIA labels and
compares all dev pairs.

ARIA writes up to three species per clip at confidence >= 0.05, one 0-3 s segment per clip, so
one detection row = one positive clip. Greater flamingo also takes American/Chilean Flamingo
(custom_8, WP-C8-02: ARIA confuses them): per clip the max confidence of the three labels, the
same max-merge as custom_8's remap. Tail features read the per-clip confidence (0 where the
species is not among the clip's rows) over all clips: p90, p99, top1pct = mean of the top 1 %
(definitions of new_approach/select.py CLIP). occ_hour_p90 (not in the WP list) is the 90th
percentile over clock hours of the hourly occupancy, the ARIA analogue of the activity tail.
"""
from __future__ import annotations
import argparse, datetime as dt, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "approaches/baseline"
DEV = [f"dev_aviary_{i}" for i in range(1, 7)]
FLAMINGO_LIKE = {"Greater Flamingo": ["Greater Flamingo", "American Flamingo", "Chilean Flamingo"]}
GAP_S, MIN_HOUR_CLIPS = 6.0, 20
FEATS = ["detection_rate", "cwr", "bout_rate", "occupancy", "conf_p90", "conf_p99", "conf_top1pct", "occ_hour_p90"]
PAT = r"rec_(d\d+)_(\d+)_(\d+)_(\d+(?:\.\d+)?)"


def clips(aviary: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (one row per segment with day and absolute start in s, detection rows)"""
    d = pd.read_csv(BASE / "detections" / f"{aviary}_detections.csv")
    d = d[d.Status == "success"]
    cfg = "aviary_config.json" if aviary.startswith("dev") else "eval_aviary_config.json"
    days = json.loads((BASE / "repo" / cfg).read_text())[aviary]["day_mapping"]
    seg = d.drop_duplicates(["File", "Segment", "Start", "End"])[["File", "Segment", "Start", "End"]].copy()
    p = seg.File.str.extract(PAT)
    origin = dt.date(2025, 1, 1)
    off = p[0].map(lambda k: (dt.date.fromisoformat(days[k]) - origin).days * 86400.0)
    seg["day"] = p[0].values
    seg["t0"] = (off + p[1].astype(float) * 3600 + p[2].astype(float) * 60 + p[3].astype(float) + seg.Start).values
    seg["t1"] = seg.t0 + (seg.End - seg.Start)
    seg["hour"] = np.floor(seg.t0 / 3600).astype(int)
    return seg.reset_index(drop=True), d[d.Species != "NO_PREDICTION"]


def conf_per_clip(seg: pd.DataFrame, det: pd.DataFrame, labels: list[str]) -> np.ndarray:
    """Max confidence over `labels` per segment, 0 if none of them was detected."""
    m = det[det.Species.isin(labels)].groupby(["File", "Segment", "Start", "End"]).Confidence.max()
    key = pd.MultiIndex.from_frame(seg[["File", "Segment", "Start", "End"]])
    return m.reindex(key).fillna(0.0).to_numpy()


def top1pct(x: np.ndarray) -> float:
    return float(np.sort(x)[-max(1, len(x) // 100):].mean())


def features(seg: pd.DataFrame, c: np.ndarray) -> dict:
    dur = (seg.t1 - seg.t0).to_numpy()
    hours = max(dur.sum() / 3600.0, 1e-8)
    pos = c > 0
    t0, t1 = seg.t0.to_numpy()[pos], seg.t1.to_numpy()[pos]
    o = np.argsort(t0, kind="stable"); t0, t1 = t0[o], t1[o]
    bouts = int(len(t0) > 0) + int(np.sum(t0[1:] - np.maximum.accumulate(t1)[:-1] > GAP_S)) if len(t0) else 0
    hr = pd.DataFrame(dict(h=seg.hour.to_numpy(), p=pos)).groupby("h").p.agg(["mean", "size"])
    hr = hr[hr["size"] >= MIN_HOUR_CLIPS]["mean"].to_numpy()
    return dict(n_clips=len(seg), audio_hours=hours, n_pos=int(pos.sum()), detection_rate=pos.sum() / hours,
                cwr=c.sum() / hours, bout_rate=bouts / hours, occupancy=dur[pos].sum() / max(dur.sum(), 1e-8),
                conf_p90=float(np.percentile(c, 90)), conf_p99=float(np.percentile(c, 99)), conf_top1pct=top1pct(c),
                occ_hour_p90=float(np.percentile(hr, 90)) if len(hr) else np.nan)


def logf(f: pd.DataFrame, feat: str) -> np.ndarray:
    """log feature with a floor for zeros (fixed in WP-C3-03 before any fit): half a clip."""
    floor = {"detection_rate": 0.5 / f.audio_hours, "cwr": 0.5 / f.audio_hours, "bout_rate": 0.5 / f.audio_hours,
             "occupancy": 0.5 / f.n_clips, "occ_hour_p90": 0.0025}.get(feat, 0.025)
    x = f[feat] + floor if feat in ("detection_rate", "cwr", "bout_rate", "occupancy") else np.maximum(f[feat], floor)
    return np.log(np.asarray(x, dtype=float))


def build(split: str) -> pd.DataFrame:
    pairs = pd.read_csv(HERE / "pairs.csv")
    pairs = pairs[(pairs.split == split) & (pairs.has_detections == 1)]
    rows = []
    for av, g in pairs.groupby("aviary", sort=True):
        seg, det = clips(av)
        for r in g.itertuples():
            labels = FLAMINGO_LIKE.get(r.aria_label, [r.aria_label])
            c = conf_per_clip(seg, det, labels)
            meta = dict(aviary=av, species=r.species, aria_labels=";".join(labels), split=split, count=r.count,
                        group=r.group, xc_flock_share=r.xc_flock_share, is_target=r.is_target)
            rows.append(dict(meta, level="aviary", day="", **features(seg, c)))
            for day, idx in seg.groupby("day").groups.items():
                rows.append(dict(meta, level="day", day=day, **features(seg.loc[idx], c[idx])))
        print(f"{av}: {len(g)} species, {len(seg)} clips", flush=True)
    return pd.DataFrame(rows)


def check(ours: pd.DataFrame) -> None:
    """feature_builder.py on all dev species (renamed to their ARIA label, raw labels) vs our code."""
    pairs = pd.read_csv(HERE / "pairs.csv").query("split == 'dev'")
    with tempfile.TemporaryDirectory(dir=os.environ.get("C3_SCRATCH")) as tmp:
        tmp = Path(tmp); (tmp / "det").mkdir()
        for av in DEV:
            (tmp / "det" / f"{av}_detections.csv").symlink_to(BASE / "detections" / f"{av}_detections.csv")
        pairs.assign(aviary_id=pairs.aviary, common_name=pairs.aria_label, scientific_name=pairs.scientific)[
            ["aviary_id", "common_name", "scientific_name", "count", "is_target"]].to_csv(tmp / "gt.csv", index=False)
        subprocess.run([sys.executable, BASE / "repo/feature_builder.py", "--detections-dir", tmp / "det",
                        "--aviary-csv", tmp / "gt.csv", "--aviary-config", BASE / "repo/aviary_config.json",
                        "--output", tmp / "fb.csv"], check=True, env=dict(os.environ, FEATURE_ANY_AVIARY="1"),
                       stdout=subprocess.DEVNULL)
        fb = pd.read_csv(tmp / "fb.csv")
    raw = []
    for av, g in pairs.groupby("aviary"):
        seg, det = clips(av)
        raw += [dict(aviary=av, species=r.aria_label, **features(seg, conf_per_clip(seg, det, [r.aria_label])))
                for r in g.itertuples()]
    m = pd.DataFrame(raw).merge(fb, on=["aviary", "species"], how="outer", indicator=True)
    cols = dict(detection_rate="detection_rate_per_hour", cwr="confidence_weighted_rate",
                bout_rate="bout_rate_per_hour", occupancy="positive_audio_fraction", audio_hours="recording_hours")
    both = m[m._merge == "both"]
    dev = {k: float(np.max(np.abs(both[k] / both[v] - 1))) for k, v in cols.items()}
    print(f"builder rows {len(fb)}, ours {len(raw)}, matched {len(both)}; max relative difference {dev}")
    print("only ours (builder skips species without detections):",
          m[m._merge == "left_only"][["aviary", "species", "n_pos"]].to_string(index=False))
    fl = ours[(ours.level == "aviary") & (ours.species == "Greater flamingo")].set_index("aviary")
    rawfl = pd.DataFrame(raw).query("species == 'Greater Flamingo'").set_index("aviary")
    print("flamingo-like merge / raw label:", (fl[["detection_rate", "cwr", "bout_rate"]] /
                                               rawfl[["detection_rate", "cwr", "bout_rate"]]).round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "eval"])
    ap.add_argument("--freeze-tag", default="main")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    out = HERE / "features_all_species.csv"
    if a.split == "eval":
        import importlib.util
        spec = importlib.util.spec_from_file_location("freeze", ROOT / "approaches/archived/custom_1/freeze.py")
        fz = importlib.util.module_from_spec(spec); spec.loader.exec_module(fz)
        fz.check("approaches/archived/custom_3", a.freeze_tag)
        out = HERE / "results" / a.freeze_tag / "features_eval.csv"
    f = build(a.split)
    f.to_csv(out, index=False)
    print(f"-> {out.relative_to(ROOT)}: {(f.level == 'aviary').sum()} pairs, {(f.level == 'day').sum()} pair-days")
    if a.check:
        check(f)


if __name__ == "__main__":
    main()
