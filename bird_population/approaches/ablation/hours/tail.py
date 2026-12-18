#!/usr/bin/env python3
"""WP-R-04: what is in the clips that make the real flamingo tail (the reference's p99)?

Per dev/eval flamingo aviary: the clips above the aviary's p99 of the reference CRNN count (median seeds 0-2) and an
equally large random sample. Per clip:
    aria      every species ARIA hears at >= 0.3 (not just flamingo), flamingo confidence
    sound     RMS, spectral flatness, energy share 400-1500 Hz (as data_gen/archive/scene/flocknoise.py)
    peaks     onsets in the 400-1500 Hz envelope (prominence 6 dB, >= 0.1 s apart): a crude second count
    time      hour; bunching = share of top clips with another top clip <= 60 s away, against 200 random draws of as
              many clips from the same aviary (a chorus event makes neighbouring top clips)
Per aviary and hour: top-clip rate next to the ARIA share, to see whether the tail follows activity.

    $PY hours/tail.py analyze   -> hours/results/tail_clips.csv, tail_summary.csv, tail_hours.csv
    $PY hours/tail.py listen    -> data/data_gen/tail_listen/<aviary>/ (10 top clips per S-10 window) + list.csv
"""
from __future__ import annotations
import argparse, shutil, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import find_peaks, resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config as C  # noqa: E402

AVIARIES = list(C.DEV["flamingo"]) + list(C.EVAL["flamingo"])
RES = HERE / "results"
SR = 32_000
FREQS = np.fft.rfftfreq(2048, 1 / SR)
BAND = (FREQS >= 400) & (FREQS <= 1500)
LISTEN = C.ROOT / "data/data_gen/tail_listen"


def crnn(av: str) -> pd.Series:
    return pd.concat([pd.read_csv(C.MODELS / f"flamingo_seed{s}/clips_{av}.csv").set_index("file")["count"] for s in C.SEEDS], axis=1).median(1)


def aria(av: str) -> pd.DataFrame:
    d = pd.read_csv(C.BASE / "detections" / f"{av}_detections.csv")
    col = "File name" if "File name" in d else "File"
    d["file"] = d[col].astype(str).str.split("/").str[-1]
    d = d[d.Confidence >= 0.3]
    fla = d[d.Species == "Greater Flamingo"].groupby("file").Confidence.max()
    other = d[d.Species != "Greater Flamingo"].groupby("file").Species.agg(lambda x: ";".join(sorted(set(x))))
    return pd.DataFrame({"flamingo_conf": fla, "other_species": other})


def features(path: str) -> dict:
    y, sr = sf.read(path, dtype="float32")
    y = (y if y.ndim == 1 else y.mean(1))[: int(2.75 * sr)]
    if sr != SR:
        y = resample_poly(y, SR // np.gcd(SR, sr), sr // np.gcd(SR, sr)).astype(np.float32)
    fr = np.lib.stride_tricks.sliding_window_view(y, 2048)[::512] * np.hanning(2048)
    p = np.abs(np.fft.rfft(fr, axis=1)) ** 2 + 1e-12
    env = 10 * np.log10(p[:, BAND].sum(1))
    pk, _ = find_peaks(env, prominence=6, distance=max(1, int(0.1 * SR / 512)))
    return dict(rms_db=float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9)), flatness=float(np.median(np.exp(np.mean(np.log(p), 1)) / p.mean(1))),
                band_share=float((p[:, BAND].sum(1) / p.sum(1)).mean()), peaks=int(len(pk)))


def bunching(t: np.ndarray) -> float:
    t = np.sort(t)
    if len(t) < 2:
        return np.nan
    d = np.diff(t)
    near = np.r_[d <= 60, False] | np.r_[False, d <= 60]
    return float(near.mean())


def analyze() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    rows, summ, hours, rng = [], [], [], np.random.default_rng(0)
    for av in AVIARIES:
        a = pd.read_parquet(C.SHARED / "clips_aria" / "flamingo" / f"{av}.parquet")
        a = a[a.segment.astype(str) == "0"].drop_duplicates("file").set_index("file")
        c = crnn(av).reindex(a.index).dropna()
        a = a.loc[c.index].assign(count=c, t=(a.loc[c.index].start - a.start.min()).dt.total_seconds(), hour=a.loc[c.index].start.dt.hour)
        thr = np.percentile(c, 99)
        top = a[a["count"] >= thr]
        rand = a.loc[rng.choice(a.index, len(top), replace=False)]
        index = {p.name: str(p) for p in (C.ROOT / "data/biodcase2026" / av).rglob("*.wav")}
        ar = aria(av)
        for cls, g in (("top", top), ("random", rand)):
            with ProcessPoolExecutor(16) as pool:
                fe = list(pool.map(features, [index[f] for f in g.index], chunksize=8))
            rows.append(pd.DataFrame(fe, index=g.index).join(ar).assign(aviary=av, cls=cls, count=g["count"], hour=g.hour, t=g.t))
        null = [bunching(a.t.to_numpy()[rng.choice(len(a), len(top), replace=False)]) for _ in range(200)]
        summ.append(dict(aviary=av, n=(C.DEV["flamingo"] | C.EVAL["flamingo"])[av], clips=len(a), p99=thr, top_clips=len(top),
                         bunching=bunching(top.t.to_numpy()), bunching_random_p95=float(np.percentile(null, 95)),
                         top_days=top.day.nunique()))
        h = a.assign(is_top=a["count"] >= thr).groupby(["day", "hour"]).agg(clips=("count", "size"), aria_share=("positive", "mean"),
                                                                         top_rate=("is_top", "mean"), p50=("count", "median"))
        hours.append(h.reset_index().assign(aviary=av))
        print(f"  {av}: {len(top)} top clips (p99 {thr:.2f})", flush=True)
    t = pd.concat(rows).reset_index(names="file")
    t["aria_flamingo"] = t.flamingo_conf.notna()
    t["aria_other"] = t.other_species.notna()
    t["aria_none"] = ~t.aria_flamingo & ~t.aria_other
    t.to_csv(RES / "tail_clips.csv", index=False)
    g = t.groupby(["aviary", "cls"]).agg(clips=("file", "size"), count=("count", "median"), aria_flamingo=("aria_flamingo", "mean"),
                                        aria_other=("aria_other", "mean"), aria_none=("aria_none", "mean"),
                                        flamingo_conf=("flamingo_conf", "median"), peaks=("peaks", "median"), rms_db=("rms_db", "median"),
                                        flatness=("flatness", "median"), band_share=("band_share", "median")).round(3)
    s = pd.DataFrame(summ).round(3).merge(g.xs("top", level="cls").add_prefix("top_"), left_on="aviary", right_index=True) \
        .merge(g.xs("random", level="cls").add_prefix("rand_"), left_on="aviary", right_index=True)
    s.to_csv(RES / "tail_summary.csv", index=False)
    hh = pd.concat(hours)
    hh.round(4).to_csv(RES / "tail_hours.csv", index=False)
    print(g.to_string()); print(pd.DataFrame(summ).round(3).to_string(index=False))
    corr = hh[hh.clips >= 50].groupby("aviary").apply(lambda x: pd.Series(dict(r_top_aria=np.corrcoef(x.top_rate, x.aria_share)[0, 1],
                                                                               r_top_p50=np.corrcoef(x.top_rate, x.p50)[0, 1])))
    print(corr.round(2).to_string())
    others = t[(t.cls == "top") & t.aria_other].other_species.str.split(";").explode().value_counts().head(12)
    print("other species in top clips:\n" + others.to_string())


def listen(per: int = 10) -> None:
    sys.path.insert(0, str(C.ROOT / "data_gen/archive/scene"))
    t = pd.read_csv(RES / "tail_clips.csv")
    t = t[t.cls == "top"]
    LISTEN.mkdir(parents=True, exist_ok=True)
    rows = []
    for av, g in t.groupby("aviary"):
        index = {p.name: p for p in (C.ROOT / "data/biodcase2026" / av).rglob("*.wav")}
        (LISTEN / av).mkdir(exist_ok=True)
        for h in (2, 8, 14, 20):                                     # the S-10 windows; top clips of that hour (any day)
            for r in g[g.hour == h].nlargest(per, "count").itertuples():
                shutil.copy(index[r.file], LISTEN / av / f"h{h:02d}_{r.count:05.1f}_{r.file}")
                rows.append(dict(aviary=av, hour=h, file=r.file, count=r.count, flamingo_conf=r.flamingo_conf, other_species=r.other_species,
                                 peaks=r.peaks, rms_db=r.rms_db))
    pd.DataFrame(rows).to_csv(LISTEN / "list.csv", index=False)
    print(f"  {len(rows)} clips -> {LISTEN}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["analyze", "listen"])
    {"analyze": analyze, "listen": listen}[ap.parse_args().step]()
