#!/usr/bin/env python3
"""Snippet table + fixed-length waveforms for training and testing the generator.

    $PY prepare.py        -> data/data_gen/snippets.parquet, data/data_gen/waves.npy (int16, N x CANVAS)

Per snippet: split (by recording, config.split_of), duration, voice (median peak frequency and bandwidth of the
loud frames: the continuous "speaker" condition), and a call-type token from per-species k-means on the train
snippets (the "phonemes" a text prompt is spelled in). iNaturalist snippets get split 'inat'.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, soundfile as sf
from sklearn.cluster import KMeans
import config as C

FREQS = np.fft.rfftfreq(C.N_FFT, 1 / C.SR)[1:C.F_BINS + 1]


def load(path) -> np.ndarray:
    """RMS-normalised, zero-padded or cut to the canvas, call at the start."""
    y, sr = sf.read(path, dtype="float32")
    assert sr == C.SR, path
    y = y if y.ndim == 1 else y.mean(1)
    y = y * (C.REF_RMS / (np.sqrt(np.mean(y ** 2)) + 1e-9))
    out = np.zeros(C.CANVAS, np.float32)
    out[:min(len(y), C.CANVAS)] = y[:C.CANVAS]
    return np.clip(out, -1, 1)


def describe(y: np.ndarray) -> dict:
    """voice + a 34-dim shape vector for the call-type clustering"""
    w = np.hanning(C.N_FFT)
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(y, C.N_FFT // 2), C.N_FFT)[::C.HOP] * w
    m = np.abs(np.fft.rfft(fr, axis=1))[:, 1:C.F_BINS + 1]
    e = m.sum(1)
    loud = e > e.max() * 0.1
    mm = m[loud]
    p = mm / mm.sum(1, keepdims=True)
    cen = (p * FREQS).sum(1)
    bw = np.sqrt((p * (FREQS - cen[:, None]) ** 2).sum(1))
    peak = FREQS[mm.argmax(1)]
    bands = np.log(mm.mean(0).reshape(32, -1).mean(1) + 1e-6)
    t = np.linspace(0, 1, len(peak))
    slope = np.polyfit(t, np.log(peak), 1)[0] if len(peak) > 2 else 0.0
    return dict(voice_f=float(np.median(peak)), voice_bw=float(np.median(bw)),
                shape=np.r_[bands - bands.mean(), slope, loud.mean()].astype(np.float32))


def _one(job):
    i, path = job
    y = load(path)
    return i, (y * 32767).astype(np.int16), describe(y)


def main() -> None:
    rows = []
    for split_root, tag in ((C.XC, None), (C.INAT, "inat")):
        for sp in C.SPECIES:
            f = split_root / "snippets" / sp / "snippets.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f).assign(species=sp, path=lambda x: [str(split_root / p) for p in x.path])
            d["split"] = tag or d.recording.map(C.split_of)
            if tag is None:   # cap the big species on train only; val/test stay complete
                tr = d[d.split == "train"]
                d = pd.concat([tr.sample(min(len(tr), C.MAX_PER_SPECIES), random_state=0), d[d.split != "train"]])
            rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    C.WORK.mkdir(parents=True, exist_ok=True)
    waves = np.lib.format.open_memmap(C.WORK / "waves.npy", "w+", np.int16, (len(d), C.CANVAS))
    desc = [None] * len(d)
    with ProcessPoolExecutor(24) as pool:
        for i, w, de in pool.map(_one, enumerate(d.path), chunksize=64):
            waves[i] = w; desc[i] = de
    waves.flush()
    d["voice_f"] = [x["voice_f"] for x in desc]
    d["voice_bw"] = [x["voice_bw"] for x in desc]
    shape = np.stack([x["shape"] for x in desc])
    d["call_type"] = -1
    for sp in C.SPECIES:
        tr = (d.species == sp) & (d.split == "train")
        if not tr.any():
            continue
        km = KMeans(C.N_TYPES, n_init=10, random_state=0).fit(shape[tr.values])
        idx = (d.species == sp).values
        d.loc[idx, "call_type"] = km.predict(shape[idx])
    d.to_parquet(C.WORK / "snippets.parquet")
    print(d.groupby(["species", "split"]).size().unstack(fill_value=0).to_string())
    print("\ncall types (train):\n" + d[d.split == "train"].groupby(["species", "call_type"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
