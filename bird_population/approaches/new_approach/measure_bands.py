#!/usr/bin/env python3
"""Measure each target species' vocalisation band from the corpus itself.

Leon published only the flamingo band (400-1500 Hz). Applying his feature to
quelea and ibis needs their bands, and guessing them from field guides would be
the weakest link in the chain. Instead: average the dB spectrum of clips where
ARIA detected the species, subtract the average of clips where it did not, and
read the band off the contrast curve.

    ./measure_bands.py            -> bands.json
"""
from __future__ import annotations
import json, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "baseline"
CORPUS = ROOT / "data/biodcase2026"
N_SAMPLE, SEED = 600, 0

SPECIES = {
    "Greater flamingo":  {"aria": "greater flamingo",  "aviary": "dev_aviary_4"},
    "Red-billed quelea": {"aria": "red-billed quelea", "aviary": "dev_aviary_1"},
    "Hadada ibis":       {"aria": "hadada ibis",       "aviary": "dev_aviary_2"},
}


def _spec(path):
    from maad import sound
    try:
        s, fs = sound.load(str(path))
        Sxx, tn, fn, ext = sound.spectrogram(s, fs, nperseg=1024)
        return 10 * np.log10(Sxx + 1e-10).mean(axis=1), fn
    except Exception:
        return None, None


def mean_spectrum(files):
    with ProcessPoolExecutor(16) as pool:
        out = [r for r in pool.map(_spec, files) if r[0] is not None]
    fn = out[0][1]
    return np.mean([o[0] for o in out], axis=0), fn


def main() -> None:
    rng = random.Random(SEED)
    bands = {}
    for name, cfg in SPECIES.items():
        av = cfg["aviary"]
        det = pd.read_csv(BASE / "detections" / f"{av}_detections.csv")
        sp = det["Species"].astype(str).str.split("_").str[-1].str.strip().str.lower()
        hit = set(det[sp == cfg["aria"]].File)
        files = {p.name: p for p in (CORPUS / av).rglob("*.wav")}
        pos = [files[f] for f in hit if f in files]
        neg = [p for f, p in files.items() if f not in hit]
        pos = rng.sample(pos, min(N_SAMPLE, len(pos)))
        neg = rng.sample(neg, min(N_SAMPLE, len(neg)))
        sp_pos, fn = mean_spectrum(pos)
        sp_neg, _ = mean_spectrum(neg)
        contrast = sp_pos - sp_neg
        # band = contiguous region around the peak that stays above half the peak
        pk = int(np.argmax(contrast)); half = contrast[pk] / 2
        lo = pk
        while lo > 0 and contrast[lo - 1] >= half: lo -= 1
        hi = pk
        while hi < len(contrast) - 1 and contrast[hi + 1] >= half: hi += 1
        f_lo, f_hi, f_pk = float(fn[lo]), float(fn[hi]), float(fn[pk])
        bands[name] = {"f_low": round(f_lo, -1), "f_high": round(f_hi, -1),
                       "peak_hz": round(f_pk, -1), "peak_contrast_db": round(float(contrast[pk]), 2),
                       "aviary": av, "n_pos": len(pos), "n_neg": len(neg)}
        print(f"{name:20s} Peak {f_pk:6.0f} Hz ({contrast[pk]:+.2f} dB)  →  Band "
              f"{f_lo:6.0f}–{f_hi:6.0f} Hz   [{av}, {len(pos)} pos / {len(neg)} neg]")
        top = np.argsort(contrast)[-6:][::-1]
        print(f"{'':20s} stärkste Bänder: " + " · ".join(f"{fn[i]:.0f} Hz {contrast[i]:+.1f}" for i in top))
    bands["Greater flamingo"]["leon_published"] = [400, 1500]
    (HERE / "bands.json").write_text(json.dumps(bands, indent=2))
    print(f"\nLeon publiziert für den Flamingo 400–1500 Hz — Vergleich oben.")


if __name__ == "__main__":
    main()
