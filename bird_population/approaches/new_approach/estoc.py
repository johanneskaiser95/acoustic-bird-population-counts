#!/usr/bin/env python3
"""Leon's stochastic band ratio, computed in each species' own band.

The operator chain is his, unchanged (maad spectrogram nperseg=1024 at native
48 kHz, dB, grey openings rect(1,20) and rect(10,1), residual against their
maximum, energy ratio). Only the band moves: measured per species with
measure_bands.py, because he published only the flamingo one.

Per-clip values are kept so the statistic can later be aggregated per day.

    ./estoc.py quelea      # dev_aviary_1,3 + eval_aviary_1,2
    ./estoc.py ibis        # dev_aviary_2,4 + eval_aviary_6,7
"""
from __future__ import annotations
import json, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parents[1] / "data/biodcase2026"
BANDS = json.loads((HERE / "bands.json").read_text())

TARGETS = {
    "flamingo": ("Greater flamingo",  ["dev_aviary_2", "dev_aviary_4", "dev_aviary_5",
                                       "dev_aviary_6", "eval_aviary_4", "eval_aviary_8"]),
    "quelea":   ("Red-billed quelea", ["dev_aviary_1", "dev_aviary_3",
                                       "eval_aviary_1", "eval_aviary_2"]),
    "ibis":     ("Hadada ibis",       ["dev_aviary_2", "dev_aviary_4",
                                       "eval_aviary_6", "eval_aviary_7"]),
}


def estoc_banda(wav_path, f_low, f_high):
    from maad import sound
    from skimage.morphology import opening, rectangle
    try:
        s, fs = sound.load(str(wav_path))
        Sxx, tn, fn, ext = sound.spectrogram(s, fs, nperseg=1024)
        Sxx_db = 10 * np.log10(Sxx + 1e-10)
        band = Sxx_db[(fn >= f_low) & (fn <= f_high), :]
        if band.size == 0:
            return np.nan
        sustain = opening(band, rectangle(1, 20))
        attack = opening(band, rectangle(10, 1))
        stoch = band - np.maximum(sustain, attack)
        return float(np.sum(np.clip(stoch, 0, None) ** 2) / (np.sum(band ** 2) + 1e-10))
    except Exception:
        return np.nan


def _one(args):
    warnings.filterwarnings("ignore")
    p, lo, hi = args
    return Path(p).name, estoc_banda(p, lo, hi)


def main(key: str, workers: int = 20) -> None:
    common, aviaries = TARGETS[key]
    lo, hi = BANDS[common]["f_low"], BANDS[common]["f_high"]
    out_dir = HERE / "estoc" / key; out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{common}: Band {lo}–{hi} Hz")
    means = {}
    mp = out_dir / "means.json"
    if mp.exists():
        means = json.loads(mp.read_text())
    for av in aviaries:
        csv = out_dir / f"{av}.csv"
        if csv.exists():
            df = pd.read_csv(csv)
        else:
            files = sorted(str(p) for p in (CORPUS / av).rglob("*.wav"))
            print(f"  {av}: {len(files):,} Clips …", flush=True)
            with ProcessPoolExecutor(workers) as pool:
                rows = list(pool.map(_one, [(f, lo, hi) for f in files], chunksize=64))
            df = pd.DataFrame(rows, columns=["file", "estoc"]); df.to_csv(csv, index=False)
        means[av] = float(np.nanmean(df["estoc"]))
        print(f"  {av}: estoc = {means[av]:.6f}  (nan {int(df['estoc'].isna().sum())})", flush=True)
        mp.write_text(json.dumps(means, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in TARGETS:
        sys.exit(f"usage: estoc.py <{'|'.join(TARGETS)}>")
    main(sys.argv[1])
