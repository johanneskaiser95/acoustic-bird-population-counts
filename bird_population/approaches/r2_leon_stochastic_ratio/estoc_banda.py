#!/usr/bin/env python3
"""Stochastic band ratio (estoc_banda) per clip, averaged per aviary.

Verbatim port of feature_estocastico_banda() from the authors' notebook
(github.com/Yunevda/biodcase2026-population-estimation, Phase0_exploration.ipynb):
maad power spectrogram (nperseg=1024, native 48 kHz), converted to dB, band
400-1500 Hz, grey openings with rectangle(1,20) and rectangle(10,1), residual
against their maximum, energy ratio of the residual to the band -- all in the
dB domain. The report leaves the STFT settings unstated; the notebook fixes them.

    ./estoc_banda.py dev_aviary_2 dev_aviary_4 dev_aviary_5 dev_aviary_6

Writes clips/<aviary>.csv (per-clip values) and estoc_banda.json (per-aviary means).
"""
from __future__ import annotations
import json, os, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("BIODCASE_DATA", HERE.parents[1] / "data/biodcase2026"))
OUT_JSON = HERE / "estoc_banda.json"
CLIPS = HERE / "clips"


def feature_estocastico_banda(wav_path, f_low=400, f_high=1500):
    from maad import sound
    from skimage.morphology import opening, rectangle
    try:
        s, fs = sound.load(str(wav_path))
        Sxx, tn, fn, ext = sound.spectrogram(s, fs, nperseg=1024)
        Sxx_db = 10 * np.log10(Sxx + 1e-10)
        mask = (fn >= f_low) & (fn <= f_high)
        Sxx_banda = Sxx_db[mask, :]
        sustain = opening(Sxx_banda, rectangle(1, 20))   # horizontal structures
        ataque = opening(Sxx_banda, rectangle(10, 1))    # vertical structures
        estructurado = np.maximum(sustain, ataque)
        estocastico = Sxx_banda - estructurado
        energia_total = np.sum(Sxx_banda ** 2)
        energia_estoc = np.sum(np.clip(estocastico, 0, None) ** 2)
        return energia_estoc / (energia_total + 1e-10)
    except Exception:
        return np.nan


def _one(p: str):
    warnings.filterwarnings("ignore")
    return Path(p).name, feature_estocastico_banda(p)


def main(aviaries: list[str], workers: int = 20) -> None:
    CLIPS.mkdir(exist_ok=True)
    means = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    for av in aviaries:
        csv = CLIPS / f"{av}.csv"
        if csv.exists():
            df = pd.read_csv(csv)
        else:
            files = sorted(str(p) for p in (DATA / av).rglob("*.wav"))
            print(f"{av}: {len(files):,} clips", flush=True)
            with ProcessPoolExecutor(workers) as pool:
                rows = list(pool.map(_one, files, chunksize=64))
            df = pd.DataFrame(rows, columns=["file", "estoc_banda"])
            df.to_csv(csv, index=False)
        means[av] = float(np.nanmean(df["estoc_banda"]))
        print(f"  {av}: estoc_banda = {means[av]:.6f}  (nan: {int(df['estoc_banda'].isna().sum())})", flush=True)
        OUT_JSON.write_text(json.dumps(means, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:] or ["dev_aviary_2", "dev_aviary_4", "dev_aviary_5", "dev_aviary_6"])
