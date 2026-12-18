#!/usr/bin/env python3
"""WP-S-08 step 1: what ARIA hears in real flamingo aviaries when the CRNN counts no calls.

Three clip classes per dev flamingo aviary, 300 random clips each (first 2.75 s, 32 kHz):
    empty-positive   ARIA flamingo >= 0.3, reference CRNN (median seeds 0-2) < 0.3   -- the class scenes lack (S-06)
    calls            ARIA flamingo >= 0.3, CRNN >= 3
    negative         no ARIA flamingo detection
Per class: mean log spectrum (n_fft 2048), RMS level, spectral flatness, and the energy share of the flamingo band
400-1500 Hz (Leon's band, approaches/r2_leon_stochastic_ratio) over time -- steady (a bed) or bursty (calls).

    $PY scene/flocknoise.py analyze     -> data_gen/archive/results/flocknoise.csv, data/data_gen/flocknoise/<aviary>_spectra.npz
    $PY scene/flocknoise.py textures    -> data/data_gen/texture/flamingo/ (empty-positive clips of dev_aviary_2/4, a real
                                           flock-sound layer for compose.py's 'texture' option)
    $PY scene/flocknoise.py textures_all -> data/data_gen/texture/flamingo_all/ (all four dev aviaries, 1000 each; S-10 leaves
                                           the target aviary out per scene)
"""
from __future__ import annotations
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config as C  # noqa: E402

AVIARIES = ("dev_aviary_2", "dev_aviary_4", "dev_aviary_5", "dev_aviary_6")
N_PER = 300
OUT = C.WORK / "flocknoise"
FREQS = np.fft.rfftfreq(2048, 1 / C.SR)
BAND = (FREQS >= 400) & (FREQS <= 1500)


def clip(path: str) -> np.ndarray | None:
    try:
        y, sr = sf.read(path, dtype="float32")
    except Exception:
        return None
    y = (y if y.ndim == 1 else y.mean(1))[: int(2.75 * sr)]
    return resample_poly(y, C.SR // np.gcd(C.SR, sr), sr // np.gcd(C.SR, sr)).astype(np.float32) if sr != C.SR else y


def features(path: str):
    y = clip(path)
    if y is None or len(y) < 2048:
        return None
    fr = np.lib.stride_tricks.sliding_window_view(y, 2048)[::512] * np.hanning(2048)
    p = np.abs(np.fft.rfft(fr, axis=1)) ** 2 + 1e-12
    band = p[:, BAND].sum(1) / p.sum(1)
    flat = np.exp(np.mean(np.log(p), 1)) / p.mean(1)
    return dict(spec=np.log10(p.mean(0)), rms_db=float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9)),
                flatness=float(np.median(flat)), band_share=float(band.mean()), band_cv=float(band.std() / (band.mean() + 1e-9)))


def analyze() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, rng = [], np.random.default_rng(0)
    for av in AVIARIES:
        det = pd.read_csv(C.BASE / "detections" / f"{av}_detections.csv")
        fla = det[det.Species == "Greater Flamingo"].groupby("File").Confidence.max()
        cr = pd.concat([pd.read_csv(C.APPR / f"new_approach/models/flamingo_seed{s}/clips_{av}.csv").set_index("file")["count"] for s in (0, 1, 2)], axis=1).median(1)
        index = {p.name: str(p) for p in (C.ROOT / "data/biodcase2026" / av).rglob("*.wav")}
        f = fla.reindex(cr.index).fillna(0)
        cls = {"empty-positive": cr.index[(f >= 0.3) & (cr < 0.3)], "calls": cr.index[(f >= 0.3) & (cr >= 3)], "negative": cr.index[f == 0]}
        spectra = {}
        for name, files in cls.items():
            pick = [index[x] for x in rng.permutation(np.asarray(files))[:N_PER] if x in index]
            with ProcessPoolExecutor(16) as pool:
                fe = [r for r in pool.map(features, pick, chunksize=8) if r is not None]
            spectra[name] = np.mean([r["spec"] for r in fe], 0)
            rows.append(dict(aviary=av, cls=name, available=len(files), share_of_clips=len(files) / len(cr), n=len(fe),
                             rms_db=np.median([r["rms_db"] for r in fe]), flatness=np.median([r["flatness"] for r in fe]),
                             band_share=np.median([r["band_share"] for r in fe]), band_cv=np.median([r["band_cv"] for r in fe])))
        np.savez(OUT / f"{av}_spectra.npz", freqs=FREQS, **{k.replace("-", "_"): v for k, v in spectra.items()})
        print(f"  {av}: " + ", ".join(f"{k} {len(v)}" for k, v in cls.items()), flush=True)
    t = pd.DataFrame(rows).round(4)
    t.to_csv(C.RESULTS / "flocknoise.csv", index=False)
    print(t.to_string(index=False))


TEXTURE_POOL = ("dev_aviary_2", "dev_aviary_4")    # not the calibration target (5) or holdout (6)


def _save(job):
    src, dst = job
    y = clip(src)
    if y is None:
        return False
    n = int(2.75 * C.SR)
    y = np.pad(y, (0, max(0, n - len(y))))[:n]
    sf.write(dst, y * (C.REF_RMS / (np.sqrt(np.mean(y ** 2)) + 1e-9)), C.SR)
    return True


def textures(n_per: int = 1500, pool: tuple = TEXTURE_POOL, folder: str = "flamingo") -> None:
    """real empty-positive clips (ARIA flamingo >= 0.3, CRNN < 0.3) as a flock-sound layer for the composer, RMS-normalised"""
    out = C.WORK / "texture" / folder
    out.mkdir(parents=True, exist_ok=True)
    rng, jobs = np.random.default_rng(1), []
    for av in pool:
        det = pd.read_csv(C.BASE / "detections" / f"{av}_detections.csv")
        fla = det[det.Species == "Greater Flamingo"].groupby("File").Confidence.max()
        cr = pd.concat([pd.read_csv(C.APPR / f"new_approach/models/flamingo_seed{s}/clips_{av}.csv").set_index("file")["count"] for s in (0, 1, 2)], axis=1).median(1)
        f = fla.reindex(cr.index).fillna(0)
        files = rng.permutation(np.asarray(cr.index[(f >= 0.3) & (cr < 0.3)]))[:n_per]
        index = {p.name: str(p) for p in (C.ROOT / "data/biodcase2026" / av).rglob("*.wav")}
        jobs += [(index[x], str(out / f"{av}__{x}")) for x in files if x in index]
    with ProcessPoolExecutor(16) as pool:
        ok = sum(pool.map(_save, jobs, chunksize=16))
    print(f"  {ok} texture clips -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["analyze", "textures", "textures_all"])
    {"analyze": analyze, "textures": textures, "textures_all": lambda: textures(1000, AVIARIES, "flamingo_all")}[ap.parse_args().step]()
