#!/usr/bin/env python3
"""Source material for the synthetic set of Yang et al. (rank 1), in four steps:

  convert     Xeno-Canto downloads (flamingo + interference) -> 32 kHz mono wav
  filter      aria-inference (BirdNET + PERCH v2) over the flamingo recordings in
              3 s windows, 50 % overlap; keep windows with Greater Flamingo >= 0.9   [GPU]
  snippets    isolated calls 0.12-1.50 s from the kept windows (flamingo) and from
              the interference recordings, via RMS envelope + adaptive threshold
  background  flamingo-free dev-aviary clips (no Greater Flamingo row in the
              baseline's ARIA detections) -> 32 kHz, tiled from 2.75 s to 3.0 s

Choices the report leaves open, fixed here: the envelope threshold (20th-percentile
floor + 6 dB, at least peak - 20 dB, 20 ms frames, gaps < 50 ms merged); interference
species = the dev aviaries' own non-target residents; background from all six dev
aviaries, tiled rather than zero-padded because the corpus files are 2.75 s long.
"""
from __future__ import annotations
import argparse, json, os, random, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
SYN = ROOT / "data/synthetic_flamingo"
BASE = HERE.parent / "baseline"
sys.path.insert(0, str(BASE))
SR = 32000
SNIP_MIN, SNIP_MAX = 0.12, 1.50
CONF_MIN = 0.9
# SYN_VARIANT=v2 selects the isolated-call extraction (merged windows, stricter
# threshold, silence on both sides) and suffixes every derived file with _v2.
VARIANT = os.environ.get("SYN_VARIANT", "")
SFX = f"_{VARIANT}" if VARIANT else ""
STRICT = VARIANT == "v2"
FLOOR_DB, PEAK_DB, ISOLATION_S = (12.0, 12.0, 0.15) if STRICT else (6.0, 20.0, 0.0)
N_BACKGROUND = 4000
SEED = 0


# ---------------------------------------------------------------- convert
def _ffmpeg(src_dst):
    src, dst = src_dst
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(SR),
                    "-sample_fmt", "s16", str(dst)], check=False)


def convert() -> None:
    jobs = []
    for src in sorted((SYN / "xeno_canto").glob("XC*")):
        if src.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg", ".m4a"):
            jobs.append((src, SYN / "xeno_canto_32k" / (src.stem + ".wav")))
    for src in sorted((SYN / "xeno_canto_interference").rglob("XC*")):
        if src.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg", ".m4a"):
            jobs.append((src, SYN / "xeno_canto_interference_32k" / src.parent.name / (src.stem + ".wav")))
    with ProcessPoolExecutor(16) as pool:
        list(pool.map(_ffmpeg, jobs))
    print(f"converted {len(jobs)} files")


# ---------------------------------------------------------------- filter (GPU)
def filter_windows() -> None:
    from run_baseline import VENV, gpu_env
    out = SYN / "xc_flamingo_detections.csv"
    if not out.exists():
        subprocess.run([VENV / "bin/aria-inference", "detect", "--input", SYN / "xeno_canto_32k",
                        "--output", out, "--model-dir", BASE / "models",
                        "--segment-length", "3.0", "--overlap", "1.5", "--min-confidence", "0.05"],
                       check=True, env=gpu_env(), stdout=open(HERE / "results/log_aria_xc.txt", "w"),
                       stderr=subprocess.STDOUT)
    df = pd.read_csv(out)
    keep = df[(df["Species"].str.lower() == "greater flamingo") & (df["Confidence"] >= CONF_MIN)]
    keep = keep.rename(columns={"File name": "file", "Start (s)": "start", "End (s)": "end"})[["file", "start", "end", "Confidence"]]
    keep.to_csv(SYN / "xc_flamingo_windows.csv", index=False)
    print(f"{len(df)} detections, {len(keep)} windows with Greater Flamingo >= {CONF_MIN} "
          f"from {keep.file.nunique()} of {df['File name'].nunique()} recordings")


# ---------------------------------------------------------------- snippets
def envelope_regions(y: np.ndarray, sr: int, frame: float = 0.02, hop: float = 0.01) -> list[tuple[int, int]]:
    n, h = int(frame * sr), int(hop * sr)
    if len(y) < n:
        return []
    frames = np.lib.stride_tricks.sliding_window_view(y, n)[::h]
    rms_db = 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-9)
    floor, peak = np.percentile(rms_db, 20), rms_db.max()
    thr = max(floor + FLOOR_DB, peak - PEAK_DB)
    active = rms_db > thr
    regions, i = [], 0
    while i < len(active):
        if active[i]:
            j = i
            while j < len(active) and active[j]:
                j += 1
            regions.append([i, j]); i = j
        else:
            i += 1
    merged = []
    for r in regions:  # merge gaps shorter than 50 ms
        if merged and (r[0] - merged[-1][1]) * hop < 0.05:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    out = []
    iso = int(round(ISOLATION_S / hop))
    for a, b in merged:
        if iso and (active[max(a - iso, 0):a].any() or active[b:b + iso].any() or a < iso or b + iso > len(active)):
            continue  # not isolated: something else within ISOLATION_S on either side
        s, e = max(a * h - h, 0), min(b * h + n + h, len(y))
        if SNIP_MIN <= (e - s) / sr <= SNIP_MAX:
            out.append((s, e))
    return out


def _fade(y: np.ndarray, sr: int, ms: float = 5.0) -> np.ndarray:
    k = min(int(sr * ms / 1000), len(y) // 2)
    if k > 0:
        ramp = np.linspace(0, 1, k, dtype=np.float32)
        y = y.copy(); y[:k] *= ramp; y[-k:] *= ramp[::-1]
    return y


def _merge(windows) -> list[list[float]]:
    """Overlapping kept windows -> disjoint regions, so a call is cut once, not twice."""
    out = []
    for s, e in sorted(set(windows)):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _snip_flamingo(item):
    file, windows = item
    path = SYN / "xeno_canto_32k" / file
    if not path.exists():
        return []
    y, sr = sf.read(path, dtype="float32")
    rows = []
    spans = _merge(windows) if STRICT else sorted(set(windows))
    for k, (s, e) in enumerate(spans):
        seg = y[int(s * sr):int(e * sr)]
        for a, b in envelope_regions(seg, sr):
            dst = SYN / f"snippets/flamingo{SFX}" / f"{path.stem}_{int(s*1000):07d}_{a}.wav"
            sf.write(dst, _fade(seg[a:b], sr), sr)
            rows.append({"path": str(dst.relative_to(SYN)), "recording": path.stem, "duration": (b - a) / sr})
    return rows


def _snip_interference(path: Path):
    y, sr = sf.read(path, dtype="float32")
    rows = []
    for a, b in envelope_regions(y, sr):
        dst = SYN / f"snippets/interference{SFX}" / path.parent.name / f"{path.stem}_{a}.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(dst, _fade(y[a:b], sr), sr)
        rows.append({"path": str(dst.relative_to(SYN)), "recording": path.stem, "species": path.parent.name, "duration": (b - a) / sr})
    return rows


def snippets() -> None:
    (SYN / f"snippets/flamingo{SFX}").mkdir(parents=True, exist_ok=True)
    win = pd.read_csv(SYN / "xc_flamingo_windows.csv")
    items = [(f, list(zip(g.start, g.end))) for f, g in win.groupby("file")]
    with ProcessPoolExecutor(16) as pool:
        fl = [r for rows in pool.map(_snip_flamingo, items) for r in rows]
    pd.DataFrame(fl).to_csv(SYN / f"snippets_flamingo{SFX}.csv", index=False)
    print(f"flamingo snippets: {len(fl)} from {len({r['recording'] for r in fl})} recordings; "
          f"median {np.median([r['duration'] for r in fl]):.2f} s")
    files = sorted((SYN / "xeno_canto_interference_32k").rglob("*.wav"))
    with ProcessPoolExecutor(16) as pool:
        it = [r for rows in pool.map(_snip_interference, files) for r in rows]
    pd.DataFrame(it).to_csv(SYN / f"snippets_interference{SFX}.csv", index=False)
    print(f"interference snippets: {len(it)} from {len(files)} recordings, {len({r['species'] for r in it})} species")


# ---------------------------------------------------------------- background
def _bg(item):
    from scipy.signal import resample_poly
    aviary, name = item
    src = next((ROOT / "data/biodcase2026" / aviary).rglob(name), None)
    if src is None:
        return None
    y, sr = sf.read(src, dtype="float32")
    if y.ndim == 2:
        y = y.mean(1)
    y = y[: int(2.75 * sr)]                      # uniform real-audio length (dev_aviary_2 is 5.25 s)
    y = resample_poly(y, SR // np.gcd(SR, sr), sr // np.gcd(SR, sr)).astype(np.float32)
    need = 3 * SR
    y = np.tile(y, int(np.ceil(need / len(y))))[:need]  # 2.75 -> 3.0 s by wrap-around, not silence
    dst = SYN / "background" / f"{aviary}_{Path(name).stem}.wav"
    sf.write(dst, y, SR)
    return {"path": str(dst.relative_to(SYN)), "aviary": aviary, "file": name}


def background() -> None:
    (SYN / "background").mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    pool_files = []
    for av in [f"dev_aviary_{i}" for i in range(1, 7)]:
        det = pd.read_csv(BASE / "detections" / f"{av}_detections.csv")
        flam = set(det[det.Species.str.lower() == "greater flamingo"].File)
        all_files = sorted({p.name for p in (ROOT / "data/biodcase2026" / av).rglob("*.wav")})
        free = [f for f in all_files if f not in flam]
        print(f"  {av}: {len(free)}/{len(all_files)} flamingo-free clips")
        pool_files += [(av, f) for f in free]
    picks = rng.sample(pool_files, N_BACKGROUND)
    with ProcessPoolExecutor(16) as pool:
        rows = [r for r in pool.map(_bg, picks) if r]
    pd.DataFrame(rows).to_csv(SYN / "background.csv", index=False)
    print(f"background clips: {len(rows)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["convert", "filter", "snippets", "background"])
    a = ap.parse_args()
    {"convert": convert, "filter": filter_windows, "snippets": snippets, "background": background}[a.step]()
