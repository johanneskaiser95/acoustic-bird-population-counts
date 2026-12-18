#!/usr/bin/env python3
"""Turn one split's raw portal downloads into mixing material.

    ./prepare.py <split> <step> [step ...]     steps: convert filter snippets background

convert     raw/<species>/* -> wav32/<species>/*.wav (32 kHz mono)
filter      aria-inference over wav32 (3 s windows, 50 % overlap); keep windows
            where the species itself is detected >= 0.9                     [GPU]
snippets    isolated calls 0.12-1.50 s from those windows, RMS envelope,
            per-regime thresholds (chorus species chatter continuously and
            starve under the strict flamingo settings, measured on the quelea)
background  corpus clips from the split's own aviaries in which the species was
            not detected (baseline detections), 2.75 s tiled to 3.0 s

Same recipe as approaches/archived/crnn_r1/prepare.py; only the layout is per split.
"""
from __future__ import annotations
import random, subprocess, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np, pandas as pd, soundfile as sf

from config import BACKGROUND_AVIARIES, BASE, CORPUS, DATA, SEED, SPECIES, SR, VENV

sys.path.insert(0, str(BASE))
AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".3gp", ".aac", ".mp4", ".wma", ".opus", ".webm")
SNIP_MIN, SNIP_MAX = 0.12, 1.50
CONF_MIN = 0.9
ENVELOPE = {"chorus": dict(floor_db=6.0, peak_db=20.0, isolation_s=0.05),
            "flock":  dict(floor_db=6.0, peak_db=20.0, isolation_s=0.05),
            "sparse": dict(floor_db=12.0, peak_db=12.0, isolation_s=0.15)}
N_BACKGROUND = 4000


def _ffmpeg(job):
    src, dst = job
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(SR),
                    "-sample_fmt", "s16", str(dst)], check=False)


def convert(split: str) -> None:
    jobs = []
    for name in SPECIES:
        for p in sorted((DATA[split] / "raw" / name).glob("*")):
            if p.suffix.lower() in AUDIO_EXT:
                jobs.append((p, DATA[split] / "wav32" / name / (p.stem + ".wav")))
    with ProcessPoolExecutor(16) as pool:
        list(pool.map(_ffmpeg, jobs))
    print(f"{len(jobs)} Dateien konvertiert", flush=True)


def _species_col(df: pd.DataFrame) -> pd.Series:
    return df["Species"].astype(str).str.split("_").str[-1].str.strip().str.lower()


def filter_windows(split: str) -> None:
    from run_baseline import gpu_env  # noqa: E402
    out = DATA[split] / "detections.csv"
    (DATA[split] / "logs").mkdir(parents=True, exist_ok=True)
    if not out.exists():
        subprocess.run([VENV / "bin/aria-inference", "detect",
                        "--input", DATA[split] / "wav32", "--output", out,
                        "--model-dir", BASE / "models",
                        "--segment-length", "3.0", "--overlap", "1.5", "--min-confidence", "0.05"],
                       check=True, env=gpu_env(),
                       stdout=open(DATA[split] / "logs/aria.txt", "w"), stderr=subprocess.STDOUT)
    df = pd.read_csv(out)
    fcol = "File name" if "File name" in df.columns else "File"
    # aria writes bare file names; XC/iNat/OBS ids are unique, so the name says which species dir it came from
    owner = {p.name: name for name in SPECIES for p in (DATA[split] / "wav32" / name).glob("*.wav")}
    df["species_dir"] = df[fcol].astype(str).map(lambda s: owner.get(Path(s).name, ""))
    sp = _species_col(df)
    for name, cfg in SPECIES.items():
        if not (DATA[split] / "wav32" / name).is_dir():
            continue
        keep = df[(df.species_dir == name) & (sp == cfg["aria"]) & (df["Confidence"] >= CONF_MIN)]
        keep = keep.rename(columns={fcol: "file", "Start (s)": "start", "End (s)": "end"})[["file", "start", "end", "Confidence"]]
        keep["file"] = keep.file.map(lambda s: Path(s).name)
        keep.to_csv(DATA[split] / "wav32" / name / "windows.csv", index=False)
        n_rec = df[df.species_dir == name][fcol].nunique()
        print(f"  {name:14s} {len(keep):6d} Fenster ≥ {CONF_MIN} aus {keep.file.nunique()}/{n_rec} Aufnahmen", flush=True)


def envelope_regions(y, sr, floor_db, peak_db, isolation_s, frame=0.02, hop=0.01):
    n, h = int(frame * sr), int(hop * sr)
    if len(y) < n:
        return []
    fr = np.lib.stride_tricks.sliding_window_view(y, n)[::h]
    rms = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)
    thr = max(np.percentile(rms, 20) + floor_db, rms.max() - peak_db)
    act = rms > thr
    regs, i = [], 0
    while i < len(act):
        if act[i]:
            j = i
            while j < len(act) and act[j]:
                j += 1
            regs.append([i, j]); i = j
        else:
            i += 1
    merged = []
    for r in regs:
        if merged and (r[0] - merged[-1][1]) * hop < 0.05:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    iso = int(round(isolation_s / hop))
    out = []
    for a, b in merged:
        if iso and (a < iso or b + iso > len(act) or act[max(a - iso, 0):a].any() or act[b:b + iso].any()):
            continue
        s, e = max(a * h - h, 0), min(b * h + n + h, len(y))
        if SNIP_MIN <= (e - s) / sr <= SNIP_MAX:
            out.append((s, e))
    return out


def _fade(y, sr, ms=5.0):
    k = min(int(sr * ms / 1000), len(y) // 2)
    if k > 0:
        ramp = np.linspace(0, 1, k, dtype=np.float32)
        y = y.copy(); y[:k] *= ramp; y[-k:] *= ramp[::-1]
    return y


def _merge(spans):
    out = []
    for s, e in sorted(set(spans)):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _snip(job):
    warnings.filterwarnings("ignore")
    file, spans, src_dir, dst_dir, env = job
    path = Path(src_dir) / file
    if not path.exists():
        return []
    y, sr = sf.read(path, dtype="float32")
    if y.ndim == 2:
        y = y.mean(1)
    rows = []
    for s, e in _merge(spans):
        seg = y[int(s * sr):int(e * sr)]
        for a, b in envelope_regions(seg, sr, **env):
            dst = Path(dst_dir) / f"{path.stem}_{int(s*1000):07d}_{a}.wav"
            sf.write(dst, _fade(seg[a:b], sr), sr)
            rows.append({"path": str(dst.relative_to(Path(dst_dir).parents[1])), "recording": path.stem,
                         "duration": (b - a) / sr})
    return rows


def snippets(split: str) -> None:
    for name, cfg in SPECIES.items():
        src = DATA[split] / "wav32" / name
        if not (src / "windows.csv").exists():
            continue
        dst = DATA[split] / "snippets" / name; dst.mkdir(parents=True, exist_ok=True)
        win = pd.read_csv(src / "windows.csv")
        env = ENVELOPE[cfg["regime"]]
        jobs = [(f, list(zip(g.start, g.end)), str(src), str(dst), env) for f, g in win.groupby("file")]
        with ProcessPoolExecutor(16) as pool:
            rows = [r for rs in pool.map(_snip, jobs) for r in rs]
        pd.DataFrame(rows, columns=["path", "recording", "duration"]).to_csv(dst / "snippets.csv", index=False)
        d = [r["duration"] for r in rows]
        print(f"  {name:14s} {len(rows):6d} Schnipsel aus {len({r['recording'] for r in rows}):4d} Aufnahmen"
              + (f" · Median {np.median(d):.2f} s" if d else "  -- KEINE"), flush=True)


def _bg(job):
    from scipy.signal import resample_poly
    aviary, name, dst_dir = job
    src = next((CORPUS / aviary).rglob(name), None)
    if src is None:
        return None
    try:
        y, sr = sf.read(src, dtype="float32")
    except Exception:
        return None
    if y.ndim == 2:
        y = y.mean(1)
    y = y[: int(2.75 * sr)]
    g = np.gcd(SR, sr)
    y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    need = 3 * SR
    y = np.tile(y, int(np.ceil(need / len(y))))[:need]
    dst = Path(dst_dir) / f"{aviary}_{Path(name).stem}.wav"
    sf.write(dst, y, SR)
    return {"path": str(dst.relative_to(Path(dst_dir).parent)), "aviary": aviary, "file": name}


def background(split: str) -> None:
    """One shared pool per split, tagged with every species detected in each clip,
    so a species' mix can exclude clips that already contain it."""
    dst = DATA[split] / "background"; dst.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    pool_files, present = [], {}
    for av in BACKGROUND_AVIARIES[split]:
        detp = BASE / "detections" / f"{av}_detections.csv"
        if not detp.exists():
            print(f"  {av}: keine Baseline-Detektionen, übersprungen", flush=True); continue
        det = pd.read_csv(detp)
        fcol = "File" if "File" in det.columns else "File name"
        sp = _species_col(det)
        for f, g in sp.groupby(det[fcol].map(lambda s: Path(str(s)).name)):
            present[f"{av}_{Path(f).stem}"] = ";".join(sorted(set(g)))
        files = sorted({p.name for p in (CORPUS / av).rglob("*.wav")})
        pool_files += [(av, f, str(dst)) for f in files]
        print(f"  {av}: {len(files)} Clips", flush=True)
    picks = rng.sample(pool_files, min(N_BACKGROUND, len(pool_files)))
    with ProcessPoolExecutor(16) as pool:
        rows = [r for r in pool.map(_bg, picks) if r]
    for r in rows:
        r["species_present"] = present.get(f"{r['aviary']}_{Path(r['file']).stem}", "")
    pd.DataFrame(rows).to_csv(dst / "background.csv", index=False)
    print(f"{len(rows)} Hintergrund-Clips", flush=True)


STEPS = {"convert": convert, "filter": filter_windows, "snippets": snippets, "background": background}

if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in DATA:
        sys.exit(f"usage: prepare.py <{'|'.join(DATA)}> <step> [step ...]  steps: {', '.join(STEPS)}")
    for step in sys.argv[2:]:
        print(f"--- {sys.argv[1]} · {step} ---", flush=True)
        STEPS[step](sys.argv[1])
