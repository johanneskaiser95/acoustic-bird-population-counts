#!/usr/bin/env python3
"""Source material for one species' synthetic set.

    download    every Xeno-Canto recording of the species -> <data>/xeno_canto/
    convert     -> 32 kHz mono wav
    filter      aria-inference over those recordings, 3 s windows / 50 % overlap;
                keep windows where the species is detected above conf_min       [GPU]
    snippets    isolated calls (merged windows, floor+12 dB / peak-12 dB,
                150 ms silence on both sides, 0.12-1.50 s)
    background  clips with no detection of the species, from all six dev
                aviaries, first 2.75 s tiled to 3.0 s

    ./prepare.py quelea download convert filter snippets background
"""
from __future__ import annotations
import json, os, random, subprocess, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np, pandas as pd, requests, soundfile as sf

from config import (BASE, CORPUS, FLOOR_DB, ISOLATION_S, N_BACKGROUND, PEAK_DB,
                    SEED, SNIP_MAX, SNIP_MIN, SPECIES, SR, ALL_DEV, VENV, env_key)

AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


# ---------------------------------------------------------------- download
def download(cfg: dict) -> None:
    out = cfg["data"] / "xeno_canto"; out.mkdir(parents=True, exist_ok=True)
    key = env_key("xeno_api_key")
    meta = out / "recordings.json"
    if meta.exists():
        recs = json.loads(meta.read_text())
    else:
        recs, page, pages = [], 1, 1
        while page <= pages:
            r = requests.get("https://xeno-canto.org/api/3/recordings",
                             params={"query": f'gen:{cfg["gen"]} sp:"{cfg["sp"]}"', "key": key, "page": page},
                             timeout=60)
            r.raise_for_status(); d = r.json()
            pages = int(d["numPages"]); recs += d["recordings"]; page += 1
        meta.write_text(json.dumps(recs, indent=1))
    print(f"{len(recs)} Aufnahmen gelistet", flush=True)
    for i, rec in enumerate(recs, 1):
        ext = Path(rec["file-name"]).suffix.lower() or ".mp3"
        dst = out / f"XC{rec['id']}{ext}"
        if dst.exists() and dst.stat().st_size > 0:
            continue
        url = rec["file"] if rec["file"].startswith("http") else "https:" + rec["file"]
        for _ in range(3):
            try:
                resp = requests.get(url, params={"key": key}, timeout=300, stream=True)
                if resp.status_code == 200:
                    tmp = dst.with_suffix(dst.suffix + ".part")
                    with open(tmp, "wb") as f:
                        for chunk in resp.iter_content(1 << 16):
                            f.write(chunk)
                    os.replace(tmp, dst); break
                print(f"  XC{rec['id']}: http {resp.status_code}", flush=True)
            except requests.RequestException as e:
                print(f"  XC{rec['id']}: {e}", flush=True)
            time.sleep(5)
        if i % 25 == 0 or i == len(recs):
            print(f"  [{i}/{len(recs)}]", flush=True)
        time.sleep(0.4)


def _ffmpeg(job):
    src, dst = job
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1",
                    "-ar", str(SR), "-sample_fmt", "s16", str(dst)], check=False)


def convert(cfg: dict) -> None:
    jobs = [(p, cfg["data"] / "xeno_canto_32k" / (p.stem + ".wav"))
            for p in sorted((cfg["data"] / "xeno_canto").glob("XC*")) if p.suffix.lower() in AUDIO_EXT]
    with ProcessPoolExecutor(16) as pool:
        list(pool.map(_ffmpeg, jobs))
    print(f"{len(jobs)} Dateien konvertiert", flush=True)


# ---------------------------------------------------------------- filter (GPU)
def _species_col(df: pd.DataFrame) -> pd.Series:
    """Detection CSVs carry either 'Common Name' or 'Scientific_Common Name'."""
    return df["Species"].astype(str).str.split("_").str[-1].str.strip().str.lower()


def filter_windows(cfg: dict) -> None:
    sys.path.insert(0, str(BASE))
    from run_baseline import gpu_env  # noqa: E402
    out = cfg["data"] / "detections.csv"
    (cfg["data"] / "logs").mkdir(parents=True, exist_ok=True)
    if not out.exists():
        subprocess.run([VENV / "bin/aria-inference", "detect",
                        "--input", cfg["data"] / "xeno_canto_32k", "--output", out,
                        "--model-dir", BASE / "models",
                        "--segment-length", "3.0", "--overlap", "1.5", "--min-confidence", "0.05"],
                       check=True, env=gpu_env(),
                       stdout=open(cfg["data"] / "logs/aria.txt", "w"), stderr=subprocess.STDOUT)
    df = pd.read_csv(out)
    fcol = "File name" if "File name" in df.columns else "File"
    keep = df[(_species_col(df) == cfg["aria"]) & (df["Confidence"] >= cfg["conf_min"])]
    keep = keep.rename(columns={fcol: "file", "Start (s)": "start", "End (s)": "end"})[["file", "start", "end", "Confidence"]]
    keep.to_csv(cfg["data"] / "windows.csv", index=False)
    print(f"{len(df)} Detektionen · {len(keep)} Fenster mit {cfg['common']} ≥ {cfg['conf_min']} "
          f"aus {keep.file.nunique()} von {df[fcol].nunique()} Aufnahmen", flush=True)


# ---------------------------------------------------------------- snippets
def envelope_regions(y: np.ndarray, sr: int, frame: float = 0.02, hop: float = 0.01,
                     floor_db: float = FLOOR_DB, peak_db: float = PEAK_DB,
                     isolation_s: float = ISOLATION_S):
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


def _fade(y: np.ndarray, sr: int, ms: float = 5.0) -> np.ndarray:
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
            rows.append({"path": str(dst.relative_to(Path(dst_dir).parents[0])),
                         "recording": path.stem, "duration": (b - a) / sr})
    return rows


def snippets(cfg: dict) -> None:
    dst = cfg["data"] / "snippets"; dst.mkdir(parents=True, exist_ok=True)
    win = pd.read_csv(cfg["data"] / "windows.csv")
    src = cfg["data"] / "xeno_canto_32k"
    env = {"floor_db": cfg.get("floor_db", FLOOR_DB), "peak_db": cfg.get("peak_db", PEAK_DB),
           "isolation_s": cfg.get("isolation_s", ISOLATION_S)}
    print(f"  Hüllkurve: Floor+{env['floor_db']:.0f} dB · Peak−{env['peak_db']:.0f} dB · "
          f"Isolation {env['isolation_s']:.2f} s", flush=True)
    jobs = [(f, list(zip(g.start, g.end)), str(src), str(dst), env) for f, g in win.groupby("file")]
    with ProcessPoolExecutor(16) as pool:
        rows = [r for rs in pool.map(_snip, jobs) for r in rs]
    pd.DataFrame(rows).to_csv(cfg["data"] / "snippets.csv", index=False)
    if rows:
        d = [r["duration"] for r in rows]
        print(f"{len(rows)} Schnipsel aus {len({r['recording'] for r in rows})} Aufnahmen · "
              f"Median {np.median(d):.2f} s", flush=True)
    else:
        print("KEINE Schnipsel -- conf_min senken", flush=True)


# ---------------------------------------------------------------- background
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
    y = y[: int(2.75 * sr)]                       # uniform real-audio length
    g = np.gcd(SR, sr)
    y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    need = 3 * SR
    y = np.tile(y, int(np.ceil(need / len(y))))[:need]   # 2.75 -> 3.0 s by wrap-around
    dst = Path(dst_dir) / f"{aviary}_{Path(name).stem}.wav"
    sf.write(dst, y, SR)
    return {"path": str(dst.relative_to(Path(dst_dir).parents[0])), "aviary": aviary, "file": name}


def background(cfg: dict) -> None:
    dst = cfg["data"] / "background"; dst.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    pool_files = []
    for av in ALL_DEV:
        det = pd.read_csv(BASE / "detections" / f"{av}_detections.csv")
        hit = set(det[_species_col(det) == cfg["aria"]].File)
        files = sorted({p.name for p in (CORPUS / av).rglob("*.wav")})
        free = [f for f in files if f not in hit]
        print(f"  {av}: {len(free)}/{len(files)} ohne {cfg['common']}", flush=True)
        pool_files += [(av, f, str(dst)) for f in free]
    picks = rng.sample(pool_files, min(N_BACKGROUND, len(pool_files)))
    with ProcessPoolExecutor(16) as pool:
        rows = [r for r in pool.map(_bg, picks) if r]
    pd.DataFrame(rows).to_csv(cfg["data"] / "background.csv", index=False)
    print(f"{len(rows)} Hintergrund-Clips", flush=True)


STEPS = {"download": download, "convert": convert, "filter": filter_windows,
         "snippets": snippets, "background": background}

if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in SPECIES:
        sys.exit(f"usage: prepare.py <{'|'.join(SPECIES)}> <step> [step ...]  steps: {', '.join(STEPS)}")
    cfg = SPECIES[sys.argv[1]]
    cfg["data"].mkdir(parents=True, exist_ok=True)
    for step in sys.argv[2:]:
        print(f"--- {sys.argv[1]} · {step} ---", flush=True)
        STEPS[step](cfg)
