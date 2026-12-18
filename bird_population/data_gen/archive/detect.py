#!/usr/bin/env python3
"""Does the challenge detector (ARIA = BirdNET + PERCH + fusion, the baseline's stage 1) hear the generated calls
as the species they were generated for?

    $PY detect.py build                -> data/data_gen/detect/<cond>/<version>/<species>__<file>.wav
    $PY detect.py aria [--jobs 3]      -> data/data_gen/detect/aria/<cond>_<version>.csv            [GPU]
    $PY detect.py score                -> results/detector.csv

Every call sits in a corpus-length clip (2.75 s), at 0.6 s:
    clean    on faint white noise (-60 dB re call)
    aviary   on a dev-aviary clip in which ARIA heard no target species, 6 dB below the call;
             clip i gets the same background in every version, so versions are paired
Scored: detection rate (target confidence >= 0.3, ARIA's default threshold), mean target confidence (0 if the
target is not among ARIA's top 3), and top-1 = target is ARIA's best species for the clip.
"""
from __future__ import annotations
import argparse, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, soundfile as sf
import config as C

sys.path.insert(0, str(C.BASE))
from run_baseline import gpu_env  # noqa: E402

CLIP = int(2.75 * C.SR)
ONSET = int(0.6 * C.SR)
COND = ("clean", "aviary")
OUT = C.WORK / "detect"
THR = 0.3


def backgrounds() -> list[np.ndarray]:
    b = pd.read_csv(C.XC / "background/background.csv")
    targets = "|".join(C.SPECIES[s].lower() for s in C.TARGET)
    b = b[~b.species_present.fillna("").str.lower().str.contains(targets)].sample(400, random_state=0)
    out = []
    for p in b.path:
        y, _ = sf.read(C.XC / p, dtype="float32")
        y = np.resize(y if y.ndim == 1 else y.mean(1), CLIP)
        out.append(y * (C.REF_RMS * 10 ** (-6 / 20) / (np.sqrt(np.mean(y ** 2)) + 1e-9)))
    return out


def build() -> None:
    bg, rng = backgrounds(), np.random.default_rng(0)
    noise = rng.standard_normal(CLIP).astype(np.float32) * C.REF_RMS * 1e-3
    for vdir in sorted((C.WORK / "gen/test").iterdir()):
        if not vdir.is_dir():
            continue
        for f in sorted(vdir.rglob("*.wav")):
            y, _ = sf.read(f, dtype="float32")
            i = int(f.stem.split("_")[-1]) + (1000 if f.stem.startswith("inat") else 0)
            for cond in COND:
                x = (noise if cond == "clean" else bg[i % len(bg)]).copy()
                n = min(len(y), CLIP - ONSET)
                x[ONSET:ONSET + n] += y[:n]
                p = OUT / cond / vdir.name / f"{f.parent.name}__{f.stem}.wav"
                p.parent.mkdir(parents=True, exist_ok=True)
                sf.write(p, np.clip(x, -1, 1), C.SR)
        print(f"  {vdir.name}", flush=True)


def aria(jobs: int) -> None:
    env = gpu_env(); env.pop("CUDA_VISIBLE_DEVICES", None)
    (OUT / "aria").mkdir(parents=True, exist_ok=True)
    todo = [(c, v.name) for c in COND for v in sorted((OUT / c).iterdir())]

    def one(cv):
        c, v = cv
        o = OUT / "aria" / f"{c}_{v}.csv"
        if o.exists() and o.stat().st_size > 0:
            return f"[skip] {o.name}"
        subprocess.run([C.VENV / "bin/aria-inference", "detect", "--input", OUT / c / v, "--output", o,
                        "--model-dir", C.BASE / "models", "--min-confidence", "0.05"], check=True, env=env,
                       stdout=open(OUT / "aria" / f"{c}_{v}.log", "w"), stderr=subprocess.STDOUT)
        return f"done {o.name}"

    with ThreadPoolExecutor(jobs) as pool:
        for m in pool.map(one, todo):
            print(m, flush=True)


def per_clip(cond: str, version: str) -> pd.DataFrame:
    files = sorted((OUT / cond / version).glob("*.wav"))
    d = pd.read_csv(OUT / "aria" / f"{cond}_{version}.csv")
    d["file"] = d["File name"].map(lambda s: s.split("/")[-1])
    rows = []
    for f in files:
        sp = f.name.split("__")[0]
        g = d[d.file == f.name]
        tgt = g[g.Species == C.SPECIES[sp]].Confidence
        rows.append(dict(file=f.name, species=sp, source="inat" if "__inat" in f.name else "xc",
                         conf=float(tgt.max()) if len(tgt) else 0.0,
                         top1=bool(len(g)) and g.loc[g.Confidence.idxmax(), "Species"] == C.SPECIES[sp]))
    return pd.DataFrame(rows).assign(cond=cond, version=version)


def score() -> pd.DataFrame:
    p = pd.concat([per_clip(c, v.name) for c in COND for v in sorted((OUT / c).iterdir())])
    p.to_csv(C.RESULTS / "detector_clips.csv", index=False)
    s = (p.assign(det=p.conf >= THR).groupby(["cond", "version", "species", "source"])
         .agg(n=("conf", "size"), det_rate=("det", "mean"), mean_conf=("conf", "mean"), top1=("top1", "mean"))
         .round(3).reset_index())
    C.RESULTS.mkdir(exist_ok=True)
    s.to_csv(C.RESULTS / "detector.csv", index=False)
    print(s.pivot_table(index=["species", "source", "version"], columns="cond", values="det_rate").to_string())
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "aria", "score"])
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    {"build": build, "aria": lambda: aria(a.jobs), "score": score}[a.step]()
