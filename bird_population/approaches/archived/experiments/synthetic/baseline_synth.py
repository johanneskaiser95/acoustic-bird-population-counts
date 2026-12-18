#!/usr/bin/env python3
"""Run the official baseline's stages 1-3 on a split's virtual aviaries.

    ./baseline_synth.py <split> [--jobs 3]

detect     aria-inference per aviary          -> <data>/baseline/detections/<aviary>_detections.csv   [GPU]
normalize  column names for feature_builder
features   stage-2 features (detection statistics + acoustic indices) -> <data>/baseline/features.csv

Stage 4 (the estimator) is replaced by evaluate.py, which fits the same
one-parameter rate models on the dev aviaries and applies them to eval/test.
feature_builder.py is the baseline's own copy, patched to accept aviaries and
target species it does not know (FEATURE_ANY_AVIARY=1).
"""
from __future__ import annotations
import argparse, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from config import BASE, DATA, VENV, sub

sys.path.insert(0, str(BASE))
from run_baseline import gpu_env  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=list(DATA))
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    root = sub(a.split, "aviaries")
    out = sub(a.split, "baseline"); det = out / "detections"; det.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    env = gpu_env(); env["FEATURE_ANY_AVIARY"] = "1"
    avs = sorted(p.name for p in root.iterdir() if p.is_dir())
    avs.sort(key=lambda av: -sum(1 for _ in (root / av).rglob("*.wav")))

    def detect(av: str) -> str:
        o = det / f"{av}_detections.csv"
        if o.exists() and o.stat().st_size > 0:
            return f"[skip] {av}"
        subprocess.run([VENV / "bin/aria-inference", "detect", "--input", root / av, "--output", o,
                        "--model-dir", BASE / "models", "--min-confidence", "0.05"],
                       check=True, env=env, stdout=open(out / "logs" / f"aria_{av}.txt", "w"), stderr=subprocess.STDOUT)
        return f"done {av}"

    with ThreadPoolExecutor(a.jobs) as pool:
        for msg in pool.map(detect, avs):
            print(msg, flush=True)
    subprocess.run([VENV / "bin/python", BASE / "scripts/normalize_detections.py", det], check=True, env=env)
    subprocess.run([VENV / "bin/python", BASE / "repo/feature_builder.py",
                    "--detections-dir", det, "--aviary-csv", root / "ground_truth.csv",
                    "--aviary-config", root / "aviary_config.json", "--audio-root", root,
                    "--device", "cuda", "--workers", "16", "--output", out / "features.csv"],
                   check=True, env=env, stdout=open(out / "logs/features.txt", "w"), stderr=subprocess.STDOUT)
    print(f"features -> {out / 'features.csv'}", flush=True)


if __name__ == "__main__":
    main()
