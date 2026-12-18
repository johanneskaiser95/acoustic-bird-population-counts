#!/usr/bin/env python3
"""Reproduce the BioDCASE 2026 Task-6 baseline end to end, from raw audio.

    detect (aria-inference, GPU) -> normalize -> stage-2 features (GPU) -> estimator

Each step skips work whose output already exists, so a re-run only rebuilds
what is missing; --recompute forces everything.

The venv is external on purpose: aria-inference needs a CUDA stack patched for
sm_120 (see scripts/apply_gpu_patches.py and scripts/setup_cuda_env.sh), and
that environment already exists next door. Point BASELINE_VENV elsewhere to
use your own.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("BIODCASE_DATA", HERE.parents[1] / "data/biodcase2026"))
VENV = Path(os.environ.get("BASELINE_VENV", "/home/johannes/projects/birds_counting/.venv"))

DET_DIR = HERE / "detections"
FEATURES = HERE / "features/stage2_features_aria.csv"
RESULTS = HERE / "results"
ESTIMATES = RESULTS / "estimates_aria.txt"

# Longest first: with fewer jobs than aviaries this keeps the tail short.
AVIARIES = ["dev_aviary_4", "dev_aviary_6", "dev_aviary_2",
            "dev_aviary_5", "dev_aviary_1", "dev_aviary_3"]
MIN_CONFIDENCE = 0.05  # detection floor, as in the baseline notebook
WORKERS = 16           # feature builder: parallel acoustic-index extraction

# sm_120: the cuDNN autotuner finds no config for some PERCH convs; the
# non-strict picker falls back to a default algorithm instead of aborting.
XLA_FLAGS = "--xla_gpu_strict_conv_algorithm_picker=false"


def gpu_env() -> dict:
    ld = subprocess.run(
        f'source {HERE}/scripts/setup_cuda_env.sh && printf %s "$LD_LIBRARY_PATH"',
        shell=True, executable="/bin/bash", capture_output=True, text=True,
        check=True, env={**os.environ, "BASELINE_VENV": str(VENV)},
    ).stdout
    return {**os.environ, "LD_LIBRARY_PATH": ld, "XLA_FLAGS": XLA_FLAGS,
            # aria-inference has no batching: one file at a time, BirdNET on CPU
            # (tflite), PERCH + fusion on GPU. Several aviaries therefore run as
            # concurrent processes -- but only if TF stops grabbing the whole
            # card up front, hence allow_growth.
            "TF_FORCE_GPU_ALLOW_GROWTH": "true"}


def run(cmd, env, log=None):
    print(">", " ".join(str(c) for c in cmd), flush=True)
    if log:
        with open(log, "w") as f:
            subprocess.run(cmd, check=True, env=env, stdout=f, stderr=subprocess.STDOUT)
    else:
        subprocess.run(cmd, check=True, env=env)


def rows(path: Path) -> int:
    with open(path) as f:
        return sum(1 for _ in f) - 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true", help="ignore existing outputs")
    ap.add_argument("--steps", default="1234", help="subset of steps to run, e.g. '34'")
    ap.add_argument("--jobs", type=int, default=3, help="aviaries detected in parallel")
    ap.add_argument("--aviaries", default=None,
                    help="comma-separated aviary ids; default: the six dev aviaries")
    args = ap.parse_args()

    aviaries = args.aviaries.split(",") if args.aviaries else AVIARIES
    env = gpu_env()
    print(f"data   : {DATA}\nvenv   : {VENV}\ncuda   : {env['LD_LIBRARY_PATH'].split(':')[0]} ...\n")

    # Step 1 - detection: BirdNET + PERCH v2 + fusion ensemble, one CSV per aviary.
    # aria-inference writes its CSV only after the last file, so a killed run
    # loses that aviary entirely -- there is no partial output to resume from.
    if "1" in args.steps:
        def detect(av: str) -> str:
            out = DET_DIR / f"{av}_detections.csv"
            if not args.recompute and out.exists() and out.stat().st_size > 0:
                return f"[skip] {out.name} ({rows(out)} detections)"
            run([VENV / "bin/aria-inference", "detect",
                 "--input", DATA / av, "--output", out,
                 "--model-dir", HERE / "models",
                 "--min-confidence", str(MIN_CONFIDENCE)],
                env, log=RESULTS / f"log_aria_{av}.txt")
            return f"done {av} -> {rows(out)} detections"

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for msg in pool.map(detect, aviaries):
                print(msg, flush=True)

    # Step 2 - aria writes "File name,Start (s),..."; feature_builder wants
    # "File,Segment,Start,...,Status". Without this it yields 0 rows.
    if "2" in args.steps:
        run([VENV / "bin/python", HERE / "scripts/normalize_detections.py", DET_DIR], env)

    # Step 3 - stage-2 features: detection statistics + scikit-maad acoustic indices.
    if "3" in args.steps:
        if not args.recompute and FEATURES.exists() and FEATURES.stat().st_size > 0:
            print(f"[skip] {FEATURES.name} ({FEATURES.stat().st_size // 1024} KB)")
        else:
            run([VENV / "bin/python", HERE / "repo/feature_builder.py",
                 "--detections-dir", DET_DIR,
                 "--aviary-csv", HERE / "repo/ground_truth.csv",
                 "--aviary-config", HERE / "repo/aviary_config.json",
                 "--audio-root", DATA,
                 "--device", "cuda", "--workers", str(WORKERS),
                 "--output", FEATURES],
                env, log=RESULTS / "log_features_aria.txt")

    # Step 4 - estimator: leave-one-out CV over the dev aviaries.
    if "4" in args.steps:
        out = subprocess.run([VENV / "bin/python", HERE / "repo/estimator.py",
                              "--features", FEATURES],
                             check=True, capture_output=True, text=True, env=env).stdout
        ESTIMATES.write_text(out)
        print(out)


if __name__ == "__main__":
    sys.exit(main())
