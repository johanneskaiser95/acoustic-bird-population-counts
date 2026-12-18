#!/usr/bin/env python3
"""Baseline on the six main-target eval aviaries: features from the eval
detections, then the dev-fitted coefficient models applied and scored.

Detection itself is run_baseline.py --aviaries eval_aviary_...; this picks up
from its CSVs. feature_builder.py wants a directory holding only the aviaries
listed in the ground-truth CSV it is given, so the eval CSVs are exposed through
a symlink directory rather than mixed with the dev ones.
"""
from __future__ import annotations
import os, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_baseline import DATA, HERE, VENV, WORKERS, gpu_env, run  # noqa: E402

EVAL = [f"eval_aviary_{i}" for i in (1, 2, 4, 6, 7, 8)]
DET_EVAL = HERE / "detections_eval"
FEATURES_EVAL = HERE / "features/stage2_features_eval.csv"


def main() -> None:
    env = gpu_env()
    DET_EVAL.mkdir(exist_ok=True)
    for av in EVAL:
        src, dst = HERE / f"detections/{av}_detections.csv", DET_EVAL / f"{av}_detections.csv"
        if not src.exists():
            sys.exit(f"missing {src}")
        if not dst.exists():
            dst.symlink_to(src)
    run([VENV / "bin/python", HERE / "scripts/normalize_detections.py", DET_EVAL], env)
    if not FEATURES_EVAL.exists():
        run([VENV / "bin/python", HERE / "repo/feature_builder.py",
             "--detections-dir", DET_EVAL,
             "--aviary-csv", HERE / "repo/eval_ground_truth.csv",
             "--aviary-config", HERE / "repo/eval_aviary_config.json",
             "--audio-root", DATA, "--device", "cuda", "--workers", str(WORKERS),
             "--output", FEATURES_EVAL], env, log=HERE / "results/log_features_eval.txt")
    run([VENV / "bin/python", HERE / "predict_eval.py",
         "--dev", HERE / "features/stage2_features_aria.csv",
         "--eval", FEATURES_EVAL, "--out", HERE / "results/eval_predictions.csv"], env)


if __name__ == "__main__":
    main()
