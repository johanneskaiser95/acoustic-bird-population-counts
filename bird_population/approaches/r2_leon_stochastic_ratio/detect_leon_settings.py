#!/usr/bin/env python3
"""ARIA on the two flamingo eval aviaries with the settings of the rank-2
submission (upstream README): 67-species whitelist from eval_species_list.csv,
min-confidence 0.3, T = 1.8, top-k 3. Only 39 of the 67 are ZooCustom labels;
the whitelist's effect is mainly dropping Phoenicopterus chilensis / ruber.
Then features + fCWR for these detections -> features_leon/stage2_features_<split>.csv.
`dev` runs the same settings over the four flamingo dev aviaries, so that a
calibration and its eval features come from one and the same detector.
"""
from __future__ import annotations
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "baseline"
sys.path.insert(0, str(BASE))
from run_baseline import DATA, VENV, WORKERS, gpu_env, run, rows  # noqa: E402

SPLITS = {  # split -> (aviaries, detections dir, ground truth, aviary config)
    "eval": (["eval_aviary_8", "eval_aviary_4"], HERE / "detections_leon", "eval_ground_truth.csv", "eval_aviary_config.json"),
    "dev": (["dev_aviary_4", "dev_aviary_6", "dev_aviary_2", "dev_aviary_5"], HERE / "detections_leon_dev", "ground_truth.csv", "aviary_config.json"),
}
FEAT = HERE / "features_leon"


def main(split: str = "eval") -> None:
    AVIARIES, DET, gt, cfg = SPLITS[split]
    env = gpu_env(); DET.mkdir(exist_ok=True); FEAT.mkdir(exist_ok=True)

    def detect(av: str) -> str:
        out = DET / f"{av}_detections.csv"
        if out.exists() and out.stat().st_size > 0:
            return f"[skip] {out.name} ({rows(out)})"
        run([VENV / "bin/aria-inference", "detect", "--input", DATA / av, "--output", out,
             "--model-dir", BASE / "models", "--allowed-species-file", HERE / "eval_species_whitelist.txt",
             "--min-confidence", "0.3", "--temperature", "1.8", "--top-k", "3"],
            env, log=HERE / "results_leon" / f"log_aria_{av}.txt")
        return f"done {av} -> {rows(out)} detections"

    with ThreadPoolExecutor(2) as pool:
        for msg in pool.map(detect, AVIARIES):
            print(msg, flush=True)
    run([VENV / "bin/python", BASE / "scripts/normalize_detections.py", DET], env)
    feats = FEAT / f"stage2_features_{split}.csv"
    if not feats.exists():
        run([VENV / "bin/python", BASE / "repo/feature_builder.py", "--detections-dir", DET,
             "--aviary-csv", BASE / "repo" / gt, "--aviary-config", BASE / "repo" / cfg,
             "--audio-root", DATA, "--device", "cuda", "--workers", str(WORKERS), "--output", feats],
            env, log=HERE / f"results_leon/log_features_{split}.txt")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "eval")
