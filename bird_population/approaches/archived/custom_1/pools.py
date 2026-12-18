#!/usr/bin/env python3
"""Quelea call pool from Xeno-Canto (WP-105). Flock flags moved to custom_2/flock.py.

    ./pools.py quelea download            WP-105: Xeno-Canto download (key from configs/.env)
    ./pools.py quelea convert filter snippets

Reuses experiments/synthetic/{download,prepare}.py. Quelea is added to their
SPECIES only at runtime, so the v1–v3 synthetic runs stay reproducible; ARIA
runs on the quelea folder alone, into its own detections file, because the
split-wide `data/synthetic_dev/detections.csv` already exists and would be reused.
"""
from __future__ import annotations
import json, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

import config as C

# experiments/synthetic/config.py and ours share the module name "config"; load theirs by path
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("synth_config", C.HERE.parents[1] / "archived/experiments/synthetic/config.py")
SC = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(SC)

QUELEA = dict(gen="Quelea", sp="quelea", common="Red-billed Quelea", regime="chorus", n_max=50,
              sci="Quelea quelea", aria="red-billed quelea")
DEV = C.DATA / "synthetic_dev"


def _with_quelea(mod):
    mod.SPECIES["quelea"] = QUELEA
    return mod


def quelea(steps):
    import requests  # noqa: F401  (download.py needs it; fail early)
    sys.path.insert(0, str(C.HERE.parents[1] / "archived/experiments/synthetic"))
    sys.modules["config"] = _with_quelea(SC)            # download/prepare import `config`
    import download, prepare                             # noqa: E402
    out = DEV / "raw" / "quelea"
    if "download" in steps:
        out.mkdir(parents=True, exist_ok=True)
        rows = download.xc(QUELEA, out)
        download._write(rows, out)
        print(f"quelea: {len(rows)} files downloaded", flush=True)
    wav = DEV / "wav32" / "quelea"
    if "convert" in steps:
        jobs = [(p, wav / (p.stem + ".wav")) for p in sorted(out.glob("*")) if p.suffix.lower() in prepare.AUDIO_EXT]
        with ProcessPoolExecutor(16) as pool:
            list(pool.map(prepare._ffmpeg, jobs))
        print(f"quelea: {len(jobs)} converted", flush=True)
    if "filter" in steps:
        from run_baseline import gpu_env                  # noqa: E402  (approaches/baseline on sys.path via prepare)
        det = wav / "detections.csv"
        if not det.exists():
            subprocess.run([SC.VENV / "bin/aria-inference", "detect", "--input", wav, "--output", det,
                            "--model-dir", SC.BASE / "models", "--segment-length", "3.0", "--overlap", "1.5",
                            "--min-confidence", "0.05"], check=True, env=gpu_env(),
                           stdout=open(wav / "aria.log", "w"), stderr=subprocess.STDOUT)
        df = pd.read_csv(det)
        fcol = "File name" if "File name" in df.columns else "File"
        keep = df[(prepare._species_col(df) == QUELEA["aria"]) & (df.Confidence >= prepare.CONF_MIN)]
        keep = keep.rename(columns={fcol: "file", "Start (s)": "start", "End (s)": "end"})[["file", "start", "end", "Confidence"]]
        keep["file"] = keep.file.map(lambda s: str(s).rsplit("/", 1)[-1])
        keep.to_csv(wav / "windows.csv", index=False)
        print(f"quelea: {len(keep)} windows >= {prepare.CONF_MIN} from {keep.file.nunique()}/{df[fcol].nunique()} recordings", flush=True)
    if "snippets" in steps:
        dst = DEV / "snippets" / "quelea"; dst.mkdir(parents=True, exist_ok=True)
        win = pd.read_csv(wav / "windows.csv")
        env = prepare.ENVELOPE[QUELEA["regime"]]
        jobs = [(f, list(zip(g.start, g.end)), str(wav), str(dst), env) for f, g in win.groupby("file")]
        with ProcessPoolExecutor(16) as pool:
            rows = [r for rs in pool.map(prepare._snip, jobs) for r in rs]
        s = pd.DataFrame(rows, columns=["path", "recording", "duration"])
        s.to_csv(dst / "snippets.csv", index=False)
        per = s.groupby("recording").size()
        print(f"quelea: {len(s)} snippets from {len(per)} recordings · ≥3 calls: {(per >= 3).sum()}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "quelea":
        quelea(sys.argv[2:])
    else:
        sys.exit(__doc__)
