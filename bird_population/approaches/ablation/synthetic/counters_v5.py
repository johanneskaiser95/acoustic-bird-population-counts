#!/usr/bin/env python3
"""H4 of prereg.json: the G-10 flamingo counters (A real, B half generated, 10 seeds each) on repetition 1 of a synthetic set.

    CUDA_VISIBLE_DEVICES=0 $PY synthetic/counters_v5.py <tag> [--only <aviary prefix>]
    -> data/data_gen/challenge_<tag>/<split>/crnn_synth/<aviary>.parquet (file, A0..A9, B0..B9); finished aviaries are skipped
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "approaches/new_approach"))
from crnn import CRNN  # noqa: E402

MODELS = ROOT / "data/mix/synthaug/models"
ARMS = {"A": range(10), "B": range(10)}


def nets(arms=ARMS) -> dict:
    out = {}
    for arm, seeds in arms.items():
        for s in seeds:
            m = CRNN().cuda(); m.load_state_dict(torch.load(MODELS / f"flamingo_{arm}_seed{s}/best.pt", map_location="cuda")); m.eval()
            out[f"{arm}{s}"] = m
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--only", default="")
    ap.add_argument("--seeds", type=int, default=10, help="fewer for a smoke test")
    a = ap.parse_args()
    S = ROOT / f"data/data_gen/challenge_{a.tag}"
    av = pd.read_csv(S / "aviaries.csv")
    av = av[(av.species == "flamingo") & (av.rep == 1) & av.aviary.str.startswith(a.only)]
    models = nets({arm: range(a.seeds) for arm in ARMS})
    for r in av.itertuples():
        o = S / r.split / "crnn_synth" / f"{r.aviary}.parquet"
        if o.exists():
            continue
        o.parent.mkdir(exist_ok=True)
        files = sorted((S / r.split / "aviaries" / r.aviary).rglob("*.wav"))
        x = torch.from_numpy(np.stack([sf.read(f, dtype="float32")[0] for f in files]))
        rows = {"file": [f.name for f in files]}
        with torch.no_grad():
            for k, m in models.items():
                rows[k] = torch.cat([m(x[i:i + 256].cuda()).cpu() for i in range(0, len(x), 256)]).numpy()
        pd.DataFrame(rows).to_parquet(o, index=False)
        print(f"  {r.aviary}: {len(files)} clips", flush=True)


if __name__ == "__main__":
    main()
