#!/usr/bin/env python3
"""WP-F-04: training calls for the counter from the WP-E models, one spectrogram set rendered by each vocoder.

work/gen/ only holds calls for the held-out test conditions (results/conditions.csv), the very recordings the counter is tested on, and too
few of them (<= 600 per species). The archived downstream experiment trains on 2000 calls per species drawn from the train split
(data/data_gen/gen/train/conditions.csv), so the new versions use those same conditions and are comparable to its real and cfm_g2 pools.

    CUDA_VISIBLE_DEVICES=0 $PY counter_render.py specs --version multi_s0_g2      -> work/counter/spec/<version>/<species>.npy
    CUDA_VISIBLE_DEVICES=0 $PY counter_render.py render --version multi_s0_g2 --vocoder gl64   (bigvganft: in $SA)
        -> work/counter/train/<version>.<vocoder>/<species>/train_<i>.wav      (source name of archive/downstream.py)
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch
import config as C

CONDITIONS = C.INPUT / "gen/train/conditions.csv"
OUT = C.WORK / "counter"                 # --root: another folder, smoke tests only
SPECIES = ("flamingo", "quelea", "hadada")
BATCH = 32


def conditions(limit: int | None = None) -> pd.DataFrame:
    c = pd.read_csv(CONDITIONS)
    c = c[c.species.isin(SPECIES)].assign(source="train")
    return c.groupby("species", sort=False).head(limit) if limit else c


def specs(version: str, limit: int | None) -> None:
    from generate import learned
    o = OUT / "spec" / version
    if (o / "DONE").exists():
        return print(f"[skip] {version}", flush=True)
    o.mkdir(parents=True, exist_ok=True)
    for sp, g in conditions(limit).groupby("species", sort=False):
        np.save(o / f"{sp}.npy", learned(version, g)[:, 0].numpy().astype(np.float16))
    (o / "DONE").write_text("ok\n")
    print(f"  spec {version}", flush=True)


def render(version: str, vocoder: str, limit: int | None) -> None:
    from generate import trim
    from vocode import renderer
    out = OUT / "train" / f"{version}.{vocoder}"
    if (out / "DONE").exists():
        return print(f"[skip] {out.name}", flush=True)
    f = renderer(vocoder)
    for sp, g in conditions(limit).groupby("species", sort=False):
        s = np.load(OUT / "spec" / version / f"{sp}.npy")
        assert len(s) == len(g), (version, sp)
        y = torch.cat([f(torch.from_numpy(s[k:k + BATCH].astype(np.float32))[:, None]).cpu() for k in range(0, len(s), BATCH)]).numpy()
        (out / sp).mkdir(parents=True, exist_ok=True)
        for r, yy in zip(g.itertuples(), y):
            sf.write(out / sp / f"{r.split}_{r.i:05d}.wav", trim(yy, r.duration), C.SR)
    (out / "DONE").write_text("ok\n")
    print(f"  {out.name}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["specs", "render"])
    ap.add_argument("--version", required=True)
    ap.add_argument("--vocoder", default="gl64")
    ap.add_argument("--limit", type=int, help="calls per species, smoke tests only")
    ap.add_argument("--root", type=Path)
    a = ap.parse_args()
    OUT = a.root or OUT
    specs(a.version, a.limit) if a.step == "specs" else render(a.version, a.vocoder, a.limit)
