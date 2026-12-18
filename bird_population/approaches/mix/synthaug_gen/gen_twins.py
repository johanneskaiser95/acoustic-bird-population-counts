#!/usr/bin/env python3
"""WP-F-13: one call per row of the arms' conditions from one generator, Griffin-Lim 64.

    CUDA_VISIBLE_DEVICES=0 $PY gen_twins.py <generator> [--limit N]    -> data/mix/synthaug_gen/<generator>/pools/<species>/gen/<i>.wav

A separate process from run.py: data_gen and data_gen/archive share module names. It stops if the level is far from the WP-G-10 twins,
because the clip recipe scales calls relative to the background.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "data_gen"))
import config as C  # noqa: E402
from generate import learned, trim  # noqa: E402
from vocode import renderer  # noqa: E402

POOLS, OLD = ROOT / "data/mix/synthaug_gen", ROOT / "data/mix/synthaug/pools"
SPECIES = {"flamingo": "flamingo", "quelea": "quelea", "ibis": "hadada"}
BATCH = 32


def rms(paths) -> float:
    return float(np.median([np.sqrt(np.mean(sf.read(p)[0] ** 2)) for p in paths]))


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("generator"); ap.add_argument("--limit", type=int); a = ap.parse_args()
    NEW = POOLS / a.generator / "pools"
    f = renderer("gl64")
    for sp, dg in SPECIES.items():
        t = pd.read_csv(NEW / sp / "conditions.csv")
        t = t.iloc[: a.limit] if a.limit else t
        if all(Path(p).exists() for p in t.gen):
            print(f"[skip] {sp}", flush=True)
            continue
        c = pd.DataFrame(dict(species=dg, duration=t.c_duration, voice_f=t.c_voice_f, voice_bw=t.c_voice_bw, call_type=t.c_call_type, source="xc"))
        s = learned(a.generator, c)
        y = torch.cat([f(s[k:k + BATCH]).cpu() for k in range(0, len(s), BATCH)]).numpy()
        (NEW / sp / "gen").mkdir(parents=True, exist_ok=True)
        for p, yy, d in zip(t.gen, y, t.c_duration):
            sf.write(p, trim(yy, d).astype(np.float32), C.SR)
        ratio = rms(t.gen.iloc[:200]) / rms([OLD / sp / "gen" / Path(p).name for p in t.gen.iloc[:200]])
        print(f"{sp}: {len(t)} calls, median RMS against the WP-G-10 twins {ratio:.2f}", flush=True)
        if not 0.5 < ratio < 2:
            raise SystemExit(f"{sp}: level off by {ratio:.2f}")


if __name__ == "__main__":
    main()
