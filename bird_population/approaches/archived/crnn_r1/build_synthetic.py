#!/usr/bin/env python3
"""Mix one species' synthetic set:

    x(t) = b(t) + sum_{i=1..N} f_i(t) + sum_{j=1..n_interf} u_j(t)

N is the label; the range and the clips per N come from config.SPECIES.
Interference draws from the 27 non-target aviary residents downloaded for the
flamingo run plus the two *other* target species -- in dev_aviary_2 a flamingo,
an ibis and the background all overlap, so a counter for one of them has to hear
the others during training.

Sources are split by Xeno-Canto recording id (calls, interference) and by file
(background) so nothing crosses train/val.

    ./build_synthetic.py quelea
"""
from __future__ import annotations
import json, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np, pandas as pd, soundfile as sf

from config import R1, ROOT, SEED, SPECIES, SR

DUR = 3.0
VAL_FRAC = 0.1
REF_RMS = 0.05      # -26 dBFS, so the random gain and not the source level sets balance


def _load(p: Path) -> np.ndarray:
    y, sr = sf.read(p, dtype="float32")
    assert sr == SR, p
    return y if y.ndim == 1 else y.mean(1)


def _norm(y: np.ndarray) -> np.ndarray:
    return y * (REF_RMS / (np.sqrt(np.mean(y ** 2)) + 1e-9))


def _place(canvas: np.ndarray, y: np.ndarray, rng: random.Random) -> None:
    n = len(canvas)
    if len(y) >= n:
        canvas += y[:n]; return
    on = rng.randrange(0, n - len(y) + 1)
    canvas[on:on + len(y)] += y


def _mix(job):
    split, idx, n_calls, bg, calls, interf, seed, out_dir = job
    rng = random.Random(seed)
    gain = lambda: 10 ** (rng.uniform(-10, 10) / 20)
    x = (_norm(_load(Path(bg))) * gain())[: int(DUR * SR)].copy()
    for c in calls:
        _place(x, _norm(_load(Path(c))) * gain(), rng)
    for u in interf:
        _place(x, _norm(_load(Path(u))) * gain(), rng)
    peak = np.abs(x).max()
    if peak > 0.99:
        x *= 0.99 / peak
    dst = Path(out_dir) / split / f"{split}_{idx:05d}.wav"
    sf.write(dst, x.astype(np.float32), SR)
    return {"split": split, "path": str(dst.relative_to(out_dir)), "count": n_calls,
            "n_interference": len(interf), "background": Path(bg).name}


def split_by_group(paths: list[str], groups: list[str], rng: random.Random):
    uniq = sorted(set(groups)); rng.shuffle(uniq)
    val = set(uniq[: max(1, int(round(VAL_FRAC * len(uniq))))])
    tr = [p for p, g in zip(paths, groups) if g not in val]
    va = [p for p, g in zip(paths, groups) if g in val]
    return tr, va


def interference_pool(name: str) -> tuple[list[str], list[str]]:
    """Non-target residents (shared) + the two other target species."""
    paths, groups = [], []
    it = ROOT / "data/synthetic_flamingo/snippets_interference_v2.csv"
    if it.exists():
        df = pd.read_csv(it)
        base = ROOT / "data/synthetic_flamingo"
        paths += [str(base / p) for p in df.path]; groups += list(df.recording)
    for other in [k for k in SPECIES if k != name] + ["flamingo"]:
        if other == "flamingo":
            csv, base = ROOT / "data/synthetic_flamingo/snippets_flamingo_v2.csv", ROOT / "data/synthetic_flamingo"
        else:
            csv, base = SPECIES[other]["data"] / "snippets.csv", SPECIES[other]["data"]
        if csv.exists():
            df = pd.read_csv(csv)
            if len(df):
                df = df.sample(min(len(df), 2000), random_state=SEED)
                paths += [str(base / p) for p in df.path]; groups += list(df.recording)
    return paths, groups


def main(name: str) -> None:
    cfg = SPECIES[name]; out = cfg["data"]
    rng = random.Random(SEED)
    calls = pd.read_csv(out / "snippets.csv")
    bg = pd.read_csv(out / "background.csv")
    ip, ig = interference_pool(name)

    pools = {}
    pools["train_calls"], pools["val_calls"] = split_by_group(
        [str(out / p) for p in calls.path], list(calls.recording), rng)
    pools["train_interf"], pools["val_interf"] = split_by_group(ip, ig, rng)
    pools["train_bg"], pools["val_bg"] = split_by_group(
        [str(out / p) for p in bg.path], list(bg.file), rng)
    (out / "pools.json").write_text(json.dumps({k: len(v) for k, v in pools.items()}, indent=2))
    print({k: len(v) for k, v in pools.items()})

    jobs = []
    for split in ("train", "val"):
        (out / split).mkdir(parents=True, exist_ok=True)
        idx = 0
        for n in range(cfg["n_max"] + 1):
            for _ in range(cfg["per_n"][split]):
                cs = [rng.choice(pools[f"{split}_calls"]) for _ in range(n)]
                us = [rng.choice(pools[f"{split}_interf"]) for _ in range(rng.choice([0, 1, 2, 3]))]
                jobs.append((split, idx, n, rng.choice(pools[f"{split}_bg"]), cs, us, rng.random(), str(out)))
                idx += 1
    with ProcessPoolExecutor(24) as pool:
        rows = list(pool.map(_mix, jobs, chunksize=32))
    lab = pd.DataFrame(rows); lab.to_csv(out / "labels.csv", index=False)
    print(f"{name}: " + str(lab.groupby('split').size().to_dict()) + f" Clips · N ∈ 0…{cfg['n_max']}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SPECIES:
        sys.exit(f"usage: build_synthetic.py <{'|'.join(SPECIES)}>")
    main(sys.argv[1])
