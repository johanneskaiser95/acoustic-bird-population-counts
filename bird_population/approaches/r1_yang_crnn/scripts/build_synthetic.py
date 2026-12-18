#!/usr/bin/env python3
"""Mix the synthetic training/validation set of Yang et al.:

    x(t) = b(t) + sum_{i=1..N} f_i(t) + sum_{j=1..n_interf} u_j(t)

N in 0..50 is the label; 150 clips per N for training, 10 per N for validation;
n_interf ~ U{0,1,2,3}; every component gets an independent gain in [-10, +10] dB;
mono, 3 s, 32 kHz. Sources are split by Xeno-Canto recording id (calls,
interference) and by file (background) so nothing crosses train/val.

Fixed here because the report does not say: components are RMS-normalised to a
common level before the random gain (otherwise the gain range would be dominated
by Xeno-Canto's recording-level spread); onsets are uniform, calls may be cut at
the clip end; the sum is scaled down only if it would clip.
"""
from __future__ import annotations
import json, os, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
SYN = ROOT / "data/synthetic_flamingo"
SR, DUR = 32000, 3.0
N_MAX, PER_N = 50, {"train": 150, "val": 10}
VAL_FRAC, SEED = 0.1, 0
REF_RMS = 0.05   # -26 dBFS
SFX = f"_{os.environ['SYN_VARIANT']}" if os.environ.get("SYN_VARIANT") else ""


def _load(rel: str) -> np.ndarray:
    y, sr = sf.read(SYN / rel, dtype="float32")
    assert sr == SR, rel
    return y if y.ndim == 1 else y.mean(1)


def _norm(y: np.ndarray) -> np.ndarray:
    r = np.sqrt(np.mean(y ** 2)) + 1e-9
    return y * (REF_RMS / r)


def _place(canvas: np.ndarray, y: np.ndarray, rng: random.Random) -> None:
    n = len(canvas)
    if len(y) >= n:
        canvas += y[:n]; return
    on = rng.randrange(0, n - len(y) + 1)
    canvas[on:on + len(y)] += y


def _mix(job):
    split, idx, n_calls, bg, calls, interf, seed = job
    rng = random.Random(seed)
    gain = lambda: 10 ** (rng.uniform(-10, 10) / 20)
    x = _norm(_load(bg)) * gain()
    x = x[: int(DUR * SR)].copy()
    for c in calls:
        _place(x, _norm(_load(c)) * gain(), rng)
    for u in interf:
        _place(x, _norm(_load(u)) * gain(), rng)
    peak = np.abs(x).max()
    if peak > 0.99:
        x *= 0.99 / peak
    dst = SYN / f"{split}{SFX}" / f"{split}_{idx:05d}.wav"
    sf.write(dst, x.astype(np.float32), SR)
    return {"split": split, "path": str(dst.relative_to(SYN)), "count": n_calls,
            "n_interference": len(interf), "background": bg}


def split_by_group(df: pd.DataFrame, group: str, rng: random.Random) -> tuple[list, list]:
    groups = sorted(df[group].unique()); rng.shuffle(groups)
    n_val = max(1, int(round(VAL_FRAC * len(groups))))
    val = set(groups[:n_val])
    return list(df[~df[group].isin(val)].path), list(df[df[group].isin(val)].path)


def main() -> None:
    rng = random.Random(SEED)
    fl = pd.read_csv(SYN / f"snippets_flamingo{SFX}.csv")
    it = pd.read_csv(SYN / f"snippets_interference{SFX}.csv")
    bg = pd.read_csv(SYN / "background.csv")
    pools = {}
    pools["train_calls"], pools["val_calls"] = split_by_group(fl, "recording", rng)
    pools["train_interf"], pools["val_interf"] = split_by_group(it, "recording", rng)
    pools["train_bg"], pools["val_bg"] = split_by_group(bg, "file", rng)
    (SYN / f"pools{SFX}.json").write_text(json.dumps({k: len(v) for k, v in pools.items()}, indent=2))
    print({k: len(v) for k, v in pools.items()})
    jobs = []
    for split in ("train", "val"):
        (SYN / f"{split}{SFX}").mkdir(parents=True, exist_ok=True)
        idx = 0
        for n in range(N_MAX + 1):
            for _ in range(PER_N[split]):
                calls = [rng.choice(pools[f"{split}_calls"]) for _ in range(n)]
                interf = [rng.choice(pools[f"{split}_interf"]) for _ in range(rng.choice([0, 1, 2, 3]))]
                jobs.append((split, idx, n, rng.choice(pools[f"{split}_bg"]), calls, interf, rng.random()))
                idx += 1
    with ProcessPoolExecutor(24) as pool:
        rows = list(pool.map(_mix, jobs, chunksize=32))
    lab = pd.DataFrame(rows)
    lab.to_csv(SYN / f"labels{SFX}.csv", index=False)
    print(lab.groupby("split").size().to_dict(), "clips written")


if __name__ == "__main__":
    sys.exit(main())
